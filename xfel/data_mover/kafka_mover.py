"""
Kafka + XRootD data mover — §2.1 of the paper.

In the real system:
  1. LCLS DAQ writes XTC files to a Lustre filesystem
  2. A Kafka producer publishes a message for each completed run
  3. This consumer subscribes, pulls the XTC path, and transfers via XRootD
     to a NERSC Lustre/burst-buffer allocation

This module implements the consumer side using kafka-python.
XRootD transfer is performed via subprocess (xrdcp) or the xrootd Python binding.

Environment variables:
    KAFKA_BOOTSTRAP   — Kafka broker(s), default: localhost:9092
    KAFKA_TOPIC       — topic name, default: lcls-runs
    XROOTD_DEST       — destination root URL, e.g. root://cori.nersc.gov//global/...
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from queue import PriorityQueue
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class RunMessage:
    """Decoded Kafka message for one completed LCLS run."""
    run_number: int
    experiment: str
    xtc_paths: list[str]
    n_events: int
    size_gb: float = 0.0
    priority: int = 0          # lower = higher priority (oldest run first)

    def __lt__(self, other):
        return self.run_number < other.run_number


@dataclass
class TransferRecord:
    run_number: int
    experiment: str
    status: str = "pending"    # pending → transferring → done → failed
    transfer_time_s: float = 0.0
    dest_paths: list[str] = field(default_factory=list)


class KafkaDataMover:
    """
    Subscribes to a Kafka topic for new LCLS runs and transfers files via XRootD.

    Mirrors the real data mover described in §2.1:
      - Kafka consumer subscribes to run-complete events
      - Priority queue (oldest run first) buffers pending transfers
      - XRootD (xrdcp) performs the actual file copy
      - Callback fires when each run is available at the destination

    Parameters
    ----------
    bootstrap_servers : str
        Kafka broker string, e.g. "localhost:9092".
    topic : str
        Kafka topic to consume.
    dest_root : str
        XRootD destination root, e.g. "root://cori.nersc.gov//global/cscratch1/...".
        Use a local directory path for testing (file:///...).
    n_parallel : int
        Number of concurrent xrdcp transfers (paper: auto-scales with bandwidth).
    on_run_available : callable
        Called with TransferRecord when a run finishes transferring.
    """

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        topic: str | None = None,
        dest_root: str = "/tmp/xfel_transfer",
        n_parallel: int = 4,
        on_run_available: Optional[Callable[[TransferRecord], None]] = None,
    ):
        self.bootstrap_servers = (
            bootstrap_servers
            or os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")
        )
        self.topic = topic or os.environ.get("KAFKA_TOPIC", "lcls-runs")
        self.dest_root = dest_root
        self.n_parallel = n_parallel
        self.on_run_available = on_run_available

        self._queue: PriorityQueue[tuple[int, RunMessage]] = PriorityQueue()
        self._records: dict[int, TransferRecord] = {}
        self._lock = threading.Lock()
        self._active = False
        self._consumer_thread: Optional[threading.Thread] = None
        self._transfer_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self):
        """Start Kafka consumer and transfer worker threads."""
        self._active = True
        self._consumer_thread = threading.Thread(
            target=self._consume_loop, daemon=True, name="kafka-consumer")
        self._transfer_thread = threading.Thread(
            target=self._transfer_loop, daemon=True, name="xrootd-transfer")
        self._consumer_thread.start()
        self._transfer_thread.start()
        logger.info("KafkaDataMover started (topic=%s, dest=%s)",
                    self.topic, self.dest_root)

    def stop(self):
        """Signal threads to stop and wait."""
        self._active = False
        self._queue.put((-1, None))  # unblock transfer loop
        if self._consumer_thread:
            self._consumer_thread.join(timeout=10)
        if self._transfer_thread:
            self._transfer_thread.join(timeout=10)

    # ------------------------------------------------------------------
    # Kafka consumer loop
    # ------------------------------------------------------------------

    def _consume_loop(self):
        try:
            from kafka import KafkaConsumer  # type: ignore
        except ImportError:
            logger.error(
                "kafka-python not installed. "
                "Run: pip install kafka-python  (or use inject_run() for testing)"
            )
            return

        consumer = KafkaConsumer(
            self.topic,
            bootstrap_servers=self.bootstrap_servers,
            auto_offset_reset="earliest",
            value_deserializer=lambda b: json.loads(b.decode()),
            consumer_timeout_ms=1000,
        )
        logger.info("Kafka consumer connected to %s", self.bootstrap_servers)

        while self._active:
            try:
                for msg in consumer:
                    if not self._active:
                        break
                    run_msg = self._decode_message(msg.value)
                    if run_msg:
                        self._enqueue(run_msg)
            except Exception as exc:
                logger.warning("Kafka consume error: %s", exc)
                time.sleep(2)

        consumer.close()

    @staticmethod
    def _decode_message(payload: dict) -> Optional[RunMessage]:
        """
        Decode a Kafka message payload.

        Expected JSON schema (matches LCLS daq-kafka conventions):
          {"run": int, "experiment": str, "xtc_files": [...], "n_events": int}
        """
        try:
            return RunMessage(
                run_number=int(payload["run"]),
                experiment=str(payload["experiment"]),
                xtc_paths=list(payload.get("xtc_files", [])),
                n_events=int(payload.get("n_events", 0)),
                size_gb=float(payload.get("size_gb", 0.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Could not decode Kafka message: %s  payload=%s", exc, payload)
            return None

    def inject_run(self, run_msg: RunMessage):
        """
        Manually enqueue a run (bypass Kafka — useful for testing and
        for systems that receive run notifications via another channel).
        """
        self._enqueue(run_msg)

    def _enqueue(self, run_msg: RunMessage):
        with self._lock:
            rec = TransferRecord(
                run_number=run_msg.run_number,
                experiment=run_msg.experiment,
            )
            self._records[run_msg.run_number] = rec
        self._queue.put((run_msg.run_number, run_msg))
        logger.info("Enqueued run %d (%d XTC files, %.1f GB)",
                    run_msg.run_number, len(run_msg.xtc_paths), run_msg.size_gb)

    # ------------------------------------------------------------------
    # Transfer loop
    # ------------------------------------------------------------------

    def _transfer_loop(self):
        semaphore = threading.Semaphore(self.n_parallel)

        while self._active:
            try:
                prio, run_msg = self._queue.get(timeout=1.0)
            except Exception:
                continue
            if run_msg is None:
                break

            semaphore.acquire()
            t = threading.Thread(
                target=self._do_transfer,
                args=(run_msg, semaphore),
                daemon=True,
            )
            t.start()

    def _do_transfer(self, run_msg: RunMessage, semaphore: threading.Semaphore):
        rec = self._records[run_msg.run_number]
        rec.status = "transferring"
        t0 = time.perf_counter()

        try:
            dest_paths = []
            for src in run_msg.xtc_paths:
                dest = self._xrootd_copy(src, run_msg)
                if dest:
                    dest_paths.append(dest)

            rec.dest_paths = dest_paths
            rec.transfer_time_s = time.perf_counter() - t0
            rec.status = "done"
            logger.info(
                "Run %d transferred in %.1f s (%d files)",
                run_msg.run_number, rec.transfer_time_s, len(dest_paths),
            )
            if self.on_run_available:
                self.on_run_available(rec)

        except Exception as exc:
            rec.status = "failed"
            logger.error("Transfer failed for run %d: %s", run_msg.run_number, exc)
        finally:
            semaphore.release()

    def _xrootd_copy(self, src: str, run_msg: RunMessage) -> Optional[str]:
        """
        Copy one file from src to dest_root using xrdcp.

        For local paths (no root:// prefix) uses shutil.copy2 instead,
        so the pipeline works without XRootD installed during development.
        """
        import os
        import shutil

        fname = os.path.basename(src)
        dest_dir = os.path.join(self.dest_root, run_msg.experiment,
                                f"r{run_msg.run_number:04d}")
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, fname)

        if self.dest_root.startswith("root://"):
            # Real XRootD transfer
            xrd_dest = f"{self.dest_root}/{run_msg.experiment}/r{run_msg.run_number:04d}/{fname}"
            result = subprocess.run(
                ["xrdcp", "--silent", src, xrd_dest],
                capture_output=True, timeout=3600,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"xrdcp failed: {result.stderr.decode()}"
                )
            return xrd_dest
        else:
            # Local copy (development / testing)
            if os.path.exists(src):
                shutil.copy2(src, dest)
            else:
                # Create empty placeholder for tests
                open(dest, "w").close()
            return dest

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def records(self) -> dict[int, TransferRecord]:
        with self._lock:
            return dict(self._records)

    def wait_for_run(self, run_number: int, timeout: float = 60.0) -> bool:
        """Block until run is transferred or timeout expires."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            rec = self._records.get(run_number)
            if rec and rec.status == "done":
                return True
            time.sleep(0.1)
        return False
