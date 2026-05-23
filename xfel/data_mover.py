"""
Simulated data mover for XFEL experiments.

Mimics the Kafka + data mover + XRootD pipeline described in Section 2.1 of
the paper.  In the real system the mover:
  1. Subscribes to Kafka events signalling new files at LCLS
  2. Adds files to an internal persistent queue (sorted by run, oldest first)
  3. Transfers batches of ~12-18 files per run via XRootD at ~2.6 GB/s peak

This simulation models the same queueing behaviour and publishes completion
events that downstream consumers (the pipeline workers) can react to.
"""

import time
import queue
import threading
import uuid
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable


@dataclass
class RunFile:
    """Represents one raw-data file produced by a detector run."""
    run_id: int
    file_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    size_gb: float = 10.0          # typical detector file size
    is_index_file: bool = False    # index files are ~1% of detector file size
    transferred: bool = False
    transfer_time_s: float = 0.0


@dataclass
class ExperimentRun:
    """One LCLS data-collection run (typically 5-30 minutes of data)."""
    run_id: int
    n_images: int
    n_detector_files: int = 6   # roughly 1/3 of 12-18 files per run
    status: str = "collecting"  # collecting -> ready -> transferred -> analysed


class DataMover:
    """
    Simulates the LCLS → NERSC data mover.

    The mover maintains an internal priority queue of pending runs (ordered by
    run_id, so oldest runs transfer first).  Transfer is simulated by sleeping
    for a time proportional to the file size at the configured transfer rate.

    Callbacks are invoked when each run is available at 'NERSC' so that the
    pipeline workers can begin processing.

    Parameters
    ----------
    transfer_rate_gbps : float
        Simulated transfer rate in GB/s. The paper reports ~2.6 GB/s peak
        and ~0.4 GB/s on bad days (5-6x degradation, Section 3.2).
    n_parallel_transfers : int
        Number of concurrent XRootD transfers (paper: fully scalable).
    speed_factor : float
        Compress simulation time by this factor (default 1000x).
    """

    def __init__(
        self,
        transfer_rate_gbps: float = 2.6,
        n_parallel_transfers: int = 4,
        speed_factor: float = 1000.0,
        on_run_available: Optional[Callable[[ExperimentRun], None]] = None,
    ):
        self.transfer_rate = transfer_rate_gbps  # GB/s
        self.n_parallel = n_parallel_transfers
        self.speed_factor = speed_factor
        self.on_run_available = on_run_available

        self._pending: queue.PriorityQueue = queue.PriorityQueue()
        self._lock = threading.Lock()
        self._runs: dict[int, ExperimentRun] = {}
        self._transferred: list[ExperimentRun] = []
        self._active = False
        self._thread: Optional[threading.Thread] = None
        self._rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # LCLS-side: log new runs as they complete collection
    # ------------------------------------------------------------------

    def log_run_complete(self, run: ExperimentRun):
        """
        Equivalent to the Kafka event 'run concluded → ready for transfer'.

        In the paper this triggers the XRootD transfer automatically.
        """
        with self._lock:
            run.status = "ready"
            self._runs[run.run_id] = run
        self._pending.put((run.run_id, run))

    # ------------------------------------------------------------------
    # Background transfer thread
    # ------------------------------------------------------------------

    def start(self):
        """Start the background transfer thread."""
        self._active = True
        self._thread = threading.Thread(target=self._transfer_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Signal the transfer thread to stop."""
        self._active = False
        # Unblock the queue.get()
        self._pending.put((-1, None))
        if self._thread:
            self._thread.join(timeout=10)

    def _transfer_loop(self):
        """Background thread: pull runs from the queue and transfer them."""
        semaphore = threading.Semaphore(self.n_parallel)

        def _do_transfer(run: ExperimentRun):
            try:
                self._simulate_transfer(run)
                with self._lock:
                    run.status = "transferred"
                    self._transferred.append(run)
                if self.on_run_available:
                    self.on_run_available(run)
            finally:
                semaphore.release()

        while self._active:
            try:
                prio, run = self._pending.get(timeout=1.0)
            except queue.Empty:
                continue
            if run is None:
                break
            semaphore.acquire()
            t = threading.Thread(target=_do_transfer, args=(run,), daemon=True)
            t.start()

    def _simulate_transfer(self, run: ExperimentRun):
        """Sleep to simulate the time to transfer all files in a run."""
        total_gb = sum(
            (0.01 if f.is_index_file else 1.0) * f.size_gb
            for f in self._make_files(run)
        )
        # Occasional Lustre degradation (Section 3.2): 5-6x slowdown
        if self._rng.random() < 0.15:
            rate = self.transfer_rate / self._rng.uniform(5, 6)
        else:
            rate = self.transfer_rate

        transfer_s = total_gb / rate
        time.sleep(transfer_s / self.speed_factor)
        run.transfer_time_s = transfer_s

    @staticmethod
    def _make_files(run: ExperimentRun) -> list[RunFile]:
        """Generate the files comprising a run (1/3 detector, 2/3 index)."""
        files = []
        for i in range(run.n_detector_files):
            files.append(RunFile(run_id=run.run_id, is_index_file=False,
                                 size_gb=np.random.uniform(5, 100)))
            files.append(RunFile(run_id=run.run_id, is_index_file=True,
                                 size_gb=0.01))
            files.append(RunFile(run_id=run.run_id, is_index_file=True,
                                 size_gb=0.01))
        return files

    @property
    def transferred_runs(self) -> list[ExperimentRun]:
        with self._lock:
            return list(self._transferred)

    @property
    def pending_count(self) -> int:
        return self._pending.qsize()


class ExperimentSimulator:
    """
    Drives a sequence of data-collection runs and their transfer to 'NERSC'.

    Simulates the bursty arrival pattern seen in Fig. 3 of the paper:
    new runs arrive every few minutes (each run is 5-30 minutes of collection),
    and are transferred within ~3 minutes.
    """

    def __init__(self, n_runs: int = 5, images_per_run: int = 1000,
                 collection_interval_s: float = 0.5, speed_factor: float = 1000.0):
        self.n_runs = n_runs
        self.images_per_run = images_per_run
        self.collection_interval_s = collection_interval_s  # simulated seconds
        self.speed_factor = speed_factor
        self.runs: list[ExperimentRun] = []

    def generate_runs(self) -> list[ExperimentRun]:
        """Create run metadata for the experiment."""
        self.runs = [
            ExperimentRun(
                run_id=i,
                n_images=self.images_per_run,
            )
            for i in range(self.n_runs)
        ]
        return self.runs
