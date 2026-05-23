"""Tests for the Kafka data mover (no real Kafka needed — uses inject_run())."""
import time
import pytest
from xfel.data_mover.kafka_mover import KafkaDataMover, RunMessage, TransferRecord


class TestKafkaDataMover:
    def test_inject_and_transfer(self, tmp_path):
        received = []

        mover = KafkaDataMover(
            dest_root=str(tmp_path),
            n_parallel=2,
            on_run_available=received.append,
        )
        mover.start()

        run_msg = RunMessage(
            run_number=42,
            experiment="testexp",
            xtc_paths=["/nonexistent/file.xtc"],
            n_events=100,
            size_gb=5.0,
        )
        mover.inject_run(run_msg)

        ok = mover.wait_for_run(42, timeout=10.0)
        mover.stop()

        assert ok
        assert len(received) == 1
        assert received[0].run_number == 42
        assert received[0].status == "done"

    def test_multiple_runs_ordered(self, tmp_path):
        order = []
        mover = KafkaDataMover(
            dest_root=str(tmp_path),
            n_parallel=1,
            on_run_available=lambda r: order.append(r.run_number),
        )
        mover.start()

        for i in range(3):
            mover.inject_run(RunMessage(
                run_number=i, experiment="exp", xtc_paths=[], n_events=10))

        deadline = time.time() + 10
        while time.time() < deadline and len(order) < 3:
            time.sleep(0.05)
        mover.stop()

        assert len(order) == 3

    def test_records_property(self, tmp_path):
        mover = KafkaDataMover(dest_root=str(tmp_path))
        mover.start()
        mover.inject_run(RunMessage(7, "exp", [], 0))
        mover.wait_for_run(7, timeout=5)
        mover.stop()
        assert 7 in mover.records
        assert mover.records[7].status == "done"

    def test_transfer_creates_dest_dir(self, tmp_path):
        mover = KafkaDataMover(dest_root=str(tmp_path))
        mover.start()
        mover.inject_run(RunMessage(99, "myexp", ["/fake/data.xtc"], 0))
        mover.wait_for_run(99, timeout=5)
        mover.stop()
        dest_dir = tmp_path / "myexp" / "r0099"
        assert dest_dir.exists()

    def test_decode_message_valid(self):
        payload = {
            "run": 5,
            "experiment": "mfxp17218",
            "xtc_files": ["/xtc/r0005.xtc"],
            "n_events": 1000,
            "size_gb": 12.3,
        }
        msg = KafkaDataMover._decode_message(payload)
        assert msg is not None
        assert msg.run_number == 5
        assert msg.n_events == 1000

    def test_decode_message_invalid(self):
        msg = KafkaDataMover._decode_message({"bad": "data"})
        assert msg is None
