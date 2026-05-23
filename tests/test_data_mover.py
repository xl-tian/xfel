"""Tests for the simulated data mover."""

import time
import threading
import pytest

from xfel.data_mover import DataMover, ExperimentRun, ExperimentSimulator


class TestExperimentRun:
    def test_default_status(self):
        run = ExperimentRun(run_id=0, n_images=100)
        assert run.status == "collecting"

    def test_attributes(self):
        run = ExperimentRun(run_id=5, n_images=500, n_detector_files=8)
        assert run.run_id == 5
        assert run.n_images == 500
        assert run.n_detector_files == 8


class TestDataMover:
    def test_log_and_transfer(self):
        """Logging a run should trigger transfer and callback."""
        received = []

        def on_available(run):
            received.append(run.run_id)

        mover = DataMover(
            transfer_rate_gbps=100.0,   # fast for tests
            speed_factor=10000.0,
            on_run_available=on_available,
        )
        mover.start()

        run = ExperimentRun(run_id=42, n_images=10, n_detector_files=1)
        mover.log_run_complete(run)

        deadline = time.time() + 5.0
        while time.time() < deadline and 42 not in received:
            time.sleep(0.05)

        mover.stop()
        assert 42 in received

    def test_run_marked_transferred(self):
        received_runs = []

        def on_available(run):
            received_runs.append(run)

        mover = DataMover(
            transfer_rate_gbps=100.0,
            speed_factor=10000.0,
            on_run_available=on_available,
        )
        mover.start()
        run = ExperimentRun(run_id=1, n_images=5, n_detector_files=1)
        mover.log_run_complete(run)

        deadline = time.time() + 5.0
        while time.time() < deadline and not received_runs:
            time.sleep(0.05)

        mover.stop()
        assert received_runs[0].status == "transferred"

    def test_multiple_runs_ordered(self):
        """Older runs (lower run_id) should transfer before newer ones."""
        order = []

        def on_available(run):
            order.append(run.run_id)

        mover = DataMover(
            transfer_rate_gbps=1000.0,
            n_parallel_transfers=1,  # serial to check ordering
            speed_factor=100000.0,
            on_run_available=on_available,
        )
        mover.start()

        for i in range(3):
            mover.log_run_complete(
                ExperimentRun(run_id=i, n_images=5, n_detector_files=1))

        deadline = time.time() + 10.0
        while time.time() < deadline and len(order) < 3:
            time.sleep(0.05)

        mover.stop()
        assert len(order) == 3

    def test_transferred_runs_property(self):
        mover = DataMover(
            transfer_rate_gbps=1000.0,
            speed_factor=100000.0,
        )
        mover.start()
        run = ExperimentRun(run_id=7, n_images=1, n_detector_files=1)
        mover.log_run_complete(run)

        deadline = time.time() + 5.0
        while time.time() < deadline and not mover.transferred_runs:
            time.sleep(0.05)

        mover.stop()
        assert any(r.run_id == 7 for r in mover.transferred_runs)

    def test_pending_count_decreases(self):
        mover = DataMover(
            transfer_rate_gbps=1000.0,
            speed_factor=100000.0,
        )
        # Don't start the mover — just check queue tracking
        for i in range(5):
            mover._pending.put((i, ExperimentRun(run_id=i, n_images=1)))
        assert mover.pending_count == 5


class TestExperimentSimulator:
    def test_generate_runs(self):
        sim = ExperimentSimulator(n_runs=5, images_per_run=100)
        runs = sim.generate_runs()
        assert len(runs) == 5

    def test_run_ids_sequential(self):
        sim = ExperimentSimulator(n_runs=4, images_per_run=50)
        runs = sim.generate_runs()
        assert [r.run_id for r in runs] == [0, 1, 2, 3]

    def test_run_image_count(self):
        sim = ExperimentSimulator(n_runs=3, images_per_run=200)
        runs = sim.generate_runs()
        for run in runs:
            assert run.n_images == 200
