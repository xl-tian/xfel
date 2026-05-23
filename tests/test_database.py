"""Tests for the SQLite workflow orchestration database."""

import pytest
import time
import numpy as np

from xfel.database import WorkflowDB
from xfel.pipeline import LV95_CONFIG, Stage, ImageResult, XFELPipeline


def _make_result(image_id: int, rank: int, success: bool = True) -> ImageResult:
    r = ImageResult(image_id=image_id, rank=rank)
    r.stages_completed = [Stage.INIT, Stage.SPOT_FINDING]
    r.stage_times = {Stage.INIT: 0.1, Stage.SPOT_FINDING: 1.2}
    r.stage_start = {Stage.INIT: 0.0, Stage.SPOT_FINDING: 0.1}
    r.success = success
    return r


class TestWorkflowDB:
    @pytest.fixture()
    def db(self):
        return WorkflowDB(":memory:")

    def test_create_run(self, db):
        run_id = db.create_run("test_run", n_images=100, tags=["batch1"])
        assert run_id > 0

    def test_get_run(self, db):
        run_id = db.create_run("my_run", n_images=42)
        run = db.get_run(run_id)
        assert run is not None
        assert run["name"] == "my_run"
        assert run["n_images"] == 42
        assert run["status"] == "pending"

    def test_update_run_status(self, db):
        run_id = db.create_run("r", n_images=1)
        db.update_run_status(run_id, "processing")
        run = db.get_run(run_id)
        assert run["status"] == "processing"

    def test_list_runs_empty(self, db):
        assert db.list_runs() == []

    def test_list_runs(self, db):
        db.create_run("a", n_images=1)
        db.create_run("b", n_images=2)
        runs = db.list_runs()
        assert len(runs) == 2

    def test_create_trial(self, db):
        run_id = db.create_run("r", n_images=10)
        trial_id = db.create_trial(run_id, {"spot_finding_success": 0.5})
        assert trial_id > 0

    def test_get_trial(self, db):
        import json
        run_id = db.create_run("r", n_images=10)
        trial_id = db.create_trial(run_id, {"key": "value"})
        trial = db.get_trial(trial_id)
        assert trial is not None
        params = json.loads(trial["parameters"])
        assert params["key"] == "value"

    def test_commit_results(self, db):
        run_id = db.create_run("r", n_images=5)
        trial_id = db.create_trial(run_id)
        results = [_make_result(i, 1) for i in range(5)]
        db.commit_results(trial_id, results)
        # No exception = success; verify via summary
        summary = db.stage_summary(trial_id)
        assert len(summary) > 0

    def test_commit_single_result(self, db):
        run_id = db.create_run("r", n_images=1)
        trial_id = db.create_trial(run_id)
        db.commit_result(trial_id, _make_result(0, 2))
        assert db.success_rate(trial_id) == pytest.approx(1.0)

    def test_success_rate_all_successful(self, db):
        run_id = db.create_run("r", n_images=3)
        trial_id = db.create_trial(run_id)
        db.commit_results(trial_id, [_make_result(i, 1, success=True) for i in range(3)])
        assert db.success_rate(trial_id) == pytest.approx(1.0)

    def test_success_rate_none_successful(self, db):
        run_id = db.create_run("r", n_images=3)
        trial_id = db.create_trial(run_id)
        db.commit_results(trial_id, [_make_result(i, 1, success=False) for i in range(3)])
        assert db.success_rate(trial_id) == pytest.approx(0.0)

    def test_success_rate_partial(self, db):
        run_id = db.create_run("r", n_images=4)
        trial_id = db.create_trial(run_id)
        results = [
            _make_result(0, 1, success=True),
            _make_result(1, 1, success=True),
            _make_result(2, 1, success=False),
            _make_result(3, 1, success=False),
        ]
        db.commit_results(trial_id, results)
        assert db.success_rate(trial_id) == pytest.approx(0.5)

    def test_success_rate_empty(self, db):
        run_id = db.create_run("r", n_images=0)
        trial_id = db.create_trial(run_id)
        assert db.success_rate(trial_id) == 0.0

    def test_worker_stats(self, db):
        run_id = db.create_run("r", n_images=10)
        trial_id = db.create_trial(run_id)
        results = [_make_result(i, rank=i % 3 + 1) for i in range(9)]
        db.commit_results(trial_id, results)
        stats = db.worker_stats(trial_id)
        ranks = [s["rank"] for s in stats]
        assert sorted(ranks) == [1, 2, 3]

    def test_stage_summary_structure(self, db):
        run_id = db.create_run("r", n_images=5)
        trial_id = db.create_trial(run_id)
        db.commit_results(trial_id, [_make_result(i, 1) for i in range(5)])
        summary = db.stage_summary(trial_id)
        assert isinstance(summary, list)
        for entry in summary:
            assert "stage" in entry
            assert "n_attempted" in entry
            assert "mean_time_s" in entry

    def test_delay_histogram(self, db):
        run_id = db.create_run("r", n_images=10)
        trial_id = db.create_trial(run_id)
        db.commit_results(trial_id, [_make_result(i, 1) for i in range(10)])
        hist = db.delay_histogram(trial_id, bins=10)
        assert "counts" in hist
        assert "edges" in hist
        assert len(hist["counts"]) == 10

    def test_get_nonexistent_run(self, db):
        assert db.get_run(99999) is None

    def test_get_nonexistent_trial(self, db):
        assert db.get_trial(99999) is None

    def test_large_batch_commit(self, db):
        """Batch commit should handle thousands of results efficiently."""
        run_id = db.create_run("big", n_images=500)
        trial_id = db.create_trial(run_id)
        results = [_make_result(i, i % 8 + 1) for i in range(500)]
        t0 = time.perf_counter()
        db.commit_results(trial_id, results)
        elapsed = time.perf_counter() - t0
        # Should be well under 5 seconds even with 500 rows
        assert elapsed < 5.0
        assert db.success_rate(trial_id) == pytest.approx(1.0)
