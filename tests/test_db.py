"""
Tests for the cctbx.xfel-compatible SQLite/MySQL database layer.

All tests use the in-memory SQLite backend so they run without Docker or
a MySQL server.  The schema is identical to schema.sql — only the engine
differs.
"""
import json
import pytest
from xfel.db.xfel_db import XFELDatabase


class TestRunManagement:
    def test_create_run_returns_id(self, db):
        rid = db.create_run("r0001")
        assert rid > 0

    def test_get_run(self, db):
        rid = db.create_run("r0042", path="/data/r0042.xtc")
        row = db.get_run(rid)
        assert row["run"] == "r0042"
        assert row["path"] == "/data/r0042.xtc"

    def test_get_run_by_name(self, db):
        db.create_run("named_run")
        row = db.get_run_by_name("named_run")
        assert row is not None

    def test_get_nonexistent_run(self, db):
        assert db.get_run(99999) is None

    def test_list_runs(self, db):
        db.create_run("a")
        db.create_run("b")
        runs = db.list_runs()
        assert len(runs) == 2

    def test_run_name_unique(self, db):
        db.create_run("dup")
        with pytest.raises(Exception):
            db.create_run("dup")


class TestTagManagement:
    def test_create_and_tag_run(self, db):
        rid = db.create_run("r_tag")
        tid = db.create_tag("batch1")
        db.tag_run(rid, tid)

    def test_tag_run_idempotent(self, db):
        rid = db.create_run("r_tag2")
        tid = db.create_tag("batch2")
        db.tag_run(rid, tid)
        db.tag_run(rid, tid)  # INSERT OR IGNORE — should not raise


class TestTrialManagement:
    def test_create_trial(self, db):
        trial_id = db.create_trial(trial_number=1, d_min=1.8, comment="test")
        assert trial_id > 0

    def test_get_trial(self, db):
        trial_id = db.create_trial(trial_number=2)
        row = db.get_trial(trial_id)
        assert row["trial"] == 2

    def test_trial_number_unique(self, db):
        db.create_trial(trial_number=10)
        with pytest.raises(Exception):
            db.create_trial(trial_number=10)


class TestRungroupManagement:
    def test_create_rungroup(self, db):
        rgid = db.create_rungroup(format="cbf", detector_address="CsPad")
        assert rgid > 0

    def test_link_trial_rungroup(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        # Already linked in fixture — linking again should be idempotent
        db.link_trial_rungroup(trial_id, rungroup_id)

    def test_link_rungroup_run(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        db.link_rungroup_run(rungroup_id, run_id)  # idempotent


class TestEventLogging:
    def test_log_single_event(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        eid = db.log_event(
            timestamp="1234567890.000000000",
            run_id=run_id,
            trial_id=trial_id,
            rungroup_id=rungroup_id,
            n_strong=42,
        )
        assert eid > 0

    def test_log_event_with_two_theta(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        eid = db.log_event(
            timestamp="1234567890.000000001",
            run_id=run_id,
            trial_id=trial_id,
            rungroup_id=rungroup_id,
            n_strong=5,
            two_theta_low=10.0,
            two_theta_high=45.0,
        )
        assert eid > 0

    def test_batch_log_events(self, populated_db):
        """Batch insert mirrors the §3.3 LAST_INSERT_ID optimisation."""
        db, run_id, trial_id, rungroup_id = populated_db
        rows = [
            (f"ts_{i}", run_id, trial_id, rungroup_id, i * 3, None, None)
            for i in range(500)
        ]
        import time
        t0 = time.perf_counter()
        db.log_events_batch(rows)
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0  # well under 5 s for 500 rows

    def test_stage_stats_empty(self, populated_db):
        db, _, trial_id, rungroup_id = populated_db
        stats = db.stage_stats(trial_id, rungroup_id)
        assert stats["n_events"] == 0
        assert stats["hit_rate"] == 0.0

    def test_stage_stats_hit_rate(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        # 3 hits (n_strong >= 16), 2 misses
        for n in [20, 30, 16, 5, 2]:
            db.log_event("ts", run_id, trial_id, rungroup_id, n)
        stats = db.stage_stats(trial_id, rungroup_id)
        assert stats["n_events"] == 5
        assert stats["n_hits"] == 3
        assert abs(stats["hit_rate"] - 0.6) < 1e-9

    def test_run_stats(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        for n in [20, 5, 16]:
            db.log_event("ts", run_id, trial_id, rungroup_id, n)
        stats = db.run_stats(run_id)
        assert stats["n_events"] == 3
        assert stats["n_hits"] == 2


class TestExperimentLogging:
    def test_log_experiment_no_crystal(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        eid = db.log_event("ts", run_id, trial_id, rungroup_id, 20)
        exp_id = db.log_experiment(
            event_id=eid,
            run_id=run_id,
            beam={"direction": (0.0, 0.0, 1.0), "wavelength": 1.3},
            detector={"metrology": "", "distance": 100.0},
            crystal=None,
        )
        assert exp_id > 0

    def test_log_experiment_with_crystal(self, populated_db):
        db, run_id, trial_id, rungroup_id = populated_db
        eid = db.log_event("ts2", run_id, trial_id, rungroup_id, 35)
        exp_id = db.log_experiment(
            event_id=eid,
            run_id=run_id,
            beam={"direction": (0.0, 0.0, 1.0), "wavelength": 1.3},
            detector={"metrology": "CSPAD", "distance": 100.0},
            crystal={
                "unit_cell": (78.9, 78.9, 38.1, 90.0, 90.0, 90.0),
                "space_group": "P 43 21 2",
                "orientation_matrix": [
                    [0.1, 0.0, 0.0],
                    [0.0, 0.1, 0.0],
                    [0.0, 0.0, 0.1],
                ],
                "trial_id": trial_id,
            },
        )
        assert exp_id > 0

    def test_index_rate_after_logging(self, populated_db):
        """After logging one indexed image, index_rate should be > 0."""
        db, run_id, trial_id, rungroup_id = populated_db
        # 2 hits
        for _ in range(2):
            eid = db.log_event("ts", run_id, trial_id, rungroup_id, 20)
        # 1 indexed
        db.log_experiment(
            event_id=eid, run_id=run_id,
            beam={"direction": (0, 0, 1), "wavelength": 1.0},
            detector={"distance": 100},
            crystal={
                "unit_cell": (50, 60, 70, 90, 90, 90),
                "space_group": "P 1",
                "orientation_matrix": [[1,0,0],[0,1,0],[0,0,1]],
                "trial_id": trial_id,
            },
        )
        stats = db.stage_stats(trial_id, rungroup_id)
        assert stats["n_indexed"] == 1
        assert stats["index_rate"] > 0
