"""Shared pytest fixtures."""
import pytest
from xfel.db.xfel_db import XFELDatabase


@pytest.fixture()
def db():
    """In-memory SQLite database with full cctbx.xfel schema."""
    return XFELDatabase(backend="sqlite", db_path=":memory:")


@pytest.fixture()
def populated_db(db):
    """DB with one run / trial / rungroup already created."""
    run_id      = db.create_run("test_r0001", path="/data/test_r0001.xtc")
    trial_id    = db.create_trial(trial_number=0, d_min=1.8)
    rungroup_id = db.create_rungroup(format="cbf")
    db.link_trial_rungroup(trial_id, rungroup_id)
    db.link_rungroup_run(rungroup_id, run_id)
    return db, run_id, trial_id, rungroup_id
