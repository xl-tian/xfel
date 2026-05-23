"""
SQLite-backed workflow orchestration database.

Replaces the MySQL/Spin microservices infrastructure described in Section 2.4
of the paper with a portable SQLite implementation.  Tracks runs, tags,
trials, image-level processing results, and worker commits – mirroring the
schema used by cctbx.xfel.

The MySQL instance in the paper handled ~8000 transactions/second during live
analysis.  SQLite is sufficient for simulations and single-node experiments.
"""

import sqlite3
import time
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from .pipeline import Stage, ImageResult


_CREATE_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS runs (
    run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT    NOT NULL UNIQUE,
    status     TEXT    NOT NULL DEFAULT 'pending',
    n_images   INTEGER NOT NULL DEFAULT 0,
    created_at REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS tags (
    tag_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id  INTEGER NOT NULL REFERENCES runs(run_id),
    name    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS trials (
    trial_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER NOT NULL REFERENCES runs(run_id),
    parameters TEXT    NOT NULL DEFAULT '{}',
    created_at REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS image_results (
    result_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id          INTEGER NOT NULL REFERENCES trials(trial_id),
    image_id          INTEGER NOT NULL,
    rank              INTEGER NOT NULL,
    success           INTEGER NOT NULL DEFAULT 0,
    stages_completed  TEXT    NOT NULL DEFAULT '[]',
    stage_times_json  TEXT    NOT NULL DEFAULT '{}',
    committed_at      REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_image_trial ON image_results(trial_id, image_id);

CREATE TABLE IF NOT EXISTS pipeline_summary (
    summary_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id     INTEGER NOT NULL REFERENCES trials(trial_id),
    stage        TEXT    NOT NULL,
    n_attempted  INTEGER NOT NULL DEFAULT 0,
    n_succeeded  INTEGER NOT NULL DEFAULT 0,
    mean_time_s  REAL    NOT NULL DEFAULT 0.0,
    updated_at   REAL    NOT NULL
);
"""


class WorkflowDB:
    """
    Lightweight workflow orchestration database.

    Thread-safe via SQLite WAL mode.  For `:memory:` databases a single
    persistent connection is kept (SQLite in-memory databases are per-connection,
    so each new `connect(":memory:")` call would give an empty database).

    Mirrors the MySQL database described in Section 2.4, providing:
      - run / tag / trial management (pipeline management, Section 2.2)
      - per-image result storage (worker commits)
      - pipeline-stage aggregates for GUI display
    """

    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self._in_memory = (db_path == ":memory:")
        self._persistent_conn: Optional[sqlite3.Connection] = None

        if self._in_memory:
            self._persistent_conn = sqlite3.connect(
                ":memory:", check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
            self._persistent_conn.executescript(_CREATE_SCHEMA)
        else:
            self._init_db()

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(_CREATE_SCHEMA)

    @contextmanager
    def _connect(self):
        if self._in_memory:
            conn = self._persistent_conn
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Run management
    # ------------------------------------------------------------------

    def create_run(self, name: str, n_images: int, tags: list[str] = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO runs (name, n_images, created_at) VALUES (?,?,?)",
                (name, n_images, time.time()),
            )
            run_id = cur.lastrowid
            for tag in (tags or []):
                conn.execute(
                    "INSERT INTO tags (run_id, name) VALUES (?,?)",
                    (run_id, tag),
                )
        return run_id

    def update_run_status(self, run_id: int, status: str):
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET status=? WHERE run_id=?", (status, run_id))

    def get_run(self, run_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list_runs(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Trial management
    # ------------------------------------------------------------------

    def create_trial(self, run_id: int, parameters: dict = None) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO trials (run_id, parameters, created_at) VALUES (?,?,?)",
                (run_id, json.dumps(parameters or {}), time.time()),
            )
            return cur.lastrowid

    def get_trial(self, trial_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trials WHERE trial_id=?", (trial_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Worker commits  (the hot path — up to 8000 tx/s in the real system)
    # ------------------------------------------------------------------

    def commit_results(self, trial_id: int, results: list[ImageResult]):
        """
        Batch-commit a list of image results to the database.

        Uses a single INSERT transaction, mirroring the LAST_INSERT_ID()
        optimisation described in Section 3.3 of the paper.
        """
        rows = []
        for r in results:
            rows.append((
                trial_id,
                r.image_id,
                r.rank,
                int(r.success),
                json.dumps([s.value for s in r.stages_completed]),
                json.dumps({s.value: t for s, t in r.stage_times.items()}),
                time.time(),
            ))
        with self._connect() as conn:
            conn.executemany(
                """INSERT INTO image_results
                   (trial_id, image_id, rank, success,
                    stages_completed, stage_times_json, committed_at)
                   VALUES (?,?,?,?,?,?,?)""",
                rows,
            )

    def commit_result(self, trial_id: int, result: ImageResult):
        """Commit a single image result (convenience wrapper)."""
        self.commit_results(trial_id, [result])

    # ------------------------------------------------------------------
    # Aggregation queries  (displayed in the cctbx.xfel GUI)
    # ------------------------------------------------------------------

    def stage_summary(self, trial_id: int) -> list[dict]:
        """Return per-stage counts and mean times for a trial."""
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT
                    stage_times_json,
                    stages_completed,
                    success
                FROM image_results WHERE trial_id=?
            """, (trial_id,)).fetchall()

        counts: dict[str, dict] = {}
        for row in rows:
            completed = json.loads(row["stages_completed"])
            times = json.loads(row["stage_times_json"])
            for stage_val in completed:
                if stage_val not in counts:
                    counts[stage_val] = {"n": 0, "total_time": 0.0}
                counts[stage_val]["n"] += 1
                counts[stage_val]["total_time"] += times.get(stage_val, 0.0)

        return [
            {
                "stage": stage,
                "n_attempted": d["n"],
                "mean_time_s": d["total_time"] / d["n"] if d["n"] else 0,
            }
            for stage, d in counts.items()
        ]

    def success_rate(self, trial_id: int) -> float:
        """Fraction of images that completed all pipeline stages."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(success) as succeeded
                FROM image_results WHERE trial_id=?
            """, (trial_id,)).fetchone()
        total = row["total"] or 0
        if total == 0:
            return 0.0
        return row["succeeded"] / total

    def worker_stats(self, trial_id: int) -> list[dict]:
        """Per-rank image counts for load-balance analysis."""
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT rank, COUNT(*) as n_images
                FROM image_results WHERE trial_id=?
                GROUP BY rank ORDER BY rank
            """, (trial_id,)).fetchall()
        return [dict(r) for r in rows]

    def delay_histogram(self, trial_id: int, bins: int = 50) -> dict:
        """
        Return histogram data for processing delay.

        In the real system the 'delay' is time from data collection to first
        processing step completion (Fig. 8 of the paper).  In simulation we
        use the stage_start time of INIT as a proxy for arrival time.
        """
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT committed_at FROM image_results WHERE trial_id=?
            """, (trial_id,)).fetchall()

        if not rows:
            return {"counts": [], "edges": []}

        times = [r["committed_at"] for r in rows]
        min_t = min(times)
        delays = [t - min_t for t in times]

        import numpy as _np
        if len(set(delays)) < 2:
            # All events committed at the same time — return a trivial histogram
            return {"counts": [len(delays)], "edges": [0.0, 1.0]}
        counts, edges = _np.histogram(delays, bins=bins)
        return {
            "counts": counts.tolist(),
            "edges": edges.tolist(),
        }
