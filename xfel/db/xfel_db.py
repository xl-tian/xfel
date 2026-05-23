"""
cctbx.xfel-compatible workflow database interface.

Mirrors the Python API from cctbx_project/xfel/ui/db/xfel_db.py but works
against either a local MySQL (via docker-compose) or SQLite (for tests).

Table names and column names are verbatim from schema.sql.

Key operations:
  - create_run / get_run / tag_run
  - create_trial / get_trial
  - create_rungroup / link_trial_rungroup
  - log_event          — one row per diffraction image processed
  - log_experiment     — beam + detector + crystal geometry per indexed image
  - stage_stats        — real-time aggregates (displayed in the cctbx.xfel GUI)
"""

from __future__ import annotations

from typing import Optional
from .connection import DBConnection


class XFELDatabase:
    """
    Workflow orchestration database.

    Matches the cctbx.xfel schema exactly so that dumps from this system
    can be loaded into the real NERSC MySQL instance.

    Parameters
    ----------
    backend : "sqlite" | "mysql"
    **kwargs : forwarded to DBConnection
    """

    def __init__(self, backend: str = "sqlite", **kwargs):
        self.db = DBConnection(backend=backend, **kwargs)

    # ------------------------------------------------------------------
    # Run management
    # ------------------------------------------------------------------

    def create_run(self, run_name: str, path: Optional[str] = None) -> int:
        return self.db.lastrowid(
            "INSERT INTO run (run, path) VALUES (?, ?)",
            (run_name, path),
        )

    def get_run(self, run_id: int) -> Optional[dict]:
        rows = self.db.execute("SELECT * FROM run WHERE id = ?", (run_id,))
        return rows[0] if rows else None

    def get_run_by_name(self, name: str) -> Optional[dict]:
        rows = self.db.execute("SELECT * FROM run WHERE run = ?", (name,))
        return rows[0] if rows else None

    def list_runs(self) -> list[dict]:
        return self.db.execute("SELECT * FROM run ORDER BY id DESC")

    # ------------------------------------------------------------------
    # Tag management
    # ------------------------------------------------------------------

    def create_tag(self, name: str, comment: str = "") -> int:
        return self.db.lastrowid(
            "INSERT INTO tag (name, comment) VALUES (?, ?)",
            (name, comment),
        )

    def tag_run(self, run_id: int, tag_id: int):
        self.db.execute(
            "INSERT OR IGNORE INTO run_tag (run_id, tag_id) VALUES (?, ?)",
            (run_id, tag_id),
        )

    # ------------------------------------------------------------------
    # Trial management
    # ------------------------------------------------------------------

    def create_trial(
        self,
        trial_number: int,
        target_phil_str: str = "",
        d_min: Optional[float] = None,
        comment: str = "",
    ) -> int:
        return self.db.lastrowid(
            "INSERT INTO trial (trial, active, target_phil_str, d_min, comment) "
            "VALUES (?, 1, ?, ?, ?)",
            (trial_number, target_phil_str, d_min, comment),
        )

    def get_trial(self, trial_id: int) -> Optional[dict]:
        rows = self.db.execute("SELECT * FROM trial WHERE id = ?", (trial_id,))
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Rungroup management
    # ------------------------------------------------------------------

    def create_rungroup(
        self,
        config_str: str = "",
        detector_address: str = "",
        format: str = "cbf",
        two_theta_low: Optional[float] = None,
        two_theta_high: Optional[float] = None,
    ) -> int:
        return self.db.lastrowid(
            "INSERT INTO rungroup "
            "(active, open, config_str, format, detector_address, "
            " two_theta_low, two_theta_high) "
            "VALUES (1, 1, ?, ?, ?, ?, ?)",
            (config_str, format, detector_address, two_theta_low, two_theta_high),
        )

    def link_trial_rungroup(self, trial_id: int, rungroup_id: int):
        self.db.execute(
            "INSERT OR IGNORE INTO trial_rungroup (trial_id, rungroup_id) "
            "VALUES (?, ?)",
            (trial_id, rungroup_id),
        )

    def link_rungroup_run(self, rungroup_id: int, run_id: int):
        self.db.execute(
            "INSERT OR IGNORE INTO rungroup_run (rungroup_id, run_id) VALUES (?, ?)",
            (rungroup_id, run_id),
        )

    # ------------------------------------------------------------------
    # Event logging  (one row per diffraction image / XTC event)
    # ------------------------------------------------------------------

    def log_event(
        self,
        timestamp: str,
        run_id: int,
        trial_id: int,
        rungroup_id: int,
        n_strong: int,
        two_theta_low: Optional[float] = None,
        two_theta_high: Optional[float] = None,
    ) -> int:
        """
        Insert one event row.  Returns the new event id.

        n_strong is the number of Bragg spots found by DIALS spotfinding —
        the primary hit-finding metric used by the cctbx.xfel GUI.
        """
        return self.db.lastrowid(
            "INSERT INTO event "
            "(timestamp, run_id, trial_id, rungroup_id, n_strong, "
            " two_theta_low, two_theta_high) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (timestamp, run_id, trial_id, rungroup_id, n_strong,
             two_theta_low, two_theta_high),
        )

    def log_events_batch(self, rows: list[tuple]):
        """
        Batch-insert event rows in a single transaction.

        Each tuple: (timestamp, run_id, trial_id, rungroup_id, n_strong,
                     two_theta_low, two_theta_high)

        Mirrors the LAST_INSERT_ID() batch optimisation from §3.3 — reduces
        commit time from >1 h (row-by-row) to ~0.07 s (single transaction).
        """
        self.db.executemany(
            "INSERT INTO event "
            "(timestamp, run_id, trial_id, rungroup_id, n_strong, "
            " two_theta_low, two_theta_high) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            rows,
        )

    # ------------------------------------------------------------------
    # Experiment / geometry logging  (indexed images only)
    # ------------------------------------------------------------------

    def log_experiment(
        self,
        event_id: int,
        run_id: int,
        beam: dict,
        detector: dict,
        crystal: Optional[dict] = None,
    ) -> int:
        """
        Store beam, detector, (optionally) crystal geometry for one indexed image.

        beam    : {"direction": (x,y,z), "wavelength": Å, "attenuation": None}
        detector: {"metrology": str, "distance": mm}
        crystal : {"orientation_matrix": 3x3 list, "unit_cell": (a,b,c,α,β,γ),
                   "space_group": str}
        Returns experiment.id.
        """
        beam_id = self.db.lastrowid(
            "INSERT INTO beam (direction_1, direction_2, direction_3, wavelength, attenuation) "
            "VALUES (?, ?, ?, ?, ?)",
            (*beam["direction"], beam["wavelength"], beam.get("attenuation")),
        )
        det_id = self.db.lastrowid(
            "INSERT INTO detector (metrology, distance) VALUES (?, ?)",
            (detector.get("metrology", ""), detector.get("distance")),
        )
        imgset_id = self.db.lastrowid("INSERT INTO imageset (id) VALUES (NULL)", ())

        crystal_id = crystal_cell_id = None
        if crystal:
            cell = crystal["unit_cell"]
            cell_id = self.db.lastrowid(
                "INSERT INTO cell "
                "(cell_a, cell_b, cell_c, cell_alpha, cell_beta, cell_gamma, "
                " lookup_symbol, trial_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (*cell[:6], crystal.get("space_group", "P1"),
                 crystal.get("trial_id")),
            )
            om = crystal.get("orientation_matrix", [[1,0,0],[0,1,0],[0,0,1]])
            flat = [om[r][c] for r in range(3) for c in range(3)]
            crystal_id = self.db.lastrowid(
                "INSERT INTO crystal "
                "(ori_1,ori_2,ori_3,ori_4,ori_5,ori_6,ori_7,ori_8,ori_9,cell_id) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (*flat, cell_id),
            )
            crystal_cell_id = cell_id

        exp_id = self.db.lastrowid(
            "INSERT INTO experiment "
            "(beam_id, imageset_id, detector_id, crystal_id, crystal_cell_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (beam_id, imgset_id, det_id, crystal_id, crystal_cell_id),
        )
        self.db.execute(
            "INSERT OR IGNORE INTO imageset_event "
            "(imageset_id, event_id, event_run_id) VALUES (?, ?, ?)",
            (imgset_id, event_id, run_id),
        )
        return exp_id

    # ------------------------------------------------------------------
    # Aggregation queries  (cctbx.xfel GUI statistics)
    # ------------------------------------------------------------------

    def stage_stats(self, trial_id: int, rungroup_id: int) -> dict:
        """
        Return hit-finding and indexing statistics for the cctbx.xfel GUI.

        Mirrors what the real GUI polls every few seconds during a beamtime.
        """
        rows = self.db.execute(
            "SELECT COUNT(*) AS n_events, "
            "       SUM(CASE WHEN n_strong >= 16 THEN 1 ELSE 0 END) AS n_hits, "
            "       AVG(n_strong) AS avg_n_strong "
            "FROM event WHERE trial_id = ? AND rungroup_id = ?",
            (trial_id, rungroup_id),
        )
        totals = rows[0] if rows else {}

        indexed = self.db.execute(
            "SELECT COUNT(*) AS n_indexed FROM experiment e "
            "JOIN imageset_event ie ON ie.imageset_id = e.imageset_id "
            "JOIN event ev ON ev.id = ie.event_id "
            "WHERE ev.trial_id = ? AND ev.rungroup_id = ? "
            "AND e.crystal_id IS NOT NULL",
            (trial_id, rungroup_id),
        )
        n_indexed = (indexed[0].get("n_indexed") or 0) if indexed else 0

        n_events = totals.get("n_events") or 0
        n_hits   = totals.get("n_hits")   or 0
        return {
            "n_events":    int(n_events),
            "n_hits":      int(n_hits),
            "hit_rate":    n_hits / n_events if n_events else 0.0,
            "n_indexed":   int(n_indexed),
            "index_rate":  n_indexed / n_hits if n_hits else 0.0,
            "avg_n_strong": float(totals.get("avg_n_strong") or 0),
        }

    def run_stats(self, run_id: int) -> dict:
        """Per-run summary — used for load-balance monitoring across MPI ranks."""
        rows = self.db.execute(
            "SELECT COUNT(*) AS n_events, "
            "       SUM(CASE WHEN n_strong >= 16 THEN 1 ELSE 0 END) AS n_hits "
            "FROM event WHERE run_id = ?",
            (run_id,),
        )
        r = rows[0] if rows else {}
        return {
            "n_events": int(r.get("n_events") or 0),
            "n_hits":   int(r.get("n_hits")   or 0),
        }
