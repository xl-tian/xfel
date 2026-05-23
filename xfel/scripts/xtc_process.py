"""
Main entry point — mirrors cctbx.xfel.xtc_process.

Run with mpirun::

    # LCLS XTC data:
    mpirun -n 64 python -m xfel.scripts.xtc_process \\
        --experiment mfxp17218 --run 42 \\
        --trial 1 --rungroup 1 \\
        --db-backend mysql \\
        --hit-threshold 16 \\
        --d-min 1.8 \\
        --space-group "P 21 21 21"

    # Local CBF files (no LCLS access needed):
    mpirun -n 4 python -m xfel.scripts.xtc_process \\
        --files "/data/crystals/*.cbf" \\
        --trial 1 --rungroup 1 \\
        --db-backend sqlite --db-path workflow.db

Environment variables used (MySQL mode):
    XFEL_DB_HOST, XFEL_DB_PORT, XFEL_DB_NAME,
    XFEL_DB_USER, XFEL_DB_PASSWORD
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  rank=%(rank)-3s  %(levelname)-8s  %(message)s",
    defaults={"rank": "?"},
)
logger = logging.getLogger(__name__)


def _rank_filter(rank: int):
    """Inject rank into all log records from this process."""
    old_factory = logging.getLogRecordFactory()
    def factory(*args, **kwargs):
        r = old_factory(*args, **kwargs)
        r.rank = rank
        return r
    logging.setLogRecordFactory(factory)


def main(argv=None):
    args = _parse_args(argv)

    try:
        from mpi4py import MPI  # type: ignore
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    except ImportError:
        comm = None
        rank = 0

    _rank_filter(rank)

    # ------------------------------------------------------------------
    # Open database (rank 0 only — avoids connection storms)
    # ------------------------------------------------------------------
    db = None
    run_id = args.run_id
    if rank == 0:
        from xfel.db.xfel_db import XFELDatabase
        db_kwargs = {}
        if args.db_backend == "mysql":
            db_kwargs = {
                "host": os.environ.get("XFEL_DB_HOST", "127.0.0.1"),
                "port": int(os.environ.get("XFEL_DB_PORT", "55006")),
                "database": os.environ.get("XFEL_DB_NAME", "mydb"),
                "user": os.environ.get("XFEL_DB_USER", "p175-user"),
                "password": os.environ.get("XFEL_DB_PASSWORD", ""),
            }
        else:
            db_kwargs = {"db_path": args.db_path}

        db = XFELDatabase(backend=args.db_backend, **db_kwargs)

        run_name = (
            f"{args.experiment}_r{args.run:04d}" if args.experiment
            else f"local_{int(time.time())}"
        )
        if run_id is None:
            existing = db.get_run_by_name(run_name)
            run_id = existing["id"] if existing else db.create_run(run_name)

        logger.info(
            "DB ready (backend=%s), run_id=%d, trial=%d, rungroup=%d",
            args.db_backend, run_id, args.trial, args.rungroup,
        )

    # Broadcast run_id to all ranks
    if comm:
        run_id = comm.bcast(run_id, root=0)

    # ------------------------------------------------------------------
    # Image source
    # ------------------------------------------------------------------
    from xfel.io.image_reader import open_images

    if args.experiment:
        image_source = open_images(
            experiment=args.experiment,
            run=args.run,
            detector_address=args.detector_address,
            max_events=args.max_events,
        )
    else:
        patterns = args.files.split(",")
        image_source = open_images(paths=patterns, max_events=args.max_events)

    # ------------------------------------------------------------------
    # Processor factory (called once per worker rank)
    # ------------------------------------------------------------------
    from xfel.pipeline.processor import DIALSProcessor

    phil_str = ""
    if args.phil_file:
        with open(args.phil_file) as f:
            phil_str = f.read()

    def processor_factory():
        return DIALSProcessor(
            phil_str=phil_str,
            hit_threshold=args.hit_threshold,
            space_group=args.space_group,
            unit_cell=tuple(args.unit_cell) if args.unit_cell else None,
        )

    # ------------------------------------------------------------------
    # Result handler (rank 0)
    # ------------------------------------------------------------------
    counters = {"n_events": 0, "n_hits": 0, "n_indexed": 0}

    def on_result(result):
        from xfel.pipeline.processor import ProcessingResult
        counters["n_events"] += 1

        if db:
            event_id = db.log_event(
                timestamp=result.timestamp,
                run_id=run_id,
                trial_id=args.trial,
                rungroup_id=args.rungroup,
                n_strong=result.n_strong,
            )

        if result.is_hit:
            counters["n_hits"] += 1

        if result.indexed and db:
            counters["n_indexed"] += 1
            db.log_experiment(
                event_id=event_id,
                run_id=run_id,
                beam={
                    "direction": (0.0, 0.0, 1.0),
                    "wavelength": args.wavelength or 1.0,
                },
                detector={"distance": None},
                crystal={
                    "unit_cell": result.unit_cell,
                    "space_group": result.space_group,
                    "orientation_matrix": result.orientation_matrix,
                    "trial_id": args.trial,
                },
            )

        if counters["n_events"] % 100 == 0:
            logger.info(
                "Progress: %d events, %d hits (%.0f%%), %d indexed",
                counters["n_events"],
                counters["n_hits"],
                100 * counters["n_hits"] / max(counters["n_events"], 1),
                counters["n_indexed"],
            )

    # ------------------------------------------------------------------
    # MPI dispatch
    # ------------------------------------------------------------------
    from xfel.mpi.client_server import run_client_server, run_striped

    if comm and comm.Get_size() > 1:
        if args.mpi_mode == "client_server":
            run_client_server(
                image_source=image_source if rank == 0 else iter([]),
                processor_factory=processor_factory,
                on_result=on_result if rank == 0 else lambda r: None,
                comm=comm,
            )
        else:
            run_striped(
                image_source=image_source,
                processor_factory=processor_factory,
                on_result=on_result,
                comm=comm,
            )
    else:
        # Single-process fallback
        proc = processor_factory()
        for imageset, meta in image_source:
            result = proc.process(imageset, meta)
            on_result(result)

    if rank == 0:
        logger.info(
            "Done. events=%d  hits=%d  indexed=%d",
            counters["n_events"], counters["n_hits"], counters["n_indexed"],
        )
        if db:
            stats = db.stage_stats(args.trial, args.rungroup)
            logger.info("DB stats: %s", stats)


def _parse_args(argv):
    p = argparse.ArgumentParser(
        description="cctbx.xfel real pipeline — spotfinding → indexing → "
                    "refinement → integration with MySQL and MPI"
    )

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--experiment", help="LCLS experiment name (e.g. mfxp17218)")
    src.add_argument("--files", help="Glob pattern(s) for local CBF/HDF5 files "
                     "(comma-separated)")

    p.add_argument("--run", type=int, default=0,
                   help="LCLS run number (required with --experiment)")
    p.add_argument("--run-id", dest="run_id", type=int, default=None,
                   help="Override database run id")
    p.add_argument("--detector-address", default=None,
                   help="psana detector address")
    p.add_argument("--max-events", type=int, default=None,
                   help="Process at most N images")

    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--rungroup", type=int, default=0)

    p.add_argument("--db-backend", choices=["sqlite", "mysql"], default="sqlite")
    p.add_argument("--db-path", default=":memory:",
                   help="SQLite database path (sqlite backend only)")

    p.add_argument("--phil-file", default=None,
                   help="PHIL parameter file for DIALS algorithms")
    p.add_argument("--hit-threshold", type=int, default=16,
                   help="Min strong spots to attempt indexing (default: 16)")
    p.add_argument("--space-group", default=None)
    p.add_argument("--unit-cell", type=float, nargs=6, default=None,
                   metavar=("A", "B", "C", "ALPHA", "BETA", "GAMMA"))
    p.add_argument("--d-min", type=float, default=None)
    p.add_argument("--wavelength", type=float, default=None)

    p.add_argument(
        "--mpi-mode", choices=["client_server", "striped"], default="client_server",
        help="client_server (default): rank 0 distributes work. "
             "striped: each rank processes every N-th event."
    )

    return p.parse_args(argv)


if __name__ == "__main__":
    main()
