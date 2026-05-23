"""
Main simulation runner for the XFEL Superfacility workflow.

Ties together all components:
  - ExperimentSimulator / DataMover  (Section 2.1)
  - MPISimulator                     (Section 2.3, Fig. 4)
  - WorkflowDB                       (Section 2.4)
  - Weather plots                    (Fig. 7)
  - Scaling analysis                 (Fig. 5, 6)

Run from the command line:

    python -m xfel.simulate --help
    python -m xfel.simulate --experiment LV95 --n-ranks 8 --n-images 200
"""

import argparse
import time
import json
from pathlib import Path

import numpy as np

from .pipeline import LV95_CONFIG, P175_CONFIG, ExperimentConfig
from .worker import MPISimulator, throughput_per_image
from .weather_plot import build_weather_plot, compare_weather_plots
from .database import WorkflowDB
from .scaling import (
    run_scaling_study, plot_scaling,
    plot_timing_distribution, print_scaling_table,
)
from .data_mover import DataMover, ExperimentRun, ExperimentSimulator


def run_experiment(
    config: ExperimentConfig,
    n_ranks: int,
    n_images: int,
    output_dir: Path,
    db_path: str = ":memory:",
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run one full simulated experiment and generate all output artefacts.

    Returns a summary dict with statistics matching those reported in the paper.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Experiment: {config.name}")
        print(f"  MPI ranks: {n_ranks}  (1 producer + {n_ranks-1} workers)")
        print(f"  Images:    {n_images:,}")
        print(f"{'='*60}")

    # ------------------------------------------------------------------
    # 1. Workflow database setup
    # ------------------------------------------------------------------
    db = WorkflowDB(db_path)
    run_id = db.create_run(
        name=f"{config.name}_sim",
        n_images=n_images,
        tags=["batch1", config.name.lower()],
    )
    trial_id = db.create_trial(
        run_id,
        parameters={
            "n_ranks": n_ranks,
            "spot_finding_success": config.spot_finding_success,
            "indexing_success": config.indexing_success,
            "seed": seed,
        },
    )
    db.update_run_status(run_id, "processing")

    # ------------------------------------------------------------------
    # 2. MPI producer/consumer simulation
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[1/4] Running MPI producer/consumer simulation...")

    sim = MPISimulator(config, n_ranks=n_ranks, n_images=n_images, seed=seed)
    t0 = time.perf_counter()
    results, wall_s = sim.run()
    elapsed = time.perf_counter() - t0

    if verbose:
        print(f"      Done in {elapsed:.2f}s real-time  "
              f"({wall_s:.2f}s simulator wall-clock)")

    # ------------------------------------------------------------------
    # 3. Commit to database
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[2/4] Committing {len(results):,} results to database...")
    db.commit_results(trial_id, results)
    db.update_run_status(run_id, "complete")

    # ------------------------------------------------------------------
    # 4. Generate computational weather plot
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[3/4] Generating computational weather plot...")
    weather_path = output_dir / f"{config.name}_weather_plot.png"
    fig, ax = build_weather_plot(
        results, n_ranks,
        title=f"{config.name}: Computational Weather Plot ({n_ranks} ranks)",
    )
    fig.savefig(weather_path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    if verbose:
        print(f"      Saved → {weather_path}")

    # ------------------------------------------------------------------
    # 5. Generate timing distribution plot
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[4/4] Generating timing distribution plot...")
    timing_path = output_dir / f"{config.name}_timing_distribution.png"
    fig, _ = plot_timing_distribution(
        results,
        title=f"{config.name}: Processing Time Distribution",
        output_path=str(timing_path),
    )
    plt.close(fig)
    if verbose:
        print(f"      Saved → {timing_path}")

    # ------------------------------------------------------------------
    # 6. Collect statistics
    # ------------------------------------------------------------------
    from .pipeline import Stage, stage_statistics

    stats = {
        "experiment": config.name,
        "n_ranks": n_ranks,
        "n_images": n_images,
        "n_successful": sum(1 for r in results if r.success),
        "overall_success_rate": db.success_rate(trial_id),
        "avg_time_per_image_s": throughput_per_image(results),
        "real_elapsed_s": elapsed,
        "per_stage": {
            s.value: stage_statistics(results, s)
            for s in Stage
        },
        "worker_stats": db.worker_stats(trial_id),
        "stage_summary": db.stage_summary(trial_id),
    }

    # Save stats as JSON
    stats_path = output_dir / f"{config.name}_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    if verbose:
        _print_summary(stats)

    return stats


def run_scaling_experiment(
    config: ExperimentConfig,
    rank_counts: list[int],
    images_per_rank: int,
    output_dir: Path,
    seed: int = 42,
    verbose: bool = True,
):
    """Run weak-scaling study and generate Fig. 5-style plot."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Weak scaling study: {config.name}")
        print(f"  Ranks:  {rank_counts}")
        print(f"  Images/rank: {images_per_rank}")
        print(f"{'='*60}")

    scaling_data = run_scaling_study(
        config, rank_counts, images_per_rank=images_per_rank, seed=seed)

    if verbose:
        print_scaling_table(scaling_data)

    plot_path = output_dir / f"{config.name}_scaling.png"
    import matplotlib.pyplot as plt
    fig, _ = plot_scaling(
        scaling_data,
        title=f"{config.name}: Weak Scaling Study",
        output_path=str(plot_path),
    )
    plt.close(fig)
    if verbose:
        print(f"\nScaling plot saved → {plot_path}")

    return scaling_data


def run_weather_comparison(
    config: ExperimentConfig,
    output_dir: Path,
    n_images: int = 80,
    n_ranks: int = 6,
    seed: int = 42,
    verbose: bool = True,
):
    """
    Reproduce Fig. 7 of the paper: three-panel weather plot comparison.

    Scenarios:
      Left:   MPI-bound (small job, extra communication overhead emulated)
      Centre: I/O-bound  (larger init/IO time sigma)
      Right:  Optimised  (standard config — DataWarp-equivalent)
    """
    import copy
    import matplotlib.pyplot as plt
    output_dir.mkdir(parents=True, exist_ok=True)

    # Scenario 1: MPI-bound – high communication overhead (many short images)
    mpi_config = copy.deepcopy(config)
    mpi_config.name = "MPI-bound"
    mpi_config.init_time_mu = -3.0    # fast computation → dominated by MPI wait
    mpi_config.init_time_sigma = 0.3

    # Scenario 2: I/O-bound – slow/contended Lustre (high init time variance)
    io_config = copy.deepcopy(config)
    io_config.name = "I/O-bound"
    io_config.init_time_mu = 1.5      # slow I/O
    io_config.init_time_sigma = 1.5   # very variable

    # Scenario 3: Optimised – DataWarp burst-buffer (fast, consistent I/O)
    opt_config = copy.deepcopy(config)
    opt_config.name = "Optimised"
    # Keep defaults (fast I/O, good compute balance)

    scenarios = []
    for cfg in [mpi_config, io_config, opt_config]:
        sim = MPISimulator(cfg, n_ranks=n_ranks, n_images=n_images, seed=seed)
        res, _ = sim.run()
        scenarios.append((cfg.name, res, n_ranks))
        if verbose:
            print(f"  Ran scenario: {cfg.name}")

    fig, axes = compare_weather_plots(
        scenarios,
        title=f"Fig. 7 Reproduction: Weather Plot Comparison ({config.name})",
    )
    out_path = output_dir / f"{config.name}_weather_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if verbose:
        print(f"\nWeather comparison plot saved → {out_path}")

    return fig


def _print_summary(stats: dict):
    """Print a human-readable experiment summary."""
    print(f"\n{'─'*55}")
    print(f"  Results for {stats['experiment']}")
    print(f"{'─'*55}")
    print(f"  Total images:          {stats['n_images']:>10,}")
    print(f"  Fully successful:      {stats['n_successful']:>10,}  "
          f"({100*stats['overall_success_rate']:.1f}%)")
    print(f"  Avg time/image (sim):  {stats['avg_time_per_image_s']:>10.3f} s")
    print(f"  Real elapsed:          {stats['real_elapsed_s']:>10.2f} s")
    print()
    print(f"  {'Stage':<20}  {'Count':>8}  {'Mean (s)':>10}  {'P95 (s)':>10}")
    print(f"  {'─'*20}  {'─'*8}  {'─'*10}  {'─'*10}")
    for stage_val, st in stats["per_stage"].items():
        if not st:
            continue
        print(f"  {stage_val:<20}  {st['count']:>8,}  "
              f"{st['mean']:>10.3f}  {st['p95']:>10.3f}")

    print(f"\n  Worker load balance:")
    for w in stats["worker_stats"]:
        print(f"    Rank {w['rank']}: {w['n_images']:,} images")


def main():
    parser = argparse.ArgumentParser(
        description="XFEL Superfacility workflow simulation (arXiv:2106.11469)"
    )
    parser.add_argument(
        "--experiment", choices=["LV95", "P175", "both"], default="P175",
        help="Experiment to simulate (default: P175)"
    )
    parser.add_argument(
        "--n-ranks", type=int, default=8,
        help="Total MPI rank count including producer (default: 8)"
    )
    parser.add_argument(
        "--n-images", type=int, default=200,
        help="Number of images to simulate (default: 200)"
    )
    parser.add_argument(
        "--scaling", action="store_true",
        help="Run weak-scaling study (Fig. 5)"
    )
    parser.add_argument(
        "--weather-comparison", action="store_true",
        help="Generate three-panel weather comparison (Fig. 7)"
    )
    parser.add_argument(
        "--images-per-rank", type=int, default=30,
        help="Images per worker rank for scaling study (default: 30)"
    )
    parser.add_argument(
        "--output-dir", default="results",
        help="Output directory for plots and stats (default: results/)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    experiments = []
    if args.experiment in ("LV95", "both"):
        experiments.append(LV95_CONFIG)
    if args.experiment in ("P175", "both"):
        experiments.append(P175_CONFIG)

    for config in experiments:
        # Main simulation run
        run_experiment(
            config=config,
            n_ranks=args.n_ranks,
            n_images=args.n_images,
            output_dir=output_dir,
            seed=args.seed,
        )

        # Optional: scaling study
        if args.scaling:
            rank_counts = [2, 4, 8, 16, 32]
            rank_counts = [r for r in rank_counts if r <= args.n_ranks * 4]
            run_scaling_experiment(
                config=config,
                rank_counts=rank_counts,
                images_per_rank=args.images_per_rank,
                output_dir=output_dir,
                seed=args.seed,
            )

        # Optional: weather comparison
        if args.weather_comparison:
            run_weather_comparison(
                config=config,
                output_dir=output_dir,
                n_images=min(args.n_images, 120),
                n_ranks=min(args.n_ranks, 8),
                seed=args.seed,
            )


if __name__ == "__main__":
    main()
