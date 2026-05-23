"""
Scaling analysis for the XFEL MPI pipeline.

Reproduces the weak-scaling study shown in Fig. 5 of the paper:
  "The average time to process an image remains constant with the number
   of MPI ranks used."

Provides tools to:
  - Run the pipeline at different rank counts and measure throughput
  - Compute ideal (perfect) weak scaling as a baseline
  - Plot average wall-clock per image vs. number of ranks
  - Compute scaling efficiency
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Optional

from .pipeline import ExperimentConfig, Stage, STAGE_COLORS, STAGE_LABELS
from .worker import MPISimulator, throughput_per_image


def run_scaling_study(
    config: ExperimentConfig,
    rank_counts: list[int],
    images_per_rank: int = 50,
    seed: int = 42,
) -> dict[int, dict]:
    """
    Run the pipeline for each rank count and record timing statistics.

    Uses *weak scaling*: images_per_rank is held constant so total work grows
    linearly with the number of ranks.  Ideal weak scaling gives a constant
    average processing time per image regardless of rank count.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment parameters.
    rank_counts : list[int]
        List of total MPI rank counts to sweep (must be >= 2).
    images_per_rank : int
        Images processed per worker rank (total = (n_ranks-1) * images_per_rank).
    seed : int

    Returns
    -------
    dict mapping n_ranks → stats dict with keys:
        n_ranks, n_images, wall_s, avg_time_per_image_s,
        per_stage_mean, efficiency
    """
    results_by_rank: dict[int, dict] = {}

    for n_ranks in rank_counts:
        n_workers = n_ranks - 1
        n_images = n_workers * images_per_rank

        sim = MPISimulator(config, n_ranks=n_ranks, n_images=n_images, seed=seed)
        results, wall_s = sim.run()

        avg = throughput_per_image(results)

        # Per-stage mean times (simulation scale, seconds)
        per_stage: dict[str, float] = {}
        for stage in Stage:
            times = [r.stage_times[stage]
                     for r in results if stage in r.stage_times]
            per_stage[stage.value] = float(np.mean(times)) if times else 0.0

        results_by_rank[n_ranks] = {
            "n_ranks": n_ranks,
            "n_images": n_images,
            "wall_s": wall_s,
            "avg_time_per_image_s": avg,
            "per_stage_mean": per_stage,
        }

    # Compute efficiency relative to smallest rank count
    min_ranks = min(rank_counts)
    baseline_avg = results_by_rank[min_ranks]["avg_time_per_image_s"]
    for stats in results_by_rank.values():
        avg = stats["avg_time_per_image_s"]
        stats["efficiency"] = baseline_avg / avg if avg > 0 else 0.0

    return results_by_rank


def plot_scaling(
    scaling_data: dict[int, dict],
    title: str = "Weak Scaling: Average Time per Image",
    figsize: tuple = (10, 6),
    output_path: Optional[str] = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Reproduce Fig. 5 from the paper: per-image processing time vs. MPI ranks.

    Each pipeline stage is shown as a separate line (colour-coded as in the
    paper), plus an 'ideal' flat dashed line at the baseline average.

    Parameters
    ----------
    scaling_data : output of run_scaling_study()
    title : str
    figsize : tuple
    output_path : str, optional  — save figure to this path if given

    Returns
    -------
    fig, ax
    """
    n_ranks_list = sorted(scaling_data.keys())
    stages = [Stage.SPOT_FINDING, Stage.INDEXING, Stage.REFINEMENT, Stage.INTEGRATION]

    fig, ax = plt.subplots(figsize=figsize)

    # Per-stage lines
    for stage in stages:
        ys = [
            scaling_data[n]["per_stage_mean"].get(stage.value, 0)
            for n in n_ranks_list
        ]
        ax.plot(n_ranks_list, ys, "o-", color=STAGE_COLORS[stage],
                label=STAGE_LABELS[stage], linewidth=2, markersize=6)

    # Total average
    avg_times = [scaling_data[n]["avg_time_per_image_s"] for n in n_ranks_list]
    ax.plot(n_ranks_list, avg_times, "s--", color="black",
            label="Total (all stages)", linewidth=2, markersize=7)

    # Ideal flat line (perfect weak scaling)
    ideal = scaling_data[n_ranks_list[0]]["avg_time_per_image_s"]
    ax.axhline(ideal, color="gray", linestyle=":", linewidth=1.5,
               label="Ideal (perfect weak scaling)")

    ax.set_xlabel("Number of MPI Ranks", fontsize=12)
    ax.set_ylabel("Avg. time per image (s, simulation scale)", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_ranks_list)
    ax.set_xticklabels([str(n) for n in n_ranks_list])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_timing_distribution(
    results: list,
    title: str = "Processing Time Distribution per Stage",
    figsize: tuple = (10, 6),
    output_path: Optional[str] = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Reproduce Fig. 6 from the paper: PDF of processing time per pipeline stage.

    Parameters
    ----------
    results : list[ImageResult]
    title, figsize, output_path : as above
    """
    from .pipeline import ImageResult  # avoid circular import at module level
    stages = [Stage.SPOT_FINDING, Stage.INDEXING, Stage.REFINEMENT, Stage.INTEGRATION]

    fig, ax = plt.subplots(figsize=figsize)

    for stage in stages:
        times = [r.stage_times[stage]
                 for r in results if stage in r.stage_times]
        if not times:
            continue
        arr = np.array(times)
        bins = np.logspace(np.log10(max(arr.min(), 1e-4)),
                           np.log10(arr.max()), 60)
        with np.errstate(divide="ignore", invalid="ignore"):
            counts, edges = np.histogram(arr, bins=bins, density=True)
        counts = np.nan_to_num(counts)
        centres = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centres, counts, color=STAGE_COLORS[stage],
                label=STAGE_LABELS[stage], linewidth=2)

    ax.set_xscale("log")
    ax.set_xlabel("Processing time (s, simulation scale)", fontsize=12)
    ax.set_ylabel("Probability density", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")

    return fig, ax


def print_scaling_table(scaling_data: dict[int, dict]):
    """Print a formatted scaling-study summary table."""
    header = f"{'Ranks':>8}  {'Images':>10}  {'Wall (s)':>10}  {'Avg/img (s)':>13}  {'Efficiency':>12}"
    print(header)
    print("-" * len(header))
    for n in sorted(scaling_data):
        d = scaling_data[n]
        print(f"{n:>8}  {d['n_images']:>10}  {d['wall_s']:>10.3f}  "
              f"{d['avg_time_per_image_s']:>13.4f}  {d['efficiency']:>12.3f}")
