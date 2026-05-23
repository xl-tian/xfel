"""
Computational weather plots for MPI performance analysis.

Reproduces the diagnostic visualisation described in Section 2.3 and Fig. 7 of
the paper.  Each horizontal band represents one MPI rank; horizontal segments
within that band are colour-coded by pipeline stage:

  red        — Initialization / I/O
  green      — Spot finding
  blue       — Indexing
  dark green — Refinement
  black      — Integration

White gaps between segments represent MPI communication (waiting for work
from the producer rank).  Comparing the density of white space and the colour
distribution reveals resource contention patterns described in the paper.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from typing import Optional

from .pipeline import ImageResult, Stage, STAGE_COLORS, STAGE_LABELS


def build_weather_plot(
    results: list[ImageResult],
    n_ranks: int,
    title: str = "Computational Weather Plot",
    figsize: tuple = (14, 6),
    max_time: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Generate a computational weather plot from simulation results.

    Each row corresponds to one MPI rank.  Within a row, coloured rectangles
    indicate when that rank was executing a particular pipeline stage.  The
    x-axis is the simulated wall-clock time (seconds), y-axis is rank number.

    Parameters
    ----------
    results : list[ImageResult]
        Per-image processing records returned by MPISimulator.run().
    n_ranks : int
        Total rank count (including producer rank 0, which is not plotted).
    title : str
        Plot title.
    figsize : tuple
        Matplotlib figure size.
    max_time : float, optional
        Clip x-axis to this value. Computed from data when not given.
    ax : plt.Axes, optional
        Existing axes to draw into.

    Returns
    -------
    fig, ax
    """
    # Group results by rank
    by_rank: dict[int, list[ImageResult]] = {}
    for r in results:
        by_rank.setdefault(r.rank, []).append(r)

    # Determine x-axis extent from the simulated stage start times + durations
    all_ends = []
    for r in results:
        for stage, start in r.stage_start.items():
            end = start + r.stage_times.get(stage, 0)
            all_ends.append(end)

    if not all_ends:
        raise ValueError("No results to plot")

    if max_time is None:
        max_time = np.percentile(all_ends, 99)  # clip extreme outliers

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    bar_height = 0.8
    worker_ranks = sorted(by_rank.keys())

    for row_idx, rank in enumerate(worker_ranks):
        rank_results = sorted(by_rank[rank], key=lambda r: r.stage_start.get(
            Stage.INIT, 0))

        for result in rank_results:
            for stage in result.stages_completed:
                start = result.stage_start.get(stage, 0)
                dur = result.stage_times.get(stage, 0)
                color = STAGE_COLORS[stage]

                # Clip rectangle to max_time
                end = min(start + dur, max_time)
                if start >= max_time:
                    continue

                rect = plt.Rectangle(
                    (start, row_idx - bar_height / 2),
                    end - start,
                    bar_height,
                    color=color,
                    linewidth=0,
                )
                ax.add_patch(rect)

    ax.set_xlim(0, max_time)
    ax.set_ylim(-0.5, len(worker_ranks) - 0.5)
    ax.set_xlabel("Wall-clock time (s)", fontsize=12)
    ax.set_ylabel("MPI Rank", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_yticks(range(len(worker_ranks)))
    ax.set_yticklabels([f"Rank {r}" for r in worker_ranks], fontsize=8)

    # Legend
    legend_patches = [
        mpatches.Patch(color=STAGE_COLORS[s], label=STAGE_LABELS[s])
        for s in [Stage.INIT, Stage.SPOT_FINDING, Stage.INDEXING,
                  Stage.REFINEMENT, Stage.INTEGRATION]
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=9,
              ncol=2, framealpha=0.8)

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    return fig, ax


def compare_weather_plots(
    scenario_results: list[tuple[str, list[ImageResult], int]],
    title: str = "Computational Weather Plot Comparison",
    figsize: tuple = (18, 8),
) -> tuple[plt.Figure, list[plt.Axes]]:
    """
    Produce side-by-side weather plots for multiple scenarios.

    Reproduces the three-panel Fig. 7 from the paper showing MPI-bound,
    I/O-bound, and optimised execution profiles.

    Parameters
    ----------
    scenario_results : list of (label, results, n_ranks)
    title : str
    figsize : tuple

    Returns
    -------
    fig, axes
    """
    n = len(scenario_results)
    fig, axes = plt.subplots(1, n, figsize=figsize, sharey=False)
    if n == 1:
        axes = [axes]

    # Use a common time axis across panels for fair comparison
    all_ends = []
    for _, results, _ in scenario_results:
        for r in results:
            for stage, start in r.stage_start.items():
                all_ends.append(start + r.stage_times.get(stage, 0))
    global_max = np.percentile(all_ends, 99) if all_ends else 1.0

    for ax, (label, results, n_ranks) in zip(axes, scenario_results):
        build_weather_plot(results, n_ranks, title=label,
                           max_time=global_max, ax=ax)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig, axes
