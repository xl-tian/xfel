"""Tests for the weak-scaling analysis tools."""

import pytest
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xfel.pipeline import LV95_CONFIG, P175_CONFIG, Stage, ImageResult
from xfel.scaling import (
    run_scaling_study, plot_scaling,
    plot_timing_distribution, print_scaling_table,
)
from xfel.worker import MPISimulator


def _quick_results(n: int = 30, seed: int = 0):
    sim = MPISimulator(LV95_CONFIG, n_ranks=3, n_images=n, seed=seed)
    results, _ = sim.run()
    return results


class TestRunScalingStudy:
    def test_returns_dict_keyed_by_rank_count(self):
        rank_counts = [2, 4]
        data = run_scaling_study(LV95_CONFIG, rank_counts, images_per_rank=5, seed=0)
        assert set(data.keys()) == {2, 4}

    def test_all_expected_keys_present(self):
        data = run_scaling_study(LV95_CONFIG, [2, 4], images_per_rank=5, seed=1)
        for n, stats in data.items():
            assert "n_ranks" in stats
            assert "n_images" in stats
            assert "wall_s" in stats
            assert "avg_time_per_image_s" in stats
            assert "per_stage_mean" in stats
            assert "efficiency" in stats

    def test_n_images_scales_with_ranks(self):
        """Total images should be (n_ranks-1) * images_per_rank for each entry."""
        ipr = 10
        data = run_scaling_study(LV95_CONFIG, [2, 4, 8], images_per_rank=ipr, seed=2)
        for n_ranks, stats in data.items():
            expected = (n_ranks - 1) * ipr
            assert stats["n_images"] == expected

    def test_efficiency_baseline_is_one(self):
        """Smallest rank count should have efficiency ~1.0."""
        rank_counts = [2, 4]
        data = run_scaling_study(LV95_CONFIG, rank_counts, images_per_rank=5, seed=3)
        baseline = min(rank_counts)
        assert data[baseline]["efficiency"] == pytest.approx(1.0, abs=1e-9)

    def test_avg_time_is_positive(self):
        data = run_scaling_study(LV95_CONFIG, [2], images_per_rank=5, seed=4)
        assert data[2]["avg_time_per_image_s"] > 0

    def test_wall_s_is_positive(self):
        data = run_scaling_study(LV95_CONFIG, [2], images_per_rank=5, seed=5)
        assert data[2]["wall_s"] > 0


class TestPlotScaling:
    def test_returns_fig_and_ax(self):
        data = run_scaling_study(LV95_CONFIG, [2, 4], images_per_rank=5, seed=0)
        fig, ax = plot_scaling(data)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_saves_to_file(self, tmp_path):
        data = run_scaling_study(LV95_CONFIG, [2, 4], images_per_rank=5, seed=6)
        out = tmp_path / "scaling.png"
        fig, _ = plot_scaling(data, output_path=str(out))
        assert out.exists()
        assert out.stat().st_size > 0
        plt.close(fig)

    def test_axis_labels(self):
        data = run_scaling_study(LV95_CONFIG, [2], images_per_rank=5, seed=7)
        fig, ax = plot_scaling(data)
        assert "rank" in ax.get_xlabel().lower()
        plt.close(fig)


class TestPlotTimingDistribution:
    def test_returns_fig_and_ax(self):
        results = _quick_results()
        fig, ax = plot_timing_distribution(results)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_saves_to_file(self, tmp_path):
        results = _quick_results()
        out = tmp_path / "dist.png"
        fig, _ = plot_timing_distribution(results, output_path=str(out))
        assert out.exists()
        plt.close(fig)

    def test_handles_empty_stage(self):
        """Results where some stages never ran should not raise."""
        results = _quick_results()
        fig, ax = plot_timing_distribution(results)
        plt.close(fig)


class TestPrintScalingTable:
    def test_runs_without_error(self, capsys):
        data = run_scaling_study(LV95_CONFIG, [2, 4], images_per_rank=5, seed=8)
        print_scaling_table(data)
        captured = capsys.readouterr()
        assert "Ranks" in captured.out
        assert "2" in captured.out
