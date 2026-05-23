"""Tests for the computational weather plot generator."""

import pytest
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xfel.pipeline import LV95_CONFIG, Stage, ImageResult
from xfel.worker import MPISimulator
from xfel.weather_plot import build_weather_plot, compare_weather_plots


def _make_minimal_result(image_id: int, rank: int) -> ImageResult:
    """Build a minimal result with known stage timings."""
    r = ImageResult(image_id=image_id, rank=rank)
    r.stages_completed = [Stage.INIT, Stage.SPOT_FINDING, Stage.INDEXING]
    r.stage_times = {Stage.INIT: 0.1, Stage.SPOT_FINDING: 1.0, Stage.INDEXING: 2.0}
    r.stage_start = {Stage.INIT: 0.0, Stage.SPOT_FINDING: 0.1, Stage.INDEXING: 1.1}
    return r


class TestBuildWeatherPlot:
    def test_returns_fig_and_ax(self):
        results = [_make_minimal_result(i, i % 3 + 1) for i in range(6)]
        fig, ax = build_weather_plot(results, n_ranks=4)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        plt.close(fig)

    def test_empty_results_raises(self):
        with pytest.raises(ValueError, match="No results to plot"):
            build_weather_plot([], n_ranks=4)

    def test_title_is_set(self):
        results = [_make_minimal_result(0, 1)]
        fig, ax = build_weather_plot(results, n_ranks=2, title="My Title")
        assert ax.get_title() == "My Title"
        plt.close(fig)

    def test_axes_labels(self):
        results = [_make_minimal_result(i, 1) for i in range(3)]
        fig, ax = build_weather_plot(results, n_ranks=2)
        assert "time" in ax.get_xlabel().lower()
        assert "rank" in ax.get_ylabel().lower()
        plt.close(fig)

    def test_max_time_clips_correctly(self):
        results = [_make_minimal_result(0, 1)]
        results[0].stage_times[Stage.INDEXING] = 100.0  # very long
        fig, ax = build_weather_plot(results, n_ranks=2, max_time=5.0)
        assert ax.get_xlim()[1] == pytest.approx(5.0)
        plt.close(fig)

    def test_existing_ax_used(self):
        fig_in, ax_in = plt.subplots()
        results = [_make_minimal_result(0, 1)]
        fig_out, ax_out = build_weather_plot(results, n_ranks=2, ax=ax_in)
        assert ax_out is ax_in
        plt.close(fig_in)

    def test_with_mpi_results(self):
        """Integration: weather plot from real MPISimulator output."""
        sim = MPISimulator(LV95_CONFIG, n_ranks=4, n_images=16, seed=42)
        results, _ = sim.run()
        fig, ax = build_weather_plot(
            results, n_ranks=4, title="Integration test")
        assert len(ax.patches) > 0
        plt.close(fig)

    def test_legend_present(self):
        results = [_make_minimal_result(i, 1) for i in range(3)]
        fig, ax = build_weather_plot(results, n_ranks=2)
        assert ax.get_legend() is not None
        plt.close(fig)


class TestCompareWeatherPlots:
    def _make_scenario(self, label: str, n_images: int = 10, n_ranks: int = 3):
        sim = MPISimulator(LV95_CONFIG, n_ranks=n_ranks, n_images=n_images, seed=0)
        results, _ = sim.run()
        return (label, results, n_ranks)

    def test_returns_fig_and_axes(self):
        s1 = self._make_scenario("A")
        s2 = self._make_scenario("B")
        fig, axes = compare_weather_plots([s1, s2])
        assert isinstance(fig, plt.Figure)
        assert len(axes) == 2
        plt.close(fig)

    def test_single_scenario(self):
        s = self._make_scenario("solo")
        fig, axes = compare_weather_plots([s])
        assert len(axes) == 1
        plt.close(fig)

    def test_panel_titles(self):
        s1 = self._make_scenario("Alpha")
        s2 = self._make_scenario("Beta")
        fig, axes = compare_weather_plots([s1, s2])
        titles = [ax.get_title() for ax in axes]
        assert "Alpha" in titles[0]
        assert "Beta" in titles[1]
        plt.close(fig)
