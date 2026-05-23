"""Integration tests for the top-level simulate runner."""

import json
import pytest
from pathlib import Path

from xfel.pipeline import LV95_CONFIG, P175_CONFIG
from xfel.simulate import run_experiment, run_scaling_experiment, run_weather_comparison


class TestRunExperiment:
    def test_lv95_basic(self, tmp_path):
        stats = run_experiment(
            config=LV95_CONFIG,
            n_ranks=4,
            n_images=20,
            output_dir=tmp_path / "out",
            verbose=False,
        )
        assert stats["experiment"] == "LV95"
        assert stats["n_images"] == 20
        assert 0.0 <= stats["overall_success_rate"] <= 1.0

    def test_p175_basic(self, tmp_path):
        stats = run_experiment(
            config=P175_CONFIG,
            n_ranks=4,
            n_images=20,
            output_dir=tmp_path / "out",
            verbose=False,
        )
        assert stats["experiment"] == "P175"

    def test_output_files_created(self, tmp_path):
        out = tmp_path / "results"
        run_experiment(
            config=LV95_CONFIG,
            n_ranks=3,
            n_images=10,
            output_dir=out,
            verbose=False,
        )
        assert (out / "LV95_weather_plot.png").exists()
        assert (out / "LV95_timing_distribution.png").exists()
        assert (out / "LV95_stats.json").exists()

    def test_stats_json_valid(self, tmp_path):
        out = tmp_path / "results"
        run_experiment(
            config=LV95_CONFIG,
            n_ranks=3,
            n_images=10,
            output_dir=out,
            verbose=False,
        )
        with open(out / "LV95_stats.json") as f:
            data = json.load(f)
        assert "n_images" in data
        assert "overall_success_rate" in data
        assert "per_stage" in data
        assert "worker_stats" in data

    def test_n_successful_le_n_images(self, tmp_path):
        stats = run_experiment(
            config=P175_CONFIG,
            n_ranks=3,
            n_images=30,
            output_dir=tmp_path,
            verbose=False,
        )
        assert stats["n_successful"] <= stats["n_images"]

    def test_worker_stats_cover_all_ranks(self, tmp_path):
        n_ranks = 4
        stats = run_experiment(
            config=LV95_CONFIG,
            n_ranks=n_ranks,
            n_images=40,
            output_dir=tmp_path,
            verbose=False,
        )
        worker_ranks = {w["rank"] for w in stats["worker_stats"]}
        expected = set(range(1, n_ranks))
        assert expected == worker_ranks

    def test_custom_db_path(self, tmp_path):
        db_path = str(tmp_path / "workflow.db")
        stats = run_experiment(
            config=LV95_CONFIG,
            n_ranks=3,
            n_images=10,
            output_dir=tmp_path / "out",
            db_path=db_path,
            verbose=False,
        )
        assert (tmp_path / "workflow.db").exists()


class TestRunScalingExperiment:
    def test_scaling_output(self, tmp_path):
        data = run_scaling_experiment(
            config=LV95_CONFIG,
            rank_counts=[2, 4],
            images_per_rank=5,
            output_dir=tmp_path,
            verbose=False,
        )
        assert set(data.keys()) == {2, 4}
        assert (tmp_path / "LV95_scaling.png").exists()


class TestRunWeatherComparison:
    def test_comparison_output(self, tmp_path):
        run_weather_comparison(
            config=LV95_CONFIG,
            output_dir=tmp_path,
            n_images=30,
            n_ranks=4,
            seed=0,
            verbose=False,
        )
        assert (tmp_path / "LV95_weather_comparison.png").exists()
