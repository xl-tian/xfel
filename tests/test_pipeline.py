"""Tests for the pipeline stages and data structures."""

import pytest
import numpy as np

from xfel.pipeline import (
    XFELPipeline, ExperimentConfig, LV95_CONFIG, P175_CONFIG,
    Stage, stage_statistics, ImageResult,
)


class TestExperimentConfig:
    def test_lv95_defaults(self):
        assert LV95_CONFIG.name == "LV95"
        assert LV95_CONFIG.spot_finding_success == pytest.approx(0.06)
        assert LV95_CONFIG.indexing_success == pytest.approx(0.25)

    def test_p175_defaults(self):
        assert P175_CONFIG.name == "P175"
        assert P175_CONFIG.spot_finding_success == pytest.approx(0.49)
        assert P175_CONFIG.indexing_success == pytest.approx(0.07)

    def test_success_rates_in_range(self):
        for rate in [
            LV95_CONFIG.spot_finding_success,
            LV95_CONFIG.indexing_success,
            LV95_CONFIG.refinement_success,
            LV95_CONFIG.integration_success,
        ]:
            assert 0.0 <= rate <= 1.0


class TestXFELPipeline:
    def test_returns_image_result(self):
        rng = np.random.default_rng(0)
        pipeline = XFELPipeline(LV95_CONFIG, rng=rng)
        result = pipeline.process_image(0, 1, wall_start=0.0)
        assert isinstance(result, ImageResult)
        assert result.image_id == 0
        assert result.rank == 1

    def test_stages_completed_nonempty(self):
        """At minimum, INIT must run."""
        rng = np.random.default_rng(0)
        pipeline = XFELPipeline(LV95_CONFIG, rng=rng)
        result = pipeline.process_image(0, 1, wall_start=0.0)
        assert Stage.INIT in result.stages_completed

    def test_stage_order_respected(self):
        """Stages must appear in order: INIT → SPOT_FINDING → … ."""
        rng = np.random.default_rng(42)
        pipeline = XFELPipeline(LV95_CONFIG, rng=rng)
        expected_order = [
            Stage.INIT, Stage.SPOT_FINDING, Stage.INDEXING,
            Stage.REFINEMENT, Stage.INTEGRATION,
        ]
        result = pipeline.process_image(1, 1, wall_start=0.0)
        completed = result.stages_completed
        for i, stage in enumerate(completed[:-1]):
            assert expected_order.index(stage) < expected_order.index(completed[i + 1])

    def test_success_rate_matches_config_approximately(self):
        """With many images, the empirical success rate should be near the config value."""
        n = 2000
        rng = np.random.default_rng(7)
        config = ExperimentConfig(
            name="test",
            n_images=n,
            spot_finding_success=0.5,
            indexing_success=1.0,
            refinement_success=1.0,
            integration_success=1.0,
        )
        pipeline = XFELPipeline(config, rng=rng)
        successes = sum(
            1 for i in range(n)
            if pipeline.process_image(i, 1, 0.0).success
        )
        # Allow ±5 percentage points
        assert abs(successes / n - 0.5) < 0.05

    def test_stage_times_positive(self):
        rng = np.random.default_rng(99)
        pipeline = XFELPipeline(P175_CONFIG, rng=rng)
        result = pipeline.process_image(0, 2, wall_start=0.0)
        for t in result.stage_times.values():
            assert t > 0

    def test_fully_successful_image_has_all_stages(self):
        """Force success by setting all success rates to 1."""
        config = ExperimentConfig(
            name="perfect",
            n_images=10,
            spot_finding_success=1.0,
            indexing_success=1.0,
            refinement_success=1.0,
            integration_success=1.0,
        )
        rng = np.random.default_rng(0)
        pipeline = XFELPipeline(config, rng=rng)
        result = pipeline.process_image(0, 1, wall_start=0.0)
        assert result.success
        assert Stage.INTEGRATION in result.stages_completed

    def test_failed_image_stops_at_first_failure(self):
        """Force early failure by setting spot_finding_success=0."""
        config = ExperimentConfig(
            name="zero",
            n_images=10,
            spot_finding_success=0.0,
            indexing_success=1.0,
            refinement_success=1.0,
            integration_success=1.0,
        )
        rng = np.random.default_rng(0)
        pipeline = XFELPipeline(config, rng=rng)
        result = pipeline.process_image(0, 1, wall_start=0.0)
        assert not result.success
        # Should have stopped after SPOT_FINDING
        assert Stage.SPOT_FINDING in result.stages_completed
        assert Stage.INDEXING not in result.stages_completed


class TestStageStatistics:
    def _make_results(self, times: dict) -> list:
        results = []
        for stage, t in times.items():
            r = ImageResult(image_id=0, rank=1)
            r.stages_completed = [stage]
            r.stage_times = {stage: t}
            results.append(r)
        return results

    def test_statistics_empty_stage(self):
        results = [ImageResult(image_id=0, rank=1)]
        stats = stage_statistics(results, Stage.SPOT_FINDING)
        assert stats == {}

    def test_statistics_single_result(self):
        r = ImageResult(image_id=0, rank=1)
        r.stages_completed = [Stage.SPOT_FINDING]
        r.stage_times = {Stage.SPOT_FINDING: 2.5}
        stats = stage_statistics([r], Stage.SPOT_FINDING)
        assert stats["count"] == 1
        assert stats["mean"] == pytest.approx(2.5)
        assert stats["median"] == pytest.approx(2.5)

    def test_statistics_multiple_results(self):
        results = []
        for t in [1.0, 2.0, 3.0, 4.0, 5.0]:
            r = ImageResult(image_id=0, rank=1)
            r.stages_completed = [Stage.INDEXING]
            r.stage_times = {Stage.INDEXING: t}
            results.append(r)
        stats = stage_statistics(results, Stage.INDEXING)
        assert stats["count"] == 5
        assert stats["mean"] == pytest.approx(3.0)
        assert stats["median"] == pytest.approx(3.0)
        assert stats["min"] == pytest.approx(1.0)
        assert stats["max"] == pytest.approx(5.0)
