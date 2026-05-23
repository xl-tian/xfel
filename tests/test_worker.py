"""Tests for the MPI producer/consumer simulation."""

import pytest
import numpy as np

from xfel.pipeline import LV95_CONFIG, P175_CONFIG, ExperimentConfig, Stage
from xfel.worker import MPISimulator, throughput_per_image


class TestMPISimulator:
    def test_requires_min_2_ranks(self):
        with pytest.raises(ValueError, match="n_ranks must be >= 2"):
            MPISimulator(LV95_CONFIG, n_ranks=1, n_images=10)

    def test_returns_correct_number_of_results(self):
        sim = MPISimulator(LV95_CONFIG, n_ranks=3, n_images=10, seed=0)
        results, _ = sim.run()
        assert len(results) == 10

    def test_all_results_have_image_ids(self):
        n = 20
        sim = MPISimulator(LV95_CONFIG, n_ranks=3, n_images=n, seed=1)
        results, _ = sim.run()
        ids = sorted(r.image_id for r in results)
        assert ids == list(range(n))

    def test_ranks_cover_all_workers(self):
        """Each worker rank (1..n_workers) should process at least one image."""
        n_ranks = 5
        sim = MPISimulator(LV95_CONFIG, n_ranks=n_ranks, n_images=40, seed=2)
        results, _ = sim.run()
        ranks_seen = {r.rank for r in results}
        expected_workers = set(range(1, n_ranks))
        assert expected_workers == ranks_seen

    def test_elapsed_is_positive(self):
        sim = MPISimulator(LV95_CONFIG, n_ranks=3, n_images=5, seed=3)
        _, wall = sim.run()
        assert wall > 0

    def test_results_have_stage_times(self):
        sim = MPISimulator(LV95_CONFIG, n_ranks=2, n_images=5, seed=4)
        results, _ = sim.run()
        for r in results:
            assert Stage.INIT in r.stage_times
            assert r.stage_times[Stage.INIT] > 0

    def test_n_images_override(self):
        """n_images parameter overrides config.n_images."""
        config = ExperimentConfig(name="t", n_images=100_000)
        sim = MPISimulator(config, n_ranks=2, n_images=5, seed=5)
        results, _ = sim.run()
        assert len(results) == 5

    def test_p175_spot_finding_success_rate(self):
        """
        With P175 config (49% spot-finding success), roughly half the images
        should have spots found.  Use enough images for statistical stability.
        """
        n = 500
        sim = MPISimulator(P175_CONFIG, n_ranks=4, n_images=n, seed=99)
        results, _ = sim.run()
        # Images that reached at least SPOT_FINDING and passed
        passed_spot = sum(
            1 for r in results
            if Stage.INDEXING in r.stages_completed
               or Stage.INDEXING in r.stage_times
        )
        frac = passed_spot / n
        # Expect within ±10 pp of 49%
        assert abs(frac - P175_CONFIG.spot_finding_success) < 0.10

    def test_load_balance(self):
        """Worker ranks should each process a roughly equal share of images."""
        n_ranks = 5
        n_images = 100
        sim = MPISimulator(LV95_CONFIG, n_ranks=n_ranks, n_images=n_images, seed=7)
        results, _ = sim.run()
        counts = {}
        for r in results:
            counts[r.rank] = counts.get(r.rank, 0) + 1
        values = list(counts.values())
        # No worker should process more than 3x another
        assert max(values) / min(values) < 3.5


class TestThroughput:
    def test_throughput_per_image_positive(self):
        sim = MPISimulator(LV95_CONFIG, n_ranks=2, n_images=5, seed=8)
        results, _ = sim.run()
        avg = throughput_per_image(results)
        assert avg > 0

    def test_throughput_empty_results(self):
        assert throughput_per_image([]) == 0.0
