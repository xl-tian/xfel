"""
XFEL data analysis pipeline stages.

Models the five sequential stages described in the paper:
  (i)   spot finding   - identify Bragg spots in a diffraction image
  (ii)  indexing       - associate each spot with a Miller index
  (iii) refinement     - refine unknown model parameters
  (iv)  integration    - integrate Bragg spot intensities and subtract background
  (v)   merging        - scale each image and combine measurements

Timing distributions are modelled as log-normal based on Fig. 6 from the paper,
with success rates taken from Table 1.
"""

import time
import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Stage(Enum):
    INIT = "init"
    SPOT_FINDING = "spot_finding"
    INDEXING = "indexing"
    REFINEMENT = "refinement"
    INTEGRATION = "integration"
    MERGING = "merging"


# Colors used in computational weather plots (matches paper Fig. 7)
STAGE_COLORS = {
    Stage.INIT: "#d62728",        # red
    Stage.SPOT_FINDING: "#2ca02c",  # green
    Stage.INDEXING: "#1f77b4",    # blue
    Stage.REFINEMENT: "#006400",  # dark green
    Stage.INTEGRATION: "#000000", # black
    Stage.MERGING: "#9467bd",     # purple
}

STAGE_LABELS = {
    Stage.INIT: "Init/I/O",
    Stage.SPOT_FINDING: "Spot Finding",
    Stage.INDEXING: "Indexing",
    Stage.REFINEMENT: "Refinement",
    Stage.INTEGRATION: "Integration",
    Stage.MERGING: "Merging",
}


@dataclass
class ExperimentConfig:
    """Parameters for a simulated experiment (matches LV95 or P175 from the paper)."""
    name: str
    n_images: int

    # Success rates per stage (fraction of images that pass to next stage)
    # Based on Table 1 of the paper
    spot_finding_success: float = 0.06   # LV95 default
    indexing_success: float = 0.25
    refinement_success: float = 0.99
    integration_success: float = 0.99

    # Timing parameters (mean, sigma) for log-normal distributions in seconds
    # Tuned so that the median matches ~1-7s range described in the paper (Fig. 6)
    init_time_mu: float = -1.2      # ~0.3 s median
    init_time_sigma: float = 0.5
    spot_time_mu: float = 0.2       # ~1.2 s median
    spot_time_sigma: float = 0.6
    indexing_time_mu: float = 0.7   # ~2.0 s median; heavier tail for proteins
    indexing_time_sigma: float = 0.9
    refinement_time_mu: float = -0.3  # ~0.7 s median
    refinement_time_sigma: float = 0.5
    integration_time_mu: float = -0.2  # ~0.8 s median
    integration_time_sigma: float = 0.5


# Pre-defined experiments matching Table 1 of the paper
LV95_CONFIG = ExperimentConfig(
    name="LV95",
    n_images=17_000_000,
    spot_finding_success=0.06,
    indexing_success=0.25,
    refinement_success=0.99,
    integration_success=0.99,
    # Small-molecule data: fast indexing algorithm (Fig. 6 comment)
    indexing_time_mu=0.5,
    indexing_time_sigma=0.7,
)

P175_CONFIG = ExperimentConfig(
    name="P175",
    n_images=11_000_000,
    spot_finding_success=0.49,
    indexing_success=0.07,    # protein indexing is harder (Table 1: 582K/11M*49%)
    refinement_success=0.85,
    integration_success=0.97,
    # Protein data: slower, multi-modal indexing (Fig. 6 peaks in green curve)
    indexing_time_mu=0.9,
    indexing_time_sigma=1.1,
)


@dataclass
class ImageResult:
    """Result of processing one diffraction image through the pipeline."""
    image_id: int
    rank: int
    stages_completed: list = field(default_factory=list)
    stage_times: dict = field(default_factory=dict)  # Stage -> duration (s)
    stage_start: dict = field(default_factory=dict)   # Stage -> wall-clock start
    success: bool = False
    n_spots: int = 0
    miller_indices: Optional[np.ndarray] = None


def _lognormal_duration(mu: float, sigma: float, rng: np.random.Generator) -> float:
    """Draw a processing duration from a log-normal distribution."""
    return float(rng.lognormal(mu, sigma))


class PipelineStage:
    """Simulates one stage of the XFEL diffraction data analysis pipeline."""

    def __init__(self, stage: Stage, success_rate: float,
                 time_mu: float, time_sigma: float,
                 rng: Optional[np.random.Generator] = None):
        self.stage = stage
        self.success_rate = success_rate
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.rng = rng or np.random.default_rng()

    def process(self, image_id: int, rank: int, wall_start: float) -> tuple:
        """
        Process one image through this stage.

        Returns (duration, success, stage_start_wall).
        """
        stage_wall = time.perf_counter() - wall_start
        duration = _lognormal_duration(self.time_mu, self.time_sigma, self.rng)

        # Simulate actual work by sleeping (scaled down for simulation speed)
        time.sleep(duration * 0.001)  # 1000x speed-up for simulation

        success = self.rng.random() < self.success_rate
        return duration, success, stage_wall


class XFELPipeline:
    """
    Sequential XFEL data analysis pipeline for a single image.

    Implements stages (i)-(iv) described in Section 2.3 of the paper.
    Merging (v) is handled separately as it combines multiple images.
    """

    def __init__(self, config: ExperimentConfig,
                 rng: Optional[np.random.Generator] = None):
        self.config = config
        rng = rng or np.random.default_rng()

        self.stages = [
            PipelineStage(Stage.INIT, 1.0,
                          config.init_time_mu, config.init_time_sigma, rng),
            PipelineStage(Stage.SPOT_FINDING, config.spot_finding_success,
                          config.spot_time_mu, config.spot_time_sigma, rng),
            PipelineStage(Stage.INDEXING, config.indexing_success,
                          config.indexing_time_mu, config.indexing_time_sigma, rng),
            PipelineStage(Stage.REFINEMENT, config.refinement_success,
                          config.refinement_time_mu, config.refinement_time_sigma, rng),
            PipelineStage(Stage.INTEGRATION, config.integration_success,
                          config.integration_time_mu, config.integration_time_sigma, rng),
        ]

    def process_image(self, image_id: int, rank: int,
                      wall_start: float) -> ImageResult:
        """Run one image through the full pipeline, stopping on first failure."""
        result = ImageResult(image_id=image_id, rank=rank)

        for stage_obj in self.stages:
            duration, success, stage_wall = stage_obj.process(
                image_id, rank, wall_start)

            result.stages_completed.append(stage_obj.stage)
            result.stage_times[stage_obj.stage] = duration
            result.stage_start[stage_obj.stage] = stage_wall

            if not success:
                result.success = False
                return result

        result.success = True
        return result


def stage_statistics(results: list, stage: Stage) -> dict:
    """Compute summary statistics for a given stage across all results."""
    times = [r.stage_times[stage]
             for r in results if stage in r.stage_times]
    if not times:
        return {}
    arr = np.array(times)
    return {
        "count": len(arr),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "min": float(arr.min()),
    }
