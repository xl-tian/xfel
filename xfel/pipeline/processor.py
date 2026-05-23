"""
Real DIALS crystallography pipeline.

Implements the four processing stages from cctbx.xfel.xtc_process:

  1. Spotfinding   — dials.find_spots (DispersionThresholdAlgorithm)
  2. Indexing      — dials.index (FFT1D real-space grid search)
  3. Refinement    — dials.refine (static model refinement)
  4. Integration   — dials.integrate (summation + profile fitting)

Each stage takes a dxtbx ImageSet and the outputs from prior stages,
and returns a (ExperimentList, reflection_table) pair — the canonical
DIALS data model used throughout the DIALS/cctbx ecosystem.

References
----------
- cctbx_project/xfel/command_line/xtc_process.py  (InMemScript.process_event)
- DIALS source: https://github.com/dials/dials
- Paper §2.3: pipeline stages and hit thresholds
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProcessingResult:
    """
    Outcome of running one diffraction image through the full pipeline.

    Attributes mirror the columns written to the cctbx.xfel event/experiment
    tables and the fields stored in DIALS .expt / .refl output files.
    """
    image_path: str
    timestamp: str
    run: str
    event_index: int

    # Spotfinding
    n_strong: int = 0
    is_hit: bool = False          # n_strong >= hit_threshold

    # Indexing
    indexed: bool = False
    n_indexed: int = 0
    space_group: str = ""
    unit_cell: Optional[tuple] = None          # (a, b, c, α, β, γ)
    orientation_matrix: Optional[list] = None  # 3×3 row-major

    # Refinement
    refined: bool = False
    rmsd_xy: Optional[float] = None  # mm

    # Integration
    integrated: bool = False
    n_integrated: int = 0

    # Timing
    t_spotfind: float = 0.0
    t_index:    float = 0.0
    t_refine:   float = 0.0
    t_integrate: float = 0.0

    # Raw DIALS objects (not serialised to DB)
    experiments: object = field(default=None, repr=False)
    reflections: object = field(default=None, repr=False)

    @property
    def total_time(self) -> float:
        return self.t_spotfind + self.t_index + self.t_refine + self.t_integrate


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class DIALSProcessor:
    """
    Runs one diffraction image through the DIALS SFX pipeline.

    Matches the InMemScript.process_event() method from xtc_process.py:
    spotfinding → (hit filter) → indexing → refinement → integration.

    Parameters
    ----------
    phil_str : str
        PHIL parameter string (same format as dials.find_spots/index/integrate).
        Defaults are tuned for LCLS CSPAD/Jungfrau geometry.
    hit_threshold : int
        Minimum number of strong spots to attempt indexing (paper: 16).
    space_group : str | None
        Known space group to constrain indexing (e.g. "P 21 21 21").
    unit_cell : tuple | None
        Known unit cell (a, b, c, α, β, γ) to constrain indexing.
    """

    def __init__(
        self,
        phil_str: str = "",
        hit_threshold: int = 16,
        space_group: Optional[str] = None,
        unit_cell: Optional[tuple] = None,
    ):
        self.hit_threshold = hit_threshold
        self.space_group = space_group
        self.unit_cell = unit_cell
        self._phil_str = phil_str
        self._params = self._load_params(phil_str)

    # ------------------------------------------------------------------
    # PHIL parameter loading
    # ------------------------------------------------------------------

    def _load_params(self, phil_str: str):
        """Parse PHIL parameters for all DIALS algorithms."""
        try:
            from dials.command_line.find_spots import phil_scope as sf_scope
            from dials.command_line.index import phil_scope as idx_scope
            from dials.command_line.refine import phil_scope as ref_scope
            from dials.command_line.integrate import phil_scope as int_scope
            from libtbx.phil import parse
        except ImportError:
            return None  # DIALS not installed; raise at process time

        user = parse(phil_str) if phil_str else parse("")

        class _Params:
            spotfind = sf_scope.fetch(user).extract()
            index    = idx_scope.fetch(user).extract()
            refine   = ref_scope.fetch(user).extract()
            integrate = int_scope.fetch(user).extract()

        # Apply known-crystal constraints to indexing
        p = _Params()
        if self.space_group:
            from cctbx.sgtbx import space_group_info
            p.index.indexing.known_symmetry.space_group = space_group_info(
                self.space_group)
        if self.unit_cell:
            from cctbx.uctbx import unit_cell as UC
            p.index.indexing.known_symmetry.unit_cell = UC(self.unit_cell)

        return p

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def process(self, imageset, metadata: dict) -> ProcessingResult:
        """
        Process one image through all pipeline stages.

        Parameters
        ----------
        imageset : dxtbx ImageSet
        metadata : dict with keys timestamp, run, event_index, path

        Returns
        -------
        ProcessingResult
        """
        result = ProcessingResult(
            image_path=metadata.get("path", ""),
            timestamp=metadata.get("timestamp", ""),
            run=str(metadata.get("run", "")),
            event_index=metadata.get("event_index", 0),
        )

        try:
            from dxtbx.model.experiment_list import ExperimentListFactory
            from dials.array_family import flex
        except ImportError as exc:
            raise ImportError(
                "DIALS is required. Run: conda env create -f environment.yml"
            ) from exc

        # Build initial ExperimentList from the imageset
        experiments = ExperimentListFactory.from_imageset_and_crystal(
            imageset, crystal=None)

        # Stage 1 — Spotfinding
        reflections, experiments = self._find_spots(experiments, result)
        if not result.is_hit:
            return result

        # Stage 2 — Indexing
        experiments, reflections = self._index(experiments, reflections, result)
        if not result.indexed:
            return result

        # Stage 3 — Refinement
        experiments, reflections = self._refine(experiments, reflections, result)

        # Stage 4 — Integration
        self._integrate(experiments, reflections, result)

        result.experiments = experiments
        result.reflections = reflections
        return result

    # ------------------------------------------------------------------
    # Stage implementations  (real DIALS calls)
    # ------------------------------------------------------------------

    def _find_spots(self, experiments, result: ProcessingResult):
        from dials.algorithms.spot_finding.factory import SpotFinderFactory
        from dials.array_family import flex

        t0 = time.perf_counter()
        try:
            params = self._params.spotfind if self._params else None
            finder = SpotFinderFactory.from_parameters(
                experiments=experiments,
                params=params,
                is_stills=True,
            )
            reflections = finder.find_spots(experiments)
            result.n_strong = len(reflections)
            result.is_hit = result.n_strong >= self.hit_threshold
            logger.debug("Spotfinding: %d strong spots", result.n_strong)
        except Exception as exc:
            logger.warning("Spotfinding failed: %s", exc)
            reflections = flex.reflection_table()
        finally:
            result.t_spotfind = time.perf_counter() - t0

        return reflections, experiments

    def _index(self, experiments, reflections, result: ProcessingResult):
        from dials.algorithms.indexing import indexer

        t0 = time.perf_counter()
        try:
            params = self._params.index if self._params else None
            idxr = indexer.Indexer.from_parameters(
                reflections=reflections,
                experiments=experiments,
                params=params,
            )
            idxr.index()
            experiments = idxr.refined_experiments
            reflections = idxr.refined_reflections

            indexed_sel = reflections.get_flags(
                reflections.flags.indexed)
            result.n_indexed = int(indexed_sel.count(True))
            result.indexed = result.n_indexed > 0

            if result.indexed:
                xtal = experiments[0].crystal
                uc = xtal.get_unit_cell().parameters()
                result.unit_cell = tuple(round(v, 4) for v in uc)
                result.space_group = str(
                    xtal.get_space_group().info())
                om = xtal.get_A().elems  # reciprocal-space orientation matrix
                result.orientation_matrix = [
                    list(om[0:3]), list(om[3:6]), list(om[6:9])]
                logger.debug(
                    "Indexed: %d reflections, SG %s, UC %s",
                    result.n_indexed, result.space_group, result.unit_cell,
                )
        except Exception as exc:
            logger.warning("Indexing failed: %s", exc)
        finally:
            result.t_index = time.perf_counter() - t0

        return experiments, reflections

    def _refine(self, experiments, reflections, result: ProcessingResult):
        from dials.algorithms.refinement import RefinerFactory

        t0 = time.perf_counter()
        try:
            params = self._params.refine if self._params else None
            refiner = RefinerFactory.from_parameters_data_experiments(
                params, reflections, experiments)
            refiner.run()
            experiments = refiner.get_experiments()
            reflections = refiner.predict_for_indexed()
            result.refined = True

            rmsds = refiner.rmsds()
            if rmsds:
                import math
                result.rmsd_xy = math.sqrt(rmsds[0]**2 + rmsds[1]**2)
            logger.debug("Refinement RMSD xy: %.4f mm", result.rmsd_xy or 0)
        except Exception as exc:
            logger.warning("Refinement failed (non-fatal): %s", exc)
        finally:
            result.t_refine = time.perf_counter() - t0

        return experiments, reflections

    def _integrate(self, experiments, reflections, result: ProcessingResult):
        from dials.algorithms.integration.integrator import create_integrator

        t0 = time.perf_counter()
        try:
            params = self._params.integrate if self._params else None
            integrator = create_integrator(params, experiments, reflections)
            reflections = integrator.integrate()
            result.n_integrated = len(reflections)
            result.integrated = result.n_integrated > 0
            logger.debug("Integrated %d reflections", result.n_integrated)
        except Exception as exc:
            logger.warning("Integration failed: %s", exc)
        finally:
            result.t_integrate = time.perf_counter() - t0
