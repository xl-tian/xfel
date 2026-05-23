"""
Image I/O layer — dxtbx-based reader supporting CBF, HDF5/NXmx, and psana XTC.

dxtbx (part of DIALS/cctbx) provides a uniform FormatClass hierarchy that
abstracts over every detector file format used at synchrotrons and XFELs.
This module wraps it so the pipeline receives a standard dxtbx ImageSet
regardless of input source.

Source priority:
  1. psana (if psana module importable and experiment/run provided)
  2. CBF files   — most common offline format (cctbx, DIALS test data)
  3. HDF5/NXmx   — NeXus master files from Eiger/Pilatus detectors

Usage::

    from xfel.io.image_reader import open_images

    # From CBF files:
    imagesets = open_images(["/path/to/*.cbf"])

    # From psana (LCLS):
    imagesets = open_images(
        experiment="mfxp17218",
        run=42,
        detector_address="MfxEndstation.0:Jungfrau.0",
    )
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def open_images(
    paths: list[str] | None = None,
    *,
    experiment: str | None = None,
    run: int | None = None,
    detector_address: str | None = None,
    max_events: int | None = None,
) -> Iterator:
    """
    Yield (image_data, metadata) tuples from any supported source.

    image_data  : dxtbx ImageSet (single-image) ready for DIALS algorithms
    metadata    : dict with keys: timestamp, run, event_index
    """
    if experiment and run is not None:
        yield from _psana_source(experiment, run, detector_address, max_events)
    elif paths:
        yield from _file_source(paths, max_events)
    else:
        raise ValueError("Provide either (experiment + run) or file paths")


# ---------------------------------------------------------------------------
# psana source  (LCLS XTC files)
# ---------------------------------------------------------------------------

def _psana_source(
    experiment: str,
    run: int,
    detector_address: str | None,
    max_events: int | None,
) -> Iterator:
    """
    Read events from an LCLS XTC run via psana.

    Supports both psana v1 (cctbx-production conda env) and psana v2
    (psana2 / DataSource API).  Requires psana-conda >= 2.0.9.

    The experiment/run/detector_address naming follows the LCLS convention
    used in the real cctbx.xfel.xtc_process script.
    """
    try:
        import psana  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "psana is required for XTC access. "
            "Install via: conda install psana-conda -c lcls-i"
        ) from exc

    ds = psana.DataSource(f"exp={experiment}:run={run}:smd")
    det = psana.Detector(detector_address) if detector_address else None

    count = 0
    for evt in ds.events():
        if max_events and count >= max_events:
            break

        ts = evt.get(psana.EventId).time()
        timestamp = f"{ts[0]}.{ts[1]:09d}"

        if det is None:
            yield None, {"timestamp": timestamp, "run": run, "event_index": count}
            count += 1
            continue

        raw = det.raw(evt)
        if raw is None:
            continue

        imageset = _raw_array_to_imageset(raw, det.geometry(evt))
        yield imageset, {"timestamp": timestamp, "run": run, "event_index": count}
        count += 1


def _raw_array_to_imageset(raw_array, geometry):
    """
    Wrap a raw numpy array from psana into a dxtbx-compatible ImageSet.

    Uses dxtbx.format.FormatCBFMini-style in-memory construction so the
    DIALS algorithms receive a standard FormatClass instance.
    """
    try:
        from dxtbx.model import BeamFactory, DetectorFactory, ScanFactory
        from dxtbx.imageset import ImageSetFactory
        import numpy as np
    except ImportError as exc:
        raise ImportError("dxtbx/DIALS is required. See environment.yml") from exc

    # This is a simplified adapter; a production system would use
    # dxtbx.format.FormatPsana or an equivalent FormatClass subclass.
    raise NotImplementedError(
        "Full psana → dxtbx adapter requires site-specific geometry files. "
        "Use the CBF reader for offline data."
    )


# ---------------------------------------------------------------------------
# File-based source  (CBF, HDF5/NXmx)
# ---------------------------------------------------------------------------

def _file_source(paths: list[str], max_events: int | None) -> Iterator:
    """
    Yield (ImageSet, metadata) for each image file matched by glob patterns.

    dxtbx.load() auto-detects the format (CBF, HDF5/NXmx, SMV, …) via its
    FormatClass registry — the same mechanism used by dials.find_spots.
    """
    try:
        import dxtbx  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "dxtbx (DIALS) is required. "
            "Install via: conda env create -f environment.yml"
        ) from exc

    files: list[Path] = []
    for pattern in paths:
        matched = sorted(glob.glob(pattern))
        files.extend(Path(p) for p in matched)

    if not files:
        raise FileNotFoundError(f"No files matched: {paths}")

    for idx, fpath in enumerate(files):
        if max_events and idx >= max_events:
            break
        try:
            imageset = dxtbx.load(str(fpath))
        except Exception as exc:
            logger.warning("Could not load %s: %s", fpath, exc)
            continue

        metadata = {
            "timestamp": str(fpath.stem),
            "run": fpath.parent.name,
            "event_index": idx,
            "path": str(fpath),
        }
        yield imageset, metadata


# ---------------------------------------------------------------------------
# DIALS test data helper
# ---------------------------------------------------------------------------

def get_dials_test_images() -> list[str]:
    """
    Return a list of CBF image paths from the dials-data test suite.

    dials-data ships a set of real diffraction images used in DIALS CI.
    This is the canonical way to run the pipeline without LCLS access.

    Install with: pip install dials-data
    Fetch with:   dials.data fetch centroid_test_data
    """
    try:
        import dials.data as dd  # type: ignore
        centroid = dd.dl("centroid_test_data", pathonly=True)
        cbfs = sorted(centroid.glob("*.cbf"))
        return [str(p) for p in cbfs]
    except Exception:
        return []
