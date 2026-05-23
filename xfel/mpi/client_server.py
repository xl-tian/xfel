"""
Real mpi4py client-server mode for XFEL image processing.

Mirrors the client-server parallelisation described in §2.3 and implemented
in cctbx_project/xfel/command_line/xtc_process.py:

  Rank 0  — SERVER: iterates events, sends image paths to free workers,
             collects ProcessingResult objects, writes to DB.
  Ranks 1..N-1 — CLIENTS: receive image paths, run DIALSProcessor,
                 return ProcessingResult to server.

This is the same flat-tree MPI topology shown in Fig. 4 of the paper.

Usage (launch with mpirun)::

    mpirun -n 8 python -m xfel.scripts.xtc_process \\
        --experiment mfxp17218 --run 42 --trial 0 --rungroup 0

Or for local file-based processing::

    mpirun -n 4 python -m xfel.scripts.xtc_process \\
        --files "/data/*.cbf" --trial 0 --rungroup 0
"""

from __future__ import annotations

import logging
import pickle
from typing import Callable, Iterator, Optional

logger = logging.getLogger(__name__)

# MPI tags
_TAG_WORK   = 1   # server → client: (metadata, image_bytes) or STOP
_TAG_RESULT = 2   # client → server: ProcessingResult (pickled)
_STOP       = None


def run_client_server(
    image_source: Iterator,
    processor_factory: Callable,
    on_result: Callable,
    comm=None,
):
    """
    Entry point for the MPI client-server loop.

    Parameters
    ----------
    image_source : Iterator
        Yields (imageset, metadata) pairs.  Only consumed by rank 0.
    processor_factory : callable
        Called on each worker rank to create a DIALSProcessor instance.
        Signature: () -> DIALSProcessor
    on_result : callable
        Called on rank 0 with each ProcessingResult.
        Signature: (result: ProcessingResult) -> None
    comm : MPI.Comm | None
        MPI communicator; defaults to COMM_WORLD.
    """
    try:
        from mpi4py import MPI  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "mpi4py is required. Install: conda install mpi4py -c conda-forge"
        ) from exc

    if comm is None:
        comm = MPI.COMM_WORLD

    rank = comm.Get_rank()
    size = comm.Get_size()

    if size < 2:
        raise RuntimeError("Need at least 2 MPI ranks (1 server + 1 client)")

    if rank == 0:
        _server(comm, size, image_source, on_result)
    else:
        _client(comm, processor_factory())


# ---------------------------------------------------------------------------
# Server (rank 0)
# ---------------------------------------------------------------------------

def _server(comm, size: int, image_source: Iterator, on_result: Callable):
    """
    Rank 0: distribute images to workers, collect and dispatch results.

    Uses a work-queue pattern: send a new image to a worker as soon as
    it returns a result, keeping all workers busy.
    """
    from mpi4py import MPI

    n_workers = size - 1
    active = 0  # workers currently processing

    send_iter = iter(image_source)
    exhausted = False

    # Seed all workers with their first image
    for dest in range(1, size):
        try:
            imageset, meta = next(send_iter)
            _send_work(comm, dest, imageset, meta)
            active += 1
        except StopIteration:
            exhausted = True
            _send_stop(comm, dest)

    while active > 0:
        result = _recv_result(comm, MPI.ANY_SOURCE)
        active -= 1
        on_result(result)

        if not exhausted:
            try:
                imageset, meta = next(send_iter)
                _send_work(comm, result._source_rank, imageset, meta)
                active += 1
            except StopIteration:
                exhausted = True
                _send_stop(comm, result._source_rank)
        else:
            _send_stop(comm, result._source_rank)

    logger.info("Server: all images processed")


def _send_work(comm, dest: int, imageset, meta: dict):
    payload = pickle.dumps((imageset, meta), protocol=pickle.HIGHEST_PROTOCOL)
    comm.send(len(payload), dest=dest, tag=_TAG_WORK)
    comm.Send([bytearray(payload), len(payload)], dest=dest, tag=_TAG_WORK)


def _send_stop(comm, dest: int):
    comm.send(_STOP, dest=dest, tag=_TAG_WORK)


def _recv_result(comm, source):
    from mpi4py import MPI
    status = MPI.Status()
    n = comm.recv(source=source, tag=_TAG_RESULT, status=status)
    buf = bytearray(n)
    comm.Recv([buf, n], source=status.Get_source(), tag=_TAG_RESULT)
    result = pickle.loads(buf)
    result._source_rank = status.Get_source()
    return result


# ---------------------------------------------------------------------------
# Client (ranks 1..N-1)
# ---------------------------------------------------------------------------

def _client(comm, processor):
    """
    Worker rank: receive images, run DIALSProcessor, send results back.
    """
    from mpi4py import MPI

    rank = comm.Get_rank()
    logger.info("Worker rank %d ready", rank)

    while True:
        msg = comm.recv(source=0, tag=_TAG_WORK)
        if msg is _STOP:
            break

        n_bytes = msg
        buf = bytearray(n_bytes)
        comm.Recv([buf, n_bytes], source=0, tag=_TAG_WORK)
        imageset, meta = pickle.loads(buf)

        try:
            result = processor.process(imageset, meta)
        except Exception as exc:
            logger.error("Rank %d processing error: %s", rank, exc)
            from xfel.pipeline.processor import ProcessingResult
            result = ProcessingResult(
                image_path=meta.get("path", ""),
                timestamp=meta.get("timestamp", ""),
                run=str(meta.get("run", "")),
                event_index=meta.get("event_index", 0),
            )

        payload = pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
        comm.send(len(payload), dest=0, tag=_TAG_RESULT)
        comm.Send([bytearray(payload), len(payload)], dest=0, tag=_TAG_RESULT)

    logger.info("Worker rank %d shutting down", rank)


# ---------------------------------------------------------------------------
# MPI striping mode  (alternative — each rank processes every N-th event)
# ---------------------------------------------------------------------------

def run_striped(
    image_source: Iterator,
    processor_factory: Callable,
    on_result: Callable,
    comm=None,
):
    """
    Striped parallelism: rank i processes events i, i+N, i+2N, …

    Simpler than client-server but gives worse load balance when image
    processing times vary widely (as they do in SFX — some images take
    10× longer than others due to indexing).  The paper uses client-server
    for this reason.
    """
    try:
        from mpi4py import MPI  # type: ignore
    except ImportError as exc:
        raise ImportError("mpi4py is required") from exc

    if comm is None:
        comm = MPI.COMM_WORLD

    rank  = comm.Get_rank()
    size  = comm.Get_size()
    proc  = processor_factory()

    for idx, (imageset, meta) in enumerate(image_source):
        if idx % size != rank:
            continue
        try:
            result = proc.process(imageset, meta)
        except Exception as exc:
            logger.error("Rank %d event %d error: %s", rank, idx, exc)
            continue
        on_result(result)
