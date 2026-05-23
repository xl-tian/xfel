"""
MPI producer/consumer model for XFEL image processing.

Simulates the distributed computing described in Section 2.3 and Fig. 4 of the
paper using Python multiprocessing to emulate MPI ranks on a single machine.

Architecture:
  Rank 0 (producer): distributes image IDs to worker ranks, collects results.
  Ranks 1..N (consumers): process each image through the pipeline stages.

This matches the flat-tree MPI topology described in the paper where rank 0
distributes offsets into the raw data files to the worker ranks.
"""

import time
import queue
import multiprocessing as mp
from multiprocessing import Queue, Process, Value
from typing import Optional
import numpy as np

from .pipeline import XFELPipeline, ExperimentConfig, ImageResult, Stage


# Sentinel value that signals workers to shut down
_STOP = None


def _worker_process(rank: int, config: ExperimentConfig, task_queue: Queue,
                    result_queue: Queue, wall_start_val: float,
                    seed: int) -> None:
    """
    Worker (consumer) process — emulates a non-root MPI rank.

    Pulls image IDs from task_queue, runs them through the pipeline,
    and pushes ImageResult objects to result_queue.
    """
    rng = np.random.default_rng(seed + rank)
    pipeline = XFELPipeline(config, rng=rng)

    while True:
        try:
            image_id = task_queue.get(timeout=5.0)
        except queue.Empty:
            break

        if image_id is _STOP:
            break

        result = pipeline.process_image(image_id, rank, wall_start_val)
        result_queue.put(result)


class MPISimulator:
    """
    Simulates an MPI producer/consumer job processing XFEL diffraction images.

    Matches the pattern described in Fig. 4 of the paper: one root rank (rank 0)
    distributes image work to N-1 worker ranks.  Results are collected and
    returned for analysis and visualisation.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment parameters (success rates, timing distributions).
    n_ranks : int
        Total number of MPI ranks (1 producer + (n_ranks-1) consumers).
    n_images : int, optional
        Number of images to process. Defaults to config.n_images but can be
        set lower for quick testing.
    seed : int
        Base random seed; each worker gets seed+rank for reproducibility.
    """

    def __init__(self, config: ExperimentConfig, n_ranks: int = 8,
                 n_images: Optional[int] = None, seed: int = 42):
        if n_ranks < 2:
            raise ValueError("n_ranks must be >= 2 (1 producer + 1 consumer)")
        self.config = config
        self.n_ranks = n_ranks
        self.n_workers = n_ranks - 1
        self.n_images = n_images if n_images is not None else config.n_images
        self.seed = seed

    def run(self) -> tuple[list[ImageResult], float]:
        """
        Execute the producer/consumer pipeline.

        Returns
        -------
        results : list[ImageResult]
            One result per image.
        elapsed : float
            Wall-clock time for the whole job (seconds, simulation-scale).
        """
        task_queue: Queue = mp.Queue(maxsize=self.n_workers * 4)
        result_queue: Queue = mp.Queue()

        wall_start = time.perf_counter()

        workers = [
            Process(
                target=_worker_process,
                args=(rank, self.config, task_queue, result_queue,
                      wall_start, self.seed),
                daemon=True,
            )
            for rank in range(1, self.n_ranks)
        ]
        for w in workers:
            w.start()

        # Producer (rank 0): distribute image IDs
        for image_id in range(self.n_images):
            task_queue.put(image_id)

        # Send stop sentinels — one per worker
        for _ in range(self.n_workers):
            task_queue.put(_STOP)

        # Collect results
        results: list[ImageResult] = []
        for _ in range(self.n_images):
            results.append(result_queue.get())

        for w in workers:
            w.join(timeout=30)

        elapsed = time.perf_counter() - wall_start
        return results, elapsed


def throughput_per_image(results: list[ImageResult]) -> float:
    """
    Compute average simulated (physics-scale) wall-clock time per image.

    Uses the sum of stage durations per image as the processing time;
    MPI communication overhead is not modelled here.
    """
    if not results:
        return 0.0
    total = sum(
        sum(r.stage_times.values()) for r in results
    )
    return total / len(results)
