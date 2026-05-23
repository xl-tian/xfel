# XFEL Superfacility Workflow Simulation

A Python reimplementation of the real-time XFEL data analysis pipeline described in:

> Blaschke et al. (2021) **"Real-Time XFEL Data Analysis at SLAC and NERSC:  
> a Trial Run of Nascent Exascale Experimental Data Analysis"**  
> arXiv:2106.11469v3

---

## Overview

X-ray Free Electron Lasers (XFELs) produce intense X-ray pulses used to determine molecular structures of unknown samples (including COVID-19 viral proteins). This simulation reproduces the **Superfacility workflow** used to analyze LCLS experiment data at NERSC in real time, achieving a turnaround time of under 10 minutes from data acquisition to molecular reconstruction.

### What is simulated

| Component | Paper section | Implementation |
|-----------|--------------|----------------|
| Data transfer pipeline (Kafka + XRootD) | §2.1 | `xfel/data_mover.py` |
| Pipeline management (tags, trials) | §2.2 | `xfel/database.py` |
| MPI producer/consumer workers | §2.3, Fig. 4 | `xfel/worker.py` |
| Pipeline stages (spot finding → merging) | §2.3 | `xfel/pipeline.py` |
| MySQL workflow orchestration | §2.4 | `xfel/database.py` (SQLite) |
| Computational weather plots | Fig. 7 | `xfel/weather_plot.py` |
| Weak scaling study | Fig. 5 | `xfel/scaling.py` |
| Timing distributions | Fig. 6 | `xfel/scaling.py` |

### Pipeline stages

Each diffraction image passes through up to five sequential stages (Table 1 from the paper):

```
(i)   Spot finding   — identify Bragg spots in a diffraction image
(ii)  Indexing       — associate each Bragg spot with a Miller index
(iii) Refinement     — refine unknown model parameters
(iv)  Integration    — integrate Bragg spot intensities, subtract background
(v)   Merging        — scale images and combine repeated measurements
```

Each stage has a **success rate** (fraction of images that pass to the next stage). Images that fail at any stage are dropped from subsequent stages — reproducing the lossy pipeline described in Table 1 of the paper.

**Experiments reproduced:**

| Experiment | Description | Spot finding | Indexing |
|-----------|-------------|-------------|---------|
| LV95 | Small molecules / materials science | 6% | 25% |
| P175 | COVID-19 viral proteins | 49% | 7% |

---

## Installation

```bash
# Clone and install dependencies
pip install -r requirements.txt

# (Optional) install as a package
pip install -e .
```

**Requirements:** Python 3.10+, numpy, scipy, matplotlib, mpi4py, tqdm, rich

---

## Quick Start

### 1. Run a basic simulation

```bash
# Simulate P175 (COVID-19 protein crystallography) with 8 MPI ranks, 200 images
python -m xfel.simulate --experiment P175 --n-ranks 8 --n-images 200

# Simulate LV95 (small molecules)
python -m xfel.simulate --experiment LV95 --n-ranks 8 --n-images 200

# Simulate both experiments
python -m xfel.simulate --experiment both --n-ranks 8 --n-images 200
```

Output is written to `results/` (configurable with `--output-dir`):
- `<experiment>_weather_plot.png`       — computational weather plot (Fig. 7)
- `<experiment>_timing_distribution.png` — processing time PDF (Fig. 6)
- `<experiment>_stats.json`             — full statistics

### 2. Weak scaling study (Fig. 5)

```bash
# Reproduce the weak-scaling benchmark
python -m xfel.simulate --experiment P175 --scaling --n-ranks 32 --images-per-rank 20
```

Generates `results/P175_scaling.png` showing average time per image vs. rank count.

### 3. Three-panel weather plot comparison (Fig. 7)

```bash
# Reproduce the MPI-bound / I/O-bound / Optimised comparison
python -m xfel.simulate --experiment LV95 --weather-comparison --n-ranks 8
```

Generates `results/LV95_weather_comparison.png` with three side-by-side panels.

### 4. All outputs at once

```bash
python -m xfel.simulate \
  --experiment both \
  --n-ranks 16 \
  --n-images 400 \
  --scaling \
  --weather-comparison \
  --output-dir results/
```

---

## Python API

```python
from xfel.pipeline import LV95_CONFIG, P175_CONFIG, ExperimentConfig
from xfel.worker import MPISimulator
from xfel.weather_plot import build_weather_plot
from xfel.database import WorkflowDB
from xfel.scaling import run_scaling_study, plot_scaling

# 1. Run a simulation
sim = MPISimulator(P175_CONFIG, n_ranks=8, n_images=500, seed=42)
results, wall_seconds = sim.run()

# 2. Store results in a workflow database
db = WorkflowDB("workflow.db")
run_id = db.create_run("P175_test", n_images=500, tags=["batch1"])
trial_id = db.create_trial(run_id, {"n_ranks": 8})
db.commit_results(trial_id, results)

print(f"Success rate: {db.success_rate(trial_id):.1%}")
print(f"Stage summary: {db.stage_summary(trial_id)}")

# 3. Generate a weather plot
fig, ax = build_weather_plot(results, n_ranks=8, title="P175 Weather Plot")
fig.savefig("weather.png", dpi=150)

# 4. Weak scaling study
scaling_data = run_scaling_study(P175_CONFIG, [2, 4, 8, 16], images_per_rank=30)
fig, _ = plot_scaling(scaling_data, output_path="scaling.png")

# 5. Custom experiment configuration
custom = ExperimentConfig(
    name="custom",
    n_images=1_000_000,
    spot_finding_success=0.30,
    indexing_success=0.15,
    refinement_success=0.95,
    integration_success=0.99,
)
sim = MPISimulator(custom, n_ranks=4, n_images=100)
results, _ = sim.run()
```

---

## Module Reference

### `xfel/pipeline.py`
Core pipeline stages and data structures.

- `ExperimentConfig` — parameters for one experiment (success rates, timing distributions)
- `LV95_CONFIG`, `P175_CONFIG` — pre-defined configs matching Table 1 of the paper
- `XFELPipeline` — runs one image through all stages sequentially
- `ImageResult` — per-image result (stages completed, timing per stage, success)
- `stage_statistics(results, stage)` — compute mean/median/p95 for one stage

### `xfel/worker.py`
MPI producer/consumer simulation using Python `multiprocessing`.

- `MPISimulator(config, n_ranks, n_images, seed)` — sets up ranks
- `.run()` → `(results, wall_seconds)` — executes the job and collects results
- `throughput_per_image(results)` — average simulated processing time per image

### `xfel/weather_plot.py`
Computational weather plots (Fig. 7 reproduction).

- `build_weather_plot(results, n_ranks, ...)` — single-panel weather plot
- `compare_weather_plots(scenario_results, ...)` — multi-panel comparison

Colour scheme matches the paper: red = Init/IO, green = Spot finding, blue = Indexing, dark green = Refinement, black = Integration.

### `xfel/database.py`
SQLite workflow orchestration (replaces MySQL/Spin from §2.4).

- `WorkflowDB(db_path)` — create or open a database
- `.create_run(name, n_images, tags)` — register a new data-collection run
- `.create_trial(run_id, parameters)` — register a new processing trial
- `.commit_results(trial_id, results)` — batch-insert image results
- `.success_rate(trial_id)` — overall fraction of successfully processed images
- `.stage_summary(trial_id)` — per-stage counts and mean times
- `.worker_stats(trial_id)` — per-rank image count (load-balance check)

### `xfel/data_mover.py`
Simulated Kafka + XRootD data mover (§2.1).

- `DataMover(transfer_rate_gbps, ...)` — priority-queue-based mover
- `.log_run_complete(run)` — signal that a run is ready to transfer
- `.start()` / `.stop()` — manage background transfer thread
- `ExperimentSimulator(n_runs, images_per_run)` — generate test run metadata

### `xfel/scaling.py`
Weak scaling analysis and plotting (Fig. 5 & 6).

- `run_scaling_study(config, rank_counts, images_per_rank)` — sweep rank counts
- `plot_scaling(data, ...)` — average time per image vs. rank count (Fig. 5)
- `plot_timing_distribution(results, ...)` — probability density of stage times (Fig. 6)
- `print_scaling_table(data)` — formatted ASCII summary table

### `xfel/simulate.py`
End-to-end simulation runner.

- `run_experiment(config, n_ranks, n_images, output_dir)` — full run with all outputs
- `run_scaling_experiment(...)` — scaling study with plot
- `run_weather_comparison(...)` — three-panel Fig. 7 reproduction
- `main()` — CLI entry point

---

## Running Tests

```bash
# Run all tests (from the repository root)
python -m pytest tests/ -v

# Run a specific test module
python -m pytest tests/test_pipeline.py -v
python -m pytest tests/test_worker.py -v
python -m pytest tests/test_database.py -v
python -m pytest tests/test_weather_plot.py -v
python -m pytest tests/test_scaling.py -v
python -m pytest tests/test_simulate.py -v

# Run with coverage
pip install pytest-cov
python -m pytest tests/ --cov=xfel --cov-report=term-missing
```

---

## Design Notes

### Timing models
Stage durations are drawn from **log-normal distributions** (parameters `mu`, `sigma` in natural log scale), matching the strongly-peaked, heavy-tailed distributions shown in Fig. 6 of the paper. The multi-modal peaks in the indexing distribution (visible in the paper for protein data) are reproduced by using a larger sigma for P175.

### Simulation speed
Real XFEL processing takes ~1–7 seconds per image. All `time.sleep()` calls are scaled by 1/1000, so a 1 s stage completes in 1 ms of real time, making it practical to simulate thousands of images in seconds on a laptop.

### MPI emulation
The `multiprocessing` module replaces true MPI. One process acts as the producer (rank 0, distributes image IDs via a `Queue`) and N-1 processes act as consumers (worker ranks). This faithfully reproduces the flat-tree topology and load-balancing behaviour described in §2.3.

### Database
SQLite with WAL journal mode replaces the MySQL + NERSC Spin deployment from §2.4. The batch-commit pattern (single transaction for all results) mirrors the `LAST_INSERT_ID()` optimisation described in §3.3 that reduced 50 000 image logging from >1 hour to 0.07 seconds.

---

## Paper Figure Correspondence

| Paper figure | This implementation |
|---|---|
| Fig. 4 — MPI producer/consumer topology | `xfel/worker.py` `MPISimulator` |
| Fig. 5 — Weak scaling (avg time/image vs ranks) | `xfel/scaling.py` `plot_scaling()` |
| Fig. 6 — Timing distribution PDF per stage | `xfel/scaling.py` `plot_timing_distribution()` |
| Fig. 7 — Computational weather plots | `xfel/weather_plot.py` `build_weather_plot()` |
| Fig. 8 — Processing delay histogram | `xfel/database.py` `delay_histogram()` |
| Table 1 — Stage counts and success rates | `xfel/pipeline.py` `LV95_CONFIG`, `P175_CONFIG` |

---

## Reference

```
@article{blaschke2021,
  title   = {Real-Time {XFEL} Data Analysis at {SLAC} and {NERSC}:
             a Trial Run of Nascent Exascale Experimental Data Analysis},
  author  = {Blaschke, Johannes P. and Brewster, Aaron S. and Paley, Daniel W.
             and Mendez, Derek and Bhowmick, Asmit and Sauter, Nicholas K.
             and Kr{\"o}ger, Wilko and Shankar, Murali and Enders, Bjoern
             and Bard, Deborah},
  journal = {arXiv preprint arXiv:2106.11469},
  year    = {2021}
}
```
