"""
Real-time XFEL data analysis pipeline.

Implements the Superfacility workflow from Blaschke et al. (2021)
using the actual software stack deployed at NERSC/LCLS:

  - DIALS / cctbx  — crystallography (spotfinding → indexing → refinement → integration)
  - psana          — LCLS data access (XTC files); falls back to CBF/HDF5
  - mpi4py         — real MPI client-server parallelism
  - MySQL          — workflow orchestration DB (schema from cctbx.xfel)
  - Kafka          — data-mover event stream

Environment requirements:
  conda env create -f environment.yml   # installs dials, psana-conda, mpi4py, etc.
  docker compose up -d                  # starts MySQL + Kafka locally
"""

__version__ = "2.0.0"
