from setuptools import setup, find_packages

setup(
    name="xfel-pipeline",
    version="2.0.0",
    description=(
        "Real-time XFEL data analysis pipeline — "
        "DIALS + psana + MPI + MySQL (Blaschke et al. 2021)"
    ),
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    install_requires=[
        "mysql-connector-python",
        "kafka-python>=2.0",
    ],
    extras_require={
        "dials": ["dials", "dxtbx", "cctbx"],
        "mpi":   ["mpi4py>=3.1"],
        "test":  ["pytest", "pytest-xdist", "dials-data"],
    },
    entry_points={
        "console_scripts": [
            "xfel-process=xfel.scripts.xtc_process:main",
        ]
    },
    package_data={
        "xfel": ["db/schema.sql", "db/schema_sqlite.sql"],
    },
)
