from setuptools import setup, find_packages

setup(
    name="xfel-simulation",
    version="1.0.0",
    description=(
        "XFEL Superfacility workflow simulation — reimplementation of "
        "Blaschke et al. 2021 (arXiv:2106.11469)"
    ),
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "matplotlib>=3.7",
        "mpi4py>=3.1",
        "tqdm>=4.65",
        "rich>=13.0",
    ],
    entry_points={
        "console_scripts": [
            "xfel-simulate=xfel.simulate:main",
        ]
    },
)
