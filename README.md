# Anonymous Supplementary Code

This repository contains the source code accompanying an anonymous paper submission.

## Repository Structure

```
.
├── src/                  # Core C++ implementation
├── python/               # Pybind11 wrapper
├── Experiment/           # Experimental scripts
├── test/                 # Example scripts
├── setup.py
└── README.md
```

## Prerequisites

The project has been tested on Linux.

Requirements:

- A compiler with C++17 support
- CMake >= 3.27
- Ninja >= 1.10 (optional)
- Eigen >= 3.3
- Boost >= 1.71
- Python >= 3.8
- pybind11

Install pybind11:

```bash
pip install pybind11
```

## Installation

### Install the Python extension

```bash
python3 setup.py install
```

### Build the C++ library

```bash
mkdir build
cd build
cmake ..
make
```

## Experiments

Experimental scripts are provided in the `Experiment` directory.

## Datasets

Datasets and ground-truth files are **not included**.

Before running the experiments, replace

```
PATH_TO_DATASET
PATH_TO_GROUND_TRUTH
```

with the corresponding locations on your local machine.

## Notes

This repository contains source code only.

The following items are intentionally excluded:

- datasets
- ground-truth files
- cached files
- experimental outputs
- figures
- log files