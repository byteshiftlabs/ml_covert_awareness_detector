# Covert Awareness Detector

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/byteshiftlabs/ml_covert_awareness_detector/actions/workflows/ci.yml/badge.svg)](https://github.com/byteshiftlabs/ml_covert_awareness_detector/actions/workflows/ci.yml)
[![Dataset](https://img.shields.io/badge/Dataset-OpenNeuro%20ds006623-orange.svg)](https://openneuro.org/datasets/ds006623)

Machine learning pipeline for studying covert-awareness-related fMRI functional
connectivity during anesthesia.

> **Disclosure:** This software was developed with AI assistance under human supervision. The public release path is verified with the pinned lockfile and the automated test suite documented below.

## Overview

A Python research pipeline on the [Michigan Human Anesthesia fMRI Dataset](https://openneuro.org/datasets/ds006623) (OpenNeuro ds006623). It trains a connectivity-based classifier on the public derivatives and does **not** reproduce the main task-fMRI analysis of [Huang et al. (2018)](https://doi.org/10.1038/s41598-018-31436-z).

## Quick Start

This release requires Python 3.11+. It was verified with Python 3.12.3 on Ubuntu 24.04 WSL.

If `python3 --version` reports an older interpreter, install Python 3.11+ before creating `.venv`.

```bash
# Clone and set up
git clone https://github.com/byteshiftlabs/ml_covert_awareness_detector.git
cd ml_covert_awareness_detector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt

# Local verification: same pytest entrypoint used in CI
pytest

# Quick smoke run: downloads only the first 5 supported subjects
./run_quick_training.sh

# Full run: downloads the supported dataset and trains the default model
./run_full_training.sh
```

## How It Works

- **Data:** XCP-D preprocessed timeseries over 446 brain regions for 25 subjects, with up to seven conditions each. The loss-of-responsiveness condition is labelled unconscious and the other six conscious.
- **Features:** the connectivity matrix, graph summary statistics and ISD (Integration-Segregation Difference, efficiency minus clustering). ISD is a Python approximation of the [MATLAB reference](https://github.com/janghw4/Anesthesia-fMRI-functional-connectivity-and-balance-calculation) with simpler graph calculations, so values will not match MATLAB/BCT output.
- **Model:** XGBoost with PCA and SMOTE oversampling.
- **Evaluation:** leave-one-subject-out cross-validation, with imputation and PCA refit inside each fold. The decision threshold is chosen on the pooled held-out predictions.
- **Output:** metrics are written to `results/`. No model is saved, and there is no script for predicting on new scans.

## Project Structure

```
src/
  config.py               # Dataset paths, subject list, scan parameters
  data_loader.py          # Load timeseries, motion filtering, connectivity matrices
  download_dataset.py     # OpenNeuro dataset downloader
  features.py             # Approximate ISD, graph metrics, connectivity feature extraction
  pipeline.py             # Shared feature assembly and per-fold PCA/imputation fitting
  train.py                # Full training pipeline: XGBoost + PCA + SMOTE
  validate_model.py       # Overfitting checks and permutation tests

tests/                    # pytest test suite
docs/                     # Sphinx documentation

run_full_training.sh      # Automated training pipeline
run_quick_training.sh     # Smoke run on 5 subjects
pyproject.toml            # Project metadata and dependencies
requirements.txt          # Minimum-spec dependencies
requirements-lock.txt     # Release-verified lockfile
```

## Testing

CI runs `pytest` and `./run_quick_training.sh` with Python 3.12 and `requirements-lock.txt` on every push and pull request. The helper scripts need a Bash-compatible shell.

See [docs/](docs/) for longer documentation.

## Acknowledgments

**Original Research**: Huang, Hudetz, Mashour et al. — University of Michigan  
**Dataset**: [OpenNeuro ds006623](https://openneuro.org/datasets/ds006623) (CC0 Public Domain)  
**MATLAB Reference**: [Jang et al.](https://github.com/janghw4/Anesthesia-fMRI-functional-connectivity-and-balance-calculation)  
**This Implementation**: Independent Python ML pipeline by byteshiftlabs, built with AI assistance

## Citation

```bibtex
@article{huang2018covert,
  title     = {Brain imaging reveals covert consciousness during behavioral unresponsiveness induced by propofol},
  author    = {Huang, Zirui and others},
  journal   = {Scientific Reports},
  volume    = {8},
  pages     = {13195},
  year      = {2018},
  doi       = {10.1038/s41598-018-31436-z}
}
```

## License

MIT License — see [LICENSE](LICENSE).  
Dataset: CC0 (Public Domain).
