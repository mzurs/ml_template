#!/usr/bin/env bash
# Example launcher for a Kaggle notebook/terminal after the project has been copied
# or downloaded into the Kaggle runtime. This script does not perform code synchronization.
set -euo pipefail
python -m pip install -e ".[dev]"
python main.py train --config "${1:-configs/experiments/demo_logistic_regression.yaml}"
