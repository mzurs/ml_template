#!/usr/bin/env bash
# Example launcher for a Colab runtime after the project folder is available in /content.
# Mount Drive / copy code / install dependencies in the notebook before calling this script.
set -euo pipefail
python -m pip install -e ".[dev]"
python main.py train --config "${1:-configs/experiments/demo_logistic_regression.yaml}"
