#!/usr/bin/env bash
# Run from the project root after `uv sync --extra dev`.
set -euo pipefail
uv run ml-template train --config "${1:-configs/experiments/demo_logistic_regression.yaml}"
