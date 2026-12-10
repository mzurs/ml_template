.PHONY: install test lint format data train evaluate

install:
	uv sync --extra dev

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

data:
	uv run ml-template data --config configs/experiments/demo_logistic_regression.yaml

train:
	uv run ml-template train --config configs/experiments/demo_logistic_regression.yaml

evaluate:
	uv run ml-template evaluate --config configs/experiments/demo_logistic_regression.yaml --split test
