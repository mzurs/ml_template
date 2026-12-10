"""Command-line interface.

The CLI translates a user's command into a pipeline call. It should not implement data
processing, model training, or metric calculations itself.
"""

import argparse
import json
from pathlib import Path

from ml_template.config import load_config, project_path
from ml_template.pipelines.data_pipeline import run_data_pipeline
from ml_template.pipelines.evaluation_pipeline import run_evaluation_pipeline
from ml_template.pipelines.inference_pipeline import run_inference_pipeline
from ml_template.pipelines.training_pipeline import run_training_pipeline


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser. Add a new subcommand here when a new workflow is introduced."""
    parser = argparse.ArgumentParser(
        prog="ml-template",
        description="Run modular machine-learning research workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("data", "train"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--config", required=True, help="Path to an experiment YAML.")

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--config", required=True)
    evaluate_parser.add_argument("--checkpoint", default=None, help="Checkpoint path; newest run if omitted.")
    evaluate_parser.add_argument("--split", choices=("validation", "test"), default="test")

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--config", required=True)
    predict_parser.add_argument("--checkpoint", default=None)
    predict_parser.add_argument("--input", required=True, help="CSV/Parquet/JSON input file.")
    predict_parser.add_argument("--output", default=None, help="Prediction output CSV path.")

    return parser


def find_latest_checkpoint(config: dict) -> Path:
    """Find the newest checkpoint under the configured runs directory."""
    runs_root = project_path(config, config["output"]["runs_dir"])
    candidates = list(runs_root.glob("*/checkpoints/model.joblib"))
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoints found under {runs_root}. Run the train command first."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to the appropriate pipeline."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)

    if args.command == "data":
        splits = run_data_pipeline(config)
        print(
            json.dumps(
                {
                    "train_rows": len(splits.train),
                    "validation_rows": len(splits.validation),
                    "test_rows": len(splits.test),
                },
                indent=2,
            )
        )
        return

    if args.command == "train":
        result = run_training_pipeline(config)
        print(json.dumps(result.__dict__, indent=2))
        return

    if args.command == "evaluate":
        checkpoint = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(config)
        result = run_evaluation_pipeline(config, checkpoint, args.split)
        print(json.dumps(result, indent=2, default=str))
        return

    if args.command == "predict":
        checkpoint = Path(args.checkpoint) if args.checkpoint else find_latest_checkpoint(config)
        result = run_inference_pipeline(
            config=config,
            checkpoint_path=checkpoint,
            input_path=Path(args.input),
            output_path=Path(args.output) if args.output else None,
        )
        print(json.dumps(result, indent=2, default=str))
