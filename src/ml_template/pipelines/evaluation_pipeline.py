"""Standalone evaluation pipeline for an already-trained checkpoint."""

from datetime import datetime, timezone
from pathlib import Path

from ml_template.evaluation.error_analysis import save_misclassified
from ml_template.evaluation.evaluator import evaluate_model
from ml_template.evaluation.plots import save_confusion_matrix
from ml_template.logging_utils import configure_logging, get_logger
from ml_template.paths import write_json
from ml_template.pipelines.data_pipeline import run_data_pipeline
from ml_template.training.checkpointing import load_checkpoint


def run_evaluation_pipeline(
    config: dict,
    checkpoint_path: Path,
    split: str = "test",
) -> dict:
    """Evaluate a saved model on validation or test data and preserve the outputs."""
    checkpoint_path = checkpoint_path.expanduser().resolve()
    if split not in {"validation", "test"}:
        raise ValueError("split must be 'validation' or 'test'.")

    run_dir = checkpoint_path.parent.parent
    output_dir = run_dir / f"evaluation_{split}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "evaluation.log")
    logger = get_logger("pipelines.evaluation")

    logger.info("Loading checkpoint %s", checkpoint_path)
    model = load_checkpoint(checkpoint_path)
    splits = run_data_pipeline(config)
    frame = splits.validation if split == "validation" else splits.test
    target = config["data"]["target_column"]
    X = frame.drop(columns=[target])
    y = frame[target]

    metrics, predictions = evaluate_model(model, X, y, config)
    write_json(output_dir / "metrics.json", metrics)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    save_confusion_matrix(y, predictions["predicted_label"], output_dir / "confusion_matrix.png")
    save_misclassified(X, predictions, output_dir / "misclassified.csv")

    result = {
        "checkpoint": str(checkpoint_path),
        "split": split,
        "output_directory": str(output_dir),
        "metrics": metrics,
    }
    write_json(output_dir / "evaluation_summary.json", result)
    logger.info("Evaluation complete: %s", metrics)
    return result
