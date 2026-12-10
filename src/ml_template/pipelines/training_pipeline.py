"""Training pipeline: prepare data -> build model -> fit -> validate -> save artifacts.

This file is intentionally an orchestration layer. The estimator construction lives in
models/, fitting lives in training/, and metric calculation lives in evaluation/.
"""

from datetime import datetime, timezone
from pathlib import Path

from ml_template.config import project_path
from ml_template.evaluation.error_analysis import save_misclassified
from ml_template.evaluation.evaluator import evaluate_model
from ml_template.evaluation.plots import save_confusion_matrix
from ml_template.logging_utils import configure_logging, get_logger
from ml_template.models.factory import build_model
from ml_template.paths import create_run_directory, save_config_snapshot, write_json
from ml_template.pipelines.data_pipeline import run_data_pipeline
from ml_template.randomness import set_seed
from ml_template.tracking.json_tracker import JsonExperimentTracker
from ml_template.training.checkpointing import save_checkpoint
from ml_template.training.trainer import Trainer


def run_training_pipeline(config: dict):
    """Execute one training run and return a RunResult.

    Validation metrics are useful for development and model selection. The test split is
    intentionally not evaluated here; use the separate `evaluate --split test` command
    when you are ready for a final evaluation.
    """
    seed = int(config["training"].get("random_seed", config["data"].get("random_seed", 42)))
    set_seed(seed)

    run_id, run_dir = create_run_directory(config)
    logger = configure_logging(run_dir / "training.log")
    logger.info("Starting run %s", run_id)
    save_config_snapshot(config, run_dir / "config.yaml")

    splits = run_data_pipeline(config)
    target = config["data"]["target_column"]

    model = build_model(config)
    trainer = Trainer()
    fitted_model = trainer.fit(model, splits.train, target)

    checkpoint_path = run_dir / "checkpoints" / "model.joblib"
    save_checkpoint(
        fitted_model,
        checkpoint_path,
        metadata={
            "run_id": run_id,
            "model_name": config["model"]["name"],
            "seed": seed,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

    X_validation = splits.validation.drop(columns=[target])
    y_validation = splits.validation[target]
    metrics, predictions = evaluate_model(fitted_model, X_validation, y_validation, config)

    validation_dir = run_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    write_json(validation_dir / "metrics.json", metrics)
    predictions.to_csv(validation_dir / "predictions.csv", index=False)
    save_confusion_matrix(
        y_validation,
        predictions["predicted_label"],
        validation_dir / "confusion_matrix.png",
    )
    save_misclassified(
        X_validation,
        predictions,
        validation_dir / "misclassified.csv",
    )

    tracker = JsonExperimentTracker(run_dir)
    tracker.log_parameters(
        {
            "project": config["project"],
            "data": config["data"],
            "model": config["model"],
            "training": config["training"],
            "evaluation": config["evaluation"],
        }
    )
    tracker.log_metrics(metrics)
    tracker.log_artifact(checkpoint_path)

    metadata = {
        "run_id": run_id,
        "run_directory": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "seed": seed,
        "validation_metrics": metrics,
    }
    write_json(run_dir / "metadata.json", metadata)
    logger.info("Training complete. Checkpoint: %s", checkpoint_path)

    from ml_template.contracts import RunResult

    return RunResult(
        run_id=run_id,
        run_dir=str(run_dir),
        checkpoint_path=str(checkpoint_path),
        validation_metrics=metrics,
    )
