"""Inference pipeline: load a trained model and predict on new records."""

from pathlib import Path

import pandas as pd

from ml_template.config import project_path
from ml_template.data.ingestion import load_frame
from ml_template.evaluation.predictions import create_prediction_frame
from ml_template.logging_utils import get_logger
from ml_template.training.checkpointing import load_checkpoint


def run_inference_pipeline(
    config: dict,
    checkpoint_path: Path,
    input_path: Path,
    output_path: Path | None = None,
) -> dict:
    """Generate predictions without requiring labels.

    If the input contains the configured target column, it is removed before prediction.
    This makes it convenient to demonstrate inference on the included labelled example file.
    """
    logger = get_logger("pipelines.inference")
    model = load_checkpoint(checkpoint_path)
    frame = load_frame(input_path)
    target = config["data"]["target_column"]
    features = frame.drop(columns=[target]) if target in frame.columns else frame

    labels = model.predict(features)
    probabilities = model.predict_proba(features) if hasattr(model, "predict_proba") else None
    predictions = create_prediction_frame(features, labels, probabilities, getattr(model, "classes_", None))

    if output_path is None:
        output_path = project_path(config, "artifacts/predictions/predictions.csv")
    elif not output_path.is_absolute():
        output_path = project_path(config, output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    logger.info("Wrote %d predictions to %s", len(predictions), output_path)

    return {"input": str(input_path), "output": str(output_path), "rows": len(predictions)}
