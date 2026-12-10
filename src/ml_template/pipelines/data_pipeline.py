"""Data pipeline: source file -> validation -> deterministic train/validation/test splits."""

from ml_template.config import project_path
from ml_template.contracts import DatasetSplits
from ml_template.data.ingestion import load_frame
from ml_template.data.splitting import split_dataset
from ml_template.data.validation import validate_dataset
from ml_template.logging_utils import get_logger


def run_data_pipeline(config: dict) -> DatasetSplits:
    """Run the configured data preparation workflow and return named splits."""
    logger = get_logger("pipelines.data")
    data_path = project_path(config, config["data"]["path"])
    target = config["data"]["target_column"]

    logger.info("Loading dataset from %s", data_path)
    frame = load_frame(data_path)
    validate_dataset(frame, target)

    splits = split_dataset(frame, config)
    logger.info(
        "Data splits created: train=%d, validation=%d, test=%d",
        len(splits.train),
        len(splits.validation),
        len(splits.test),
    )
    return splits
