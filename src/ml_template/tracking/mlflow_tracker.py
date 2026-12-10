"""Optional MLflow adapter.

Install with `uv sync --extra tracking`. Configure the tracking URI through an environment
variable or MLflow configuration. Do not make MLflow a hard dependency of the core project.
"""

from ml_template.tracking.experiment_tracker import ExperimentTracker


class MLflowTracker(ExperimentTracker):
    """Log to an active MLflow run; start/stop the run in your pipeline or context manager."""

    def __init__(self):
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError("Install MLflow with `uv sync --extra tracking`.") from exc
        self.mlflow = mlflow

    def log_parameters(self, parameters: dict) -> None:
        self.mlflow.log_params(_flatten(parameters))

    def log_metrics(self, metrics: dict) -> None:
        self.mlflow.log_metrics(
            {key: float(value) for key, value in metrics.items() if value is not None}
        )

    def log_artifact(self, path) -> None:
        self.mlflow.log_artifact(str(path))


def _flatten(value: dict, prefix: str = "") -> dict[str, str]:
    """Flatten nested dictionaries because tracking systems often expect scalar params."""
    flattened = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, dict):
            flattened.update(_flatten(item, name))
        else:
            flattened[name] = str(item)
    return flattened
