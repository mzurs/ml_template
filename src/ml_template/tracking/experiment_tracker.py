"""Tracking interface documentation.

The project starts with JSON tracking to avoid requiring a tracking server. If a team later
needs a UI, shared runs, model registry, or remote artifact storage, add an MLflow/W&B/etc.
implementation behind the same small interface.
"""


class ExperimentTracker:
    """Documented interface for a tracking backend.

    Concrete trackers should implement `log_parameters`, `log_metrics`, and `log_artifact`.
    This base class intentionally avoids imposing a complex framework on the starter.
    """

    def log_parameters(self, parameters: dict) -> None:
        raise NotImplementedError

    def log_metrics(self, metrics: dict) -> None:
        raise NotImplementedError

    def log_artifact(self, path) -> None:
        raise NotImplementedError
