"""File-based experiment tracking; works offline and needs no server."""

from pathlib import Path

from ml_template.paths import write_json
from ml_template.tracking.experiment_tracker import ExperimentTracker


class JsonExperimentTracker(ExperimentTracker):
    """Persist run parameters, metrics, and artifact references as JSON."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.artifacts = []

    def log_parameters(self, parameters: dict) -> None:
        write_json(self.run_dir / "parameters.json", parameters)

    def log_metrics(self, metrics: dict) -> None:
        write_json(self.run_dir / "metrics.json", metrics)

    def log_artifact(self, path) -> None:
        self.artifacts.append(str(Path(path).resolve()))
        write_json(self.run_dir / "artifact_references.json", self.artifacts)
