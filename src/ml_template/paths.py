"""Run-directory creation and small artifact-writing helpers."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ml_template.config import project_path


def create_run_directory(config: dict[str, Any]) -> tuple[str, Path]:
    """Create a unique run directory and return `(run_id, run_path)`."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    runs_root = project_path(config, config["output"]["runs_dir"])
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def write_json(path: Path, payload: Any) -> None:
    """Write JSON in a readable, stable format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


def save_config_snapshot(config: dict[str, Any], path: Path) -> None:
    """Save the exact experiment config, excluding runtime-only `_meta` fields."""
    clean_config = {key: value for key, value in config.items() if key != "_meta"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(clean_config, sort_keys=False), encoding="utf-8")
