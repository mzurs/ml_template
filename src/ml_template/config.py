"""Configuration loading and project-relative path resolution.

Why this module exists:
- Experiment parameters belong in YAML, not scattered Python constants.
- All relative paths should be interpreted from the project root, not from whichever
  directory happens to be the current working directory.
- This starter uses plain YAML and a small loader. Hydra can be introduced later if
  configuration composition, sweeps, or multirun orchestration becomes necessary.
"""

from pathlib import Path
from typing import Any

import yaml


def find_project_root(start: Path) -> Path:
    """Walk upward until `pyproject.toml` is found.

    Args:
        start: A file or directory inside the project.

    Returns:
        The project root.

    Raises:
        FileNotFoundError: If no project root can be identified.
    """
    current = start.resolve()
    if current.is_file():
        current = current.parent

    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find pyproject.toml above {start}. Run commands from the project."
    )


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML and attach internal project metadata.

    `_meta` is added at runtime; it is not part of the experiment's scientific parameters.
    Keeping it separate makes path resolution predictable.
    """
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ValueError("The top level of a YAML configuration must be a mapping.")

    required_sections = ("project", "data", "model", "training", "evaluation", "output")
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Configuration is missing required sections: {missing}")

    config["_meta"] = {
        "config_path": str(path),
        "project_root": str(find_project_root(path.parent)),
    }
    return config


def project_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve a configured path relative to the project root unless it is absolute."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    root = Path(config["_meta"]["project_root"])
    return (root / path).resolve()
