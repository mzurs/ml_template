"""Save and load trained scikit-learn models.

For PyTorch, save `state_dict` plus optimizer/scheduler state and training progress rather
than relying on pickling the entire Python model object. For large foundation models, use
the model framework's native save_pretrained/checkpoint format.
"""

import json
from pathlib import Path

import joblib


def save_checkpoint(model, path: Path, metadata: dict | None = None) -> None:
    """Serialize a fitted scikit-learn pipeline and a sidecar metadata JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    metadata_path = path.parent / "checkpoint_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata or {}, indent=2, default=str),
        encoding="utf-8",
    )


def load_checkpoint(path: Path):
    """Load a trusted local joblib checkpoint.

    Only load joblib/pickle artifacts from sources you trust: deserialization can execute
    arbitrary code if the file is malicious.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return joblib.load(path)
