"""Storage adapter starting point.

This starter supports local files. For cloud object storage, implement an adapter around
the provider SDK or a library such as fsspec. Keep storage operations out of model code.
"""

import shutil
from pathlib import Path


def copy_artifact(source: Path, destination: Path) -> Path:
    """Copy a local artifact to another local path and return the destination."""
    source = Path(source)
    destination = Path(destination)
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination
