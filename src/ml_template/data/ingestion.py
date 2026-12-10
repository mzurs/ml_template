"""Read supported tabular file formats into a pandas DataFrame.

For large-scale or streaming data, replace/extend this module with a database reader,
object-store reader, Hugging Face Dataset loader, or a framework-specific data source.
Keep the interface stable where practical: downstream code should receive a DataFrame
or a clearly documented dataset object, not know where the data came from.
"""

from pathlib import Path

import pandas as pd


def load_frame(path: str | Path) -> pd.DataFrame:
    """Load CSV, Parquet, or JSON data based on the file extension."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)

    raise ValueError(
        f"Unsupported file extension {suffix!r}. Add a reader in data/ingestion.py."
    )
