"""Small helpers for converting tabular frames into feature/target pairs.

For PyTorch, NLP, and vision projects, create task-specific Dataset classes here or in a
dedicated subpackage. A PyTorch Dataset normally implements `__len__` and `__getitem__`.
Do not force image tensors or token batches into a pandas DataFrame just to match this demo.
"""


def separate_features_and_target(frame, target_column: str):
    """Return `(X, y)` while leaving the original DataFrame unchanged."""
    if target_column not in frame.columns:
        raise KeyError(f"Target column {target_column!r} not found.")
    return frame.drop(columns=[target_column]), frame[target_column]
