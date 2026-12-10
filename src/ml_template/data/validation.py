"""Dataset quality checks performed before splitting or training."""

import pandas as pd


def validate_dataset(frame: pd.DataFrame, target_column: str) -> None:
    """Raise a useful error when the supervised-learning dataset is invalid.

    Add project-specific checks here: expected columns, ranges, identifier uniqueness,
    date coverage, class balance, image-file existence, text length, and so on.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if not frame.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing.")
    if frame[target_column].isna().any():
        raise ValueError("Target column contains missing values.")
    if frame[target_column].nunique() < 2:
        raise ValueError("The target must contain at least two distinct classes.")
    if len(frame.columns) < 2:
        raise ValueError("Dataset must contain at least one feature column.")
