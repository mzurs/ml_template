"""Save incorrect predictions for manual inspection."""

from pathlib import Path

import pandas as pd


def save_misclassified(features, predictions: pd.DataFrame, output_path: Path) -> None:
    """Write rows where the predicted label differs from the true label."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat(
        [features.reset_index(drop=True), predictions.reset_index(drop=True)],
        axis=1,
    )
    errors = combined.loc[~combined["is_correct"]]
    errors.to_csv(output_path, index=False)
