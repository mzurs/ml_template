"""Create a consistent, inspectable prediction table."""

import pandas as pd


def create_prediction_frame(features, labels, probabilities=None, classes=None) -> pd.DataFrame:
    """Return row-level predictions, including per-class probabilities when available."""
    output = pd.DataFrame(index=features.index)
    output["predicted_label"] = labels

    if probabilities is not None and classes is not None:
        for index, class_label in enumerate(classes):
            output[f"probability_class_{class_label}"] = probabilities[:, index]

    return output.reset_index(drop=True)
