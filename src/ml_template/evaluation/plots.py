"""Publication/research-friendly plots saved as image artifacts.

Keep plotting separate from metric calculation. A plot is a presentation of a result,
not the source of truth for the metric.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(y_true, y_pred, output_path: Path) -> None:
    """Save a confusion matrix with a compact, readable default style."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=axis, colorbar=False)
    axis.set_title("Confusion matrix")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
