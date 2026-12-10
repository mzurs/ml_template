"""Task metrics.

Keep metric definitions in one place so all experiments use consistent calculations.
For a new task, add a separate module such as `regression_metrics.py`,
`generation_metrics.py`, or `ranking_metrics.py`.
"""

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true,
    y_pred,
    y_score=None,
    average: str = "binary",
    positive_label=1,
) -> dict[str, float]:
    """Calculate common classification metrics and return JSON-friendly floats."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(
                y_true, y_pred, average=average, pos_label=positive_label, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, average=average, pos_label=positive_label, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, y_pred, average=average, pos_label=positive_label, zero_division=0
            )
        ),
    }

    if y_score is not None:
        try:
            if average == "binary":
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_score, labels=None)
                )
            else:
                metrics["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
                )
        except ValueError:
            # ROC-AUC is undefined when the evaluated split does not contain all classes.
            metrics["roc_auc"] = float("nan")

    return metrics
