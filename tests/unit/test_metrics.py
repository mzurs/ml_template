from ml_template.evaluation.metrics import calculate_classification_metrics


def test_binary_classification_metrics_are_reasonable():
    metrics = calculate_classification_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        y_score=[0.1, 0.4, 0.8, 0.9],
        average="binary",
        positive_label=1,
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 2 / 3
    assert metrics["recall"] == 1.0
    assert metrics["f1"] > 0.79
    assert metrics["roc_auc"] == 1.0
