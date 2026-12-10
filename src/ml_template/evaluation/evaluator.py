"""Evaluation orchestration at the component level."""

from ml_template.evaluation.metrics import calculate_classification_metrics
from ml_template.evaluation.predictions import create_prediction_frame


def evaluate_model(model, X, y, config: dict):
    """Generate predictions and calculate configured classification metrics."""
    predicted = model.predict(X)
    probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None

    average = config["evaluation"].get("average", "binary")
    positive_label = config["evaluation"].get("positive_label", 1)

    score = None
    if probabilities is not None:
        classes = list(getattr(model, "classes_", []))
        if average == "binary" and len(classes) == 2:
            positive_index = classes.index(positive_label) if positive_label in classes else 1
            score = probabilities[:, positive_index]
        elif average != "binary":
            score = probabilities

    metrics = calculate_classification_metrics(
        y,
        predicted,
        y_score=score,
        average=average,
        positive_label=positive_label,
    )
    prediction_frame = create_prediction_frame(
        X, predicted, probabilities, getattr(model, "classes_", None)
    )
    prediction_frame.insert(0, "actual_label", list(y))
    prediction_frame["is_correct"] = prediction_frame["actual_label"] == prediction_frame["predicted_label"]
    return metrics, prediction_frame
