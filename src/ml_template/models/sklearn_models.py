"""Concrete scikit-learn model constructors used by the demo."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def make_logistic_regression(params: dict, seed: int):
    """Create Logistic Regression; parameters are read from YAML."""
    return LogisticRegression(random_state=seed, **params)


def make_random_forest(params: dict, seed: int):
    """Create Random Forest; parameters are read from YAML."""
    defaults = {"n_estimators": 200, "n_jobs": -1}
    return RandomForestClassifier(random_state=seed, **(defaults | params))
