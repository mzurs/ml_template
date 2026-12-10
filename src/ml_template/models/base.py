"""Lightweight model interface documentation.

The demo uses scikit-learn estimators, which already expose fit/predict methods.
For a custom framework, define a Protocol or abstract base class here only when multiple
model implementations genuinely need a shared interface.
"""

from typing import Protocol


class SupervisedEstimator(Protocol):
    """Structural interface expected by the simple supervised trainer."""

    def fit(self, X, y): ...
    def predict(self, X): ...
