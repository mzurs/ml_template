"""Training implementation for the scikit-learn demo.

The trainer knows how to fit an estimator. It does not decide where data comes from,
which experiment config to load, or where the run directory lives; those are pipeline
responsibilities.
"""

from sklearn.pipeline import Pipeline

from ml_template.data.preprocessing import build_preprocessor
from ml_template.logging_utils import get_logger


class Trainer:
    """Fit a model with preprocessing that is learned from training data only."""

    def fit(self, model, training_frame, target_column: str):
        """Fit and return a preprocessing+model pipeline."""
        logger = get_logger("training.trainer")
        X = training_frame.drop(columns=[target_column])
        y = training_frame[target_column]

        estimator = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X)),
                ("model", model),
            ]
        )
        logger.info("Fitting %s on %d rows", model.__class__.__name__, len(training_frame))
        estimator.fit(X, y)
        logger.info("Model fitting complete.")
        return estimator
