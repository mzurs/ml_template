"""Small data contracts shared between pipeline stages.

A contract makes the expected shape of information explicit. It is often easier to debug
a pipeline when each stage returns a named object rather than an undocumented tuple.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class DatasetSplits:
    """The three supervised-learning data splits.

    The target column remains inside each DataFrame to keep the example easy to inspect.
    Training code separates features and target at the point where it needs them.
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


@dataclass
class RunResult:
    """Summary returned by a training pipeline."""

    run_id: str
    run_dir: str
    checkpoint_path: str
    validation_metrics: dict[str, float]
