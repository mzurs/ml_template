"""Deterministic train/validation/test splitting."""

from sklearn.model_selection import train_test_split

from ml_template.contracts import DatasetSplits


def split_dataset(frame, config: dict) -> DatasetSplits:
    """Split a labelled DataFrame into train, validation, and test subsets.

    `validation_size` is interpreted as a fraction of the ORIGINAL full dataset.
    Example: test=0.20 and validation=0.15 produces approximately 65/15/20 percent.
    Stratification is useful for classification, but it requires enough examples in
    every class. For grouped, temporal, patient-level, or entity-level data, replace this
    function with a split strategy that prevents related records crossing splits.
    """
    data_config = config["data"]
    test_size = float(data_config.get("test_size", 0.20))
    validation_size = float(data_config.get("validation_size", 0.15))
    seed = int(data_config.get("random_seed", 42))
    stratify_enabled = bool(data_config.get("stratify", True))
    target = data_config["target_column"]

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 < validation_size < 1 or test_size + validation_size >= 1:
        raise ValueError("validation_size must be positive and test_size + validation_size < 1.")

    labels = frame[target] if stratify_enabled else None
    train_validation, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    # Convert the requested full-dataset validation fraction into a fraction of train+val.
    validation_fraction_of_remainder = validation_size / (1.0 - test_size)
    train_labels = train_validation[target] if stratify_enabled else None
    train, validation = train_test_split(
        train_validation,
        test_size=validation_fraction_of_remainder,
        random_state=seed,
        stratify=train_labels,
    )

    return DatasetSplits(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
