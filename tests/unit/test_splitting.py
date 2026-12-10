import pandas as pd

from ml_template.data.splitting import split_dataset


def test_split_sizes_and_target_coverage():
    frame = pd.DataFrame(
        {
            "feature": range(100),
            "target": [0, 1] * 50,
        }
    )
    config = {
        "data": {
            "target_column": "target",
            "test_size": 0.20,
            "validation_size": 0.10,
            "random_seed": 42,
            "stratify": True,
        }
    }
    splits = split_dataset(frame, config)
    assert len(splits.train) == 70
    assert len(splits.validation) == 10
    assert len(splits.test) == 20
    assert set(splits.train["target"]) == {0, 1}
