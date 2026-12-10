import pandas as pd

from ml_template.pipelines.training_pipeline import run_training_pipeline


def test_training_pipeline_creates_checkpoint_and_metrics(tmp_path):
    rows = []
    for index in range(80):
        rows.append(
            {
                "signal": float(index % 10),
                "other": float((index * 3) % 7),
                "target": int((index % 10) > 4),
            }
        )
    dataset_path = tmp_path / "toy.csv"
    pd.DataFrame(rows).to_csv(dataset_path, index=False)

    config = {
        "_meta": {"project_root": str(tmp_path)},
        "project": {"name": "test", "task": "binary_classification"},
        "data": {
            "path": str(dataset_path),
            "target_column": "target",
            "test_size": 0.2,
            "validation_size": 0.1,
            "stratify": True,
            "random_seed": 42,
        },
        "model": {"name": "logistic_regression", "params": {"max_iter": 200}},
        "training": {"random_seed": 42},
        "evaluation": {"average": "binary", "positive_label": 1},
        "output": {"runs_dir": str(tmp_path / "artifacts" / "runs")},
    }

    result = run_training_pipeline(config)
    assert (tmp_path / "artifacts" / "runs" / result.run_id / "checkpoints" / "model.joblib").exists()
    assert "accuracy" in result.validation_metrics
