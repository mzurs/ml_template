# Reusable ML Research Project Template

A modular, documented Python project template for machine-learning research and engineering.
It includes a **working tabular-classification example** so you can run the complete workflow
before adapting it to NLP, computer vision, deep learning, foundation models, or reinforcement
learning.

The guiding idea is simple:

- **Pipelines orchestrate.** They decide which steps run and in what order.
- **Modules implement.** They perform one focused job, such as loading data or calculating F1.
- **Configurations describe experiments.** They hold parameters that change between runs.
- **Artifacts preserve evidence.** Every run stores its configuration, metrics, logs, predictions,
  and model checkpoint.
- **Tests protect behaviour.** Small tests catch mistakes without requiring a full GPU training run.

This is a research-oriented starter architecture, not a claim that one directory layout is
universally used by every company. Mature teams adapt their architecture to their scale, model
type, deployment requirements, and existing platform.

---

## 1. What is included?

| Area | Included functionality |
|---|---|
| Project packaging | `src/` layout, `pyproject.toml`, command-line entry point |
| Configuration | YAML configuration files, separate experiment configs |
| Data | CSV/Parquet/JSON loading, validation, preprocessing, deterministic splitting |
| Models | Model factory with Logistic Regression and Random Forest examples |
| Training | Reusable scikit-learn trainer and optional PyTorch trainer |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, predictions, plots, error analysis |
| Tracking | JSON-based run tracking; optional MLflow adapter |
| Infrastructure | Device detection, optional Hugging Face Accelerate helper, local artifact storage |
| Quality | pytest unit/integration tests, Ruff configuration |
| Documentation | Architecture, file-by-file guide, lifecycle, adaptation guides, glossary, troubleshooting |
| Example | Small synthetic dataset that can be used immediately |

The default example is deliberately small and CPU-friendly. It demonstrates the software architecture;
it is not intended to be a meaningful scientific benchmark.

## 2. Quick start

### Requirements

- Python 3.10 or newer
- `uv` recommended for environment and dependency management
- Git recommended for source-code version control

Install `uv` using its official installation instructions, then open this project folder in VS Code.

### Create the environment

```bash
uv sync --extra dev
```

This installs the project and its development dependencies. The first `uv sync` creates a
`uv.lock` file; commit that lock file if you want to pin the environment for the project.

If you prefer standard pip:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\activate           # Windows PowerShell
python -m pip install -e ".[dev]"
```

### Run the example

```bash
# Inspect and validate the configured dataset, then show split sizes.
uv run ml-template data --config configs/experiments/demo_logistic_regression.yaml

# Train a model. A new artifacts/runs/<run-id>/ folder is created.
uv run ml-template train --config configs/experiments/demo_logistic_regression.yaml

# Evaluate the newest saved checkpoint on the held-out test split.
uv run ml-template evaluate --config configs/experiments/demo_logistic_regression.yaml --split test

# Run inference on a CSV. If the CSV contains the target column, it is ignored for prediction.
uv run ml-template predict \
  --config configs/experiments/demo_logistic_regression.yaml \
  --input data/raw/demo.csv \
  --output artifacts/demo_predictions.csv

# Run automated tests.
uv run pytest
```

You can also use the root `main.py` entry point:

```bash
uv run python main.py train --config configs/experiments/demo_logistic_regression.yaml
```

Or use the package module:

```bash
uv run python -m ml_template train --config configs/experiments/demo_logistic_regression.yaml
```

## 3. The architecture in one picture

```text
                    main.py / CLI
                         |
                         v
                  Configuration
                         |
                         v
              Pipeline orchestration
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      Data modules   Model modules   Infrastructure
          |              |              |
          +--------------+--------------+
                         |
                         v
                  Training engine
                         |
                         v
                  Evaluation engine
                         |
                         v
                Experiment tracking
                         |
                         v
                 Run artifacts folder
```

A pipeline is an orchestrator. It should call focused modules rather than contain every
implementation detail itself. For example, `training_pipeline.py` coordinates data preparation,
model creation, training, validation, and saving. The actual `.fit()` implementation belongs in
`training/trainer.py`.

## 4. Project layout

```text
ml-research-project-template/
├── README.md
├── main.py
├── pyproject.toml
├── .gitignore
├── .env.example
├── Makefile
├── configs/
│   ├── default.yaml
│   └── experiments/
│       └── demo_logistic_regression.yaml
├── data/
│   ├── raw/
│   │   └── demo.csv
│   ├── interim/
│   └── processed/
├── artifacts/
│   └── runs/
├── scripts/
│   ├── run_local.sh
│   ├── run_kaggle.sh
│   └── run_colab.sh
├── src/
│   └── ml_template/
│       ├── __init__.py
│       ├── __main__.py
│       ├── cli.py
│       ├── config.py
│       ├── contracts.py
│       ├── logging_utils.py
│       ├── randomness.py
│       ├── paths.py
│       ├── pipelines/
│       ├── data/
│       ├── models/
│       ├── training/
│       ├── evaluation/
│       ├── tracking/
│       ├── infrastructure/
│       └── utils/
├── tests/
│   ├── unit/
│   └── integration/
└── docs/
    ├── architecture.md
    ├── file_guide.md
    ├── experiment_lifecycle.md
    ├── adapting_to_other_ml_tasks.md
    ├── remote_compute.md
    ├── glossary.md
    └── troubleshooting.md
```

See [`docs/file_guide.md`](docs/file_guide.md) for the purpose, inputs, outputs, and extension
points of each important file.

## 5. Commands and their responsibilities

| Command | What it does | What it does not do |
|---|---|---|
| `data` | Loads, validates, and splits the dataset | Does not train a model |
| `train` | Trains on train data, checks validation data, saves a checkpoint and run artifacts | Does not use the test set for model selection |
| `evaluate` | Loads a checkpoint and evaluates the selected validation/test split | Does not retrain the model |
| `predict` | Loads a checkpoint and predicts on a new input file | Does not calculate ground-truth metrics |

The test set should normally be used for final, unbiased evaluation after model and hyperparameter
choices have been made using training/validation data. Repeatedly checking the test set while
tuning is a form of test-set leakage.

## 6. Run outputs

Each training command creates a unique run directory:

```text
artifacts/runs/
└── 20261210T220000Z-a1b2c3d4/
    ├── config.yaml
    ├── metadata.json
    ├── metrics.json
    ├── training.log
    ├── checkpoints/
    │   ├── model.joblib
    │   └── checkpoint_metadata.json
    └── validation/
        ├── metrics.json
        ├── predictions.csv
        ├── misclassified.csv
        └── confusion_matrix.png
```

A later `evaluate` command creates a separate evaluation folder under the run that owns the
checkpoint. This keeps the original training evidence intact.

Do not commit large datasets, checkpoints, or logs to Git. The `.gitignore` contains sensible
defaults. Use an artifact store, object storage, MLflow, or DVC when you need shared or versioned
artifacts.

## 7. How to adapt this template

- **NLP / GBERT / Transformers:** replace data ingestion and tokenization, implement a
  `torch.utils.data.Dataset`, add a transformer model factory, and use the PyTorch trainer or
  Hugging Face Trainer/Accelerate. Keep experiment configuration, run tracking, checkpoint
  metadata, and evaluation conventions.
- **Computer vision:** replace tabular preprocessing with image decoding and augmentations; use
  image datasets and a CNN/ViT model; add task-specific metrics such as sensitivity, specificity,
  IoU, or mAP.
- **Tabular ML:** add feature engineering and model implementations to `models/`; preserve
  deterministic splitting and preprocessing fitted only on training data.
- **LLM fine-tuning / post-training:** add task-specific data preparation, tokenizer/collator,
  training strategy, generation evaluation, and model-card information.
- **Reinforcement learning:** add environment, rollout/trajectory collection, policy, replay buffer,
  and reward/evaluation modules. RL has a different data lifecycle, so do not force it into the
  supervised train/validation abstraction.

The reusable structure is the separation of responsibilities—not the exact contents of every
module. Add a new module when it has a clear responsibility and more than one caller or a
meaningful independent test.

## 8. Important engineering rules

1. Keep implementation in `.py` files. Use notebooks for exploration, visualisation, and analysis.
2. Keep configuration out of training code. Do not scatter experiment-specific constants through files.
3. Fit preprocessing only on training data. A scikit-learn `Pipeline` helps prevent preprocessing leakage.
4. Keep validation and test sets separate. Use validation for decisions; reserve test for final evaluation.
5. Save the exact config and relevant data/model identifiers with every run.
6. Make randomness explicit. Record seeds and understand that GPU kernels may not be perfectly deterministic.
7. Make paths configurable. Do not hardcode `/kaggle/input`, `/content`, or personal home-directory paths.
8. Keep secrets in environment variables or a secret manager, never in source code or committed config.
9. Write unit tests for small functions and smoke tests for complete workflows.
10. Prefer clear interfaces over excessive abstraction. Avoid a generic framework before you have
    real use cases for it.

## 9. Recommended development workflow

1. Read the relevant section of `docs/file_guide.md`.
2. Make one small change in one module.
3. Run its unit test.
4. Run the `data` command or a small smoke test.
5. Run a short training experiment.
6. Inspect the generated log, config snapshot, metrics, predictions, and plots.
7. Only then run expensive GPU training.

## 10. Useful references

- Python Packaging User Guide — `src/` layout:
  https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
- PyTorch tutorials:
  https://pytorch.org/tutorials/
- scikit-learn Pipeline and preprocessing:
  https://scikit-learn.org/stable/modules/compose.html
- pytest documentation:
  https://docs.pytest.org/
- MLflow Tracking:
  https://mlflow.org/docs/latest/ml/tracking/
- DVC pipelines:
  https://dvc.org/doc/user-guide/pipelines
- Hydra configuration:
  https://hydra.cc/docs/intro/

These tools solve different problems. You do not need to adopt all of them at the start.
