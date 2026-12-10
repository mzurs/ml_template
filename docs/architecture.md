# Architecture and design principles

## 1. The layers

### Entry point and CLI
`main.py`, `__main__.py`, and `cli.py` accept user intent and dispatch to a workflow.
They should not contain training loops or data transformations.

### Configuration
`config.py` reads experiment settings. YAML contains values likely to change between runs:
dataset path, target, model name, learning rate, batch size, seed, and output location.
Do not place secrets in YAML.

### Pipelines
A pipeline is a directed sequence of operations. It coordinates modules and passes outputs
between them. It is allowed to know the workflow; it should not reimplement every step.

### Domain modules
- `data/`: where data comes from and how it is checked/transformed.
- `models/`: how model objects are constructed.
- `training/`: how model parameters are learned and checkpoints are stored.
- `evaluation/`: how predictions are measured and inspected.
- `tracking/`: how experiment evidence is recorded.
- `infrastructure/`: hardware, distributed execution, and storage integration.

### Tests
Tests verify individual functions and important end-to-end connections. Tests should use
small deterministic data and should not require an expensive GPU job.

## 2. Dependency direction

A useful default dependency rule is:

```text
CLI -> Pipelines -> Domain modules
                    | data
                    | models
                    | training
                    | evaluation
                    | tracking
                    | infrastructure
```

A lower-level module should not import the CLI or call a pipeline. For example:
- `evaluation.metrics` should not load a dataset.
- `models.factory` should not create an experiment directory.
- `data.validation` should not know which model will be trained.
- `training.trainer` should not parse command-line arguments.

This keeps components reusable and easier to test.

## 3. Pipeline versus component

A component performs one job:
- `load_frame(path)` reads a file.
- `validate_dataset(frame, target)` checks data.
- `build_model(config)` constructs a model.
- `Trainer.fit(...)` trains a model.
- `calculate_classification_metrics(...)` calculates metrics.

A pipeline combines components:
- `run_training_pipeline(config)` calls data preparation, model construction, fitting,
  validation, checkpointing, and tracking.

If a pipeline grows too large, extract a component. Do not split a simple three-line sequence
into many abstractions without a real reason.

## 4. Data contracts

A contract states what a stage expects and returns. This project uses `DatasetSplits` to make
train, validation, and test data explicit. For more complex projects, define contracts for:
- tokenized examples;
- image batches;
- feature matrices;
- prediction records;
- evaluation results;
- model checkpoints;
- experiment metadata.

Prefer named dataclasses or documented types over ambiguous tuples.

## 5. Configuration versus code

Put changing values in configuration:
- dataset and model identifiers;
- paths;
- seed;
- batch size;
- learning rate;
- epochs;
- maximum sequence length;
- augmentation settings;
- evaluation thresholds.

Keep algorithms and business logic in Python:
- how tokenization is performed;
- how a loss is computed;
- how a model's forward pass works;
- how an evaluation metric is calculated.

A configuration should select behaviour, not become a programming language.

## 6. Reproducibility

A useful run record includes:
- exact configuration snapshot;
- run identifier and timestamp;
- source-code revision (Git commit hash, if available);
- dataset version/fingerprint;
- model name and model revision;
- tokenizer and preprocessing version;
- random seeds;
- Python and library versions;
- hardware and accelerator details;
- metrics and predictions;
- checkpoint and logs.

A seed alone is not a reproducibility strategy. Data versioning, code versioning, deterministic
splits, environment records, and artifact preservation matter too.

## 7. Why `src/` layout?

The importable package lives under `src/ml_template`, while project configuration, docs,
scripts, data, and tests live outside it. This reduces accidental imports from the repository
root and encourages installing the project as a package (`uv sync` or `pip install -e .`).

## 8. When to add an orchestrator

Start with Python functions and a CLI. Add a workflow orchestrator only when you need capabilities
such as:
- scheduled or event-triggered workflows;
- retries and task state;
- distributed execution across machines;
- dependency-aware caching;
- a UI for pipeline status;
- production monitoring and alerting.

DVC, Prefect, Dagster, Airflow, and Kubeflow address different scales and use cases. They are
not prerequisites for a well-structured research repository.
