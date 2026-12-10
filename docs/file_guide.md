# File-by-file guide and recall reference

This document explains what each important file owns, when you should edit it, and what it
should not do. Read it when you return to the project after a break.

## Root files

| File | Purpose | Edit when | Avoid putting here |
|---|---|---|---|
| `README.md` | Project overview, setup, commands, conventions | A new user-facing workflow or setup step is added | Detailed implementation logic |
| `main.py` | Small convenience entry point | Rarely; usually never | Training loops, data code, model code |
| `pyproject.toml` | Package metadata, dependencies, CLI entry point, tool settings | Adding/removing dependencies or configuring tooling | Experiment-specific parameters |
| `.gitignore` | Prevent local/large/generated files entering Git | New caches, datasets, or artifact folders appear | Secrets or data-management logic |
| `.env.example` | Names of environment variables required locally | A new secret/config variable is needed | Real API tokens |
| `Makefile` | Shortcuts for common developer commands | A common command is used frequently | Core Python implementation |

## `configs/`

| File | Purpose | Edit when |
|---|---|---|
| `default.yaml` | Shared baseline settings and an example schema | Defining project-wide defaults |
| `experiments/<name>.yaml` | Complete parameters for one named experiment | Changing a model, dataset, seed, or training recipe |

Keep each experiment configuration with the results it produces. Never silently change a config after a run and then assume the old run used the new values; the run directory stores a snapshot.

## Root `data/` and `artifacts/`

| Folder | Purpose | Typical contents |
|---|---|---|
| `data/raw/` | Original, immutable source data | CSV, Parquet, image archives, text files |
| `data/interim/` | Intermediate transformations | Normalized records, extracted text |
| `data/processed/` | Model-ready datasets | Tokenized data, feature tables, split files |
| `artifacts/runs/` | Outputs from individual experiments | Config, logs, metrics, checkpoints, plots |

The raw/interim/processed convention is a useful starting point, not a mandatory rule. For large data, keep the files in object storage or a dataset repository and store only identifiers/metadata in Git.

## Package-level files

| File | Purpose | Input -> Output | Should not do |
|---|---|---|---|
| `__init__.py` | Marks the package and exposes version | Import -> package metadata | Start training or load data |
| `__main__.py` | Enables `python -m ml_template` | CLI args -> CLI | Duplicate CLI logic |
| `cli.py` | Parses commands and calls pipelines | Command/config -> pipeline call | Implement model algorithms |
| `config.py` | Loads YAML and resolves project paths | YAML path -> config dictionary | Store model parameters in code |
| `contracts.py` | Named data structures passed between stages | Stage outputs -> typed objects | Contain business logic |
| `logging_utils.py` | Consistent console/file logging | Log messages -> handlers | Replace structured experiment metrics |
| `randomness.py` | Seeds random libraries | Seed -> seeded libraries | Promise bitwise GPU determinism |
| `paths.py` | Creates run folders and writes JSON/config snapshots | Config/payload -> artifact paths | Contain model-specific code |

## `pipelines/`

| File | Purpose | Main sequence |
|---|---|---|
| `data_pipeline.py` | Orchestrates data preparation | Load -> validate -> split |
| `training_pipeline.py` | Orchestrates one training experiment | Data -> model -> fit -> validation -> checkpoint -> tracking |
| `evaluation_pipeline.py` | Evaluates an existing checkpoint | Load checkpoint -> select split -> predict -> metrics -> outputs |
| `inference_pipeline.py` | Uses a model on new records | Load model -> load input -> predict -> save output |

Pipelines are the best place to understand the high-level execution flow. Start reading here when asking, "What happens when I run this command?"

## `data/`

| File | Purpose | Typical changes |
|---|---|---|
| `ingestion.py` | Reads data from a source | Add a database, API, object-store, image, or dataset-hub reader |
| `validation.py` | Checks data assumptions | Add schema, null, range, label, duplicate, or integrity checks |
| `preprocessing.py` | Transforms features | Add imputation, scaling, encoding, augmentation, tokenization |
| `splitting.py` | Defines train/validation/test allocation | Add grouped, temporal, stratified, or cross-validation logic |
| `dataset.py` | Converts source records into feature/target or framework datasets | Add PyTorch Dataset classes, collators, or sample structures |

For NLP, `preprocessing.py` may own text normalization and tokenization, while a dedicated
`collators.py` can own batch construction. For vision, add image decoding/augmentation modules.
Do not make one `preprocessing.py` file responsible for every modality once it becomes large.

## `models/`

| File | Purpose | Typical changes |
|---|---|---|
| `base.py` | Documents a common model interface | Add a Protocol/ABC only if several models need it |
| `factory.py` | Maps a config model name to a constructor | Register new model implementations |
| `sklearn_models.py` | Demo classical ML constructors | Add Logistic Regression, forests, boosting, etc. |

For larger deep-learning projects, create subpackages such as `models/text/`, `models/vision/`,
or `models/tabular/`. Keep architecture definitions separate from training code.

## `training/`

| File | Purpose | Typical changes |
|---|---|---|
| `trainer.py` | Fits the scikit-learn demo pipeline | Replace/extend for classical ML |
| `torch_trainer.py` | Optional generic supervised PyTorch loop | Add task-specific batch handling, AMP, accumulation, distributed support |
| `optimizer.py` | Creates PyTorch optimizers | Add optimizer choices and parameter groups |
| `losses.py` | Creates common PyTorch loss functions | Add task-specific losses |
| `callbacks.py` | Reusable training hooks such as early stopping | Add checkpoint, scheduler, or logging callbacks |
| `checkpointing.py` | Saves/loads model artifacts | Use state dictionaries/native save methods for deep models |

A trainer should own mechanics of learning. A training pipeline should own the order in which
the experiment stages are executed.

## `evaluation/`

| File | Purpose | Typical changes |
|---|---|---|
| `evaluator.py` | Connects predictions to metric calculation | Add task-specific evaluation orchestration |
| `metrics.py` | Metric formulas and aggregation | Add regression, ranking, generation, or domain-specific metrics |
| `predictions.py` | Standard prediction table/record format | Add logits, probabilities, generated text, confidence, IDs |
| `plots.py` | Creates figures from evaluation results | Add PR/ROC curves, calibration, loss curves, qualitative plots |
| `error_analysis.py` | Extracts examples worth inspecting | Add subgroup, slice, false-positive, and false-negative analysis |

Evaluation should be independent enough that the same model can be evaluated after training,
on a different machine, or by another researcher.

## `tracking/`

| File | Purpose | Typical changes |
|---|---|---|
| `experiment_tracker.py` | Describes the tracker interface | Add a method only when all backends need it |
| `json_tracker.py` | Offline local tracking | Keep for simple projects and smoke tests |
| `mlflow_tracker.py` | Optional MLflow adapter | Use when you need a shared tracking UI or registry |

Do not confuse experiment tracking with ordinary logs. Logs describe events; metrics and run
metadata are structured experiment evidence.

## `infrastructure/` and `utils/`

| File | Purpose | Typical changes |
|---|---|---|
| `device.py` | Detects CPU/GPU availability | Add accelerator metadata |
| `distributed.py` | Creates Hugging Face Accelerate integration | Add distributed launch/preparation logic |
| `storage.py` | Local artifact copy helper | Add S3/GCS/Azure/HF storage adapter |
| `utils/` | Small shared utilities | Add only genuinely cross-cutting helpers |

## `tests/`

- `tests/unit/`: test one function or class in isolation.
- `tests/integration/`: test multiple modules working together.
- `tests/fixtures/`: small deterministic files/data used by tests.

A test should verify behaviour, not merely that a function can be imported. Prefer small fixtures;
do not download a foundation model or launch multi-GPU training in a normal unit test.

## `scripts/`

- `run_local.sh`: local launcher.
- `run_kaggle.sh`: example launcher after code is present in a Kaggle runtime.
- `run_colab.sh`: example launcher after code is present in a Colab runtime.

These scripts are convenience wrappers. They do not automatically sync files, credentials,
checkpoints, or logs between your laptop and a remote service.

## `docs/`

Documentation is part of the project. Update it when architecture, setup, data assumptions,
experiment methodology, or remote execution changes.
