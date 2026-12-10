# Troubleshooting

## `ModuleNotFoundError: No module named ml_template`

Install the project into the active environment:

```bash
uv sync --extra dev
```

Then run commands through `uv run` or activate the same virtual environment in VS Code.

## `Could not find pyproject.toml`

Run the command from the project root, or pass a config file located inside this project.

## Dataset file not found

Paths in YAML are resolved relative to the project root. Confirm `data.path` and ensure the file
exists in the runtime. Kaggle/Colab paths may differ; use a runtime-specific config rather than
hardcoding a path in Python.

## Stratified split fails

Stratification requires enough examples in each class for all requested splits. Check class counts,
reduce the number of splits, or implement a group/time-aware strategy. Do not silently disable
stratification without understanding the consequences.

## OneHotEncoder or scikit-learn API mismatch

Check the installed scikit-learn version against `pyproject.toml`. Recreate/synchronize the
environment rather than patching random package files.

## ROC-AUC is missing or NaN

ROC-AUC is undefined if the evaluated split contains only one class. Inspect the split and class
counts. For multiclass tasks, choose an appropriate one-vs-rest/one-vs-one aggregation.

## Checkpoint cannot be loaded

Use the same compatible Python/library environment. For joblib artifacts, load only files from a
trusted source. For PyTorch, use the corresponding state-dict/native model loading procedure.

## Training appears to use too much memory

Reduce batch size, sequence length, image resolution, or model size. For deep learning, consider
gradient accumulation, mixed precision, gradient checkpointing, smaller validation batches, and
streaming datasets. Verify that tensors are not accidentally retained across steps.

## Results differ between runs

Check:
- dataset and split identity;
- seed settings;
- model/tokenizer revision;
- preprocessing fit scope;
- package versions;
- checkpoint selection;
- distributed sampler behaviour;
- nondeterministic GPU kernels;
- whether the same evaluation masks or sampling protocol were used.

A seed cannot compensate for changed data, code, libraries, or evaluation procedures.
