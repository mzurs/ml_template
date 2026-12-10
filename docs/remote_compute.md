# Local development and remote GPU execution

## Recommended working model

Keep the canonical source code on your local machine and edit it in VS Code. Run expensive
experiments on Kaggle, Colab, or a university/cloud GPU server by copying or synchronizing a
specific source snapshot to that runtime.

```text
Local VS Code
  | source files + config + tests
  | sync/copy a chosen revision
  v
Remote runtime (Kaggle / Colab / GPU server)
  | train / evaluate
  | produce logs, checkpoints, metrics
  v
Artifact transfer back to local machine or object storage
```

## Important distinction

A local VS Code terminal does not automatically display output from a separate Kaggle or Colab
runtime. To see live remote logs, use the remote platform's terminal/output, an SSH-connected
remote machine, or a deliberate log-streaming setup. Otherwise, copy the log file back after the
run.

## Do not push every run to GitHub

Use Git locally to version source code. Make meaningful commits when you reach coherent changes.
A Git push is not required for every experiment. Keep these out of normal source commits:
- raw and processed datasets;
- model checkpoints;
- tensorboard/event logs;
- generated plots and predictions;
- temporary caches;
- credentials.

Use `.gitignore` and a dedicated artifact/dataset storage system.

## Kaggle

1. Make a clean source snapshot available to the Kaggle runtime (upload a dataset, clone a private
   repository if appropriate, or copy files through an approved method).
2. Install project dependencies.
3. Confirm the runtime sees the expected GPU.
4. Run a smoke test with a tiny config.
5. Start the real experiment.
6. Save checkpoints and logs to persistent Kaggle output or external storage before the session ends.
7. Copy results back to your local project and inspect them.

The supplied `scripts/run_kaggle.sh` is only a launcher. It does not upload source files or download
artifacts automatically.

## Google Colab

1. Make the project folder available in the Colab runtime.
2. Install dependencies.
3. Mount Drive only if needed for persistent storage.
4. Run a short smoke test.
5. Train and save checkpoints outside the ephemeral runtime filesystem.
6. Transfer logs and results back to your local machine.

The supplied `scripts/run_colab.sh` is only a launcher.

## University or cloud GPU server

For frequent remote work, SSH is often the cleanest experience:
- keep the code on the server or use VS Code Remote SSH;
- run commands in the remote terminal;
- use `tmux`/`screen` or the cluster scheduler for long jobs;
- keep checkpoints on persistent storage;
- record GPU, CUDA, driver, Python, and package versions.

## Configuration differences

Keep model/data/training logic unchanged. Use separate config files or environment variables for
machine-specific paths and resource settings. Do not scatter checks such as `if kaggle:` through
the model code.
