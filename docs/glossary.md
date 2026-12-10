# ML engineering glossary

| Term | Meaning |
|---|---|
| Entry point | The file/command that starts an application |
| Module | A Python file or package with a focused responsibility |
| Package | An importable collection of Python modules |
| Pipeline | An orchestrated sequence of processing steps |
| Component | A reusable implementation of one specific operation |
| Data ingestion | Reading data from its source |
| Validation | Checking whether data satisfies expected assumptions |
| Preprocessing | Transforming raw features into model-ready inputs |
| Data leakage | Information from outside the permitted training information influencing model fitting/evaluation |
| Train split | Data used to fit model parameters |
| Validation split | Data used for model selection and tuning |
| Test split | Held-out data used for final evaluation |
| Checkpoint | Saved model/training state that can be loaded later |
| Artifact | A file produced or used by an experiment |
| Experiment | A research run with a defined question/configuration |
| Run | One concrete execution of an experiment |
| Experiment tracking | Recording parameters, metrics, metadata, and artifacts |
| Reproducibility | Ability to reconstruct an experiment and understand how its result was produced |
| Unit test | Test of a small isolated function/class |
| Integration test | Test of multiple components working together |
| Smoke test | A short run proving the basic workflow works |
| DAG | Directed acyclic graph describing task dependencies |
| Orchestrator | System that schedules and coordinates pipeline tasks |
| Registry | Managed catalog of model versions and their metadata |
| Inference | Using a trained model to generate outputs |
| Monitoring | Observing model/service behaviour after deployment |
| Drift | Change in input data or target relationships over time |
| AMP | Automatic mixed precision, commonly used to reduce GPU memory use |
| Gradient accumulation | Combining gradients across multiple mini-batches before an optimizer update |
| DAPT | Domain-adaptive pretraining |
| MLM | Masked language modelling |
