# A disciplined experiment lifecycle

## Before an experiment

1. State the research question and hypothesis.
2. Identify the dataset and its version/fingerprint.
3. Define the split protocol before looking at test results.
4. Choose primary and secondary metrics.
5. Create a new experiment YAML.
6. Record the baseline and expected comparison.

## During an experiment

1. Run data validation.
2. Run a small smoke test.
3. Start training.
4. Inspect logs for warnings, NaNs, class imbalance, and unexpected data sizes.
5. Save checkpoints at sensible intervals for expensive training.
6. Evaluate on validation data for model selection.

## After an experiment

1. Confirm the final checkpoint selection rule.
2. Run the held-out test evaluation once the model is fixed.
3. Inspect aggregate metrics and per-example errors.
4. Compare with baselines under the same split and evaluation protocol.
5. Preserve config, code revision, dataset identity, environment, metrics, and artifacts.
6. Write a short experiment note: question, method, result, interpretation, limitations, next step.

## Run naming

Use a readable experiment name in the config and an automatically unique run ID for each execution.
Do not overwrite a previous run directory. If you rerun an experiment, it should create a new run.

## Reproducibility checklist

- [ ] Same source dataset/version
- [ ] Same split indices or deterministic split procedure
- [ ] Same preprocessing fit protocol
- [ ] Same model/tokenizer revision
- [ ] Same hyperparameters and training schedule
- [ ] Same random seed (and documented nondeterminism)
- [ ] Same metric implementation and threshold
- [ ] Recorded Python/library versions
- [ ] Saved checkpoint and configuration snapshot
- [ ] Clear record of which checkpoint was evaluated

## Cross-validation

Cross-validation is not simply another random split. Add a dedicated CV pipeline or evaluation
strategy that:
- creates folds at the correct unit (e.g. firm, patient, user, document, or time period);
- fits preprocessing separately inside each fold;
- trains a fresh model per fold;
- records fold-level and aggregate metrics;
- prevents the same entity from leaking across folds;
- preserves fold assignments for reproducibility.

For small datasets, consider nested cross-validation when hyperparameter selection itself must
be evaluated without optimistic bias.
