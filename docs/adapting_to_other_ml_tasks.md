# Adapting the template to different ML tasks

The directory names can stay recognizable, but the data contracts and training/evaluation
implementations must reflect the task. Do not assume every ML task is tabular classification.

## 1. Classical tabular ML

Keep most of the demo:
- ingestion: CSV/Parquet/database;
- validation: schema, target, missingness, leakage checks;
- preprocessing: imputers, encoders, scalers;
- splitting: stratified/grouped/time-aware as appropriate;
- models: scikit-learn, XGBoost, LightGBM, CatBoost;
- training: estimator `.fit()`;
- evaluation: classification/regression metrics and calibration.

For time-dependent or grouped records, replace random splitting with a valid temporal or grouped
split. A random split can create serious leakage.

## 2. NLP and transformer models

Likely additions:
```text
data/
  text_cleaning.py
  tokenization.py
  collators.py
  text_dataset.py
models/
  text/
    bert_classifier.py
    masked_lm.py
training/
  transformer_trainer.py
  pretraining.py
evaluation/
  language_model_metrics.py
  classification_metrics.py
```

Responsibilities:
- ingestion: report/document sources and stable document IDs;
- validation: empty text, language, duplicate documents, label quality;
- preprocessing: normalization and tokenizer revision;
- dataset: token IDs, attention masks, labels;
- collator: padding, dynamic masking, batch construction;
- model: pretrained encoder/head or masked-language model;
- training: optimizer, scheduler, gradient accumulation, AMP, distributed execution;
- evaluation: task metrics, MLM loss/perplexity, top-k token accuracy, calibration, error analysis.

For DAPT/MLM, record tokenizer ID/revision, vocabulary, masking probability, masking strategy,
sequence length, data sampling strategy, and checkpoint lineage. MLM perplexity is only comparable
when evaluation data, tokenization, masking protocol, and aggregation are controlled.

## 3. Computer vision

Likely additions:
```text
data/
  image_reader.py
  image_transforms.py
  image_dataset.py
models/
  vision/
    resnet.py
    vit.py
evaluation/
  vision_metrics.py
  visual_error_analysis.py
```

Responsibilities:
- validate image paths, dimensions, channels, corrupt files, and labels;
- apply augmentations only to training data;
- preserve patient/specimen/source grouping when splitting;
- track image resolution, crop policy, normalization, and augmentation settings;
- evaluate sensitivity, specificity, AUROC, F1, calibration, and task-specific metrics;
- save representative false positives/negatives for review.

## 4. Tabular foundation models

Keep feature schemas and split rules explicit. Record:
- feature order and types;
- missing-value handling;
- categorical encoding;
- model version;
- context/inference constraints;
- cross-validation folds;
- baseline models and statistical uncertainty.

Some tabular foundation models are used directly for inference rather than conventionally trained.
Do not force every model into a `trainer.fit()` interface.

## 5. LLM fine-tuning and post-training

Add separate modules for:
- prompt/template construction;
- supervised fine-tuning data;
- preference or ranking data;
- reward model;
- generation configuration;
- safety/quality evaluations;
- inference and serving.

Track dataset provenance, prompt format, tokenizer, context length, packing, loss masking,
LoRA/QLoRA settings, optimizer, scheduler, checkpoint, and generation parameters.

## 6. Reinforcement learning

RL has a different lifecycle. Add:
```text
data/
  environment_factory.py
  trajectory_buffer.py
models/
  policy.py
  value_function.py
training/
  rollout_collector.py
  rl_algorithm.py
evaluation/
  episode_evaluator.py
```

An RL "dataset" may be generated through interaction. Important records include environment
version, observation/action spaces, reward definition, episode seeds, rollout policy, replay
buffer settings, and evaluation episodes. Track reward distributions and success rates across
multiple seeds, not only one best episode.

## 7. How to extend without losing consistency

For every new module, write down:
1. What responsibility does it own?
2. What inputs does it accept?
3. What outputs does it return?
4. Which modules may call it?
5. How can it be tested cheaply?
6. Which configuration values does it need?
7. Which artifacts or metadata must it preserve?

If those questions have clear answers, the module is probably well-defined.
