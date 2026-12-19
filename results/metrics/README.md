# Metric provenance

The [results overview](../README.md) transcribes the rounded values in Tables 1–3 of the [report](../../report/AGA_report.pdf). The original per-run CSV and JSON files are not included. Differences computed from the rounded tables can differ slightly from differences calculated before rounding.

## Tracing a new score

1. Match the model in the evaluation folder's `config.json` to a refinement checkpoint. Its parent run contains the training `config.json`, and each mode has a `training_log.csv`.
2. Find the model and task in `summary.csv` or `summary.json`. Open `<model>/<task>/result.json` and `selection_epochs.csv` to check the selected epoch and metric.
3. For VOC 2012, ADE20K and NYUv2, use the selected validation or evaluation score. For Oxford-IIIT Pet, CIFAR-100 and Flowers-102, use the held-out test score after refitting.

The main comparison uses refinement seed 42 and probe seed 3407. The preliminary sweep uses a different evaluation schedule.
