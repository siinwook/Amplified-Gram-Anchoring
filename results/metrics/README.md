# Experiment records

[Training logs](#refinement-logs) · [Frozen-probe evaluation](#frozen-probe-evaluation) · [30 selected results](frozen_probe_summary.csv) · [4 additional records](alternate_records.csv)

## Refinement logs

These four CSVs contain the per-step losses for the refinement variants shown in [Figure 4 of the report](../../report/AGA_report.pdf). Each run covers steps 1–1,500. The off-the-shelf pretrained reference has no refinement run.

| Run | Teacher target | DINO loss | iBOT loss |
|:--|:--|--:|--:|
| [None](none_01500_training_log.csv) | No relation loss | 8.81003 | 4.36863 |
| [Gram](gram_01500_training_log.csv) | Original Gram matrix | 8.80928 | 4.36564 |
| [AGA](aga_01500_H0_b04_a8_training_log.csv) | Amplified, H = 0 | 8.80858 | 4.35318 |
| [AGA-H](aga_01500_H10_b04_a8_training_log.csv) | Amplified, H = 10 | 8.80860 | 4.35397 |

The table reports arithmetic means over the last 100 steps (1,401–1,500). The plot uses a centered 35-step mean. Both amplified variants finished with lower mean iBOT loss than Gram. Their relative ordering on this objective does not predict their ordering on every downstream task.

## Replot Figure 4

From the repository root, run the following commands with Python 3.

```bash
python -m pip install numpy pandas "matplotlib>=3.6"
python results/metrics/plot_refinement.py
```

The [script](plot_refinement.py) checks step continuity, finite values, loss weights and the logged correction statistics. It prints the table values and writes `AGA_refinement_losses.png` in the current working directory. At the two ends of the plot, the centered window uses the available steps. This replot requires neither model weights nor dataset access.

## Reading a row

Each row records one refinement step. The [training objective](../../src/refinement.py) uses the unweighted component values stored in the CSV.

```text
total = dino + ibot + 0.1 * koleo + relation
```

The relation term is zero for None. Its target changes between Gram, AGA and AGA-H, so the total loss alone is a poor basis for ranking backbones.

### Teacher diagnostics

Both amplified runs use a threshold of 0.4 and a slope parameter of 8. The [loss implementation](../../src/aga_loss.py) counts each off-diagonal patch pair once. It defines strong pairs using the original teacher similarity above the threshold.

| Column | Meaning |
|:--|:--|
| `d_amp` | Mean increase for strong pairs before correction |
| `d_hat` | Mean increase for the same pairs after correction |
| `retention` | Ratio of the two increases, `d_hat / d_amp` |
| `d_weak` | Mean absolute change for pairs at or below the threshold |
| `strong_ratio` | Fraction of off-diagonal pairs above the threshold |
| `higham_iters` | Number of correction iterations used at that step |

The two logs agree on `d_amp` and `strong_ratio` at every step. In AGA-H, ten correction iterations retained **84.41%** of the intended increase on average. The mean absolute change for weaker pairs was **0.02718** in cosine similarity. These are averages of per-step statistics over all 1,500 steps.

## Frozen-probe evaluation

The [consolidated CSV](frozen_probe_summary.csv) contains one row per backbone and task from nine evaluation exports. The [four additional rows](alternate_records.csv) preserve the overlapping records. Together the files account for all 34 source rows. Checkpoint paths were removed. The original model identifiers appear in `run_label`. Each `source_line` counts the header as line 1.

| Task | Field used for reporting | Split | Display |
|:--|:--|:--|:--|
| VOC 2012 | `best_val` | Official validation | mIoU (%) |
| ADE20K | `best_val` | Official validation | mIoU (%) |
| Oxford-IIIT Pet | `test_mIoU` | Official test after refitting | mIoU (%) |
| NYUv2 | `best_val` | Evaluation | RMSE |
| CIFAR-100 | `test_top1` | Official test after refitting | Top-1 (%) |
| Flowers-102 | `test_top1` | Official test after refitting | Top-1 (%) |

`score` retains the value from `report_field` at the precision of the export. The tables multiply mIoU and top-1 by 100 and round to two decimals. RMSE is rounded to three decimals. Compute differences from `score` before rounding. The evaluation protocol uses one probe seed. VOC, ADE20K and NYUv2 share the split used to select the probe epoch and report the result.

### Oxford-IIIT Pet

The probe epoch was selected using 368 validation images from the 3,680-image training pool. After refitting on the full pool, the probe was scored on 3,669 test images. The previous table used `best_val` for all five variants. The revised report uses `test_mIoU`.

| Model | Internal validation (%) | Official test (%) |
|:--|--:|--:|
| Pretrained | 74.61 | 74.55 |
| None | 74.54 | 74.51 |
| Gram | 75.73 | 75.58 |
| AGA | 75.81 | 76.00 |
| AGA-H | 76.03 | 75.93 |

### Overlapping exports

- **ADE20K.** The three records for Pretrained, None and Gram in `summary.csv` select epoch 20. The corresponding rows in `summary1.csv` and `summary2.csv` select epoch 19 and match the existing report. We retain the latter to trace the published comparison. The exports do not explain the discrepancy. The alternative values are included separately, with no averaging across runs.
- **NYUv2.** AGA appears in both `summary5.csv` and `summary6.csv` with identical RMSE, SILog and selected epoch. We use the row from the five-model NYUv2 export, `summary6.csv`, and keep the other row separately.

The CSVs document the observed results. They do not contain checkpoint weights or the full per-epoch histories.
