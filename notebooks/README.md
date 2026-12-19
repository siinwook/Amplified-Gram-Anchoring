# Experiment guide

The three notebooks cover refinement, frozen-backbone evaluation and patch visualization. They use Kaggle paths and contain editable checkpoint examples. The [report](../report/AGA_report.pdf) documents the original experiments. The directory names below apply to new runs.

## 1. Refine a backbone

Open [aga_refinement.ipynb](refinement/aga_refinement.ipynb) with a CUDA GPU and internet access. Obtain access to [ImageNet-1K](https://huggingface.co/datasets/ILSVRC/imagenet-1k) and add a Kaggle secret named `HF_TOKEN` with dataset read access. Run the environment cells to prepare [DINOv2](https://github.com/facebookresearch/dinov2) and check dataset access. Package versions and the upstream repository revision are not locked.

In **Experiment configuration**, use `AGA_B = 0.4`, `AGA_ALPHA = 8.0`, seed 42 and the following settings.

| Variant | RUN_MODES | HIGHAM_MAX_ITER | Checkpoint relative to the printed output directory |
|:--|:--|:--|:--|
| Pretrained | No refinement | — | Use the official DINOv2-S/14 weights |
| None | `["none"]` | Ignored | `none/student_step_01500.pt` |
| Gram | `["gram"]` | Ignored | `gram/student_step_01500.pt` |
| AGA | `["aga"]` | 0 | `aga/student_step_01500.pt` |
| AGA-H | `["aga"]` | 10 | `aga/student_step_01500.pt` |

The default runs AGA-H only. To share one head calibration across None, Gram and AGA, set `RUN_MODES = ["none", "gram", "aga"]` with H=0. Launch AGA-H separately with H=10. Keep the seed, initialization, data and schedule fixed. Separate launches perform calibration again.

Each configuration cell execution reserves a new folder under `/kaggle/working/aga_server_run/`, for example `b0.4_a8_h10_seed42_<id>/`. Run the configuration cell and all later cells for each new experiment. Rerunning only the last cell reuses the current folder. Save the output before ending the session.

## 2. Evaluate frozen features

Open [aga_full_split_frozen_backbone_evaluation.ipynb](evaluation/aga_full_split_frozen_backbone_evaluation.ipynb). Review the installation cell and replace the sample entries in `MODEL_PATHS` with paths to your own checkpoints. Keep the H=0 and H=10 keys distinct even though the filenames match. For a small first run, use the two paths below with your actual output folders.

```python
MODEL_PATHS = {
    "aga": "/kaggle/working/aga_server_run/b0.4_a8_h0_seed42_<id>/aga/student_step_01500.pt",
    "aga_h": "/kaggle/working/aga_server_run/b0.4_a8_h10_seed42_<id>/aga/student_step_01500.pt",
}
TASKS = ["voc"]
```

In a separate session, attach saved outputs and use their mounted paths. For the full comparison include Gram and None, set `PRETRAINED_REFERENCE = True` to load the official reference, remove the example pretrained path, and select all six tasks. Dataset downloads can be large. Inspect the data source options first.

The evaluation runner uses seed 3407 and writes to a fresh `AGA_Full_Eval_<id>/` folder. Rerunning the runner starts over. Export the summary and per-task files before ending the session. See [metrics](../results/metrics/README.md) for what each file contains.

## 3. Inspect patch similarities

In [aga_post_training_analysis.ipynb](visualization/aga_post_training_analysis.ipynb), preserve the five model labels and edit their paths. Set `IMAGE_PATH` to a local image or use the ImageNet stream with `VIS_INDEX`. Select `QUERY_ROW` and `QUERY_COL` on the displayed 16 × 16 grid. Use the same crop and query for all backbones.

The preliminary nine-setting sweep in the report used a shorter evaluation protocol and H=20. The full-split notebook does not reproduce that sweep automatically.
