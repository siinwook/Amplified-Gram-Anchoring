# Source guide

| Question | Implementation |
|:--|:--|
| How is the teacher target transformed? | [aga_loss.py](aga_loss.py) and [gram_loss.py](gram_loss.py) |
| Where do the teacher and student features come from? | [augmentation.py](augmentation.py) and [refinement.py](refinement.py) |
| How are the runs configured and saved? | [config.py](config.py) and [training.py](training.py) |
| How are frozen probes selected and evaluated? | [evaluation.py](evaluation.py) |
| How are patch similarities plotted? | [visualization.py](visualization.py) |

## Inspect the loss

The experiment passes its settings explicitly. The standalone constructor has different defaults. For input tensors of shape `[batch, patches, channels]`, use the following settings from the repository root.

```python
from src.aga_loss import AmplifiedGramLoss

aga = AmplifiedGramLoss(b=0.4, alpha=8.0, max_iter=0)
aga_h = AmplifiedGramLoss(b=0.4, alpha=8.0, max_iter=10, tol=1e-4)
```

Run `python -m unittest discover -s tests -v` with PyTorch installed to check the transform, correction and gradient flow on small CPU tensors. No checkpoints or ImageNet data are needed for these tests.

## Run refinement

The [notebook guide](../notebooks/README.md) lists the run settings and data prerequisites. Both training entry points default to AGA-H. To use Python, install a compatible CUDA build of PyTorch and torchvision, the official DINOv2 dependencies, Hugging Face datasets, NumPy, pandas and psutil. Make the cloned DINOv2 source importable before starting Python. Provide `HF_TOKEN` through your environment.

```bash
export DINOV2_REPO=/path/to/dinov2
export AGA_WORK="$PWD/runs"
PYTHONPATH="$DINOV2_REPO:$PWD" python -m src.training
```

Each launch creates a distinct run directory. Keep its configuration with the checkpoint. For evaluation, first set the checkpoint paths, dataset sources and tasks in `evaluation.py`, then run `python -m src.evaluation`. The evaluation script uses `/kaggle/working` when available and otherwise uses `~/aga`. The visualization script assumes a Kaggle environment and runs on import. Use the [interactive notebook](../notebooks/visualization/aga_post_training_analysis.ipynb) to choose query patches.
