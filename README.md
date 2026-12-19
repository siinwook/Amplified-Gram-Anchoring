# Amplified Gram Anchoring

[Research report (PDF)](report/AGA_report.pdf) · [PyTorch loss](src/aga_loss.py) · [Full results](results/README.md) · [Run guide](notebooks/README.md)

**Does strengthening already similar image patches help a vision transformer retain spatial detail?** I tested this question by changing the target used in Gram anchoring and comparing three variants of DINOv2-S/14 under the same frozen-probe protocol.

**The value of correcting the target varied by task.** On VOC 2012, amplification alone lowered mIoU from 77.19% to 76.88%. Adding Higham correction raised it to 78.13%. On ADE20K and NYUv2, both amplified variants reached the same scores at the reported precision. On the Oxford-IIIT Pet test split, AGA scored 76.00% and AGA-H scored 75.93%.

## Dense prediction

All three runs started from the same pretrained DINOv2-S/14 backbone and used 1,500 refinement steps on streamed ImageNet-1K data. I froze each resulting backbone and trained lightweight prediction heads.

Segmentation scores are mIoU (%). NYUv2 reports depth RMSE.

| Model | VOC 2012 ↑ | ADE20K ↑ | Oxford-IIIT Pet ↑ | NYUv2 ↓ |
|:--|--:|--:|--:|--:|
| Gram | 77.19 | 40.12 | 75.58 | 0.531 |
| AGA | 76.88 | **41.17** | **76.00** | **0.524** |
| **AGA-H** | **78.13** | **41.17** | 75.93 | **0.524** |

**Cost.** On a Kaggle NVIDIA T4, refinement took about 3 hours for AGA and 6.5 hours for AGA-H. The largest observed gain from adding correction was on VOC 2012.

**Scope.** These results cover one backbone scale and one evaluation seed. VOC 2012, ADE20K and NYUv2 used the same split for probe selection and reporting. Oxford-IIIT Pet used a separate test split. Classification gains were inconsistent. The [full comparison](results/README.md) includes the pretrained and no-relation baselines, CIFAR-100, Flowers-102 and a preliminary parameter sweep.

## What changes in the loss?

![Teacher target transformation and student supervision](results/figures/aga_method.png)

The loss computes pairwise cosine similarities between student patch embeddings. The three variants differ only in how they construct the target from a frozen teacher.

- **Gram** uses the teacher matrix directly.
- **AGA** applies a normalized tanh transform above a similarity of 0.4. It leaves lower values unchanged and fixes the endpoint at 1.
- **AGA-H** then applies up to 10 iterations of Higham's algorithm with Dykstra correction. This can also move weaker similarities. A finite budget can leave small negative eigenvalues.

All three minimize mean squared error against the target alongside DINO, iBOT and KoLeo losses. The transform adds no trainable parameters. The experiment adapts the Gram anchoring idea from [DINOv3](https://arxiv.org/abs/2508.10104) to a short DINOv2 refinement run.

## Where do similarities change?

![Patch cosine similarity differences between AGA-H and Gram](results/figures/similarity_difference_aga_h_minus_gram.png)

Each cross marks a query patch. The maps show AGA-H minus Gram for that query. Each example uses its own color scale, so compare spatial patterns within each image. These selected examples illustrate the change in representation. They do not establish why the probe scores changed.

## Running the experiments

1. Start with the [notebook guide](notebooks/README.md) for GPU setup, ImageNet-1K access and run settings. The notebooks use Kaggle paths.
2. Run the [refinement notebook](notebooks/refinement/aga_refinement.ipynb) for the required variants. Supply the resulting checkpoints to the [evaluation notebook](notebooks/evaluation/aga_full_split_frozen_backbone_evaluation.ipynb).
3. Use the [visualization notebook](notebooks/visualization/aga_post_training_analysis.ipynb) to compare the same image and query patch across backbones.

The repository includes [source modules](src/README.md), figures and reported scores. The [four refinement logs and plotting script](results/metrics/README.md) let you recreate the loss curves in Figure 4 without a GPU. The [frozen-probe summary](results/metrics/frozen_probe_summary.csv) lists the selection epoch, split and score for all 30 model–task pairs. Checkpoints are not included.

## References

- [DINOv3](https://arxiv.org/abs/2508.10104) — Gram anchoring
- [DINOv2](https://arxiv.org/abs/2304.07193) — pretrained ViT-S/14 backbone
- [Higham (2002)](https://doi.org/10.1093/imanum/22.3.329) — nearest correlation matrix
