# Alzheimer's Disease Staging from MRI

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-alzheimer-mri/blob/main/notebooks/train_colab.ipynb)

**Modality:** MRI
**Dataset:** [uraninjo/augmented-alzheimer-mri-dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset)
**Task:** classification

Non / very mild / mild / moderate demented slices. Imbalanced in the original data.

## What this project tries to beat
Class imbalance and augmented copies inflate public results. This project trains only on the ORIGINAL images (augmented folder excluded to avoid leaked copies), with balanced sampling and macro metrics. The files carry no patient ID, so the split is by image and slices from one patient may appear in both train and test.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Image-level split with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50 | _not run yet_ |
| **ours** | convnext_small.fb_in22k_ft_in1k | auc=0.9991, accuracy=0.9812, macro_f1=0.9874, balanced_accuracy=0.9879 |

![confusion.png](results/08_alzheimer_mri/confusion.png)
![roc.png](results/08_alzheimer_mri/roc.png)
![curves.png](results/08_alzheimer_mri/curves.png)
![gradcam.png](results/08_alzheimer_mri/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 960 images, ConvNeXt-Small with a balanced sampler (no class-weighted loss on top, which earlier caused a failed 44% run). **No ResNet50 baseline was run in this session, so there is no like-for-like comparison here.** The dataset has no patient identifiers, so the split is by image and slices from one patient may appear in both train and test; the scores are probably optimistic. The Moderate class has only 10 test images.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- Ordinal loss variant
- Slice-leakage analysis
- Grad-CAM on the hippocampal region

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
