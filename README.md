# Fastener Defect Inspection: Open Source DL Pipeline

This repository contains the experimental pipeline used in the paper *"Open Source Deep Learning Models for Accurate Fastener Defect Inspection"*, developed in collaboration with Dimac S.r.l. It covers both tasks studied in the paper:

- **Binary classification** of fastener images into conforming (OK) and defective (NOK), compared across `ResNet-50`, `EfficientNet-B0`, and `ViT-L/16`.
- **Semantic segmentation** of defective regions, compared across `U-Net` (ResNet-34 encoder) and `Mask2Former` (Swin-Large backbone, ADE20K-pretrained).

Three industrial datasets are considered: gears, cups, and screw heads.

## Repository structure

| File | Description |
|---|---|
| `cnn-dimac.py` | Training/evaluation script for the CNN classifiers (`ResNet-50`, `EfficientNet-B0`, and `EfficientNet-B3`). |
| `vit-dimac.py` | Training/evaluation script for the Vision Transformer classifier (any HuggingFace `ViTForImageClassification` checkpoint). |
| `unet-dimac.py` | Training/evaluation script for the `U-Net` segmentation model (via `segmentation_models_pytorch`). |
| `mask2former.py` | Training/evaluation script for `Mask2Former` (`facebook/mask2former-swin-large-ade-semantic`). |
| `ds.py` | Stratified K-fold dataset/dataloader builder for the classification task (`torchvision.datasets.ImageFolder`). |
| `segmentation_ds.py` | K-fold dataset/dataloader builder for `U-Net`, reading `images_png/` and `masks_png/` pairs. |
| `m2f_ds.py` | K-fold dataset/dataloader builder for `Mask2Former`, including the HuggingFace image-processor collate function. |
| `*-cnn.yaml`, `*-vit.yaml`, `*-unet.yaml` | Per-dataset training configurations (one set per model family, for each of `ingranaggi` / gears, `testaviti` / screw heads, `scodellini` / cups). |
| `Snakefile` | Snakemake rule automating the `Mask2Former` runs across all three datasets. |

## Requirements

- Python 3.9+
- `torch`, `torchvision`
- `transformers`
- `segmentation_models_pytorch`
- `scikit-learn`
- `numpy`
- `matplotlib`
- `Pillow`
- `PyYAML`
- `snakemake` (optional, only needed to run the `Snakefile`)

A CUDA-capable GPU is strongly recommended; all scripts fall back to CPU automatically if CUDA is unavailable, but training times will increase substantially.

## Data availability

The datasets used in the paper are proprietary and covered by a non-disclosure agreement with Dimac S.r.l., and are **not** included in this repository. To run the pipeline on your own data, reproduce the following layout under a local `data/` directory:

**Classification** (`torchvision.datasets.ImageFolder` layout):
```
data/<dataset_name>/classification/
├── OK/
│   └── *.bmp
└── NOK/
    └── *.bmp
```

**Segmentation** (paired images and binary masks, same filename in both folders):
```
data/anomaly_det_<DatasetName>/
├── images_png/
│   └── *.png
└── masks_png/
    └── *.png
```

## Configuration

Each YAML config exposes three sections:

```yaml
dataset:
  path: data/<dataset_name>/classification   # or data/anomaly_det_<DatasetName> for segmentation
  batch_size: 32
  n_splits: 10                                # number of cross-validation folds

training:
  epochs: 50
  lr: 5e-4
  patience: 15                                # early stopping patience, on validation loss

model:
  num_labels: 2
  name: "efficientnet_b0"                     # or "resnet50", or a HuggingFace ViT checkpoint id
```

Note: `unet-dimac.py` and `mask2former.py` hardcode their model identity in the script itself (`ResNet-34` encoder for `U-Net`, `facebook/mask2former-swin-large-ade-semantic` for `Mask2Former`); the `model.name` field in the segmentation YAML configs is not read by either script and can be ignored.

## Running

```bash
# CNN classifiers (set model.name to "resnet50" or "efficientnet_b0" in the config)
python cnn-dimac.py -c ingranaggi-cnn.yaml

# ViT classifier
python vit-dimac.py -c ingranaggi-vit.yaml

# U-Net segmentation
python unet-dimac.py -c ingranaggi-unet.yaml

# Mask2Former segmentation
python mask2former.py -c ingranaggi-unet.yaml
```

Each run performs stratified (classification) or plain (segmentation) K-fold cross-validation as specified by `dataset.n_splits`, and writes a `run-<uuid>/` output directory containing, for every fold: training/validation loss history, best-checkpoint metrics, a classification/segmentation report, prediction files, and diagnostic plots (confusion matrix, ROC/PR curves for classification). A `crossval_summary.json` / `crossval_summary.txt` aggregating mean and standard deviation across folds is produced at the end of each run.

The provided `*-cnn.yaml` configs are set up for `EfficientNet-B0`; to reproduce the `ResNet-50` results, copy a `*-cnn.yaml` file and change `model.name` to `"resnet50"`.

## Automated runs

The included `Snakefile` automates the `Mask2Former` runs across all three datasets:

```bash
snakemake --cores 1
```

This reuses the `*-unet.yaml` configs (for the dataset path, batch size, epochs, and patience fields) and writes logs to `logs/` and completion markers to `snakemake_done/`.

## Citation

If you use this code, please cite the associated paper (details to be added upon publication).
