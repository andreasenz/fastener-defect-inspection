from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold


class BinarySegmentationDataset(Dataset):
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.images_dir = self.dataset_path / "images_png"
        self.masks_dir = self.dataset_path / "masks_png"

        self.image_paths = sorted(
            [p for p in self.images_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
        )

        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {self.images_dir}")

        self.mask_paths = []
        for img_path in self.image_paths:
            mask_path = self.masks_dir / img_path.name
            if not mask_path.exists():
                raise FileNotFoundError(f"Mask not found for {img_path.name}: expected {mask_path}")
            self.mask_paths.append(mask_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image_np = np.array(image)
        mask_np = np.array(mask)

        # binarizzazione robusta
        mask_np = (mask_np > 0).astype(np.uint8)

        return {
            "image": image_np,                # H,W,3
            "mask": mask_np,                  # H,W con valori 0/1
            "image_id": img_path.stem,
        }


def build_collate_fn(image_processor):
    def collate_fn(batch):
        images = []
        segmentation_maps = []
        image_ids = []
        target_sizes = []

        for item in batch:
            img = item["image"]
            seg = item["mask"].astype(np.uint8)

            images.append(img)
            segmentation_maps.append(seg)
            image_ids.append(item["image_id"])
            target_sizes.append((seg.shape[0], seg.shape[1]))  # (H, W)

        encoding = image_processor(
            images=images,
            segmentation_maps=segmentation_maps,
            return_tensors="pt",
        )

        # utili per metriche / report
        encoding["segmentation_maps"] = segmentation_maps
        encoding["image_ids"] = image_ids
        encoding["target_sizes"] = target_sizes

        return encoding

    return collate_fn


def get_dataloaders(
    dataset_path,
    n_splits,
    batch_size,
    image_processor,
    num_workers=4,
    seed=42,
):
    dataset = BinarySegmentationDataset(dataset_path)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    collate_fn = build_collate_fn(image_processor)

    folds = []

    for fold_id, (train_idx, val_idx) in enumerate(kf.split(range(len(dataset))), start=1):
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )

        folds.append({
            "fold_id": fold_id,
            "train_loader": train_loader,
            "val_loader": val_loader,
        })

    return folds