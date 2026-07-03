import os
import numpy as np
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import transforms
from PIL import Image
import torch 

class DefectSegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, image_size=(512, 512)):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_size = image_size

        self.image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(".png")])

        self.image_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
        ])

        self.mask_resize = transforms.Resize(image_size, interpolation=Image.NEAREST)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_filename = self.image_files[idx]
        image_path = os.path.join(self.images_dir, image_filename)
        mask_path = os.path.join(self.masks_dir, image_filename)

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = self.image_transform(image)

        mask = self.mask_resize(mask)
        mask = np.array(mask)

        if mask.max() > 1:
            mask = (mask > 127).astype(np.float32)
        else:
            mask = mask.astype(np.float32)

        mask = torch.from_numpy(mask).unsqueeze(0)  # [1, H, W]

        return {
            "image": image,
            "mask": mask,
            "image_id": image_filename
        }

def get_dataloaders(
    root_dir,
    num_folds=5,
    batch_size=4,
    image_size=(512, 512),
    num_workers=4,
    shuffle_train=True,
    random_seed=42
):
    """
    Build dataloaders for ALL folds in cross-validation.

    Returns:
        folds_loaders: list of tuples
            [(train_loader, val_loader), ...]
    """

    images_dir = os.path.join(root_dir, "images_png")
    masks_dir = os.path.join(root_dir, "masks_png")

    dataset = DefectSegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        image_size=image_size
    )

    if len(dataset) == 0:
        raise ValueError(f"No PNG images found in {images_dir}")

    indices = np.arange(len(dataset))

    kf = KFold(
        n_splits=num_folds,
        shuffle=True,
        random_state=random_seed
    )

    folds_loaders = []

    for fold_id, (train_idx, val_idx) in enumerate(kf.split(indices)):

        train_dataset = Subset(dataset, train_idx)
        val_dataset = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        folds_loaders.append({
            "fold_id": fold_id,
            "train_loader": train_loader,
            "val_loader": val_loader
        })

    return folds_loaders