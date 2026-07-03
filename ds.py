import numpy as np
import torch
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Subset
from pathlib import Path


def get_transforms():
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, val_transform


def get_crossval_folds(
    dataset_root, n_splits=5, batch_size=16, num_workers=0, random_state=42
):
    dataset_root = Path(dataset_root)
    train_transform, val_transform = get_transforms()
    base_dataset = datasets.ImageFolder(root=str(dataset_root))
    targets = np.array(base_dataset.targets)
    classes = np.arange(len(base_dataset.classes))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for fold_id, (train_idx, val_idx) in enumerate(
        skf.split(np.zeros(len(targets)), targets), start=1
    ):
        train_dataset = datasets.ImageFolder(
            root=str(dataset_root), transform=train_transform
        )
        val_dataset = datasets.ImageFolder(
            root=str(dataset_root), transform=val_transform
        )
        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(val_dataset, val_idx)
        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )
        # compute class weights ONLY on the training labels of this fold
        y_train = targets[train_idx]
        class_weights = compute_class_weight(
            class_weight="balanced", classes=classes, y=y_train
        )
        class_weights = torch.tensor(class_weights, dtype=torch.float32)
        folds.append(
            {
                "fold_id": fold_id,
                "train_loader": train_loader,
                "val_loader": val_loader,
                "class_weights": class_weights,
            }
        )
    return folds, base_dataset.classes
