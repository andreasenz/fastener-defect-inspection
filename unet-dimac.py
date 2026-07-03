import json
import torch
import torch.nn as nn
from transformers import get_cosine_schedule_with_warmup
from torch.nn.utils import clip_grad_norm_
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    jaccard_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)
import numpy as np
import matplotlib.pyplot as plt
def compute_segmentation_metrics(logits, masks, threshold=0.5):
    """
    logits: torch tensor [B,1,H,W]
    masks:  torch tensor [B,1,H,W]
    """

    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    preds = preds.detach().cpu().numpy().astype(np.uint8).ravel()
    targets = masks.detach().cpu().numpy().astype(np.uint8).ravel()

    dice = f1_score(targets, preds, zero_division=0)
    iou = jaccard_score(targets, preds, zero_division=0)

    return dice, iou

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1 - dice

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(logits, targets)


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs=50,
    patience=15,
    save_path="best_model.pt",
    use_amp=True,
    max_grad_norm=1.0,
    warmup_ratio=0.1
):
    model.to(device)
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=3, factor=0.5
        )

    scaler = torch.amp.GradScaler(enabled=(use_amp and device.type == "cuda"))
    loss_fn = BCEDiceLoss(0.5, 0.5)
    
    best_val_loss = float("inf")
    early_stopping_counter = 0

    train_loss_history = []
    val_loss_history = []

    train_dice_history = []
    val_dice_history = []

    train_iou_history = []
    val_iou_history = []
    lrs = []

    best_ckpt = None
    
    for epoch in range(num_epochs):
        model.train()

        running_loss = 0
        running_dice = 0
        running_iou = 0
        n_batches = 0
        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(enabled=(use_amp and device.type == "cuda"), device_type=device.type):
                logits = model(images)
                loss = loss_fn(logits, masks)

            scaler.scale(loss).backward()

            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            dice, iou = compute_segmentation_metrics(logits, masks)
            running_dice += dice
            running_iou += iou

            n_batches += 1

        avg_train_loss = running_loss / n_batches
        avg_train_dice = running_dice / n_batches
        avg_train_iou = running_iou / n_batches
        model.eval()

        val_running_loss = 0
        val_running_dice = 0
        val_running_iou = 0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                masks = batch["mask"].to(device)

                logits = model(images)
                loss = loss_fn(logits, masks)

                val_running_loss += loss.item()

                dice, iou = compute_segmentation_metrics(logits, masks)
                val_running_dice += dice
                val_running_iou += iou

                val_batches += 1

        avg_val_loss = val_running_loss / val_batches
        avg_val_dice = val_running_dice / val_batches
        avg_val_iou = val_running_iou / val_batches

        scheduler.step(avg_val_loss)

        lrs.append(optimizer.param_groups[0]["lr"])

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)

        train_dice_history.append(avg_train_dice)
        val_dice_history.append(avg_val_dice)

        train_iou_history.append(avg_train_iou)
        val_iou_history.append(avg_val_iou)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"train loss {avg_train_loss:.4f} dice {avg_train_dice:.4f} | "
            f"val loss {avg_val_loss:.4f} dice {avg_val_dice:.4f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stopping_counter = 0
            
            best_ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
            }
            torch.save(model.state_dict(), save_path)
            print(" ✓ Saved best model")

        else:
            early_stopping_counter += 1
            print(f" Early stopping counter {early_stopping_counter}/{patience}")

            if early_stopping_counter >= patience:
                print(" Early stopping triggered")
                break
    if best_ckpt is None:
        best_ckpt = torch.load(save_path, map_location=device)

    model.load_state_dict(best_ckpt["model_state"])
    return (
        train_loss_history,
        val_loss_history,
        train_dice_history,
        val_dice_history,
        train_iou_history,
        val_iou_history,
        lrs,
    )
    
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    jaccard_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)


def evaluate_segmentation_model(
    model,
    dataloader,
    device,
    output_dir,
    threshold=0.5,
    plot_confusion_matrix=True,
    save_predictions=True,
    prefix="val",
    class_names=("background", "defect"),
):
    model.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_y_true = []
    all_y_pred = []

    per_image_results = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device, non_blocking=True)
            true_masks = batch["mask"].to(device, non_blocking=True)
            image_ids = batch.get("image_id", [f"sample_{i}" for i in range(images.shape[0])])

            logits = model(images)
            probs = torch.sigmoid(logits)
            pred_masks = (probs > threshold).float()

            true_np = true_masks.cpu().numpy().astype(np.uint8)
            pred_np = pred_masks.cpu().numpy().astype(np.uint8)

            for i in range(images.shape[0]):
                y_true = true_np[i].ravel()
                y_pred = pred_np[i].ravel()
                image_id = image_ids[i]

                all_y_true.extend(y_true.tolist())
                all_y_pred.extend(y_pred.tolist())

                image_metrics = {
                    "image_id": image_id,
                    "iou": float(jaccard_score(y_true, y_pred, zero_division=0)),
                    "dice": float(f1_score(y_true, y_pred, zero_division=0)),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "pixel_accuracy": float(accuracy_score(y_true, y_pred)),
                }
                per_image_results.append(image_metrics)

    all_y_true = np.asarray(all_y_true, dtype=np.uint8)
    all_y_pred = np.asarray(all_y_pred, dtype=np.uint8)

    cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1])

    report_text = classification_report(
        all_y_true,
        all_y_pred,
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        all_y_true,
        all_y_pred,
        target_names=list(class_names),
        digits=4,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "num_images": int(len(per_image_results)),
        "num_pixels": int(len(all_y_true)),
        "threshold": float(threshold),
        "class_names": list(class_names),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,

        # metriche globali pixel-wise
        "global_iou": float(jaccard_score(all_y_true, all_y_pred, zero_division=0)),
        "global_dice": float(f1_score(all_y_true, all_y_pred, zero_division=0)),
        "global_precision": float(precision_score(all_y_true, all_y_pred, zero_division=0)),
        "global_recall": float(recall_score(all_y_true, all_y_pred, zero_division=0)),
        "global_pixel_accuracy": float(accuracy_score(all_y_true, all_y_pred)),

        # metriche medie per immagine
        "mean_iou": float(np.mean([x["iou"] for x in per_image_results])),
        "std_iou": float(np.std([x["iou"] for x in per_image_results], ddof=1)) if len(per_image_results) > 1 else 0.0,
        "mean_dice": float(np.mean([x["dice"] for x in per_image_results])),
        "std_dice": float(np.std([x["dice"] for x in per_image_results], ddof=1)) if len(per_image_results) > 1 else 0.0,
        "mean_precision": float(np.mean([x["precision"] for x in per_image_results])),
        "std_precision": float(np.std([x["precision"] for x in per_image_results], ddof=1)) if len(per_image_results) > 1 else 0.0,
        "mean_recall": float(np.mean([x["recall"] for x in per_image_results])),
        "std_recall": float(np.std([x["recall"] for x in per_image_results], ddof=1)) if len(per_image_results) > 1 else 0.0,
        "mean_pixel_accuracy": float(np.mean([x["pixel_accuracy"] for x in per_image_results])),
        "std_pixel_accuracy": float(np.std([x["pixel_accuracy"] for x in per_image_results], ddof=1)) if len(per_image_results) > 1 else 0.0,
    }

    if plot_confusion_matrix:
        fig, ax = plt.subplots(figsize=(6, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"Pixel Confusion Matrix - {prefix}")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    with open(output_dir / f"{prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Num images: {metrics['num_images']}\n")
        f.write(f"Num pixels: {metrics['num_pixels']}\n")
        f.write(f"Threshold: {metrics['threshold']:.4f}\n")
        f.write(f"Classes: {metrics['class_names']}\n\n")

        f.write("Confusion Matrix:\n")
        f.write(np.array2string(cm))
        f.write("\n\n")

        f.write("Classification Report:\n")
        f.write(report_text)
        f.write("\n\n")

        f.write("Global pixel-wise metrics:\n")
        f.write(f"IoU: {metrics['global_iou']:.4f}\n")
        f.write(f"Dice: {metrics['global_dice']:.4f}\n")
        f.write(f"Precision: {metrics['global_precision']:.4f}\n")
        f.write(f"Recall: {metrics['global_recall']:.4f}\n")
        f.write(f"Pixel Accuracy: {metrics['global_pixel_accuracy']:.4f}\n\n")

        f.write("Per-image average metrics:\n")
        f.write(f"IoU: {metrics['mean_iou']:.4f} ± {metrics['std_iou']:.4f}\n")
        f.write(f"Dice: {metrics['mean_dice']:.4f} ± {metrics['std_dice']:.4f}\n")
        f.write(f"Precision: {metrics['mean_precision']:.4f} ± {metrics['std_precision']:.4f}\n")
        f.write(f"Recall: {metrics['mean_recall']:.4f} ± {metrics['std_recall']:.4f}\n")
        f.write(f"Pixel Accuracy: {metrics['mean_pixel_accuracy']:.4f} ± {metrics['std_pixel_accuracy']:.4f}\n")

    with open(output_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if save_predictions:
        with open(output_dir / f"{prefix}_predictions.csv", "w", encoding="utf-8") as f:
            f.write("image_id,iou,dice,precision,recall,pixel_accuracy\n")
            for row in per_image_results:
                f.write(
                    f"{row['image_id']},"
                    f"{row['iou']:.8f},"
                    f"{row['dice']:.8f},"
                    f"{row['precision']:.8f},"
                    f"{row['recall']:.8f},"
                    f"{row['pixel_accuracy']:.8f}\n"
                )

    return metrics

def summarize_crossval_segmentation_results(
    fold_metrics,
    output_dir,
    filename="crossval_summary.json"
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def collect(metric_name):
        vals = [fm[metric_name] for fm in fold_metrics if fm.get(metric_name) is not None]
        if not vals:
            return None
        vals = np.asarray(vals, dtype=float)
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "values": vals.tolist(),
        }

    summary = {
        "num_folds": len(fold_metrics),

        # global pixel-wise
        "global_iou": collect("global_iou"),
        "global_dice": collect("global_dice"),
        "global_precision": collect("global_precision"),
        "global_recall": collect("global_recall"),
        "global_pixel_accuracy": collect("global_pixel_accuracy"),

        # per-image average
        "mean_iou": collect("mean_iou"),
        "mean_dice": collect("mean_dice"),
        "mean_precision": collect("mean_precision"),
        "mean_recall": collect("mean_recall"),
        "mean_pixel_accuracy": collect("mean_pixel_accuracy"),
    }

    # opzionale: summary delle metriche per classe dal classification_report
    if fold_metrics:
        class_names = fold_metrics[0].get("class_names", [])
        per_class = {}

        for cname in class_names:
            precision_vals = []
            recall_vals = []
            f1_vals = []

            for fm in fold_metrics:
                rep = fm.get("classification_report", {})
                if cname in rep:
                    precision_vals.append(rep[cname]["precision"])
                    recall_vals.append(rep[cname]["recall"])
                    f1_vals.append(rep[cname]["f1-score"])

            per_class[cname] = {
                "precision": {
                    "mean": float(np.mean(precision_vals)),
                    "std": float(np.std(precision_vals, ddof=1)) if len(precision_vals) > 1 else 0.0,
                    "values": precision_vals,
                },
                "recall": {
                    "mean": float(np.mean(recall_vals)),
                    "std": float(np.std(recall_vals, ddof=1)) if len(recall_vals) > 1 else 0.0,
                    "values": recall_vals,
                },
                "f1-score": {
                    "mean": float(np.mean(f1_vals)),
                    "std": float(np.std(f1_vals, ddof=1)) if len(f1_vals) > 1 else 0.0,
                    "values": f1_vals,
                },
            }

        summary["per_class"] = per_class

    with open(output_dir / filename, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(output_dir / "crossval_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Number of folds: {summary['num_folds']}\n\n")

        for key in [
            "global_iou",
            "global_dice",
            "global_precision",
            "global_recall",
            "global_pixel_accuracy",
            "mean_iou",
            "mean_dice",
            "mean_precision",
            "mean_recall",
            "mean_pixel_accuracy",
        ]:
            value = summary.get(key)
            if value is not None:
                f.write(
                    f"{key}: mean={value['mean']:.4f}, "
                    f"std={value['std']:.4f}, "
                    f"values={value['values']}\n"
                )

        if "per_class" in summary:
            f.write("\nPer-class metrics:\n")
            for cname, class_metrics in summary["per_class"].items():
                f.write(f"\nClass: {cname}\n")
                for metric_name, metric_stats in class_metrics.items():
                    f.write(
                        f"  {metric_name}: mean={metric_stats['mean']:.4f}, "
                        f"std={metric_stats['std']:.4f}, "
                        f"values={metric_stats['values']}\n"
                    )

    return summary

def print_crossval_segmentation_summary(summary):
    print("\n=== Cross-validation summary ===")

    if summary["global_iou"] is not None:
        print(
            f"Global IoU: {summary['global_iou']['mean']:.4f} ± "
            f"{summary['global_iou']['std']:.4f}"
        )

    if summary["global_dice"] is not None:
        print(
            f"Global Dice: {summary['global_dice']['mean']:.4f} ± "
            f"{summary['global_dice']['std']:.4f}"
        )

    if summary["global_precision"] is not None:
        print(
            f"Global Precision: {summary['global_precision']['mean']:.4f} ± "
            f"{summary['global_precision']['std']:.4f}"
        )

    if summary["global_recall"] is not None:
        print(
            f"Global Recall: {summary['global_recall']['mean']:.4f} ± "
            f"{summary['global_recall']['std']:.4f}"
        )

    if summary["global_pixel_accuracy"] is not None:
        print(
            f"Global Pixel Accuracy: {summary['global_pixel_accuracy']['mean']:.4f} ± "
            f"{summary['global_pixel_accuracy']['std']:.4f}"
        )

    if summary["mean_iou"] is not None:
        print(
            f"Mean IoU per image: {summary['mean_iou']['mean']:.4f} ± "
            f"{summary['mean_iou']['std']:.4f}"
        )

    if summary["mean_dice"] is not None:
        print(
            f"Mean Dice per image: {summary['mean_dice']['mean']:.4f} ± "
            f"{summary['mean_dice']['std']:.4f}"
        )

    if summary["mean_precision"] is not None:
        print(
            f"Mean Precision per image: {summary['mean_precision']['mean']:.4f} ± "
            f"{summary['mean_precision']['std']:.4f}"
        )

    if summary["mean_recall"] is not None:
        print(
            f"Mean Recall per image: {summary['mean_recall']['mean']:.4f} ± "
            f"{summary['mean_recall']['std']:.4f}"
        )

    if summary["mean_pixel_accuracy"] is not None:
        print(
            f"Mean Pixel Accuracy per image: {summary['mean_pixel_accuracy']['mean']:.4f} ± "
            f"{summary['mean_pixel_accuracy']['std']:.4f}"
        )

if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import yaml
    from types import SimpleNamespace
    import uuid
    import os
    from segmentation_ds import get_dataloaders
    import segmentation_models_pytorch as smp
    
    def dict_to_ns(d):
        if isinstance(d, dict):
            return SimpleNamespace(**{k: dict_to_ns(v) for k, v in d.items()})
        return d

    parser = argparse.ArgumentParser(
                    prog='unet-dimac',
                    description='Training ViT model on DIMAC datasets',
                    epilog='Run cross-validation on specified dataset')
    parser.add_argument("-c","--config",type=Path, required=True, help="path to yaml config file" )
    args = parser.parse_args()
    path = args.config

    assert(path.exists())
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # TODO: save cfg
    run_name = f'run-{uuid.uuid1()}'
    os.makedirs(run_name)
    with open(run_name + "/config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    cfg = dict_to_ns(cfg)
    print(cfg)
    
    folds = get_dataloaders(cfg.dataset.path,cfg.dataset.n_splits, cfg.dataset.batch_size)
    all_fold_metrics = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ENCODER = "resnet34"
    ENCODER_WEIGHTS = "imagenet"
    IMAGE_SIZE = (512, 512)

    preprocess_input = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)

    for fold in folds:
        fold = dict_to_ns(fold)
        train_loader = fold.train_loader
        val_loader = fold.val_loader
        
        model = smp.Unet(
            encoder_name=ENCODER,
            encoder_weights=ENCODER_WEIGHTS,
            in_channels=3,
            classes=1
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.training.lr))
        
        history = train_model(
            model, train_loader, val_loader,optimizer, device, num_epochs=cfg.training.epochs, save_path=f"{run_name}/best_model.pt", patience=cfg.training.patience)
        print(f"{run_name}/fold_{fold.fold_id}_history.json")
        with open(f"{run_name}/fold_{fold.fold_id}_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        
        metrics = evaluate_segmentation_model(
            model=model,
            dataloader=val_loader,
            device=device,
            output_dir=run_name,
            threshold=0.5,
            prefix=f"fold_{fold.fold_id}_val"
        )
        all_fold_metrics.append(metrics)
        
    summary = summarize_crossval_segmentation_results(
        fold_metrics=all_fold_metrics,
        output_dir=run_name
    )
    print_crossval_segmentation_summary(summary)