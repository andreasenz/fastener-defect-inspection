import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import yaml
import numpy as np
import matplotlib.pyplot as plt

import torch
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

from transformers import (
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
)

from m2f_ds import get_dataloaders


def dict_to_ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_ns(v) for k, v in d.items()})
    return d


def compute_segmentation_metrics_from_maps(pred_map, true_map):
    """
    pred_map: np.ndarray [H, W], valori interi {0,1}
    true_map: np.ndarray [H, W], valori interi {0,1}
    """
    y_pred = pred_map.astype(np.uint8).ravel()
    y_true = true_map.astype(np.uint8).ravel()

    dice = f1_score(y_true, y_pred, zero_division=0)
    iou = jaccard_score(y_true, y_pred, zero_division=0)
    return dice, iou


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    image_processor,
    num_epochs=50,
    patience=15,
    save_path="best_model.pt",
    use_amp=True,
    max_grad_norm=1.0,
):
    model.to(device)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )

    scaler = torch.amp.GradScaler(enabled=(use_amp and device.type == "cuda"))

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

        running_loss = 0.0
        running_dice = 0.0
        running_iou = 0.0
        n_batches = 0

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            mask_labels = [x.to(device) for x in batch["mask_labels"]]
            class_labels = [x.to(device) for x in batch["class_labels"]]

            # usate solo per metriche
            gt_segmentation_maps = batch["segmentation_maps"]
            target_sizes = batch["target_sizes"]

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                enabled=(use_amp and device.type == "cuda"),
                device_type=device.type
            ):
                outputs = model(
                    pixel_values=pixel_values,
                    mask_labels=mask_labels,
                    class_labels=class_labels,
                )
                loss = outputs.loss

            scaler.scale(loss).backward()

            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            with torch.no_grad():
                pred_maps = image_processor.post_process_semantic_segmentation(
                    outputs,
                    target_sizes=target_sizes
                )

                batch_dice = 0.0
                batch_iou = 0.0

                for pred_map, true_map in zip(pred_maps, gt_segmentation_maps):
                    pred_np = pred_map.cpu().numpy().astype(np.uint8)
                    true_np = np.asarray(true_map, dtype=np.uint8)

                    dice, iou = compute_segmentation_metrics_from_maps(pred_np, true_np)
                    batch_dice += dice
                    batch_iou += iou

                batch_size = len(pred_maps)
                running_dice += batch_dice / batch_size
                running_iou += batch_iou / batch_size

            n_batches += 1

        avg_train_loss = running_loss / max(n_batches, 1)
        avg_train_dice = running_dice / max(n_batches, 1)
        avg_train_iou = running_iou / max(n_batches, 1)

        model.eval()

        val_running_loss = 0.0
        val_running_dice = 0.0
        val_running_iou = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                mask_labels = [x.to(device) for x in batch["mask_labels"]]
                class_labels = [x.to(device) for x in batch["class_labels"]]

                gt_segmentation_maps = batch["segmentation_maps"]
                target_sizes = batch["target_sizes"]

                outputs = model(
                    pixel_values=pixel_values,
                    mask_labels=mask_labels,
                    class_labels=class_labels,
                )
                loss = outputs.loss
                val_running_loss += loss.item()

                pred_maps = image_processor.post_process_semantic_segmentation(
                    outputs,
                    target_sizes=target_sizes
                )

                batch_dice = 0.0
                batch_iou = 0.0

                for pred_map, true_map in zip(pred_maps, gt_segmentation_maps):
                    pred_np = pred_map.cpu().numpy().astype(np.uint8)
                    true_np = np.asarray(true_map, dtype=np.uint8)

                    dice, iou = compute_segmentation_metrics_from_maps(pred_np, true_np)
                    batch_dice += dice
                    batch_iou += iou

                batch_size = len(pred_maps)
                val_running_dice += batch_dice / batch_size
                val_running_iou += batch_iou / batch_size

                val_batches += 1

        avg_val_loss = val_running_loss / max(val_batches, 1)
        avg_val_dice = val_running_dice / max(val_batches, 1)
        avg_val_iou = val_running_iou / max(val_batches, 1)

        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        lrs.append(current_lr)

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        train_dice_history.append(avg_train_dice)
        val_dice_history.append(avg_val_dice)
        train_iou_history.append(avg_train_iou)
        val_iou_history.append(avg_val_iou)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"train loss {avg_train_loss:.4f} dice {avg_train_dice:.4f} iou {avg_train_iou:.4f} | "
            f"val loss {avg_val_loss:.4f} dice {avg_val_dice:.4f} iou {avg_val_iou:.4f} | "
            f"lr {current_lr:.2e}"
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
            torch.save(best_ckpt, save_path)
            print("✓ Saved best model")
        else:
            early_stopping_counter += 1
            print(f"Early stopping counter {early_stopping_counter}/{patience}")

            if early_stopping_counter >= patience:
                print("Early stopping triggered")
                break

    if best_ckpt is None:
        best_ckpt = torch.load(save_path, map_location=device)

    model.load_state_dict(best_ckpt["model_state"])

    return {
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "train_dice_history": train_dice_history,
        "val_dice_history": val_dice_history,
        "train_iou_history": train_iou_history,
        "val_iou_history": val_iou_history,
        "lrs": lrs,
    }


def evaluate_segmentation_model(
    model,
    dataloader,
    device,
    image_processor,
    output_dir,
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
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            true_maps = batch["segmentation_maps"]
            image_ids = batch["image_ids"]
            target_sizes = batch["target_sizes"]

            outputs = model(pixel_values=pixel_values)

            pred_maps = image_processor.post_process_semantic_segmentation(
                outputs,
                target_sizes=target_sizes
            )

            for i, (pred_map, true_map) in enumerate(zip(pred_maps, true_maps)):
                pred_np = pred_map.cpu().numpy().astype(np.uint8)
                true_np = np.asarray(true_map, dtype=np.uint8)

                y_true = true_np.ravel()
                y_pred = pred_np.ravel()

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
        "class_names": list(class_names),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "global_iou": float(jaccard_score(all_y_true, all_y_pred, zero_division=0)),
        "global_dice": float(f1_score(all_y_true, all_y_pred, zero_division=0)),
        "global_precision": float(precision_score(all_y_true, all_y_pred, zero_division=0)),
        "global_recall": float(recall_score(all_y_true, all_y_pred, zero_division=0)),
        "global_pixel_accuracy": float(accuracy_score(all_y_true, all_y_pred)),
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
        "global_iou": collect("global_iou"),
        "global_dice": collect("global_dice"),
        "global_precision": collect("global_precision"),
        "global_recall": collect("global_recall"),
        "global_pixel_accuracy": collect("global_pixel_accuracy"),
        "mean_iou": collect("mean_iou"),
        "mean_dice": collect("mean_dice"),
        "mean_precision": collect("mean_precision"),
        "mean_recall": collect("mean_recall"),
        "mean_pixel_accuracy": collect("mean_pixel_accuracy"),
    }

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

    for key, label in [
        ("global_iou", "Global IoU"),
        ("global_dice", "Global Dice"),
        ("global_precision", "Global Precision"),
        ("global_recall", "Global Recall"),
        ("global_pixel_accuracy", "Global Pixel Accuracy"),
        ("mean_iou", "Mean IoU per image"),
        ("mean_dice", "Mean Dice per image"),
        ("mean_precision", "Mean Precision per image"),
        ("mean_recall", "Mean Recall per image"),
        ("mean_pixel_accuracy", "Mean Pixel Accuracy per image"),
    ]:
        if summary.get(key) is not None:
            print(f"{label}: {summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="mask2former-dimac",
        description="Training Mask2Former model on DIMAC datasets",
        epilog="Run cross-validation on specified dataset",
    )
    parser.add_argument(
        "-c", "--config", type=Path, required=True, help="path to yaml config file"
    )
    args = parser.parse_args()

    path = args.config
    assert path.exists()

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    run_name = f"run-{uuid.uuid1()}"
    os.makedirs(run_name, exist_ok=True)

    with open(Path(run_name) / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    cfg = dict_to_ns(cfg)
    print(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_processor = Mask2FormerImageProcessor.from_pretrained(
        "facebook/mask2former-swin-large-ade-semantic",
        ignore_index=255,
        do_resize=True,
        size={"height": 224, "width": 224},
        do_rescale=True,
        do_normalize=True,
    )

    folds = get_dataloaders(
        dataset_path=cfg.dataset.path,
        n_splits=cfg.dataset.n_splits,
        batch_size=cfg.dataset.batch_size,
        image_processor=image_processor,
        num_workers=getattr(cfg.dataset, "num_workers", 4),
    )

    all_fold_metrics = []

    for fold in folds:
        fold = dict_to_ns(fold)

        train_loader = fold.train_loader
        val_loader = fold.val_loader

        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            "facebook/mask2former-swin-large-ade-semantic",
            num_labels=2,
            ignore_mismatched_sizes=True,
            id2label={0: "background", 1: "defect"},
            label2id={"background": 0, "defect": 1},
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg.training.lr),
            weight_decay=float(getattr(cfg.training, "weight_decay", 1e-4)),
        )

        ckpt_path = f"{run_name}/best_model.pt"

        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            image_processor=image_processor,
            num_epochs=cfg.training.epochs,
            patience=cfg.training.patience,
            save_path=ckpt_path,
            use_amp=getattr(cfg.training, "use_amp", True),
            max_grad_norm=getattr(cfg.training, "max_grad_norm", 1.0),
        )

        with open(f"{run_name}/fold_{fold.fold_id}_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        metrics = evaluate_segmentation_model(
            model=model,
            dataloader=val_loader,
            device=device,
            image_processor=image_processor,
            output_dir=run_name,
            prefix=f"fold_{fold.fold_id}_val",
            class_names=("background", "defect"),
        )

        all_fold_metrics.append(metrics)

    summary = summarize_crossval_segmentation_results(
        fold_metrics=all_fold_metrics,
        output_dir=run_name
    )
    print_crossval_segmentation_summary(summary)