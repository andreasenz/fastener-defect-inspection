import torch
from torch.nn.utils import clip_grad_norm_
from transformers import get_cosine_schedule_with_warmup
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    precision_recall_curve,
)
import json

import numpy as np

def set_trainable(model, *, num_layers_to_unfreeze=2, train_patterns=("classifier", "head", "mlp", "layernorm", "layer_norm")):
    """
    Esempio: congela tutto, poi sblocca parametri che matchano certe stringhe nel name.
    Adatta i pattern ai nomi reali del tuo modello.
    """
    for n, p in model.named_parameters():
        p.requires_grad = False

    for n, p in model.named_parameters():
        if any(k.lower() in n.lower() for k in train_patterns):
            p.requires_grad = True


    for layer in model.vit.encoder.layer[-num_layers_to_unfreeze:]:
        for param in layer.parameters():
            param.requires_grad = True

def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    w0,
    w1,
    num_epochs=50,
    patience=15,
    save_path="best_model.pt",
    use_amp=True,
    max_grad_norm=1.0,
    warmup_ratio=0.1
):
    model.to(device)

    set_trainable(model, num_layers_to_unfreeze=6)

    # Scheduler: cosine + warmup
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = int(total_steps * warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and device.type == "cuda"))

    class_weights = torch.tensor([w0, w1]).to(device)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    best_val_loss = float("inf")
    early_stopping_counter = 0

    train_loss_history, val_loss_history = [], []
    train_acc_history, val_acc_history = [], []
    lrs = []

    best_ckpt = None

    global_step = 0
    for epoch in range(num_epochs):
        # --------------------
        # TRAIN
        # --------------------
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                outputs = model(pixel_values=images, labels=labels)
                logits = outputs.logits
                loss = loss_fn(logits, labels)

            scaler.scale(loss).backward()

            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), max_grad_norm)

            scaler.step(optimizer)
            scaler.update()

            scheduler.step()
            global_step += 1

            lr = optimizer.param_groups[0]["lr"]
            lrs.append(lr)

            running_loss += loss.item() * labels.size(0)

            preds = outputs.logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        train_loss_history.append(avg_train_loss)
        train_acc_history.append(train_acc)

        # --------------------
        # VAL
        # --------------------
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                    outputs = model(pixel_values=images, labels=labels)
                    logits = outputs.logits
                    val_loss = loss_fn(logits, labels)

                val_running_loss += val_loss.item() * labels.size(0)
                preds = outputs.logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_running_loss / max(1, val_total)
        val_acc = val_correct / max(1, val_total)

        val_loss_history.append(avg_val_loss)
        val_acc_history.append(val_acc)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"train loss {avg_train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {avg_val_loss:.4f} acc {val_acc:.4f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )

        # --------------------
        # Early stopping + best checkpoint
        # --------------------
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
            print("  ✓ Saved best checkpoint")
        else:
            early_stopping_counter += 1
            print(f"  Early stopping counter: {early_stopping_counter}/{patience}")
            if early_stopping_counter >= patience:
                print("  Early stopping triggered.")
                break

    # reload best
    if best_ckpt is None:
        best_ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state"])

    return train_loss_history, val_loss_history, train_acc_history, val_acc_history, lrs



def _get_dataset_metadata(dataloader):
    dataset = dataloader.dataset

    if hasattr(dataset, "classes") and hasattr(dataset, "class_to_idx"):
        return list(dataset.classes), dict(dataset.class_to_idx)

    if hasattr(dataset, "dataset"):
        base_dataset = dataset.dataset
        if hasattr(base_dataset, "classes") and hasattr(base_dataset, "class_to_idx"):
            return list(base_dataset.classes), dict(base_dataset.class_to_idx)

    raise AttributeError(
        "Could not find dataset metadata ('classes', 'class_to_idx')."
    )


def _forward_model(model, inputs):
    """
    Supports both Hugging Face models and plain PyTorch models.
    """
    outputs = model(pixel_values=inputs)

    if hasattr(outputs, "logits"):
        return outputs.logits

    return outputs


def evaluate_model(
    model,
    dataloader,
    device,
    output_dir,
    positive_class_name="NOK",
    plot_curves=True,
    save_predictions=True,
    prefix="val",
):
    model.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names, class_to_idx = _get_dataset_metadata(dataloader)

    if positive_class_name not in class_to_idx:
        raise ValueError(
            f"positive_class_name='{positive_class_name}' not found. "
            f"Available classes: {list(class_to_idx.keys())}"
        )

    pos_idx = class_to_idx[positive_class_name]

    all_labels = []
    all_preds = []
    all_scores = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = _forward_model(model, inputs)

            if logits.ndim == 2 and logits.shape[1] >= 2:
                probs = torch.softmax(logits, dim=1)
                pos_scores = probs[:, pos_idx]
                preds = torch.argmax(logits, dim=1)
            else:
                raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_scores.extend(pos_scores.cpu().numpy())

    all_labels = np.asarray(all_labels)
    all_preds = np.asarray(all_preds)
    all_scores = np.asarray(all_scores)

    cm = confusion_matrix(
        all_labels,
        all_preds,
        labels=list(range(len(class_names)))
    )

    report_text = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0
    )

    accuracy = float((all_labels == all_preds).mean())

    metrics = {
        "positive_class_name": positive_class_name,
        "positive_class_index": int(pos_idx),
        "num_samples": int(len(all_labels)),
        "class_names": class_names,
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix - {prefix}")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Binary metrics wrt positive_class_name
    y_true = (all_labels == pos_idx).astype(int)

    if len(np.unique(y_true)) >= 2:
        roc_auc = float(roc_auc_score(y_true, all_scores))
        pr_auc = float(average_precision_score(y_true, all_scores))

        metrics["roc_auc"] = roc_auc
        metrics["pr_auc"] = pr_auc

        if plot_curves:
            fpr, tpr, _ = roc_curve(y_true, all_scores)
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
            ax.plot([0, 1], [0, 1], linestyle="--")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC Curve - {prefix}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / f"{prefix}_roc_curve.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

            precision, recall, _ = precision_recall_curve(y_true, all_scores)
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.plot(recall, precision, label=f"AP = {pr_auc:.4f}")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(f"PR Curve - {prefix}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / f"{prefix}_pr_curve.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
        metrics["warning"] = (
            f"ROC-AUC / PR-AUC not computable for positive class "
            f"'{positive_class_name}' because one class is missing."
        )

    # Save human-readable report
    with open(output_dir / f"{prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Classes: {class_names}\n")
        f.write(f"Class to idx: {class_to_idx}\n")
        f.write(f"Positive class: '{positive_class_name}' (index {pos_idx})\n")
        f.write(f"Num samples: {len(all_labels)}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n\n")

        f.write("Confusion Matrix:\n")
        f.write(np.array2string(cm))
        f.write("\n\n")

        f.write("Classification Report:\n")
        f.write(report_text)
        f.write("\n\n")

        if metrics["roc_auc"] is not None:
            f.write(f"ROC-AUC: {metrics['roc_auc']:.4f}\n")
            f.write(f"PR-AUC: {metrics['pr_auc']:.4f}\n")
        else:
            f.write(metrics["warning"] + "\n")

    # Save machine-readable metrics
    with open(output_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Optional predictions
    if save_predictions:
        with open(output_dir / f"{prefix}_predictions.csv", "w", encoding="utf-8") as f:
            f.write("true_label,pred_label,positive_score\n")
            for y, p, s in zip(all_labels, all_preds, all_scores):
                f.write(f"{y},{p},{s:.8f}\n")

    return metrics


def summarize_crossval_results(fold_metrics, output_dir, filename="crossval_summary.json"):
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
        "accuracy": collect("accuracy"),
        "roc_auc": collect("roc_auc"),
        "pr_auc": collect("pr_auc"),
    }

    # also summarize per-class precision/recall/f1 if present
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

    # also save a readable txt
    with open(output_dir / "crossval_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Number of folds: {summary['num_folds']}\n\n")

        for key in ["accuracy", "roc_auc", "pr_auc"]:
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



if __name__ == '__main__':
    import argparse
    from pathlib import Path
    import yaml
    from ds import get_crossval_folds
    from transformers import ViTForImageClassification, AutoImageProcessor
    import torch
    from types import SimpleNamespace
    import uuid
    import os

    def dict_to_ns(d):
        if isinstance(d, dict):
            return SimpleNamespace(**{k: dict_to_ns(v) for k, v in d.items()})
        return d

    parser = argparse.ArgumentParser(
                    prog='vit-dimac',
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
    folds, classes = get_crossval_folds(
        dataset_root=cfg.dataset.path,
        n_splits=cfg.dataset.n_splits,
        batch_size=cfg.dataset.batch_size
    )
    all_fold_metrics = []
    for fold in folds:
        fold = dict_to_ns(fold)

        num_labels = len(fold.class_weights)
        train_loader = fold.train_loader
        val_loader = fold.val_loader

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_name = cfg.model.name
        feature_extractor = AutoImageProcessor.from_pretrained(model_name)

        model = ViTForImageClassification.from_pretrained(
            model_name,
            num_labels=cfg.model.num_labels,
            ignore_mismatched_sizes=True,
            #output_attentions=True,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.training.lr))
        train_loss_history, val_loss_history, train_acc_history, val_acc_history, lrs = train_model(model, train_loader, val_loader,optimizer, device, fold.class_weights[0], fold.class_weights[1], num_epochs=cfg.training.epochs, save_path=f"{run_name}/best_model.pt", patience=cfg.training.patience)
        # TODO: save the per fold train validation loss and accuracy plot
        history = {
            'train_loss': train_loss_history,
            'val_loss': val_loss_history,
            'train_acc': train_acc_history,
            'val_acc_history': val_acc_history,
        }
        with open(f"{run_name}/fold_{fold.fold_id}_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        final_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            device=device,
            output_dir=run_name,
            positive_class_name="NOK",
            plot_curves=True,
            save_predictions=True,
            prefix=f"fold_{fold.fold_id}_best_val",
        )

        all_fold_metrics.append(final_metrics)

    summary = summarize_crossval_results(
        fold_metrics=all_fold_metrics,
        output_dir=run_name,
    )

    print("\n=== Cross-validation summary ===")
    if summary["accuracy"] is not None:
        print(
            f"Accuracy: {summary['accuracy']['mean']:.4f} ± "
            f"{summary['accuracy']['std']:.4f}"
        )
    if summary["roc_auc"] is not None:
        print(
            f"ROC-AUC: {summary['roc_auc']['mean']:.4f} ± "
            f"{summary['roc_auc']['std']:.4f}"
        )
    if summary["pr_auc"] is not None:
        print(
            f"PR-AUC: {summary['pr_auc']['mean']:.4f} ± "
            f"{summary['pr_auc']['std']:.4f}"
    )
