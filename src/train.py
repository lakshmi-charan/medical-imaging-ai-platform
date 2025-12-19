from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple
import argparse

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from tqdm import tqdm

from src.data import DataConfig, make_loaders
from src.models import build_resnet50


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()


@torch.no_grad()
def eval_one_epoch(model: nn.Module, loader, device: str) -> Dict[str, float]:
    model.eval()
    all_probs = []
    all_y = []
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = criterion(logits, y)

        probs = torch.softmax(logits, dim=1)  # [B, C]
        all_probs.append(probs.detach().cpu())
        all_y.append(y.detach().cpu())

        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, y)
        n_batches += 1

    y_true = torch.cat(all_y).numpy()
    prob_mat = torch.cat(all_probs).numpy()  # shape: [N, C]
    y_pred = prob_mat.argmax(axis=1)

    num_classes = prob_mat.shape[1]

    # F1: binary vs multiclass
    if num_classes == 2:
        f1 = f1_score(y_true, y_pred)
        # AUC for binary
        try:
            auc = roc_auc_score(y_true, prob_mat[:, 1])
        except Exception:
            auc = float("nan")
    else:
        f1 = f1_score(y_true, y_pred, average="macro")
        # Multiclass AUC (one-vs-rest), may fail if a class missing in val
        try:
            auc = roc_auc_score(y_true, prob_mat, multi_class="ovr")
        except Exception:
            auc = float("nan")

    cm = confusion_matrix(y_true, y_pred)

    out = {
        "loss": total_loss / max(n_batches, 1),
        "acc": total_acc / max(n_batches, 1),
        "f1": float(f1),
        "auc": float(auc),
    }

    # store confusion matrix as flattened fields (works for any #classes, but can get big)
    # we'll store only for up to 4 classes to keep logs readable
    if num_classes <= 4:
        for i in range(num_classes):
            for j in range(num_classes):
                out[f"cm{i}{j}"] = int(cm[i, j])

    return out


def train_one_epoch(model: nn.Module, loader, optimizer, device: str) -> Tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, y)
        n_batches += 1

    return total_loss / max(n_batches, 1), total_acc / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="xray_pneumonia",
                        choices=["xray_pneumonia", "mri_brain_tumor"])
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    cfg = DataConfig(
        task=args.task,
        xray_dir=r"data\raw\chest_xray",
        mri_train_dir=r"data\raw\Training",
        mri_test_dir=r"data\raw\Testing",
        mri_val_split=0.15,
        image_size=224,
        batch_size=32,
        num_workers=2,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path("artifacts").mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, meta = make_loaders(cfg)
    num_classes = int(meta["num_classes"])

    model = build_resnet50(num_classes=num_classes, pretrained=True).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    best_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics = eval_one_epoch(model, val_loader, device)

        row = {
            "task": args.task,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(json.dumps(row, indent=2))

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            ckpt_path = Path("artifacts") / f"best_model_{args.task}.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "meta": meta,
                    "config": asdict(cfg),
                },
                ckpt_path,
            )
            print(f"✅ Saved best model to {ckpt_path} (val_f1={best_f1:.4f})")

    ckpt = torch.load(Path("artifacts") / f"best_model_{args.task}.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = eval_one_epoch(model, test_loader, device)
    print("TEST METRICS:", json.dumps(test_metrics, indent=2))

    with open(Path("artifacts") / f"history_{args.task}.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
