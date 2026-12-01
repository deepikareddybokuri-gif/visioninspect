"""
train.py - train the CNN and evaluate it on a held-out test set.

Run:  python -m src.train            (add --epochs 25 for longer training)

Steps
1. Load real images from data/images/ if present, otherwise generate synthetic ones
2. Split 70% train / 15% validation / 15% test (stratified by class)
3. Train with Adam + data augmentation (random flips and 90-degree rotations)
4. Keep the weights with the best validation accuracy (simple early stopping)
5. Report test accuracy, per-class precision/recall and the confusion matrix
6. Save models/defect_cnn.pt and reports/metrics.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import CLASSES, generate_dataset, load_folder
from src.model import DefectCNN, count_parameters

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "defect_cnn.pt"
REPORTS = ROOT / "reports"


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, H, W) floats -> (N, 1, H, W) tensor, each image standardised on its own.
    Per-image normalisation removes differences in lighting and metal brightness,
    so the network focuses on local anomalies instead of overall grey level."""
    x = torch.from_numpy(images).float().unsqueeze(1)
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True)
    return (x - mean) / (std + 1e-6)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random flips and 90-degree rotations: a defect is a defect in any orientation."""
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=[3])
    if torch.rand(1) < 0.5:
        x = torch.flip(x, dims=[2])
    return torch.rot90(x, k=int(torch.randint(0, 4, (1,))), dims=[2, 3])


def split(images, labels, seed=42):
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        images, labels, test_size=0.3, stratify=labels, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


@torch.no_grad()
def predict_all(model, images: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    x = to_tensor(images)
    return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]).argmax(1).numpy()


def train(images=None, labels=None, classes=CLASSES, epochs: int = 15, batch_size: int = 64,
          lr: float = 3e-3, save: bool = True, seed: int = 0, verbose: bool = True) -> dict:
    torch.manual_seed(seed)
    if images is None:
        real = load_folder()
        if real is not None:
            images, labels, classes = real
            print(f"Using {len(images)} real images from data/images/")
        else:
            images, labels = generate_dataset(n_per_class=600, seed=seed)
            print(f"Using {len(images)} synthetic images ({len(classes)} classes)")

    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = split(images, labels)
    loader = DataLoader(TensorDataset(to_tensor(X_tr), torch.from_numpy(y_tr).long()),
                        batch_size=batch_size, shuffle=True)

    model = DefectCNN(num_classes=len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_acc, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(augment(xb)), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
        scheduler.step()
        val_acc = float((predict_all(model, X_val) == y_val).mean())
        history.append({"epoch": epoch, "loss": round(total / len(X_tr), 4), "val_acc": round(val_acc, 4)})
        if verbose:
            print(f"epoch {epoch:2d}  loss {history[-1]['loss']:.4f}  val_acc {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    pred = predict_all(model, X_te)
    report = classification_report(y_te, pred, target_names=classes, output_dict=True, zero_division=0)
    metrics = {
        "test_accuracy": round(float((pred == y_te).mean()), 4),
        "best_val_accuracy": round(best_acc, 4),
        "per_class": {c: {k: round(report[c][k], 3) for k in ("precision", "recall", "f1-score")}
                      for c in classes},
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        "classes": list(classes),
        "parameters": count_parameters(model),
        "images": {"train": len(X_tr), "val": len(X_val), "test": len(X_te)},
        "history": history,
    }
    if verbose:
        print(f"\nTest accuracy: {metrics['test_accuracy']:.3f}")
        print(classification_report(y_te, pred, target_names=classes, zero_division=0))

    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        REPORTS.mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "classes": list(classes)}, MODEL_PATH)
        (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    train(epochs=args.epochs)
