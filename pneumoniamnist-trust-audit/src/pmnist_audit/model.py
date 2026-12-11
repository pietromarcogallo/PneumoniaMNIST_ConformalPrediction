"""ResNet-18 classifier: construction, training with best-epoch selection, inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_resnet18(num_classes: int = 2) -> nn.Module:
    """torchvision ResNet-18 with random initial weights (no pretraining) and a new head."""
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model(path: str | Path, device: str | torch.device = "cpu", num_classes: int = 2) -> nn.Module:
    model = make_resnet18(num_classes)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def class_weights(labels: np.ndarray, num_classes: int = 2) -> torch.Tensor:
    """Inverse-frequency weights: the training set is 74% pneumonia, and a model that always
    predicts the majority class would look fine on accuracy and be useless."""
    counts = np.bincount(np.asarray(labels).astype(int), minlength=num_classes)
    return torch.tensor(counts.sum() / (num_classes * counts), dtype=torch.float32)


@torch.no_grad()
def accuracy(model: nn.Module, loader, device) -> float:
    model.eval()
    correct = n = 0
    for xb, yb in loader:
        correct += (model(xb.to(device)).argmax(1).cpu() == yb).sum().item()
        n += len(yb)
    return correct / max(n, 1)


def train(model: nn.Module, train_loader, val_loader, train_labels: np.ndarray, *, epochs: int,
          lr: float, device, ckpt: str | Path, select_best: bool = True, log=print) -> float:
    """AdamW + class-weighted cross-entropy (weights from `train_labels`).

    select_best=True keeps the epoch with the best validation accuracy (restored at the end);
    select_best=False keeps the last epoch. The checkpoint is written to `ckpt`. Returns the
    validation accuracy of the kept epoch.

    Note: in the main experiment the validation split is also the conformal calibration set,
    so it is used twice (epoch selection, then calibration). See the README."""
    model.to(device)
    crit = nn.CrossEntropyLoss(weight=class_weights(train_labels).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best = -1.0
    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        acc = accuracy(model, val_loader, device)
        log(f"epoch {ep + 1}/{epochs}  train loss {total / len(train_labels):.4f}  val acc {acc:.3f}")
        if select_best and acc > best:
            best = acc
            torch.save(model.state_dict(), ckpt)
    if select_best:
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        log(f"restored the best epoch: val acc {best:.3f}")
        return best
    torch.save(model.state_dict(), ckpt)
    return acc


@torch.no_grad()
def predict_logits(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    zs, ys = [], []
    for xb, yb in loader:
        zs.append(model(xb.to(device)).float().cpu().numpy())
        ys.append(np.asarray(yb))
    return np.concatenate(zs).astype(np.float32), np.concatenate(ys).astype(np.int64)


def forward_split(model: nn.Module, x: torch.Tensor):
    """ResNet forward pass that also returns the last convolutional activations (layer4)."""
    m = model
    h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    h = m.layer3(m.layer2(m.layer1(h)))
    a = m.layer4(h)
    logits = m.fc(torch.flatten(m.avgpool(a), 1))
    return a, logits
