"""Train the ResNet-18 of the main experiment.

    python scripts/train.py --out results/resnet18_224.pt

The published weights were trained once on Apple MPS with these settings. Retraining
(above all on another device) gives a different network and slightly different numbers;
the notebooks use the outputs of the published network, saved in results/.
"""

from __future__ import annotations

import argparse

import torch

from pmnist_audit.data import load_arrays, make_loader
from pmnist_audit.model import make_resnet18, pick_device, train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=224, help="MedMNIST image size (28, 64, 128, 224)")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
    p.add_argument("--data-root", default=None, help="folder of the MedMNIST files (default: $PMNIST_DATA or ~/.medmnist)")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading missing data")
    p.add_argument("--out", default="results/resnet18_224.pt")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    x_tr, y_tr = load_arrays("train", args.size, args.data_root, download=not args.no_download)
    x_va, y_va = load_arrays("val", args.size, args.data_root, download=not args.no_download)
    print(f"device {device} | train {len(y_tr)} | val {len(y_va)} | size {args.size}")

    train_ld = make_loader(x_tr, y_tr, args.size, args.batch_size, shuffle=True, seed=args.seed)
    val_ld = make_loader(x_va, y_va, args.size, args.batch_size)
    train(make_resnet18(), train_ld, val_ld, y_tr, epochs=args.epochs, lr=args.lr,
          device=device, ckpt=args.out, select_best=True)
    print(f"weights saved to {args.out}")


if __name__ == "__main__":
    main()
