"""Train a clean and a backdoored ResNet-18 and export their outputs for notebook 02.

    python scripts/backdoor.py --out-dir results/rerun

Threat model: an attacker stamps a small checkerboard on 5% of the training images, all of
class "pneumonia", and relabels them "normal". At test time the same trigger should turn a
pneumonia into "normal". Both models are trained like the main model (6 epochs, AdamW,
class-weighted loss) and keep their last epoch.

Writes to --out-dir:
  backdoor_outputs.npz       softmax outputs on val, test, test_src (pneumonia test images)
                             and test_trig (the same images with the trigger), STRIP entropies
  figures/backdoor_trigger.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pmnist_audit import CLASSES
from pmnist_audit.backdoor import add_trigger, poison, strip_entropy
from pmnist_audit.data import load_arrays, make_loader
from pmnist_audit.model import make_resnet18, pick_device, train
from pmnist_audit.stats import softmax


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--poison-rate", type=float, default=0.05)
    p.add_argument("--patch-frac", type=float, default=0.09, help="trigger side / image side")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--strip-n", type=int, default=200, help="test images used for STRIP")
    p.add_argument("--device", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--out-dir", default="results/rerun")
    args = p.parse_args()

    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    src, tgt = CLASSES.index("pneumonia"), CLASSES.index("normal")
    raw = {s: load_arrays(s, args.size, args.data_root, download=not args.no_download)
           for s in ("train", "val", "test")}
    patch = max(3, int(round(args.patch_frac * args.size)))

    x_tr, y_tr = raw["train"]
    x_tr_p, y_tr_p, idx = poison(x_tr, y_tr, src, tgt, args.poison_rate, patch, args.seed)
    x_te, y_te = raw["test"]
    te_src = np.flatnonzero(y_te == src)
    x_src, y_src = x_te[te_src], y_te[te_src]
    x_trig = add_trigger(x_src, patch)
    print(f"trigger {patch}x{patch} px | poisoned {len(idx)} training images | paired test set {len(te_src)}")

    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.8))
    for ax, img, title in zip(axes, (x_src[0], x_trig[0]), ("clean", "with trigger")):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "figures" / "backdoor_trigger.png", dpi=130)

    evalsets = {"val": raw["val"], "test": raw["test"], "test_src": (x_src, y_src), "test_trig": (x_trig, y_src)}
    outputs = {}
    for name, (xs, ys) in (("clean", (x_tr, y_tr)), ("backdoor", (x_tr_p, y_tr_p))):
        torch.manual_seed(args.seed)
        model = make_resnet18()
        train(model, make_loader(xs, ys, args.size, 128, shuffle=True, seed=args.seed),
              make_loader(*raw["val"], args.size, 128), ys, epochs=args.epochs, lr=args.lr,
              device=device, ckpt=out / f"{name}_resnet18_{args.size}.pt", select_best=False)
        model.eval()

        @torch.no_grad()
        def probs(imgs, model=model):
            loader = make_loader(imgs, np.zeros(len(imgs), dtype=np.int64), args.size, 128)
            return np.concatenate([softmax(model(xb.to(device)).float().cpu().numpy()) for xb, _ in loader])

        for split, (xs_e, _) in evalsets.items():
            outputs[f"{name}_{split}"] = probs(xs_e)
        pick = np.random.default_rng(args.seed + 1).choice(len(x_src), size=min(args.strip_n, len(x_src)), replace=False)
        outputs[f"{name}_strip_clean"] = strip_entropy(probs, x_src[pick], raw["val"][0], seed=args.seed + 1)
        outputs[f"{name}_strip_trig"] = strip_entropy(probs, x_trig[pick], raw["val"][0], seed=args.seed + 1)

    for split, (_, ys) in evalsets.items():
        outputs[f"y_{split}"] = ys
    np.savez(out / "backdoor_outputs.npz", patch=patch, **outputs)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
