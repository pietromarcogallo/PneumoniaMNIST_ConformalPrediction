"""Export everything the notebooks need from a trained network.

    python scripts/export.py --weights results/resnet18_224.pt --out-dir results/rerun

Writes to --out-dir:
  logits.npz      logits and labels for train / val / test
  cam_stats.npz   entropy and top-10% mass of the Grad-CAM and EigenCAM maps (test set)
  figures/gradcam_examples.png

The default --out-dir keeps the published files in results/ untouched.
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
from pmnist_audit.cams import eigen_cam, grad_cam, heatmap_stats, upsample
from pmnist_audit.conformal import calibrate, lac_sets
from pmnist_audit.data import load_arrays, make_loader, make_transform
from pmnist_audit.model import load_model, pick_device, predict_logits
from pmnist_audit.stats import softmax


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--device", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--out-dir", default="results/rerun")
    args = p.parse_args()

    out = Path(args.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    model = load_model(args.weights, device)

    arrays, logits = {}, {}
    for split in ("train", "val", "test"):
        x, y = load_arrays(split, args.size, args.data_root, download=not args.no_download)
        arrays[split] = (x, y)
        z, yy = predict_logits(model, make_loader(x, y, args.size, 128), device)
        logits[f"z_{split}"], logits[f"y_{split}"] = z, yy
        print(f"{split:5s} n={len(y)} accuracy {(z.argmax(1) == yy).mean():.3f}")
    np.savez(out / "logits.npz", **logits)

    tf = make_transform(args.size)
    x_te, y_te = arrays["test"]
    p_te = softmax(logits["z_test"])
    pred = p_te.argmax(1)
    rows = []
    for i in range(len(y_te)):
        x = tf(x_te[i]).unsqueeze(0).to(device)
        rows.append(heatmap_stats(grad_cam(model, x, int(pred[i]))) + heatmap_stats(eigen_cam(model, x)))
        if (i + 1) % 100 == 0:
            print(f"  maps {i + 1}/{len(y_te)}")
    st = np.array(rows)
    np.savez(out / "cam_stats.npz", gradcam_entropy=st[:, 0], gradcam_top10=st[:, 1],
             eigencam_entropy=st[:, 2], eigencam_top10=st[:, 3])

    # three examples per outcome, with the decision rule of notebook 01
    q = calibrate(softmax(logits["z_val"]), logits["y_val"], args.alpha)
    decisive = lac_sets(p_te, q).sum(1) == 1
    wrong = pred != y_te
    groups = [("decided, correct", decisive & ~wrong), ("decided, wrong", decisive & wrong),
              ("abstained (empty set)", ~decisive)]
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 9.0))
    for r, (name, mask) in enumerate(groups):
        for c, i in enumerate(np.flatnonzero(mask)[:3]):
            ax = axes[r, c]
            cam = grad_cam(model, tf(x_te[i]).unsqueeze(0).to(device), int(pred[i]))
            ax.imshow(x_te[i], cmap="gray")
            ax.imshow(upsample(cam, x_te[i].shape), cmap="magma", alpha=0.45)
            ax.set_title(f"{name}\ntrue {CLASSES[y_te[i]]}, pred {CLASSES[pred[i]]} ({p_te[i].max():.2f})", fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle("Grad-CAM on test images, by conformal outcome", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures" / "gradcam_examples.png", dpi=100)
    print(f"written to {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(True)
    main()
