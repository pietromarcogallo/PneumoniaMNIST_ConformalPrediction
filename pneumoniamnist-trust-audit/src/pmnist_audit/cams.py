"""Class activation maps and the statistics used to describe them.

For a ResNet with global average pooling and a single linear head, Grad-CAM reduces to
CAM: the gradient of logit k with respect to the layer4 activation A_c is w_kc / (h*w) at
every position, so the Grad-CAM map is ReLU(sum_c w_kc A_c) up to a positive factor. The
spatial mean of sum_c w_kc A_c is the logit minus its bias. `cam_from_head` computes that
form directly; tests/test_cams.py checks that the two agree.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import forward_split


def _normalise(cam: torch.Tensor) -> np.ndarray:
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().float().cpu().numpy()


def grad_cam(model, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Grad-CAM on layer4 for one image x of shape (1, 3, H, W); returns an (h, w) map in [0, 1]."""
    model.eval()
    model.zero_grad(set_to_none=True)
    a, out = forward_split(model, x)
    g = torch.autograd.grad(out[0, class_idx], a)[0][0]   # (C, h, w)
    w = g.mean(dim=(1, 2), keepdim=True)
    return _normalise(F.relu((w * a[0]).sum(0)))


@torch.no_grad()
def cam_from_head(model, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Classic CAM: ReLU(sum_c w_kc A_c) with w the weights of the linear head."""
    model.eval()
    a, _ = forward_split(model, x)
    w = model.fc.weight[class_idx][:, None, None]
    return _normalise(F.relu((w * a[0]).sum(0)))


@torch.no_grad()
def eigen_cam(model, x: torch.Tensor) -> np.ndarray:
    """EigenCAM: first principal component of the layer4 activations. Uses neither the
    gradients nor the predicted class, so it does not see the classification head."""
    model.eval()
    a, _ = forward_split(model, x)
    A = a[0].float().cpu()                     # (C, h, w); SVD on CPU
    c, h, w = A.shape
    M = A.reshape(c, h * w).T                  # (hw, C)
    M = M - M.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(M, full_matrices=False)
    proj = (M @ vh[0]).reshape(h, w)           # the sign of a principal component is arbitrary
    return _normalise(proj.abs())


def heatmap_stats(cam: np.ndarray) -> tuple[float, float]:
    """(normalised entropy, mass of the top 10% cells) of a non-negative map.

    Entropy is 1 for a uniform map (fully diffuse) and lower for a concentrated one."""
    p = cam.ravel() / (cam.sum() + 1e-12)
    entropy = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    top = max(1, cam.size // 10)
    top10 = float(np.sort(cam.ravel())[-top:].sum() / (cam.sum() + 1e-12))
    return entropy, top10


def upsample(cam: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    t = torch.as_tensor(cam, dtype=torch.float32)[None, None]
    return F.interpolate(t, size=shape, mode="bilinear", align_corners=False)[0, 0].numpy()
