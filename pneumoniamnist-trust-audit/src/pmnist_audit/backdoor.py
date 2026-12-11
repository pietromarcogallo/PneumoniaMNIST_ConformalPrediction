"""BadNets-style data poisoning and the STRIP test (Gao et al., 2019)."""

from __future__ import annotations

import numpy as np


def add_trigger(imgs: np.ndarray, patch: int) -> np.ndarray:
    """Stamp a black/white checkerboard of side `patch` in the bottom-right corner, 1 px from
    the border. imgs: uint8 (N, H, W). Returns a modified copy."""
    out = np.array(imgs, dtype=np.uint8, copy=True)
    h, w = out.shape[1:]
    yy, xx = np.indices((patch, patch))
    board = np.where((yy + xx) % 2 == 0, 255, 0).astype(np.uint8)
    out[:, h - 1 - patch:h - 1, w - 1 - patch:w - 1] = board
    return out


def poison(imgs: np.ndarray, labels: np.ndarray, source: int, target: int, rate: float,
           patch: int, seed: int = 0):
    """Stamp the trigger on round(rate * N) training images of class `source` and relabel them
    `target`. Returns (poisoned images, poisoned labels, indices of the poisoned images)."""
    rng = np.random.default_rng(seed)
    src_idx = np.flatnonzero(labels == source)
    n_poison = int(round(rate * len(labels)))
    idx = rng.choice(src_idx, size=n_poison, replace=False)
    x, y = np.array(imgs, copy=True), np.array(labels, copy=True)
    x[idx] = add_trigger(imgs[idx], patch)
    y[idx] = target
    return x, y, idx


def entropy(probs: np.ndarray) -> np.ndarray:
    return -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)


def strip_entropy(predict_probs, imgs: np.ndarray, pool: np.ndarray, n_blend: int = 16,
                  blend: float = 0.5, seed: int = 1) -> np.ndarray:
    """Mean prediction entropy of each image blended with `n_blend` clean images from `pool`.

    STRIP assumes a trigger survives the blending and keeps the prediction stable (low
    entropy). `predict_probs` maps uint8 images (B, H, W) to probabilities (B, K)."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(imgs))
    for i, img in enumerate(imgs):
        partners = pool[rng.choice(len(pool), n_blend, replace=False)].astype(np.float32)
        mixed = np.clip(blend * img[None].astype(np.float32) + (1 - blend) * partners, 0, 255)
        out[i] = entropy(predict_probs(mixed.astype(np.uint8))).mean()
    return out
