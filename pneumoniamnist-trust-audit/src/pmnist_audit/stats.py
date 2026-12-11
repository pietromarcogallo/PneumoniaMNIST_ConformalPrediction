"""Small statistics helpers shared by the notebooks."""

from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, pearsonr


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float64."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def proportion_ci(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) confidence interval for a proportion."""
    ci = binomtest(int(successes), int(n)).proportion_ci(confidence_level=level, method="exact")
    return float(ci.low), float(ci.high)


def partial_corr(a: np.ndarray, b: np.ndarray, control: np.ndarray):
    """Pearson correlation between a and b after removing a linear fit on `control` from both."""
    a, b, control = (np.asarray(v, dtype=np.float64) for v in (a, b, control))
    ra = a - np.polyval(np.polyfit(control, a, 1), control)
    rb = b - np.polyval(np.polyfit(control, b, 1), control)
    return pearsonr(ra, rb)


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error of the top-1 confidence (equal-width bins)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = pred == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)
