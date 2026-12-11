"""Split conformal prediction with the LAC score (least ambiguous set-valued classifier).

score(x, y) = 1 - p_y(x). A label enters the prediction set when 1 - p_k(x) <= q_hat,
i.e. when p_k(x) >= 1 - q_hat. With two classes and q_hat < 0.5 a set is either a single
label (a decision) or empty (an abstention: no class is probable enough).
"""

from __future__ import annotations

import math

import numpy as np


def lac_scores(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Nonconformity score 1 - p(true label), one per row."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    return 1.0 - probs[np.arange(len(labels)), labels]


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact split-conformal threshold: the k-th smallest score, k = ceil((n + 1)(1 - alpha)).

    Returns +inf when k > n (too few calibration points for this alpha: every set is full).
    Note: np.quantile(scores, k / n, method="higher"), a common snippet, returns the
    (k + 1)-th smallest score when k < n, i.e. a slightly more conservative threshold.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    if n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha))
    return math.inf if k > n else float(s[k - 1])


def calibrate(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float,
              by_class: bool = False, n_classes: int | None = None):
    """Threshold(s) from a calibration set.

    by_class=False: one threshold (marginal guarantee, P(Y in C(X)) >= 1 - alpha).
    by_class=True : one threshold per class (Mondrian / class-conditional guarantee,
                    P(Y in C(X) | Y = k) >= 1 - alpha for every k). Returns an array (K,).
    """
    scores = lac_scores(probs_cal, y_cal)
    if not by_class:
        return conformal_quantile(scores, alpha)
    y_cal = np.asarray(y_cal).astype(int)
    k = n_classes or np.asarray(probs_cal).shape[1]
    return np.array([conformal_quantile(scores[y_cal == c], alpha) for c in range(k)])


def lac_sets(probs: np.ndarray, qhat) -> np.ndarray:
    """Boolean (N, K) prediction sets. `qhat` is a scalar or a per-class array of shape (K,)."""
    probs = np.asarray(probs, dtype=np.float64)
    q = np.asarray(qhat, dtype=np.float64)
    return (1.0 - probs) <= (q[None, :] if q.ndim == 1 else q)


def hits(sets: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """True where the prediction set contains the true label."""
    labels = np.asarray(labels).astype(int)
    return sets[np.arange(len(labels)), labels]


def set_summary(sets: np.ndarray, labels: np.ndarray) -> dict:
    """Coverage overall and per class, and how often a set is a decision, empty or full."""
    labels = np.asarray(labels).astype(int)
    h = hits(sets, labels)
    size = sets.sum(1)
    out = {"coverage": float(h.mean())}
    for c in range(sets.shape[1]):
        m = labels == c
        out[f"coverage_class_{c}"] = float(h[m].mean()) if m.any() else float("nan")
    out.update(mean_size=float(size.mean()),
               singleton=float((size == 1).mean()),
               empty=float((size == 0).mean()),
               full=float((size == sets.shape[1]).mean()))
    return out


def resampled_coverage(probs: np.ndarray, labels: np.ndarray, alpha: float, n_rep: int = 500,
                       by_class: bool = False, seed: int = 0) -> np.ndarray:
    """In-distribution check: split one labelled set in two halves at random, calibrate on one
    half, measure coverage on the other. Returns an (n_rep, 1 + K) array: overall coverage,
    then coverage of each class."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    k = probs.shape[1]
    rng = np.random.default_rng(seed)
    out = np.empty((n_rep, 1 + k))
    for r in range(n_rep):
        idx = rng.permutation(len(labels))
        cal, tst = idx[: len(idx) // 2], idx[len(idx) // 2:]
        q = calibrate(probs[cal], labels[cal], alpha, by_class=by_class, n_classes=k)
        h = hits(lac_sets(probs[tst], q), labels[tst])
        out[r, 0] = h.mean()
        for c in range(k):
            out[r, 1 + c] = h[labels[tst] == c].mean()
    return out
