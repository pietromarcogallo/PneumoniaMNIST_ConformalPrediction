"""Membership inference with global-threshold attacks (Yeom et al., 2018).

Members are training images; non-members are images the network never trained on.
Two scores: log p(true label) (the loss attack, needs the label) and the top-1
confidence (no label needed). Higher score = "more likely a member".
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def log_p_true(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """log p(true label) at temperature T."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    labels = np.asarray(labels).astype(int)
    return logp[np.arange(len(labels)), labels]


def stratified_members(y_members: np.ndarray, y_nonmembers: np.ndarray, rng) -> np.ndarray:
    """Indices of members drawn so that each class has as many members as non-members.

    Train and test do not have the same class balance in PneumoniaMNIST; without this
    the attack would partly guess the class instead of the membership.
    """
    idx = []
    for c in np.unique(y_nonmembers):
        pool = np.flatnonzero(y_members == c)
        n_c = int((y_nonmembers == c).sum())
        if len(pool) < n_c:
            raise ValueError(f"class {c}: {len(pool)} members available < {n_c} non-members")
        idx.append(rng.choice(pool, size=n_c, replace=False))
    return np.concatenate(idx)


def auc(s_members: np.ndarray, s_nonmembers: np.ndarray) -> float:
    y = np.r_[np.ones(len(s_members)), np.zeros(len(s_nonmembers))]
    return float(roc_auc_score(y, np.r_[s_members, s_nonmembers]))


def tpr_at_fpr(s_members: np.ndarray, s_nonmembers: np.ndarray, fpr_target: float) -> float:
    """Largest true-positive rate reachable with a false-positive rate <= fpr_target."""
    y = np.r_[np.ones(len(s_members)), np.zeros(len(s_nonmembers))]
    fpr, tpr, _ = roc_curve(y, np.r_[s_members, s_nonmembers])
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def bootstrap_auc_ci(s_members, s_nonmembers, n_boot: int, rng, level: float = 0.95):
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = auc(rng.choice(s_members, size=len(s_members)),
                      rng.choice(s_nonmembers, size=len(s_nonmembers)))
    lo, hi = np.percentile(vals, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def attack_report(s_members, s_nonmembers, fpr_targets=(0.01, 0.05), n_boot: int = 1000, rng=None) -> dict:
    """AUC with a bootstrap 95% interval and TPR at fixed low FPRs.

    With n non-members the smallest measurable FPR is 1/n: a TPR at an FPR below that is
    not measurable and is not reported.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    rep = {
        "auc": auc(s_members, s_nonmembers),
        "auc_ci95": bootstrap_auc_ci(s_members, s_nonmembers, n_boot, rng),
        "n_members": int(len(s_members)),
        "n_nonmembers": int(len(s_nonmembers)),
        "min_measurable_fpr": 1.0 / len(s_nonmembers),
    }
    for f in fpr_targets:
        if f >= rep["min_measurable_fpr"]:
            rep[f"tpr_at_fpr_{f:g}"] = tpr_at_fpr(s_members, s_nonmembers, f)
    return rep


def fit_temperature(logits: np.ndarray, labels: np.ndarray, grid=None) -> float:
    """Temperature minimising the negative log-likelihood (grid search)."""
    grid = np.logspace(-1, 1.3, 461) if grid is None else grid
    nll = [-log_p_true(logits, labels, t).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])
