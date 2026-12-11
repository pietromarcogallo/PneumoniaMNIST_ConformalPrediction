import math

import numpy as np
import pytest

from pmnist_audit.conformal import (calibrate, conformal_quantile, hits, lac_scores, lac_sets,
                                    resampled_coverage, set_summary)


def test_quantile_is_the_kth_order_statistic():
    s = np.random.default_rng(0).permutation(np.arange(1, 101)).astype(float)
    k = math.ceil(101 * 0.9)                      # 91
    assert conformal_quantile(s, 0.10) == 91.0
    # the common np.quantile(..., k/n, method="higher") snippet lands one rank higher
    assert np.quantile(s, k / 100, method="higher") == 92.0


def test_quantile_is_infinite_when_calibration_set_is_too_small():
    assert conformal_quantile(np.arange(5.0), 0.10) == math.inf   # k = 6 > n = 5
    assert lac_sets(np.array([[0.5, 0.5]]), math.inf).all()


def test_lac_sets_with_scalar_and_per_class_thresholds():
    p = np.array([[0.97, 0.03], [0.60, 0.40], [0.10, 0.90]])
    assert lac_sets(p, 0.05).tolist() == [[True, False], [False, False], [False, False]]
    assert lac_sets(p, np.array([0.05, 0.15])).tolist() == [[True, False], [False, False], [False, True]]


def _synthetic(n, rng, k=3):
    """Exchangeable data from a fixed, imperfect classifier."""
    logits = rng.normal(size=(n, k)) * 2.0
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in p])
    return p, y


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_marginal_coverage_on_exchangeable_data(alpha):
    rng = np.random.default_rng(1)
    n_cal, covs = 200, []
    for _ in range(300):
        p, y = _synthetic(n_cal + 200, rng)
        q = calibrate(p[:n_cal], y[:n_cal], alpha)
        covs.append(hits(lac_sets(p[n_cal:], q), y[n_cal:]).mean())
    mean = float(np.mean(covs))
    # E[coverage] is in [1 - alpha, 1 - alpha + 1/(n+1)]; allow Monte Carlo error
    assert 1 - alpha - 0.01 <= mean <= 1 - alpha + 1 / (n_cal + 1) + 0.01


def test_class_conditional_coverage_on_exchangeable_data():
    rng = np.random.default_rng(2)
    alpha, per_class = 0.1, []
    for _ in range(200):
        p, y = _synthetic(900, rng)
        q = calibrate(p[:600], y[:600], alpha, by_class=True)
        s = set_summary(lac_sets(p[600:], q), y[600:])
        per_class.append([s[f"coverage_class_{c}"] for c in range(3)])
    assert (np.mean(per_class, axis=0) >= 1 - alpha - 0.015).all()


def test_scores_and_summary():
    p = np.array([[0.9, 0.1], [0.2, 0.8]])
    np.testing.assert_allclose(lac_scores(p, [0, 0]), [0.1, 0.8])
    s = set_summary(lac_sets(p, 0.15), np.array([0, 1]))
    assert s["coverage"] == 0.5 and s["singleton"] == 0.5 and s["empty"] == 0.5


def test_resampled_coverage_shape_and_level():
    rng = np.random.default_rng(3)
    p, y = _synthetic(600, rng, k=2)
    out = resampled_coverage(p, y, 0.1, n_rep=50)
    assert out.shape == (50, 3)
    assert abs(out[:, 0].mean() - 0.9) < 0.03
