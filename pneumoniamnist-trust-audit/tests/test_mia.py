import numpy as np

from pmnist_audit.mia import attack_report, auc, fit_temperature, log_p_true, stratified_members, tpr_at_fpr


def test_identical_distributions_give_chance_auc():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=4000), rng.normal(size=4000)
    assert abs(auc(a, b) - 0.5) < 0.03


def test_tpr_at_fpr_on_separable_scores():
    members, nonmembers = np.arange(10, 20.0), np.arange(0, 10.0)
    assert tpr_at_fpr(members, nonmembers, 0.0) == 1.0


def test_stratified_members_match_class_counts():
    rng = np.random.default_rng(1)
    y_mem, y_non = rng.integers(0, 2, 500), np.r_[np.zeros(30), np.ones(70)].astype(int)
    idx = stratified_members(y_mem, y_non, rng)
    assert np.bincount(y_mem[idx]).tolist() == [30, 70]


def test_global_temperature_cannot_change_a_binary_loss_attack():
    """log p(true) is increasing in the margin z_true - z_other for every T > 0,
    so the ranking of scores, hence the AUC, does not depend on T."""
    rng = np.random.default_rng(2)
    z_mem, z_non = rng.normal(1, 2, (300, 2)), rng.normal(0, 2, (300, 2))
    y_mem, y_non = rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    aucs = [auc(log_p_true(z_mem, y_mem, t), log_p_true(z_non, y_non, t)) for t in (0.5, 1.0, 3.0)]
    assert max(aucs) - min(aucs) < 1e-12


def test_fit_temperature_recovers_a_known_temperature():
    rng = np.random.default_rng(3)
    z = rng.normal(0, 3, (20000, 2))
    p = np.exp(z / 2.0) / np.exp(z / 2.0).sum(1, keepdims=True)
    y = (rng.random(20000) < p[:, 1]).astype(int)
    assert abs(fit_temperature(z, y) - 2.0) < 0.15


def test_report_skips_unmeasurable_fpr():
    rep = attack_report(np.arange(50.0), np.arange(50.0), fpr_targets=(0.01, 0.05), n_boot=20)
    assert "tpr_at_fpr_0.01" not in rep and "tpr_at_fpr_0.05" in rep   # 1/50 = 0.02 > 0.01
