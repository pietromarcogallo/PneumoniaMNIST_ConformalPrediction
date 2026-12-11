"""The numbers quoted in the README, recomputed from the published outputs in results/.

If someone changes the code or the files in results/, these tests say which headline
number moved."""

import json
from pathlib import Path

import numpy as np
import pytest

from pmnist_audit.conformal import calibrate, lac_sets, set_summary
from pmnist_audit.stats import softmax

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def probs():
    d = np.load(RESULTS / "logits.npz")
    return softmax(d["z_val"]), d["y_val"], softmax(d["z_test"]), d["y_test"]


def test_accuracy(probs):
    p_val, y_val, p_test, y_test = probs
    assert (p_val.argmax(1) == y_val).mean() == pytest.approx(0.971, abs=5e-4)
    assert (p_test.argmax(1) == y_test).mean() == pytest.approx(0.849, abs=5e-4)


def test_conformal_headline(probs):
    p_val, y_val, p_test, y_test = probs
    marginal = set_summary(lac_sets(p_test, calibrate(p_val, y_val, 0.10)), y_test)
    by_class = set_summary(lac_sets(p_test, calibrate(p_val, y_val, 0.10, by_class=True)), y_test)
    assert marginal["coverage"] == pytest.approx(0.764, abs=5e-4)
    assert marginal["coverage_class_0"] == pytest.approx(0.462, abs=5e-4)
    assert by_class["coverage_class_0"] == pytest.approx(0.534, abs=5e-4)
    assert marginal["empty"] == pytest.approx(0.154, abs=5e-4) and marginal["full"] == 0.0


def test_summary_files_agree_with_a_recomputation(probs):
    p_val, y_val, p_test, y_test = probs
    summary = json.loads((RESULTS / "conformal_results.json").read_text())
    s = set_summary(lac_sets(p_test, calibrate(p_val, y_val, 0.10)), y_test)
    for key in ("coverage", "coverage_class_0", "coverage_class_1", "empty"):
        assert summary["test"]["marginal"][key] == pytest.approx(s[key], abs=1e-12)
    assert summary["gradcam"]["r_confidence"] == pytest.approx(0.735, abs=5e-4)
    assert summary["gradcam"]["r_predicted_logit"] == pytest.approx(0.817, abs=5e-4)

    mia = json.loads((RESULTS / "mia_results.json").read_text())
    assert mia["attacks"]["val"]["loss"]["auc"] == pytest.approx(0.593, abs=5e-4)
    assert mia["attacks"]["test"]["loss"]["auc"] == pytest.approx(0.661, abs=5e-4)
    assert mia["attacks"]["test"]["loss_per_class"]["normal"]["auc"] == pytest.approx(0.850, abs=5e-4)


def test_eigencam_and_backdoor_headline():
    summary = json.loads((RESULTS / "conformal_results.json").read_text())
    assert summary["gradcam"]["eigencam"]["r_confidence"] == pytest.approx(-0.027, abs=5e-4)
    assert summary["gradcam"]["eigencam"]["partial_r_correct_given_confidence"] == pytest.approx(0.143, abs=5e-4)

    b = np.load(RESULTS / "backdoor_outputs.npz")
    assert (b["backdoor_test_trig"].argmax(1) == 0).mean() == 1.0          # attack success rate
    q = calibrate(b["backdoor_val"], b["y_val"], 0.10)
    trig = set_summary(lac_sets(b["backdoor_test_trig"], q), b["y_test_trig"])
    assert trig["coverage"] == 0.0 and trig["singleton"] == 1.0

