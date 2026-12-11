"""End-to-end run of the three scripts on a tiny fake MedMNIST file (CPU, a few seconds).
It checks that the code paths work and that the outputs have the shapes the notebooks
expect, not that the numbers mean anything."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("medmnist")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fake_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("medmnist")
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in (("train", 60), ("val", 24), ("test", 30)):
        y = rng.integers(0, 2, (n, 1)).astype(np.uint8)
        y[:2, 0] = [0, 1]
        x = rng.integers(0, 256, (n, 64, 64), dtype=np.uint8)
        arrays[f"{split}_images"], arrays[f"{split}_labels"] = x, y
    np.savez(root / "pneumoniamnist_64.npz", **arrays)
    return root


def run(script, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / script), "--size", "64", "--device", "cpu", "--no-download", *args]
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True)


def test_train_export_backdoor(fake_data, tmp_path):
    w = tmp_path / "m.pt"
    run("train.py", "--epochs", "1", "--data-root", str(fake_data), "--out", str(w))
    run("export.py", "--weights", str(w), "--data-root", str(fake_data), "--out-dir", str(tmp_path / "e"))
    run("backdoor.py", "--epochs", "1", "--strip-n", "4", "--data-root", str(fake_data), "--out-dir", str(tmp_path / "b"))

    logits = np.load(tmp_path / "e" / "logits.npz")
    assert logits["z_test"].shape == (30, 2) and logits["y_val"].shape == (24,)
    cams = np.load(tmp_path / "e" / "cam_stats.npz")
    assert set(cams.files) == {"gradcam_entropy", "gradcam_top10", "eigencam_entropy", "eigencam_top10"}
    bd = np.load(tmp_path / "b" / "backdoor_outputs.npz")
    assert bd["backdoor_test_trig"].shape[1] == 2 and bd["clean_strip_trig"].shape == (4,)
    assert (tmp_path / "e" / "figures" / "gradcam_examples.png").exists()
