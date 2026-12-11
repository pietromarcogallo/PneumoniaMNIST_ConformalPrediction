import numpy as np

from pmnist_audit.backdoor import add_trigger, poison


def test_trigger_is_a_checkerboard_one_pixel_from_the_corner():
    imgs = np.full((2, 20, 20), 128, dtype=np.uint8)
    out = add_trigger(imgs, patch=4)
    corner = out[0, 15:19, 15:19]
    assert corner[0, 0] == 255 and corner[0, 1] == 0 and corner[1, 0] == 0
    assert (out[:, 19, :] == 128).all() and (out[:, :, 19] == 128).all()   # 1 px margin untouched
    assert (imgs == 128).all()                                             # input not modified


def test_poison_relabels_only_source_images():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (200, 16, 16), dtype=np.uint8)
    y = np.r_[np.zeros(50), np.ones(150)].astype(np.int64)
    xp, yp, idx = poison(x, y, source=1, target=0, rate=0.05, patch=3, seed=0)
    assert len(idx) == 10 and (y[idx] == 1).all() and (yp[idx] == 0).all()
    untouched = np.setdiff1d(np.arange(200), idx)
    assert (xp[untouched] == x[untouched]).all() and (yp[untouched] == y[untouched]).all()
