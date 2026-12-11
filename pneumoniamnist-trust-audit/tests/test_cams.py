import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pmnist_audit.cams import cam_from_head, eigen_cam, grad_cam, heatmap_stats  # noqa: E402
from pmnist_audit.model import forward_split, make_resnet18  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = make_resnet18().eval()
    with torch.no_grad():                       # a non-trivial head
        m.fc.weight.normal_(0, 0.5)
    return m


def test_gradcam_equals_cam_for_a_global_average_pooling_head(model):
    x = torch.randn(1, 3, 96, 96)
    for k in (0, 1):
        np.testing.assert_allclose(grad_cam(model, x, k), cam_from_head(model, x, k), atol=1e-5)


def test_spatial_mean_of_the_class_map_is_the_logit_minus_bias(model):
    x = torch.randn(1, 3, 96, 96)
    with torch.no_grad():
        a, logits = forward_split(model, x)
        for k in (0, 1):
            m = (model.fc.weight[k][:, None, None] * a[0]).sum(0).mean()
            assert torch.isclose(m + model.fc.bias[k], logits[0, k], atol=1e-4)


def test_heatmap_stats_bounds():
    assert heatmap_stats(np.ones((7, 7)))[0] == pytest.approx(1.0, abs=1e-6)   # uniform = diffuse
    peaked = np.zeros((7, 7))
    peaked[3, 3] = 1.0
    ent, top10 = heatmap_stats(peaked)
    assert ent < 0.01 and top10 == pytest.approx(1.0)


def test_eigencam_shape_and_range(model):
    cam = eigen_cam(model, torch.randn(1, 3, 96, 96))
    assert cam.shape == (3, 3) and cam.min() >= 0 and cam.max() <= 1 + 1e-6
