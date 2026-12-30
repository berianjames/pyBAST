from dataclasses import replace

import numpy as np
import pytest

from pybast import Hyper, kernels


@pytest.mark.parametrize("family", kernels.FAMILIES)
@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_positive_definite_symmetric_and_consistent_at_zero(family, angle):
    h = Hyper(amp=(0.03, 0.02), scale=(200.0, 90.0), rho=0.5, angle=angle, family=family)
    if family == "curlfree":
        h = replace(h, amp=kernels.gradient_amp(h.amp, h.scale))
    x = np.random.default_rng(0).uniform(-300, 300, (40, 2))
    K = kernels.cov(x, x, h)
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-12
    assert np.allclose(K[:2, :2], kernels.variance(h), atol=1e-14)
    assert np.allclose(kernels.cov(x[:3], x, h), K[:6])


@pytest.mark.parametrize("scale", [(150.0, 150.0), (150.0, 90.0), (90.0, 220.0)])
@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_curlfree_field_has_no_curl(scale, angle):
    """The covariance of the curl, by finite differences of the kernel, vanishes; the divergence's does not."""
    h = Hyper(amp=kernels.gradient_amp((0.02, 0.02), scale), scale=scale, angle=angle, family="curlfree")
    e = 1.0
    pts = np.array([[e, 0], [-e, 0], [0, e], [0, -e]], float) + [40.0, 25.0]
    K = kernels.cov(pts, pts, h)
    curl = np.zeros(8)
    curl[[1, 3]] = [1, -1]
    curl[[4, 6]] = [-1, 1]
    div = np.zeros(8)
    div[[0, 2]] = [1, -1]
    div[[5, 7]] = [1, -1]
    assert curl @ K @ curl < 1e-3 * (div @ K @ div)


def test_amplitudes_that_no_potential_has_are_refused():
    """Along each axis a gradient is the stronger the shorter its scale. With any other two amplitudes the field would have a curl."""
    h, x = Hyper(amp=(0.02, 0.02), scale=(300.0, 150.0), family="curlfree"), np.zeros((1, 2))
    with pytest.raises(ValueError, match="gradient"):
        kernels.cov(x, x, h)
    a = kernels.gradient_amp(h.amp, h.scale)
    assert np.isclose(a[0] * 300, a[1] * 150) and np.isclose(a[0] * a[1], 0.02**2)
    assert kernels.cov(x, x, replace(h, amp=a)).shape == (2, 2)
