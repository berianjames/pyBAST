"""Covariance of the correlated distortion, a two-component vector field on the tangent plane."""

from __future__ import annotations

import numpy as np

FAMILIES = ("matern32", "matern52", "exp", "se", "curlfree")


def _radial(z2, family):
    if family == "se":
        return np.exp(-0.5 * z2)
    z = np.sqrt(z2)
    if family == "exp":
        return np.exp(-z)
    if family == "matern32":
        z = np.sqrt(3.0) * z
        return (1.0 + z) * np.exp(-z)
    if family == "matern52":
        z = np.sqrt(5.0) * z
        return (1.0 + z + z * z / 3.0) * np.exp(-z)
    raise ValueError(f"unknown kernel family {family!r}; choose from {FAMILIES}")


def gradient_amp(amp, scale):
    """The two amplitudes that a ``curlfree`` field with these scales can have, with the same geometric mean as ``amp``: along each axis the gradient of
    a potential is the stronger the shorter its scale, so that amp[0] * scale[0] = amp[1] * scale[1]."""
    a, r = np.sqrt(amp[0] * amp[1]), np.sqrt(scale[0] / scale[1])
    return float(a / r), float(a * r)


def cov(a, b, hyper, amp=1.0):
    """(2N, 2M) covariance between the field at points ``a`` (N, 2) and ``b`` (M, 2), components interleaved.

    ``hyper.scale`` are the two length scales (arcsec) along axes rotated by ``hyper.angle`` (radians) from xi.
    ``amp`` multiplies the amplitudes. The ``curlfree`` family is minus the Hessian of a Matern-5/2 potential,
    as expected when the displacement is the gradient of a phase screen. It needs amplitudes that belong together, see
    :func:`gradient_amp`; with any others the field would have a curl.
    """
    if hyper.family == "curlfree" and not np.isclose(hyper.amp[0] * hyper.scale[0], hyper.amp[1] * hyper.scale[1], rtol=1e-6, atol=0):
        raise ValueError("a curlfree field is the gradient of a potential, for which amp[0] * scale[0] = amp[1] * scale[1]; see pybast.kernels.gradient_amp")
    d = a[:, None, :] - b[None, :, :]
    if hyper.angle:
        c, s = np.cos(hyper.angle), np.sin(hyper.angle)
        d = d @ np.array([[c, -s], [s, c]])
    d = d / np.asarray(hyper.scale)
    z2 = d[..., 0] ** 2 + d[..., 1] ** 2
    a1, a2 = hyper.amp[0] * amp, hyper.amp[1] * amp
    n, m = z2.shape
    K = np.empty((n, 2, m, 2))
    if hyper.family == "curlfree":
        z = np.sqrt(5.0 * z2)
        e = np.exp(-z)
        # K_ij = a_i a_j e^-z [(1 + z) I - 5 d d^T]_ij with a_i in proportion to 1 / scale_i, written so that it is finite at d = 0
        K[:, 0, :, 0] = a1 * a1 * e * (1 + z - 5 * d[..., 0] ** 2)
        K[:, 1, :, 1] = a2 * a2 * e * (1 + z - 5 * d[..., 1] ** 2)
        K[:, 0, :, 1] = K[:, 1, :, 0] = -a1 * a2 * e * 5 * d[..., 0] * d[..., 1]
        if hyper.angle:
            R = np.array([[c, -s], [s, c]])
            K = np.einsum("ip,npmq,jq->nimj", R, K, R)
        return K.reshape(2 * n, 2 * m)
    k = _radial(z2, hyper.family)
    r = hyper.rho * a1 * a2
    K[:, 0, :, 0], K[:, 1, :, 1] = a1 * a1 * k, a2 * a2 * k
    K[:, 0, :, 1] = K[:, 1, :, 0] = r * k
    return K.reshape(2 * n, 2 * m)


def variance(hyper, amp=1.0):
    """2x2 covariance of the field at a single point."""
    a = np.asarray(hyper.amp) * amp
    r = 0.0 if hyper.family == "curlfree" else hyper.rho
    C = np.array([[a[0] ** 2, r * a[0] * a[1]], [r * a[0] * a[1], a[1] ** 2]])
    if hyper.family == "curlfree" and hyper.angle:
        c, s = np.cos(hyper.angle), np.sin(hyper.angle)
        R = np.array([[c, -s], [s, c]])
        C = R @ C @ R.T
    return C
