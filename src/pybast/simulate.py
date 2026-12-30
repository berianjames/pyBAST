"""Simulated exposures, for testing whether the errors are honest."""

from __future__ import annotations

import numpy as np

from . import kernels
from .tie import _basis


def exposure(n, hyper, rng, size=(800.0, 600.0), centroid=(0.003, 0.03), reference=0.001, plate=None, distortion=None):
    """One exposure of ``n`` stars: returns (xy, u, S, truth, bad).

    ``truth`` is the noise-free offset at each star. Plate terms are drawn from the prior where it is finite, the linear ones together if it
    is a covariance, and otherwise from ``plate`` (an sd per degree, arcsec). ``distortion`` replaces the Gaussian-process draw with a
    function of position, to test the tie when its assumed kernel is wrong.
    """
    xy = (rng.random((n, 2)) - 0.5) * np.asarray(size)
    sd = 10 ** rng.uniform(np.log10(centroid[0]), np.log10(centroid[1]), n)
    S = (sd**2 + reference**2)[:, None, None] * np.eye(2)
    B, psd = _basis(xy, np.zeros(2), hyper)
    k = 0
    for deg in range(hyper.order + 1):
        for _ in range(deg + 1):
            if np.isinf(psd[k]):
                psd[k] = (plate or (0.2, 0.05, 0.02, 0.01))[deg]
            k += 1
    z = rng.normal(size=(B.shape[1], 2))
    beta = z * psd[:, None]
    if hyper.plate_cov is not None and hyper.order > 0:  # in the order of tie._prior: x to east, x to north, y to east, y to north
        beta[1:3] = (np.linalg.cholesky(np.asarray(hyper.plate_cov, float)) @ z[1:3].ravel()).reshape(2, 2)
    truth = B @ beta
    if distortion is None:
        f = np.exp(hyper.amp_spread * rng.normal())
        K = kernels.cov(xy, xy, hyper, f)
        w, v = np.linalg.eigh(0.5 * (K + K.T))
        truth = truth + (v @ (np.sqrt(np.clip(w, 0, None)) * rng.normal(size=2 * n))).reshape(n, 2)
    else:
        truth = truth + distortion(xy, rng)
    noise = np.einsum("nij,nj->ni", np.linalg.cholesky(S * hyper.err_scale**2 + np.diag(np.square(hyper.jitter))), rng.normal(size=(n, 2)))
    bad = rng.random(n) < hyper.p_out
    return xy, truth + noise + bad[:, None] * hyper.sig_out * rng.normal(size=(n, 2)), S, truth, bad


def turbulence(amp, rng, outer=1500.0, inner=60.0, stretch=2.0, modes=300):
    """A curl-free displacement field from a random phase screen with a von Karman-like spectrum, as a function of position.

    This is deliberately not one of the tie's kernels: gradient of a sum of plane waves with a power-law spectrum between the
    outer and inner scales (arcsec), stretched along a random wind direction.
    """
    k = 2 * np.pi / 10 ** rng.uniform(np.log10(inner), np.log10(outer * 3), modes)
    th = rng.uniform(0, 2 * np.pi, modes)
    kv = np.c_[k * np.cos(th), k * np.sin(th)]
    wind = rng.uniform(0, np.pi)
    c, s = np.cos(wind), np.sin(wind)
    kv = kv @ np.array([[c, -s], [s, c]]).T
    kv[:, 0] /= stretch
    kv = kv @ np.array([[c, -s], [s, c]])
    kk = np.hypot(*kv.T)
    power = (kk**2 + (2 * np.pi / outer) ** 2) ** (-11 / 6) * kk**2 * k**2  # phase power x k^2 for the gradient x log-k sampling
    a = np.sqrt(power / power.sum()) * amp * np.sqrt(2) * np.sqrt(2)
    phase = rng.uniform(0, 2 * np.pi, modes)
    unit = kv / kk[:, None]
    return lambda xy, _rng=None: (a * np.cos(xy @ kv.T + phase)) @ unit
