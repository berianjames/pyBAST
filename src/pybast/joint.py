"""One solution for every star and every exposure of a patch of sky.

Unknowns: five astrometric parameters per star (Gaia prior or a diffuse one), and per exposure its plate terms and its distortion
field. Given the hyperparameters everything is linear and Gaussian, so the exposures can be integrated out one at a time, leaving
one dense system for the stars. Stars that Gaia does not know then help to map the distortion as soon as enough epochs pin down
their own motion. Exact for a patch of a few thousand stars; tile larger fields.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from . import kernels
from .geometry import MJD_J2016, motion_design
from .tie import _I2, _as_cov, _basis

DIFFUSE = np.array([300.0, 300.0, 5.0, 30.0, 30.0])  # mas, mas, mas, mas/yr, mas/yr


@dataclass
class Exposure:
    """Stars of one exposure: ``star`` indexes the patch's star list; ``y`` is measured minus nominal position (arcsec)."""

    star: np.ndarray
    p: np.ndarray
    y: np.ndarray
    S: np.ndarray
    mjd: float
    hyper: object
    center: np.ndarray | None = None
    amp: float = 1.0


def _reduce(e, A):
    """Eliminate one exposure's plate terms and distortion: its information matrix and vector on the stars it contains."""
    n, h = len(e.star), e.hyper
    V = kernels.cov(e.p, e.p, h, e.amp)
    N = _as_cov(e.S, n) * h.err_scale**2 + np.diag(np.square(h.jitter))
    i = np.arange(n)
    for a in (0, 1):
        for b in (0, 1):
            V[2 * i + a, 2 * i + b] += N[:, a, b]
    B, sd = _basis(e.p, e.p.mean(0) if e.center is None else e.center, h)
    H, sd = np.kron(B, _I2), np.repeat(sd, 2)
    L = np.linalg.cholesky(V)
    Hw = solve_triangular(L, H, lower=True, check_finite=False)
    P0 = np.where(np.isinf(sd), 0.0, 1.0 / np.where(np.isinf(sd), 1.0, sd) ** 2)
    R = np.linalg.cholesky(Hw.T @ Hw + np.diag(P0))
    Vi = cho_solve((L, True), np.eye(2 * n), check_finite=False)
    W = solve_triangular(R, (Vi @ H).T, lower=True, check_finite=False)
    Q = (Vi - W.T @ W) * 1e-6  # per mas^2, since the star parameters are in mas
    Qy = Q @ (np.asarray(e.y).ravel() * 1e3)
    AQ = np.einsum("nai,namb->nimb", A, Q.reshape(n, 2, n, 2))
    M = np.einsum("nimb,mbj->nimj", AQ, A)
    return M, np.einsum("nai,na->ni", A, Qy.reshape(n, 2))


class Joint:
    """Joint solution of a patch.

    ra, dec     nominal star positions (deg); the solution is an offset from them
    exposures   list of Exposure
    prior_mean  (S, 5) and prior_cov (S, 5, 5), mas and mas/yr about the nominal positions
    """

    def __init__(self, ra, dec, exposures, prior_mean, prior_cov, mjd0=MJD_J2016, threads=8):
        self.ra, self.dec, self.mjd0 = np.asarray(ra, float), np.asarray(dec, float), mjd0
        self.exposures = exposures
        s = len(self.ra)
        self.n = s
        P = np.linalg.inv(np.asarray(prior_cov, float))
        big = np.zeros((s, 5, s, 5))
        big[np.arange(s), :, np.arange(s), :] = P
        rhs = np.einsum("sij,sj->si", P, np.asarray(prior_mean, float))
        self.A = [motion_design(self.ra[e.star], self.dec[e.star], np.full(len(e.star), e.mjd), mjd0) for e in exposures]
        with ThreadPoolExecutor(threads) as ex:
            for e, (M, v) in zip(exposures, ex.map(_reduce, exposures, self.A), strict=True):
                ix = e.star
                big[ix[:, None], :, ix[None, :], :] += M.transpose(0, 2, 1, 3)
                rhs[ix] += v
        self._c = cho_factor(big.reshape(5 * s, 5 * s), lower=True, overwrite_a=True, check_finite=False)
        self.par = cho_solve(self._c, rhs.ravel(), check_finite=False).reshape(s, 5)

    def covariance(self):
        """(S, 5, 5) posterior covariance of each star."""
        s = self.n
        Li = solve_triangular(self._c[0], np.eye(5 * s), lower=True, check_finite=False)
        Li = Li.reshape(5 * s, s, 5)
        return np.einsum("ksi,ksj->sij", Li, Li)

    def residuals(self, k):
        """Measured minus fitted star positions in exposure k (arcsec): plate terms plus distortion plus noise."""
        e = self.exposures[k]
        return np.asarray(e.y) - np.einsum("nij,nj->ni", self.A[k], self.par[e.star]) / 1e3
