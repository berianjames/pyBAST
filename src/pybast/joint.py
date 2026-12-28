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
from scipy.linalg import cho_solve, solve_triangular

from . import kernels
from .geometry import MJD_J2016, motion_design
from .tie import _I2, _as_cov, _basis

DIFFUSE = np.array([300.0, 300.0, 5.0, 30.0, 30.0])  # mas, mas, mas, mas/yr, mas/yr


@dataclass
class Exposure:
    """Stars of one exposure: ``star`` indexes the patch's star list; ``y`` is measured minus nominal position (arcsec).

    ``extra`` holds per-star covariates (color, magnitude) with their own marginalised terms in each exposure. Exposures with the same ``group`` (a season, say) share an unknown offset for each star; see Joint's ``group_sd``.
    """

    star: np.ndarray
    p: np.ndarray
    y: np.ndarray
    S: np.ndarray
    mjd: float
    hyper: object
    center: np.ndarray | None = None
    amp: float = 1.0
    group: int | None = None
    extra: np.ndarray | None = None


def _reduce(e, A):
    """Eliminate one exposure's plate terms and distortion: its information matrix and vector on the stars it contains."""
    n, h = len(e.star), e.hyper
    V = kernels.cov(e.p, e.p, h, e.amp)
    N = _as_cov(e.S, n) * h.err_scale**2 + np.diag(np.square(h.jitter))
    i = np.arange(n)
    for a in (0, 1):
        for b in (0, 1):
            V[2 * i + a, 2 * i + b] += N[:, a, b]
    B, sd = _basis(e.p, e.p.mean(0) if e.center is None else e.center, h, e.extra)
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
    group_sd    standard deviation (mas) of the offset each star may have in each group of exposures: errors that do not average
                down within a season, such as detector effects under a fixed pointing. One number, or one per star; 0 for none.
    """

    def __init__(self, ra, dec, exposures, prior_mean, prior_cov, mjd0=MJD_J2016, threads=8, group_sd=0.0):
        self.ra, self.dec, self.mjd0 = np.asarray(ra, float), np.asarray(dec, float), mjd0
        self.exposures = exposures
        s = len(self.ra)
        self.n = s
        group_sd = np.broadcast_to(np.asarray(group_sd, float), (s,))
        g = (1 + max((e.group for e in exposures if e.group is not None), default=-1)) if (group_sd > 0).any() else 0
        q = self.q = 5 + 2 * g
        P = np.zeros((s, q, q))
        P[:, :5, :5] = np.linalg.inv(np.asarray(prior_cov, float))
        P[:, range(5, q), range(5, q)] = np.maximum(group_sd, 1e-4)[:, None] ** -2.0
        big = np.zeros((s, q, s, q))
        big[np.arange(s), :, np.arange(s), :] = P
        rhs = np.einsum("sij,sj->si", P[:, :5, :5], np.asarray(prior_mean, float))
        rhs = np.concatenate([rhs, np.zeros((s, q - 5))], 1)
        for i, e in enumerate(exposures):
            if len(np.unique(e.star)) != len(e.star):
                raise ValueError(f"exposure {i} lists a star more than once; keep one detection per star")
        self.A = [motion_design(self.ra[e.star], self.dec[e.star], np.full(len(e.star), e.mjd), mjd0) for e in exposures]
        big, rhs = big.reshape(q * s, q * s), rhs.ravel()
        self._cols = []
        for i, e in enumerate(exposures):  # columns of each exposure's unknowns: the five parameters, and the star's offset in its group
            c = np.arange(5)
            if g and e.group is not None:
                self.A[i] = np.concatenate([self.A[i], np.tile(_I2, (len(e.star), 1, 1))], -1)
                c = np.r_[c, 5 + 2 * e.group, 6 + 2 * e.group]
            self._cols.append((e.star[:, None] * q + c).ravel())
        with ThreadPoolExecutor(threads) as ex:
            for c, (M, v) in zip(self._cols, ex.map(_reduce, exposures, self.A), strict=True):
                big[np.ix_(c, c)] += M.reshape(len(c), len(c))
                rhs[c] += v.ravel()
        # numpy's Cholesky, not scipy's cho_factor: with Accelerate on macOS 27, scipy 1.18 rejects valid matrices of 2050 to 3750 rows
        self._c = np.linalg.cholesky(big), True
        par = cho_solve(self._c, rhs, check_finite=False)
        if np.abs(big @ par - rhs).max() > 1e-6 * max(np.abs(rhs).max(), 1e-30):
            raise np.linalg.LinAlgError("the joint system was not solved accurately; check for stars with no prior and few exposures")
        self._all = par
        self.par = par.reshape(s, q)[:, :5]

    def covariance(self):
        """(S, 5, 5) posterior covariance of each star."""
        s, q = self.n, self.q
        Li = solve_triangular(self._c[0], np.eye(q * s), lower=True, check_finite=False).reshape(q * s, s, q)[:, :, :5]
        return np.einsum("ksi,ksj->sij", Li, Li)

    def residuals(self, k):
        """Measured minus fitted star positions in exposure k (arcsec): plate terms plus distortion plus noise."""
        e = self.exposures[k]
        return np.asarray(e.y) - np.einsum("nij,nj->ni", self.A[k], self._all[self._cols[k]].reshape(len(e.star), -1)) / 1e3
