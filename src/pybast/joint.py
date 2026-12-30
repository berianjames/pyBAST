"""One solution for every star and every exposure of a patch of sky.

Unknowns: five astrometric parameters per star (Gaia prior or a diffuse one), and per exposure its plate terms and its distortion
field. Given the hyperparameters everything is linear and Gaussian, so the exposures can be integrated out one at a time, leaving
one dense system for the stars. Stars that Gaia does not know then help to map the distortion as soon as enough epochs pin down
their own motion. Exact for a patch of a few thousand stars; tile larger fields.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import cho_solve, solve_triangular

from . import kernels
from .geometry import MJD_J2016, motion_design
from .tie import _I2, _as_cov, _basis, _prior

DIFFUSE = np.array([300.0, 300.0, 5.0, 30.0, 30.0])  # mas, mas, mas, mas/yr, mas/yr


@dataclass
class Exposure:
    """Stars of one exposure: ``star`` indexes the patch's star list; ``y`` is measured minus nominal position (arcsec).

    ``extra`` holds per-star covariates (color, magnitude) with their own marginalised terms in each exposure. Exposures with the same ``group`` (a season, say) share an unknown offset for each star; see Joint's ``group_sd``.
    ``common`` (N, 2, p) holds the derivatives (mas per unit) of the positions with respect to p terms that all exposures have in common, such as a shift
    with brightness that grows with hour angle. They are learned in the same fit, from all stars.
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
    common: np.ndarray | None = None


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
    H = np.kron(B, _I2)
    L = np.linalg.cholesky(V)
    Hw = solve_triangular(L, H, lower=True, check_finite=False)
    R = np.linalg.cholesky(Hw.T @ Hw + _prior(sd, h)[0])
    Vi = cho_solve((L, True), np.eye(2 * n), check_finite=False)
    W = solve_triangular(R, (Vi @ H).T, lower=True, check_finite=False)
    Q = (Vi - W.T @ W) * 1e-6  # per mas^2, since the star parameters are in mas
    Qy = Q @ (np.asarray(e.y).ravel() * 1e3)
    AQ = np.einsum("nai,namb->nimb", A, Q.reshape(n, 2, n, 2))
    M = np.einsum("nimb,mbj->nimj", AQ, A)
    v = np.einsum("nai,na->ni", A, Qy.reshape(n, 2))
    if e.common is None:
        return M, v, None
    T = np.asarray(e.common, float).reshape(2 * n, -1)
    QT = Q @ T
    return M, v, (np.einsum("nai,nap->nip", A, QT.reshape(n, 2, -1)), T.T @ QT, T.T @ Qy)


def _in_turn(pool, f, jobs, ahead):
    """Like ``pool.map``, but with no more than ``ahead`` results in memory: that of one exposure of 500 stars takes 50 MB, and a stack has hundreds."""
    waiting = deque()
    for job in jobs:
        waiting.append(pool.submit(f, *job))
        if len(waiting) >= ahead:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


@dataclass
class Equations:
    """What a set of exposures says about its stars, before any prior on them: information matrix and vector in mas and mas/yr.

    Each star has q unknowns: its five parameters, then its offset in each group of exposures, whose prior is already in. The p terms that all exposures
    have in common come after all stars. ``A`` and ``cols`` are, for each exposure, the derivatives of its positions and the unknowns they belong to."""

    info: np.ndarray
    rhs: np.ndarray
    n: int
    q: int
    A: list
    cols: list
    p: int = 0

    def _split(self):
        i = np.arange(self.n)[:, None] * self.q
        return (i + np.arange(5)).ravel(), np.r_[(i + np.arange(5, self.q)).ravel(), self.q * self.n + np.arange(self.p)].astype(int)

    def reduced(self):
        """The same information with the stars' offsets in the groups and the common terms integrated out, so that five unknowns per star are left. This is
        smaller, and gives the same answer, when many priors are tried on the same exposures; the residuals of an exposure can no longer be had from it."""
        a, b = self._split()
        if len(b) == 0:
            return self
        C = np.linalg.cholesky(self.info[np.ix_(b, b)])
        W = solve_triangular(C, self.info[np.ix_(b, a)], lower=True, check_finite=False)
        w = solve_triangular(C, self.rhs[b], lower=True, check_finite=False)
        return Equations(self.info[np.ix_(a, a)] - W.T @ W, self.rhs[a] - W.T @ w, self.n, 5, None, None)

    def common_terms(self, prior_mean, prior_cov):
        """The terms that all exposures have in common, and their covariance, given a prior for every star as for :class:`Joint`."""
        a, b = self._split()
        P = np.linalg.inv(np.asarray(prior_cov, float))
        L, h, i = self.info.copy(), self.rhs.copy(), a.reshape(self.n, 5)
        L[i[:, :, None], i[:, None, :]] += P
        h[i] += np.einsum("sij,sj->si", P, np.asarray(prior_mean, float))
        o, c = np.r_[a, b[: len(b) - self.p]], b[len(b) - self.p :]
        C = np.linalg.cholesky(L[np.ix_(o, o)])
        W, w = (solve_triangular(C, x, lower=True, check_finite=False) for x in (L[np.ix_(o, c)], h[o]))
        V = np.linalg.inv(L[np.ix_(c, c)] - W.T @ W)
        return V @ (h[c] - W.T @ w), V


def normal_equations(ra, dec, exposures, mjd0=MJD_J2016, threads=8, group_sd=0.0, common_sd=100.0):
    """Plate terms and distortion of every exposure integrated out. Arguments as for :class:`Joint`; ``common_sd`` is a wide prior on the common terms."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    s = len(ra)
    group_sd = np.broadcast_to(np.asarray(group_sd, float), (s,))
    g = (1 + max((e.group for e in exposures if e.group is not None), default=-1)) if (group_sd > 0).any() else 0
    q, p = 5 + 2 * g, max((np.shape(e.common)[-1] for e in exposures if e.common is not None), default=0)
    for i, e in enumerate(exposures):
        if len(np.unique(e.star)) != len(e.star):
            raise ValueError(f"exposure {i} lists a star more than once; keep one detection per star")
    info, rhs, cols, last = np.zeros((q * s + p, q * s + p)), np.zeros(q * s + p), [], q * s + np.arange(p)
    if g:
        i = (np.arange(s)[:, None] * q + np.arange(5, q)).ravel()
        info[i, i] = np.repeat(np.maximum(group_sd, 1e-4) ** -2.0, q - 5)
    info[last, last] = common_sd**-2.0
    A = [motion_design(ra[e.star], dec[e.star], np.full(len(e.star), e.mjd), mjd0) for e in exposures]
    for i, e in enumerate(exposures):  # columns of each exposure's unknowns: the five parameters, and the star's offset in its group
        c = np.arange(5)
        if g and e.group is not None:
            A[i] = np.concatenate([A[i], np.tile(_I2, (len(e.star), 1, 1))], -1)
            c = np.r_[c, 5 + 2 * e.group, 6 + 2 * e.group]
        cols.append((e.star[:, None] * q + c).ravel())
    with ThreadPoolExecutor(threads) as ex:
        for c, (M, v, common) in zip(cols, _in_turn(ex, _reduce, zip(exposures, A, strict=True), threads + 2), strict=True):
            info[np.ix_(c, c)] += M.reshape(len(c), len(c))
            rhs[c] += v.ravel()
            if common is not None:
                X, Y, y = common
                info[np.ix_(c, last)] += X.reshape(len(c), p)
                info[np.ix_(last, c)] += X.reshape(len(c), p).T
                info[np.ix_(last, last)] += Y
                rhs[last] += y
    return Equations(info, rhs, s, q, A, cols, p)


class Joint:
    """Joint solution of a patch.

    ra, dec     nominal star positions (deg); the solution is an offset from them
    exposures   list of Exposure
    prior_mean  (S, 5) and prior_cov (S, 5, 5), mas and mas/yr about the nominal positions
    group_sd    standard deviation (mas) of the offset each star may have in each group of exposures: errors that do not average
                down within a season, such as detector effects under a fixed pointing. One number, or one per star; 0 for none.

    ``par`` (S, 5) holds the solution and ``common`` the terms that all exposures have in common, if there are any.
    """

    def __init__(self, ra, dec, exposures, prior_mean, prior_cov, mjd0=MJD_J2016, threads=8, group_sd=0.0):
        self.ra, self.dec, self.mjd0, self.exposures = np.asarray(ra, float), np.asarray(dec, float), mjd0, exposures
        self._solve(normal_equations(ra, dec, exposures, mjd0, threads, group_sd), prior_mean, prior_cov)

    @classmethod
    def from_equations(cls, equations, prior_mean, prior_cov):
        """Another prior for the same exposures, at the cost of one more factorisation. ``equations`` is left as it was."""
        self = cls.__new__(cls)
        self.exposures = None
        self._solve(replace(equations, info=equations.info.copy(), rhs=equations.rhs.copy()), prior_mean, prior_cov)
        return self

    def _solve(self, eq, prior_mean, prior_cov):
        s, q = self.n, self.q = eq.n, eq.q
        self.A, self._cols = eq.A, eq.cols
        P, i = np.linalg.inv(np.asarray(prior_cov, float)), np.arange(s)[:, None] * q + np.arange(5)
        big, rhs = eq.info, eq.rhs
        big[i[:, :, None], i[:, None, :]] += P
        rhs[i] += np.einsum("sij,sj->si", P, np.asarray(prior_mean, float))
        # numpy's Cholesky, not scipy's cho_factor: with Accelerate on macOS 27, scipy 1.18 rejects valid matrices of 2050 to 3750 rows
        self._c = np.linalg.cholesky(big), True
        par = cho_solve(self._c, rhs, check_finite=False)
        if np.abs(big @ par - rhs).max() > 1e-6 * max(np.abs(rhs).max(), 1e-30):
            raise np.linalg.LinAlgError("the joint system was not solved accurately; check for stars with no prior and few exposures")
        self._all, self.common = par, par[q * s :]
        self.par = par[: q * s].reshape(s, q)[:, :5]

    def covariance(self):
        """(S, 5, 5) posterior covariance of each star."""
        s, q = self.n, self.q
        Li = solve_triangular(self._c[0], np.eye(len(self._all), q * s), lower=True, check_finite=False).reshape(-1, s, q)[:, :, :5]
        return np.einsum("ksi,ksj->sij", Li, Li)

    def residuals(self, k):
        """Measured minus fitted star positions in exposure k (arcsec): plate terms plus distortion plus noise. The common terms are part of the fit."""
        if self.exposures is None:
            raise ValueError("a solution from equations does not have the exposures, and so no residuals")
        e = self.exposures[k]
        fit = np.einsum("nij,nj->ni", self.A[k], self._all[self._cols[k]].reshape(len(e.star), -1))
        if e.common is not None:
            fit = fit + np.asarray(e.common, float) @ self.common
        return np.asarray(e.y) - fit / 1e3
