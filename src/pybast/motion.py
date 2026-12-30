"""Position, parallax and proper motion of a source from positions tied at several epochs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import MJD_J2016, motion_design

NAMES = ("east", "north", "parallax", "pm_east", "pm_north")


@dataclass
class Motion:
    """Offsets at the reference epoch (mas), parallax (mas) and proper motion (mas/yr), with their covariance.

    offsets, offsets_cov   the shared offset of each group of epochs (G, 2) in mas and its covariance (2G, 2G), when groups were given
    """

    par: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    residuals: np.ndarray
    offsets: np.ndarray | None = None
    offsets_cov: np.ndarray | None = None

    @property
    def err(self):
        return np.sqrt(np.diag(self.cov))

    def __str__(self):
        return ", ".join(f"{n} {v:.2f}±{e:.2f}" for n, v, e in zip(NAMES, self.par, self.err, strict=True)) + f" (chi2 {self.chi2:.0f}/{self.dof})"


def fit_motion(xy, C, mjd, ra, dec, prior=None, mjd0=MJD_J2016, groups=None, group_sd=0.0, shared_cov=None):
    """Weighted least squares for the five astrometric parameters.

    xy, C       tied positions (T, 2) in arcsec relative to (ra, dec), and covariances (T, 2, 2) in arcsec^2
    prior       (mean, covariance) of the five parameters in mas and mas/yr, e.g. from Gaia; None for none
    groups      label per epoch (a season, a detector, a survey); epochs with the same label share an unknown offset of standard
                deviation group_sd (mas). This is how errors that do not average down within a group are accounted for.
    shared_cov  optional (2T, 2T) covariance in arcsec^2 between epochs, added to C
    """
    y = np.asarray(xy, float) * 1e3
    t = len(y)
    A = motion_design(ra, dec, np.asarray(mjd, float), mjd0)
    q = 5
    if groups is not None and group_sd > 0:
        _, g = np.unique(np.asarray(groups), return_inverse=True)
        G = np.zeros((t, 2, 2 * (g.max() + 1)))
        G[np.arange(t), 0, 2 * g] = G[np.arange(t), 1, 2 * g + 1] = 1.0
        A = np.concatenate([A, G], -1)
        q += G.shape[-1]
    P, m = np.zeros((q, q)), np.zeros(q)
    if prior is not None:
        P[:5, :5], m[:5] = np.linalg.inv(prior[1]), prior[0]
    if q > 5:
        P[range(5, q), range(5, q)] = 1.0 / group_sd**2
    if shared_cov is None:
        W = np.linalg.inv(np.asarray(C, float) * 1e6)
        WA = np.einsum("tij,tjk->tik", W, A)
        N, v = np.einsum("tij,tik->jk", A, WA), np.einsum("tij,ti->j", WA, y)
        quad = lambda r: float(np.einsum("ti,tij,tj->", r, W, r))
    else:
        V = np.array(shared_cov, float) * 1e6
        i = np.arange(t)
        for a in (0, 1):
            for b in (0, 1):
                V[2 * i + a, 2 * i + b] += np.asarray(C)[:, a, b] * 1e6
        W, F = np.linalg.inv(V), A.reshape(2 * t, q)
        N, v = F.T @ W @ F, F.T @ W @ y.ravel()
        quad = lambda r: float(r.ravel() @ W @ r.ravel())
    cov = np.linalg.inv(N + P)
    par = cov @ (v + P @ m)
    r = y - np.einsum("tij,j->ti", A, par)
    d = par - m
    shared = (par[5:].reshape(-1, 2), cov[5:, 5:]) if q > 5 else (None, None)
    return Motion(par[:5], cov[:5, :5], quad(r) + float(d @ P @ d), 2 * t + (0 if prior is None else 5) - 5, r / 1e3, *shared)
