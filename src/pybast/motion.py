"""Position, parallax and proper motion of a source from positions tied at several epochs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import MJD_J2016, motion_design

NAMES = ("east", "north", "parallax", "pm_east", "pm_north")


@dataclass
class Motion:
    """Offsets at the reference epoch (mas), parallax (mas) and proper motion (mas/yr), with their covariance."""

    par: np.ndarray
    cov: np.ndarray
    chi2: float
    dof: int
    residuals: np.ndarray

    @property
    def err(self):
        return np.sqrt(np.diag(self.cov))

    def __str__(self):
        return ", ".join(f"{n} {v:.2f}±{e:.2f}" for n, v, e in zip(NAMES, self.par, self.err, strict=True)) + f" (chi2 {self.chi2:.0f}/{self.dof})"


def fit_motion(xy, C, mjd, ra, dec, prior=None, mjd0=MJD_J2016, frame_cov=None):
    """Weighted least squares for the five astrometric parameters.

    xy, C      tied positions (T, 2) in arcsec relative to (ra, dec), and covariances (T, 2, 2) in arcsec^2
    prior      (mean, covariance) of the five parameters in mas and mas/yr, e.g. from Gaia; None for none
    frame_cov  optional (2T, 2T) covariance in arcsec^2 shared between epochs, added to C
    """
    y = np.asarray(xy, float).ravel() * 1e3
    t = len(y) // 2
    A = motion_design(ra, dec, np.asarray(mjd, float), mjd0).reshape(2 * t, 5)
    V = np.zeros((2 * t, 2 * t)) if frame_cov is None else np.array(frame_cov, float) * 1e6
    i = np.arange(t)
    for a in (0, 1):
        for b in (0, 1):
            V[2 * i + a, 2 * i + b] += np.asarray(C)[:, a, b] * 1e6
    W = np.linalg.inv(V)
    P, m = (np.zeros((5, 5)), np.zeros(5)) if prior is None else (np.linalg.inv(prior[1]), np.asarray(prior[0], float))
    cov = np.linalg.inv(A.T @ W @ A + P)
    par = cov @ (A.T @ W @ y + P @ m)
    r = y - A @ par
    d = par - m
    chi2 = float(r @ W @ r + d @ P @ d)
    return Motion(par, cov, chi2, 2 * t + (0 if prior is None else 5) - 5, r.reshape(t, 2) / 1e3)
