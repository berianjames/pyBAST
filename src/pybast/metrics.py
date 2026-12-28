"""How honest and how accurate are predicted errors?"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm


def whiten(e, C):
    """Residuals divided by their predicted 2x2 errors: independent unit normals if the errors are honest."""
    return np.linalg.solve(np.linalg.cholesky(np.asarray(C, float)), np.asarray(e, float)[..., None])[..., 0]


def error_ratio(z):
    """RMS of the whitened residuals: 1 is honest, above 1 is overconfident."""
    return float(np.sqrt(np.mean(np.square(z))))


def coverage(z, level=0.6827):
    """Fraction of sources whose true position falls inside the predicted confidence ellipse."""
    return float(np.mean(np.sum(np.square(z), -1) < chi2.ppf(level, z.shape[-1])))


def coverage_1d(z, level=0.6827):
    return float(np.mean(np.abs(z) < norm.ppf(0.5 + level / 2)))


def log_density(e, C):
    """Mean log predictive density per source, natural log, with positions in mas."""
    z = whiten(e, C)
    d = np.linalg.det(np.asarray(C) * 1e6)
    return float(np.mean(-0.5 * np.sum(z * z, -1) - 0.5 * np.log(d) - np.log(2 * np.pi)))


def summary(e, C, S_own=None, bright=0.010):
    """Dictionary of all metrics. ``S_own`` selects bright stars (own error below ``bright`` arcsec) for the rms."""
    e, C = np.asarray(e, float), np.asarray(C, float)
    z = whiten(e, C)
    b = np.ones(len(e), bool) if S_own is None else np.sqrt(np.einsum("nii->n", S_own) / 2) < bright
    return dict(n=len(e), ratio=error_ratio(z), ratio_robust=float(1.4826 * np.median(np.abs(z))), cov68=coverage_1d(z), cov95=coverage_1d(z, 0.9545), ell68=coverage(z), ell95=coverage(z, 0.9545),
                rms=float(1e3 * np.sqrt(np.mean(e[b] ** 2))) if b.any() else np.nan, logp=log_density(e, C))


def bootstrap(groups, stat, n=400, seed=0):
    """Standard error of ``stat`` by resampling groups (exposures or fields). ``groups`` is a list of tuples of arrays."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(stat(*[np.concatenate([groups[i][k] for i in pick]) for k in range(len(groups[0]))]))
    return np.std(np.array(out), axis=0)
