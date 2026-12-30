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


def effective_error(e, C):
    """One number for a set of predicted errors when the truth is known, and the three parts it is made of.

    It is the size of an honest Gaussian error that would have earned the same mean log predictive density, in the units of ``e``. With e (N, p) the
    differences from the truth and C (N, p, p) their predicted covariances,

      log(effective) = log(size) + (spread^2 + bias^2 - 1) / 2

    size    geometric mean of the predicted errors: how precise the method claims to be
    bias    length of the mean normalized difference, per axis: do they all err to the same side?
    spread  scatter of the normalized differences about that mean; spread^2 + bias^2 is the square of the error ratio

    Honest errors have an effective error equal to their size; claiming too little costs far more than claiming too much. Also returns ``score``, log(effective)
    by source, whose differences between two methods can be averaged or resampled.
    """
    e, C = np.asarray(e, float), np.asarray(C, float)
    z, p = whiten(e, C), e.shape[1]
    size = 0.5 * np.linalg.slogdet(C)[1] / p
    bias = float(np.sqrt((z.mean(0) ** 2).mean()))
    score = size + 0.5 * ((z**2).mean(1) - 1)
    return dict(effective=float(np.exp(score.mean())), size=float(np.exp(size.mean())), bias=bias, spread=float(np.sqrt((z**2).mean() - bias**2)), score=score)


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
