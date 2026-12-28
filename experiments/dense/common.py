"""Three ways to measure star motions in a dense stack, given the same exposures.

  plain    affine tie of each exposure to the Gaia stars, extra scatter but no distortion; each star's motion fitted on its own
  tied     the same with the distortion mapped from the Gaia stars (one exposure at a time)
  joint    one solution for all stars and exposures, so that stars unknown to Gaia help to map the distortion too

An exposure is a dict: star (index into the star list), p (N, 2) arcsec, y (N, 2) measured minus nominal position (arcsec),
S (N, 2, 2) centroid covariance (arcsec^2), mjd, and optionally extra (N, k) covariates and group (a season). Star parameters are offsets from the nominal track, in mas and mas/yr.
"""

import os
from multiprocessing import Pool

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np

from pybast import Tie, fit_hyper, geometry
from pybast.joint import DIFFUSE, Exposure, Joint
from pybast.motion import fit_motion

WIDE = np.diag(np.square(DIFFUSE))


def reference(e, ra, dec, prior_cov, known, mjd0=geometry.MJD_J2016):
    """The exposure's stars with a prior, as a tie's input: u = reference - measured = -y, with both errors."""
    k = known[e["star"]]
    s = e["star"][k]
    A = geometry.motion_design(ra[s], dec[s], np.full(len(s), e["mjd"]), mjd0)
    Sa = np.einsum("nij,njk,nlk->nil", A, prior_cov[s], A) / 1e6
    return e["p"][k], -e["y"][k], e["S"][k] + Sa, k, e["extra"][k] if e.get("extra") is not None else None


def learn(exposures, ra, dec, prior_cov, known, start, free, n=30, seed=0, workers=14, robust=True, max_stars=150):
    rng = np.random.default_rng(seed)
    ex = []
    for i in np.sort(rng.permutation(len(exposures))[:n]):
        p, u, S, _, z = reference(exposures[i], ra, dec, prior_cov, known)
        j = np.sort(rng.permutation(len(p))[:max_stars])
        ex.append((p[j], u[j], S[j], None, None if z is None else z[j]))
    return fit_hyper(ex, start, free=free, workers=workers, robust=robust, maxiter=30).hyper


def _one_tie(a):
    e, ra, dec, prior_cov, known, h = a
    p, u, S, _, z = reference(e, ra, dec, prior_cov, known)
    T = Tie(p, u, S, h, extra=z)
    q = ~known[e["star"]]
    m, C = T.predict(e["p"][q], e["S"][q], extra=None if z is None else e["extra"][q])
    amp = float(sum(w * s.f for w, s in zip(T.weights, T.states, strict=True)))
    return e["star"][q], e["y"][q] + m, C, np.full(q.sum(), e["mjd"]), amp, T.p_bad, np.full(q.sum(), e.get("group", 0))


def share_noise(exposures, key, sd):
    """Account for noise of standard deviation ``sd`` (mas) that a star's detections in the same block of exposures have in common.

    The total scatter per detection is unchanged and already includes it once. If the star has n detections in a block, giving each an extra
    (n - 1) sd^2 makes their weighted mean carry the right variance: independent noise / n + sd^2.
    """
    count = {}
    for e in exposures:
        for s in e["star"]:
            count[e[key], s] = count.get((e[key], s), 0) + 1
    out = []
    for e in exposures:
        n = np.array([count[e[key], s] for s in e["star"]])
        out.append(dict(e, S=e["S"] + ((n - 1) * (sd / 1e3) ** 2)[:, None, None] * np.eye(2)))
    return out


def group_scatter(exposures, ra, dec, prior_cov, known, h, workers=14, key="group", least=3):
    """How far a known star's mean residual wanders from one group of exposures to the next, beyond its noise: mas.

    Restricted maximum likelihood with a free mean per star, from leave-one-out residuals of the known stars.
    """
    from scipy.optimize import minimize_scalar

    with Pool(workers) as p:
        R = p.map(_known_residuals, [(e, ra, dec, prior_cov, known, h, key) for e in exposures], chunksize=4)
    s, r, v, g = (np.concatenate([x[i] for x in R]) for i in range(4))
    M, V = [], []
    for k in np.unique(s):
        i = s == k
        m, w = [], []
        for j in np.unique(g[i]):
            q = i & (g == j)
            if q.sum() >= least:
                m.append((r[q] / v[q, None]).sum(0) / (1 / v[q]).sum()), w.append(1 / (1 / v[q]).sum())
        if len(m) >= 3:
            M.append(np.array(m)), V.append(np.array(w))

    def nll(ls):
        t = 0.0
        for m, w in zip(M, V, strict=True):
            c = w + np.exp(2 * ls)
            mu = (m / c[:, None]).sum(0) / (1 / c).sum()
            t += ((m - mu) ** 2 / c[:, None]).sum() + 2 * np.log(c).sum() + 2 * np.log((1 / c).sum())
        return 0.5 * t

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.05), np.log(30.0)), method="bounded").x)), len(M)


def _known_residuals(a):
    e, ra, dec, prior_cov, known, h, key = a
    p, u, S, k, z = reference(e, ra, dec, prior_cov, known)
    T = Tie(p, u, S, h, extra=z)
    r, _, C = T.leave_one_out()
    v = np.einsum("nii->n", C) / 2
    ok = (T.p_bad < 0.5) & (np.abs(r).max(1) < 5 * np.sqrt(v)) & (v < 0.03**2)
    return e["star"][k][ok], 1e3 * r[ok], 1e6 * v[ok], np.full(ok.sum(), e.get(key, 0))


def tie_then_fit(exposures, ra, dec, prior_cov, known, h, min_epochs=8, workers=14, group_sd=0.0):
    """Tie every exposure with the known stars only, then fit each unknown star by itself."""
    with Pool(workers) as p:
        R = p.map(_one_tie, [(e, ra, dec, prior_cov, known, h) for e in exposures], chunksize=1)
    star, d, C, t, g = (np.concatenate([r[i] for r in R]) for i in (0, 1, 2, 3, 6))
    par, cov = np.full((len(ra), 5), np.nan), np.full((len(ra), 5, 5), np.nan)
    for s in np.unique(star):
        k = star == s
        if k.sum() >= min_epochs:
            m = fit_motion(d[k], C[k], t[k], ra[s], dec[s], prior=(np.zeros(5), WIDE), groups=g[k], group_sd=group_sd)
            par[s], cov[s] = m.par, m.cov
    return par, cov, [r[4] for r in R], [r[5] for r in R]


def joint(exposures, ra, dec, prior_mean, prior_cov, h, amps, drop=None, threads=6, group_sd=0.0):
    ex = []
    for i, e in enumerate(exposures):
        k = np.ones(len(e["star"]), bool) if drop is None else ~drop[i]
        ex.append(Exposure(e["star"][k], e["p"][k], e["y"][k], e["S"][k], e["mjd"], h, amp=amps[i], group=e.get("group"), extra=e["extra"][k] if e.get("extra") is not None else None))
    J = Joint(ra, dec, ex, prior_mean, prior_cov, threads=threads, group_sd=group_sd)
    return J.par, J.covariance(), J
