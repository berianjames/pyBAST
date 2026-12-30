"""Four ways to measure star motions in a dense stack, given the same exposures and the same noise model.

  plain       affine tie of each exposure to the Gaia stars, extra scatter but no distortion; each star's motion fitted on its own
  tied        the same with the distortion mapped from the Gaia stars, one exposure at a time
  sequential  what the DES and Rubin pipelines do: all stars and all plates solved together without a distortion, then a Gaussian process
              on each exposure's residuals, then each star's motion refitted on its own
  joint       one solution for stars, plates and distortions

An exposure is a dict: star (index into the star list), p (N, 2) arcsec, y (N, 2) measured minus nominal position (arcsec),
S (N, 2, 2) centroid covariance (arcsec^2), mjd, and optionally extra (N, k) covariates, group (a season) and block (exposures taken one
after another). Star parameters are offsets from the nominal track, in mas and mas/yr. See noise.py for noise that epochs share.
"""

import os
from dataclasses import replace
from multiprocessing import Pool

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
from noise import learn_noise, star_noise

from pybast import Tie, fit_hyper, geometry
from pybast.joint import DIFFUSE, Exposure, Joint
from pybast.motion import fit_motion

EPOCH = geometry.MJD_J2017_5  # star parameters are positions at the reference epoch of Gaia DR4
WIDE = np.diag(np.square(DIFFUSE))
WORKERS = int(os.environ.get("WORKERS", 14))
I2 = np.eye(2)


def track_cov(e, ra, dec, cov, s):
    """Covariance (arcsec^2) of the tracks of stars s at the exposure's date."""
    A = geometry.motion_design(ra[s], dec[s], np.full(len(s), e["mjd"]), EPOCH)
    return np.einsum("nij,njk,nlk->nil", A, cov[s], A) / 1e6


def reference(e, ra, dec, prior_cov, known):
    """The exposure's stars with a prior, as a tie's input: u = reference - measured = -y, with both errors."""
    k = known[e["star"]]
    return e["p"][k], -e["y"][k], e["S"][k] + track_cov(e, ra, dec, prior_cov, e["star"][k]), k, e["extra"][k] if e.get("extra") is not None else None


def learn(exposures, ra, dec, prior_cov, known, start, free, n=30, seed=0, workers=WORKERS, robust=True, max_stars=150):
    rng = np.random.default_rng(seed)
    ex = []
    for i in np.sort(rng.permutation(len(exposures))[:n]):
        p, u, S, _, z = reference(exposures[i], ra, dec, prior_cov, known)
        j = np.sort(rng.permutation(len(p))[:max_stars])
        ex.append((p[j], u[j], S[j], None, None if z is None else z[j]))
    return fit_hyper(ex, start, free=free, workers=workers, robust=robust, maxiter=30).hyper


# --- noise that exposures share -----------------------------------------------------------------------------------------


def white(e, h):
    """Independent noise of each detection as first predicted, arcsec^2."""
    return h.err_scale**2 * e["S"] + np.diag(np.square(h.jitter))


def effective(exposures, h, scale, block_sd):
    """The exposures with each star's own noise in S, and the hyperparameters that go with them.

    A star with n detections in a block gets the variance (independent + n block_sd^2) for each, so that their weighted mean carries
    independent / n + block_sd^2, as it should.
    """
    count = {}
    for e in exposures:
        for s in e["star"]:
            count[e["block"], s] = count.get((e["block"], s), 0) + 1
    out = []
    for e in exposures:
        s = e["star"]
        n = np.array([count[e["block"], i] for i in s])
        out.append(dict(e, S=scale[s][:, None, None] * white(e, h) + (n * (block_sd[s] / 1e3) ** 2)[:, None, None] * I2))
    return out, replace(h, jitter=(1e-6, 1e-6), err_scale=1.0)


def _known_residuals(a):
    """Known stars, each tied by the others: residual (mas) from its own track, and the variance expected of it alone."""
    e, ra, dec, prior_cov, known, h = a
    p, u, S, k, z = reference(e, ra, dec, prior_cov, known)
    r, _, C = Tie(p, u, S, h, extra=z).leave_one_out()
    own = h.err_scale**2 * track_cov(e, ra, dec, prior_cov, e["star"][k])
    n = k.sum()
    return e["star"][k], -1e3 * r, 1e6 * np.einsum("nii->n", C - own) / 2, np.full(n, e["block"]), np.full(n, e["group"]), np.full(n, e["mjd"])


def by_star(parts):
    """{star: (columns)} from per-exposure tuples whose first entry is the star."""
    c = [np.concatenate([x[i] for x in parts]) for i in range(len(parts[0]))]
    o = np.argsort(c[0], kind="stable")
    ids, first = np.unique(c[0][o], return_index=True)
    return {int(s): tuple(x[o][a:b] for x in c[1:]) for s, a, b in zip(ids, first, np.r_[first[1:], len(o)], strict=True)}


def known_noise(exposures, ra, dec, prior_cov, known, h):
    """The noise model learned from the known stars, and which of them sit too far from their Gaia place to be a reference."""
    with Pool(WORKERS) as p:
        R = by_star(p.map(_known_residuals, [(e, ra, dec, prior_cov, known, h) for e in exposures], chunksize=8))
    N, n = learn_noise(R)
    far = np.zeros(len(ra), bool)
    for s, x in R.items():
        q = star_noise(*x, frac=N.frac, spread=N.spread)
        w = 1 / (q.var + q.block_sd**2)
        b, v = (w[:, None] * q.mean).sum(0) / w.sum(), 1 / w.sum() + float(N.season(q.block_sd)) ** 2 / len(np.unique(q.season))
        t = [np.log(f) - 0.5 * (b**2).sum() / z - np.log(z) for f, z in ((1 - N.bad, v + N.offset**2 + (N.offset_frac * q.one) ** 2), (N.bad, v + N.wide**2))]
        far[s] = t[1] > t[0]
    return N, far, n, R


# --- one star at a time -------------------------------------------------------------------------------------------------


def fit_star(d, C, t, ra, dec, block=None, season=None, noise=None, prior=WIDE):
    """Motion of one star from its tied positions d (arcsec) with covariances C. With a noise model, the star's own scatter sets its errors."""
    m = fit_motion(d, C, t, ra, dec, prior=(np.zeros(5), prior), mjd0=EPOCH)
    if noise is None:
        return m.par, m.cov, None
    par, v = m.par, 1e6 * np.einsum("nii->n", C) / 2
    A = geometry.motion_design(ra, dec, t, EPOCH)
    for _ in range(3):
        q = star_noise(1e3 * d - A @ par, v, block, season, t, frac=noise.frac, spread=noise.spread)
        m = fit_motion(q.mean / 1e3, (q.var + q.block_sd**2)[:, None, None] * I2 / 1e6, q.t, ra, dec, prior=(-par, prior), mjd0=EPOCH, groups=q.season, group_sd=float(noise.season(q.block_sd)))
        par = par + m.par
    return par, m.cov, q


def _fit_star(a):
    return fit_star(*a[:-2], noise=a[-2], prior=a[-1])


def fit_stars(D, n, ra, dec, noise, min_epochs, prior_cov=None):
    par, cov = np.full((n, 5), np.nan), np.full((n, 5, 5), np.nan)
    ids = [s for s, x in D.items() if len(x[0]) >= min_epochs]
    with Pool(WORKERS) as p:
        R = p.map(_fit_star, [(D[s][0], D[s][1], D[s][2], ra[s], dec[s], D[s][3], D[s][4], noise, WIDE if prior_cov is None else prior_cov[s]) for s in ids], chunksize=4)
    for s, (a, c, _) in zip(ids, R, strict=True):
        par[s], cov[s] = a, c
    return par, cov


def _one_tie(a):
    e, W, ra, dec, prior_cov, known, h = a
    p, u, S, _, z = reference(e, ra, dec, prior_cov, known)
    T = Tie(p, u, S, h, extra=z)
    q = ~known[e["star"]]
    m, F = T.predict(e["p"][q], extra=None if z is None else e["extra"][q])
    amp = float(sum(w * s.f for w, s in zip(T.weights, T.states, strict=True)))
    n = q.sum()
    return (e["star"][q], e["y"][q] + m, F + W[q], np.full(n, e["mjd"]), np.full(n, e.get("block", 0)), np.full(n, e.get("group", 0))), amp


def tie_then_fit(exposures, ra, dec, prior_cov, known, h, noise=None, stars=None, min_epochs=8):
    """Tie every exposure with the known stars only, then fit each unknown star by itself. Also returns each exposure's distortion amplitude.
    stars: (scale, block_sd) of every star, for the weights of the references."""
    used, hh = (exposures, h) if stars is None else effective(exposures, h, *stars)
    with Pool(WORKERS) as p:
        R = p.map(_one_tie, [(e, white(r, h), ra, dec, prior_cov, known, hh) for e, r in zip(used, exposures, strict=True)], chunksize=4)
    return *fit_stars(by_star([r[0] for r in R]), len(ra), ra, dec, noise, min_epochs), [r[1] for r in R]


# --- all stars together -------------------------------------------------------------------------------------------------


def joint(exposures, ra, dec, prior_cov, h, amps=None, drop=None, group_sd=0.0, threads=6):
    ex = []
    for i, e in enumerate(exposures):
        k = np.ones(len(e["star"]), bool) if drop is None else ~drop[i]
        ex.append(Exposure(e["star"][k], e["p"][k], e["y"][k], e["S"][k], e["mjd"], h, amp=1.0 if amps is None else amps[i], group=e.get("group"), extra=e["extra"][k] if e.get("extra") is not None else None))
    J = Joint(ra, dec, ex, np.zeros((len(ra), 5)), prior_cov, mjd0=EPOCH, threads=threads, group_sd=group_sd)
    return J.par, J.covariance()


def _against_tracks(a):
    """Every star of an exposure tied by all the others, at the places their tracks give: offset from its nominal track (arcsec), covariance."""
    i, e, W, ra, dec, par, cov, h, drop = a
    s, n = e["star"], len(e["star"])
    A = geometry.motion_design(ra[s], dec[s], np.full(n, e["mjd"]), EPOCH)
    track, St = np.einsum("nij,nj->ni", A, par[s]) / 1e3, np.einsum("nij,njk,nlk->nil", A, cov[s], A) / 1e6
    r, F, _ = Tie(e["p"], track - e["y"], e["S"] + St, h, extra=e.get("extra"), bad=drop).leave_one_out()
    return s, track - r, F + W, np.full(n, e["mjd"]), np.full(n, e.get("block", 0)), np.full(n, e.get("group", 0)), np.full(n, i), np.arange(n)


def against_tracks(used, hh, exposures, h, ra, dec, par, cov, drop=None):
    """used, hh: exposures and hyperparameters for the weights; exposures, h: the same with each detection's own noise as first predicted."""
    with Pool(WORKERS) as p:
        return p.map(_against_tracks, [(i, e, white(r, h), ra, dec, par, cov, hh, np.zeros(len(e["star"]), bool) if drop is None else drop[i]) for i, (e, r) in enumerate(zip(used, exposures, strict=True))], chunksize=8)


def _own_noise(a):
    d, C, t, block, season, par, ra, dec, frac, spread = a
    q = star_noise(1e3 * d - geometry.motion_design(ra, dec, t, EPOCH) @ par, 1e6 * np.einsum("nii->n", C) / 2, block, season, t, frac=frac, spread=spread)
    return q.scale, q.block_sd, q.keep


def solve_joint(exposures, ra, dec, prior_cov, h, noise, amps=None, rounds=3, stars=None):
    """The joint solution, repeated with each star's noise re-estimated from its own residuals and blunders left out."""
    n = len(ra)
    one = {s: 1e3 * np.sqrt(np.median(np.einsum("nii->n", x[0]) / 2)) for s, x in by_star([(e["star"], white(e, h)) for e in exposures]).items()}
    scale, block_sd = stars if stars is not None else (np.ones(n), noise.frac * np.array([one.get(s, 0.0) for s in range(n)]))
    scale, block_sd, drop = scale.copy(), block_sd.copy(), [np.zeros(len(e["star"]), bool) for e in exposures]
    for it in range(rounds):
        used, hh = effective(exposures, h, scale, block_sd)
        par, cov = joint(used, ra, dec, prior_cov, hh, amps, drop, group_sd=noise.season(block_sd))
        if it == rounds - 1:
            return par, cov, (scale, block_sd), drop
        D = by_star(against_tracks(used, hh, exposures, h, ra, dec, par, cov, drop))
        with Pool(WORKERS) as p:
            Q = p.map(_own_noise, [(*D[s][:5], par[s], ra[s], dec[s], noise.frac, noise.spread) for s in D], chunksize=4)
        for s, (a, c, keep) in zip(D, Q, strict=True):
            scale[s], block_sd[s] = a, c
            for i, j in zip(D[s][5][~keep], D[s][6][~keep], strict=True):
                drop[i][j] = True


def sequential(exposures, ra, dec, prior_cov, h, h_plain, noise=None, noise_plain=None, stars=None, min_epochs=8, rounds=1):
    """Stars and plates together without a distortion, then a Gaussian process on every exposure's residuals, then star by star.
    With rounds > 1 the last two steps are repeated from the improved tracks."""
    if noise is None:
        used, hh, drop = exposures, h, None
        par, cov = joint(exposures, ra, dec, prior_cov, h_plain)
    else:
        par, cov, stars, drop = solve_joint(exposures, ra, dec, prior_cov, h_plain, noise_plain, rounds=2, stars=stars)
        used, hh = effective(exposures, h, *stars)
    for _ in range(rounds):
        R = against_tracks(used, hh, exposures, h, ra, dec, par, cov, drop)
        new = fit_stars(by_star([r[:6] for r in R]), len(ra), ra, dec, noise, min_epochs, prior_cov)
        k = np.isfinite(new[0]).all(1)  # a star with too few epochs keeps its first solution
        par, cov = np.where(k[:, None], new[0], par), np.where(k[:, None, None], new[1], cov)
    return par, cov
