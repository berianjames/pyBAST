"""Parallax and proper motion of the fast white dwarfs from their SDSS epochs, sampled by Markov chain Monte Carlo and compared with Gaia DR4.

dwarfs.py gives the least-squares solution, which is exact if the errors of the epochs are Gaussian and known. Here three things are uncertain that
are fixed there: the star may scatter more than its predicted errors, some epochs may be bad, and its refraction is known only within its error.

  y_t = A_t phi + kappa z_t + noise        y_t: tied position minus the DR4 track at epoch t; z_t: displacement for one standard error of its refraction
  noise ~ (1 - f) N(0, C_t + s^2) + f N(0, C_t + s^2 + BAD^2)

phi are the position at the mean epoch, the parallax and the proper motion, all minus those of DR4. Their prior is flat, also for negative parallaxes,
so that DR4 has no part in the result. kappa has a standard normal prior, s is half-normal, and f is uniform. The sampler is the affine-invariant
ensemble of Goodman & Weare (2010), with the stretch move.

  python experiments/sdss/posterior.py       after dwarfs.py; writes experiments/results/sdss/dwarfs_posterior.json
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import record

from pybast import geometry

BAD, EXTRA, MOST_BAD = 200.0, 20.0, 0.2  # mas: extra error of a bad epoch, width of the prior on s; largest fraction of bad epochs
WALKERS, STEPS, BURN = 64, 12000, 2000
SHOWN, KEEP = "2654423998066862464", (4000, 1000)  # samples kept for the star in the paper's corner plot, and for each of the others
WORKERS = int(os.environ.get("WORKERS", 14))
NAMES = ("east", "north", "parallax", "pmra", "pmdec", "refraction", "extra", "bad")


def log_posterior(x, y, C, A, z):
    """For each row of x: the five astrometric parameters, kappa, s and f. y (T, 2) in mas, C (T, 2, 2) in mas^2, A (T, 2, 5), z (T, 2) in mas."""
    s, f = x[:, 6], x[:, 7]
    r = y - np.einsum("nij,wj->wni", A, x[:, :5]) - x[:, 5, None, None] * z

    def gauss(v):
        a, b, c = C[:, 0, 0] + v[:, None], C[:, 0, 1], C[:, 1, 1] + v[:, None]
        det = a * c - b * b
        return -0.5 * ((c * r[..., 0] ** 2 - 2 * b * r[..., 0] * r[..., 1] + a * r[..., 1] ** 2) / det + np.log(det))

    ok = (s >= 0) & (f >= 0) & (f <= MOST_BAD)
    with np.errstate(divide="ignore", invalid="ignore"):
        like = np.logaddexp(np.log1p(-f)[:, None] + gauss(s**2), np.log(f)[:, None] + gauss(s**2 + BAD**2)).sum(1)
    return np.where(ok, like - 0.5 * x[:, 5] ** 2 - 0.5 * (s / EXTRA) ** 2, -np.inf)


def ensemble(logp, x, steps, rng, a=2.0):
    """The stretch move: each half of the walkers moves along lines to walkers of the other half. Returns the chain (steps, walkers, dimensions) and
    the fraction of moves that were accepted."""
    n, d = x.shape
    x, p, half = x.copy(), logp(x), (np.arange(n // 2), np.arange(n // 2, n))
    chain, moved = np.empty((steps, n, d)), 0
    for i in range(steps):
        for me, other in (half, half[::-1]):
            g = ((a - 1) * rng.random(len(me)) + 1) ** 2 / a
            y = x[rng.choice(other, len(me))]
            y = y + g[:, None] * (x[me] - y)
            q = logp(y)
            take = np.log(rng.random(len(me))) < (d - 1) * np.log(g) + q - p[me]
            x[me[take]], p[me[take]] = y[take], q[take]
            moved += take.sum()
        chain[i] = x
    return chain, moved / steps / n


def autocorrelation_time(chain, window=5.0):
    """Integrated autocorrelation time of each parameter, in steps: averaged over walkers, summed up to ``window`` times itself."""
    x = chain - chain.mean((0, 1))
    n = len(x)
    F = np.fft.rfft(x, 2 * n, axis=0)
    c = np.fft.irfft(np.abs(F) ** 2, axis=0)[:n].mean(1)
    tau = 2 * np.cumsum(c / c[0], 0) - 1
    stop = np.arange(n)[:, None] >= window * tau
    return tau[np.where(stop.any(0), stop.argmax(0), n - 1), np.arange(x.shape[2])]


def least_squares(y, C, A, z):
    """The same without extra scatter and bad epochs: exact, and where the walkers start."""
    n = len(y)
    V = np.zeros((2 * n, 2 * n))
    i = np.arange(n)
    for a in (0, 1):
        for b in (0, 1):
            V[2 * i + a, 2 * i + b] = C[:, a, b]
    V += np.outer(z.ravel(), z.ravel())
    X = A.reshape(2 * n, 5)
    W = np.linalg.solve(V, X)
    cov = np.linalg.inv(X.T @ W)
    return cov @ (W.T @ y.ravel()), cov


def sample(y, C, A, z, seed=0, steps=STEPS, burn=BURN, walkers=WALKERS):
    rng = np.random.default_rng(seed)
    m, cov = least_squares(y, C, A, z)
    start = np.c_[rng.multivariate_normal(m, cov, walkers), rng.normal(0, 0.5, walkers), np.abs(rng.normal(0, 3, walkers)), rng.uniform(0.001, 0.05, walkers)]
    chain, accepted = ensemble(lambda x: log_posterior(x, y, C, A, z), start, burn + steps, rng)
    return chain[burn:], accepted, (m, cov)


def one(args):
    """The posterior of one white dwarf (its entry in the results of dwarfs.py), and DR4 at the same epoch. G is the covariance of its DR4 solution."""
    star, r, G, seed = args
    e, t = r["ours"]["epochs"], np.array(r["mjd"])
    y, C = np.array(e["offset"]), np.array(e["cov"])[:, [[0, 1], [1, 2]]]
    z = r["k_err"] * np.c_[r["tanz_east"], r["tanz_north"]]
    w = 1 / np.trace(C, axis1=1, axis2=2)
    mid = (w * t).sum() / w.sum()  # at this date position and motion are nearly independent
    chain, accepted, (m, cov) = sample(y, C, geometry.motion_design(r["ra"], r["dec"], t, mid), z, seed=seed)
    tau, X, years = autocorrelation_time(chain).max(), chain.reshape(-1, chain.shape[2]), (mid - geometry.MJD_J2017_5) / 365.25
    J = np.eye(5)
    J[0, 3] = J[1, 4] = years
    dr4, dr4_err = np.r_[0, 0, r["dr4"][2:]], np.sqrt(np.diag(J @ G @ J.T))
    v = X[:, :5] + dr4  # positions stay relative to the DR4 track
    lo, median, hi = np.percentile(v, [15.87, 50, 84.13], axis=0)
    few = np.random.default_rng(0).choice(len(v), KEEP[star != SHOWN], replace=False)
    return star, dict(name=r["name"], G=r["G"], epoch=2017.5 + years, median=median, minus=median - lo, plus=hi - median, sd=v.std(0), dr4=dr4, dr4_err=dr4_err, least_squares=m + dr4, least_squares_cov=cov, off=(median - dr4) / np.hypot(v.std(0), dr4_err), positive=np.mean(v[:, 2] > 0),
                      extra=np.percentile(X[:, 6], [50, 95]), bad=np.percentile(X[:, 7], [50, 95]), refraction=[X[:, 5].mean(), X[:, 5].std()], autocorrelation=tau, independent=len(X) / tau, accepted=accepted, samples=np.round(v[few], 2))


def main():
    from dwarfs import catalog

    D = json.loads((record.RESULTS / "sdss" / "dwarfs.json").read_text())["stars"]
    G = catalog([int(k) for k in D])[1]
    with Pool(min(WORKERS, len(D))) as p:
        out = dict(p.map(one, [(k, r, G[int(k)], i) for i, (k, r) in enumerate(D.items())], chunksize=1))
    for o in out.values():
        m, s, g = o["median"], o["sd"], o["dr4"]
        print(f"{o['name']} parallax {m[2]:.1f} +{o['plus'][2]:.1f} -{o['minus'][2]:.1f} mas (least squares {o['least_squares'][2]:.1f} ± {o['least_squares_cov'][2, 2] ** 0.5:.1f}), DR4 {g[2]:.2f} ± {o['dr4_err'][2]:.2f}; motion ({m[3]:.1f} ± {s[3]:.1f}, {m[4]:.1f} ± {s[4]:.1f}), DR4 ({g[3]:.1f}, {g[4]:.1f}); "
              f"extra scatter {o['extra'][0]:.0f} (<{o['extra'][1]:.0f}) mas, bad epochs {100 * o['bad'][0]:.0f}%; {o['independent']:.0f} independent samples, {100 * o['accepted']:.0f}% accepted")
    d, e, wider = (np.array([f(o) for o in out.values()]) for f in (lambda o: o["median"][2] - o["dr4"][2], lambda o: np.hypot(o["sd"][2], o["dr4_err"][2]), lambda o: o["sd"][2] / o["least_squares_cov"][2, 2] ** 0.5))
    summary = dict(ratio=np.sqrt(np.mean((d / e) ** 2)), mean=(d / e**2).sum() / (1 / e**2).sum(), mean_err=(1 / e**2).sum() ** -0.5, motion_ratio=np.sqrt(np.mean([o["off"][3:] ** 2 for o in out.values()])), detected=sum(o["median"][2] > 3 * o["sd"][2] for o in out.values()), wider=np.median(wider), wider_most=wider.max(), fewest_samples=min(o["independent"] for o in out.values()))
    print(summary)
    record.save("sdss/dwarfs_posterior", dict(stars=out, names=NAMES[:5], shown=SHOWN, summary=summary), [record.RESULTS / "sdss" / "dwarfs.json", record.ROOT / "data" / "gaia" / "sdss_sources.parquet"], dict(walkers=WALKERS, steps=STEPS, burn=BURN, bad_mas=BAD, extra_mas=EXTRA, most_bad=MOST_BAD, kept=KEEP))


if __name__ == "__main__":
    main()
