"""The few-star test, varied, on the first half of the sky.

  training   ten or forty training exposures instead of 160, for many random choices of them (the nominal maps and static terms still come
             from all training frames)
  kernel     other kernels for our model; no color term in our model; an exponential kernel for the rival recipe
  hull       are the errors still right outside the area that the reference stars enclose?
  strength   are they right in exposures with strong distortion?
  alone      what can be done with no other exposures at all?

  python experiments/stripe82/sensitivity.py [part ...]        updates data/stripe82/sensitivity.json
"""

import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import WORKERS, fewstar, load, path

from pybast import Hyper, Tie, fit_hyper, metrics

FREE = ("amp", "scale", "jitter", "amp_spread", "err_scale", "plate_sd", "extra_sd")
START = dict(amp=(0.02, 0.02), scale=(200.0, 400.0), jitter=(0.01, 0.01), amp_spread=0.4, plate_sd=(float("inf"), 0.03), extra_sd=0.004, p_out=0.02, sig_out=0.2)
MAIN = "joint + plate prior"
exposures = lambda F: [(f["p"], f["u"], f["S"], f["center"], f["extra"]) for f in F]
slim = lambda T: {m: ({n: {k: v for k, v in r.items() if k != "sums"} for n, r in rows.items()} if m != "info" else rows) for m, rows in T.items()}


def _fit(args):
    ex, start = args
    return fit_hyper(ex, start, free=FREE, workers=1).hyper


def training(train, test, H, draws=((10, 18), (40, 8))):
    """Every draw is a different random set of training exposures. Fewer ties per frame than in the main test, since the sets matter more."""
    sets = [(n, s) for n, k in draws for s in range(k)]
    with Pool(WORKERS) as p:
        hypers = p.map(_fit, [(exposures(fewstar.subset(train, n, 100 + s)), Hyper(**START, family="exp")) for n, s in sets], chunksize=1)
    T = fewstar.score(test, {MAIN: H[MAIN], **{f"{n} {s}": h for (n, s), h in zip(sets, hypers, strict=True)}}, None, WORKERS, reps=2)
    out = {}
    for n, k in draws:
        r = np.array([[T[f"{n} {s}"][N]["ratio"] for N in fewstar.NS] for s in range(k)])
        w = np.array([[T[f"{n} {s}"][N]["rms"] / T[MAIN][N]["rms"] - 1 for N in fewstar.NS] for s in range(k)])
        i = fewstar.NS.index(5)
        out[n] = dict(draws=k, mean=float(r[:, i].mean()), sd=float(r[:, i].std(ddof=1)), lo=float(r[:, i].min()), hi=float(r[:, i].max()), worse=float(w.mean(0).max()), worst=float(w.max()))
        print(n, "training exposures, ratio with 5 stars:", out[n])
    return out


def kernel(train, test, H):
    ex = exposures(train)
    ours = {MAIN: H[MAIN], **{f: fit_hyper(ex, Hyper(**START, family=f), free=FREE, workers=WORKERS).hyper for f in ("matern32", "curlfree")}}
    out = dict(ours=slim(fewstar.score(test, ours, None, WORKERS)))
    bare = [dict(f, extra=np.zeros((len(f["p"]), 0))) for f in test]
    h = fit_hyper(exposures([dict(f, extra=np.zeros((len(f["p"]), 0))) for f in train]), Hyper(**START, family="exp"), free=FREE, workers=WORKERS).hyper
    out["no color"] = slim(fewstar.score(bare, {MAIN: h}, None, WORKERS))
    for shape in ("M32", "exp"):  # with the Matern kernel, the version tuned at each N is in the main test already
        R = fewstar.learn_rivals(train, WORKERS, shape=shape, local=False, chosen=True, tuned=shape == "exp")
        out[f"rival {shape}"] = slim(fewstar.score(test, {MAIN: H[MAIN]}, R, WORKERS))
    return out


def _hull(args):
    f, h, seed = args
    rng, out = np.random.default_rng([seed, 5]), {}
    for N in (4, 5, 8, 20):
        z, far = [], []
        for _ in range(6):
            k = rng.permutation(len(f["star"]))
            a, b = k[:N], k[N:][f["clean"][k[N:]]]
            mu, C = Tie(f["p"][a], f["u"][a], f["S"][a], h, center=f["center"], extra=f["extra"][a]).predict(f["p"][b], f["S"][b], extra=f["extra"][b])
            z.append(metrics.whiten(f["u"][b] - mu, C)), far.append(Delaunay(f["p"][a]).find_simplex(f["p"][b]) < 0)
        out[N] = np.concatenate(z), np.concatenate(far)
    # the amplitude of this exposure's distortion relative to the typical one, from all its stars
    T = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"])
    return out, float(sum(w * s.f for w, s in zip(T.weights, T.states, strict=True)))


def hull(train, test, H):
    with Pool(WORKERS) as p:
        R = p.map(_hull, [(f, H[MAIN], i) for i, f in enumerate(test)], chunksize=2)
    out = dict(hull={}, strength={})
    for N in R[0][0]:
        z, far = (np.concatenate([r[N][i] for r, _ in R]) for i in (0, 1))
        out["hull"][N] = dict(outside=float(far.mean()), ratio_outside=metrics.error_ratio(z[far]), ratio_inside=metrics.error_ratio(z[~far]))
    amp = np.array([a for _, a in R])
    edges = np.quantile(amp, np.linspace(0, 1, 6))
    for q in range(5):
        k = np.flatnonzero((amp >= edges[q]) & (amp <= edges[q + 1]))
        out["strength"][q] = dict(amp=float(amp[k].mean()), ratio=metrics.error_ratio(np.concatenate([R[i][0][5][0] for i in k])))
    print(json.dumps(out, indent=1))
    return out


def _alone(args):
    """An exposure with no others to learn from: an affine fit to N bright stars, its error from their own scatter, and Student's t.
    Bright stars only, as references and as targets, so that one noise level for all is a fair assumption. Our tie gets the same stars."""
    f, h, seed = args
    rng, out = np.random.default_rng([seed, 6]), {}
    good = np.flatnonzero(np.sqrt(np.einsum("nii->n", f["S"]) / 2) < 0.010)
    for N in (4, 5, 6, 8, 12, 20):
        rows = []
        for _ in range(6):
            k = rng.permutation(good)
            a, b = k[:N], k[N:][f["clean"][k[N:]]]
            if len(k) < N or len(b) == 0:
                continue
            X, Y = (np.c_[np.ones(len(j)), f["p"][j] / 300] for j in (a, b))
            c, G = np.linalg.lstsq(X, f["u"][a], rcond=None)[0], np.linalg.pinv(X.T @ X)
            s = np.sqrt(((f["u"][a] - X @ c) ** 2).sum() / (2 * N - 6))  # one noise level for both coordinates
            w = s * np.sqrt(1 + np.einsum("ni,ij,nj->n", Y, G, Y))
            mu, C = Tie(f["p"][a], f["u"][a], f["S"][a], h, center=f["center"], extra=f["extra"][a]).predict(f["p"][b], f["S"][b], extra=f["extra"][b])
            for j in (0, 1):
                rows.append(np.c_[(f["u"][b] - Y @ c)[:, j], w, (f["u"][b] - mu)[:, j], np.sqrt(C[:, j, j])])
        out[N] = np.concatenate(rows) if rows else np.zeros((0, 4))
    return out


def alone(train, test, H):
    with Pool(WORKERS) as p:
        R = p.map(_alone, [(f, H[MAIN], i) for i, f in enumerate(test)], chunksize=2)
    out = {}
    for N in R[0]:
        e, w, eo, wo = np.concatenate([r[N] for r in R]).T
        t68, t95 = (t.ppf(0.5 + q / 2, 2 * N - 6) for q in (0.6827, 0.9545))
        out[N] = dict(cov68=float(np.mean(np.abs(e) < t68 * w)), cov95=float(np.mean(np.abs(e) < t95 * w)), half95=float(1e3 * np.median(t95 * w)), naive95=float(np.mean(np.abs(e) < 2 * w)), ours68=float(np.mean(np.abs(eo) < wo)), ours95=float(np.mean(np.abs(eo) < 2 * wo)), ours_half95=float(1e3 * np.median(2 * wo)))
        v = out[N]
        print(f"N={N:2d} from the fit alone: coverage {100 * v['cov68']:.1f}/{100 * v['cov95']:.1f}% (with 2 sigma instead of t: {100 * v['naive95']:.1f}%), half-width of the 95% interval {v['half95']:.0f} mas; our tie {100 * v['ours68']:.1f}/{100 * v['ours95']:.1f}%, {v['ours_half95']:.0f} mas")
    return out


def main(parts):
    train, test = fewstar.subset(load("train"), 160, 1), fewstar.subset(load("test"), 160, 2)
    H = pickle.load(open(path("hyper.pkl"), "rb"))
    with Pool(WORKERS) as p:
        for f, c in zip(test, p.map(fewstar._clean, [(f, H[MAIN]) for f in test], chunksize=4), strict=True):
            f["clean"] = c
    file = path("sensitivity.json")
    out = json.load(open(file)) if file.exists() else {}
    for name in parts:
        t0 = time.time()
        r = {"training": training, "kernel": kernel, "hull": hull, "alone": alone}[name](load("train") if name == "training" else train, test, H)
        out.update(r if name == "hull" else {name: r})
        json.dump(out, open(file, "w"), indent=1)
        print(f"[{name}: {time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main(sys.argv[1:] or ["training", "kernel", "hull", "alone"])
