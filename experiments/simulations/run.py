"""Are the errors honest? Simulated exposures from very few to many reference stars.

Three worlds:
  model     distortion drawn from the assumed kernel, hyperparameters known
  screen    distortion from a curl-free random phase screen that is not one of our kernels; hyperparameters learned from training exposures
  outliers  as `screen`, with 3% of the reference stars wrong by about 0.3 arcsec

Every method is given the same exposures and is scored on what it says about a bright star it has not used: the error is the star's
measured offset minus the prediction, and the predicted error includes the star's own 3 mas centroid error and the method's own extra
scatter. For the model without distortion that scatter is what stands in for the distortion. Usage: python experiments/simulations/run.py [world ...]
Writes data/simulations/<world>.json, read by the figure script.
"""

import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from pybast import Hyper, Tie, fit_hyper, kernels, metrics, simulate

OUT = Path(__file__).resolve().parents[2] / "data" / "simulations"
TRUE = Hyper(amp=(0.02, 0.02), scale=(300.0, 300.0), jitter=(0.004, 0.004), amp_spread=0.5, plate_sd=(0.10, 0.04))
NS = (3, 4, 5, 6, 8, 12, 20, 40, 100, 300)
QUERY = 10
METHODS = ("frozen", "no distortion", "joint", "joint + plate prior")


def exposure(world, n, rng):
    h = replace(TRUE, p_out=0.03, sig_out=0.3) if world == "outliers" else TRUE
    d = None if world == "model" else simulate.turbulence(0.02 * np.exp(0.5 * rng.normal()), rng)
    return simulate.exposure(n, h, rng, distortion=d)


def frozen(xy, u, S, h, q):
    """Polynomial fitted first and frozen, then a Gaussian process on the residuals; error from the process alone."""
    V = kernels.cov(xy, xy, h) + np.kron(np.eye(len(xy)), np.diag(np.square(h.jitter)))
    i = np.arange(len(xy))
    for a in (0, 1):
        for b in (0, 1):
            V[2 * i + a, 2 * i + b] += S[:, a, b]
    X, Xq = np.c_[np.ones(len(xy)), xy / 300.0], np.c_[np.ones(len(q)), q / 300.0]
    w = 1 / np.sqrt(S[:, 0, 0] + h.jitter[0] ** 2)
    b = np.linalg.lstsq(X * w[:, None], u * w[:, None], rcond=None)[0]
    K = kernels.cov(q, xy, h)
    A = np.linalg.solve(V, K.T)
    C = kernels.cov(q, q, h) - K @ A
    j = np.arange(len(q))
    return Xq @ b + (A.T @ (u - X @ b).ravel()).reshape(-1, 2), np.stack([C[2 * j + a, 2 * j + c] for a in (0, 1) for c in (0, 1)], -1).reshape(-1, 2, 2)


def one(args):
    world, n, k, hyper = args
    rng = np.random.default_rng([{"model": 1, "screen": 2, "outliers": 3}[world], n, k])
    xy, u, S, truth, _ = exposure(world, n + QUERY, rng)
    q, t, xy, u, S = xy[:QUERY], truth[:QUERY], xy[QUERY:], u[QUERY:], S[QUERY:]
    Sq = np.full((QUERY, 2), 0.003**2)
    t = t + rng.normal(size=t.shape) * np.sqrt(Sq + np.square(TRUE.jitter))
    out = {}
    for m in METHODS:
        if n < 4 and m != "joint + plate prior":
            continue
        if m == "frozen":
            mu, C = frozen(xy, u, S, hyper["joint"], q)
            C = C + np.diag(np.square(hyper["joint"].jitter)) + Sq[:, :, None] * np.eye(2)
        else:
            mu, C = Tie(xy, u, S, hyper[m], center=(0, 0)).predict(q, Sq)
        out[m] = (t - mu, C)
    return n, out


def learn(world):
    train = [exposure(world, 40, np.random.default_rng([77, k])) for k in range(120)]
    train = [(e[0], e[1], e[2], np.zeros(2)) for e in train]
    rb = world == "outliers"
    if world == "model":
        full = TRUE
        nod = fit_hyper(train, TRUE.without_distortion().flat(), free=("jitter",), robust=False, workers=14).hyper
    else:
        start = Hyper(amp=(0.03, 0.03), scale=(200.0, 200.0), jitter=(0.008, 0.008), amp_spread=0.3, plate_sd=(0.3, 0.1), p_out=0.02 if rb else 0.0)
        full = fit_hyper(train, start, robust=rb, workers=14).hyper
        nod = fit_hyper(train, replace(full.without_distortion().flat()), free=("jitter",), robust=rb, workers=14).hyper
    return {"joint + plate prior": full, "joint": full.flat(), "no distortion": nod}


def main(worlds):
    OUT.mkdir(parents=True, exist_ok=True)
    for w in worlds:
        t0 = time.time()
        hyper = learn(w)
        jobs = [(w, n, k, hyper) for n in NS for k in range(600 if n <= 40 else 150)]
        with Pool(14) as p:
            res = p.map(one, jobs, chunksize=4)
        table = {m: {} for m in METHODS}
        for n in NS:
            rows = [o for a, o in res if a == n]
            for m in METHODS:
                g = [o[m] for o in rows if m in o]
                if not g:
                    continue
                s = metrics.summary(np.concatenate([x[0] for x in g]), np.concatenate([x[1] for x in g]))
                se = metrics.bootstrap(g, lambda e, C: np.array([metrics.error_ratio(metrics.whiten(e, C)), 1e3 * np.sqrt(np.mean(e**2))]), n=200)
                table[m][n] = {**s, "ratio_se": float(se[0]), "rms_se": float(se[1])}
        json.dump(dict(world=w, hyper={k: repr(v) for k, v in hyper.items()}, table=table), open(OUT / f"{w}.json", "w"), indent=1)
        print(f"\n{w} [{time.time() - t0:.0f} s]  error ratio / rms (mas)\n{'N':22s}" + "".join(f"{n:>13d}" for n in NS))
        for m in METHODS:
            print(f"{m:22s}" + "".join(f"{table[m][n]['ratio']:7.2f}/{table[m][n]['rms']:5.1f}" if n in table[m] else f"{'-':>13s}" for n in NS))


if __name__ == "__main__":
    main(sys.argv[1:] or ["model", "screen", "outliers"])
