"""Are the errors honest? Simulated exposures from very few to many reference stars.

Three worlds:
  model     distortion drawn from the assumed kernel, hyperparameters known
  screen    distortion from a curl-free random phase screen that is not one of our kernels; hyperparameters learned from training exposures,
            except the size of bad stars' errors, which is given
  outliers  as `screen`, with 3% of the reference stars wrong by about 0.3 arcsec

Every method is given the same exposures and is scored on what it says about a bright star it has not used: the error is the star's
measured offset minus the prediction, and the predicted error includes the star's own 3 mas centroid error and the method's own extra
scatter. For the model without distortion that scatter is what stands in for the distortion. The rival recipe, a polynomial fitted first
and then a Gaussian process on its residuals, is the one in experiments/baselines, tuned on the same training exposures. Usage: python experiments/simulations/run.py [world ...]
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

from pybast import Hyper, Tie, fit_hyper, metrics, simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fewstar

OUT = Path(__file__).resolve().parents[2] / "data" / "simulations"
WORKERS = int(os.environ.get("WORKERS", 14))
TRUE = Hyper(amp=(0.02, 0.02), scale=(300.0, 300.0), jitter=(0.004, 0.004), amp_spread=0.5, plate_sd=(0.10, 0.04))
NS = (3, 4, 5, 6, 8, 12, 20, 40, 100, 300)
QUERY = 10
METHODS = ("fit_then_gp", "fit_then_gp tuned", "no distortion", "joint", "joint + plate prior")
NEEDS_NO_AFFINE = ("joint + plate prior", "fit_then_gp tuned")  # the only ones that can work with three stars


def exposure(world, n, rng):
    h = replace(TRUE, p_out=0.03, sig_out=0.3) if world == "outliers" else TRUE
    d = None if world == "model" else simulate.turbulence(0.02 * np.exp(0.5 * rng.normal()), rng, inner=500.0)  # correlation falls to 1/e at about 280 arcsec
    return simulate.exposure(n, h, rng, distortion=d)


def one(args):
    world, n, k, hyper = args
    rng = np.random.default_rng([{"model": 1, "screen": 2, "outliers": 3}[world], n, k])
    xy, u, S, truth, _ = exposure(world, n + QUERY, rng)
    q, t, xy, u, S = xy[:QUERY], truth[:QUERY], xy[QUERY:], u[QUERY:], S[QUERY:]
    Sq = np.full((QUERY, 2), 0.003**2)
    t = t + rng.normal(size=t.shape) * np.sqrt(Sq + np.square(TRUE.jitter))
    out = {}
    for m in METHODS:
        if n < 4 and m not in NEEDS_NO_AFFINE:
            continue
        if m.startswith("fit"):
            import methods as M

            R = hyper["rivals"]
            mu, C = M.predict_star(M.fit_then_gp, dict(xy=xy, u=u, S=S), q, Sq[:, :, None] * np.eye(2), R["fit_then_gp"] if m == "fit_then_gp" else R[m, min(n, 40)])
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
        nod = fit_hyper(train, TRUE.without_distortion().flat(), free=("jitter",), robust=False, workers=WORKERS).hyper
    else:
        start = Hyper(amp=(0.03, 0.03), scale=(200.0, 200.0), jitter=(0.008, 0.008), amp_spread=0.3, plate_sd=(0.3, 0.1), p_out=0.02 if rb else 0.0)
        full = fit_hyper(train, start, robust=rb, workers=WORKERS).hyper
        nod = fit_hyper(train, replace(full.without_distortion().flat()), free=("jitter",), robust=rb, workers=WORKERS).hyper
    R = fewstar.learn_rivals([dict(p=e[0], u=e[1], S=e[2], G=np.full(len(e[0]), 18.0)) for e in train], WORKERS, clip=5.0 if rb else None, local=False, err_scale=1.0)
    return {"joint + plate prior": full, "joint": full.flat(), "no distortion": nod, "rivals": R}


def main(worlds):
    OUT.mkdir(parents=True, exist_ok=True)
    for w in worlds:
        t0 = time.time()
        hyper = learn(w)
        jobs = [(w, n, k, hyper) for n in NS for k in range(600 if n <= 40 else 150)]
        with Pool(WORKERS) as p:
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
