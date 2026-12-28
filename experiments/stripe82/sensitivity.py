"""How many training exposures are enough, does the kernel matter, and are the errors still right outside the area that the reference stars
cover? The few-star test of our tie, varied.

  python experiments/stripe82/sensitivity.py        writes data/stripe82/sensitivity.json
"""

import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import WORKERS, fewstar, load, path

from pybast import Hyper, Tie, fit_hyper, metrics

SETS = [("exp", 10), ("exp", 20), ("exp", 40), ("exp", 160), ("matern32", 160), ("curlfree", 160)]


def _hull(args):
    """Whitened residuals of a frame's stars, for ties to N random others, and whether each star lies outside their convex hull."""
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
    return out


def hull(test):
    h = pickle.load(open(path("hyper.pkl"), "rb"))["joint + plate prior"]
    with Pool(WORKERS) as p:
        R = p.map(_hull, [(f, h, i) for i, f in enumerate(test)], chunksize=2)
    out = {}
    for N in R[0]:
        z, far = (np.concatenate([r[N][i] for r in R]) for i in (0, 1))
        out[N] = dict(outside=float(far.mean()), ratio_outside=metrics.error_ratio(z[far]), ratio_inside=metrics.error_ratio(z[~far]))
        print(f"N={N}: {100 * far.mean():.0f}% of test stars outside the hull; error ratio outside {out[N]['ratio_outside']:.2f}, inside {out[N]['ratio_inside']:.2f}")
    return out


def main():
    train, test = load("train"), fewstar.subset(load("test"), 160, 2)
    H = {}
    for fam, n in SETS:
        start = Hyper(amp=(0.02, 0.02), scale=(200.0, 400.0), jitter=(0.01, 0.01), amp_spread=0.4, plate_sd=(float("inf"), 0.03), extra_sd=0.004, p_out=0.02, sig_out=0.2, family=fam)
        ex = [(f["p"], f["u"], f["S"], f["center"], f["extra"]) for f in fewstar.subset(train, n, 1)]
        H[f"{fam} {n}"] = fit_hyper(ex, start, free=("amp", "scale", "jitter", "amp_spread", "err_scale", "plate_sd", "extra_sd"), workers=WORKERS).hyper
        print(fam, n, H[f"{fam} {n}"])
    H["joint + plate prior"] = H["exp 160"]  # decides which stars are bad, as in the main test
    t = fewstar.score(test, H, None, WORKERS)
    for m in t:
        if m != "info":
            for r in t[m].values():
                r.pop("sums")
    t["hull"] = hull(test)  # score() has marked the stars that are not blunders
    json.dump(t, open(path("sensitivity.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
