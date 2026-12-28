"""A Rubin-like stack: 30 s visits over ten years, Gaia stars plus three times as many fainter ones, turbulence from a random phase screen.

The distortion is not drawn from the tie's kernel, and the hyperparameters are learned from the simulated data, as they would be for real.
Five solutions of the same data are compared; see common.py. "repeated" is the sequential one with its last two steps done five times.
The only errors that visits share here are those of the Gaia stars; the blocks, seasons and constant offsets found in DECam are left out.
Usage: python experiments/dense/simulate_rubin.py [visits] [seed]      writes data/simulations/rubin_<visits>_<seed>.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from common import WIDE, joint, learn, sequential, tie_then_fit

from pybast import Hyper, geometry, metrics, simulate

OUT = Path(__file__).resolve().parents[2] / "data" / "simulations"
RA0, DEC0, SIZE = 150.0, -30.0, 900.0  # a 15 arcmin patch
INF = float("inf")


def centroid(mag):
    """Per-visit centroid error (arcsec): photon noise for a 0.7 arcsec image with 5-sigma depth r = 24.4, and a 2 mas floor."""
    snr = 5 * 10 ** (0.4 * (24.4 - mag))
    return np.hypot(0.3 / snr, 0.002)


def main(visits=100, seed=1):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    area = (SIZE / 60) ** 2
    n_gaia, n_faint = rng.poisson(0.9 * area), rng.poisson(3.0 * area)
    mag = np.r_[rng.triangular(17, 20.5, 20.8, n_gaia), 20.8 + 2.9 * np.sqrt(rng.random(n_faint))]
    n = len(mag)
    pos = (rng.random((n, 2)) - 0.5) * SIZE
    ra, dec = geometry.deproject(pos, RA0, DEC0)
    known = np.arange(n) < n_gaia
    sd = np.where(known[:, None], np.outer(0.05 + 0.6 * 10 ** (0.35 * (mag - 20.5)), [0.8, 0.7, 1.0, 1.0, 0.9]), np.sqrt(np.diag(WIDE)))
    prior_cov = np.einsum("si,ij->sij", sd**2, np.eye(5))
    true = rng.normal(size=(n, 5)) * np.minimum(sd, [40, 40, 0.5, 8, 8])
    exposures = []
    for mjd in np.sort(rng.uniform(61000, 61000 + 3652, visits)):
        screen = simulate.turbulence(0.018 * np.exp(0.4 * rng.normal()), rng, outer=3000.0, inner=600.0)  # correlation falls to 1/e at about 6 arcmin
        up = rng.random(n) < 0.93
        s = np.flatnonzero(up)
        p = pos[s]
        A = geometry.motion_design(ra[s], dec[s], np.full(len(s), mjd))
        sc = centroid(mag[s]) * np.exp(0.15 * rng.normal())
        plate = np.c_[np.ones(len(s)), p / 300] @ (rng.normal(size=(3, 2)) * [[0.05], [0.02], [0.02]])
        y = np.einsum("nij,nj->ni", A, true[s]) / 1e3 - screen(p) - plate + rng.normal(size=(len(s), 2)) * np.hypot(sc, 0.002)[:, None]
        exposures.append(dict(star=s, p=p, y=y, S=(sc**2)[:, None, None] * np.eye(2), mjd=mjd))
    print(f"{n_gaia} Gaia stars, {n_faint} fainter, {visits} visits [{time.time() - t0:.0f} s]")
    start = Hyper(amp=(0.015, 0.015), scale=(300.0, 300.0), jitter=(0.003, 0.003), amp_spread=0.4, plate_sd=(INF, INF), p_out=0.0, family="curlfree")
    h = learn(exposures, ra, dec, prior_cov, known, start, ("amp", "scale", "jitter", "amp_spread"), robust=False)
    plain = learn(exposures, ra, dec, prior_cov, known, h.without_distortion(), ("jitter",), robust=False)
    print(f"learned {h} [{time.time() - t0:.0f} s]")
    res = {}
    for name, hy in (("plain", plain), ("tied", h)):
        *res[name], amps = tie_then_fit(exposures, ra, dec, prior_cov, known, hy)
        print(f"{name} done [{time.time() - t0:.0f} s]")
    for name, k in (("sequential", 1), ("repeated", 5)):
        res[name] = sequential(exposures, ra, dec, prior_cov, h, plain, rounds=k)
        print(f"{name} done [{time.time() - t0:.0f} s]")
    res["joint"] = joint(exposures, ra, dec, prior_cov, h, amps)
    print(f"joint done [{time.time() - t0:.0f} s]\n\nfaint stars (no Gaia prior): rms proper-motion error (mas/yr), its error ratio, and that of all five parameters")
    out = {}
    for lo, hi in ((20.8, 21.8), (21.8, 22.8), (22.8, 23.7)):
        k = ~known & (mag >= lo) & (mag < hi)
        row = {}
        for name, (par, cov) in res.items():
            g = k & np.isfinite(par[:, 0])
            e = par[g] - true[g]
            z = np.concatenate([np.linalg.solve(np.linalg.cholesky(cov[g]), e[..., None])[..., 0]])
            row[name] = dict(n=int(g.sum()), pm=float(np.sqrt(np.mean(e[:, 3:] ** 2))), pm_err=float(np.sqrt(np.mean(cov[g][:, [3, 4], [3, 4]]))), ratio=metrics.error_ratio(metrics.whiten(e[:, 3:], cov[g][:, 3:, 3:])), ratio_all=metrics.error_ratio(z))
        out[f"{lo}-{hi}"] = row
        print(f"r={lo}-{hi}: n={row['joint']['n']:4d}  " + "  ".join(f"{m}: pm {v['pm']:.3f} (quoted {v['pm_err']:.3f}) ratio {v['ratio']:.2f}, all five {v['ratio_all']:.2f}" for m, v in row.items()))
    json.dump(dict(visits=visits, seed=seed, n_gaia=int(n_gaia), n_faint=int(n_faint), hyper=repr(h), table=out), open(OUT / f"rubin_{visits}_{seed}.json", "w"), indent=1)


def pooled(visits=150):
    """All stacks with this many visits together: mean square errors and ratios over all their stars, with standard errors from the scatter
    between stacks."""
    D = [json.load(open(f)) for f in sorted(OUT.glob(f"rubin_{visits}_*.json"))]
    out = {}
    for b in D[0]["table"]:
        out[b] = {}
        for m in D[0]["table"][b]:
            r = [d["table"][b][m] for d in D]
            n = np.array([x["n"] for x in r], float)
            out[b][m] = dict(n=int(n.sum()))
            for q in ("pm", "pm_err", "ratio", "ratio_all"):
                v = np.array([x[q] for x in r])
                out[b][m][q], out[b][m][q + "_se"] = float(np.sqrt((n * v**2).sum() / n.sum())), float(v.std(ddof=1) / np.sqrt(len(v)))
            v = np.array([x["pm"] / d["table"][b]["joint"]["pm"] for x, d in zip(r, D, strict=True)])
            out[b][m]["over_joint"], out[b][m]["over_joint_se"] = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    return dict(visits=visits, stacks=len(D), n_gaia=float(np.mean([d["n_gaia"] for d in D])), n_faint=float(np.mean([d["n_faint"] for d in D])), table=out)


if __name__ == "__main__":
    main(*(int(v) for v in sys.argv[1:]))
