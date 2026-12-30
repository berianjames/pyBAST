#!/usr/bin/env python
"""The brown dwarfs of Lang, Hogg, Jester & Rix (2009) once more: their motions and parallaxes from the same SDSS images, registered in other ways.

Lang et al. fitted a moving point source to all images of Stripe 82 at once, for 19 very red sources that a single image hardly shows. They took the
registration of the images from the survey, which they found to drift by about 10 mas/yr and did not correct. Here the positions of the same sources in the
single z-band images are tied to Gaia DR4 by the stars around them, by three routes: the survey's own calibration, affine ties, and our model. What is
right is known from DECam images of later years (decam.py), and for 15 of the 19 from other surveys (the compilation of Best et al., the UltracoolSheet).
Neither is used in the fits.

  python experiments/benchmark/fetch.py                     the SDSS positions
  python experiments/gaia/dr4.py sources lang00 ... lang18  the Gaia stars
  python experiments/benchmark/decam.py fetch solve         the motions from later images
  python experiments/benchmark/run.py prepare solve score   results/benchmark/motions.json
"""

import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "experiments" / "benchmark")]
import fetch
import record
from scipy.spatial import cKDTree

from pybast import Hyper, Tie, fit_hyper, geometry

DATA, GAIA = ROOT / "data" / "benchmark", ROOT / "data" / "gaia"
LITERATURE = Path(__file__).with_name("ultracool.tsv")
PIXEL = 0.396  # arcsec
EPOCH = 53000.0  # MJD of the positions of Lang et al.
COADD = 53450.0  # Lang et al. used the runs of the first co-addition, which ends before the supernova survey began in the fall of 2005
MIN_STARS, WORKERS = 20, int(os.environ.get("WORKERS", 10))
INF = float("inf")
START = Hyper(amp=(0.016, 0.021), scale=(150.0, 300.0), jitter=(0.006, 0.006), err_scale=1.1, amp_spread=0.33, plate_sd=(INF, 0.05), p_out=0.01, sig_out=0.2)
WAYS = "survey", "affine", "ours"


def reference(i):
    g = pd.read_parquet(GAIA / f"lang{i:02d}_sources.parquet")
    g = g[g.pmra_error.notna() & (g.ruwe < 1.4) & (g.ipd_frac_multi_peak <= 2) & g.phot_g_mean_mag.between(15, 20.7)]
    return {c: g[c].to_numpy(float) for c in g.columns if g[c].dtype.kind == "f"}


def frame(d, g, ra0, dec0):
    """One image: the source, and the Gaia stars around it, in arcsec from the source. None if there are too few stars, or if the image is not here."""
    f = DATA / "raw" / "stars" / f"{int(d.run):06d}_{int(d.camcol)}_{int(d.field):04d}.parquet"
    if not f.exists():
        return None
    q = pd.read_parquet(f)
    if len(q) < MIN_STARS:
        return None
    pos, Sa = geometry.at_epoch(g, d.mjd_z, ra0, dec0)
    seen = geometry.project(q.ra.to_numpy(), q.dec.to_numpy(), ra0, dec0)
    dist, m = cKDTree(pos).query(seen, distance_upper_bound=1.0)
    ok = np.isfinite(dist)
    ok &= ~pd.Series(np.where(ok, m, -np.arange(len(m)) - 1)).duplicated(keep=False).to_numpy()
    q, m, seen = q[ok], m[ok], seen[ok]
    if len(q) < MIN_STARS:
        return None
    x = np.c_[q.colc_z - d.colc_z, q.rowc_z - d.rowc_z]
    err = np.c_[q.colcErr_z, q.rowcErr_z]
    # from pixels to arcsec by the affine map of this image, which is free again in every tie; the source is at the origin
    w = 1 / np.hypot(np.sqrt((err**2).mean(1)) * PIXEL, 0.02)
    for _ in range(4):
        J, t = geometry.linear_map(*x.T, pos[m], w)
        r = np.hypot(*(pos[m] - x @ J.T - t).T)
        w = np.where(r < 0.25, 1 / np.hypot(np.sqrt((err**2).mean(1)) * PIXEL, 0.02), 1e-6)
    good = r < 0.6
    S = np.einsum("ij,nj,kj->nik", J, err**2, J)
    return dict(p=(x @ J.T)[good], u=(pos[m] - x @ J.T)[good], Sb=S[good], Sa=Sa[m][good], survey=(pos[m] - seen)[good], mjd=float(d.mjd_z), run=int(d.run),
                source=geometry.project(np.array([d.ra]), np.array([d.dec]), ra0, dec0)[0], Ss=J @ np.diag([d.colcErr_z**2, d.rowcErr_z**2]) @ J.T)


def prepare():
    out = []
    for i, q in enumerate(fetch.sources().itertuples(index=False)):
        path = DATA / "raw" / f"source_{q.name}.csv"
        if not path.exists():
            print(f"{q.name}: not here yet")
            continue
        s, g = fetch.on_track(pd.read_csv(path), q), reference(i)
        f = [v for d in s.itertuples(index=False) if (v := frame(d, g, q.ra, q.dec)) is not None]
        if not f:
            print(f"{q.name}: no images yet")
            continue
        for v in f:
            v.update(name=q.name, i=i)
        out += f
        print(f"{q.name}: {len(s)} detections, {len(f)} images with {np.median([len(v['p']) for v in f]):.0f} stars, z = {s.psfMag_z.median():.2f}, {2000 + (min(v['mjd'] for v in f) - 51544.5) / 365.25:.1f} to {2000 + (max(v['mjd'] for v in f) - 51544.5) / 365.25:.1f}")
    pickle.dump(out, open(DATA / "frames.pkl", "wb"))


def _one(a):
    """Position of the source on the DR4 frame in one image, by each route, and its covariance."""
    v, h = a
    n = len(v["p"])
    S = v["Sb"] * h.err_scale**2 + v["Sa"]
    T = Tie(v["p"], v["u"], v["Sb"] + v["Sa"], h)
    m, C = T.predict(np.zeros((1, 2)))
    B = np.c_[np.ones(n), v["p"]]
    w = 1 / (np.einsum("nii->n", S) / 2 + 0.03**2)
    r = v["u"] - B @ np.linalg.lstsq(B * np.sqrt(w)[:, None], v["u"] * np.sqrt(w)[:, None], rcond=None)[0]
    w = w * (np.hypot(*r.T) < 0.2)
    P = np.linalg.inv(B.T @ (w[:, None] * B))
    c = P @ (B.T @ (w[:, None] * v["u"]))
    r = v["u"] - B @ c
    s2 = (w[:, None] * r**2).sum(0) / (np.count_nonzero(w) - 3)
    centroid = v["Ss"] * h.err_scale**2
    return dict(ours=(m[0], C[0] + centroid), affine=(c[0], np.diag(P[0, 0] * s2) + centroid), survey=(v["source"], centroid))


def fit(y, V, mjd, ra, dec):
    """Position, parallax and motion; images more than four standard deviations off are left out. If the errors are too small for the scatter they are scaled up."""
    A = geometry.motion_design(np.full(len(y), ra), np.full(len(y), dec), mjd, EPOCH)
    k = np.ones(len(y), bool)
    for _ in range(6):
        W = np.linalg.inv(V)
        P = np.linalg.inv(np.einsum("nai,nab,nbj->ij", A[k], W[k], A[k]))
        x = P @ np.einsum("nai,nab,nb->i", A[k], W[k], y[k])
        r = y - A @ x
        z = np.einsum("na,nab,nb->n", r, W, r)
        scale = max(1.0, z[k].sum() / (2 * k.sum() - 5))
        k = z < 16 * scale
    return dict(parallax=1e3 * x[2], motion=1e3 * x[3:], cov=(1e6 * scale * P[2:, 2:]), images=int(k.sum()), chi2=float(z[k].sum() / (2 * k.sum() - 5)))


def solve():
    F = pickle.load(open(DATA / "frames.pkl", "rb"))
    some = F[:: max(1, len(F) // 200)]
    h = fit_hyper([(v["p"], v["u"], v["Sb"] + v["Sa"]) for v in some], START, free=("amp", "scale", "jitter", "amp_spread", "err_scale"), workers=WORKERS).hyper
    print(h)
    with Pool(WORKERS) as p:
        R = p.map(_one, [(v, h) for v in F], chunksize=8)
    out, t = {}, fetch.sources().set_index("name")
    for name in dict.fromkeys(v["name"] for v in F):
        k = [j for j, v in enumerate(F) if v["name"] == name]
        mjd, q = np.array([F[j]["mjd"] for j in k]), t.loc[name]
        out[name] = {}
        for span, use in (("coadd", mjd < COADD), ("all", mjd < INF)):
            if use.sum() >= 6:
                out[name][span] = {w: fit(np.array([R[j][w][0] for j in k])[use], np.array([R[j][w][1] for j in k])[use], mjd[use], q.ra, q.dec) for w in WAYS} | dict(first=float(mjd[use].min()), last=float(mjd[use].max()))
    pickle.dump(dict(fits=out, hyper=h), open(DATA / "fits.pkl", "wb"))
    for name, v in out.items():
        q = t.loc[name]
        print(name, f"Lang {1e3 * q.pmra:+.0f} ± {1e3 * q.pmra_err:.0f}, {1e3 * q.pmdec:+.0f} ± {1e3 * q.pmdec_err:.0f};", "; ".join(f"{s} {w} {v[s][w]['motion'][0]:+.1f} ± {v[s][w]['cov'][1, 1] ** 0.5:.1f}, {v[s][w]['motion'][1]:+.1f} ± {v[s][w]['cov'][2, 2] ** 0.5:.1f} ({v[s][w]['images']})" for s in v for w in ("survey", "ours")))


def in_dr4(i, q):
    """What Gaia DR4 says about a source itself, if it is there: within an arcsecond of where its motion puts it."""
    g = pd.read_parquet(GAIA / f"lang{i:02d}_sources.parquet")
    g = g[g.pmra_error.notna()]
    yr = float(g.ref_epoch.iloc[0]) - (2000 + (EPOCH - 51544.5) / 365.25)
    d = geometry.project(g.ra.to_numpy(), g.dec.to_numpy(), q.ra, q.dec) - np.array([q.pmra, q.pmdec]) * yr
    k = int(np.argmin(np.hypot(*d.T)))
    if np.hypot(*d[k]) > 1.0:
        return None
    s = g.iloc[k]
    return dict(motion=[s.pmra, s.pmdec], errors=[s.pmra_error, s.pmdec_error], parallax=s.parallax, parallax_error=s.parallax_error, G=s.phot_g_mean_mag)


def score():
    """Against motions that owe nothing to these images: those from DECam images of later years (decam.py), and those that other surveys have published."""
    D = pickle.load(open(DATA / "fits.pkl", "rb"))["fits"]
    t = fetch.sources().set_index("name")
    lit = pd.read_csv(LITERATURE, sep="\t", comment="#").set_index("name")
    later = {n: v for n, v in record.load("benchmark/decam")["sources"].items()}
    truths = {"decam": {n: (np.array(v["motion"], float), np.array(v["errors"], float)[1:]) for n, v in later.items()},
              "literature": {n: (lit.loc[n, ["pmra", "pmdec"]].to_numpy(float), lit.loc[n, ["pmra_err", "pmdec_err"]].to_numpy(float)) for n in lit.index}}
    out = {}
    for truth, T in truths.items():
        names = [n for n in t.index if n in T and n in D and "coadd" in D[n]]
        true, et = np.array([T[n][0] for n in names]), np.array([T[n][1] for n in names])

        def against(x, e, true=true, et=et):
            d, s = x - true, np.hypot(e, et)
            w = 1 / s**2
            return dict(rms=float(np.sqrt(np.mean(d**2))), robust=float(1.4826 * np.median(np.abs(d))), ratio=float(np.sqrt(np.mean((d / s) ** 2))), offset=(w * d).sum(0) / w.sum(0), offset_se=w.sum(0) ** -0.5, error=float(np.median(e)))

        o = dict(objects=len(names), names=names, error=float(np.median(et)), lang=against(1e3 * t.loc[names, ["pmra", "pmdec"]].to_numpy(), 1e3 * t.loc[names, ["pmra_err", "pmdec_err"]].to_numpy()))
        for span in ("coadd", "all"):
            for w in WAYS:
                o[f"{w}, {span}"] = against(np.array([D[n][span][w]["motion"] for n in names]), np.array([np.sqrt(np.diag(D[n][span][w]["cov"]))[1:] for n in names]))
        out[truth] = o
        print(f"{len(names)} sources with a motion from {truth}, known to {o['error']:.1f} mas/yr (median)")
        for k, v in o.items():
            if isinstance(v, dict):
                print(f"  {k:16s} own error {v['error']:5.1f}   rms {v['rms']:5.1f}   from the median {v['robust']:5.1f}   error ratio {v['ratio']:.2f}   mean offset {v['offset'][0]:+.1f} ± {v['offset_se'][0]:.1f}, {v['offset'][1]:+.1f} ± {v['offset_se'][1]:.1f}")
    F = pickle.load(open(DATA / "frames.pkl", "rb"))
    count = {n: [v for v in F if v["name"] == n] for n in D}
    sources = {n: dict({s: {w: dict(parallax=v[s][w]["parallax"], motion=v[s][w]["motion"], errors=np.sqrt(np.diag(v[s][w]["cov"])), images=v[s][w]["images"]) for w in WAYS} for s in v}, stars=float(np.median([len(f["p"]) for f in count[n]])), images=len(count[n]),
                       z=float(fetch.on_track(pd.read_csv(DATA / "raw" / f"source_{n}.csv"), next(q for q in fetch.sources().itertuples(index=False) if q.name == n)).psfMag_z.median()),
                       lang=dict(motion=1e3 * t.loc[n, ["pmra", "pmdec"]].to_numpy(float), errors=1e3 * t.loc[n, ["pmra_err", "pmdec_err"]].to_numpy(float), parallax=1e3 * float(t.parallax[n]), parallax_error=1e3 * float(t.parallax_err[n])),
                       literature=dict(motion=truths["literature"][n][0], errors=truths["literature"][n][1], source=lit.source[n], parallax=float(lit.parallax[n]), parallax_error=float(lit.parallax_err[n])) if n in truths["literature"] else None) for n, v in D.items()}
    for i, q in enumerate(fetch.sources().itertuples(index=False)):
        if q.name in sources:
            sources[q.name].update(dr4=in_dr4(i, q), decam=later.get(q.name))
    years = [2000 + (f["mjd"] - 51544.5) / 365.25 for f in F]
    record.save("benchmark/motions", dict(score=out, sources=sources, images=len(F), first=min(years), last=max(years), few=min(v["images"] for v in sources.values()), many=max(v["images"] for v in sources.values())),
                [DATA / "frames.pkl", LITERATURE, fetch.TABLE, record.RESULTS / "benchmark" / "decam.json"], dict(coadd=COADD, min_stars=MIN_STARS))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        dict(prepare=prepare, solve=solve, score=score)[step]()
