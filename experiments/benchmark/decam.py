#!/usr/bin/env python
"""The brown dwarfs of Lang et al. (2009) in DECam images of later years: motions that owe nothing to the images of SDSS, to test those that do.

  python experiments/benchmark/decam.py fetch      the detector with the source, in the z band, on up to five nights a year: data/zoom/<source>_*.fits.fz
  python experiments/benchmark/decam.py solve      each image tied to Gaia DR4, and the motion of the source: results/benchmark/decam.json

The images are public, from NOIRLab's archive. Which detector a source falls on follows from where the telescope pointed (decam_layout.json: the offsets of the
detectors, in degrees on the sky, read from the header of one image).
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / x) for x in ("benchmark", "decam", "")]  # this folder first: run.py and fetch.py exist in both
import record
import run
import zoom_fetch
from zoom import SITE, centroid, load

from pybast import Hyper, Tie, fit_hyper, geometry, refraction

LAYOUT = {int(k): v for k, v in json.loads(Path(__file__).with_name("decam_layout.json").read_text()).items()}
BAND, PER_YEAR, MARGIN, SHORTEST = "z", 5, (0.140, 0.066), 60.0  # half the size of a detector less a border, in degrees along RA and Dec
WORKERS, SCALE, INF = 8, 0.263, float("inf")
LEAST = 4  # images of a source


def short(name):
    return name[:5] + name[10:15]


def listing(q):
    """Exposures whose pointing puts the source on a detector."""
    f = zoom_fetch.OUT / f"{short(q.name)}_archive.csv"
    if not f.exists():
        c = 1.1 / np.cos(np.radians(q.dec))
        for k in range(8):
            try:
                r = requests.post(zoom_fetch.API + "adv_search/find/?limit=20000&format=json", timeout=170, json={"outfields": zoom_fetch.COLUMNS, "search": [
                    ["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"], ["ra_center", (q.ra - c) % 360, (q.ra + c) % 360], ["dec_center", q.dec - 1.1, q.dec + 1.1], ["exposure", SHORTEST, 400]]})
                r.raise_for_status()
                break
            except requests.RequestException as e:
                print(short(q.name), type(e).__name__, flush=True)
                time.sleep(5 * 2**k)
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(r.json()[1:]).to_csv(f, index=False)
    d = pd.read_csv(f)
    d = d[d.ifilter.astype(str).str[0] == BAND].copy()
    dx, dy = (q.ra - d.ra_center + 180) % 360 - 180, q.dec - d.dec_center
    dx = dx * np.cos(np.radians(q.dec))
    on = np.zeros(len(d), int)
    for c, (x, y) in LAYOUT.items():
        on[(np.abs(dx - x) < MARGIN[0]) & (np.abs(dy - y) < MARGIN[1])] = c
    return d.assign(ccd=on)[on > 0]


def chosen(q):
    d = listing(q)
    return zoom_fetch.choose(d, BAND, PER_YEAR) if len(d) else d


def fetch():
    jobs = []
    for q in run.fetch.sources().itertuples(index=False):
        p = chosen(q)
        jobs += [(k, short(q.name), BAND, int(k.ccd)) for k in p.itertuples()]
        print(q.name, len(p), "images", p.groupby("year").size().to_dict() if len(p) else "", flush=True)
    t = time.time()
    if "backward" in sys.argv[1:]:  # a second process may start from the other end
        jobs = jobs[::-1]
    with ThreadPoolExecutor(3) as p:
        R = list(p.map(zoom_fetch.fetch, jobs))
    print({v: R.count(v) for v in sorted(set(R))}, f"{time.time() - t:.0f} s")


def _measure(a):
    """The Gaia stars and the source in one image, in arcsec about the place of the source, and its tie."""
    f, i, q, guess = a
    try:
        im, _, w, info = load(f)
    except Exception as e:
        return f.name, str(e)
    g = pd.read_parquet(run.GAIA / f"lang{i:02d}_sources.parquet")
    g = g[g.pmra_error.notna() & (g.ruwe < 1.4) & (g.ipd_frac_multi_peak <= 2) & g.phot_g_mean_mag.between(16.0, 20.8)]
    pos, Sa = geometry.at_epoch({c: g[c].to_numpy(float) for c in g.columns if g[c].dtype.kind == "f"}, info["mjd"], q["ra"], q["dec"])
    pixel = lambda s: np.stack(w.world_to_pixel_values(*geometry.deproject(s, q["ra"], q["dec"])), -1)
    xy = pixel(pos)
    ok = (xy > 25).all(1) & (xy[:, 0] < im.shape[1] - 25) & (xy[:, 1] < im.shape[0] - 25)
    top = 0.6 * info["saturate"]
    first = [c for c in (centroid(im, *p, 2.0) for p in xy[ok]) if c is not None and c[3] > 60 and c[8] < top]
    if len(first) < 6:
        return f.name, f"{len(first)} bright stars"
    m = np.median([(c[5] + c[6]) / 2 for c in first])
    s = float(np.sqrt(1 / max(1 / m - 1 / 4.0, 1e-3)))
    c = [centroid(im, *p, s) for p in xy[ok]]
    k = np.array([v is not None and v[8] < top and v[3] > 10 for v in c])
    if k.sum() < 12:
        return f.name, f"{k.sum()} stars"
    v = np.array([v for v, u in zip(c, k, strict=True) if u])
    plane = lambda x, y: geometry.project(*w.pixel_to_world_values(x, y), q["ra"], q["dec"])
    p, ref, S, B = plane(v[:, 0], v[:, 1]), pos[ok][k], Sa[ok][k], np.c_[np.ones(k.sum()), np.zeros((k.sum(), 2))]
    B[:, 1:] = p
    good, err = np.ones(len(p), bool), np.hypot(v[:, 4] * SCALE, 0.012)
    for _ in range(5):
        a = np.linalg.lstsq(B[good] / err[good, None], (ref - p)[good] / err[good, None], rcond=None)[0]
        good = np.hypot(*((ref - p - B @ a) / err[:, None]).T) < 5
    # the source, looked for where its motion so far would put it
    A = geometry.motion_design(np.array([q["ra"]]), np.array([q["dec"]]), np.array([info["mjd"]]), run.EPOCH)[0]
    at = A @ np.r_[0, 0, 0, np.asarray(guess) / 1e3]
    c = centroid(im, *pixel((at - np.r_[1, at] @ a)[None])[0], s)
    if c is None or c[3] < 8 or c[8] > top:
        return f.name, "source not seen"
    here = plane(c[0], c[1])[0] if np.ndim(c[0]) else geometry.project(*w.pixel_to_world_values(np.array([c[0]]), np.array([c[1]])), q["ra"], q["dec"])[0]
    tanz, para = refraction.zenith(q["ra"], q["dec"], info["mjd"], *SITE)
    return f.name, dict(p=p[good], u=(ref - p)[good], Sb=((v[good, 4] * SCALE) ** 2)[:, None, None] * np.eye(2), Sa=S[good], mjd=info["mjd"], source=here, Ss=(c[4] * SCALE) ** 2 * np.eye(2), sn=c[3], name=q["name"], i=i, tanz=float(tanz), q=float(para))


def _place(a):
    v, h = a
    m, C = Tie(v["p"], v["u"], v["Sb"] + v["Sa"], h).predict(v["source"][None])
    # the refraction of so red a source against that of the stars, along the direction to the zenith, is not known: 3 mas at tan z = 1 in the z band
    z = 3e-3 * refraction.toward_zenith(v["tanz"], v["q"])
    return v["source"] + m[0], C[0] + v["Ss"] * h.err_scale**2 + np.diag(np.square(h.jitter)) + np.outer(z, z)


def solve():
    t, jobs = run.fetch.sources(), []
    for i, q in enumerate(t.itertuples(index=False)):
        for f in sorted(zoom_fetch.OUT.glob(f"{short(q.name)}_c4d_*_{BAND}_*.fits.fz")):
            jobs.append((f, i, dict(name=q.name, ra=q.ra, dec=q.dec), (1e3 * q.pmra, 1e3 * q.pmdec)))
    with Pool(WORKERS) as p:
        R = p.map(_measure, jobs, chunksize=2)
        V = [v for _, v in R if isinstance(v, dict)]
        why = pd.Series([v for _, v in R if not isinstance(v, dict)], dtype=object).value_counts().to_dict()
        start = Hyper(amp=(0.008, 0.008), scale=(200.0, 200.0), jitter=(0.004, 0.004), err_scale=1.1, amp_spread=0.4, plate_sd=(INF, 0.05), p_out=0.01, sig_out=0.1)
        h = fit_hyper([(v["p"], v["u"], v["Sb"] + v["Sa"]) for v in V[:: max(1, len(V) // 80)]], start, free=("amp", "scale", "jitter", "amp_spread", "err_scale"), workers=WORKERS).hyper
        Y = p.map(_place, [(v, h) for v in V], chunksize=4)
    print(f"{len(V)} of {len(jobs)} images; {why}; {h}")
    out = {}
    for q in t.itertuples(index=False):
        k = [j for j, v in enumerate(V) if v["name"] == q.name]
        if len(k) < LEAST:
            print(q.name, len(k), "images")
            continue
        mjd = np.array([V[j]["mjd"] for j in k])
        r = run.fit(np.array([Y[j][0] for j in k]), np.array([Y[j][1] for j in k]), mjd, q.ra, q.dec)
        e = np.sqrt(np.diag(r["cov"]))
        out[q.name] = dict(parallax=r["parallax"], motion=r["motion"], errors=e, images=r["images"], chi2=r["chi2"], first=float(2000 + (mjd.min() - 51544.5) / 365.25), last=float(2000 + (mjd.max() - 51544.5) / 365.25), signal=float(np.median([V[j]["sn"] for j in k])))
        print(f"{q.name}: {r['images']} images {out[q.name]['first']:.1f} to {out[q.name]['last']:.1f}, S/N {out[q.name]['signal']:.0f}: motion {r['motion'][0]:+.1f} ± {e[1]:.1f}, {r['motion'][1]:+.1f} ± {e[2]:.1f} mas/yr, parallax {r['parallax']:.1f} ± {e[0]:.1f} mas, chi2/dof {r['chi2']:.2f}")
    record.save("benchmark/decam", dict(sources=out, images=len(V)), [run.fetch.TABLE], dict(band=BAND, per_year=PER_YEAR))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        if step != "backward":
            dict(fetch=fetch, solve=solve)[step]()
