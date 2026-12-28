"""A dense DECam stack: do faint stars help each other, and are the errors honest?

Everything starts from pixel positions on the two CCDs that cover the field in nearly every exposure. A static polynomial per CCD and band,
shared by all exposures, takes out the optics; every exposure then has its own free affine terms, distortion field, and terms in color,
magnitude and magnitude squared. Refraction shifts stars by color, and the catalogue's isophotal centroids shift them by brightness; both
grow with hour angle, which follows the season in this field, so without these terms they mimic parallax and proper motion.

Half of the patch's Gaia stars are "withheld": the solution is told nothing about them, as if Gaia had never seen them. Their fitted
positions, parallaxes and proper motions are then compared with Gaia DR3 (and later DR4). Three solutions of the same data are compared; see
experiments/dense/common.py.

  python experiments/decam/run.py prepare | learn | solve
"""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "dense"))
from common import WIDE, group_scatter, joint, learn, share_noise, tie_then_fit

from pybast import Hyper, geometry, metrics

DATA = ROOT / "data" / "decam"
INF = float("inf")
MIN_KNOWN, MIN_EPOCHS = 8, 15


def _poly(x, y, order):
    x, y = (x - 1024) / 1024, (y - 2048) / 2048
    return np.stack([x ** (d - j) * y**j for d in range(order + 1) for j in range(d + 1)], 1)


def prepare(seed=3, order=5):
    det = pd.read_parquet(DATA / "detections.parquet")
    exp = pd.read_parquet(DATA / "exposures.parquet").set_index("exposure")
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    ref = ref[(ref.ruwe < 1.4) & ref.pmra_error.notna()]
    main = exp.ccd.value_counts()
    exp = exp[exp.ccd.isin(main.index[main >= 100])]
    det = det[det.exposure.isin(exp.index) & np.isfinite(det[["ra", "dec", "sx", "sy", "x", "y"]]).all(axis=1)]
    det = det[(det.star < 0) | det.star.isin(ref.index)]
    # a star split into several detections in one exposure is a blend or an artefact there: drop them all
    det = det[~det.duplicated(["exposure", "star"], keep=False)]
    n = det.groupby("star").exposure.nunique()
    det = det[det.star.isin(n.index[n >= MIN_EPOCHS])].sort_values("exposure", kind="stable").reset_index(drop=True)
    det = det.join(exp[["ccd", "band", "mjd"]], on="exposure")
    ra0, dec0 = float(det.ra.median()), float(det.dec.median())
    ids = np.sort(det.star.unique())
    s = pd.Series(np.arange(len(ids)), index=ids).loc[det.star].to_numpy()
    gaia = ids > 0
    med = det.groupby("star")[["ra", "dec", "mag"]].median().loc[ids]
    r = ref.reindex(ids)
    ra, dec = np.where(gaia, r.ra, med.ra), np.where(gaia, r.dec, med.dec)
    cov = np.tile(WIDE, (len(ids), 1, 1))
    cov[gaia] = geometry.gaia_covariance({c: v.to_numpy() for c, v in r[gaia].items()})
    withheld = gaia & (np.random.default_rng(seed).random(len(ids)) < 0.5)
    known = gaia & ~withheld
    # nominal track of every star at every exposure: Gaia's for Gaia stars, a fixed position for the rest
    nominal = geometry.project(ra[s], dec[s], ra0, dec0)
    t = det.mjd.to_numpy()
    ex = det.groupby("exposure", sort=False).ngroup().to_numpy()
    edges = np.r_[0, np.flatnonzero(np.diff(ex)) + 1, len(ex)]
    spans = [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    for k in spans:
        i = np.arange(k.start, k.stop)[gaia[s[k]]]
        nominal[i] = geometry.at_epoch({c: v.to_numpy() for c, v in r.iloc[s[i]].items()}, t[k.start], ra0, dec0)[0]
    # pixels to the tangent plane: a free affine per exposure plus a static polynomial per CCD and band, both from known stars only
    x, y = det.x.to_numpy(float), det.y.to_numpy(float)
    P, A1 = _poly(x, y, order), _poly(x, y, 1)
    w = 1 / np.hypot(0.02, 0.27 * det.sx.to_numpy(float))
    use = known[s] & (med.mag.to_numpy()[s] > 15.5)
    grp = det.groupby(["ccd", "band"]).ngroup().to_numpy()
    lsq = lambda B, Y, W: np.linalg.lstsq(B * W[:, None], Y * W[:, None], rcond=None)[0]
    static, frame, good = np.zeros_like(nominal), np.zeros_like(nominal), use.copy()
    jac = np.zeros((len(spans), 2, 2))
    for it in range(8):
        for i, k in enumerate(spans):
            q = np.arange(k.start, k.stop)[good[k]]
            if len(q) < 6:
                q = np.arange(k.start, k.stop)[use[k]]
            if len(q) < 4:
                frame[k] = np.nan
                continue
            c = lsq(A1[q], (nominal - static)[q], w[q])
            frame[k] = A1[k] @ c
            jac[i] = (c[1:].T / [1024, 2048])
        res = nominal - frame
        good = use & (np.abs(res - static).max(1) < max(0.1, 1.0 / 4**it))
        for g in np.unique(grp):
            k = (grp == g) & good
            c = lsq(P[k], res[k], w[k])
            c[:3] = 0
            static[grp == g] = P[grp == g] @ c
    # covariates: one colour and magnitude per star, centred; stars without a colour get the typical one
    col = det.groupby("star").color.median().loc[ids].to_numpy(float)
    m0 = med.mag.to_numpy(float)
    Z = np.c_[np.nan_to_num(np.clip(col - np.nanmedian(col), -2, 2)), (m0 - 20) / 2, ((m0 - 20) / 2) ** 2]
    exposures = []
    names = det.exposure.to_numpy()
    for i, k in enumerate(spans):
        p = frame[k] + static[k]
        yy = p - nominal[k]
        ok = np.isfinite(yy).all(1) & (np.abs(yy).max(1) < 0.5)
        if (known[s[k]] & ok).sum() < MIN_KNOWN:
            continue
        S = np.einsum("ij,njk,lk->nil", jac[i], geometry.pixel_covariance(det.sx.to_numpy(float)[k], det.sy.to_numpy(float)[k], np.nan_to_num(det.rho.to_numpy(float)[k])), jac[i])
        exposures.append(dict(name=names[k.start], extra=Z[s[k][ok]], star=s[k][ok], p=p[ok], y=yy[ok], S=S[ok], mjd=float(t[k.start]), band=exp.band[names[k.start]], ccd=int(exp.ccd[names[k.start]])))
    # observing seasons, split at the gap when the field is behind the Sun
    m = np.array([e["mjd"] for e in exposures])
    order_t = np.argsort(m)
    season = np.zeros(len(m), int)
    season[order_t] = np.r_[0, np.cumsum(np.diff(m[order_t]) > 60)]
    # blocks of exposures taken one after another, which share part of their noise
    block = np.zeros(len(m), int)
    block[order_t] = np.r_[0, np.cumsum(np.diff(m[order_t]) > 0.02)]
    for e, g, b in zip(exposures, season, block, strict=True):
        e["group"], e["block"] = int(g), int(b)
    pickle.dump(dict(ids=ids, ra=ra, dec=dec, mag=med.mag.to_numpy(), G=r.phot_g_mean_mag.to_numpy(), gaia=gaia, withheld=withheld, cov=cov, exposures=exposures, ra0=ra0, dec0=dec0), open(DATA / "stack.pkl", "wb"))
    n = np.array([len(e["star"]) for e in exposures])
    q = np.array([known[e["star"]].sum() for e in exposures])
    print(f"{len(ids)} stars ({gaia.sum()} in Gaia, {withheld.sum()} withheld), {len(exposures)} CCD-exposures in {block.max() + 1} blocks and {season.max() + 1} seasons over {np.ptp(m) / 365.25:.1f} yr; stars per exposure median {np.median(n):.0f}, of which known {np.median(q):.0f}")
    print(f"static map peak-to-peak {np.ptp(static, 0).round(2)} arcsec; rms of known bright stars about it {1e3 * np.sqrt(np.mean((res - static)[good & (w > 40)] ** 2)):.1f} mas")


def load():
    d = pickle.load(open(DATA / "stack.pkl", "rb"))
    d["known"] = d["gaia"] & ~d["withheld"]
    d["prior"] = d["cov"].copy()
    d["prior"][~d["known"]] = WIDE
    return d


def learn_hyper():
    d = load()
    a = (d["exposures"], d["ra"], d["dec"], d["prior"], d["known"])
    t0 = time.time()
    out = {}
    for fam in ("matern32", "curlfree"):
        start = Hyper(amp=(0.01, 0.01), scale=(300.0, 300.0), jitter=(0.005, 0.005), amp_spread=0.4, plate_sd=(INF, INF), p_out=0.02, sig_out=0.1, family=fam)
        out[fam] = learn(*a, start, ("amp", "scale", "jitter", "amp_spread", "err_scale"), n=80)
        print(fam, out[fam], f"[{time.time() - t0:.0f} s]")
    out["plain"] = learn(*a, out["matern32"].without_distortion(), ("jitter", "err_scale"), n=80)
    print("plain", out["plain"], f"[{time.time() - t0:.0f} s]")
    for k in ("matern32", "plain"):
        out[k + " block"], n = group_scatter(*a, out[k], key="block")
        out[k + " season"], _ = group_scatter(share_noise(a[0], "block", out[k + " block"]), *a[1:], out[k])
        print(f"{k}: known stars share {out[k + ' block']:.2f} mas within a block and wander {out[k + ' season']:.2f} mas between seasons, from {n} stars [{time.time() - t0:.0f} s]")
    pickle.dump(out, open(DATA / "hyper.pkl", "wb"))


def solve(family="matern32"):
    d, H = load(), pickle.load(open(DATA / "hyper.pkl", "rb"))
    a = (d["exposures"], d["ra"], d["dec"], d["prior"], d["known"])
    t0 = time.time()
    res = {}
    for name, h, g in (("plain", H["plain"], H["plain season"]), ("tied", H[family], H["matern32 season"])):
        par, cov, amps, _ = tie_then_fit(share_noise(a[0], "block", H["plain block" if name == "plain" else "matern32 block"]), *a[1:], h, min_epochs=MIN_EPOCHS, group_sd=g)
        res[name] = (par, cov)
        print(f"{name} [{time.time() - t0:.0f} s]")
    h = H[family]
    # single detections that disagree with the star's own track or the field by more than 5 sigma are dropped, twice
    d["exposures"] = share_noise(d["exposures"], "block", H["matern32 block"])
    drop = [np.zeros(len(e["star"]), bool) for e in d["exposures"]]
    for it in range(3):
        par, cov, J = joint(d["exposures"], d["ra"], d["dec"], np.zeros((len(d["ra"]), 5)), d["prior"], h, amps, drop=drop, group_sd=H["matern32 season"])
        bad = 0
        for i, e in enumerate(d["exposures"]):
            k = ~drop[i]
            r = np.zeros((len(k), 2))
            r[k] = J.residuals(i)
            r -= np.median(r[k], 0)
            s = np.sqrt(np.einsum("nii->n", e["S"]) / 2 * h.err_scale**2 + np.mean(np.square(h.jitter)) + np.mean(np.square(h.amp)) * amps[i] ** 2)
            new = (np.abs(r).max(1) > 5 * s) & k
            drop[i] |= new
            bad += int(new.sum())
        print(f"joint, pass {it + 1}: dropped {bad} detections [{time.time() - t0:.0f} s]")
        if not bad:
            break
    res["joint"] = (par, cov)
    pickle.dump(dict(res=res, hyper=H, family=family), open(DATA / "solution.pkl", "wb"))
    report(d, res)


def report(d, res):
    G, w = d["G"], d["withheld"]
    out = {}
    print("\nwithheld Gaia stars against DR3: rms proper-motion error (mas/yr) | quoted | DR3's own error | error ratio (proper motion) | beyond 5 sigma")
    for lo, hi in ((15, 18), (18, 19.5), (19.5, 20.5), (20.5, 21.5)):
        row = {}
        for m, (par, cov) in res.items():
            k = w & (G >= lo) & (G < hi) & np.isfinite(par[:, 0])
            if k.sum() < 10:
                continue
            C3 = d["cov"][k]
            e, C = par[k][:, 3:], cov[k][:, 3:, 3:] + C3[:, 3:, 3:]
            z = metrics.whiten(e, C)
            ok = np.sqrt((z**2).sum(1) / 2) < 5
            row[m] = dict(n=int(k.sum()), rms=float(np.sqrt(np.mean(e[ok] ** 2))), quoted=float(np.sqrt(np.mean(cov[k][:, [3, 4], [3, 4]]))), dr3=float(np.sqrt(np.mean(C3[:, [3, 4], [3, 4]]))), ratio=metrics.error_ratio(z[ok]), beyond5=float(1 - ok.mean()))
        if row:
            out[f"{lo}-{hi}"] = row
            print(f"G={lo}-{hi}: n={next(iter(row.values()))['n']:4d}  " + "  ".join(f"{m}: {v['rms']:.2f}|{v['quoted']:.2f}|{v['dr3']:.2f}|{v['ratio']:.2f}|{100 * v['beyond5']:.0f}%" for m, v in row.items()))
    f = ~d["gaia"]
    print("stars Gaia does not have: median quoted proper-motion error (mas/yr) by magnitude")
    mag = d["mag"]
    for lo in np.arange(20, 24, 1.0):
        k = f & (mag >= lo) & (mag < lo + 1)
        if k.sum() >= 10:
            v = {m: float(np.nanmedian(np.sqrt(cov[k][:, 3, 3]))) for m, (par, cov) in res.items()}
            out[f"faint {lo:.0f}"] = dict(n=int(k.sum()), **v)
            print(f"  mag {lo:.0f}-{lo + 1:.0f} n={k.sum():4d}  " + "  ".join(f"{m} {x:.2f}" for m, x in v.items()))
    json.dump(out, open(DATA / "report.json", "w"), indent=1)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["prepare", "learn", "solve"]:
        {"prepare": prepare, "learn": learn_hyper, "solve": solve}[step]()
