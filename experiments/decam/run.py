"""A dense DECam stack: do faint stars help each other, and are the errors honest?

Everything starts from pixel positions on the two CCDs that cover the field in nearly every exposure. A static polynomial per CCD and band,
shared by all exposures, takes out the optics; every exposure then has its own free affine terms, distortion field, and terms in color,
magnitude and magnitude squared. Refraction shifts stars by color, and the catalogue's isophotal centroids shift them by brightness; both
grow with hour angle, which follows the season in this field, so without these terms they mimic parallax and proper motion.

Half of the patch's Gaia stars are "withheld": the solution is told nothing about them, as if Gaia had never seen them. Their fitted
positions, parallaxes and proper motions are then compared with Gaia DR3 (and later DR4). Three solutions of the same data are compared; see
experiments/dense/common.py.

  python experiments/decam/run.py prepare | learn | solve
  python experiments/decam/run.py few       the few-star test of experiments/fewstar.py, on this telescope
  python experiments/decam/run.py single    withheld stars in one exposure at full density, after solve
"""

import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / "dense"), str(ROOT / "experiments")]
import fewstar
from common import WIDE, group_scatter, joint, learn, reference, share_noise, tie_then_fit

from pybast import Hyper, Tie, geometry, metrics

DATA = ROOT / "data" / "decam"
INF = float("inf")
MIN_KNOWN, MIN_EPOCHS = 8, 15
WORKERS = int(os.environ.get("WORKERS", 14))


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
        exposures.append(dict(name=names[k.start], pix=np.c_[x, y][k][ok], static=static[k][ok], jac=jac[i], extra=Z[s[k][ok]], star=s[k][ok], p=p[ok], y=yy[ok], S=S[ok], mjd=float(t[k.start]), band=exp.band[names[k.start]], ccd=int(exp.ccd[names[k.start]])))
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


def _gaia_error(e, d):
    """Covariance (arcsec^2) of the DR3 track of each of the exposure's Gaia stars; zero for the others."""
    s, out = e["star"], np.zeros((len(e["star"]), 2, 2))
    g = d["gaia"][s]
    A = geometry.motion_design(d["ra"][s[g]], d["dec"][s[g]], np.full(g.sum(), e["mjd"]), geometry.MJD_J2016)
    out[g] = np.einsum("nij,njk,nlk->nil", A, d["cov"][s[g]], A) / 1e6
    return out


def few(n_train=160, n_test=240):
    """The few-star test. Positions come from each CCD's typical linear map, so nothing in them was fitted to the exposure itself. Known
    stars in even blocks of exposures teach the hyperparameters; withheld stars in odd blocks are predicted from known ones."""
    d = load()
    J = {c: np.median([e["jac"] for e in d["exposures"] if e["ccd"] == c and e["block"] % 2 == 0], axis=0) for c in {e["ccd"] for e in d["exposures"]}}
    F = []
    for e in d["exposures"]:
        s = e["star"]
        g = d["gaia"][s]
        p = (e["pix"] - [1024, 2048]) @ J[e["ccd"]].T + e["static"]
        u = e["p"] - e["y"] - p
        F.append(dict(p=p[g], u=u[g] - np.median(u[g], 0), S=(e["S"] + _gaia_error(e, d))[g], extra=e["extra"][g], G=d["G"][s][g], star=d["ids"][s][g], ref=d["known"][s][g], target=d["withheld"][s][g],
                      field=e["block"], center=np.zeros(2), mjd=e["mjd"], cam=(e["ccd"], e["band"])))
    # color and magnitude terms common to all exposures of a CCD and band, from known stars of the training blocks, removed for every method
    for cam in {f["cam"] for f in F}:
        X, Y = [], []
        for f in F:
            if f["cam"] == cam and f["field"] % 2 == 0:
                k = f["ref"]
                w = 1 / np.sqrt(np.einsum("nii->n", f["S"][k]) / 2 + 0.008**2)[:, None]
                B = np.c_[np.ones(k.sum()), f["p"][k] / 300] * w
                x, y = (q * w - B @ np.linalg.lstsq(B, q * w, rcond=None)[0] for q in (f["extra"][k], f["u"][k]))
                ok = np.abs(y / w).max(1) < 0.1
                X.append(x[ok]), Y.append(y[ok])
        c = np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)[0]
        for f in F:
            if f["cam"] == cam:
                f["u"] = f["u"] - f["extra"] @ c
    F = [f for f in F if f["ref"].sum() >= 20]
    train, test = (fewstar.subset([f for f in F if f["field"] % 2 == i], n, i + 1) for i, n in enumerate((n_train, n_test)))
    start = Hyper(amp=(0.006, 0.006), scale=(200.0, 200.0), jitter=(0.007, 0.007), amp_spread=0.4, plate_sd=(INF, 0.03), extra_sd=0.004, p_out=0.02, sig_out=0.1)
    H = fewstar.learn(train, start, ("matern32", "exp"), WORKERS)
    R = fewstar.learn_rivals(train, WORKERS)
    pickle.dump(dict(hyper=H, rivals=R), open(DATA / "few.pkl", "wb"))
    json.dump(fewstar.score(test, H, R, WORKERS, reps=4), open(DATA / "score.json", "w"), indent=1)


def _single(a):
    """Withheld stars of one exposure by each method: tied position minus the star's own DR3 track, and its predicted covariance."""
    e, d, plain, h, par, cov = a
    s = e["star"]
    q = d["withheld"][s] & np.isfinite(par[s]).all(1)
    own, out = _gaia_error(e, d), {}
    p, u, S, _, z = reference(e, d["ra"], d["dec"], d["prior"], d["known"])
    for name, hh in (("plain", plain), ("tied", h)):
        m, C = Tie(p, u, S, hh, extra=z).predict(e["p"][q], e["S"][q], extra=e["extra"][q])
        out[name] = (e["y"][q] + m, C + own[q])
    # every star of the stack is now a reference, at the place its own motion puts it; the target itself is left out
    k = np.isfinite(par[s]).all(1)
    A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(len(s), e["mjd"]), geometry.MJD_J2016)
    track, St = np.einsum("nij,nj->ni", A, par[s]) / 1e3, np.einsum("nij,njk,nlk->nil", A, cov[s], A) / 1e6
    r, _, T = Tie(e["p"][k], (track - e["y"])[k], (e["S"] + St)[k], h, extra=e["extra"][k]).leave_one_out()
    i = q[k]
    out["joint"] = (track[q] - r[i], T[i] - h.err_scale**2 * St[q] + own[q])
    return s[q], np.full(q.sum(), e["block"]), e["S"][q], out, (len(p), int(k.sum()))


def single():
    """How well does each method place a withheld star in one exposure at full density? DR3 is the truth."""
    d, X = load(), pickle.load(open(DATA / "solution.pkl", "rb"))
    par, cov = X["res"]["joint"]
    slim = {k: d[k] for k in ("ra", "dec", "cov", "prior", "gaia", "known", "withheld")}
    with Pool(WORKERS) as p:
        R = p.map(_single, [({k: v for k, v in e.items() if k not in ("pix", "static")}, slim, X["hyper"]["plain"], X["hyper"][X["family"]], par, cov) for e in d["exposures"]], chunksize=8)
    s, block, S = (np.concatenate([r[i] for r in R]) for i in range(3))
    E = {m: tuple(np.concatenate([r[3][m][i] for r in R]) for i in (0, 1)) for m in ("plain", "tied", "joint")}
    ok = np.all([np.sqrt((metrics.whiten(*v) ** 2).sum(1) / 2) < 5 for v in E.values()], axis=0)
    G = d["G"][s]
    rng, out = np.random.default_rng(0), dict(detections=int(ok.sum()), dropped=float(1 - ok.mean()), known=float(np.median([r[4][0] for r in R])), all=float(np.median([r[4][1] for r in R])))
    print(f"{ok.sum()} detections of {len(set(s))} withheld stars, {100 * (1 - ok.mean()):.1f}% dropped (beyond 5 sigma in any method); reference stars per exposure: {out['known']:.0f} known, {out['all']:.0f} in all")
    for lo, hi in ((15, 18), (18, 19), (19, 20), (20, 21.5)):
        k = ok & (G >= lo) & (G < hi)
        row = dict(n=int(k.sum()), stars=len(set(s[k])))
        b = np.unique(block[k], return_inverse=True)[1]
        pick, boot = rng.integers(0, b.max() + 1, (500, b.max() + 1)), {}
        for m, (e, C) in E.items():
            z = metrics.whiten(e[k], C[k])
            q = np.array([np.bincount(b, v) for v in ((e[k] ** 2).sum(1), (z**2).sum(1), np.full(k.sum(), 2.0))])
            t = q[:, pick].sum(-1)
            boot[m] = 1e3 * np.sqrt(t[0] / t[2])
            row[m] = dict(rms=float(1e3 * np.sqrt(np.mean(e[k] ** 2))), rms_se=float(np.std(boot[m])), ratio=metrics.error_ratio(z), ratio_se=float(np.std(np.sqrt(t[1] / t[2]))))
            row[m]["relative"], row[m]["relative_se"] = row[m]["rms"] / row["plain"]["rms"], float(np.std(boot[m] / boot["plain"]))
        out[f"{lo}-{hi}"] = row
        print(f"G={lo}-{hi}: {row['n']:6d} detections of {row['stars']:3d} stars   rms (mas) and error ratio   " + "   ".join(f"{m} {row[m]['rms']:.2f}±{row[m]['rms_se']:.2f} {row[m]['ratio']:.2f}" for m in E) + f"   joint/plain {row['joint']['relative']:.3f}±{row['joint']['relative_se']:.3f}")
    json.dump(out, open(DATA / "single.json", "w"), indent=1)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["prepare", "learn", "solve", "single", "few"]:
        {"prepare": prepare, "learn": learn_hyper, "solve": solve, "few": few, "single": single}[step]()
