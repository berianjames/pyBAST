"""A dense DECam stack: do faint stars help each other, and are the errors honest?

Everything starts from pixel positions on the two CCDs that cover the field in nearly every exposure. A static cubic per CCD and band, shared
by all exposures, takes out the optics; every exposure then has its own free affine terms, distortion field, and terms in color,
magnitude and magnitude squared. Refraction shifts stars by color, and the catalogue's isophotal centroids shift them by brightness; both
grow with hour angle, which follows the season in this field, so without these terms they mimic parallax and proper motion.

Half of the patch's Gaia stars are "withheld": the solution is told nothing about them, as if Gaia had never seen them. Their fitted
positions, parallaxes and proper motions are then compared with Gaia DR3 (and later DR4). Three solutions of the same data are compared; see
experiments/dense/stacks.py.

  python experiments/decam/isolate.py       which stars are clean, from catalog flags
  python experiments/decam/run.py prepare | learn | solve
  python experiments/decam/run.py few       the few-star test of experiments/fewstar.py, on this telescope
  python experiments/decam/run.py single    withheld stars in one exposure at full density, after solve
"""

import json
import os
import pickle
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / "dense"), str(ROOT / "experiments")]
import fewstar
from stacks import (
    WIDE,
    WORKERS,
    known_noise,
    learn,
    reference,
    sequential,
    solve_joint,
    tie_then_fit,
    track_cov,
    white,
)

from pybast import Hyper, Tie, geometry, metrics

DATA = ROOT / "data" / "decam"
INF = float("inf")
MIN_KNOWN, MIN_EPOCHS = 8, 15


def _poly(x, y, order):
    x, y = (x - 1024) / 1024, (y - 2048) / 2048
    return np.stack([x ** (d - j) * y**j for d in range(order + 1) for j in range(d + 1)], 1)


def prepare(seed=3):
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
    det = det[det.star.isin(n.index[n >= MIN_EPOCHS])]
    everyone = np.sort(det.star.unique())
    hide = pd.Series(np.random.default_rng(seed).random(len(everyone)) < 0.5, index=everyone)
    clean = pd.read_parquet(DATA / "neighbors.parquet").clean  # catalog flags only; see isolate.py
    det = det[det.star.map(clean)].sort_values("exposure", kind="stable").reset_index(drop=True)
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
    withheld = gaia & hide.loc[ids].to_numpy()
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
    # The optics: the archive's position of every detection is an exact cubic of its pixel position. The nonlinear terms of those cubics,
    # averaged over all exposures of a CCD and band, are the static distortion; the atmosphere averages out, and none of our stars is
    # fitted. (Fitting a static map to the known stars instead does not work: they are few and always fall on nearly the same pixels, so
    # the map passes through them and swings between them.)
    x, y = det.x.to_numpy(float), det.y.to_numpy(float)
    P3, A1 = _poly(x, y, 3), _poly(x, y, 1)
    sky = geometry.project(det.ra.to_numpy(float), det.dec.to_numpy(float), ra0, dec0)
    grp = det.groupby(["ccd", "band"]).ngroup().to_numpy()
    cubic, misfit = {}, []
    for k in spans:
        if k.stop - k.start >= 40:
            c = np.linalg.lstsq(P3[k], sky[k], rcond=None)[0]
            cubic.setdefault(grp[k.start], []).append(c[3:])
            misfit.append(np.abs(sky[k] - P3[k] @ c).max())
    static = np.zeros_like(nominal)
    for g, c in cubic.items():
        static[grp == g] = P3[grp == g][:, 3:] @ np.median(c, axis=0)
    # then a free affine per exposure from the known stars, with blunders clipped
    w = 1 / np.hypot(0.02, 0.27 * det.sx.to_numpy(float))
    use = known[s] & (med.mag.to_numpy()[s] > 15.5)
    lsq = lambda B, Y, W: np.linalg.lstsq(B * W[:, None], Y * W[:, None], rcond=None)[0]
    frame, good = np.zeros_like(nominal), use.copy()
    jac = np.zeros((len(spans), 2, 2))
    for it in range(4):
        for i, k in enumerate(spans):
            q = np.arange(k.start, k.stop)[good[k]]
            if len(q) < 6:
                q = np.arange(k.start, k.stop)[use[k]]
            if len(q) < 4:
                frame[k] = np.nan
                continue
            c = lsq(A1[q], (nominal - static)[q], w[q])
            frame[k] = A1[k] @ c
            jac[i] = c[1:].T / [1024, 2048]
        res = nominal - frame - static
        good = use & (np.abs(res).max(1) < max(0.1, 1.0 / 4**it))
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
    bright = lambda which: 1e3 * np.sqrt(np.nanmean(res[which[s] & (w > 40) & (np.abs(res).max(1) < 0.1)] ** 2))
    print(f"the archive's maps are cubics to {1e3 * np.max(misfit):.2f} mas; static map peak-to-peak {np.ptp(static, 0).round(2)} arcsec; rms about it of bright known stars {bright(known):.1f} mas, withheld {bright(withheld):.1f} mas")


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
    # noise that exposures share, from the known stars, each tied by the others
    for k in ("matern32", "plain"):
        N, far, n, _ = known_noise(*a, out[k])
        out[k + " noise"], out[k + " far"] = N, far
        print(f"{k}: {n} known stars; {N}; {far.sum()} too far from their Gaia place to be references [{time.time() - t0:.0f} s]")
    pickle.dump(out, open(DATA / "hyper.pkl", "wb"))


def solve(family="matern32"):
    d, H = load(), pickle.load(open(DATA / "hyper.pkl", "rb"))
    ex, ra, dec, h, hp, N, Np = d["exposures"], d["ra"], d["dec"], H[family], H["plain"], H["matern32 noise"], H["plain noise"]
    far = H["matern32 far"]
    known = d["known"] & ~far
    # typical independent error of each star in one exposure, mas
    parts = [(e["star"], np.einsum("nii->n", white(e, h)) / 2) for e in ex]
    s, v = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
    one = 1e3 * np.sqrt(pd.Series(v).groupby(s).median().reindex(range(len(ra))).to_numpy())
    # a known star's place in these images is its Gaia place plus a constant offset; one that is far off is treated as unknown
    prior = d["prior"].copy()
    prior[:, [0, 1], [0, 1]] += np.where(known, N.offset**2 + (N.offset_frac * one) ** 2, 0.0)[:, None]
    prior[~known] = WIDE
    stars = (np.ones(len(ra)), N.frac * one)
    a, t0, res = (ex, ra, dec, prior, known), time.time(), {}
    *res["plain"], _ = tie_then_fit(*a, hp, Np, stars, MIN_EPOCHS)
    print(f"plain [{time.time() - t0:.0f} s]")
    *res["tied"], amps = tie_then_fit(*a, h, N, stars, MIN_EPOCHS)
    print(f"tied [{time.time() - t0:.0f} s]")
    res["sequential"] = sequential(ex, ra, dec, prior, h, hp, N, Np, stars, MIN_EPOCHS)
    print(f"sequential [{time.time() - t0:.0f} s]")
    *res["joint"], stars, drop = solve_joint(ex, ra, dec, prior, h, N, amps, stars=stars)
    print(f"joint [{time.time() - t0:.0f} s]; {sum(x.sum() for x in drop)} of {len(v)} detections left out as blunders")
    pickle.dump(dict(res=res, hyper=H, family=family, stars=stars, drop=drop, prior=prior, known=known, one=one), open(DATA / "solution.pkl", "wb"))
    report(d, res, N)


def report(d, res, noise):
    """Proper motions of withheld Gaia stars against DR3, on the same stars for every method."""
    G, w, out = d["G"], d["withheld"], {}
    k = w & np.all([np.isfinite(p[:, 0]) for p, _ in res.values()], axis=0)
    Z = {}
    for m, (par, cov) in res.items():
        C = cov[k][:, 3:, 3:] + d["cov"][k][:, 3:, 3:]
        Z[m] = (par[k][:, 3:], metrics.whiten(par[k][:, 3:], C), np.sqrt(np.einsum("nii->n", cov[k][:, 3:, 3:]) / 2))
    ok = np.all([np.sqrt((z**2).sum(1) / 2) < 5 for _, z, _ in Z.values()], axis=0)
    pick = np.random.default_rng(0).integers(0, ok.sum(), (2000, ok.sum()))
    boot = lambda v: np.sqrt((v[ok] ** 2).mean(1)[pick].mean(1))
    print(f"\nproper motions of {ok.sum()} withheld Gaia stars against DR3 ({(~ok).sum()} beyond 5 sigma left out): error ratio | rms (mas/yr) | median quoted | rms relative to plain")
    for m, (e, z, q) in Z.items():
        out[m] = dict(ratio=metrics.error_ratio(z[ok]), ratio_se=float(boot(z).std()), rms=float(np.sqrt(np.mean(e[ok] ** 2))), quoted=float(np.median(q[ok])), relative=float(np.sqrt(np.mean(e[ok] ** 2) / np.mean(Z["plain"][0][ok] ** 2))), relative_se=float((boot(e) / boot(Z["plain"][0])).std()))
        v = out[m]
        by = "  ".join(f"G={lo}-{hi}: {np.sqrt(np.mean(z[g] ** 2)):.2f} ({g.sum()})" for lo, hi in ((15, 18), (18, 19.5), (19.5, 21.5)) for g in [ok & (G[k] >= lo) & (G[k] < hi)])
        print(f"  {m:10s} {v['ratio']:.2f}±{v['ratio_se']:.2f} | {v['rms']:.2f} | {v['quoted']:.2f} | {v['relative']:.3f}±{v['relative_se']:.3f}    error ratio by magnitude: {by}")
    ex = d["exposures"]
    t = [e["mjd"] for e in ex]
    faint = {}
    for lo in range(20, 24):
        g = ~d["gaia"] & (d["mag"] >= lo) & (d["mag"] < lo + 1)
        faint[lo] = dict(n=int(g.sum()), **{m: float(np.nanmedian(np.sqrt(c[g][:, 3, 3]))) for m, (_, c) in res.items()})
    print("stars Gaia does not have, median quoted proper-motion error (mas/yr):", {k: {a: round(b, 2) for a, b in v.items()} for k, v in faint.items()})
    json.dump(dict(methods=out, n=int(ok.sum()), beyond5=int((~ok).sum()), stars=len(G), gaia=int(d["gaia"].sum()), withheld=int(w.sum()), exposures=len(ex), seasons=len({e["group"] for e in ex}), blocks=len({e["block"] for e in ex}), years=(max(t) - min(t)) / 365.25, faint=faint, noise=vars(noise)), open(DATA / "motions.json", "w"), indent=1)


def stored_report():
    X = pickle.load(open(DATA / "solution.pkl", "rb"))
    report(load(), X["res"], X["hyper"]["matern32 noise"])


def _gaia_error(e, d):
    """Covariance (arcsec^2) of the DR3 track of each of the exposure's Gaia stars; zero for the others."""
    s = e["star"]
    return np.where(d["gaia"][s][:, None, None], track_cov(e, d["ra"], d["dec"], d["cov"], s), 0.0)


def few_frames(n_train=160, n_test=240):
    """Training and test exposures for the few-star test. Positions come from each CCD's typical linear map, so nothing in them was fitted to the exposure itself. Known
    stars in even blocks of exposures teach the hyperparameters; withheld stars in odd blocks are predicted from known ones. The color and
    magnitude terms common to all exposures are removed for every method; none has terms of its own for each exposure."""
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
                f["u"], f["extra"] = f["u"] - f["extra"] @ c, np.zeros((len(f["p"]), 0))
    F = [f for f in F if f["ref"].sum() >= 20]
    return tuple(fewstar.subset([f for f in F if f["field"] % 2 == i], n, i + 1) for i, n in enumerate((n_train, n_test)))


def few():
    """The few-star test of experiments/fewstar.py."""
    train, test = few_frames()
    start = Hyper(amp=(0.006, 0.006), scale=(200.0, 200.0), jitter=(0.007, 0.007), amp_spread=0.4, plate_sd=(INF, 0.03), extra_sd=0.004, p_out=0.02, sig_out=0.1)
    H = fewstar.learn(train, start, ("matern32", "exp"), WORKERS)
    R = fewstar.learn_rivals(train, WORKERS)
    pickle.dump(dict(hyper=H, rivals=R), open(DATA / "few.pkl", "wb"))
    json.dump(fewstar.score(test, H, R, WORKERS, stars_too=True), open(DATA / "score.json", "w"), indent=1)
    loose()


def loose():
    """The same for our tie alone, leaving out nothing but the star that is 0.3 arcsec from its Gaia place in every exposure."""
    d, H, X = load(), pickle.load(open(DATA / "few.pkl", "rb"))["hyper"], pickle.load(open(DATA / "solution.pkl", "rb"))
    far = d["ids"][d["withheld"] & (np.hypot(*X["res"]["joint"][0][:, :2].T) > 200)]
    print(f"left out: {far.tolist()}")
    m = "joint + plate prior"
    json.dump(fewstar.score(few_frames()[1], {m: H[m]}, None, WORKERS, stars_too=True, limit=np.inf, skip=far), open(DATA / "score_loose.json", "w"), indent=1)


SINGLE = ("plain", "tied", "plain all", "joint")


def _single(a):
    """Withheld stars of one exposure by each method: tied position minus the star's nominal (DR3) track, and the covariance of the frame."""
    e, d, plain, h, par, cov, scale, block_sd, typical, drop = a
    s, one = e["star"], lambda h: replace(h, jitter=(1e-6, 1e-6), err_scale=1.0)
    block = lambda sd: ((sd[s] / 1e3) ** 2)[:, None, None] * np.eye(2)
    noise = {m: scale[s][:, None, None] * white(e, hh) + block(block_sd) for m, hh in (("plain", plain), ("tied", h))}  # weights of the references
    q, out = d["withheld"][s] & ~drop, {}
    for m, hh in (("plain", plain), ("tied", h)):  # the known Gaia stars at their Gaia places
        p, u, S, _, z = reference(dict(e, S=noise[m]), d["ra"], d["dec"], d["prior"], d["known"])
        mu, F = Tie(p, u, S, one(hh), extra=z).predict(e["p"][q], extra=e["extra"][q])
        out[m] = (e["y"][q] + mu, F)
    # every star of the stack is now a reference, at the place its own motion puts it; the target itself is left out
    A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(len(s), e["mjd"]), geometry.MJD_J2016)
    track, St = np.einsum("nij,nj->ni", A, par[s]) / 1e3, np.einsum("nij,njk,nlk->nil", A, cov[s], A) / 1e6
    for m, like, hh in (("plain all", "plain", plain), ("joint", "tied", h)):
        r, F, _ = Tie(e["p"], track - e["y"], noise[like] + St, one(hh), extra=e["extra"], bad=drop).leave_one_out()
        out[m] = (track[q] - r[q], F[q])
    # a withheld star's own noise as the known stars predict it, not as its own residuals suggest
    own = {m: (white(e, hh) + block(typical))[q] for m, hh in (("plain", plain), ("tied", h), ("plain all", plain), ("joint", h))}
    return s[q], np.full(q.sum(), e["block"]), track[q], St[q], _gaia_error(e, d)[q], out, own, (len(p), len(s))


def single():
    """How well does each method place a withheld star in one exposure at full density?

    Judged twice: against the star's own track in these images, which tests the tie alone, and against its DR3 track, where the constant
    offset between the two catalogs' ideas of where the star is comes in as well. Standard errors resample both nights and stars.
    """
    d, X = load(), pickle.load(open(DATA / "solution.pkl", "rb"))
    (par, cov), (scale, block_sd), N, one = X["res"]["joint"], X["stars"], X["hyper"]["matern32 noise"], X["one"]
    typical = N.frac * one
    slim = {**{k: d[k] for k in ("ra", "dec", "cov", "gaia", "withheld")}, "prior": X["prior"], "known": X["known"]}
    with Pool(WORKERS) as p:
        R = p.map(_single, [({k: v for k, v in e.items() if k not in ("pix", "static")}, slim, X["hyper"]["plain"], X["hyper"][X["family"]], par, cov, scale, block_sd, typical, dr) for e, dr in zip(d["exposures"], X["drop"], strict=True)], chunksize=8)
    s, block, track, St, gaia = (np.concatenate([r[i] for r in R]) for i in range(5))
    slow = (N.season(typical[s]) / 1e3) ** 2
    offset = (N.offset**2 + (N.offset_frac * one[s]) ** 2) / 1e6
    I = lambda v: v[:, None, None] * np.eye(2)
    G, rng = d["G"][s], np.random.default_rng(0)
    far = d["withheld"] & (np.hypot(*par[:, :2].T) > 200)  # a star 0.2 arcsec or more from its Gaia place
    out = dict(detections=len(s), stars=len(set(s)), known=float(np.median([r[7][0] for r in R])), all=float(np.median([r[7][1] for r in R])), displaced=int(far.sum()))
    print(f"{len(s)} detections of {out['stars']} withheld stars; reference stars per exposure: {out['known']:.0f} known, {out['all']:.0f} in all; {out['displaced']} star(s) more than 0.2 arcsec from Gaia")
    for truth in ("own track", "DR3", "DR3, displaced star left out"):
        print(f"against {truth}: rms (mas) and error ratio")
        for lo, hi in ((15, 18), (18, 19), (19, 20), (20, 21.5)):
            k = (G >= lo) & (G < hi) & ~(far[s] if "left out" in truth else np.zeros(len(s), bool))
            b, st = (np.unique(v[k], return_inverse=True)[1] for v in (block, s))
            w = np.array([np.bincount(rng.integers(0, b.max() + 1, b.max() + 1), minlength=b.max() + 1)[b] * np.bincount(rng.integers(0, st.max() + 1, st.max() + 1), minlength=st.max() + 1)[st] for _ in range(400)], float)
            boot, row = {}, dict(n=int(k.sum()), stars=len(set(s[k])))
            for m in SINGLE:
                y, F = (np.concatenate([r[5][m][i] for r in R])[k] for i in (0, 1))
                S = np.concatenate([r[6][m] for r in R])[k]
                e, C = (y - track[k], F + S + St[k] + I(slow[k])) if truth == "own track" else (y, F + S + gaia[k] + I(slow[k] + offset[k]))
                z2, e2 = (metrics.whiten(e, C) ** 2).sum(1), (e**2).sum(1)
                boot[m] = np.sqrt(w @ e2 / (2 * w.sum(1)))
                row[m] = dict(rms=float(1e3 * np.sqrt(e2.mean() / 2)), rms_se=float(1e3 * boot[m].std()), ratio=float(np.sqrt(z2.mean() / 2)), ratio_se=float(np.std(np.sqrt(w @ z2 / (2 * w.sum(1))))), frame=float(1e3 * np.sqrt(np.mean(np.einsum("nii->n", F)) / 2)))
                row[m]["relative"], row[m]["relative_se"] = row[m]["rms"] / row["plain"]["rms"], float(np.std(boot[m] / boot["plain"]))
            out[f"{truth} {lo}-{hi}"] = row
            print(f"  G={lo}-{hi}: {row['n']:6d} of {row['stars']:3d} stars   " + "   ".join(f"{m} {row[m]['rms']:.2f} {row[m]['ratio']:.2f}±{row[m]['ratio_se']:.2f}" + (f" (gain {100 * (1 - row[m]['relative']):.1f}±{100 * row[m]['relative_se']:.1f}%)" if m != "plain" else "") for m in SINGLE))
    json.dump(out, open(DATA / "single.json", "w"), indent=1)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["prepare", "learn", "solve", "single", "few"]:
        {"prepare": prepare, "learn": learn_hyper, "solve": solve, "few": few, "loose": loose, "single": single, "report": stored_report}[step]()
