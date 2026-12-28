"""SDSS Stripe 82 against Gaia: how honest and how accurate is a tie, as a function of the number of reference stars?

Everything starts from pixel positions. For each camera column the training frames give a nominal linear map, a static distortion
along the CCD column and a colour term; the shift of every frame is left free. Hyperparameters come from training patches of sky and
all scores from test patches, which share no star with them.

  python experiments/stripe82/run.py prepare   frames as (positions, offsets, covariances), static terms removed
  python experiments/stripe82/run.py learn     hyperparameters
  python experiments/stripe82/run.py rivals    hyperparameters of the rival methods, from the same training frames
  python experiments/stripe82/run.py score     every method against the number of reference stars
  python experiments/stripe82/run.py motions   tie every test star at every epoch, fit its motion, and store the predictions

Gaia DR3 only. DR4 is read by unseal.py, after the method is frozen.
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

from pybast import Hyper, Tie, fit_hyper, geometry, metrics

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "baselines"))
DATA = ROOT / "data" / "stripe82"
CENTER = np.array([1024.0, 744.5])  # colc, rowc of the frame centre
NS = (3, 4, 5, 6, 8, 12, 20, 40)
MIN_STARS = 25
WORKERS = 14


def split(fields):
    """Alternate patches of sky between training and test."""
    f = np.array(sorted(set(fields)))
    return {k: ("train" if i % 2 == 0 else "test") for i, k in enumerate(f)}


# --- prepare ------------------------------------------------------------------------------------------------------------


def prepare():
    det = pd.read_parquet(DATA / "detections.parquet")
    exp = pd.read_parquet(DATA / "exposures.parquet").set_index("exposure")
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    det = det[np.isfinite(det[["x", "y", "sx", "sy"]]).all(axis=1) & (det.sx > 0) & (det.sy > 0) & (det.star > 0)]
    role = split(exp.field)
    frames = []
    for name, d in det.groupby("exposure", sort=True):
        if len(d) < MIN_STARS:
            continue
        e = exp.loc[name]
        r = {c: v.to_numpy() for c, v in ref.loc[d.star].items()}
        a, Sa = geometry.at_epoch(r, e.mjd, e.ra0, e.dec0)
        pix = d[["x", "y"]].to_numpy(float) - CENTER
        cam = str(name).split("-")[1]
        frames.append(dict(name=name, field=e.field, role=role[e.field], cam=cam, mjd=float(e.mjd), ra0=float(e.ra0), dec0=float(e.dec0), pix=pix, a=a, Sa=Sa,
                           Sp=geometry.pixel_covariance(d.sx.to_numpy(float), d.sy.to_numpy(float), np.nan_to_num(d.rho.to_numpy(float))), star=d.star.to_numpy(), G=r["phot_g_mean_mag"], color=r["bp_rp"], mag=d.mag.to_numpy(float)))
    # nominal map per camera column: the median of the training frames' linear fits
    nominal, static = {}, {}
    for cam in sorted({f["cam"] for f in frames}):
        J = []
        for f in frames:
            if f["cam"] == cam and f["role"] == "train":
                w = 1 / np.sqrt(np.einsum("nii->n", f["Sp"]) * 0.4**2 / 2 + 0.03**2)
                j, t = geometry.linear_map(*f["pix"].T, f["a"], w)
                r = f["a"] - f["pix"] @ j.T - t
                ok = np.abs(r).max(1) < 0.25
                if ok.sum() >= 15:
                    J.append(geometry.linear_map(*f["pix"][ok].T, f["a"][ok], w[ok])[0])
        nominal[cam] = np.median(J, axis=0)
        spread = np.std(J, axis=0) * 300 / 0.396 * 1e3
        print(f"camcol {cam}: {len(J)} training frames, scale {np.sqrt(abs(np.linalg.det(nominal[cam]))):.6f} arcsec/px, frame-to-frame scatter at 300 arcsec (mas): {np.round(spread, 1).tolist()}")
    # static distortion along the column and a colour term, from training frames: residuals after each frame's own affine
    for cam, J in nominal.items():
        X, Y, W = [], [], []
        for f in frames:
            if f["cam"] != cam:
                continue
            f["p"] = f["pix"] @ J.T
            f["u"] = f["a"] - f["p"]
            f["S"] = f["Sa"] + np.einsum("ij,njk,lk->nil", J, f["Sp"], J)
            if f["role"] == "train":
                s = np.sqrt(np.einsum("nii->n", f["S"]) / 2 + 0.02**2)
                B = np.c_[np.ones(len(s)), f["pix"] / 1000]
                b = np.linalg.lstsq(B / s[:, None], f["u"] / s[:, None], rcond=None)[0]
                r = f["u"] - B @ b
                c = np.nan_to_num(f["color"] - 1.2)
                ok = (np.abs(r).max(1) < 0.2) & np.isfinite(f["color"])
                g = design(f["pix"], c)
                # the same affine is projected out of the design, so it is not biased by having been fitted first
                g = g - B @ np.linalg.lstsq(B / s[:, None], g / s[:, None], rcond=None)[0]
                X.append(g[ok]), Y.append(r[ok]), W.append(1 / s[ok])
        X, Y, W = np.concatenate(X), np.concatenate(Y), np.concatenate(W)[:, None]
        static[cam] = np.linalg.lstsq(X * W, Y * W, rcond=None)[0]
        fit = design(np.c_[np.linspace(-1000, 1000, 9), np.zeros(9)], np.zeros(9)) @ static[cam]
        print(f"camcol {cam}: static column distortion peak-to-peak {1e3 * np.ptp(fit, 0).round(4)} mas; colour term {1e3 * static[cam][0].round(5)} mas per mag; {len(X)} stars")
    for f in frames:
        c = np.nan_to_num(f["color"] - 1.2)
        f["u"] = f["u"] - design(f["pix"], c) @ static[f["cam"]]
        f["center"] = np.zeros(2)
        f["extra"] = c[:, None]  # refraction varies from run to run, so each frame also gets its own colour term, with a learned prior
        # remove the bulk pointing offset so that numbers stay small; the shift is free in every fit, so this has no effect on it
        f["shift"] = np.median(f["u"], 0)
        f["u"] = f["u"] - f["shift"]
        # a frame-level sanity cut on gross mismatches, far outside anything the outlier model is meant for
        k = np.abs(f["u"] - np.median(f["u"], 0)).max(1) < 1.5
        for q in ("pix", "a", "Sa", "Sp", "star", "G", "color", "mag", "p", "u", "S", "extra"):
            f[q] = f[q][k]
    pickle.dump(dict(frames=frames, nominal=nominal, static=static), open(DATA / "frames.pkl", "wb"))
    n = np.array([len(f["star"]) for f in frames])
    print(f"{len(frames)} frames ({sum(f['role'] == 'train' for f in frames)} training), stars per frame median {np.median(n):.0f}, range {n.min()}-{n.max()}")


def design(pix, color):
    """Static terms, one set per camera column: color, the optical distortion along the CCD column, and the difference between the
    tangent plane and the flat (RA, Dec) grid that a drift scan writes, which has x*y and y^2 terms growing with |Dec|."""
    c, r = pix.T / 1000
    return np.c_[color, c**2, c**3, c**4, c**5, c * r, r**2]


def load(role):
    d = pickle.load(open(DATA / "frames.pkl", "rb"))
    return [f for f in d["frames"] if f["role"] == role]


# --- learn --------------------------------------------------------------------------------------------------------------


def learn(n_train=160):
    F = load("train")
    rng = np.random.default_rng(1)
    F = [F[i] for i in np.sort(rng.permutation(len(F))[:n_train])]
    ex = [(f["p"], f["u"], f["S"], f["center"], f["extra"]) for f in F]
    t0 = time.time()
    start = Hyper(amp=(0.02, 0.02), scale=(200.0, 400.0), jitter=(0.01, 0.01), amp_spread=0.4, plate_sd=(float("inf"), 0.03), extra_sd=0.004, p_out=0.02, sig_out=0.2)
    out = {}
    for fam in ("matern32", "exp"):
        r = fit_hyper(ex, replace(start, family=fam), free=("amp", "scale", "jitter", "amp_spread", "err_scale", "plate_sd", "extra_sd"), workers=WORKERS)
        out[fam] = r
        print(f"{fam:9s} lnZ {r.logz:.1f}  {r.hyper}  [{time.time() - t0:.0f} s]")
    best = max(out, key=lambda k: out[k].logz)
    full = out[best].hyper
    nod = fit_hyper(ex, full.without_distortion(), free=("jitter", "err_scale", "plate_sd"), workers=WORKERS).hyper
    nodf = fit_hyper(ex, nod.flat(), free=("jitter", "err_scale"), workers=WORKERS).hyper
    flat = fit_hyper(ex, full.flat(), free=("amp", "scale", "jitter", "amp_spread", "err_scale"), workers=WORKERS).hyper
    H = {"joint + plate prior": full, "joint": flat, "no distortion + plate prior": nod, "no distortion": nodf}
    pickle.dump(H, open(DATA / "hyper.pkl", "wb"))
    for k, v in H.items():
        print(k, v)


def rivals(n_train=160):
    """The rivals get the same training frames, and the static and color corrections, which are common to all methods."""
    import methods as M

    F = load("train")
    F = [F[i] for i in np.sort(np.random.default_rng(1).permutation(len(F))[:n_train])]
    ex = [dict(xy=f["p"], u=f["u"], S=f["S"], mag=f["G"]) for f in F]
    jobs = {"fit_then_gp": (M.fit_then_gp, ex[:80], {}), **{("local_linear", n): (M.local_linear, ex, dict(n_ref=n)) for n in NS if n >= 5}}
    with Pool(len(jobs)) as p:
        out = dict(zip(jobs, p.starmap(_fit_rival, jobs.values()), strict=True))
    out["fit_then_gp"]["clip"] = 4.0  # the published recipes clip stars that disagree with the polynomial
    pickle.dump(out, open(DATA / "rivals.pkl", "wb"))
    for k, v in out.items():
        print(k, {a: np.round(b, 5).tolist() if isinstance(b, np.ndarray) else b for a, b in v.items()})


def _fit_rival(method, exposures, kw):
    return method.fit_hyper(exposures, **kw)


# --- score --------------------------------------------------------------------------------------------------------------


def _clean(args):
    """Test stars that are not blunders, judged once from all the frame's other stars, so that every method is scored on the same ones."""
    f, h = args
    T = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"])
    r, _, C = T.leave_one_out()
    return (T.p_bad < 0.5) & (np.sqrt((metrics.whiten(r, C) ** 2).sum(1) / 2) < 5)


def _score_frame(args):
    f, N, reps, seed, H, methods, rivals = args
    rng = np.random.default_rng([seed, N])
    n = len(f["star"])
    out = {m: [] for m in methods}
    for _ in range(reps):
        k = rng.permutation(n)
        a, b = k[:N], k[N:]
        b = b[f["clean"][b]]  # reference stars may still be bad: the tie has to cope with those
        if len(b) == 0:
            continue
        for m in methods:
            try:
                if m in H:
                    mu, C = Tie(f["p"][a], f["u"][a], f["S"][a], H[m], center=f["center"], extra=f["extra"][a]).predict(f["p"][b], f["S"][b], extra=f["extra"][b])
                else:
                    import methods as M

                    h = rivals.get((m, N), rivals.get(m))
                    mu, C = M.predict_star(getattr(M, m), dict(xy=f["p"][a], u=f["u"][a], S=f["S"][a], mag=f["G"][a]), f["p"][b], f["S"][b], h, f["G"][b])
            except (ValueError, np.linalg.LinAlgError):
                continue
            out[m].append((f["u"][b] - mu, C, f["S"][b], np.full(len(b), f["mjd"]), f["G"][b]))
    return f["field"], N, {m: tuple(np.concatenate([g[i] for g in v]) for i in range(5)) for m, v in out.items() if v}


def score(n_test=160, reps=6):
    H = pickle.load(open(DATA / "hyper.pkl", "rb"))
    F = load("test")
    rng = np.random.default_rng(2)
    F = [F[i] for i in np.sort(rng.permutation(len(F))[:n_test])]
    rivals = pickle.load(open(DATA / "rivals.pkl", "rb")) if (DATA / "rivals.pkl").exists() else {}
    methods = list(H) + (["fit_then_gp", "local_linear"] if rivals else [])
    least = {"fit_then_gp": 4, "local_linear": 5, "joint": 4, "no distortion": 4}
    jobs = [(f, N, reps, i, H, [m for m in methods if N >= least.get(m, 3)], rivals) for i, f in enumerate(F) for N in NS if len(f["star"]) >= N + 5]
    t0 = time.time()
    with Pool(WORKERS) as p:
        for f, c in zip(F, p.map(_clean, [(f, H["joint + plate prior"]) for f in F], chunksize=4), strict=True):
            f["clean"] = c
        res = p.map(_score_frame, jobs, chunksize=2)
    print(f"{100 * (1 - np.mean(np.concatenate([f['clean'] for f in F]))):.2f}% of test stars set aside as blunders; {len(set(np.concatenate([f['star'] for f in F])))} distinct stars in {len({f['field'] for f in F})} patches")
    summarise(res, methods, len(F), t0)


def summarise(res, methods, nf, t0, lim=5.0):
    """Metrics per method and number of stars, on the same clean stars for all methods. No residual is dropped here; the fraction beyond
    ``lim`` predicted sigma is reported. Standard errors come from resampling patches of sky, using sums per patch."""
    table = {m: {} for m in methods}
    rng = np.random.default_rng(0)
    for N in NS:
        for m in methods:
            G = {}
            for field, n, o in res:
                if n == N and m in o:
                    G.setdefault(field, []).append(o[m][:3])
            if not G:
                continue
            sums, E, CC, SS, lost, every = [], [], [], [], 0, []
            for v in G.values():
                e, C, S = (np.concatenate([x[i] for x in v]) for i in range(3))
                z = metrics.whiten(e, C)
                every.append((z**2).sum())
                lost += int((np.sqrt((z**2).sum(1) / 2) > lim).sum())
                k = np.ones(len(z), bool)
                b = k & (np.sqrt(np.einsum("nii->n", S) / 2) < 0.010)
                sums.append([(z[k] ** 2).sum(), 2 * k.sum(), (e[b] ** 2).sum(), 2 * b.sum(), 2 * len(k)])
                E.append(e[k]), CC.append(C[k]), SS.append(S[k])
            s = metrics.summary(np.concatenate(E), np.concatenate(CC), np.concatenate(SS))
            q = np.array(sums)
            t = q[rng.integers(0, len(q), (1000, len(q)))].sum(1)
            table[m][N] = {**s, "beyond5": lost / (q[:, 4].sum() / 2), "ratio_se": float(np.std(np.sqrt(t[:, 0] / t[:, 1]))), "rms_se": float(1e3 * np.std(np.sqrt(t[:, 2] / t[:, 3]))), "ratio_all": float(np.sqrt(sum(every) / q[:, 4].sum())), "fields": len(q)}
    json.dump(table, open(DATA / "score.json", "w"), indent=1)
    print(f"{nf} test frames [{time.time() - t0:.0f} s]   error ratio / rms of bright stars (mas) / % beyond 5 sigma\n{'N':28s}" + "".join(f"{n:>17d}" for n in NS))
    for m in methods:
        print(f"{m:28s}" + "".join(f"{table[m][n]['ratio']:6.2f}/{table[m][n]['rms']:5.1f}/{100 * table[m][n]['beyond5']:4.1f} " if n in table[m] else f"{'-':>17s}" for n in NS))
    print("one-dimensional 68.3% / 95.4% coverage")
    for m in methods:
        print(f"{m:28s}" + "".join(f"{100 * table[m][n]['cov68']:9.1f}/{100 * table[m][n]['cov95']:5.1f}  " if n in table[m] else f"{'-':>17s}" for n in NS))


# --- motions ------------------------------------------------------------------------------------------------------------


def _tie_all(args):
    """Tied position of every star of a frame, each from all the others, as an offset from its Gaia DR3 track."""
    f, h = args
    r, _, T = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"]).leave_one_out()
    run = int(str(f["name"]).split("-")[0])
    edge = np.abs(f["pix"][:, 1])  # distance from the middle row: frames overlap by 128 rows, so some stars appear in two frames of a run
    return f["star"], -r, T - h.err_scale**2 * f["Sa"], np.full(len(r), f["mjd"]), np.full(len(r), run), edge  # the star's own Gaia error is not part of its tied position


def motions(min_epochs=15):
    from pybast.motion import fit_motion

    H = pickle.load(open(DATA / "hyper.pkl", "rb"))
    F = [f for f in load("test") if len(f["star"]) >= MIN_STARS]
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    rows = []
    for method in ("joint + plate prior", "no distortion"):
        with Pool(WORKERS) as p:
            R = p.map(_tie_all, [(f, H[method]) for f in F], chunksize=4)
        star, d, C, t, run, edge = (np.concatenate([x[i] for x in R]) for i in range(6))
        o = np.lexsort((edge, run, star))  # the same photons must not count twice: keep the detection nearer its frame's middle
        first = np.r_[True, (np.diff(star[o]) != 0) | (np.diff(run[o]) != 0)]
        star, d, C, t = star[o][first], d[o][first], C[o][first], t[o][first]
        order = np.argsort(star, kind="stable")
        star, d, C, t = star[order], d[order], C[order], t[order]
        ids, first, count = np.unique(star, return_index=True, return_counts=True)
        g = ref.loc[ids]
        P = geometry.gaia_covariance({c: v.to_numpy() for c, v in g.items()})
        for i, (s, a, n) in enumerate(zip(ids, first, count, strict=True)):
            if n < min_epochs:
                continue
            k = slice(a, a + n)
            z = np.sqrt(np.sum(metrics.whiten(d[k] - np.median(d[k], 0), C[k]) ** 2, 1) / 2)
            ok = z < 5  # single-epoch blunders
            if ok.sum() < min_epochs:
                continue
            args = (d[k][ok], C[k][ok], t[k][ok], g.ra.iloc[i], g.dec.iloc[i])
            assert len(np.unique(np.round(t[k], 3))) == n
            wide = np.diag(np.square([500.0, 500.0, max(1.0, P[i, 2, 2] ** 0.5), 500.0, 500.0]))
            alone, both = fit_motion(*args, prior=(np.zeros(5), wide)), fit_motion(*args, prior=(np.zeros(5), P[i]))
            row = dict(source_id=int(s), method=method, epochs=int(ok.sum()), G=float(g.phot_g_mean_mag.iloc[i]), bp_rp=float(g.bp_rp.iloc[i]), chi2=both.chi2, dof=both.dof)
            for name, m in (("sdss", alone), ("both", both)):
                for j, q in enumerate(("east", "north", "parallax", "pmra", "pmdec")):
                    row[f"{name}_{q}"], row[f"{name}_{q}_err"] = float(m.par[j]), float(m.err[j])
                row[f"{name}_pm_corr"] = float(m.cov[3, 4] / m.err[3] / m.err[4])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(DATA / "predictions.parquet")
    for m, o in out.groupby("method"):
        b = o[o.G < 20]
        print(f"{m}: {len(o)} stars, median epochs {o.epochs.median():.0f}, chi2/dof {(o.chi2.sum() / o.dof.sum()):.3f}; median proper-motion error (mas/yr) SDSS alone {o.sdss_pmra_err.median():.2f}, with DR3 {o.both_pmra_err.median():.3f}, DR3 {ref.loc[o.source_id].pmra_error.median():.3f}")
        print(f"   SDSS alone minus DR3, in sigma (G<20): RA {np.std(b.sdss_pmra / np.hypot(b.sdss_pmra_err, ref.loc[b.source_id].pmra_error.to_numpy())):.3f}  Dec {np.std(b.sdss_pmdec / np.hypot(b.sdss_pmdec_err, ref.loc[b.source_id].pmdec_error.to_numpy())):.3f}")


if __name__ == "__main__":
    for step in sys.argv[1:] or ["prepare", "learn", "rivals", "score"]:
        globals()[step]()
