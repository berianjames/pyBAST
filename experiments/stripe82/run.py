"""SDSS Stripe 82 against Gaia: how honest and how accurate is a tie, as a function of the number of reference stars?

Everything starts from pixel positions. For each camera column the training frames give a nominal linear map, a static distortion
along the CCD column and a colour term; the shift of every frame is left free. Hyperparameters come from training patches of sky and
all scores from test patches, which share no star with them.

  python experiments/stripe82/run.py prepare   frames as (positions, offsets, covariances), static terms removed
  python experiments/stripe82/run.py learn     hyperparameters
  python experiments/stripe82/run.py rivals    hyperparameters of the rival methods, from the same training frames
  python experiments/stripe82/run.py score     every method against the number of reference stars
  python experiments/stripe82/run.py offsets   how far a star's SDSS positions are off at every epoch alike
  python experiments/stripe82/run.py motions   tie every test star at every epoch, fit its motion, and store the predictions

FOLD=1 in the environment swaps the two halves of the sky; its files end in _b. WORKERS sets the number of processes.
Gaia DR3 only. DR4 is read by unseal.py, after the method is frozen.
"""

import json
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
sys.path.insert(0, str(ROOT / "experiments"))
import fewstar

from pybast import Hyper, Tie, geometry, metrics
from pybast.motion import fit_motion

DATA = ROOT / "data" / "stripe82"
CENTER = np.array([1024.0, 744.5])  # colc, rowc of the frame centre
MIN_STARS = 25
WORKERS = int(os.environ.get("WORKERS", 14))
FOLD = int(os.environ.get("FOLD", 0))


def path(name):
    p = DATA / name
    return p.with_stem(p.stem + "_b") if FOLD else p


def split(fields):
    """Alternate patches of sky between training and test."""
    f = np.array(sorted(set(fields)))
    return {k: ("train" if i % 2 == FOLD else "test") for i, k in enumerate(f)}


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
    pickle.dump(dict(frames=frames, nominal=nominal, static=static), open(path("frames.pkl"), "wb"))
    n = np.array([len(f["star"]) for f in frames])
    print(f"{len(frames)} frames ({sum(f['role'] == 'train' for f in frames)} training), stars per frame median {np.median(n):.0f}, range {n.min()}-{n.max()}")


def design(pix, color):
    """Static terms, one set per camera column: color, the optical distortion along the CCD column, and the difference between the
    tangent plane and the flat (RA, Dec) grid that a drift scan writes, which has x*y and y^2 terms growing with |Dec|."""
    c, r = pix.T / 1000
    return np.c_[color, c**2, c**3, c**4, c**5, c * r, r**2]


def load(role):
    d = pickle.load(open(path("frames.pkl"), "rb"))
    return [f for f in d["frames"] if f["role"] == role]


# --- learn --------------------------------------------------------------------------------------------------------------


def learn(n_train=160):
    start = Hyper(amp=(0.02, 0.02), scale=(200.0, 400.0), jitter=(0.01, 0.01), amp_spread=0.4, plate_sd=(float("inf"), 0.03), extra_sd=0.004, p_out=0.02, sig_out=0.2)
    pickle.dump(fewstar.learn(fewstar.subset(load("train"), n_train, 1), start, ("matern32", "exp"), WORKERS), open(path("hyper.pkl"), "wb"))


def rivals(n_train=160):
    pickle.dump(fewstar.learn_rivals(fewstar.subset(load("train"), n_train, 1), WORKERS), open(path("rivals.pkl"), "wb"))


def score(n_test=160):
    H, R = (pickle.load(open(path(f), "rb")) for f in ("hyper.pkl", "rivals.pkl"))
    json.dump(fewstar.score(fewstar.subset(load("test"), n_test, 2), H, R, WORKERS), open(path("score.json"), "w"), indent=1)


# --- motions ------------------------------------------------------------------------------------------------------------


def _tie_all(args):
    """Tied position of every star of a frame, each from all the others, as an offset from its Gaia DR3 track."""
    f, h = args
    r, _, T = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"]).leave_one_out()
    run = int(str(f["name"]).split("-")[0])
    edge = np.abs(f["pix"][:, 1])  # distance from the middle row: frames overlap by 128 rows, so some stars appear in two frames of a run
    return f["star"], -r, T - h.err_scale**2 * f["Sa"], np.full(len(r), f["mjd"]), np.full(len(r), run), edge  # the star's own Gaia error is not part of its tied position


def epochs(role, h, min_epochs=15):
    """Every star of that half of the sky tied at every epoch: its id, offsets from its DR3 track, covariances and dates."""
    F = [f for f in load(role) if len(f["star"]) >= MIN_STARS]
    with Pool(WORKERS) as p:
        R = p.map(_tie_all, [(f, h) for f in F], chunksize=4)
    star, d, C, t, run, edge = (np.concatenate([x[i] for x in R]) for i in range(6))
    o = np.lexsort((edge, run, star))  # the same photons must not count twice: keep the detection nearer its frame's middle
    first = np.r_[True, (np.diff(star[o]) != 0) | (np.diff(run[o]) != 0)]
    star, d, C, t = star[o][first], d[o][first], C[o][first], t[o][first]
    ids, first, count = np.unique(star, return_index=True, return_counts=True)
    for s, a, n in zip(ids, first, count, strict=True):
        k = slice(a, a + n)
        if n < min_epochs:
            continue
        assert len(np.unique(np.round(t[k], 3))) == n
        ok = np.sqrt(np.sum(metrics.whiten(d[k] - np.median(d[k], 0), C[k]) ** 2, 1) / 2) < 5  # single-epoch blunders
        if ok.sum() >= min_epochs:
            yield int(s), d[k][ok], C[k][ok], t[k][ok]


def constant_offset(d, C, t, ra, dec, P):
    """What the epochs say about an offset (mas) common to all of them, given the star's DR3 solution: value, covariance, and the error of one epoch."""
    m = fit_motion(d, C, t, ra, dec, prior=(np.zeros(5), P), groups=np.zeros(len(t)), group_sd=1e4)
    return m.offsets[0], m.offsets_cov, 1e3 * np.sqrt(np.median(np.einsum("nii->n", C) / 2))


def _offset_terms(b, V, s1, q):
    """Log likelihood of each star's offset under the two parts of the mixture: ordinary stars, and blends and the like."""
    out = []
    for f, s in ((1 - q["bad"], np.hypot(q["floor"], q["frac"] * s1)), (q["bad"], np.full(len(s1), q["wide"]))):
        z = V + (s**2)[:, None, None] * np.eye(2)
        out.append(np.log(f) - 0.5 * np.einsum("ni,nij,nj->n", b, np.linalg.inv(z), b) - 0.5 * np.log(np.linalg.det(z)))
    return np.array(out)


def offsets():
    """A star's SDSS positions can be off by the same amount at every epoch: a faint neighbor, an unmodeled color effect, the errors of its
    reference stars. Epochs cannot reveal that, but comparison with Gaia can. Its spread is learned here from the training patches and DR3:
    a floor plus a fraction of the star's single-epoch error, and a small share of stars with much larger offsets."""
    from scipy.optimize import minimize

    H, out = pickle.load(open(path("hyper.pkl"), "rb")), {}
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    for method in ("joint + plate prior", "no distortion"):
        E = list(epochs("train", H[method]))
        g = ref.loc[[e[0] for e in E]]
        P = geometry.gaia_covariance({c: v.to_numpy() for c, v in g.items()})
        b, V, s1 = (np.array(x) for x in zip(*[constant_offset(*e[1:], a, c, p) for e, a, c, p in zip(E, g.ra, g.dec, P, strict=True)], strict=True))
        unpack = lambda v: dict(floor=np.exp(v[0]), frac=np.exp(v[1]), wide=np.exp(v[2]), bad=1 / (1 + np.exp(-v[3])))
        r = minimize(lambda v: -np.logaddexp(*_offset_terms(b, V, s1, unpack(v))).sum(), [0.3, -2.5, 2.7, -3.0], method="Nelder-Mead", options=dict(maxiter=2000, xatol=1e-3, fatol=1e-2))
        out[method] = {k: float(v) for k, v in unpack(r.x).items()}
        z = metrics.whiten(b, V + (np.hypot(out[method]["floor"], out[method]["frac"] * s1) ** 2)[:, None, None] * np.eye(2))
        print(f"{method}: {len(E)} training stars; offset {out[method]['floor']:.2f} mas plus {100 * out[method]['frac']:.1f}% of the single-epoch error; {100 * out[method]['bad']:.1f}% of stars {out[method]['wide']:.0f} mas; robust error ratio {1.4826 * np.median(np.abs(z)):.2f}, without the offset {1.4826 * np.median(np.abs(metrics.whiten(b, V))):.2f}")
    json.dump(out, open(path("offset.json"), "w"), indent=1)


def motions():
    H, Q = pickle.load(open(path("hyper.pkl"), "rb")), json.load(open(path("offset.json")))
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    rows = []
    for method in ("joint + plate prior", "no distortion"):
        E = list(epochs("test", H[method]))
        g = ref.loc[[e[0] for e in E]]
        P = geometry.gaia_covariance({c: v.to_numpy() for c, v in g.items()})
        for i, (s, d, C, t) in enumerate(E):
            args = (d, C, t, g.ra.iloc[i], g.dec.iloc[i])
            b, V, s1 = constant_offset(*args, P[i])
            q = Q[method]
            terms = _offset_terms(b[None], V[None], np.array([s1]), q)[:, 0]
            bad = float(np.exp(terms[1] - np.logaddexp(*terms)))
            sd = q["wide"] if bad > 0.5 else float(np.hypot(q["floor"], q["frac"] * s1))
            wide = np.diag(np.square([500.0, 500.0, max(1.0, P[i, 2, 2] ** 0.5), 500.0, 500.0]))
            fits = dict(sdss=fit_motion(*args, prior=(np.zeros(5), wide)), naive=fit_motion(*args, prior=(np.zeros(5), P[i])), both=fit_motion(*args, prior=(np.zeros(5), P[i]), groups=np.zeros(len(t)), group_sd=sd))
            row = dict(source_id=s, method=method, epochs=len(t), G=float(g.phot_g_mean_mag.iloc[i]), bp_rp=float(g.bp_rp.iloc[i]), chi2=fits["naive"].chi2, dof=fits["naive"].dof, offset_sd=sd, p_blend=bad)
            for name, m in fits.items():
                for j, c in enumerate(("east", "north", "parallax", "pmra", "pmdec")):
                    row[f"{name}_{c}"], row[f"{name}_{c}_err"] = float(m.par[j]), float(m.err[j])
                row[f"{name}_pm_corr"] = float(m.cov[3, 4] / m.err[3] / m.err[4])
            # the weighted mean position, per axis, with its error if the epochs were independent, and its date
            w = 1e-6 / C[:, [0, 1], [0, 1]]
            for a, c in enumerate(("east", "north")):
                row[f"mean_{c}"], row[f"mean_{c}_err"], row[f"mean_{c}_mjd"] = float(1e3 * (w[:, a] * d[:, a]).sum() / w[:, a].sum()), float(w[:, a].sum() ** -0.5), float((w[:, a] * t).sum() / w[:, a].sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(path("predictions.parquet"))
    for m, o in out.groupby("method"):
        b, r = o[o.G < 20], ref.loc[o.source_id]
        print(f"{m}: {len(o)} stars, median epochs {o.epochs.median():.0f}, chi2/dof {(o.chi2.sum() / o.dof.sum()):.3f}, {100 * (o.p_blend > 0.5).mean():.1f}% with large offsets; median proper-motion error (mas/yr) SDSS alone {o.sdss_pmra_err.median():.2f}, with DR3 {o.both_pmra_err.median():.3f} (ignoring offsets {o.naive_pmra_err.median():.3f}), DR3 {r.pmra_error.median():.3f}")
        print(f"   SDSS alone minus DR3, in sigma (G<20): RA {np.std(b.sdss_pmra / np.hypot(b.sdss_pmra_err, ref.loc[b.source_id].pmra_error.to_numpy())):.3f}  Dec {np.std(b.sdss_pmdec / np.hypot(b.sdss_pmdec_err, ref.loc[b.source_id].pmdec_error.to_numpy())):.3f}")


if __name__ == "__main__":
    for step in sys.argv[1:] or ["prepare", "learn", "rivals", "score"]:
        globals()[step]()
