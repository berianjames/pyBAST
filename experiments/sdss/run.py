"""SDSS Stripe 82 against Gaia DR4: what the camera and the air do to every image, and how good a tie of a single image is.

Everything starts from pixel positions. From the images of half of the patches of sky we learn, together, the fixed distortion of each camera
column, the shift of blue against red stars by the optics, the strength of the refraction by the air, and the statistics of what differs from
image to image (pybast.instrument). All scores come from the other half, which has no star in common with the first. Then the halves are swapped.

  python experiments/sdss/run.py prepare      images as (positions, reference positions, covariances), with each star's refraction from its spectrum
  python experiments/sdss/run.py refraction   is the refraction what the spectra predict? All images, and each scan by itself
  python experiments/sdss/run.py by_color     the same for stars of each color; needs ``learn`` for the statistics of the images
  python experiments/sdss/run.py learn        the instrument, and the hyperparameters of our model and of the same model with parts removed
  python experiments/sdss/run.py rivals       settings of the other methods, from the same training images
  python experiments/sdss/run.py score        every method against the number of reference stars
  python experiments/sdss/run.py conventional everything learned once more for ties that know nothing about color
  python experiments/sdss/run.py fixed        the same with a color term for each camera column that never changes, the usual practice
  python experiments/sdss/run.py color        four ways to treat color, by the color of the star that is predicted
  python experiments/sdss/run.py motions      parallaxes and proper motions of the test stars from SDSS alone, against DR4
  python experiments/sdss/run.py pool         one table from the two halves, and a description of what was learned

FOLD=1 in the environment swaps the halves; its files end in _b. WORKERS sets the number of processes.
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
sys.path.insert(0, str(ROOT / "experiments"))
import colors
import fewstar
import record
from scipy.linalg import solve_triangular

from pybast import Hyper, Tie, geometry, instrument, metrics, refraction
from pybast.motion import fit_motion

DATA = ROOT / "data" / "sdss"
SPECTRA = ROOT / "data" / "gaia" / "sdss_chromatic.parquet"
SITE = (32.7803, -105.8203)  # Apache Point: latitude, longitude east
CENTER = np.array([1024.0, 744.5])  # colc, rowc of the frame centre
MIN_STARS, N_TRAIN, N_TEST, REPS, LIMIT, MIN_EPOCHS = 25, 160, 160, 6, 5.0, 15
SETTINGS = dict(min_stars=MIN_STARS, n_train=N_TRAIN, n_test=N_TEST, reps=REPS, limit=LIMIT, n_gp=80)
WORKERS = int(os.environ.get("WORKERS", 14))
FOLD = int(os.environ.get("FOLD", 0))
INF = float("inf")
START = Hyper(
    amp=(0.016, 0.021),
    scale=(150.0, 300.0),
    jitter=(0.003, 0.0045),
    err_scale=1.05,
    amp_spread=0.33,
    plate_sd=(INF, 0.05),
    extra_sd=0.04,
    p_out=0.01,
    sig_out=0.2,
)


def path(name, fold=None):
    p = DATA / name
    return p.with_stem(p.stem + "_b") if (FOLD if fold is None else fold) else p


def name(result):
    return f"sdss/{result}" + ("_b" if FOLD else "")


# --- images -------------------------------------------------------------------------------------------------------------


def build(det, exp, ref, min_stars=MIN_STARS):
    """Images as dicts. xy and u are filled in by ``nominal``, once the camera's linear maps are known."""
    det = det[np.isfinite(det[["x", "y", "sx", "sy"]]).all(axis=1) & (det.sx > 0) & (det.sy > 0) & (det.star > 0)].sort_values("exposure", kind="stable")
    exp, ref, spec = (
        exp.drop_duplicates("exposure").set_index("exposure"),
        ref.set_index("source_id"),
        pd.read_parquet(SPECTRA),
    )
    spec = spec.reindex(ref.index)
    row = pd.Series(np.arange(len(ref)), index=ref.index).loc[det.star].to_numpy()
    cat = {c: ref[c].to_numpy(float) for c in ref.columns if ref[c].dtype.kind == "f"}
    k, kerr, kind = spec.k_r.to_numpy(), spec.k_r_err.to_numpy(), spec.kind.to_numpy()
    X = det[["x", "y", "sx", "sy", "rho", "mag", "ra", "dec"]].to_numpy(float)
    star, names = det.star.to_numpy(), det.exposure.to_numpy()
    cut = np.r_[0, np.flatnonzero(names[1:] != names[:-1]) + 1, len(names)]
    out = []
    for a, b in zip(cut[:-1], cut[1:], strict=True):
        if b - a < min_stars:
            continue
        e, i, x = exp.loc[names[a]], row[a:b], X[a:b]
        pos, Sa = geometry.at_epoch({c: v[i] for c, v in cat.items()}, e.mjd, e.ra0, e.dec0)
        tanz, q = refraction.zenith(e.ra0, e.dec0, e.mjd, *SITE)
        out.append(
            dict(
                name=str(names[a]),
                field=e.field,
                group=str(e.run),
                cam=int(e.ccd) - 1,
                mjd=float(e.mjd),
                ra0=float(e.ra0),
                dec0=float(e.dec0),
                tanz=float(tanz),
                q=float(q),
                pix=x[:, :2] - CENTER,
                a=pos,
                Sa=Sa,
                Sp=geometry.pixel_covariance(x[:, 2], x[:, 3], np.nan_to_num(x[:, 4])),
                mag=x[:, 5],
                survey=geometry.project(x[:, 6], x[:, 7], e.ra0, e.dec0),
                star=star[a:b],
                G=cat["phot_g_mean_mag"][i],
                color=cat["bp_rp"][i],
                k=k[i],
                k_err=kerr[i],
                kind=kind[i],
                center=np.zeros(2),
            )
        )
    return out


def linear_maps(frames):
    """Typical linear map of each camera column: the median of the images' own fits."""
    maps = {}
    for cam in sorted({f["cam"] for f in frames}):
        J = []
        for f in frames:
            if f["cam"] == cam:
                w = 1 / np.sqrt(np.einsum("nii->n", f["Sp"]) * 0.4**2 / 2 + 0.03**2)
                j, t = geometry.linear_map(*f["pix"].T, f["a"], w)
                ok = np.abs(f["a"] - f["pix"] @ j.T - t).max(1) < 0.25
                if ok.sum() >= 15:
                    J.append(geometry.linear_map(*f["pix"][ok].T, f["a"][ok], w[ok])[0])
        maps[cam] = np.median(J, axis=0)
    return maps


def nominal(frames, maps, refracted=True):
    """Offsets from the nominal map, and their covariance: centroid, Gaia, and what is unknown about each star's refraction (Sk), unless the
    refraction is ignored."""
    for f in frames:
        J, z = maps[f["cam"]], 1e-3 * refraction.toward_zenith(f["tanz"], f["q"])
        f["xy"] = f["pix"] @ J.T
        f["Sk"] = refracted * (f["k_err"] ** 2)[:, None, None] * np.outer(z, z)
        f["Sb"] = np.einsum("ij,njk,lk->nil", J, f["Sp"], J) + f["Sk"]
        f["kz"] = refracted * f["k_err"][:, None] * z  # the same error in vector form: it is common to all epochs of a star
        f["S"] = f["Sa"] + f["Sb"]
        # the shift is free in every fit; taking the median out only keeps the numbers small
        u = f["a"] - f["xy"]
        f["shift"] = np.median(u, 0)
        f["u"] = u - f["shift"]
        f["extra"] = 1e-3 * f["k"][:, None]  # how much more or less than predicted this image displaces colors, in units of tan z
        keep = np.abs(f["u"]).max(1) < 1.5  # gross mismatches, far outside anything the outlier model is meant for
        for c, v in f.items():
            if isinstance(v, np.ndarray) and len(v) == len(keep) and c not in ("shift", "center"):
                f[c] = v[keep]
    return frames


def prepare():
    t0 = time.time()
    frames = build(*(pd.read_parquet(DATA / f"{t}.parquet") for t in ("detections", "exposures", "reference")))
    pickle.dump(frames, open(DATA / "frames.pkl", "wb"))
    n = np.array([len(f["star"]) for f in frames])
    out = dict(
        frames=len(frames),
        scans=len({f["group"] for f in frames}),
        patches=len({f["field"] for f in frames}),
        stars=len(set(np.concatenate([f["star"] for f in frames]))),
        detections=int(n.sum()),
        median_stars=float(np.median(n)),
        min_stars=int(n.min()),
        max_stars=int(n.max()),
        first_year=2000 + (min(f["mjd"] for f in frames) - 51544.5) / 365.25,
        last_year=2000 + (max(f["mjd"] for f in frames) - 51544.5) / 365.25,
    )
    record.save(
        "sdss/images",
        out,
        [DATA / "detections.parquet", DATA / "exposures.parquet", DATA / "reference.parquet", SPECTRA],
        SETTINGS,
    )
    print(out, f"[{time.time() - t0:.0f} s]")


def load(role=None):
    """The images of one half of the sky, or all. Alternate patches are for training and for test."""
    frames = pickle.load(open(DATA / "frames.pkl", "rb"))
    half = {k: ("train" if i % 2 == FOLD else "test") for i, k in enumerate(sorted({f["field"] for f in frames}))}
    return [f for f in frames if role is None or half[f["field"]] == role]


# --- what all images share ------------------------------------------------------------------------------------------------


def static_terms(pix):
    """The optical distortion along the CCD column, corrections to the linear map, and the difference between the tangent plane and the flat
    (RA, Dec) grid that a drift scan writes, which has x*y and y^2 terms growing with |Dec|."""
    c, r = pix.T / 1000
    return np.c_[c, r, c**2, c**3, c**4, c**5, c * r, r**2]


N_STATIC = 8


def refracts(treatment):
    return TREATMENTS[treatment]["air"] != "none"


class Shared:
    """The shared terms, for pybast.instrument: per camera column the static ones and two for color (constant and proportional to the
    distance from the middle of the CCD), each along both axes, and the strength of the refraction.

    air: "one" strength, "two" (east and north apart), or "none"; optics: with or without the camera's color terms."""

    def __init__(self, air="one", optics=True):
        self.air, self.optics = {"none": 0, "one": 1, "two": 2}[air], optics
        self.m = N_STATIC + 2 * optics
        self.n = self.air + 12 * self.m

    def __call__(self, im):
        n, a, m = len(im["pix"]), self.air, self.m
        k = 1e-3 * im["k"]
        B = np.c_[static_terms(im["pix"]), k, k * im["pix"][:, 0] / 1000][:, :m]
        D = np.zeros((n, 2, a + 2 * m))
        if a:
            s = refraction.shift(im["k"], im["tanz"], im["q"])
            D[:, 0, 0], D[:, 1, a - 1] = s[:, 0], s[:, 1]
        D[:, 0, a : a + m] = D[:, 1, a + m :] = B
        return np.r_[np.arange(a), a + 2 * m * im["cam"] + np.arange(2 * m)], D

    def optics_terms(self, theta):
        """(6 columns, 2 axes, 2 terms) of the camera's color terms."""
        return theta[self.air :].reshape(6, 2, self.m)[:, :, N_STATIC:]


def learn_instrument(frames, design, extra=True, n_hyper=60):
    ims = frames if extra else [{k: v for k, v in f.items() if k != "extra"} for f in frames]
    free = instrument.FREE + (("extra_sd",) if extra else ())
    return instrument.learn(ims, design, design.n, START, free=free, n_hyper=n_hyper, rounds=3, workers=WORKERS, maxiter=30)


def correct(frames, inst):
    """The images with the shared terms taken out, as experiments/fewstar.py wants them."""
    return [dict(f, p=f["xy"], u=f["u"] - inst.mean(f)) for f in frames]


# --- steps ----------------------------------------------------------------------------------------------------------------


COLOR_EDGES = np.array([-1, 0.3, 0.6, 0.8, 0.95, 1.15, 1.4, 1.7, 2.0, 2.3, 2.6, 2.9, 3.3, 6.0])  # BP-RP
ZERO_BIN = 5


class ByColor:
    """Refraction measured separately for stars of each color, with no prediction in it: one strength (in units of 10 mas at tan z = 1) per bin of
    BP-RP relative to the bin ZERO_BIN. Every bin also gets a constant shift along each axis, so that only the change with hour angle counts."""

    def __init__(self):
        self.fixed, self.k = Shared("none"), len(COLOR_EDGES) - 2
        self.n, self.bins = 3 * self.k + self.fixed.n, [i for i in range(self.k + 1) if i != ZERO_BIN]

    def which(self, color):
        return np.clip(np.searchsorted(COLOR_EDGES, color) - 1, 0, self.k)

    def __call__(self, im):
        c, X = self.fixed(im)
        j, k, D = self.which(im["color"]), self.k, np.zeros((len(im["k"]), 2, 3 * self.k))
        for q, i in enumerate(self.bins):
            m = j == i
            D[m, :, q] = refraction.shift(np.full(m.sum(), 10.0), im["tanz"], im["q"])
            D[m, 0, k + q] = D[m, 1, 2 * k + q] = 0.01
        return np.r_[np.arange(3 * k), c + 3 * k], np.concatenate([D, X], 2)

    def prior(self):
        return np.zeros(self.n), np.r_[np.full(self.k, INF), np.full(self.n - self.k, 3.0)]


def _by_color(args):
    """What one image says about the bins: from its measured offsets, and from the offsets that the prediction would cause, with the same weights."""
    im, D, h, theta = args
    c, X = D(im)
    tie = Tie(im["xy"], im["u"] - X @ theta[c], im["S"], h, center=im["center"], extra=im["extra"])
    s = tie.states[int(np.argmax(tie.weights))]
    both = np.c_[X.reshape(2 * tie.n, -1), im["u"].ravel(), refraction.shift(im["k"], im["tanz"], im["q"]).ravel()]
    Y = solve_triangular(s.L, both, lower=True, check_finite=False)
    T = solve_triangular(s.R, s.Hw.T @ Y, lower=True, check_finite=False)
    A = Y.T @ Y - T.T @ T
    p = X.shape[-1]
    return im["group"], c, A[:p, :p], A[:p, p:]


def refraction_by_color(resample=400):
    """How far the air moves stars of each color, against what their spectra predict. All images."""
    F, D, t0 = load(), ByColor(), time.time()
    nominal(F, linear_maps(F))
    F = [{c: v[np.isfinite(f["color"])] if isinstance(v, np.ndarray) and len(v) == len(f["star"]) and c not in ("shift", "center") else v for c, v in f.items()} for f in F]  # a star without a color has no bin
    h = replace(pickle.load(open(path("instrument.pkl", 0), "rb"))["hyper"]["joint + plate prior"], extra_sd=0.03)
    P = np.diag(1 / np.square(D.prior()[1]))
    with Pool(WORKERS) as p:
        pool = lambda f, x: p.map(f, x, chunksize=20)
        th = instrument.shared_terms(F, D, h, D.n, prior=D.prior(), pool=pool, resample=0)[0]
        parts = pool(_by_color, [(f, D, h, th) for f in F])
    scans = {g: i for i, g in enumerate(dict.fromkeys(x[0] for x in parts))}
    M, v = np.zeros((len(scans), D.n, D.n)), np.zeros((len(scans), D.n, 2))
    for g, c, A, b in parts:
        M[scans[g]][np.ix_(c, c)] += A
        v[scans[g]][c] += b
    solve = lambda w: 10 * np.linalg.solve(np.tensordot(w, M, 1) + P, np.tensordot(w, v, 1))[: D.k]  # mas: measured, predicted
    x = solve(np.ones(len(scans)))
    rng = np.random.default_rng(0)
    draws = np.array([solve(np.bincount(rng.integers(0, len(scans), len(scans)), minlength=len(scans)).astype(float)) for _ in range(resample)])
    err, color, rows = draws[:, :, 0].std(0), np.concatenate([f["color"] for f in F]), []
    j = D.which(color)
    for q, i in enumerate(D.bins):
        rows.append(dict(low=COLOR_EDGES[i], high=COLOR_EDGES[i + 1], color=np.median(color[j == i]), measured=x[q, 0], err=err[q], predicted=x[q, 1], detections=int((j == i).sum())))
        print("BP-RP {color:.2f}: measured {measured:.2f} ± {err:.2f} mas, predicted {predicted:.2f}".format(**rows[-1]))
    # one strength for all bins, and for all but the reddest; the bins share their zero, so their errors are correlated
    W = np.linalg.inv(np.cov(draws[:, :, 0].T) + 0.1**2 * np.eye(D.k))
    fit = lambda k, x=x: float(x[k, 1] @ W[np.ix_(k, k)] @ x[k, 0] / (x[k, 1] @ W[np.ix_(k, k)] @ x[k, 1]))
    every, most = np.arange(D.k), np.arange(D.k - 1)
    se = lambda k: np.std([fit(k, y) for y in draws])
    out = dict(bins=rows, zero=float(np.median(color[j == ZERO_BIN])), strength=fit(every), strength_se=se(every), strength_without_reddest=fit(most), strength_without_reddest_se=se(most), span=x[:, 0].max() - x[:, 0].min(), predicted_span=x[:, 1].max() - x[:, 1].min(), detections=len(color), images=len(F))
    print({k: v for k, v in out.items() if k != "bins"}, f"[{time.time() - t0:.0f} s]")
    record.save("sdss/refraction_color", out, [DATA / "frames.pkl", path("instrument.pkl", 0)], SETTINGS)


def _scan(args):
    """What one image says about the slope of its stars' offsets against k, optics taken out. The predicted refraction is taken out as well while
    bad stars are found, and is part of the result again."""
    im, h, optics, theta = args
    D = lambda i: (np.arange(2), -1e-3 * i["k"][:, None, None] * np.eye(2))
    c, S = optics(im)
    z = np.array([im["tanz"] * np.sin(im["q"]), im["tanz"] * np.cos(im["q"])])
    im = {k: v for k, v in dict(im, u=im["u"] - S @ theta[c]).items() if k != "extra"}
    return *instrument._normal((im, D, h, z))[1:], im["group"], *z


def refraction_test():
    """Every image of both halves, one instrument: strength of the refraction (1 = as predicted), east and north apart, and what is left to the optics."""
    F, out, t0 = load(), {}, time.time()
    nominal(F, linear_maps(F))
    two = Shared("two")
    inst = learn_instrument(F, two)
    err = np.sqrt(np.diag(inst.cov))
    # as a displacement of blue stars relative to red ones, in the same sense as the refraction; the terms themselves are reference minus measured
    optics, optics_err = -two.optics_terms(inst.theta), two.optics_terms(err)
    print(f"[{time.time() - t0:.0f} s] east {inst.theta[0]:.3f} +- {err[0]:.3f}, north {inst.theta[1]:.3f} +- {err[1]:.3f}")
    one = Shared("one")
    with Pool(WORKERS) as p:
        run = lambda f, x: p.map(f, x, chunksize=20)
        th, cov = instrument.shared_terms(F, one, inst.hyper, one.n, None, None, run)
        alone = Shared("one", optics=False)
        ta, ca = instrument.shared_terms(F, alone, inst.hyper, alone.n, None, None, run)
        # each scan by itself: its own slope, east and north, against the direction of the zenith
        parts = run(_scan, [(f, inst.hyper, none_with_optics(two), np.r_[inst.theta[2:]]) for f in F])
    scans = {}
    for M, v, g, e, n in parts:
        s = scans.setdefault(g, [np.zeros((2, 2)), np.zeros(2), e, n])
        s[0] += M
        s[1] += v
    rows = [dict(scan=g, slope=np.linalg.solve(M, v), err=np.sqrt(np.diag(np.linalg.inv(M))), zenith=[e, n]) for g, (M, v, e, n) in scans.items()]
    s, e, z = (np.array([r[k] for r in rows]) for k in ("slope", "err", "zenith"))
    r, good = s - z * inst.theta[:2], e.max(1) < 0.1
    scatter = [float(np.sqrt(max(np.median(r[good, i] ** 2) / 0.4549 - np.median(e[good, i] ** 2), 0))) for i in (0, 1)]
    # lateral color points along the radius from the optical axis: columns are 25.2 arcmin apart, the r row is 36 arcmin from the middle row
    x = (np.arange(6) - 2.5) * 25.2
    ha = np.degrees(np.arctan(z[:, 0]))  # on the equator, tan z sin q is the tangent of the hour angle
    out = dict(
        east=inst.theta[0],
        east_err=err[0],
        north=inst.theta[1],
        north_err=err[1],
        one=th[0],
        one_err=np.sqrt(cov[0, 0]),
        without_optics=ta[0],
        without_optics_err=np.sqrt(ca[0, 0]),
        optics=optics,
        optics_err=optics_err,
        column_offset=x,
        lateral_north=np.polyfit(x, optics[:, 1, 0], 1)[0],
        lateral_east=optics[:, 0, 0].mean() / 36.0,
        scans=rows,
        scan_scatter=scatter,
        scan_err=np.median(e[good], 0),
        good_scans=int(good.sum()),
        zenith_east=[z[:, 0].min(), z[:, 0].max()],
        zenith_north=[z[:, 1].min(), z[:, 1].max()],
        hour_angle=[ha.min(), ha.max()],
        extra_sd=inst.hyper.extra_sd,
        frames=len(F),
    )
    record.save("sdss/refraction", out, [DATA / "frames.pkl"], SETTINGS)
    print({k: v for k, v in out.items() if k != "scans"}, f"[{time.time() - t0:.0f} s]")


def none_with_optics(like):
    s = Shared("none", optics=True)
    assert s.n == like.n - 2
    return s


TREATMENTS = {  # what is known about color: strength of the air, the optics' color terms, a color term of each image's own
    "ignored": dict(air="none", optics=False, own=None),
    "fixed": dict(air="none", optics=True, own=None),
    "free": dict(air="none", optics=True, own=10.0),
    "predicted": dict(air="one", optics=True, own="learned"),
}


def treat(frames, inst, own):
    """Corrected images for one treatment of color, with or without the covariate for a color term of each image's own."""
    return [dict(f, extra=f["extra"] if own else np.zeros((len(f["star"]), 0))) for f in correct(frames, inst)]


def beyond_affine(inst, frames):
    """Largest error (99% of stars, arcsec) that the uncertainty of the shared terms leaves after an affine has absorbed what it can."""
    out = []
    for f in frames:
        c, D = inst.design(f)
        A = np.c_[np.ones(len(D)), f["pix"] / 1000]
        D = D - np.einsum("nm,mak->nak", A @ np.linalg.pinv(A), D)
        out.append(np.sqrt(np.einsum("nap,pq,naq->na", D, inst.cov[np.ix_(c, c)], D)).max(1))
    return float(np.quantile(np.concatenate(out), 0.99))


def learn(treatment="predicted", file="instrument.pkl"):
    """The instrument from every training image, then the hyperparameters from N_TRAIN of them. The nominal maps too come from training images."""
    how, F = TREATMENTS[treatment], load("train")
    maps, t0 = linear_maps(F), time.time()
    nominal(F, maps, refracts(treatment))
    inst = learn_instrument(F, Shared(how["air"], how["optics"]), extra=bool(how["own"]))
    e, worst = np.sqrt(np.diag(inst.cov)), beyond_affine(inst, F[::50])
    if how["air"] == "one":
        print(f"refraction {inst.theta[0]:.3f} +- {e[0]:.3f} of the prediction")
    print(f"the uncertainty of the shared terms adds at most {1e3 * worst:.2f} mas (99% of stars) [{time.time() - t0:.0f} s]", flush=True)
    some = fewstar.subset(treat(F, inst, how["own"]), N_TRAIN, 1)
    H = fewstar.learn(some, inst.hyper, WORKERS)
    linear = fewstar.linear_terms(some, H["joint + plate prior"], WORKERS)
    print("linear terms:", linear)
    pickle.dump(dict(treatment=treatment, maps=maps, theta=inst.theta, cov=inst.cov, hyper=H, linear=linear, shared_error=worst), open(path(file), "wb"))


def ready(frames, file="instrument.pkl", fold=None):
    """Images with everything that was learned from the other half of the sky taken out, and the hyperparameters."""
    d = pickle.load(open(path(file, fold), "rb"))
    how = TREATMENTS[d["treatment"]]
    inst = instrument.Instrument(Shared(how["air"], how["optics"]), d["hyper"]["joint + plate prior"], d["theta"], d["cov"])
    return treat(nominal(frames, d["maps"], refracts(d["treatment"])), inst, how["own"]), d["hyper"]


def rivals():
    F, _ = ready(load("train"))
    pickle.dump(fewstar.learn_rivals(fewstar.subset(F, N_TRAIN, 1), WORKERS), open(path("rivals.pkl"), "wb"))


def conventional():
    """Everything once more for ties that know nothing about color: the camera's distortion, our model, and the rivals with one setting for all N."""
    learn("ignored", "conventional.pkl")
    F, _ = ready(load("train"), "conventional.pkl")
    pickle.dump(fewstar.learn_rivals(fewstar.subset(F, N_TRAIN, 1), WORKERS, tuned=False), open(path("conventional_rivals.pkl"), "wb"))


def fixed():
    """The instrument with color terms that do not change with hour angle, as a survey might have them."""
    learn("fixed", "fixed.pkl")


def score():
    F, H = ready(load("test"))
    R = pickle.load(open(path("rivals.pkl"), "rb"))
    record.save(name("score"), fewstar.score(fewstar.subset(F, N_TEST, 2), H, R, WORKERS, reps=REPS, limit=LIMIT), [DATA / "frames.pkl", path("instrument.pkl"), path("rivals.pkl")], SETTINGS)


def color():
    """The same tie with four treatments of color, each with its own shared terms and hyperparameters from the training images."""
    train, test = load("train"), fewstar.subset(load("test"), 4 * N_TEST, 3)
    maps = linear_maps(train)
    versions, hyper = {}, {}
    for t, how in TREATMENTS.items():
        nominal(train, maps, refracts(t)), nominal(test, maps, refracts(t))
        inst = learn_instrument(train, Shared(how["air"], how["optics"]), extra=how["own"] == "learned", n_hyper=N_TRAIN)
        hyper[t] = inst.hyper if how["own"] in (None, "learned") else replace(inst.hyper, extra_sd=how["own"])
        versions[t] = treat(test, inst, how["own"])
        print(t, hyper[t], flush=True)
    record.save(name("color"), colors.score(versions, hyper, WORKERS), [DATA / "frames.pkl"], dict(SETTINGS, n_test=4 * N_TEST))


# --- motions --------------------------------------------------------------------------------------------------------------


def _tie_all(args):
    """Tied position of every star of an image, each from all the others, as an offset from its DR4 track. A star's own Gaia error is not part of it,
    and the error of its refraction, which is the same in every image, is returned apart."""
    f, h = args
    r, _, T = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"]).leave_one_out()
    n = len(r)
    return f["star"], -r, T - h.err_scale**2 * (f["Sa"] + f["Sk"]), np.full(n, f["mjd"]), np.full(n, int(f["group"])), np.abs(f["pix"][:, 1]), f["kz"]


def epochs(frames, h, min_epochs=MIN_EPOCHS):
    """Every star tied at every epoch: its id, offsets from its DR4 track (arcsec), covariances, dates, and the common error of its refraction."""
    with Pool(WORKERS) as p:
        R = p.map(_tie_all, [(f, h) for f in frames], chunksize=4)
    star, d, C, t, scan, edge, kz = (np.concatenate([x[i] for x in R]) for i in range(7))
    o = np.lexsort((edge, scan, star))  # frames overlap: of two detections in one scan keep the one nearer its frame's middle
    o = o[np.r_[True, (np.diff(star[o]) != 0) | (np.diff(scan[o]) != 0)]]
    star, d, C, t, kz = star[o], d[o], C[o], t[o], kz[o]
    ids, first, count = np.unique(star, return_index=True, return_counts=True)
    for s, a, n in zip(ids, first, count, strict=True):
        k = slice(a, a + n)
        ok = np.sqrt(np.sum(metrics.whiten(d[k] - np.median(d[k], 0), C[k]) ** 2, 1) / 2) < LIMIT  # single-epoch blunders
        if ok.sum() >= min_epochs:
            yield int(s), d[k][ok], C[k][ok], t[k][ok], kz[k][ok]


def fit_epochs(d, C, t, kz, ra, dec):
    """Position, parallax and proper motion from the epochs alone, minus DR4's. kz (T, 2) is the displacement at each epoch for one standard error of the
    star's refraction, which is common to all of them."""
    return fit_motion(d, C, t, ra, dec, prior=(np.zeros(5), WIDE), mjd0=geometry.MJD_J2017_5, shared_cov=np.outer(kz, kz) if kz.any() else None)


WIDE = np.diag(np.square([500.0] * 5))  # mas and mas/yr: no prior worth the name


def motions():
    """Position, parallax and proper motion of every test star from its SDSS epochs alone, minus DR4's, for ties with and without color and distortion."""
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    G = dict(zip(ref.index, geometry.gaia_covariance({c: v.to_numpy() for c, v in ref.items()}), strict=True))
    rows = []
    for method, file, model in (
        ("ours", "instrument.pkl", "joint + plate prior"),
        ("fixed color", "fixed.pkl", "joint + plate prior"),
        ("no color", "conventional.pkl", "joint + plate prior"),
        ("affine", "conventional.pkl", "no distortion"),
    ):
        F, H = ready(load("test"), file)
        for s, d, C, t, kz in epochs(F, H[model]):
            m = fit_epochs(d, C, t, kz, ref.ra[s], ref.dec[s])
            rows.append((method, s, len(t), ref.phot_g_mean_mag[s], ref.bp_rp[s], m.chi2 / m.dof, *m.par, *m.err, *np.sqrt(np.diag(m.cov) + np.diag(G[s])), *(m.err[2:] / np.sqrt(np.diag(G[s])[2:]))))
    five = ("east", "north", "parallax", "pmra", "pmdec")
    T = pd.DataFrame(rows, columns=["method", "source_id", "epochs", "G", "bp_rp", "chi2", *five, *(f"{c}_err" for c in five), *(f"{c}_tot" for c in five), *(f"{c}_vs" for c in five[2:])])
    T.to_parquet(path("motions.parquet"))
    record.save(name("motions"), summarise_motions(T), [DATA / "frames.pkl", path("instrument.pkl"), path("fixed.pkl"), path("conventional.pkl")], SETTINGS)


MOTION_GROUPS = {"all": lambda g: g.G > 0, "G<18": lambda g: g.G < 18, "18-19": lambda g: (g.G >= 18) & (g.G < 19), "19-20": lambda g: (g.G >= 19) & (g.G < 20), "G>20": lambda g: g.G >= 20, "blue": lambda g: g.bp_rp < 0.7, "middle": lambda g: (g.bp_rp >= 0.7) & (g.bp_rp < 2.0), "red": lambda g: g.bp_rp >= 2.0}


def summarise_motions(T):
    """Differences from DR4 by method and kind of star: weighted mean, error ratio, rms; with standard errors from resampling stars.

    The same stars for every method. One more than 5 sigma from DR4 in any of them is a blend or a binary, and is counted apart."""
    three = ("parallax", "pmra", "pmdec")
    z = T[list(three)].to_numpy() / T[[f"{c}_tot" for c in three]].to_numpy()
    far = pd.Series(np.sqrt((z**2).mean(1)) > LIMIT, index=T.index).groupby(T.source_id).agg(["size", "sum"])
    keep = far.index[(far["size"] == T.method.nunique()) & (far["sum"] == 0)]
    rng, out = np.random.default_rng(0), {}
    for m, D in T[T.source_id.isin(keep)].groupby("method"):
        out[m] = {}
        for label, pick in MOTION_GROUPS.items():
            q = D[pick(D)]
            boot = rng.integers(0, len(q), (400, len(q)))
            row = dict(n=len(q), epochs=float(q.epochs.median()), chi2=float(q.chi2.median()))
            for c in three:
                x, tot = q[c].to_numpy(), q[f"{c}_tot"].to_numpy()
                w, r2 = 1 / tot**2, (x / tot) ** 2
                row[c] = dict(mean=(w * x).sum() / w.sum(), mean_se=((w * x)[boot].sum(1) / w[boot].sum(1)).std(), ratio=np.sqrt(r2.mean()), ratio_se=np.sqrt(r2[boot].mean(1)).std(), rms=np.sqrt(np.mean(x**2)), quoted=q[f"{c}_err"].median())
            out[m][label] = row
        print(m, "parallax minus DR4: mean ± se, error ratio | proper motion error ratios")
        print("   " + "  ".join(f"{k} {v['parallax']['mean']:+.2f}±{v['parallax']['mean_se']:.2f} {v['parallax']['ratio']:.2f} | {v['pmra']['ratio']:.2f} {v['pmdec']['ratio']:.2f};" for k, v in out[m].items()))
    return dict(methods=out, stars=len(keep), far=int((far["sum"] > 0).sum()), min_epochs=MIN_EPOCHS)


def describe():
    """What was learned about the camera, the mean of the two halves."""
    d = [pickle.load(open(path("instrument.pkl", i), "rb")) for i in (0, 1)]
    h = [x["hyper"]["joint + plate prior"] for x in d]
    mean = lambda f: float(np.mean([f(x) for x in h]))
    return dict(
        kernel=h[0].family,
        plate_sd=mean(lambda h: 1e3 * h.plate_sd[1]),
        plate_scale=h[0].plate_scale,
        linear={k: float(np.mean([x["linear"][k] for x in d])) for k in d[0]["linear"]},
        plate_parts=mean(lambda h: 1e4 * h.plate_sd[1] / h.plate_scale),
        err_scale=mean(lambda h: h.err_scale),
        extra_sd=mean(lambda h: h.extra_sd),
        amp_spread=mean(lambda h: h.amp_spread),
        p_out=mean(lambda h: h.p_out),
        sig_out=mean(lambda h: h.sig_out),
        distortion_1arcmin=mean(lambda h: fewstar.distortion_difference(h, 60)),
        distortion_5arcmin=mean(lambda h: fewstar.distortion_difference(h, 300)),
        refraction=[float(x["theta"][0]) for x in d],
        refraction_err=[float(x["cov"][0, 0] ** 0.5) for x in d],
        shared_error=max(1e3 * x["shared_error"] for x in d),
    )


def pool():
    """The two halves of the sky together. They share no star."""
    both = lambda f: [{k: v for k, v in json.loads((record.RESULTS / f"sdss/{x}.json").read_text()).items() if k != "made"} for x in (f, f"{f}_b")]
    files = lambda f: [record.RESULTS / f"sdss/{f}.json", record.RESULTS / f"sdss/{f}_b.json"]
    a, b = both("score")
    halves = [r["ratio"] for h in (a, b) for r in h["joint + plate prior"].values()]
    t = fewstar.pool([a, b])
    fewstar.show({m: {int(n): r for n, r in rows.items()} for m, rows in t.items() if m != "info"}, [m for m in t if m != "info"])
    record.save("sdss/pooled", dict(table=t, halves=[min(halves), max(halves)], learned=describe()), [*files("score"), path("instrument.pkl", 0), path("instrument.pkl", 1)], SETTINGS)
    c = both("color")
    record.save("sdss/color_pooled", dict(table=colors.pool([x["table"] for x in c]), groups=c[0]["groups"], frames=sum(x["frames"] for x in c)), files("color"), dict(SETTINGS, n_test=4 * N_TEST))
    T = pd.concat([pd.read_parquet(path("motions.parquet", i)) for i in (0, 1)], ignore_index=True)
    record.save("sdss/motions_pooled", summarise_motions(T), [path("motions.parquet", 0), path("motions.parquet", 1)], SETTINGS)


if __name__ == "__main__":
    steps = dict(prepare=prepare, refraction=refraction_test, by_color=refraction_by_color, learn=learn, rivals=rivals, conventional=conventional, fixed=fixed, score=score, color=color, motions=motions, pool=pool)
    for step in sys.argv[1:]:
        steps[step]()
