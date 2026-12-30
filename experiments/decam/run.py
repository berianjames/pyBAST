"""A dense DECam stack against Gaia DR4: do faint stars help each other, and are the errors honest?

Everything starts from pixel positions on the two CCDs that cover the field in nearly every exposure, in g, r, i and z. What all exposures
of a CCD and band share is taken out: the cubic distortion of the optics, the rings of the detectors (rings.py), the shift of blue against red stars by the optics, the shift of
faint against bright stars that comes with isophotal centroids, and the refraction by the air, whose strength for each star is known from
its Gaia spectrum or, for stars that Gaia does not have, from its color. What differs from exposure to exposure is left to each solution: a
free affine, a distortion field, and small further terms in color and magnitude, whose usual size is learned. Refraction grows with hour angle,
which follows the season in this field, so without these terms it would mimic parallax and proper motion.

Half of the patch's Gaia stars are "withheld": the solution is told nothing about them, as if Gaia had never seen them. Even their refraction
comes from their DES colors. Their fitted proper motions are then compared with Gaia DR4. Three solutions of the same data are compared; see
experiments/dense/stacks.py.

The field is E1; with FIELD=short in the environment it is one with exposures as short as those of Rubin (fields.py), and the results go to
experiments/results/short/.

  python experiments/decam/isolate.py          which stars are clean, from catalog flags
  python experiments/decam/run.py first        the stack before the rings are known; for both fields, then rings.py
  python experiments/decam/run.py prepare
  python experiments/decam/run.py refraction   strength of the refraction in each band against the prediction
  python experiments/decam/run.py learn solve  the stack
  python experiments/decam/run.py single       withheld stars in one exposure at full density
  python experiments/decam/run.py few loose    the few-star test of experiments/fewstar.py, on this telescope
  python experiments/decam/run.py width        the same with one common width for all linear plate terms
  python experiments/decam/run.py color        four ways to treat color, band by band
  python experiments/decam/run.py kernels      which kernel describes the distortion better: for the short exposures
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
sys.path[:0] = [str(ROOT / "experiments" / x) for x in ("decam", "dense", "")]
import colors
import fewstar
import fields
import record
import rings
from stacks import (
    EPOCH,
    WIDE,
    WORKERS,
    _known_residuals,
    known_noise,
    learn,
    reference,
    sequential,
    solve_joint,
    tie_then_fit,
    track_cov,
    white,
)

from pybast import Hyper, Tie, geometry, instrument, metrics, refraction

DATA, SPECTRA, RESULTS, FAMILY = fields.DATA, fields.SPECTRA, fields.RESULTS, fields.FAMILY
SITE = (-30.1697, -70.8065)  # Cerro Tololo: latitude, longitude east
BANDS = ("g", "r", "i", "z")
INF = float("inf")
MIN_KNOWN, MIN_EPOCHS = 8, 15
SETTINGS = dict(min_known=MIN_KNOWN, min_epochs=MIN_EPOCHS, max_ruwe=1.4, n_train=160, n_test=240, reps=6, limit=5.0)


def _poly(x, y, order):
    x, y = (x - 1024) / 1024, (y - 2048) / 2048
    return np.stack([x ** (d - j) * y**j for d in range(order + 1) for j in range(d + 1)], 1)


def relation(x, xp, fp, last=5):
    """A tabulated relation, continued beyond its ends as a straight line through the last few points."""
    y = np.interp(x, xp, fp)
    for end, q, side in ((xp[0], slice(None, last), -1), (xp[-1], slice(-last, None), 1)):
        y = y + np.polyfit(xp[q], fp[q], 1)[0] * np.where(side * (x - end) > 0, x - end, 0)
    return y


def chromatic(stars, hidden=False):
    """k (mas at tan z = 1) and its error for every star and band, relative to a star of g-i = 1: from its DR4 spectrum, else from its DES color,
    which is also used for stars that are ``hidden``."""
    facts = json.load(open(SPECTRA / "chromatic.json"))
    rel, own = facts["decam color"], pd.read_parquet(fields.CHROMATIC).reindex(stars.index)
    color = stars.color.fillna(stars.color.median()).to_numpy(float)
    k, err = np.zeros((len(stars), 4)), np.zeros((len(stars), 4))
    for i, b in enumerate(BANDS):
        usual, bluer, redder = (relation(color + d, np.array(rel["g_i"]), np.array(rel["k"])[:, i]) for d in (0, -0.1, 0.1))
        a, e = own[f"k_{b}"].to_numpy() + facts["decam"][f"{b} star"]["zero"] - rel["zero"][i], own[f"k_{b}_err"].to_numpy()
        has = np.isfinite(a) & (e < 10) & ~np.asarray(hidden)
        k[:, i], err[:, i] = np.where(has, a, usual), np.where(has, e, np.hypot(rel["scatter"][i], np.where(stars.color.isna(), 1.0, 0.05) * np.abs(redder - bluer) / 0.2))
    return k, err


def refracted(e, K, Kerr):
    """The exposure with this prediction of every star's refraction, whose error (Sk) becomes part of S."""
    b, z = BANDS.index(e["band"]), 1e-3 * refraction.toward_zenith(e["tanz"], e["q"])
    k, Sk = K[e["star"], b], (Kerr[e["star"], b] ** 2)[:, None, None] * np.outer(z, z)
    return dict(e, k=k, Sk=Sk, S=e["Sm"] + Sk, extra=np.c_[1e-3 * k, e["extra"][:, 1:]])


def prepare(seed=3, ringed=True):
    disks = rings.load(fields.NAME) if ringed else None
    det = pd.read_parquet(DATA / "detections.parquet")
    exp = pd.read_parquet(DATA / "exposures.parquet").set_index("exposure")
    ref = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    ref = ref[(ref.ruwe < SETTINGS["max_ruwe"]) & ref.pmra_error.notna()]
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
    des = pd.read_parquet(DATA / "stars.parquet").set_index("star").loc[ids]
    withheld = gaia & hide.loc[ids].to_numpy()
    known = gaia & ~withheld
    K, Kerr = chromatic(des, withheld)
    gi = des.color.fillna(des.color.median()).to_numpy(float)
    med = det.groupby("star")[["ra", "dec", "mag"]].median().loc[ids]
    r = ref.reindex(ids)
    ra, dec = np.where(gaia, r.ra, med.ra), np.where(gaia, r.dec, med.dec)
    cov = np.tile(WIDE, (len(ids), 1, 1))
    cov[gaia] = geometry.gaia_covariance({c: v.to_numpy() for c, v in r[gaia].items()})
    # nominal track of every star at every exposure: Gaia's for Gaia stars, a fixed position for the rest
    nominal = geometry.project(ra[s], dec[s], ra0, dec0)
    t = det.mjd.to_numpy()
    ex = det.groupby("exposure", sort=False).ngroup().to_numpy()
    edges = np.r_[0, np.flatnonzero(np.diff(ex)) + 1, len(ex)]
    spans = [slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    names, zen, air = det.exposure.to_numpy(), [], np.zeros_like(nominal)
    for k in spans:
        e = exp.loc[names[k.start]]
        zen.append(refraction.zenith(e.ra0, e.dec0, e.mjd, *SITE))
        air[k] = -refraction.shift(K[s[k], BANDS.index(e.band)], *zen[-1])  # how far the air displaces each star in this exposure, as predicted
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
    if ringed:  # x runs along -Dec, y along +RA
        for k in spans:
            e = exp.loc[names[k.start]]
            u = 1e-3 * rings.shift(np.c_[x[k], y[k]], int(e.ccd), e.band, disks)
            static[k] -= np.c_[u[:, 1], -u[:, 0]]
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
            c = lsq(A1[q], (nominal + air - static)[q], w[q])
            frame[k] = A1[k] @ c
            jac[i] = c[1:].T / [1024, 2048]
        res = nominal + air - frame - static
        good = use & (np.abs(res).max(1) < max(0.1, 1.0 / 4**it))
    # covariates: how strongly each star is refracted in this band, its magnitude, and the square of that
    m0 = (med.mag.to_numpy(float) - 20) / 2
    exposures = []
    for i, k in enumerate(spans):
        p = frame[k] + static[k]
        yy = p - nominal[k]  # still with the refraction in it
        ok = np.isfinite(yy).all(1) & (np.abs(yy - air[k]).max(1) < 0.5)
        if (known[s[k]] & ok).sum() < MIN_KNOWN:
            continue
        S = np.einsum("ij,njk,lk->nil", jac[i], geometry.pixel_covariance(det.sx.to_numpy(float)[k], det.sy.to_numpy(float)[k], np.nan_to_num(det.rho.to_numpy(float)[k])), jac[i])
        j = s[k][ok]
        e = dict(name=names[k.start], pix=np.c_[x, y][k][ok], static=static[k][ok], jac=jac[i], tanz=float(zen[i][0]), q=float(zen[i][1]), red=np.clip(gi[j] - RED, 0, None), extra=np.c_[np.zeros(len(j)), m0[j], m0[j] ** 2], star=j, p=p[ok], y=yy[ok], Sm=S[ok], mjd=float(t[k.start]), band=exp.band[names[k.start]], ccd=int(exp.ccd[names[k.start]]))
        exposures.append(refracted(e, K, Kerr))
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
    # nights are numbered; a new one begins at noon in Chile
    night = np.unique(np.floor(m - 0.7), return_inverse=True)[1]
    for e, n in zip(exposures, night, strict=True):
        e["night"] = int(n)
    pickle.dump(dict(ids=ids, ra=ra, dec=dec, mag=med.mag.to_numpy(), G=r.phot_g_mean_mag.to_numpy(), color=r.bp_rp.to_numpy(), own=chromatic(des), gaia=gaia, withheld=withheld, cov=cov, exposures=exposures, ra0=ra0, dec0=dec0), open(DATA / "stack.pkl", "wb"))
    n = np.array([len(e["star"]) for e in exposures])
    q = np.array([known[e["star"]].sum() for e in exposures])
    print(f"{len(ids)} stars ({gaia.sum()} in Gaia, {withheld.sum()} withheld), {len(exposures)} CCD-exposures in {block.max() + 1} blocks and {season.max() + 1} seasons over {np.ptp(m) / 365.25:.1f} yr; stars per exposure median {np.median(n):.0f}, of which known {np.median(q):.0f}")
    bright = lambda which: 1e3 * np.sqrt(np.nanmean(res[which[s] & (w > 40) & (np.abs(res).max(1) < 0.1)] ** 2))
    print(f"the archive's maps are cubics to {1e3 * np.max(misfit):.2f} mas; static map peak-to-peak {np.ptp(static, 0).round(2)} arcsec; rms about it of bright known stars {bright(known):.1f} mas, withheld {bright(withheld):.1f} mas")


def first():
    """The stack without the rings, and what it leaves over for the Gaia stars, each tied by the others: once for the known stars, tied by known stars, for
    use in this field, and once for all of them, for use in the other field."""
    prepare(ringed=False)
    d, out = load(corrected=False), []
    inst = learn_instrument(known_images(d), Shared("bands"), rounds=1)
    for e in d["exposures"]:
        e["y"] = e["y"] + inst.mean(dict(e, bright=e["extra"][:, 1:], own=own_error(e)))
    for every in (False, True):
        known = d["gaia"] if every else d["known"]
        prior = np.where(known[:, None, None], d["cov"], WIDE)
        with Pool(WORKERS) as p:
            R = p.map(_known_residuals, [(e, d["ra"], d["dec"], prior, known, inst.hyper) for e in d["exposures"]], chunksize=16)
        for e, r in zip(d["exposures"], R, strict=True):
            k = known[e["star"]]
            out.append(pd.DataFrame(dict(star=r[0], ra=r[1][:, 0], dec=r[1][:, 1], var=r[2], mjd=e["mjd"], band=e["band"], ccd=e["ccd"], x=e["pix"][k, 0], y=e["pix"][k, 1], season=e["group"], block=e["block"], all=every)))
    pd.concat(out, ignore_index=True).to_parquet(DATA / "residuals.parquet")
    print(f"{fields.NAME}: {sum(map(len, out))} residuals")


# --- what all exposures share ---------------------------------------------------------------------------------------------


RED = 2.0  # g-i of the reddest stars whose refraction the spectra predict well in g
TILT, TILT_ZERO = np.array([1.0, 3, 6, 12, 25, 50, 100]), 1  # centroid errors (mas) between which the shift with brightness is linear; where it is zero
TILT_PRIOR = 20.0  # width of the prior on the shift at each of the others (mas at tan z = 1)


def brightness(own):
    """The shift with brightness as a function of a star's centroid error (mas) in the exposure: linear in its logarithm between the values of TILT."""
    x = np.interp(np.log(np.clip(own, TILT[0], TILT[-1])), np.log(TILT), np.arange(len(TILT)))
    B = np.clip(1 - np.abs(x[:, None] - np.arange(len(TILT))), 0, None)
    return np.delete(B, TILT_ZERO, 1)


def own_error(e):
    """Centroid error of each star of an exposure (mas), as the catalog gives it."""
    return 1e3 * np.sqrt(np.einsum("nii->n", e["Sm"]) / 2)


class Shared:
    """The shared terms, for pybast.instrument: for each CCD and band the shift with color (constant and linear across the CCD) and with magnitude,
    each along both axes; a shift with brightness toward the zenith, in proportion to tan z; and the refraction. air: "one" strength for all bands,
    "bands" (one for each), or "none"; optics: with color terms or not; red: with a correction to the prediction for the reddest stars in g, in
    proportion to g-i beyond RED.

    The shift with brightness is no matter of the air: it is the same in all bands. An isophotal centroid moves with the height of the star above the
    isophote if the image is lopsided, and how lopsided it is changes with the hour angle. It depends on the star's signal in the exposure, for which its
    centroid error stands. Since the hour angle follows the season, a stack without this term gives faint stars false parallaxes; see whole.py. Within one
    band it can stand in for color, since red stars are faint in g. When color is ignored on purpose, take the shift out first (``tilt=False``)."""

    def __init__(self, air="bands", optics=True, red=True, tilt=True):
        self.air, self.optics, self.red, self.n_tilt = {"none": 0, "one": 1, "bands": 4}[air], optics, red and air != "none", (len(TILT) - 1) * tilt
        self.tilt = self.air * (1 + self.red)  # where the terms of the shift with brightness begin
        self.first = self.tilt + self.n_tilt
        self.m = 2 + 3 * optics
        self.n = self.first + 16 * self.m

    def __call__(self, im):
        n, a, m, b = len(im["k"]), (1 + self.red) * (self.air > 0), self.m, BANDS.index(im["band"])
        k, det = 1e-3 * im["k"], (im["pix"] - [1024, 2048]) / 2048
        B = np.c_[im["bright"], k, k[:, None] * det][:, :m]
        t = self.n_tilt
        D = np.zeros((n, 2, a + t + 2 * m))
        for i, x in enumerate((im["k"], 10 * im["red"] * (b == 0))[:a]):  # the second in units of 10 mas per magnitude
            D[:, :, i] = refraction.shift(x, im["tanz"], im["q"])
        if t:
            D[:, :, a : a + t] = np.stack([refraction.shift(x, im["tanz"], im["q"]) for x in brightness(im["own"]).T], -1)
        D[:, 0, a + t : a + t + m] = D[:, 1, a + t + m :] = B
        mine = np.arange(a) * self.air + (b if self.air == 4 else 0)
        return np.r_[mine, self.tilt + np.arange(t), self.first + 2 * m * (2 * b + (im["ccd"] == 35)) + np.arange(2 * m)], D

    def prior(self):
        """Wide but proper: some CCDs and bands have few bright stars. In arcsec for the magnitude terms; the color terms are in units of tan z."""
        return np.zeros(self.n), np.r_[np.full(self.air, INF), np.full(self.air * self.red, 3.0), np.full(self.n_tilt, TILT_PRIOR), np.tile(np.r_[0.02, 0.02, np.full(3 * self.optics, 0.5)], 16)]


FREE = ("amp", "scale", "jitter", "amp_spread", "err_scale", "extra_sd")  # the affine is free in every exposure
START = Hyper(amp=(fields.TURBULENCE, fields.TURBULENCE), scale=(200.0, 200.0), jitter=(0.007, 0.007), err_scale=1.2, amp_spread=0.4, plate_sd=(INF, INF), extra_sd=(0.05, 0.003, 0.003), p_out=0.02, sig_out=0.1, family=FAMILY)


def known_images(d, exposures=None):
    """The known Gaia stars of every exposure as pybast.instrument wants them."""
    out = []
    for e in d["exposures"] if exposures is None else exposures:
        p, u, S, k, z = reference(e, d["ra"], d["dec"], d["prior"], d["known"])
        out.append(dict(xy=p, u=u, S=S, Sk=e["Sk"][k], extra=z, bright=z[:, 1:], own=own_error(e)[k], k=e["k"][k], red=e["red"][k], pix=e["pix"][k], tanz=e["tanz"], q=e["q"], band=e["band"], ccd=e["ccd"], group=e["night"]))
    return out


def learn_instrument(images, design, start=START, free=FREE, n_hyper=80, rounds=2):
    return instrument.learn(images, design, design.n, start, free=free, prior=design.prior(), n_hyper=n_hyper, rounds=rounds, workers=WORKERS, maxiter=30)


def load(corrected=True, shared="shared"):
    """The stack; with ``corrected``, once the instrument is known, the shared terms are taken out of the measured positions. ``shared`` says which: as
    learned from the known Gaia stars, or "shared, all stars", where whole.py has learned the shift with brightness from all stars of the stack."""
    d = pickle.load(open(DATA / "stack.pkl", "rb"))
    d["known"] = d["gaia"] & ~d["withheld"]
    d["prior"] = d["cov"].copy()
    d["prior"][~d["known"]] = WIDE
    if corrected:
        H = pickle.load(open(DATA / "hyper.pkl", "rb"))
        inst = instrument.Instrument(Shared("bands"), H[FAMILY], *H[shared])
        for e in d["exposures"]:
            e["y"] = e["y"] + inst.mean(dict(e, bright=e["extra"][:, 1:], own=own_error(e)))  # y is measured minus nominal, the shared terms are the opposite
    return d


def _residuals(args):
    """Every star against all others; the error of its own refraction, which is what we are after, is no part of the covariance."""
    im, inst = args
    r, _, C = inst.tie(im).leave_one_out()
    return im["id"], r, C - inst.hyper.err_scale**2 * im["Sk"], np.tile([im["tanz"] * np.sin(im["q"]), im["tanz"] * np.cos(im["q"])], (len(r), 1))


def refraction_test(min_exposures=60, clip=4.0):
    """The refraction of every Gaia star measured from its own exposures, against the prediction from its spectrum, band by band.

    The same stars are in every exposure and their spectra have errors of their own, so the slope's standard error comes from resampling stars. A
    single strength fitted to all exposures at once, with only the nights resampled, looks several times more certain than it is."""
    d = load(corrected=False)
    d["known"], d["prior"], (K, Kerr) = d["gaia"], np.where(d["gaia"][:, None, None], d["cov"], WIDE), d["own"]  # nothing is withheld here
    d["exposures"] = [refracted(e, K, Kerr) for e in d["exposures"]]
    X, bands, one, single = known_images(d), Shared("bands", red=False), Shared("one", optics=False, red=False), Shared("one")
    for x, e in zip(X, d["exposures"], strict=True):
        x["id"] = e["star"][d["gaia"][e["star"]]]
    inst = learn_instrument(X, bands)
    gi = pd.read_parquet(DATA / "stars.parquet").set_index("star").color.reindex(d["ids"]).to_numpy()
    out, tilts, rng = {}, [], np.random.default_rng(0)
    with Pool(WORKERS) as p:
        pool = lambda f, x: p.map(f, x, chunksize=16)
        alone = instrument.shared_terms(X, one, inst.hyper, one.n, prior=one.prior(), pool=pool, resample=0)[0][0]
        # the color term of each exposure's own would hide part of what is measured here
        bare = instrument.Instrument(bands, replace(inst.hyper, extra_sd=(1e-4, *inst.hyper.extra_sd[1:])), inst.theta, inst.cov)
        for b, band in enumerate(BANDS):
            s, r, C, w = (np.concatenate(v) for v in zip(*pool(_residuals, [(x, bare) for x in X if x["band"] == band]), strict=True))
            rows = []
            for i in np.unique(s):
                k = (s == i) & (np.sqrt((metrics.whiten(r, C) ** 2).sum(1) / 2) < clip)
                if k.sum() < min_exposures:
                    continue
                # what is left along the direction of the zenith, in proportion to tan z, besides a constant offset of the star
                A = np.zeros((k.sum(), 2, 3))
                A[:, 0, 0], A[:, 1, 0], A[:, 0, 1], A[:, 1, 2] = -w[k, 0], -w[k, 1], 1, 1
                W = np.linalg.inv(C[k])
                M = np.einsum("nai,nab,nbj->ij", A, W, A)
                c = np.linalg.solve(M, np.einsum("nai,nab,nb->i", A, W, r[k]))
                rows.append((K[i, b], Kerr[i, b], inst.theta[b] * K[i, b] + 1e3 * c[0], 1e3 * np.linalg.inv(M)[0, 0] ** 0.5, gi[i], d["G"][i]))
            v = np.array(rows)
            pred, perr, meas, merr, color, G = v.T

            def slope(k, x, y=meas, floor=1.5):  # errors on both axes, and a floor for what neither knows about
                w = 1 / (merr[k] ** 2 + perr[k] ** 2 + floor**2)  # noqa: B023
                a, m = x[k] - np.average(x[k], weights=w), y[k] - np.average(y[k], weights=w)
                return (w * a * m).sum() / (w * a * a).sum()

            every, mild = np.arange(len(v)), np.flatnonzero((color > -0.2) & (color < 1.8))
            boot = [slope(rng.choice(every, len(every)), pred) for _ in range(500)]
            per = [-slope(rng.choice(mild, len(mild)), color) for _ in range(500)]
            t, T = instrument.shared_terms([x for x in X if x["band"] == band], single, inst.hyper, single.n, prior=single.prior(), pool=pool)  # this band alone
            i = single.tilt + np.arange(len(TILT) - 1)
            tilts.append((t[i], T[np.ix_(i, i)]))
            out[band] = dict(slope=slope(every, pred), slope_se=np.std(boot), per_mag=-slope(mild, color), per_mag_se=np.std(per), per_mag_predicted=-slope(mild, color, pred), naive=inst.theta[b], naive_se=inst.cov[b, b] ** 0.5, stars=len(v), mild=len(mild), exposures=sum(x["band"] == band for x in X), nights=len({x["group"] for x in X if x["band"] == band}),
                             points=dict(predicted=pred, predicted_err=perr, measured=meas - np.average(meas - pred, weights=1 / (merr**2 + 1)), measured_err=merr, g_i=color, G=G))
            print(f"{band}: measured against predicted, slope {out[band]['slope']:.3f} ± {out[band]['slope_se']:.3f} over {len(v)} stars; {out[band]['per_mag']:.1f} ± {out[band]['per_mag_se']:.1f} mas per mag of g-i, predicted {out[band]['per_mag_predicted']:.1f}; one fit to all exposures {inst.theta[b]:.3f} ± {inst.cov[b, b] ** 0.5:.3f}", flush=True)
    z = np.array([[x["tanz"] * np.sin(x["q"]), x["tanz"] * np.cos(x["q"])] for x in X])
    at = bands.tilt + np.arange(len(TILT) - 1)
    tilt = inst.theta[at]  # how far the measured position lies toward the zenith from that of a star with TILT_ZERO
    nodes = np.delete(TILT, TILT_ZERO)
    show = lambda v, C: "  ".join(f"{a:.0f} mas: {x:+.1f}±{e:.1f}" for a, x, e in zip(nodes, v, np.sqrt(np.diag(C)), strict=True))
    print("shift with brightness toward the zenith, mas at tan z = 1, by centroid error: " + show(tilt, inst.cov[np.ix_(at, at)]))
    for band, (t, T) in zip(BANDS, tilts, strict=True):
        out[band]["tilt"], out[band]["tilt_se"] = t, np.sqrt(np.diag(T))
        print(f"  {band} alone: " + show(t, T))
    # is it the same in all bands? In g, where refraction is strongest, the errors of its prediction for faint red stars leave their mark
    # only where the images of every band say more than the prior: in i and z no Gaia star of E1 is as faint as the last value
    same, seen = {}, np.all([np.diag(T) < (0.9 * TILT_PRIOR) ** 2 for _, T in tilts], axis=0)
    tilts, nodes = [(t[seen], T[np.ix_(seen, seen)]) for t, T in tilts], nodes[seen]
    for name, some in (("all", tilts), ("r, i, z", tilts[1:])):
        W = [np.linalg.inv(T) for _, T in some]
        mean = np.linalg.solve(sum(W), sum(w @ t for w, (t, _) in zip(W, some, strict=True)))
        same[name] = dict(chi2=sum((t - mean) @ w @ (t - mean) for w, (t, _) in zip(W, some, strict=True)), dof=(len(some) - 1) * len(nodes), error=nodes, mean=mean, se=np.sqrt(np.diag(np.linalg.inv(sum(W)))))
        print(f"  {name}, against their mean: chi2 = {same[name]['chi2']:.1f} for {same[name]['dof']} degrees of freedom; mean " + show(mean, np.linalg.inv(sum(W))))
    record.save(f"{RESULTS}/refraction", dict(bands=out, without_optics=alone, zenith_east=[z[:, 0].min(), z[:, 0].max()], zenith_north=[z[:, 1].min(), z[:, 1].max()], extra_sd=inst.hyper.extra_sd[0], exposures=len(X), tilt=dict(error=np.delete(TILT, TILT_ZERO), zero=TILT[TILT_ZERO], shift=tilt, se=np.sqrt(np.diag(inst.cov)[at]), same=same)), [DATA / "stack.pkl"], dict(SETTINGS, min_exposures=min_exposures, clip=clip))


def _density(args):
    """Every star of an exposure given all others: log density of its position, chi2, and squared error (mas^2), both axes together."""
    im, inst = args
    r, _, C = inst.tie(im).leave_one_out()
    q = np.einsum("ni,nij,nj->n", r, np.linalg.inv(C), r)
    good = -0.5 * (q + np.log(np.linalg.det(C)))
    bad = -0.5 * ((r**2).sum(1) / 0.1**2 + 4 * np.log(0.1))  # a wide alternative, so that blunders do not decide
    return np.c_[np.logaddexp(np.log(0.97) + good, np.log(0.03) + bad), q, 1e6 * (r**2).sum(1)]


def kernels():
    """Is the distortion better described by the kernel of E1 or by a curl-free one? The known Gaia stars, each predicted from the others in its exposure, with
    everything learned anew for either kernel. Nothing is said about the withheld stars."""
    X, out, density = known_images(load(corrected=False)), {}, {}
    night = np.unique([x["group"] for x in X], return_inverse=True)[1]
    for family in ("matern32", "curlfree"):
        inst = learn_instrument(X, Shared("bands"), replace(START, family=family))
        with Pool(WORKERS) as p:
            R = p.map(_density, [(x, inst) for x in X], chunksize=16)
        a, density[family] = np.concatenate(R), np.bincount(night, [r[:, 0].sum() for r in R])
        ok = a[:, 1] < 25
        out[family] = dict(density=density[family].sum(), rms=np.sqrt(a[ok, 2].mean() / 2), ratio=np.sqrt(a[ok, 1].mean() / 2), amp=inst.hyper.amp, scale=inst.hyper.scale)
        print(family, out[family], flush=True)
    gain = density["curlfree"] - density["matern32"]
    out |= dict(gain=gain.sum(), gain_se=gain.std() * len(gain) ** 0.5, nights=len(gain), exposures=len(X), positions=len(a))
    print(f"log density with the curl-free kernel, minus that with the other: {out['gain']:.0f} ± {out['gain_se']:.0f}")
    record.save(f"{RESULTS}/kernels", out, [DATA / "stack.pkl"], SETTINGS)


def learn_hyper():
    d, t0, out = load(corrected=False), time.time(), {}
    inst = learn_instrument(known_images(d), Shared("bands"))
    out["shared"], out[FAMILY] = (inst.theta, inst.cov), inst.hyper
    print(f"refraction in g, r, i, z {inst.theta[:4].round(3)}, for red stars in g more by {10 * inst.theta[4]:.1f} mas per mag; {inst.hyper} [{time.time() - t0:.0f} s]", flush=True)
    pickle.dump(out, open(DATA / "hyper.pkl", "wb"))
    d = load()
    a = (d["exposures"], d["ra"], d["dec"], d["prior"], d["known"])
    out["plain"] = learn(*a, out[FAMILY].without_distortion(), ("jitter", "err_scale"), n=80)
    print("plain", out["plain"], f"[{time.time() - t0:.0f} s]", flush=True)
    # noise that exposures share, from the known stars, each tied by the others
    for k in (FAMILY, "plain"):
        N, far, n, _ = known_noise(*a, out[k])
        out[k + " noise"], out[k + " far"] = N, far
        print(f"{k}: {n} known stars; {N}; {far.sum()} too far from their Gaia place to be references [{time.time() - t0:.0f} s]", flush=True)
    pickle.dump(out, open(DATA / "hyper.pkl", "wb"))


def solve(family=FAMILY):
    d, H = load(), pickle.load(open(DATA / "hyper.pkl", "rb"))
    ex, ra, dec, h, hp, N, Np = d["exposures"], d["ra"], d["dec"], H[family], H["plain"], H[f"{FAMILY} noise"], H["plain noise"]
    far = H[f"{FAMILY} far"]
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


def turbulence(h):
    """Size of the distortion: mean over exposures of its variance, both axes together (mas^2); of its amplitude along each axis (mas) and its scales (arcsec)."""
    f = np.exp(2 * h.amp_spread**2)
    return dict(variance=1e6 * f * (h.amp[0] ** 2 + h.amp[1] ** 2), amplitude=[1e3 * a * f**0.5 for a in h.amp], scale=list(h.scale))


def report(d, res, noise):
    """Proper motions of withheld Gaia stars against DR4, on the same stars for every method."""
    G, w, out = d["G"], d["withheld"], {}
    k = w & np.all([np.isfinite(p[:, 0]) for p, _ in res.values()], axis=0)
    Z = {}
    for m, (par, cov) in res.items():
        C = cov[k][:, 3:, 3:] + d["cov"][k][:, 3:, 3:]
        Z[m] = (par[k][:, 3:], metrics.whiten(par[k][:, 3:], C), np.sqrt(np.einsum("nii->n", cov[k][:, 3:, 3:]) / 2))
    ok = np.all([np.sqrt((z**2).sum(1) / 2) < 5 for _, z, _ in Z.values()], axis=0)
    pick = np.random.default_rng(0).integers(0, ok.sum(), (2000, ok.sum()))
    boot = lambda v: np.sqrt((v[ok] ** 2).mean(1)[pick].mean(1))
    print(f"\nproper motions of {ok.sum()} withheld Gaia stars against DR4 ({(~ok).sum()} beyond 5 sigma left out): error ratio | rms (mas/yr) | median quoted | rms relative to plain")
    for m, (e, z, q) in Z.items():
        out[m] = dict(ratio=metrics.error_ratio(z[ok]), ratio_se=float(boot(z).std()), rms=float(np.sqrt(np.mean(e[ok] ** 2))), quoted=float(np.median(q[ok])), relative=float(np.sqrt(np.mean(e[ok] ** 2) / np.mean(Z["plain"][0][ok] ** 2))), relative_se=float((boot(e) / boot(Z["plain"][0])).std()), axes=np.sqrt((z[ok] ** 2).mean(0)))
        v = out[m]
        by = "  ".join(f"G={lo}-{hi}: {np.sqrt(np.mean(z[g] ** 2)):.2f} ({g.sum()})" for lo, hi in ((15, 18), (18, 19.5), (19.5, 21.5)) for g in [ok & (G[k] >= lo) & (G[k] < hi)])
        print(f"  {m:10s} {v['ratio']:.2f}±{v['ratio_se']:.2f} | {v['rms']:.2f} | {v['quoted']:.2f} | {v['relative']:.3f}±{v['relative_se']:.3f}    error ratio east {v['axes'][0]:.2f}, north {v['axes'][1]:.2f}; by magnitude: {by}")
    ex = d["exposures"]
    t = [e["mjd"] for e in ex]
    faint = {}
    for lo in range(20, 24):
        g = ~d["gaia"] & (d["mag"] >= lo) & (d["mag"] < lo + 1)
        faint[lo] = dict(n=int(g.sum()), **{m: float(np.nanmedian(np.sqrt(c[g][:, 3, 3]))) for m, (_, c) in res.items()})
    print("stars Gaia does not have, median quoted proper-motion error (mas/yr):", {k: {a: round(b, 2) for a, b in v.items()} for k, v in faint.items()})
    per = [np.median([len(e["star"]) for e in ex]), np.median([d["known"][e["star"]].sum() for e in ex])]
    record.save(f"{RESULTS}/motions", dict(methods=out, n=int(ok.sum()), beyond5=int((~ok).sum()), stars=len(G), gaia=int(d["gaia"].sum()), withheld=int(w.sum()), exposures=len(ex), by_band={b: sum(e["band"] == b for e in ex) for b in BANDS}, nights=len({e["night"] for e in ex}), stars_per_exposure=per[0], known_per_exposure=per[1], seasons=len({e["group"] for e in ex}), blocks=len({e["block"] for e in ex}), years=(max(t) - min(t)) / 365.25, faint=faint, noise=vars(noise), turbulence=turbulence(pickle.load(open(DATA / "hyper.pkl", "rb"))[FAMILY])), [DATA / "stack.pkl", DATA / "hyper.pkl"], SETTINGS)


def stored_report():
    X = pickle.load(open(DATA / "solution.pkl", "rb"))
    report(load(), X["res"], X["hyper"][f"{FAMILY} noise"])


def _gaia_error(e, d):
    """Covariance (arcsec^2) of the DR4 track of each of the exposure's Gaia stars; zero for the others."""
    s = e["star"]
    return np.where(d["gaia"][s][:, None, None], track_cov(e, d["ra"], d["dec"], d["cov"], s), 0.0)


def few_frames(treatment=None, band=None, tilt=None):
    """Training and test exposures for the few-star test, corrected, as experiments/fewstar.py wants them, and the instrument they were corrected with.

    Positions come from each CCD's typical linear map, so nothing in them was fitted to the exposure itself. Known stars in every other night
    teach the shared terms and the hyperparameters; withheld stars in the remaining nights are predicted from known ones. ``treatment`` of color
    as in experiments/sdss/run.py; ``tilt``: the shift with brightness as it is known, to be the same for all of them."""
    how = dict(ignored=("none", False, None), fixed=("none", True, None), free=("none", True, 10.0), predicted=("one" if band else "bands", True, "learned"))[treatment or "predicted"]
    d = load(corrected=False)
    J = {c: np.median([e["jac"] for e in d["exposures"] if e["ccd"] == c and e["night"] % 2 == 0], axis=0) for c in {e["ccd"] for e in d["exposures"]}}
    F = []
    for e in d["exposures"]:
        s = e["star"]
        g = d["gaia"][s]
        if (band and e["band"] != band) or d["known"][s].sum() < 20:
            continue
        p = (e["pix"] - [1024, 2048]) @ J[e["ccd"]].T + e["static"]
        u = e["p"] - e["y"] - p
        F.append(dict(xy=p[g], u=u[g] - np.median(u[g], 0), S=(e["S"] + _gaia_error(e, d))[g], extra=e["extra"][g], bright=e["extra"][g][:, 1:], own=own_error(e)[g], k=e["k"][g], red=e["red"][g], pix=e["pix"][g], tanz=e["tanz"], q=e["q"], band=e["band"], ccd=e["ccd"], group=e["night"], G=d["G"][s][g], color=d["color"][s][g], star=d["ids"][s][g],
                      ref=d["known"][s][g], target=d["withheld"][s][g], field=e["night"], center=np.zeros(2), mjd=e["mjd"]))
        if tilt is not None:
            F[-1]["u"] = F[-1]["u"] - refraction.shift(brightness(F[-1]["own"]) @ tilt, e["tanz"], e["q"])
    train, design = [f for f in F if f["field"] % 2 == 0], Shared(how[0], how[1], tilt=tilt is None)
    covariates = slice(None) if how[2] else slice(1, None)
    pick = lambda f: {**f, **{k: f[k][f["ref"]] for k in ("xy", "u", "S", "bright", "own", "k", "red", "pix")}, "extra": f["extra"][f["ref"]][:, covariates]}
    # as in the stack, but a few stars also need the prior on the linear plate terms
    start = replace(START, plate_sd=(INF, 0.03), extra_sd=START.extra_sd[covariates])
    if how[2] == 10.0:
        start = replace(start, extra_sd=(INF, *START.extra_sd[1:]))
    inst = learn_instrument([pick(f) for f in train], design, start, instrument.FREE + ("extra_sd",), n_hyper=80 if treatment is None else 160)
    if how[2] == 10.0:
        inst.hyper = replace(inst.hyper, extra_sd=(10.0, *inst.hyper.extra_sd[1:]))
    for f in F:
        f["p"], f["u"], f["extra"] = f["xy"], f["u"] - inst.mean(f), f["extra"][:, covariates]
    n = SETTINGS["n_train"], SETTINGS["n_test"]
    return *(fewstar.subset([f for f in F if f["field"] % 2 == i], n[i], i + 1) for i in (0, 1)), inst


def few():
    """The few-star test of experiments/fewstar.py."""
    train, test, inst = few_frames()
    H = fewstar.learn(train, inst.hyper, WORKERS)
    R = fewstar.learn_rivals(train, WORKERS)
    h = H["joint + plate prior"]
    learned = dict(kernel=h.family, plate_sd=1e3 * h.plate_sd[1], plate_scale=h.plate_scale, linear=fewstar.linear_terms(train, h, WORKERS), plate_parts=1e4 * h.plate_sd[1] / h.plate_scale, err_scale=h.err_scale, amp_spread=h.amp_spread, extra_sd=h.extra_sd, p_out=h.p_out, sig_out=h.sig_out, distortion_1arcmin=fewstar.distortion_difference(h, 60), distortion_5arcmin=fewstar.distortion_difference(h, 300), refraction=inst.theta[:4], red=10 * inst.theta[4], red_limit=RED)
    pickle.dump(dict(hyper=H, rivals=R, test=test), open(DATA / "few.pkl", "wb"))
    refs = [int(f["ref"].sum()) for f in test]
    record.save(f"{RESULTS}/score", dict(table=fewstar.score(test, H, R, WORKERS, stars_too=True), learned=learned, reference_stars=np.median(refs)), [DATA / "stack.pkl"], SETTINGS)


def loose():
    """The same for our tie alone, with nothing left out but withheld stars that the whole stack puts far from their Gaia place."""
    d, X, Y = load(corrected=False), pickle.load(open(DATA / "few.pkl", "rb")), pickle.load(open(DATA / "solution.pkl", "rb"))
    far = d["ids"][d["withheld"] & (np.hypot(*Y["res"]["joint"][0][:, :2].T) > 200)]
    print(f"left out: {far.tolist()}")
    m = "joint + plate prior"
    record.save(f"{RESULTS}/score_loose", dict(table=fewstar.score(X["test"], {m: X["hyper"][m]}, None, WORKERS, stars_too=True, limit=np.inf, skip=far), left_out=len(far)), [DATA / "stack.pkl"], SETTINGS)


def width():
    """What it is worth to know which of the linear terms vary: our tie with one common width for all four, against their learned covariance."""
    X, m = pickle.load(open(DATA / "few.pkl", "rb")), "joint + plate prior"
    h = X["hyper"][m]
    record.save(f"{RESULTS}/score_width", dict(table=fewstar.score(X["test"], {m: h, "one width": replace(h, plate_cov=None)}, None, WORKERS, stars_too=True), width=1e3 * h.plate_sd[1]), [DATA / "stack.pkl", DATA / "few.pkl"], SETTINGS)


def color():
    """The few-star test with four treatments of color, for each band. The shift with brightness comes from the training exposures of all bands."""
    out, (_, _, every) = {}, few_frames()
    tilt = every.theta[every.design.tilt + np.arange(every.design.n_tilt)]
    for b in BANDS:
        versions, hyper = {}, {}
        for t in ("ignored", "fixed", "free", "predicted"):
            _, versions[t], inst = few_frames(t, b, tilt)
            hyper[t] = inst.hyper
        print(f"=== {b}", flush=True)
        out[b] = colors.score(versions, hyper, WORKERS, ns=(3, 4, 5, 6, 8, 12, 20), stars_too=True)
    record.save(f"{RESULTS}/color", dict(bands=out, tilt=tilt), [DATA / "stack.pkl"], SETTINGS)


SINGLE = ("plain", "tied", "plain all", "joint")


def _single(a):
    """Withheld stars of one exposure by each method: tied position minus the star's nominal (DR4) track, and the covariance of the frame."""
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
    A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(len(s), e["mjd"]), EPOCH)
    track, St = np.einsum("nij,nj->ni", A, par[s]) / 1e3, np.einsum("nij,njk,nlk->nil", A, cov[s], A) / 1e6
    for m, like, hh in (("plain all", "plain", plain), ("joint", "tied", h)):
        r, F, _ = Tie(e["p"], track - e["y"], noise[like] + St, one(hh), extra=e["extra"], bad=drop).leave_one_out()
        out[m] = (track[q] - r[q], F[q])
    # a withheld star's own noise as the known stars predict it, not as its own residuals suggest
    own = {m: (white(e, hh) + block(typical))[q] for m, hh in (("plain", plain), ("tied", h), ("plain all", plain), ("joint", h))}
    return s[q], np.full(q.sum(), e["night"]), track[q], St[q], _gaia_error(e, d)[q], out, own, (len(p), len(s))


def single():
    """How well does each method place a withheld star in one exposure at full density?

    Judged twice: against the star's own track in these images, which tests the tie alone, and against its DR4 track, where the constant
    offset between the two catalogs' ideas of where the star is comes in as well. Standard errors resample both nights and stars.
    """
    d, X = load(), pickle.load(open(DATA / "solution.pkl", "rb"))
    (par, cov), (scale, block_sd), N, one = X["res"]["joint"], X["stars"], X["hyper"][f"{FAMILY} noise"], X["one"]
    typical = N.frac * one
    slim = {**{k: d[k] for k in ("ra", "dec", "cov", "gaia", "withheld")}, "prior": X["prior"], "known": X["known"]}
    with Pool(WORKERS) as p:
        R = p.map(_single, [({k: v for k, v in e.items() if k not in ("pix", "static", "k", "Sk", "Sm", "red")}, slim, X["hyper"]["plain"], X["hyper"][X["family"]], par, cov, scale, block_sd, typical, dr) for e, dr in zip(d["exposures"], X["drop"], strict=True)], chunksize=8)
    s, night, track, St, gaia = (np.concatenate([r[i] for r in R]) for i in range(5))
    slow = (N.season(typical[s]) / 1e3) ** 2
    offset = (N.offset**2 + (N.offset_frac * one[s]) ** 2) / 1e6
    I = lambda v: v[:, None, None] * np.eye(2)
    G, rng = d["G"][s], np.random.default_rng(0)
    far = d["withheld"] & (np.hypot(*par[:, :2].T) > 200)  # a star 0.2 arcsec or more from its Gaia place
    out = dict(detections=len(s), stars=len(set(s)), known=float(np.median([r[7][0] for r in R])), all=float(np.median([r[7][1] for r in R])), displaced=int(far.sum()))
    print(f"{len(s)} detections of {out['stars']} withheld stars; reference stars per exposure: {out['known']:.0f} known, {out['all']:.0f} in all; {out['displaced']} star(s) more than 0.2 arcsec from Gaia")
    for truth in ("own track", "DR4", "DR4, displaced star left out"):
        print(f"against {truth}: rms (mas) and error ratio")
        for lo, hi in ((15, 18), (18, 19), (19, 20), (20, 21.5)):
            k = (G >= lo) & (G < hi) & ~(far[s] if "left out" in truth else np.zeros(len(s), bool))
            b, st = (np.unique(v[k], return_inverse=True)[1] for v in (night, s))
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
    record.save(f"{RESULTS}/single", out, [DATA / "solution.pkl"], SETTINGS)


if __name__ == "__main__":
    steps = dict(first=first, prepare=prepare, refraction=refraction_test, learn=learn_hyper, solve=solve, few=few, loose=loose, width=width, single=single, color=color, kernels=kernels, report=stored_report)
    for step in sys.argv[1:]:
        steps[step]()
