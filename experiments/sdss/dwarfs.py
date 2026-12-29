"""Every DR4 white dwarf of the field that moves faster than 100 mas/yr, fitted at all its SDSS epochs with several ways of making the tie.

At each epoch the white dwarf is tied to the Gaia DR4 stars of its image, never to itself. A position, parallax and proper motion are then
fitted to the epochs alone and compared with DR4, which had no part in them. The methods:

  survey        the coordinates that SDSS gives, on the system of the UCAC catalog
  shift         the same, moved by the median offset of the 33 nearest reference stars, as for Pan-STARRS1 (Lubow et al. 2021)
  affine, shift the same shift after an affine transformation instead of on the survey's coordinates
  affine        a six-parameter transformation fitted to all stars of the image, and an extra scatter
  affine + GP   the same fitted first and held fixed, then a Gaussian process on the residuals
  local         a linear fit with weights that fall with distance (El-Badry et al. 2026)
  no color      our tie, with the refraction and the color terms of the optics ignored
  ours          our tie

All but the first two start from the same pixel positions and take out the camera's fixed distortion. Only the last knows the stars' colors.
Everything learned from other images comes from the half of the sky that does not contain the white dwarf. The error of a white dwarf's own
refraction is the same at every epoch, and is counted that way.

  python experiments/sdss/dwarfs.py fit       all reference stars of each image
  python experiments/sdss/dwarfs.py few       five reference stars per image, drawn at random, many times
"""

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import DATA, SETTINGS, WORKERS, build, fit_epochs, load, path, ready, record  # noqa: I001  sets the thread limits before numpy is loaded

import numpy as np
import pandas as pd
import methods as M  # experiments/baselines, on the path through fewstar

from pybast import Tie, geometry, metrics

CLIP, NEAREST, FEW, DRAWS = 5.0, 33, 5, 40
ALL = ("survey", "shift", "affine, shift", "affine", "affine + GP", "local", "no color", "ours")
SPARSE = ("shift", "affine", "affine + GP", "local", "ours")
FIVE = ("east", "north", "parallax", "pmra", "pmdec")
# total proper motion (mas/yr) from the same survey, tied by the mean offset of the 100 nearest galaxies: Vidrih et al. 2007, Table 1
PUBLISHED = {2650215312368206976: (204, 5), 2654423998066862464: (161, 4)}


def images():
    """{(white dwarf, scan): image}. Of two images of one scan, the one in which it lies nearer the middle row."""
    det, exp, ref = (pd.read_parquet(DATA / f"dwarf_{t}.parquet") for t in ("detections", "exposures", "reference"))
    F, out = {f["name"]: f for f in build(det, exp, ref)}, {}
    for name, d in zip(exp.exposure, exp.dwarf, strict=True):
        f = F.get(name)
        if f is None or d not in f["star"]:
            continue
        row, k = abs(f["pix"][np.flatnonzero(f["star"] == d)[0], 1]), (int(d), f["group"])
        if k not in out or row < out[k][1]:
            out[k] = f, row
    return {k: v[0] for k, v in out.items()}


def halves(ids):
    """Which half of the learning never saw each white dwarf: the other one than its patch of sky belongs to, or the first if it is in no patch."""
    F = load()
    order = {k: i for i, k in enumerate(sorted({f["field"] for f in F}))}
    seen = {}
    for f in F:
        for s in np.intersect1d(f["star"], ids):
            seen[int(s)] = order[f["field"]] % 2  # patches with even numbers teach the instrument of FOLD 0
    return {int(s): 1 - seen[s] if s in seen else 0 for s in ids}


def corrected():
    """{(white dwarf, scan): (image as our tie gets it, image without color corrections, which half)}"""
    im = images()
    half = halves(np.array(sorted({k[0] for k in im})))
    out = {}
    for fold in (0, 1):
        k = [q for q in im if half[q[0]] == fold]
        for q, a, b in zip(k, ready([dict(im[q]) for q in k], fold=fold)[0], ready([dict(im[q]) for q in k], "conventional.pkl", fold)[0], strict=True):
            out[q] = a, b, fold
    return out


def hypers():
    get = lambda f, i: pickle.load(open(path(f, i), "rb"))
    return [dict(ours=get("instrument.pkl", i)["hyper"], plain=get("conventional.pkl", i)["hyper"], rivals=get("conventional_rivals.pkl", i), survey_sd=survey_scatter(i)) for i in (0, 1)]


def survey_scatter(fold):
    """Scatter per axis (arcsec) of the survey's own zero points from image to image, from the images that teach."""
    F = load()
    order = {k: i for i, k in enumerate(sorted({f["field"] for f in F}))}
    d = np.array([np.median(f["survey"] - f["a"], 0) for f in F if order[f["field"]] % 2 == fold])
    return 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0)


def place(ours, plain, d, H, refs, methods):
    """The white dwarf d in one image: tied position as an offset (arcsec) from its DR4 track, its covariance, and the displacement for one
    standard error of its refraction (which only our tie corrects), for every method.

    ``refs`` limits the reference stars (their Gaia ids). Gaia's error of the white dwarf itself has no part in it."""
    out = {}
    for m in methods:
        f = ours if m == "ours" else plain
        i = int(np.flatnonzero(f["star"] == d)[0])
        a = np.flatnonzero(f["star"] != d) if refs is None else np.flatnonzero(np.isin(f["star"], refs))
        own = f["Sb"][i] - f["Sk"][i]
        if m == "survey":
            out[m] = f["survey"][i] - f["a"][i], own + np.diag(np.square(H["survey_sd"])), np.zeros(2)
            continue
        if "shift" in m:
            u = f["a"] - f["survey"]
            if m == "affine, shift":  # an ordinary fit to all reference stars, without the ones far off
                good, A = a, np.c_[np.ones(len(f["p"])), f["p"] / 100]
                for _ in range(5):
                    r = f["u"] - A @ np.linalg.lstsq(A[good], f["u"][good], rcond=None)[0]
                    good = a[np.abs(r[a]).max(1) < 5 * 1.4826 * np.median(np.abs(r[a]))]
                u = r
            n = a[np.argsort(np.hypot(*(f["p"][a] - f["p"][i]).T))[:NEAREST]]
            mu = np.median(u[n], 0)
            C = own + np.diag(np.pi / 2 / len(n) * np.square(1.4826 * np.median(np.abs(u[n] - mu), 0)))
            out[m] = mu - u[i], C, np.zeros(2)
            continue
        if m in ("affine", "no color", "ours"):
            h = H["ours" if m == "ours" else "plain"]["no distortion" if m == "affine" else "joint + plate prior"]
            mu, C = Tie(f["p"][a], f["u"][a], f["S"][a], h, center=f["center"], extra=f["extra"][a]).predict(f["p"][[i]], own[None], extra=f["extra"][[i]])
            mu, C = mu[0], C[0]
        else:
            R = H["rivals"]
            q = R["err_scale"] ** 2
            tuned = [k[1] for k in R if isinstance(k, tuple) and k[0] == "local_linear" and k[1] != "all"]
            h = R["fit_then_gp"] if m == "affine + GP" else R["local_linear", "all" if len(a) > 2 * max(tuned) else max(n for n in tuned if n <= len(a))]
            train = dict(xy=f["p"][a], u=f["u"][a], S=q * f["S"][a], mag=f["G"][a])
            mu, C = M.predict_star(M.fit_then_gp if m == "affine + GP" else M.local_linear, train, f["p"][[i]], q * f["Sb"][[i]], h, f["G"][[i]])
            mu, C = mu[0], C[0]
        out[m] = mu - f["u"][i], C, f["kz"][i]
    return out


def _place(a):
    return place(*a)


def fit(d, C, t, kz, ra, dec):
    """Five parameters from the epochs alone, minus DR4's, with single-epoch blunders left out."""
    ok = np.ones(len(t), bool)
    for _ in range(5):
        m = fit_epochs(d[ok], C[ok], t[ok], kz[ok], ra, dec)
        r = d - np.einsum("nij,j->ni", geometry.motion_design(ra, dec, t, geometry.MJD_J2017_5), m.par) / 1e3
        new = np.sqrt(np.sum(metrics.whiten(r, C + np.einsum("ni,nj->nij", kz, kz)) ** 2, 1) / 2) < CLIP
        if (new == ok).all():
            break
        ok = new
    return m, ok


def running(d, C, t, kz, ra, dec, least=8):
    """The proper motion after every epoch, from the first ``least`` on: dates, motions minus DR4's, and their errors."""
    out = dict(mjd=[], pm=[], err=[])
    for n in range(least, len(t) + 1):
        m, _ = fit(d[:n], C[:n], t[:n], kz[:n], ra, dec)
        out["mjd"].append(t[n - 1]), out["pm"].append(m.par[3:]), out["err"].append(m.err[3:])
    return out


def catalog(ids):
    s = pd.read_parquet(DATA.parent / "gaia" / "sdss_sources.parquet").set_index("source_id").loc[ids]
    return s, dict(zip(s.index, geometry.gaia_covariance({c: v.to_numpy() for c, v in s.items()}), strict=True))


def sky_name(r):
    """SDSS J name from the position in 2005."""
    y = 2005.0 - r.ref_epoch
    ra, dec = r.ra + r.pmra * y / 3.6e6 / np.cos(np.radians(r.dec)), r.dec + r.pmdec * y / 3.6e6
    h, d = ra / 15, abs(dec)
    return f"J{int(h):02d}{int(h % 1 * 60):02d}{h * 60 % 1 * 60:05.2f}{'-' if dec < 0 else '+'}{int(d):02d}{int(d % 1 * 60):02d}{int(d * 60 % 1 * 60 * 10) / 10:04.1f}"


def summary(rows, methods, stars=None, resample=4000):
    """Over all white dwarfs and both axes: rms difference from DR4 and error ratio, of proper motions and of parallaxes; the weighted mean of the
    parallax differences; and each rms relative to that of our tie, with its 95% range when the white dwarfs are resampled. ``stars`` says which
    one each row belongs to, if not every row is one of its own."""
    stars = np.arange(len(rows)) if stars is None else np.unique(stars, return_inverse=True)[1]
    n = stars.max() + 1
    w = np.array([np.bincount(b, minlength=n) for b in np.random.default_rng(0).integers(0, n, (resample, n))])
    per = lambda v: np.bincount(stars, v, minlength=n) / np.bincount(stars, minlength=n)  # mean over the rows of each star
    out = {}
    for m in methods:
        delta, tot = (np.array([r[m][k] for r in rows]) for k in ("delta", "total_err"))
        z, pm, px, p = delta / tot, per((delta[:, 3:] ** 2).mean(1)), delta[:, 2], 1 / tot[:, 2] ** 2
        out[m] = dict(pm_rms=np.sqrt(pm.mean()), pm_median_err=np.median([r[m]["err"][3:] for r in rows]), pm_ratio=np.sqrt(np.mean(z[:, 3:] ** 2)), parallax_rms=np.sqrt(np.mean(px**2)), parallax_mean=(p * px).sum() / p.sum(), parallax_mean_err=np.sqrt(len(rows) / n / p.sum()),
                      parallax_median_err=np.median([r[m]["err"][2] for r in rows]), parallax_ratio=np.sqrt(np.mean(z[:, 2] ** 2)))
        ours = per((np.array([r["ours"]["delta"][3:] for r in rows]) ** 2).mean(1))
        q = np.sqrt((w @ pm) / (w @ ours))
        out[m].update(pm_over_ours=np.sqrt(pm.mean() / ours.mean()), pm_over_ours_lo=np.percentile(q, 2.5), pm_over_ours_hi=np.percentile(q, 97.5))
    return out


def tell(S):
    for m, v in S.items():
        print(f"{m:13s} pm rms {v['pm_rms']:.2f} mas/yr = {v['pm_over_ours']:.2f} ({v['pm_over_ours_lo']:.2f} to {v['pm_over_ours_hi']:.2f}) times ours (quoted {v['pm_median_err']:.2f}, error ratio {v['pm_ratio']:.2f}); parallax rms {v['parallax_rms']:.2f} mas, mean {v['parallax_mean']:+.2f}±{v['parallax_mean_err']:.2f} (quoted {v['parallax_median_err']:.2f}, ratio {v['parallax_ratio']:.2f})")


def full():
    X, H = corrected(), hypers()
    with Pool(WORKERS) as p:
        R = dict(zip(X, p.map(_place, [(a, b, k[0], H[i], None, ALL) for k, (a, b, i) in X.items()], chunksize=4), strict=True))
    ids = sorted({k[0] for k in X})
    s, G = catalog(ids)
    out, rows = {}, []
    for d in sorted(ids, key=lambda d: -np.hypot(s.pmra[d], s.pmdec[d])):
        K = sorted((k for k in X if k[0] == d), key=lambda k: X[k][0]["mjd"])
        t, r = np.array([X[k][0]["mjd"] for k in K]), s.loc[d]
        row = dict(name=sky_name(r), G=r.phot_g_mean_mag, bp_rp=r.bp_rp, epochs=len(K), first=2000 + (t[0] - 51544.5) / 365.25, last=2000 + (t[-1] - 51544.5) / 365.25, dr4=[0.0, 0.0, r.parallax, r.pmra, r.pmdec], dr4_err=np.sqrt(np.diag(G[d])), ra=r.ra, dec=r.dec, **{c: float(X[K[0]][0][c][X[K[0]][0]["star"] == d][0]) for c in ("k", "k_err")})
        for m in ALL:
            y, C, kz = (np.array([R[k][m][i] for k in K]) for i in (0, 1, 2))
            f, ok = fit(y, C, t, kz, r.ra, r.dec)
            row[m] = dict(delta=f.par, err=f.err, total_err=np.sqrt(np.diag(f.cov) + np.diag(G[d])), corr=f.cov[3, 4] / f.err[3] / f.err[4], chi2=f.chi2 / f.dof, used=int(ok.sum()), value=np.array(row["dr4"]) + f.par)
            row[m]["epochs"] = dict(offset=1e3 * y, cov=1e6 * C[:, [0, 0, 1], [0, 1, 1]], used=ok)  # without the common error of its refraction
            if m in ("survey", "affine", "ours"):
                row[m]["running"] = running(y, C, t, kz, r.ra, r.dec)
        if d in PUBLISHED:
            row["published"] = PUBLISHED[d]
        row["mjd"], row["tanz_east"], row["tanz_north"] = t, [X[k][0]["tanz"] * np.sin(X[k][0]["q"]) for k in K], [X[k][0]["tanz"] * np.cos(X[k][0]["q"]) for k in K]
        out[str(d)] = row
        rows.append(row)
        print(f"{row['name']} G={row['G']:.1f} {row['epochs']} epochs, DR4 pm ({r.pmra:.2f}, {r.pmdec:.2f}) parallax {r.parallax:.2f}")
        for m in ALL:
            v = row[m]
            print(f"   {m:13s} minus DR4: pm ({v['delta'][3]:+.2f}±{v['err'][3]:.2f}, {v['delta'][4]:+.2f}±{v['err'][4]:.2f})  parallax {v['delta'][2]:+.2f}±{v['err'][2]:.2f}  chi2/dof {v['chi2']:.2f}  epochs {v['used']}")
    S = summary(rows, ALL)
    tell(S)
    record.save("sdss/dwarfs", dict(stars=out, summary=S, n=len(rows), survey_scatter=[1e3 * h["survey_sd"] for h in H]), _inputs(), dict(SETTINGS, clip=CLIP, nearest=NEAREST, fast=100.0))


def _inputs():
    return [DATA / f"dwarf_{t}.parquet" for t in ("detections", "exposures", "reference")] + [path(f, i) for f in ("instrument.pkl", "conventional.pkl", "conventional_rivals.pkl") for i in (0, 1)]


def _few(a):
    """One white dwarf, one draw of five reference stars in every image."""
    X, d, H, seed, ra, dec, G, bright = a
    rng, res, t = np.random.default_rng([seed, d % 2**31]), {m: [] for m in SPARSE}, []
    for ours, plain, i in X:
        pool = ours["star"][(ours["star"] != d) & (ours["G"] < bright)]
        if len(pool) < FEW:
            continue
        t.append(ours["mjd"])
        for m, v in place(ours, plain, d, H[i], rng.choice(pool, FEW, replace=False), SPARSE).items():
            res[m].append(v)
    t, out = np.array(t), {}
    for m, v in res.items():
        f, ok = fit(*(np.array([x[i] for x in v]) for i in (0, 1)), t, np.array([x[2] for x in v]), ra, dec)
        out[m] = dict(delta=f.par, err=f.err, total_err=np.sqrt(np.diag(f.cov) + np.diag(G)), used=int(ok.sum()))
    return d, seed, out


def few(bright=20.0):
    X, H = corrected(), hypers()
    ids = sorted({k[0] for k in X})
    s, G = catalog(ids)
    jobs = [([X[k] for k in X if k[0] == d], d, H, seed, s.ra[d], s.dec[d], G[d], bright) for d in ids for seed in range(DRAWS)]
    with Pool(WORKERS) as p:
        R = p.map(_few, jobs, chunksize=2)
    S = summary([r[2] for r in R], SPARSE, [r[0] for r in R])
    tell(S)
    each = {str(d): summary([r[2] for r in R if r[0] == d], SPARSE) for d in ids}
    record.save("sdss/dwarfs_few", dict(summary=S, stars=each, n=len(ids)), _inputs(), dict(SETTINGS, few=FEW, draws=DRAWS, bright=bright, clip=CLIP))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        {"fit": full, "few": few}[step]()
