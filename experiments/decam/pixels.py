"""Eight deep fields of DES from their images: stars, galaxies and quasars measured in the same way in every exposure, and what each of them says about the frame.

The other experiments with DECam start from a public catalog of positions. This one starts from the images: one detector in the middle of each of the eight
shallow supernova fields, in the i band, on up to four nights in each year from 2013 to 2026. All images of a field are stacked, every object of the stack is
measured in every image, and the images are solved together. Galaxies then serve as objects at rest whose places are not known.

  python experiments/decam/zoom_fetch.py E1 28 i 4         the images of a field
  FIELD=E1 python experiments/decam/pixels.py measure      objects in the stack, and their centroids in every image: pixels_*.parquet
  FIELD=E1 python experiments/decam/pixels.py learn        the noise of the field, and what its images say about the objects
  FIELD=E1 python experiments/decam/pixels.py solve        motions of withheld Gaia stars by what holds the frame: results/pixels/<field>.json; after
                                                           ``learn`` for all fields, which together say how large the errors of the detector are
  python experiments/decam/pixels.py pool                  all fields together: results/pixels/pooled.json

After experiments/gaia/dr4.py sources and spectra, and chromatic.py, for the field, and rings.py.
"""

import os
import pickle
import sys
from dataclasses import replace
from functools import cache
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / x) for x in ("dense", "decam", "")]
import fields
import record
import rings
from noise import GRID, Noise, star_noise
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from stacks import EPOCH, WIDE, _known_residuals, _one_tie, by_star, effective, learn, solve_joint, white
from zoom import SITE, _center, _size, _spread, affine, centroid, clean, load

from pybast import Hyper, geometry, refraction
from pybast.joint import Exposure, Joint, normal_equations
from pybast.population import AT_REST, fit_population

FIELD, CCD, BAND, SCALE = fields.NAME, 28, "i", 0.263
IMAGES, DATA = ROOT / "data" / "zoom", ROOT / "data" / "pixels"
AT = {"E1": (7.8744, -43.0096), **fields.POINTINGS}
WORKERS = int(os.environ.get("WORKERS", 8))
UP = 0.082  # deg from the pointing of the telescope to the middle of detector 28
WIDTH, HEIGHT = 1070.0, 545.0  # arcsec: the stack
BRIGHT, FAINT = 17.6, 20.7  # G of the stars that tie the images for the stack
DEEP, SEEN, SHARE = 40.0, 6.0, 0.6  # signal-to-noise ratio in the stack and, at least, in one image; in how many images an object must be seen
POINT, WIDE_OBJECT = (0.94, 1.06), 1.15  # size relative to that of a star: point sources, and galaxies
COLOR, AIR = (4.0, 3.0), 10.0  # mas at tan z = 1: scatter of the refraction of faint stars and of galaxies about their mean; prior on that mean
TEST = 19.5  # G: every other Gaia star brighter than this is withheld from everything
KS, DRAWS, STEPS, BURN = (0, 5, 20, "all"), 6, 320, 200
FEWER = 10, 30, 100  # galaxies known to be at rest, while the others may move
FREE, REST = np.diag(np.square([300.0, 300.0, 10.0, 1e3, 1e3])), np.diag(np.square([300.0, 300.0, *AT_REST]))
SETTINGS = dict(ccd=CCD, band=BAND, bright=BRIGHT, faint=FAINT, deep=DEEP, seen=SEEN, share=SHARE, point=POINT, wide=WIDE_OBJECT, test=TEST, draws=DRAWS, steps=STEPS, burn=BURN, color_faint=COLOR[0], color_galaxy=COLOR[1], air=AIR, fewer=FEWER)


def center():
    ra, dec = AT[FIELD]
    return ra, dec + UP


def gaia():
    """DR4 around the detector, with the chromatic coordinate of each star in this band where its spectrum or color gives one."""
    g = pd.read_parquet(fields.SOURCES)
    c = pd.read_parquet(fields.CHROMATIC)
    c.index.name = "source_id"
    g = g.merge(c[[f"k_{BAND}", f"k_{BAND}_err"]].reset_index(), on="source_id", how="left") if "source_id" not in c else g.merge(c[["source_id", f"k_{BAND}", f"k_{BAND}_err"]], on="source_id", how="left")
    ra, dec = center()
    p = geometry.project(g.ra.to_numpy(), g.dec.to_numpy(), ra, dec)
    return g[(np.abs(p[:, 0]) < WIDTH / 2) & (np.abs(p[:, 1]) < HEIGHT / 2)].reset_index(drop=True)


def places(g, mjd):
    """Where the Gaia sources are at this time, in arcsec on the plane that touches the sky in the middle of the detector; those without a motion stay."""
    q = {c: np.nan_to_num(g[c].to_numpy(float)) for c in g.columns if g[c].dtype.kind == "f"}
    return geometry.at_epoch(q, mjd, *center())[0]


def plane(w, x, y):
    return geometry.project(*w.pixel_to_world_values(x, y), *center())


def pixel(w, s):
    return np.stack(w.world_to_pixel_values(*geometry.deproject(s, *center())), -1)


# --- the images ---------------------------------------------------------------------------------------------------------------


def _first(f):
    """The Gaia stars in one image: its seeing, zero point, and affine tie to DR4."""
    try:
        im, sd, w, info = load(f)
    except Exception as e:
        return f.name, None, str(e)
    g = gaia()
    ref = np.flatnonzero((g.pmra_error.notna() & (g.ruwe < 1.4) & g.phot_g_mean_mag.between(BRIGHT, FAINT)).to_numpy())
    s = places(g, info["mjd"])[ref]
    xy = pixel(w, s)
    ok = (xy > 30).all(1) & (xy[:, 0] < im.shape[1] - 30) & (xy[:, 1] < im.shape[0] - 30)
    ref, s, xy, mag = ref[ok], s[ok], xy[ok], g.phot_g_mean_mag.to_numpy()[ref[ok]]
    top = 0.6 * info["saturate"]
    first = [c for c in (centroid(im, *p, 2.0) for p in xy[mag < 19.8]) if c is not None and c[3] > 60 and c[8] < top]
    if len(first) < 6:
        return f.name, None, f"{len(first)} bright stars"
    m = np.median([(c[5] + c[6]) / 2 for c in first])
    sigma = float(np.sqrt(1 / max(1 / m - 1 / 4.0, 1e-3)))
    c = [centroid(im, *p, sigma) for p in xy]
    k = np.array([v is not None and v[8] < top and v[3] > 12 for v in c])
    if k.sum() < 15:
        return f.name, None, f"{k.sum()} stars"
    v = np.array([v for v, q in zip(c, k, strict=True) if q])
    p, err = plane(w, v[:, 0], v[:, 1]), np.hypot(v[:, 4] * SCALE, 0.012)
    good = np.ones(len(p), bool)
    for _ in range(5):
        a, _ = affine(p[good], (s[k] - p)[good], 1 / err[good])
        r = s[k] - p - np.c_[np.ones(len(p)), p] @ a
        good = np.hypot(*(r / err[:, None]).T) < 5
    tanz, q = refraction.zenith(*center(), info["mjd"], *SITE)
    zero = float(np.median(v[:, 2] * sd / info["exptime"] / 10 ** (-0.4 * (mag[k] - 20))))
    info |= dict(file=f.name, sigma=sigma, noise=sd, tanz=float(tanz), q=float(q), zero=zero, stars=int(good.sum()), scatter=float(1e3 * np.sqrt(np.mean(r[good][mag[k][good] < 19] ** 2))), affine=a.ravel().tolist())
    return f.name, info, None


def _partial(rows):
    """Weighted sum of a few images on the grid of the stack, and of their weights."""
    nx, ny = int(WIDTH / SCALE), int(HEIGHT / SCALE)
    X, Y = (np.arange(nx) - (nx - 1) / 2) * SCALE, (np.arange(ny) - (ny - 1) / 2) * SCALE
    top, bottom = np.zeros((ny, nx), np.float32), np.zeros((ny, nx), np.float32)
    # the map from the stack to an image is smooth: it is evaluated on a coarse grid and interpolated
    cx, cy = np.linspace(0, nx - 1, 41), np.linspace(0, ny - 1, 21)
    coarse = np.stack(np.meshgrid(X[0] + cx * SCALE, Y[0] + cy * SCALE), -1).reshape(-1, 2)
    fine = np.meshgrid(np.arange(nx) / (nx - 1) * 40, np.arange(ny) / (ny - 1) * 20)
    for e in rows:
        im, sd, w, _ = load(IMAGES / e["file"])
        im, bad = clean(im)
        a = np.array(e["affine"]).reshape(3, 2)
        q = pixel(w, coarse - np.c_[np.ones(len(coarse)), coarse] @ a).reshape(21, 41, 2)
        px, py = (map_coordinates(q[..., k], [fine[1], fine[0]], order=3, mode="nearest").astype(np.float32) for k in (0, 1))
        v = map_coordinates(im, [py, px], order=1, mode="constant", cval=0.0)
        k = map_coordinates(bad.astype(np.float32), [py, px], order=1, mode="constant", cval=1.0) < 0.01
        unit = sd / e["exptime"] / e["zero"]
        weight = 1 / (unit * e["sigma"]) ** 2
        top += np.where(k, weight * unit * v, 0).astype(np.float32)
        bottom += (weight * k).astype(np.float32)
    return top, bottom


def objects(S, depth, sigma, g):
    """The isolated objects of the stack: place, brightness, size against that of a star, and what Gaia knows of it."""
    f = gaussian_filter(np.where(depth > 0.5 * np.median(depth), S, 0), sigma)
    m, s = _spread(f[::3, ::3])
    z = (f - m) / s
    ny, nx = S.shape
    yy, xx = np.nonzero((z == maximum_filter(z, 9)) & (z > 8))
    b = 20
    k = (yy > b) & (yy < ny - b) & (xx > b) & (xx < nx - b) & (depth[yy, xx] > 0.7 * np.median(depth))
    yy, xx = yy[k], xx[k]
    flat = S - _spread(S[::3, ::3])[0]
    at = lambda i, j: np.stack([(j - (nx - 1) / 2) * SCALE, (i - (ny - 1) / 2) * SCALE], -1)
    bright, T = z[yy, xx], cKDTree(at(yy, xx))
    rows = []
    for n in np.flatnonzero(bright > DEEP):
        i, j = yy[n], xx[n]
        near = [q for q in T.query_ball_point(at(i, j), 9.0) if q != n]
        d = np.hypot(*(at(yy[near], xx[near]) - at(i, j)).T) if near else np.zeros(0)
        r = bright[near] / bright[n]
        if ((d < 4.0) & (r > 0.08)).any() or ((d < 6.5) & (r > 0.7)).any() or (r > 6).any():
            continue
        c = _center(flat, i, j, sigma)
        if np.hypot(*c) < 1.5:
            rows.append((*(at(i, j) + c * SCALE), bright[n], _size(flat, i, j, sigma), 20 - 2.5 * np.log10(max(f[i, j] - m, 1e-9) * 4 * np.pi * sigma**2)))
    t = pd.DataFrame(rows, columns=["xi", "eta", "signal", "size", "mag"])
    d, k = cKDTree(places(g, float(np.median(E_MJD)))).query(t[["xi", "eta"]].to_numpy(), distance_upper_bound=0.6)
    t["gaia"] = np.where(np.isfinite(d), k, -1)
    k = t.gaia >= 0
    t["G"] = np.where(k, g.phot_g_mean_mag.to_numpy()[np.where(k, t.gaia, 0)], np.nan)
    stars = t[k & t.G.between(17.8, 20) & (g.ruwe.to_numpy()[np.where(k, t.gaia, 0)] < 1.4)]
    # the size of a star may change a little across the detector
    B = lambda q: np.c_[np.ones(len(q)), q.xi / 500, q.eta / 250, (q.xi / 500) ** 2]
    use = np.ones(len(stars), bool)
    for _ in range(4):
        a = np.linalg.lstsq(B(stars)[use], stars["size"][use], rcond=None)[0]
        r = stars["size"] / (B(stars) @ a) - 1
        use = (np.abs(r - np.median(r[use])) < 3 * 1.4826 * np.median(np.abs(r[use] - np.median(r[use])))).to_numpy()
    t["size"] /= B(t) @ a
    print(f"{FIELD}: {len(t)} isolated objects, {k.sum()} in Gaia; size of a star {np.median(B(stars) @ a):.2f} pixels with a scatter of {100 * np.std(r[use]):.1f}%")
    return t.reset_index(drop=True)


E_MJD = [0.0]


def uncertainty(c, sigma):
    """Error of a windowed centroid (pixels per axis) from the noise of the pixels. ``centroid`` gives it for an object as wide as the window, of which a
    shift moves the windowed mean by one half of itself; for a wider one it is less."""
    return c[4] / 2 / np.clip(1 - (c[5] + c[6]) / 2 / sigma**2, 0.2, 0.8)


def _second(a):
    """Every object of the stack in one image."""
    e, t, shift = a
    im, _, w, info = load(IMAGES / e["file"])
    A = np.array(e["affine"]).reshape(3, 2)
    s = t[["xi", "eta"]].to_numpy() + shift
    xy = pixel(w, s - np.c_[np.ones(len(s)), s] @ A)
    rows, sg = [], e["sigma"]
    for n, p in enumerate(xy):
        c = centroid(im, *p, sg) if (p > 25).all() and p[0] < im.shape[1] - 25 and p[1] < im.shape[0] - 25 else None
        if c is not None and c[8] < 0.6 * info["saturate"] and c[3] > 4:
            rows.append((n, c[0], c[1], uncertainty(c, sg) * SCALE, c[3], (c[5] + c[6]) / 2 / sg**2))
    d = pd.DataFrame(rows, columns=["object", "x", "y", "err", "sn", "moment"])
    d[["xi", "eta"]] = plane(w, d.x.to_numpy(), d.y.to_numpy())
    return d.assign(file=e["file"])


def measure():
    global E_MJD
    files = sorted(IMAGES.glob(f"{FIELD}_c4d_*_{BAND}_{CCD}.fits.fz"))
    with Pool(WORKERS) as p:
        R = p.map(_first, files, chunksize=2)
        for n, x, why in R:
            if x is None:
                print(n, why)
        E = [x for _, x, _ in R if x is not None]
        scatter, seeing = np.array([e["scatter"] for e in E]), np.array([e["sigma"] for e in E])
        E = [e for e, a, b in zip(E, scatter, seeing, strict=True) if a < 2.5 * np.median(scatter) and b < 1.8 * np.median(seeing)]
        E.sort(key=lambda e: e["mjd"])
        E_MJD = [e["mjd"] for e in E]
        parts = p.map(_partial, [E[i :: WORKERS] for i in range(WORKERS)], chunksize=1)
        top, depth = sum(a for a, _ in parts), sum(b for _, b in parts)
        weight = np.array([1 / (e["noise"] / e["exptime"] / e["zero"] * e["sigma"]) ** 2 for e in E])
        sigma, g = float(np.sqrt(np.average(np.array([e["sigma"] for e in E]) ** 2, weights=weight))), gaia()
        t = objects(top / np.maximum(depth, 1e-6 * np.median(depth)), depth, sigma, g)
        middle = float(np.average(E_MJD, weights=weight))
        k = t.gaia.to_numpy() >= 0
        jobs = []
        for e in E:  # a Gaia star is looked for where it is at that time
            shift = np.zeros((len(t), 2))
            shift[k] = (places(g, e["mjd"]) - places(g, middle))[t.gaia[k]]
            jobs.append((e, t, shift))
        d = pd.concat(p.map(_second, jobs, chunksize=1), ignore_index=True)
    DATA.mkdir(parents=True, exist_ok=True)
    t.to_parquet(DATA / f"{FIELD}_objects.parquet"), d.to_parquet(DATA / f"{FIELD}_detections.parquet")
    pd.DataFrame(E).assign(affine=[str(e["affine"]) for e in E]).to_parquet(DATA / f"{FIELD}_exposures.parquet")
    print(f"{FIELD}: {len(E)} of {len(files)} images, {(max(E_MJD) - min(E_MJD)) / 365.25:.1f} yr, seeing {2.3548 * SCALE * np.median([e['sigma'] for e in E]):.2f} arcsec; {len(d)} positions")


# --- the solution -------------------------------------------------------------------------------------------------------------


def data():
    """The objects that are used, as stars with a Gaia motion, fainter stars, galaxies and quasars; and the images, with the positions of the objects."""
    t, d, x = (pd.read_parquet(DATA / f"{FIELD}_{n}.parquet") for n in ("objects", "detections", "exposures"))
    g, (ra0, dec0) = gaia(), center()
    n = d.groupby("object").agg(n=("sn", "size"), sn=("sn", "median")).reindex(range(len(t)))
    ok = (n.n >= SHARE * len(x)) & (n.sn >= SEEN)
    j = np.where(t.gaia >= 0, t.gaia, 0)
    has = (t.gaia >= 0).to_numpy() & g.pmra_error.notna().to_numpy()[j]
    point, wide = t["size"].between(*POINT), t["size"] > WIDE_OBJECT
    q = (g.classprob_dsc_combmod_quasar.to_numpy()[j] > 0.9) & has & (np.hypot(g.pmra / np.hypot(g.pmra_error, 0.05), g.pmdec / np.hypot(g.pmdec_error, 0.05)).to_numpy()[j] < 4) & (np.abs(g.parallax / g.parallax_error).to_numpy()[j] < 4)
    star = has & ~q & (g.ruwe.to_numpy()[j] < 1.4) & (g.ipd_frac_multi_peak.to_numpy()[j] <= 2)
    kind = np.full(len(t), "", object)
    kind[star & point], kind[q & point], kind[(t.gaia < 0).to_numpy() & point], kind[(~has) & wide] = "gaia", "quasar", "faint", "galaxy"
    t["kind"], t["row"] = kind, np.arange(len(t))
    t = t[ok & (t.kind != "")].reset_index(drop=True)
    r = g.iloc[np.where(t.gaia >= 0, t.gaia, 0)].reset_index(drop=True)
    known = (t.kind == "gaia").to_numpy()
    ra, dec = geometry.deproject(t[["xi", "eta"]].to_numpy(), ra0, dec0)
    ra, dec = np.where(known, r.ra, ra), np.where(known, r.dec, dec)
    motion, cov = np.zeros((len(t), 5)), np.tile(WIDE, (len(t), 1, 1))
    motion[known, 2:] = r.loc[known, ["parallax", "pmra", "pmdec"]].to_numpy(float)
    cov[known] = geometry.gaia_covariance({c: r[c].to_numpy(float)[known] for c in r.columns if c.endswith(("_error", "_corr")) or c == "ra"})
    k = np.where(known & r[f"k_{BAND}"].notna(), r[f"k_{BAND}"].fillna(0), 0.0)
    kerr = np.where(known & r[f"k_{BAND}"].notna(), r[f"k_{BAND}_err"].fillna(0), np.where(t.kind == "galaxy", COLOR[1], COLOR[0]))
    nominal, disks = geometry.project(ra, dec, ra0, dec0), rings.load(FIELD)
    index, ex = pd.Series(t.index, t.row), []
    d = d[d.object.isin(t.row)]
    for e in x.itertuples():
        q = d[d.file == e.file]
        s, xy, p = index[q.object].to_numpy(), q[["x", "y"]].to_numpy(), q[["xi", "eta"]].to_numpy()
        B = np.c_[np.ones(len(xy)), xy - xy.mean(0)]
        J = np.linalg.lstsq(B, p, rcond=None)[0][1:].T
        p = p - 1e-3 / SCALE * rings.shift(xy + 1, CCD, BAND, disks) @ J.T  # the rings of the detector, in pixels, taken out
        track = nominal[s] + np.einsum("nij,nj->ni", geometry.motion_design(ra[s], dec[s], np.full(len(s), e.mjd), EPOCH), motion[s]) / 1e3
        y = p - track + refraction.shift(k[s], e.tanz, e.q)
        z = 1e-3 * refraction.toward_zenith(e.tanz, e.q)
        S = (q.err.to_numpy() ** 2)[:, None, None] * np.eye(2) + (kerr[s] ** 2)[:, None, None] * np.outer(z, z)
        y = y - np.median(y[known[s]], 0)
        year = 2000 + (e.mjd - 51544.5) / 365.25
        keep = np.hypot(*y.T) < np.where(known[s], 0.3, 0.5)
        ex.append(dict(star=s[keep], p=nominal[s][keep], y=y[keep], S=S[keep], mjd=e.mjd, block=int(year - 0.3), group=0, extra=None, name=e.file, up=refraction.toward_zenith(e.tanz, e.q)))
    bright = known & (r.phot_g_mean_mag < TEST).to_numpy()
    test = np.zeros(len(t), bool)
    test[np.flatnonzero(bright)[np.argsort(r.phot_g_mean_mag.to_numpy()[bright])][::2]] = True
    return dict(t=t, ra=ra, dec=dec, motion=motion, cov=cov, known=known, test=test, G=r.phot_g_mean_mag.to_numpy(), ex=ex)


def shared_noise(R):
    """How much of a star's error the images of a season have in common: the typical fraction and its scatter, from stars whose place is known."""
    S = [star_noise(*x) for x in R.values() if len(x[0]) >= 15]
    dl = np.log(GRID[1] / GRID[0])
    for _ in range(2):
        nll = lambda p, S=S: -sum(np.logaddexp.reduce(s.loglike - 0.5 * ((np.log(GRID) - p[0]) / np.exp(p[1])) ** 2 - p[1] + np.log(dl)) for s in S)
        p = minimize(nll, [np.log(0.4), np.log(0.6)], method="Nelder-Mead").x
        S = [star_noise(*x, frac=float(np.exp(p[0])), spread=float(np.exp(p[1]))) for x in R.values() if len(x[0]) >= 15]
    return Noise(float(np.exp(p[0])), float(np.exp(p[1])), 0.0, 0.0)


def prepare(d):
    """What the images need before they are solved: the statistics of the distortion, from the Gaia stars that are not withheld, and every object's noise."""
    ra, dec, ex, use = d["ra"], d["dec"], d["ex"], d["known"] & ~d["test"]
    start = Hyper(amp=(0.006, 0.006), scale=(150.0, 150.0), jitter=(0.003, 0.003), amp_spread=0.4, plate_sd=(float("inf"), 0.2), p_out=0.01, sig_out=0.1)
    h = learn(ex, ra, dec, d["cov"], use, start, ("amp", "scale", "jitter", "amp_spread", "err_scale"), n=60, workers=WORKERS)
    with Pool(WORKERS) as p:
        amps = [r[1] for r in p.map(_one_tie, [(e, white(e, h), ra, dec, d["cov"], use, h) for e in ex], chunksize=2)]
        R = by_star(p.map(_known_residuals, [(e, ra, dec, d["cov"], use, h) for e in ex], chunksize=2))
    N = shared_noise(R)
    # every star is measured against a track of its own, which the galaxies tie to the sky, so that all stars are treated alike
    prior = np.tile(WIDE, (len(ra), 1, 1))
    prior[(d["t"].kind == "galaxy") | (d["t"].kind == "quasar")] = REST
    _, _, (scale, common), drop = solve_joint(ex, ra, dec, prior, h, N, amps=amps, rounds=3)
    return dict(h=h, amps=amps, noise=N, scale=scale, common=common, drop=drop)


def equations(d, q, members):
    """What the images say about these objects, whose motions are now measured from rest, for all of them alike."""
    used, hh = effective(d["ex"], q["h"], q["scale"], q["common"])
    index, ex = np.full(len(members), -1), []
    # how much more or less than an average Gaia star the air displaces the galaxies, and the faint stars, is one number for each, learned from all images
    group = np.stack([(d["t"].kind == k).to_numpy() for k in ("galaxy", "faint")], -1).astype(float)
    index[members] = np.arange(members.sum())
    for e, a, lost in zip(used, q["amps"], q["drop"], strict=True):
        k = members[e["star"]] & ~lost
        s = e["star"][k]
        A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(len(s), e["mjd"]), EPOCH)
        ex.append(Exposure(index[s], e["p"][k], e["y"][k] + np.einsum("nij,nj->ni", A, d["motion"][s]) / 1e3, e["S"][k], e["mjd"], hh, amp=a, common=group[s][:, None, :] * e["up"][None, :, None]))
    return normal_equations(d["ra"][members], d["dec"][members], ex, mjd0=EPOCH, threads=4, common_sd=AIR)


def gaia_against_galaxies(d, eq):
    """The motions of the Gaia stars that are not withheld, if the galaxies hold the frame, minus those of DR4, and the variances expected of the differences."""
    kind = d["t"].kind.to_numpy()
    cov = np.tile(FREE, (len(kind), 1, 1))
    cov[(kind == "galaxy") | (kind == "quasar")] = REST
    J, k = Joint.from_equations(eq, np.zeros((len(kind), 5)), cov), np.flatnonzero(d["known"] & ~d["test"] & (d["G"] < FAINT))
    return J.par[k][:, 3:] - d["motion"][k][:, 3:], np.einsum("nii->ni", J.covariance()[k][:, 3:, 3:] + d["cov"][k][:, 3:, 3:])


def imitated():
    """The motion (mas/yr per axis) that errors of the detector imitate as the pointing of the telescope drifts over the years.

    It is what the motions of the Gaia stars that are not withheld scatter about those of DR4 beyond their errors, in all fields together. Every object is
    taken to have such a motion of its own on top of the real one."""
    parts = [np.load(f) for f in sorted(DATA.glob("*_known.npz"))]

    def lost(p):
        out = 0.0
        for q in parts:
            r, v = q["r"], q["V"] + np.exp(2 * p[0])
            z = np.abs(r - (r / v).sum(0) / (1 / v).sum(0)) / np.sqrt(v)  # the frame of the galaxies of a field may be off as a whole
            out += (np.where(z < 3.5, z**2, 7 * z - 12.25) + np.log(v)).sum() / 2
        return out

    q = min((minimize(lost, [x], method="Nelder-Mead") for x in (-3.0, -1.5)), key=lambda q: q.fun)
    h = 0.05
    curve = (lost(q.x + h) - 2 * q.fun + lost(q.x - h)) / h**2
    s = float(np.exp(q.x[0]))
    return s, s / float(np.sqrt(max(curve, 1e-3))), len(parts), sum(len(q["r"]) for q in parts)


def loosened(cov, s):
    cov = cov.copy()
    cov[:, [3, 4], [3, 4]] += s**2
    return cov


HOLDS, SOME = ("Gaia stars", "all stars", "stars and galaxies", "galaxies"), "galaxies in part"


def _solve(a):
    """The motions of the withheld stars, if K Gaia stars have a known motion and the frame is held by these objects. For galaxies in part, K is the number
    of galaxies that are known to be at rest, and no star has a known motion."""
    how, K, seed, extra = a
    d, q, Q, _ = kept()
    kind, n = d["t"].kind.to_numpy(), len(d["t"])
    every = np.flatnonzero(d["known"] & ~d["test"] & (d["G"] < FAINT))
    known, still = np.zeros(n, bool), (kind == "galaxy") | (kind == "quasar")
    if how == SOME:
        still[np.random.default_rng([K, seed]).permutation(np.flatnonzero(kind == "galaxy"))[K:]] = False
    else:
        known[every if K == "all" else np.random.default_rng([K, seed]).permutation(every)[:K]] = True
    if how == "Gaia stars":
        members = known | d["test"]
        eq = equations(d, q, members).reduced()
    else:
        members, eq = Q["stars and galaxies" if how == SOME else how]
    mean, cov = np.where(known[:, None], d["motion"], 0.0), np.where(known[:, None, None], d["cov"], FREE)
    cov[still] = REST
    mean, cov, i = mean[members], loosened(cov[members], extra), np.flatnonzero(members)
    if how in ("all stars", "stars and galaxies", SOME):
        drawn = ((kind == "gaia") & ~known | (kind == "faint"))[members]
        mag = d["t"].mag.to_numpy()[members]
        k = np.flatnonzero(known[members])
        seen = (mean[k][:, 2:], cov[k][:, 2:, 2:], mag[k], np.full(len(k), 2.0)) if len(k) else None
        f = fit_population(eq, mean, cov, drawn, mag, np.full(len(mag), 2.0), measured=seen, steps=STEPS, burn=BURN, seed=seed)
        par, C = f.par, f.cov
    else:
        J = Joint.from_equations(eq, mean, cov)
        par, C = J.par, J.covariance()
    w = d["test"][members]
    r = par[w][:, 3:] - d["motion"][i[w]][:, 3:]
    V = C[w][:, 3:, 3:] + d["cov"][i[w]][:, 3:, 3:] + extra**2 * np.eye(2)
    return [(how, str(K), seed, int(s), *a, v[0, 0], v[0, 1], v[1, 1]) for s, a, v in zip(i[w], r, V, strict=True)]


@cache
def kept():
    """For the worker processes: the field, what was learned about it, and the equations of its images."""
    return pickle.load(open(DATA / f"{FIELD}_equations.pkl", "rb"))


def score(T):
    """Error (rms per axis, mas/yr), error ratio, and mean offset of the motions, by what holds the frame."""
    out = {}
    for (how, K), t in T.groupby(["how", "K"], sort=False):
        det = t.c00 * t.c11 - t.c01**2
        chi = (t.c11 * t.east**2 - 2 * t.c01 * t.east * t.north + t.c00 * t.north**2) / det
        m = t.groupby("seed")[["east", "north"]].mean()
        out.setdefault(how, {})[K] = dict(rms=float(np.sqrt((t.east**2 + t.north**2).mean() / 2)), ratio=float(np.sqrt(chi.mean() / 2)), offset=float(np.sqrt((m**2).to_numpy().mean())), error=float(np.sqrt((t.c00 + t.c11).mean() / 2)), stars=int(t.star.nunique()))
    return out


def learned():
    """Everything about a field that does not depend on which stars have a known motion: its noise, and the equations of its images."""
    d = data()
    kind = d["t"].kind.to_numpy()
    counts = {k: int((kind == k).sum()) for k in ("gaia", "faint", "galaxy", "quasar")}
    print(f"{FIELD}: {len(d['ex'])} images; " + ", ".join(f"{v} {k}" for k, v in counts.items()) + f"; {d['test'].sum()} withheld")
    q = prepare(d)
    h, N = q["h"], q["noise"]
    q["size"] = {k: float(np.median(q["common"][kind == k])) for k in counts if counts[k]}
    print(f"distortion {1e3 * h.amp[0]:.1f}, {1e3 * h.amp[1]:.1f} mas over {h.scale[0]:.0f}, {h.scale[1]:.0f} arcsec; independent noise {1e3 * h.jitter[0]:.1f}, {1e3 * h.jitter[1]:.1f} mas, errors times {h.err_scale:.2f}; common to a season {N.frac:.2f} of the error; in mas: {({k: round(v, 1) for k, v in q['size'].items()})}")
    stars, still = np.isin(kind, ["gaia", "faint", "quasar"]), np.isin(kind, ["galaxy", "quasar"])
    eqs = {how: (m, equations(d, q, m)) for how, m in (("all stars", stars), ("stars and galaxies", np.ones(len(kind), bool)), ("galaxies", still | d["test"]))}
    r, V = gaia_against_galaxies(d, eqs["stars and galaxies"][1])
    np.savez(DATA / f"{FIELD}_known.npz", r=r, V=V)
    full = eqs["stars and galaxies"][1]
    pickle.dump((d, q, {how: (m, eq.reduced()) for how, (m, eq) in eqs.items()}, replace(full, A=None, cols=None)), open(DATA / f"{FIELD}_equations.pkl", "wb"))


def solve():
    d, q, _, eq = kept()
    kind, h, N, size = d["t"].kind.to_numpy(), q["h"], q["noise"], q["size"]
    counts = {k: int((kind == k).sum()) for k in ("gaia", "faint", "galaxy", "quasar")}
    s, s_error, n, stars = imitated()
    print(f"{FIELD}: motions that errors of the detector imitate: {s:.2f} ± {s_error:.2f} mas/yr per axis, from {stars} stars in {n} fields")
    jobs = [("galaxies", 0, 0)] + [(SOME, k, s) for k in FEWER for s in range(DRAWS)] + [(how, K, s) for how in HOLDS[:3] for K in KS for s in range(1 if K in (0, "all") else DRAWS) if not (how == "Gaia stars" and K == 0) and not (how == "all stars" and K == 0 and counts["quasar"] == 0)]
    with Pool(WORKERS) as p:
        R = p.map(_solve, [(*j, s) for j in jobs], chunksize=1)
    T = pd.DataFrame([x for r in R for x in r], columns=["how", "K", "seed", "star", "east", "north", "c00", "c01", "c11"])
    T["G"], T["field"] = d["G"][T.star], FIELD
    T.to_parquet(DATA / f"{FIELD}_motions.parquet", index=False)
    # are the galaxies at rest? Each with a free motion, while all Gaia stars but the withheld ones hold the frame
    known = d["known"] & ~d["test"]
    J = Joint.from_equations(eq, np.where(known[:, None], d["motion"], 0.0), np.where(known[:, None, None], d["cov"], FREE))
    prior = np.where(known[:, None], d["motion"], 0.0), np.where(known[:, None, None], d["cov"], FREE)
    air, Vair = eq.common_terms(*prior)
    k, C = kind == "galaxy", J.covariance()
    f = kind == "faint"
    px, ex = J.par[f][:, 2], np.sqrt(C[f][:, 2, 2])
    near = np.abs(px - np.median(px)) < 5 * ex
    faint = dict(stars=int(f.sum()), mag=float(d["t"].mag[f].median()), parallax=float(np.average(px[near], weights=1 / ex[near] ** 2)), parallax_error=float((1 / ex[near] ** 2).sum() ** -0.5), motion_error=float(np.median(np.sqrt(np.einsum("nii->ni", C[f])[:, 3:]))), image_error=float(1e3 * np.median([np.sqrt(e["S"][f[e["star"]]][:, 0, 0]).mean() for e in d["ex"]])))
    v, e = J.par[k], np.sqrt(np.einsum("nii->ni", C[k]))
    good = np.hypot(*(v[:, 3:] / e[:, 3:]).T) < 5
    w = 1 / e[good][:, 3:] ** 2
    rest = dict(galaxies=int(k.sum()), moving=int((~good).sum()), mean=(w * v[good][:, 3:]).sum(0) / w.sum(0), scatter=w.sum(0) ** -0.5, ratio=float(np.sqrt(np.mean((v[good][:, 3:] / e[good][:, 3:]) ** 2))), error=float(np.median(e[:, 3:])),
                parallax=float(np.average(v[good][:, 2], weights=1 / e[good][:, 2] ** 2)), parallax_error=float((1 / e[good][:, 2] ** 2).sum() ** -0.5))
    np.savez_compressed(DATA / f"{FIELD}_galaxies.npz", par=v, err=e, mag=d["t"].mag[k], size=d["t"]["size"][k])
    out = dict(field=FIELD, images=len(d["ex"]), first=float(2000 + (d["ex"][0]["mjd"] - 51544.5) / 365.25), last=float(2000 + (d["ex"][-1]["mjd"] - 51544.5) / 365.25), objects=counts, withheld=int(d["test"].sum()), distortion=dict(amp=h.amp, scale=h.scale, jitter=h.jitter, err_scale=h.err_scale), common=N.frac, noise=size, imitated=dict(motion=s, error=s_error, stars=stars, fields=n), at_rest=rest, faint=faint, air=dict(galaxies=[air[0], Vair[0, 0] ** 0.5], faint=[air[1], Vair[1, 1] ** 0.5]), table=score(T))
    print(f"galaxies with a free motion: {rest['mean'][0]:+.3f} ± {rest['scatter'][0]:.3f}, {rest['mean'][1]:+.3f} ± {rest['scatter'][1]:.3f} mas/yr on average, error ratio {rest['ratio']:.2f}, {rest['moving']} of {rest['galaxies']} move by more than five times the error; parallax {rest['parallax']:+.2f} ± {rest['parallax_error']:.2f} mas")
    print(f"faint stars: parallax {faint['parallax']:+.2f} ± {faint['parallax_error']:.2f} mas, motions to {faint['motion_error']:.2f} mas/yr; refraction against an average Gaia star, mas at tan z = 1: galaxies {air[0]:+.1f} ± {Vair[0, 0] ** 0.5:.1f}, faint stars {air[1]:+.1f} ± {Vair[1, 1] ** 0.5:.1f}")
    for how, v in out["table"].items():
        print(f"  {how:20s}" + "   ".join(f"K={K}: {x['rms']:.2f} mas/yr, ratio {x['ratio']:.2f}, offset {x['offset']:.2f}" for K, x in v.items()))
    record.save(f"pixels/{FIELD}", out, [DATA / f"{FIELD}_{n}.parquet" for n in ("objects", "detections", "exposures")] + [fields.SOURCES, fields.CHROMATIC], SETTINGS)


def pool():
    """All fields: the errors of the withheld stars together, and whether the galaxies of each field are at rest."""
    names = [f for f in AT if (record.RESULTS / "pixels" / f"{f}.json").exists()]
    D = {f: record.load(f"pixels/{f}") for f in names}
    T = pd.concat([pd.read_parquet(DATA / f"{f}_motions.parquet") for f in names], ignore_index=True)
    rng, table = np.random.default_rng(1), {}
    det = T.c00 * T.c11 - T.c01**2
    T["chi"], T["sq"], T["var"] = (T.c11 * T.east**2 - 2 * T.c01 * T.east * T.north + T.c00 * T.north**2) / det / 2, (T.east**2 + T.north**2) / 2, (T.c00 + T.c11) / 2
    for (how, K), q in T.groupby(["how", "K"], sort=False):
        # one row for each star, then fields and stars are drawn again: the error of the frame is common to a field
        s = q.groupby(["field", "star"])[["chi", "sq", "var"]].mean().reset_index()
        by = {f: g[["chi", "sq", "var"]].to_numpy() for f, g in s.groupby("field")}
        fields_here, draws = list(by), []
        for _ in range(1000):
            pick = [by[f] for f in rng.choice(fields_here, len(fields_here))]
            v = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in pick])
            draws.append(np.sqrt(v.mean(0)))
        v, e = np.sqrt(s[["chi", "sq", "var"]].mean()), np.std(draws, axis=0)
        off = q.groupby(["field", "seed"])[["east", "north"]].mean()
        table.setdefault(how, {})[str(K)] = dict(rms=float(v.sq), rms_se=float(e[1]), ratio=float(v.chi), ratio_se=float(e[0]), error=float(v["var"]), offset=float(np.sqrt((off**2).to_numpy().mean())), stars=len(s), fields=len(by), each={f: [float(np.sqrt(g[:, 1].mean())), float(np.sqrt(g[:, 0].mean()))] for f, g in by.items()})
    m, s = (np.array([D[f]["at_rest"][k] for f in names], float) for k in ("mean", "scatter"))
    lost = lambda p: 0.5 * ((m**2 / (s**2 + np.exp(2 * p[0]))) + np.log(s**2 + np.exp(2 * p[0]))).sum()
    extra = float(np.exp(min((minimize(lost, [x], method="Nelder-Mead") for x in (-4.0, -2.0, -1.0)), key=lambda q: q.fun).x[0]))
    w = 1 / (s**2 + extra**2)
    both = lambda k, e: (lambda v, u: [float(np.average(v, weights=u**-2.0)), float((u**-2.0).sum() ** -0.5)])(np.array([D[f][k[0]][k[1]] for f in names], float), np.array([D[f][k[0]][e] for f in names], float))
    total = {k: int(sum(D[f]["objects"][k] for f in names)) for k in ("gaia", "faint", "galaxy", "quasar")}
    out = dict(fields=names, images=int(sum(D[f]["images"] for f in names)), first=float(min(D[f]["first"] for f in names)), last=float(max(D[f]["last"] for f in names)), objects=total, withheld=int(sum(D[f]["withheld"] for f in names)), galaxies=[int(min(D[f]["objects"]["galaxy"] for f in names)), int(max(D[f]["objects"]["galaxy"] for f in names))],
               quasars=[int(min(D[f]["objects"]["quasar"] for f in names)), int(max(D[f]["objects"]["quasar"] for f in names))], table=table, at_rest=dict(each={f: dict(mean=a, error=b) for f, a, b in zip(names, m, s, strict=True)}, mean=(w * m).sum(0) / w.sum(0), mean_error=w.sum(0) ** -0.5, extra=extra, rms=float(np.sqrt(np.mean(m**2))), ratio=float(np.sqrt(np.mean([D[f]["at_rest"]["ratio"] ** 2 for f in names]))), error=float(np.median([D[f]["at_rest"]["error"] for f in names])),
               moving=int(sum(D[f]["at_rest"]["moving"] for f in names))), parallax=dict(galaxies=both(("at_rest", "parallax"), "parallax_error"), faint=both(("faint", "parallax"), "parallax_error")), air=dict(galaxies=[D[f]["air"]["galaxies"] for f in names], faint=[D[f]["air"]["faint"] for f in names]),
               imitated=D[names[0]]["imitated"], amp=[float(1e3 * np.mean(D[f]["distortion"]["amp"])) for f in names])
    print(f"{len(names)} fields, {out['images']} images, {out['first']:.1f} to {out['last']:.1f}: " + ", ".join(f"{v} {k}" for k, v in total.items()) + f"; {out['withheld']} withheld")
    for how, v in table.items():
        print(f"  {how:20s}" + "   ".join(f"K={K}: {x['rms']:.2f} ± {x['rms_se']:.2f}, ratio {x['ratio']:.2f} ± {x['ratio_se']:.2f}" for K, x in v.items()))
    for f, a, b in zip(names, m, s, strict=True):
        print(f"  galaxies of {f}: {a[0]:+.2f} ± {b[0]:.2f}, {a[1]:+.2f} ± {b[1]:.2f} mas/yr; refraction {D[f]['air']['galaxies'][0]:+.1f}, faint stars {D[f]['air']['faint'][0]:+.1f} mas")
    r = out["at_rest"]
    print(f"  mean over the fields {r['mean'][0]:+.3f} ± {r['mean_error'][0]:.3f}, {r['mean'][1]:+.3f} ± {r['mean_error'][1]:.3f}; beyond their errors they scatter by {extra:.2f}; parallax of galaxies {out['parallax']['galaxies'][0]:+.2f} ± {out['parallax']['galaxies'][1]:.2f}, of faint stars {out['parallax']['faint'][0]:+.2f} ± {out['parallax']['faint'][1]:.2f} mas")
    record.save("pixels/pooled", out, [record.RESULTS / "pixels" / f"{f}.json" for f in names] + [DATA / f"{f}_motions.parquet" for f in names], SETTINGS)


if __name__ == "__main__":
    for step in sys.argv[1:]:
        dict(measure=measure, learn=learned, solve=solve, pool=pool)[step]()
