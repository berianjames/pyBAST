"""What a stack of images shows, by how the exposures are registered: a faint star that moves, a quasar that does not, and the objects around them.

The star is a red dwarf in the DES supernova field E1, 60 pc away, that moves by 0.32 arcsec per year according to Gaia DR4. In the g band it is so faint
that a single exposure hardly shows it. DECam has observed the field in every year since 2013, for DES until 2019 and for other programs since. The
images are public, and nothing else is needed: the Gaia stars are measured on them, and tie each exposure to DR4.

  python experiments/decam/zoom_fetch.py E1 11 g 5     the images: one detector, about five nights in a year
  python experiments/decam/zoom.py measure             the Gaia stars and the target in every exposure: measured.parquet, exposures.parquet
  python experiments/decam/zoom.py tie                 the exposures registered in three ways; motion and parallax of the target against DR4: ties.pkl
  python experiments/decam/zoom.py stack               the stacks for the figure, and how faint a source each of them shows: stacks.npz, results/zoom/stacks.json

After experiments/gaia/dr4.py sources zoom.
"""

import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    map_coordinates,
    maximum_filter,
    median_filter,
    spline_filter,
)
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / x) for x in ("decam", "")]
import record

from pybast import Hyper, Tie, fit_hyper, geometry, refraction

DATA, GAIA = ROOT / "data" / "zoom", ROOT / "data" / "gaia"
TARGET, QUASAR, FILES = 4992725827483261440, 4992729744492474368, "E1_*_g_11.fits.fz"
SITE = (-30.1697, -70.8065)  # Cerro Tololo
SCALE, WORKERS = 0.263, 8  # arcsec per pixel
BRIGHT, FAINT = 16.0, 20.8  # G of the stars that are measured
FIRST = 2013.7  # the date at which the stars would stay if they did not move
SHOWN = 11.0  # arcsec: half the width of the pictures in the figure
WIDER = 1.1  # objects at least so much wider than a star are galaxies
WIDTH, NODES = 150.0, 7  # arcsec: width of the stacks; the distortion is evaluated on so many points across
EARLY, LATE = 2017.5, 2021.5  # the difference images: exposures after LATE minus those before EARLY
GOOD, FLOOR = 5.0, 5.0  # stars this many errors from the tie are left out; mas added to every centroid error


def catalog():
    g = pd.read_parquet(GAIA / "zoom_sources.parquet")
    return g[g.pmra_error.notna()].set_index("source_id")


def reference():
    """The stars that tie the exposures. The target is not one of them."""
    g = catalog()
    k = (g.ruwe < 1.4) & (g.ipd_frac_multi_peak <= 2) & g.phot_g_mean_mag.between(BRIGHT, FAINT) & (g.index != TARGET)
    return g[k].reset_index()


_t = catalog().loc[TARGET] if (GAIA / "zoom_sources.parquet").exists() else None
RA, DEC, EPOCH = (float(_t.ra), float(_t.dec), 51544.5 + 365.25 * (float(_t.ref_epoch) - 2000)) if _t is not None else (0.0, 0.0, 0.0)
TRUTH = np.array([0, 0, float(_t.parallax), float(_t.pmra), float(_t.pmdec)]) if _t is not None else np.zeros(5)


def track(mjd, par=None):
    """Where the target is at this time, in arcsec on the plane that touches the sky at its place in DR4."""
    A = geometry.motion_design(np.array([RA]), np.array([DEC]), np.array([float(mjd)]), EPOCH)[0]
    return A @ (TRUTH if par is None else par) / 1e3


def centers():
    """The middle of the two stacks, in arcsec on the plane: the star at its DR4 epoch, and the quasar."""
    q = catalog().loc[QUASAR]
    return dict(star=np.zeros(2), quasar=geometry.project(np.array([q.ra]), np.array([q.dec]), RA, DEC)[0])


def places(g, mjd):
    return geometry.at_epoch({c: g[c].to_numpy() for c in g.columns if g[c].dtype.kind == "f"}, mjd, RA, DEC)[0]


def centroid(im, x, y, sigma, box=12):
    """Windowed centroid (pixels), flux in the window and its signal-to-noise ratio, from a sky-subtracted image in units of its noise."""
    i, j = round(y), round(x)
    if i < box or j < box or i >= im.shape[0] - box or j >= im.shape[1] - box:
        return None
    s = im[i - box : i + box + 1, j - box : j + box + 1]
    if not np.isfinite(s).all():
        return None
    v, u = np.mgrid[i - box : i + box + 1, j - box : j + box + 1].astype(float)
    cx, cy = x, y
    for _ in range(12):
        w = np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (2 * sigma**2))
        f = (w * s).sum()
        if f <= 0:
            return None
        dx, dy = 2 * (w * s * (u - cx)).sum() / f, 2 * (w * s * (v - cy)).sum() / f
        cx, cy = cx + dx, cy + dy
        if np.hypot(cx - x, cy - y) > 4:
            return None
        if np.hypot(dx, dy) < 1e-3:
            break
    # the noise of the centroid from that of the pixels, which is one, and from the photons of the star itself
    ex = 2 * np.sqrt((w**2 * (u - cx) ** 2).sum()) / f
    xx, yy, xy = ((w * s * a).sum() / f for a in ((u - cx) ** 2, (v - cy) ** 2, (u - cx) * (v - cy)))
    return cx, cy, f, f / np.sqrt((w**2).sum()), ex, xx, yy, xy, s.max()


def load(f):
    """Image in units of its own noise, the noise in counts, and the header; bad pixels and saturated ones are NaN."""
    h = fits.open(f)
    im, head, top = h[1].data.astype(np.float32), h[1].header, h[0].header
    ny, nx = im.shape
    sky, noise = np.zeros((ny // 128, nx // 128)), np.zeros((ny // 128, nx // 128))
    for i in range(sky.shape[0]):  # sky in squares of 128 pixels
        for j in range(sky.shape[1]):
            q = im[i * 128 : (i + 1) * 128, j * 128 : (j + 1) * 128].ravel()
            q = q[np.isfinite(q)]
            for _ in range(4):
                m = np.median(q)
                q = q[np.abs(q - m) < 3 * 1.4826 * np.median(np.abs(q - m)) + 1e-6]
            sky[i, j], noise[i, j] = np.median(q), 1.4826 * np.median(np.abs(q - np.median(q)))
    yy, xx = np.mgrid[0:ny, 0:nx]
    at = (np.clip(yy / 128 - 0.5, 0, sky.shape[0] - 1), np.clip(xx / 128 - 0.5, 0, sky.shape[1] - 1))
    sd = float(np.median(noise))
    out = (im - map_coordinates(sky, at, order=1, output=np.float32)) / sd
    mjd = float(top["MJD-OBS"]) + float(top["EXPTIME"]) / 2 / 86400
    return out, sd, WCS(head), dict(mjd=mjd, exptime=float(top["EXPTIME"]), gain=float(head.get("GAINA", 4.0)), sky=float(np.median(sky)), fwhm=float(head.get("FWHM", np.nan)), saturate=(float(head.get("SATURATE", 4e4)) - np.median(sky)) / sd)


def _measure(f):
    try:
        im, sd, w, info = load(f)
    except Exception as e:
        return f.name, None, str(e)
    g, rows = reference(), []
    ra, dec = geometry.deproject(places(g, info["mjd"]), RA, DEC)
    x, y = w.world_to_pixel_values(ra, dec)
    ok = (x > 40) & (x < im.shape[1] - 40) & (y > 40) & (y < im.shape[0] - 40)
    # the seeing first, from the brighter stars; then every star in a window of that size
    first = [centroid(im, x[k], y[k], 2.0) for k in np.flatnonzero(ok & (g.phot_g_mean_mag < 19.5).to_numpy())]
    first = [c for c in first if c is not None and c[3] > 60 and c[8] < 0.6 * info["saturate"]]
    if len(first) < 6:
        return f.name, None, f"{len(first)} stars"
    m = np.median([(c[5] + c[6]) / 2 for c in first])  # second moment in a Gaussian window of 2 pixels
    sigma = float(np.sqrt(1 / max(1 / m - 1 / 4.0, 1e-3)))
    for k in np.flatnonzero(ok):
        c = centroid(im, x[k], y[k], sigma)
        if c is not None and c[8] < 0.6 * info["saturate"] and c[3] > 12:
            rows.append((k, *c))
    px, py = w.world_to_pixel_values(*(v[0] for v in geometry.deproject(track(info["mjd"])[None], RA, DEC)))
    c = centroid(im, float(px), float(py), sigma) if 60 < px < im.shape[1] - 60 and 60 < py < im.shape[0] - 60 else None
    if c is not None:
        rows.append((-1, *c))
    t = pd.DataFrame(rows, columns=["star", "x", "y", "flux", "sn", "err", "xx", "yy", "xy", "peak"])
    s = geometry.project(*w.pixel_to_world_values(t.x, t.y), RA, DEC)
    t["xi"], t["eta"], t["file"] = s[:, 0], s[:, 1], f.name
    t["err"] *= SCALE
    tanz, q = refraction.zenith(RA, DEC, info["mjd"], *SITE)
    info |= dict(file=f.name, sigma=sigma * SCALE, noise=sd, tanz=float(tanz), q=float(q), zero=float(np.median((t.flux * sd / info["exptime"] / 10 ** (-0.4 * (g.phot_g_mean_mag.to_numpy()[t.star] - 20)))[t.star >= 0])), stars=int((t.star >= 0).sum()))
    return f.name, t, info


def measure():
    files = sorted(DATA.glob(FILES))
    with Pool(WORKERS) as p:
        R = p.map(_measure, files, chunksize=2)
    good = [r for r in R if r[1] is not None]
    for n, _, why in (r for r in R if r[1] is None):
        print(n, why)
    pd.concat([r[1] for r in good], ignore_index=True).to_parquet(DATA / "measured.parquet")
    x = pd.DataFrame([r[2] for r in good]).sort_values("mjd").reset_index(drop=True)
    x.to_parquet(DATA / "exposures.parquet")
    print(f"{len(good)} of {len(files)} exposures; {x.stars.median():.0f} Gaia stars in each; seeing {2.355 * x.sigma.median():.2f} arcsec (median); {(x.mjd.max() - x.mjd.min()) / 365.25:.1f} yr")


def refracted(g):
    """How strongly each star is refracted in g against an average one (mas at tan z = 1), from its color: the relation of the stars of field E1."""
    c = pd.read_parquet(GAIA / "decam_chromatic.parquet")
    c = c[(c.kind == "star") & (c.k_g_err < 6) & c.bp_rp.between(0.4, 3.4)]
    f = np.polyfit(c.bp_rp, c.k_g, 4)
    return np.polyval(f, np.clip(np.nan_to_num(g.bp_rp.to_numpy(float), nan=1.6), 0.5, 3.2))


def affine(p, u, w):
    B = np.c_[np.ones(len(p)), p]
    c = np.linalg.lstsq(B * w[:, None], u * w[:, None], rcond=None)[0]
    return c, u - B @ c


def tie():
    """Each exposure registered in three ways. A registration is what has to be added to a position measured with the header of the image."""
    t, x, g = pd.read_parquet(DATA / "measured.parquet"), pd.read_parquet(DATA / "exposures.parquet").set_index("file"), reference()
    k, early, jobs = refracted(g), places(g, 51544.5 + 365.25 * (FIRST - 2000)), []
    own = refracted(catalog().loc[[TARGET, QUASAR]])
    for f, e in x.iterrows():
        q = t[(t.file == f) & (t.star >= 0)]
        s, p, err = q.star.to_numpy(), q[["xi", "eta"]].to_numpy(), np.hypot(q.err.to_numpy(), FLOOR / 1e3)
        air = refraction.shift(k[s], e.tanz, e.q)
        u = places(g, e.mjd)[s] - p - air
        ok = np.ones(len(s), bool)
        for _ in range(4):
            c, r = affine(p[ok], u[ok], 1 / err[ok])
            r = u - np.c_[np.ones(len(p)), p] @ c
            ok = np.hypot(*(r / np.hypot(err, 0.012)[:, None]).T) < GOOD
        jobs.append(dict(file=f, mjd=e.mjd, s=s[ok], p=p[ok], u=u[ok], err=err[ok], rest=(early[s] - p - air)[ok], air=refraction.shift(own, e.tanz, e.q)))
    # the distortion, the noise and the usual size of the plate terms, from all exposures together
    cov = lambda j: (j["err"] ** 2)[:, None, None] * np.eye(2)
    start = Hyper(amp=(0.008, 0.008), scale=(200.0, 200.0), jitter=(0.004, 0.004), amp_spread=0.4, plate_sd=(float("inf"), 0.02), p_out=0.01, sig_out=0.1)
    h = fit_hyper([(j["p"], j["u"], cov(j)) for j in jobs], start, free=("amp", "scale", "jitter", "amp_spread", "err_scale"), workers=WORKERS)
    h = h.hyper
    print(h)
    out, x0 = [], np.linspace(-WIDTH / 2, WIDTH / 2, NODES)
    grid = np.stack(np.meshgrid(x0, x0), -1).reshape(-1, 2)
    for j in jobs:
        T = Tie(j["p"], j["u"], cov(j), h)
        a, _ = affine(j["p"], j["u"], 1 / j["err"])
        b, _ = affine(j["p"], j["rest"], 1 / j["err"])
        at = track(j["mjd"])[None]
        m, C = T.predict(at)
        loo = T.leave_one_out()[0]
        res = j["u"] - np.c_[np.ones(len(j["p"])), j["p"]] @ a
        bright = j["err"] < 0.009
        ours = {name: T.predict(grid + c)[0].reshape(NODES, NODES, 2) for name, c in centers().items()}
        out.append(dict(file=j["file"], mjd=j["mjd"], affine=a, rest=b, ours=ours, here=m[0], cov=C[0], air=j["air"], stars=len(j["p"]), left=(1e3 * np.sqrt(np.mean(res[bright] ** 2)), 1e3 * np.sqrt(np.mean(loo[bright] ** 2)))))
    # the target's own positions, with our registration: its motion and parallax against DR4
    q = t[t.star == -1].set_index("file")
    rows = [(o, q.loc[o["file"]]) for o in out if o["file"] in q.index and q.loc[o["file"]].sn > 5]
    y = np.array([r[["xi", "eta"]].to_numpy(float) + o["here"] + o["air"][0] for o, r in rows])
    V = np.array([o["cov"] + np.eye(2) * np.hypot(r.err * h.err_scale, FLOOR / 1e3) ** 2 for o, r in rows])
    A = geometry.motion_design(np.full(len(y), RA), np.full(len(y), DEC), np.array([o["mjd"] for o, _ in rows]), EPOCH) / 1e3
    k = np.ones(len(y), bool)
    for _ in range(4):
        W = np.linalg.inv(V[k])
        P = np.linalg.inv(np.einsum("nai,nab,nbj->ij", A[k], W, A[k]))
        par = P @ np.einsum("nai,nab,nb->i", A[k], W, y[k])
        z = np.einsum("na,nab,nb->n", y - A @ par, np.linalg.inv(V), y - A @ par)
        k = z < 16
    fit = dict(parallax=par[2], motion=par[3:], errors=np.sqrt(np.diag(P))[2:], used=int(k.sum()), chi2=float(z[k].sum() / (2 * k.sum() - 5)))
    print(f"{len(out)} exposures, {np.median([o['stars'] for o in out]):.0f} stars in each; left over for bright stars: affine {np.median([o['left'][0] for o in out]):.1f} mas, ours {np.median([o['left'][1] for o in out]):.1f} mas (each star predicted from the others)")
    print(f"target in {k.sum()} exposures: parallax {par[2]:.1f} ± {fit['errors'][0]:.1f} mas, motion {par[3]:+.1f} ± {fit['errors'][1]:.1f}, {par[4]:+.1f} ± {fit['errors'][2]:.1f} mas/yr; DR4: {TRUTH[2]:.1f}, {TRUTH[3]:+.1f}, {TRUTH[4]:+.1f}; chi2/dof {fit['chi2']:.2f}")
    pickle.dump(dict(ties=out, hyper=h, fit=fit, par=par), open(DATA / "ties.pkl", "wb"))


def clean(im):
    """The image without cosmic rays: pixels far above their surroundings and much sharper than a star are given up, with their neighbors."""
    q = np.nan_to_num(im, nan=0.0)
    m = median_filter(q, 5)
    bad = ~np.isfinite(im) | ((q > 6) & (q > 3 * np.maximum(m, 0) + 4))
    return q, binary_dilation(bad, iterations=1)


WAYS = "rest", "affine", "ours"


def _follow(a):
    """One exposure in a frame that moves with the star."""
    return _resample(a, follow=True)[0]["star", "moving"]


def _resample(a, follow=False):
    """One exposure on the grids of the stacks, in units of flux, for each registration."""
    o, e, par = a
    im, sd, w, _ = load(DATA / o["file"])
    im, bad = clean(im)
    im = spline_filter(im, order=3, output=np.float32)
    n = int(WIDTH / SCALE)
    x = (np.arange(n) - (n - 1) / 2) * SCALE
    G = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2)
    unit = sd / e.exptime / e.zero  # noise of a pixel in units of a star of G = 20
    out = {}

    def place(name, how, c, air, move=0):
        s = G + c + move
        if how == "ours":
            q = (G + move + WIDTH / 2) / WIDTH * (NODES - 1)
            d = np.stack([map_coordinates(o["ours"][name][..., k], [q[:, 1], q[:, 0]], order=3, mode="nearest") for k in (0, 1)], -1) + air
        else:
            d = np.c_[np.ones(len(s)), s] @ o[how]
        px, py = w.world_to_pixel_values(*geometry.deproject(s - d, RA, DEC))
        v = map_coordinates(im, [py, px], order=3, mode="constant", cval=0.0, prefilter=False)
        k = map_coordinates(bad.astype(np.float32), [py, px], order=1, mode="constant", cval=1.0) > 0.01
        return np.where(k, 0, v * unit).astype(np.float32).reshape(n, n), (~k).reshape(n, n)

    if follow:
        out["star", "moving"] = place("star", "ours", np.zeros(2), o["air"][0], track(o["mjd"], par) - track(MIDDLE, par))
    else:
        for name, c in centers().items():
            for how in WAYS:
                out[name, how] = place(name, how, c, 0.0)
    return out, 1 / (unit * e.sigma) ** 2


MIDDLE = 51544.5 + 365.25 * (2019.6 - 2000)  # when the stack that follows the star shows it


class Moving:
    """A moving point source in all images at once, after Lang et al. (2009), with the exposures registered in our way.

    Each exposure enters through its matched filter around the star. The signal-to-noise ratio of the sum along a trial path is ``snr``; the
    logarithm of the likelihood, with the best flux for that path, is half of its square."""

    HALF = 40  # pixels

    def __init__(self, R, ties, each, how="ours"):
        n = R[0][0]["star", how][0].shape[0]
        cut = slice((n - 1) // 2 - self.HALF, (n - 1) // 2 + self.HALF + 1)
        self.off = ((n - 1) // 2 - (n - 1) / 2) * SCALE
        self.N, d = [], []
        for (r, w), s in zip(R, each, strict=True):
            f = gaussian_filter(r["star", how][0], s)
            m, e = _spread(f)
            # the filtered image over its noise, times the depth of the exposure: what adds up to the numerator of the ratio
            self.N.append(spline_filter((f[cut, cut] - m) / e * np.sqrt(w), order=3))
            d.append(w)
        self.d = np.array(d)
        self.A = geometry.motion_design(np.full(len(ties), RA), np.full(len(ties), DEC), np.array([o["mjd"] for o in ties]), EPOCH) / 1e3
        # where the air puts a star of this color, against one of average color; the usual ways of registering do not ask
        self.air = np.array([o["air"][0] for o in ties]) if how == "ours" else np.zeros((len(ties), 2))

    def snr(self, par):
        """par (..., 5): position, parallax and motion in mas and mas/yr, as TRUTH."""
        par = np.asarray(par, float)
        q = (np.einsum("nai,...i->n...a", self.A, par) - self.off) / SCALE + self.HALF
        w = self.air / SCALE
        s = sum(map_coordinates(a, [(q[k][..., 1] - w[k, 1]).ravel(), (q[k][..., 0] - w[k, 0]).ravel()], order=3, mode="constant", prefilter=False).reshape(par.shape[:-1]) for k, a in enumerate(self.N))
        return s / np.sqrt(self.d.sum())

    def fit(self, start):
        """Path of largest likelihood and its covariance, without a prior on anything."""
        h = np.array([30, 30, 30, 8, 8.0])
        r = minimize(lambda v: -0.5 * self.snr(np.asarray(start) + v * h) ** 2, np.zeros(5), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=4000, maxfev=4000, adaptive=True))
        best = np.asarray(start) + r.x * h
        H, step = np.zeros((5, 5)), 0.4 * h
        L = lambda v: 0.5 * float(self.snr(best + v)) ** 2
        for i in range(5):
            for j in range(i, 5):
                a, b = np.eye(5)[i] * step, np.eye(5)[j] * step
                H[i, j] = H[j, i] = -(L(a + b) - L(a - b) - L(b - a) + L(-a - b)) / (4 * step[i] * step[j])
        return best, np.linalg.inv(H)


def _coadd(R, key, use=None, widen=None):
    """Weighted mean of the exposures, each made as blurred as asked for (sigma in pixels)."""
    a, b = 0, 0
    for i, (r, w) in enumerate(R):
        if use is None or use[i]:
            v, k = r[key]
            if widen is not None and widen[i] > 0.05:
                v, k = gaussian_filter(v, widen[i]), gaussian_filter(k.astype(np.float32), widen[i])
            a, b = a + w * v, b + w * k
    return a / np.maximum(b, 1e-9)


def _spread(r):
    """Center and scatter of the pixels without objects."""
    r = r[np.isfinite(r)].ravel()
    for _ in range(6):
        m = np.median(r)
        r = r[np.abs(r - m) < 2.5 * 1.4826 * np.median(np.abs(r - m))]
    return float(np.median(r)), float(np.std(r) * 1.12)  # 1.12: what clipping at 2.5 takes from the scatter


def _significance(v, sigma):
    """Signal-to-noise ratio of a point source at every pixel."""
    f = gaussian_filter(v, sigma)
    m, s = _spread(f)
    return (f - m) / s


def _center(v, i, j, sigma):
    """Centroid of the object at pixel (i, j), in pixels from there, and its flux, with a Gaussian window."""
    b = 9
    y, x = np.mgrid[-b : b + 1, -b : b + 1].astype(float)
    q, s, c = v[i - b : i + b + 1, j - b : j + b + 1], 2.0 * sigma**2, np.zeros(2)
    for _ in range(40):
        w = np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * s)) * q
        step = np.array([(w * (x - c[0])).sum(), (w * (y - c[1])).sum()]) / w.sum()
        c += 1.5 * step
        if np.hypot(*step) < 1e-4:
            break
    return c


def pictures(S, H, path, search, good, single, middle):
    """What the figure shows: the middle of each stack, in tenths of the noise of its pixels after a slight blur, first row in the south and first column in the west."""
    n = S["star_ours"].shape[0]
    k = int(round(SHOWN / SCALE))
    cut = slice((n - 1) // 2 - k, (n - 1) // 2 + k + 1)

    def small(v):
        m, s = _spread(gaussian_filter(v, 1.0))
        return np.round(10 * (gaussian_filter(v, 1.0)[cut, cut] - m) / s).clip(-999, 9999).astype(int).tolist()

    ij = np.unravel_index(np.argmax(search["snr"]), search["snr"].shape)
    return dict(half=(k + 0.5) * SCALE, star={v: small(S[f"star_{v}"]) for v in ("single", "ours", "moving")}, quasar={v: small(H[f"quasar_{v}"][1] - H[f"quasar_{v}"][0]) for v in WAYS}, path=path[[0, -1]], single=single, middle=middle,
                search=dict(trial=search["trial"], snr=np.round(search["snr"], 1), best=[search["trial"][ij[1]], search["trial"][ij[0]]]), still={v: good[[f"dx_{v}", f"dy_{v}"]].round(1).to_numpy() for v in WAYS})


def _size(v, i, j, sigma):
    """Width of the object at pixel (i, j), as the sigma of a Gaussian with the same second moment within a Gaussian window of width sigma."""
    b = 9
    y, x = np.mgrid[-b : b + 1, -b : b + 1]
    q, c = v[i - b : i + b + 1, j - b : j + b + 1], _center(v, i, j, sigma)
    r2 = (x - c[0]) ** 2 + (y - c[1]) ** 2
    w = np.exp(-r2 / (2 * sigma**2)) * q
    m = (w * r2).sum() / w.sum() / 2
    return float(np.sqrt(max(m, 0) * sigma**2 / max(sigma**2 - m, 1e-3)))


def _flux(v, i, j, sigma):
    b = 9
    y, x = np.mgrid[-b : b + 1, -b : b + 1]
    return float((v[i - b : i + b + 1, j - b : j + b + 1] * np.exp(-(x**2 + y**2) / (4 * sigma**2))).sum())


def stack():
    D, x = pickle.load(open(DATA / "ties.pkl", "rb")), pd.read_parquet(DATA / "exposures.parquet").set_index("file")
    ties, par, C = D["ties"], D["par"], centers()  # the stack follows the motion that these images give, not that of Gaia
    mjd = np.array([o["mjd"] for o in ties])
    with Pool(WORKERS) as p:
        R = p.map(_resample, [(o, x.loc[o["file"]], par) for o in ties], chunksize=1)
        blur, by_way = x.loc[[o["file"] for o in ties]].sigma.to_numpy() / SCALE, {}
        for how in WAYS:
            moving = Moving(R, ties, blur, how)
            v, P = moving.fit(par)
            by_way[how] = dict(motion=v[3:], errors=np.sqrt(np.diag(P))[3:], snr=float(moving.snr(v)))
        par = v
        moved = p.map(_follow, [(o, x.loc[o["file"]], par) for o in ties], chunksize=1)
    for (r, _), v in zip(R, moved, strict=True):
        r["star", "moving"] = v
    # every trial motion, without a parallax, starting from anywhere near the place of the star
    trial = np.linspace(-520, 520, 105)
    near = np.stack(np.meshgrid(np.arange(-700, 701, 140), np.arange(-700, 701, 140)), -1).reshape(-1, 2)
    grid = np.zeros((len(trial), len(trial), len(near), 5))
    grid[..., :2], grid[..., 3], grid[..., 4] = near, trial[None, :, None], trial[:, None, None]
    search = moving.snr(grid).max(-1)
    i, j = np.unravel_index(np.argmax(search), search.shape)
    along = np.array([track(m, par) for m in np.linspace(mjd.min(), mjd.max(), 60)]) * 1e3
    still_there = np.zeros((len(along), 25, 5))
    still_there[..., :2] = along[:, None] + np.stack(np.meshgrid(np.arange(-300, 301, 150), np.arange(-300, 301, 150)), -1).reshape(-1, 2)
    images = dict(ways=by_way, parallax=par[2], motion=par[3:], errors=np.sqrt(np.diag(P))[2:], snr=float(moving.snr(par)), start=float(moving.snr(still_there).max()), found=[float(trial[j]), float(trial[i])], trials=int(len(trial) ** 2),
                  off=float(np.sqrt((par[3:] - TRUTH[3:]) @ np.linalg.inv(P[3:, 3:]) @ (par[3:] - TRUTH[3:]))))
    print(f"all images at once: parallax {par[2]:.1f} ± {images['errors'][0]:.1f} mas, motion {par[3]:+.1f} ± {images['errors'][1]:.1f}, {par[4]:+.1f} ± {images['errors'][2]:.1f} mas/yr; signal-to-noise ratio {images['snr']:.1f}, without motion {images['start']:.1f}")
    print("the same with each registration: " + "; ".join(f"{k} {v['motion'][0]:+.1f} {v['motion'][1]:+.1f} (S/N {v['snr']:.1f})" for k, v in by_way.items()))
    weight = np.array([r[1] for r in R])
    date, each = 2000 + (mjd - 51544.5) / 365.25, x.loc[[o["file"] for o in ties]].sigma.to_numpy() / SCALE
    sigma = float(np.sqrt(np.average(each**2, weights=weight)))
    n = R[0][0]["star", "ours"][0].shape[0]
    at = lambda s: tuple(np.round(np.asarray(s)[::-1] / SCALE + (n - 1) / 2).astype(int))
    S = {f"{name}_{how}": _coadd(R, (name, how)) for name, how in R[0][0]}
    one = int(np.argmin(abs(mjd - MIDDLE) + 400 * abs(np.log(weight / np.median(weight)))))  # an exposure of usual quality from the middle
    S["star_single"] = R[one][0]["star", "ours"][0]
    Z = {k: _significance(v, sigma if k != "star_single" else each[one]) for k, v in S.items()}
    peak = lambda z, s, box: float(z[at(s)[0] - box : at(s)[0] + box + 1, at(s)[1] - box : at(s)[1] + box + 1].max())
    path = np.array([track(m) for m in np.linspace(mjd.min(), mjd.max(), 60)])
    star = dict(single=peak(Z["star_single"], track(mjd[one]), 2), moving=peak(Z["star_moving"], track(MIDDLE, par), 2), **{k: max(peak(Z[f"star_{k}"], s, 1) for s in path) for k in WAYS})
    # objects that do not move: galaxies, which are not in Gaia and wider than its stars, and the quasar
    g = catalog().reset_index()
    g = g[~(g.classprob_dsc_combmod_quasar > 0.9)]
    late, early = date > LATE, date < EARLY
    wide = np.quantile(each, 0.85)
    use, widen = each <= wide, np.sqrt(np.maximum(wide**2 - each**2, 0))
    still, points, H = [], [], {}
    for name, c in C.items():
        for how in WAYS:
            H[f"{name}_{how}"] = _coadd(R, (name, how), use & early, widen), _coadd(R, (name, how), use & late, widen)
        z, b = Z[f"{name}_ours"], 14
        yy, xx = np.nonzero((z == maximum_filter(z, 13)) & (z > 25))
        stars, flat = places(g, MIDDLE) - c, S[f"{name}_ours"] - _spread(S[f"{name}_ours"])[0]
        for s, mag in zip(stars, g.phot_g_mean_mag, strict=True):
            i, j = at(s)
            if b < i < n - b and b < j < n - b and 17 < mag < 20.5 and np.sort(np.hypot(*(stars - s).T))[1] > 6:
                points.append(_size(flat, i, j, sigma))
        for i, j in zip(yy, xx, strict=True):
            s = (np.array([j, i]) - (n - 1) / 2) * SCALE
            if b < i < n - b and b < j < n - b and np.hypot(*(stars - s).T).min() > 5 and (name != "star" or np.hypot(*(s - path).T).min() > 5):
                row = dict(field=name, x=s[0], y=s[1], signal=float(z[i, j]), size=_size(flat, i, j, sigma))
                for how in WAYS:
                    row[f"gain_{how}"] = float(Z[f"{name}_{how}"][i - 1 : i + 2, j - 1 : j + 2].max() / z[i, j])
                    a, d = H[f"{name}_{how}"]
                    a, d = a - _spread(a)[0], d - _spread(d)[0]
                    row[f"dx_{how}"], row[f"dy_{how}"] = (_center(d, i, j, wide) - _center(a, i, j, wide)) * SCALE * 1e3
                    row[f"ratio_{how}"] = _flux(d, i, j, wide) / _flux(a, i, j, wide)
                still.append(row)
    still = pd.DataFrame(still)
    still["size"] /= np.median(points)
    still.to_parquet(DATA / "still.parquet", index=False)
    is_quasar = (still.field == "quasar") & (np.hypot(still.x, still.y) < 0.7)
    print(f"{len(points)} stars with a width of {np.median(points):.2f} pixels and a scatter of {np.std(points) / np.median(points):.3f} of it; {len(still)} other objects, {(still['size'] > WIDER).sum()} of them wider")
    still = still[(still["size"] > WIDER) | is_quasar]
    years = float(date[use & late].mean() - date[use & early].mean())
    # the quasar in the difference: the largest residual within its image, against its own peak and against the noise
    i, j = at((0, 0))
    rest = {}
    for how in WAYS:
        a, d = H[f"quasar_{how}"]
        q = d - a
        m, s = _spread(q)
        cut = q[i - 6 : i + 7, j - 6 : j + 7] - m
        top = a[i - 1 : i + 2, j - 1 : j + 2].max() - _spread(a)[0]
        rest[how] = dict(up=float(cut.max() / top), down=float(-cut.min() / top), up_noise=float(cut.max() / s), down_noise=float(-cut.min() / s))
    quasar = still[is_quasar].iloc[0]
    good = still[(still.signal > 60) & (np.hypot(still.dx_ours, still.dy_ours) < 300)]
    others = good[good.index != quasar.name].ratio_ours
    mean = lambda v: dict(mean=float(np.average(v, weights=np.minimum(good.signal, 300) ** 2)), se=float(1.2533 * 1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(len(v))), median=float(np.median(v)))
    out = dict(exposures=len(R), first=float(date.min()), last=float(date.max()), seeing=float(2.3548 * sigma * SCALE), star=star, path=float(np.hypot(*(path[-1] - path[0]))),
               still=len(still), faintest=float(still.signal.min()), relative={k: dict(median=float(still[f"gain_{k}"].median()), se=float(1.2533 * still[f"gain_{k}"].std() / np.sqrt(len(still)))) for k in ("rest", "affine")},
               halves=dict(until=EARLY, since=LATE, early=int((use & early).sum()), late=int((use & late).sum()), years=years, objects=len(good), shift={k: dict(ra=mean(good[f"dx_{k}"]), dec=mean(good[f"dy_{k}"])) for k in WAYS}), quasar=rest,
               brighter=dict(quasar=float(quasar.ratio_ours), others=float(others.median()), scatter=float(1.4826 * np.median(np.abs(others - others.median()))), signal=float(quasar.signal), G=float(catalog().loc[QUASAR].phot_g_mean_mag)),
               single=dict(date=float(date[one]), exptime=float(x.loc[ties[one]["file"]].exptime)), exptime=dict(min=float(x.exptime.min()), median=float(x.exptime.median()), max=float(x.exptime.max()), sum=float(x.exptime.sum())), fit=D["fit"], images=images, truth=dict(parallax=TRUTH[2], motion=TRUTH[3:], G=float(_t.phot_g_mean_mag)),
               stars=float(np.median([o["stars"] for o in ties])), left=np.median([o["left"] for o in ties], axis=0), hyper=dict(amp=D["hyper"].amp, scale=D["hyper"].scale))
    print(f"{out['exposures']} exposures, {out['first']:.1f} to {out['last']:.1f}, in which the star moves {out['path']:.1f} arcsec; signal-to-noise ratio of the star: " + ", ".join(f"{k} {v:.1f}" for k, v in star.items()))
    print(f"{len(still)} objects at rest: signal against that with our registration: " + ", ".join(f"{k} {v['median']:.4f} ± {v['se']:.4f}" for k, v in out["relative"].items()))
    print(f"{len(good)} of them, {out['halves']['late']} late minus {out['halves']['early']} early exposures, {years:.1f} yr apart, mas: " + "; ".join(f"{k} {v['ra']['median']:+.0f} ± {v['ra']['se']:.0f}, {v['dec']['median']:+.0f} ± {v['dec']['se']:.0f}" for k, v in out["halves"]["shift"].items()))
    print("quasar in the difference, percent of its peak: " + "; ".join(f"{k} {100 * v['up']:+.1f} {-100 * v['down']:+.1f} ({v['up_noise']:.0f} and {v['down_noise']:.0f} times the noise)" for k, v in rest.items()))
    print("flux after over before: quasar {quasar:.3f}, the other objects {others:.3f} with a scatter of {scatter:.3f}".format(**out["brighter"]))
    np.savez_compressed(DATA / "stacks.npz", **S, **{f"early_{k}": v[0] for k, v in H.items()}, **{f"late_{k}": v[1] for k, v in H.items()})
    record.save("zoom/images", pictures(S, H, path, dict(trial=trial, snr=search), good, track(mjd[one]), track(MIDDLE, par)), [DATA / "measured.parquet", DATA / "exposures.parquet", GAIA / "zoom_sources.parquet"], dict(scale=SCALE, half=SHOWN))
    record.save("zoom/stacks", out, [DATA / "measured.parquet", DATA / "exposures.parquet", GAIA / "zoom_sources.parquet"], dict(width=WIDTH, scale=SCALE, first=FIRST, early=EARLY, late=LATE))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        dict(measure=measure, tie=tie, stack=stack)[step]()
