#!/usr/bin/env python
"""Check the SDSS Stripe 82 data sets matched to Gaia DR4, and collect the numbers a paper would quote.

    .venv/bin/python experiments/sdss/check.py        # prints a report and writes data/sdss/facts.json

Is the format right? Do the pixel positions agree with Gaia as well as they should? Are the hour angle, parallactic angle
and zenith distance right? Are fast stars matched as often as others? What changed from the version made with Gaia DR3?
Do the fast white dwarfs follow their Gaia tracks?

For every frame, a least-squares affine map from (x, y) to the Gaia tangent plane, with the stars moved to the date of the
frame. The residuals are then looked at against CCD column, colour, magnitude and the quoted errors. All residuals are
Gaia minus frame, in mas; "along" is along the scan (xi, east, y) and "across" is across it (eta, north, x).

Names in facts.json hold letters and underscores only, so that they can become LaTeX macros, and say their unit.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers
from scipy.spatial import cKDTree

DATA = Path(__file__).resolve().parents[2] / "data" / "sdss"
GAIA = DATA.parent / "gaia" / "sdss_sources.parquet"
OLD = DATA.parent / "stripe82"  # the version made with Gaia DR3
DETECTION_COLUMNS = (
    "exposure star x y sx sy rho ra dec mag mag_err color "
    "mag_u mag_err_u mag_g mag_err_g mag_i mag_err_i mag_z mag_err_z"
).split()
EXPOSURE_COLUMNS = "exposure field mjd band exptime ra0 dec0 ha parang tanz".split()

PIXEL = 0.396  # arcsec, only used to turn quoted pixel errors into arcsec
ROWS, COLS = 1489, 2048
ROWS_PER_FIELD = 1361  # the next frame of a run starts this many rows later
SMALL = 0.02  # px (8 mas): what counts as a small quoted error; about r < 19.3
BINS = 32  # of 64 columns each, for the static distortion
FAST = 100  # mas/yr
APO = EarthLocation(lon=-105.8203 * u.deg, lat=32.7803 * u.deg, height=2788 * u.m)
AIR = {"pressure": 720 * u.hPa, "temperature": 5 * u.deg_C, "relative_humidity": 0.3, "obswl": 0.62 * u.um}
PERCENTILES = {0: "min", 5: "fifth_percentile", 50: "median", 95: "ninety_fifth_percentile", 100: "max"}

facts: dict = {}


def fact(name: str, value) -> None:
    """Keep a number for facts.json; six significant digits are enough for any of them."""
    whole = isinstance(value, (int, np.integer))
    facts[name] = value if isinstance(value, str) else int(value) if whole else float(f"{value:.6g}")


def fact_range(name: str, values, q=(0, 5, 50, 95, 100)) -> None:
    counts = np.issubdtype(np.asarray(values).dtype, np.integer)
    for p, v in zip(q, np.percentile(values, q), strict=True):
        fact(f"{name}_{PERCENTILES[p]}", int(v) if counts and v == int(v) else v)


def mas(*values) -> str:
    return " ".join(f"{1e3 * v:.1f}" for v in np.ravel(values))


def spread(values, q=(5, 50, 95)) -> str:
    return "/".join(mas(v) for v in np.percentile(values, q))


def robust(x) -> float:
    return 1.4826 * np.median(np.abs(x - np.median(x)))


# ---------------------------------------------------------------- the pieces


def passes(g: pd.DataFrame) -> pd.Series:
    """The cuts on Gaia sources."""
    return g.pmra.notna() & (g.ruwe < 1.4) & (g.phot_g_mean_mag < 21)


def load(prefix: str) -> SimpleNamespace:
    s = SimpleNamespace()
    s.d, s.e, s.r = (pd.read_parquet(DATA / f"{prefix}{n}.parquet") for n in ("detections", "exposures", "reference"))
    return s


def index(s: SimpleNamespace) -> None:
    """The frame of every detection, and what else is looked up all the time."""
    s.frame = s.d.exposure.map(pd.Series(np.arange(len(s.e)), index=s.e.exposure)).to_numpy()
    s.run, s.seeing = s.e.run.to_numpy()[s.frame], s.e.seeing.to_numpy()[s.frame]
    s.small = ((s.d.sx < SMALL) & (s.d.sy < SMALL)).to_numpy()
    s.cell = (s.e.ccd.to_numpy()[s.frame] - 1) * BINS + np.minimum((s.d.x // (COLS / BINS)).astype(int), BINS - 1)


def check_format(s: SimpleNamespace, source: pd.DataFrame) -> None:
    d, e, r = s.d, s.e, s.r
    assert list(d.columns) == DETECTION_COLUMNS, "detections columns"
    assert list(e.columns[:10]) == EXPOSURE_COLUMNS, "exposures columns"
    assert list(r.columns) == list(source.columns), "reference columns"
    assert e.exposure.is_unique and r.source_id.is_unique, "ids are not unique"
    assert set(d.exposure) == set(e.exposure) and set(d.star) == set(r.source_id), "tables do not refer to each other"
    assert not d.duplicated(["exposure", "star"]).any(), "a star appears twice in one frame"
    assert np.isfinite(d[DETECTION_COLUMNS[2:11]].to_numpy(float)).all(), "missing values"
    assert np.isfinite(e[["mjd", *EXPOSURE_COLUMNS[4:]]].to_numpy(float)).all(), "missing values"
    assert (d.sx > 0).all() and (d.sy > 0).all(), "bad centroid errors"
    assert d.x.between(0, COLS).all() and d.y.between(0, ROWS).all(), "pixels outside the frame"
    assert passes(r).all() and (r.ref_epoch == 2017.5).all(), "Gaia cuts"
    assert r.loc[:, "ra":"pmra_pmdec_corr"].notna().all().all(), "missing Gaia astrometry"
    same = source[source.source_id.isin(r.source_id)].sort_values("source_id").reset_index(drop=True)
    assert r.equals(same), "the reference is not as in the source file"
    assert (e.exposure.map(d.exposure.value_counts()) == e.n_stars).all() and (e.n_stars >= 10).all(), "n_stars"


def tangent_plane(ra, dec, ra0, dec0) -> np.ndarray:
    """Gnomonic projection: xi east, eta north, arcsec."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.degrees(np.c_[xi, eta]) * 3600


def parallax_factors(earth: np.ndarray, ra, dec) -> tuple[np.ndarray, np.ndarray]:
    """Shift to the east and north for a parallax of 1, from the Earth's barycentric position in au."""
    ra, dec = np.radians(ra), np.radians(dec)
    east = earth[0] * np.sin(ra) - earth[1] * np.cos(ra)
    return east, (earth[0] * np.cos(ra) + earth[1] * np.sin(ra)) * np.sin(dec) - earth[2] * np.cos(dec)


def add_gaia(s: SimpleNamespace) -> None:
    """Every detected star at the date of its frame: tangent-plane position and 1-sigma error, and the two shifts that
    were applied to the position at Gaia's reference epoch (all arcsec)."""
    s.g = g = s.r.set_index("source_id").loc[s.d.star].reset_index()
    t = Time(s.e.mjd.to_numpy(), format="mjd", scale="utc")
    s.epoch, s.earth = t.tcb.jyear, get_body_barycentric("earth", t).xyz.to_value("au")
    years = s.epoch[s.frame] - g.ref_epoch.to_numpy()
    p_ra, p_dec = parallax_factors(s.earth[:, s.frame], g.ra.to_numpy(), g.dec.to_numpy())
    motion, annual, error = [], [], []
    for x, pm, p in (("ra", "pmra", p_ra), ("dec", "pmdec", p_dec)):
        motion.append(g[pm] * years / 1e3)
        annual.append(g.parallax * p / 1e3)
        s0, s1, s2 = g[f"{x}_error"], g[f"{pm}_error"] * years, g.parallax_error * p
        var = s0**2 + s1**2 + s2**2 + 2 * s0 * s1 * g[f"{x}_{pm}_corr"]
        var += 2 * s0 * s2 * g[f"{x}_parallax_corr"] + 2 * s1 * s2 * g[f"parallax_{pm}_corr"]
        error.append(np.sqrt(var) / 1e3)
    s.motion, s.annual, s.gaia_error = (np.column_stack(v) for v in (motion, annual, error))
    shift = (s.motion + s.annual) / 3600
    s.gaia_ra = g.ra.to_numpy() + shift[:, 0] / np.cos(np.radians(g.dec.to_numpy()))
    s.gaia_dec = g.dec.to_numpy() + shift[:, 1]
    s.gaia = tangent_plane(s.gaia_ra, s.gaia_dec, s.e.ra0.to_numpy()[s.frame], s.e.dec0.to_numpy()[s.frame])
    s.centroid = PIXEL * np.c_[s.d.sy, s.d.sx]  # xi runs along y, eta along x
    s.sigma = np.sqrt((s.centroid**2 + s.gaia_error**2).mean(axis=1) + 0.03**2)


def affine(s: SimpleNamespace, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted least squares in every frame at once; 5 sigma outliers are clipped. Coefficients, residuals, kept."""
    n = len(s.e)
    h = np.c_[np.ones(len(s.d)), (s.d.x - 1024) / 1024, (s.d.y - 744.5) / 744.5]
    keep = np.ones(len(h), bool)
    for _ in range(6):
        w = keep / s.sigma**2
        a = np.array([[np.bincount(s.frame, w * h[:, i] * h[:, j], n) for j in range(3)] for i in range(3)])
        b = np.array([[np.bincount(s.frame, w * h[:, i] * target[:, k], n) for k in range(2)] for i in range(3)])
        beta = np.linalg.solve(a.transpose(2, 0, 1), b.transpose(2, 0, 1))
        res = target - np.einsum("ni,nik->nk", h, beta[s.frame])
        keep = (np.abs(res) < 5 * s.sigma[:, None]).all(axis=1)
    return beta, res, keep


def frame_rms(s: SimpleNamespace, res: np.ndarray, use: np.ndarray) -> np.ndarray:
    count = np.bincount(s.frame, use, len(s.e))
    total = np.column_stack([np.bincount(s.frame, use * res[:, k] ** 2, len(s.e)) for k in range(2)])
    return np.sqrt(total[count >= 10] / count[count >= 10, None])


def fact_rms(name: str, rms: np.ndarray) -> None:
    """The rms residual of the frames: along the scan, across it, and per coordinate."""
    for part, v in (("along", rms[:, 0]), ("across", rms[:, 1]), ("per_coordinate", np.sqrt((rms**2).mean(axis=1)))):
        fact_range(f"{name}_{part}_mas", 1e3 * v, (5, 50, 95))


def column_means(s: SimpleNamespace, res: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Mean residual in each cell of CCD and column."""
    total = np.column_stack([np.bincount(s.cell, use * res[:, k], 6 * BINS) for k in range(2)])
    return total / np.bincount(s.cell, use, 6 * BINS)[:, None]


def without_line(profile: np.ndarray) -> np.ndarray:
    """Take a straight line in column out of each CCD's profile: that part is absorbed by the affine anyway."""
    line = np.c_[np.ones(BINS), np.arange(BINS) - (BINS - 1) / 2]
    profile = profile.reshape(6, BINS, 2)
    return profile - np.einsum("ij,cjk->cik", line @ np.linalg.pinv(line), profile)


def without_colour(s: SimpleNamespace, values: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Take a mean and a slope with BP-RP out of `values` for every run, fitted to the stars in `use`.

    Refraction in the r band shifts red stars against blue ones by an amount that depends on the hour angle of the run.
    Returns what is left of values[use], and the slopes (one row per run, columns along and across).
    """
    colour = s.g.bp_rp.to_numpy()[use] - 1.4
    run, names = pd.factorize(s.run[use])
    w, n = 1 / s.sigma[use] ** 2, len(names)
    h = np.c_[np.ones(len(colour)), colour]
    a = np.array([[np.bincount(run, w * h[:, i] * h[:, j], n) for j in range(2)] for i in range(2)])
    b = np.array([[np.bincount(run, w * h[:, i] * values[use, k], n) for k in range(2)] for i in range(2)])
    beta = np.linalg.solve(a.transpose(2, 0, 1), b.transpose(2, 0, 1))
    left = values[use] - np.einsum("ni,nik->nk", h, beta[run])
    return left, pd.DataFrame(beta[:, 1], index=names, columns=["along", "across"])


# ---------------------------------------------------------------- the report


def report_counts(s: SimpleNamespace) -> None:
    d, e, r = s.d, s.e, s.r
    nights = np.floor(e.mjd).nunique()  # a night at Apache Point lies within one day of UTC
    print(f"{len(d):,d} detections of {len(r):,d} Gaia DR4 stars in {len(e):,d} frames: "
          f"{e.run.nunique()} runs on {nights} nights, {e.field.nunique()} patches")  # fmt: skip
    check_format(s, s.source)
    assert (d.exposure.map(e.set_index("exposure").field).groupby(d.star).nunique() == 1).all(), "patches share a star"
    print("format: as in docs/design.md, and no star is shared between patches")
    for name, v in (("runs", e.run.nunique()), ("nights", nights), ("frames", len(e)), ("patches", e.field.nunique()),
                    ("stars", len(r)), ("detections", len(d))):  # fmt: skip
        fact(name, v)
    first, last = (Time(t, format="mjd").iso[:10] for t in (e.mjd.min(), e.mjd.max()))
    fact("first_date", first), fact("last_date", last), fact("span_years", np.ptp(e.mjd) / 365.25)
    fact("frame_columns_px", COLS), fact("frame_rows_px", ROWS), fact("pixel_arcsec", PIXEL)
    fact("frame_across_scan_arcmin", COLS * PIXEL / 60), fact("frame_along_scan_arcmin", ROWS * PIXEL / 60)
    fact("exposure_time_s", e.exptime.iloc[0]), fact("band", "r"), fact("gaia_reference_epoch", r.ref_epoch.iloc[0])

    epochs = pd.Series(s.run).groupby(d.star.to_numpy()).nunique()
    patch = e.groupby("field").agg(frames=("run", "size"), runs=("run", "nunique"))
    print("\n                          min    5%   50%   95%   max")
    for name, key, v in (
        ("Gaia stars per frame", "stars_per_frame", np.bincount(s.frame)),
        ("detections per star", "detections_per_star", d.star.value_counts()),
        ("epochs (runs) per star", "runs_per_star", epochs),
        ("frames per patch", "frames_per_patch", patch.frames),
        ("epochs (runs) per patch", "runs_per_patch", patch.runs),
        ("stars per patch", "stars_per_patch", d.star.groupby(e.field.to_numpy()[s.frame]).nunique()),
    ):
        print(f"{name:24s}" + "".join(f"{p:6.0f}" for p in np.percentile(v, [*PERCENTILES])))
        fact_range(key, v), fact(f"{key}_mean", np.mean(v))
    for name, key, v in (("seeing (arcsec)", "seeing_arcsec", e.seeing), ("airmass", "airmass", e.airmass)):
        print(f"{name:24s}" + "".join(f"{p:6.2f}" for p in np.percentile(v, [*PERCENTILES])))
        fact_range(key, v)
    fact("stars_with_fifteen_runs_or_more", (epochs >= 15).sum())
    fact("stars_with_forty_runs_or_more", (epochs >= 40).sum())
    missing = ", ".join(f"{b} {100 * d[f'mag_{b}'].isna().mean():.2f}%" for b in "ugiz")
    print(f"{(epochs >= 40).sum():,d} stars have 40 epochs or more; dates {first} to {last}\n"
          f"g-i missing for {100 * d.color.isna().mean():.1f}% of the detections, BP-RP for {r.bp_rp.isna().sum()} stars; "
          f"no magnitude for {missing} of the detections")  # fmt: skip


def zenith(e: pd.DataFrame, seconds=0.0, **air) -> tuple[np.ndarray, np.ndarray]:
    """Zenith distance (rad) of the frame centres, and the position angle of the zenith (deg), from north through east."""
    t = Time(e.mjd.to_numpy(), format="mjd", scale="utc") + seconds * u.s
    centre = SkyCoord(e.ra0.to_numpy() * u.deg, e.dec0.to_numpy() * u.deg)
    up = SkyCoord(alt=np.full(len(e), 90.0) * u.deg, az=np.zeros(len(e)) * u.deg, frame=AltAz(obstime=t, location=APO))
    low = centre.transform_to(AltAz(obstime=t, location=APO, **air)).zen.rad
    return low, centre.position_angle(up.icrs).wrap_at(180 * u.deg).deg


def airmass(z: np.ndarray) -> np.ndarray:
    """From the zenith distance after refraction, as SDSS computes it (Hardie 1962)."""
    x = 1 / np.cos(z) - 1
    return 1 + x - 0.0018167 * x - 0.002875 * x**2 - 0.0008083 * x**3


def report_dates(s: SimpleNamespace) -> None:
    """SDSS computed the airmass from its own mid-exposure time, so away from the meridian the airmass is a clock."""
    e = s.e[s.e.airmass > 1.35]
    e = e.sample(min(len(e), 600), random_state=1)
    computed = [airmass(zenith(e, dt, **AIR)[0]) for dt in (-60.0, 0.0, 60.0)]
    late = (e.airmass.to_numpy() - computed[1]) / ((computed[2] - computed[0]) / 120)
    fact("clock_difference_from_airmass_s", np.median(late))
    print(f"\ndates: SDSS's tabulated airmass is matched {np.median(late):+.1f} s from our mid-exposure times "
          f"(median of {len(e)} frames; TAI taken for UTC would give about 33 s)")  # fmt: skip


def report_pointing(s: SimpleNamespace) -> None:
    """Hour angle, parallactic angle and zenith distance, against SDSS's own numbers and a second way of computing them."""
    e = s.e
    print("\npointing               min     5%    50%    95%    max")
    for name, key, v in (("hour angle (deg)", "hour_angle_deg", e.ha), ("parallactic angle", "parallactic_angle_deg", e.parang),
                         ("tan z", "tan_zenith_distance", e.tanz)):  # fmt: skip
        print(f"  {name:18s}" + "".join(f"{p:7.2f}" for p in np.percentile(v, [*PERCENTILES])))
        fact_range(key, v)
    z, q = zenith(e)
    observed = zenith(e, **AIR)[0]
    # SDSS's airmass turned into a tangent: undo the polynomial, then the refraction
    table, tabulated = e.airmass.to_numpy(), observed.copy()
    for _ in range(5):
        tabulated -= (airmass(tabulated) - table) / ((airmass(tabulated + 1e-6) - airmass(tabulated - 1e-6)) / 2e-6)
    off = e.tanz.to_numpy() - np.tan(tabulated + z - observed)
    plain = np.abs(e.tanz - np.sqrt(table**2 - 1)).max()
    in_airmass = np.abs(airmass(observed) - table).max()
    own = np.degrees(np.arctan2(e.sdss_csrow, e.sdss_cscol)).to_numpy()
    turn = [np.abs((v - e.parang.to_numpy() + 180) % 360 - 180).max() for v in (q, own)]
    fact("tan_zenith_distance_largest_difference_from_survey", np.abs(off).max())
    fact("airmass_largest_difference_from_survey", in_airmass)
    fact("parallactic_angle_largest_difference_from_survey_deg", turn[1])
    print(f"  tanz against SDSS's airmass: largest difference {np.abs(off).max():.5f}, at tanz "
          f"{e.tanz.iloc[np.abs(off).argmax()]:.2f} ({in_airmass:.5f} in airmass);\n"
          f"  if the airmass is taken for sec z, and refraction left out, {plain:.4f}; against tan z computed another way, "
          f"{np.abs(np.tan(z) - e.tanz).max():.0e}\n"
          f"  parang: within {turn[0]:.3f} deg of the position angle of the zenith, and within {turn[1]:.3f} deg of the "
          f"direction of SDSS's own colour term\n"
          f"  the telescope stands still during a run: the hour angle changes by {e.groupby('run').ha.agg(np.ptp).max():.4f} deg "
          f"at most from frame to frame")  # fmt: skip


def report_twins(s: SimpleNamespace) -> None:
    """Adjacent frames of a run share 128 rows, so some stars are measured twice from the same photons."""
    t = s.d.assign(run=s.run, number=s.e.field_number.to_numpy()[s.frame], small=s.small, seeing=s.seeing)
    t = t.sort_values(["star", "run", "number"])
    last = t.shift()
    same = (t.star == last.star) & (t.run == last.run) & (t.number == last.number + 1)
    move = pd.DataFrame({"x": t.x - last.x, "y": t.y - last.y + ROWS_PER_FIELD}) * PIXEL
    move = move.join(t[["exposure", "seeing"]]).assign(where=t.x)[same & t.small]
    wild = (move[["x", "y"]].abs() > 0.1).any(axis=1)
    move = move[~wild]

    def rms(v: pd.DataFrame) -> pd.Series:
        return np.sqrt((v[["x", "y"]] ** 2).mean())

    five = move[move.groupby("exposure").x.transform("size") >= 5]
    c = five[["x", "y", "where"]] - five.groupby("exposure")[["x", "y", "where"]].transform("mean")
    group = five.exposure
    left = {}
    for k in ("x", "y"):
        slope = (c[k] * c["where"]).groupby(group).sum() / (c["where"] ** 2).groupby(group).sum()
        rest = c[k] - c["where"] * group.map(slope)
        left[k] = np.sqrt((rest**2).sum() / (len(c) - 2 * group.nunique()))
    fact("same_photons_twice_detections", same.sum()), fact("same_photons_twice_percent", 100 * same.mean())
    fact("same_photons_twice_rms_mas", 1e3 * np.sqrt((rms(move) ** 2).mean()))
    print(f"\nsame photons, two frames: {same.sum():,d} detections ({100 * same.mean():.1f}%) repeat a star of the previous "
          f"frame of the run (its last 128 rows)\n"
          f"  bright stars differ by {mas(*rms(move))} mas rms in x, y (and {wild.sum()} of {len(wild):,d} by over 100 mas);\n"
          f"  {mas(*rms(move[move.seeing < 1.3]))} in seeing below 1.3 arcsec, {mas(*rms(move[move.seeing > 1.8]))} above 1.8;\n"
          f"  {mas(left['x'], left['y'])} after a straight line in x for each pair of frames, so the difference is smooth")  # fmt: skip


def report_affine(s: SimpleNamespace) -> None:
    beta, s.res, s.keep = affine(s, s.gaia)
    jac = np.stack([beta[:, 1] / 1024, beta[:, 2] / 744.5], axis=2)
    det = np.linalg.det(jac)
    scale = np.percentile(np.sqrt(np.abs(det)), [5, 50, 95])
    rms = frame_rms(s, s.res, s.small & s.keep)
    fact("measured_pixel_scale_arcsec", scale[1]), fact_rms("affine_rms", rms)
    print(f"\none affine per frame, (x, y) -> (xi east, eta north); {100 * (~s.keep).mean():.2f}% of detections clipped\n"
          f"  matrix (arcsec/px), median: {np.median(jac, axis=0).round(6).tolist()}\n"
          f"  parity: det < 0 in {(det < 0).sum():,d} of {len(det):,d} frames (x points north, y points east)\n"
          f"  scale: {scale[1]:.6f} arcsec/px (5-95% of frames: {scale[0]:.6f} to {scale[2]:.6f})\n"
          f"  rms residual of stars with sx, sy < {SMALL} px, 5/50/95% of frames: along {spread(rms[:, 0])}, "
          f"across {spread(rms[:, 1])}, per coordinate {spread(np.sqrt((rms**2).mean(axis=1)))} mas")  # fmt: skip


def report_static(s: SimpleNamespace) -> None:
    """The mean residual against column, fitted in turn with the affines so that neither hides part of the other."""
    s.static = np.zeros((6 * BINS, 2))
    for _ in range(5):
        _, s.res, s.keep = affine(s, s.gaia - s.static[s.cell])
        s.static += column_means(s, s.res, s.small & s.keep)
    profile = without_line(s.static)
    show = [0, 4, 8, 12, 16, 20, 24, 28, 31]
    print("\nstatic distortion: mean residual of bright stars against colc, straight line removed, mas")
    for k, name in enumerate(("along", "across")):
        print(f"  {name:6s}  colc " + "".join(f"{(b + 0.5) * COLS / BINS:6.0f}" for b in show) + "     rms")
        for ccd in range(6):
            values = "".join(f"{1e3 * profile[ccd, b, k]:6.0f}" for b in show)
            print(f"          ccd {ccd + 1}{values}  {1e3 * profile[ccd, :, k].std():6.1f}")
        rms = 1e3 * profile[..., k].std(axis=1)
        fact(f"static_distortion_{name}_rms_smallest_mas", rms.min())
        fact(f"static_distortion_{name}_rms_largest_mas", rms.max())
        fact(f"static_distortion_{name}_peak_mas", 1e3 * np.abs(profile[..., k]).max())
    late = s.e.mjd.to_numpy()[s.frame] > 53500
    change = without_line(
        column_means(s, s.res, s.small & s.keep & late) - column_means(s, s.res, s.small & s.keep & ~late)
    )
    rms = frame_rms(s, s.res, s.small & s.keep)
    fact("static_distortion_change_mas", 1e3 * change.std()), fact_rms("affine_and_static_rms", rms)
    print(f"  from the 1998-2004 runs to the 2005-2007 runs it changes by {mas(change[..., 0].std())} along, "
          f"{mas(change[..., 1].std())} across (rms over columns)\n"
          f"  with it removed, the rms residual is, 5/50/95% of frames: along {spread(rms[:, 0])}, across {spread(rms[:, 1])}, "
          f"per coordinate {spread(np.sqrt((rms**2).mean(axis=1)))} mas")  # fmt: skip


def report_projection(s: SimpleNamespace) -> None:
    """A drift scan is a flat map in RA and Dec, not a tangent-plane image. In the tangent plane that is an x*y term in xi
    of -sin(Dec) dRA dDec, which an affine and a function of column cannot follow."""
    product = (s.d.x.to_numpy() - 1024) / 1024 * (s.d.y.to_numpy() - 744.5) / 744.5
    use = s.small & s.keep
    label = (s.e.strip + s.e.ccd.astype(str)).to_numpy()[s.frame]
    table = pd.DataFrame({"a": product * s.res[:, 0], "b": product**2, "label": label})[use].groupby("label").sum()
    dec = np.radians(s.e.dec0.groupby(s.e.strip + s.e.ccd.astype(str)).median())
    expect = -np.sin(dec) * (744.5 * PIXEL) * (1024 * PIXEL) / 206264.8
    pairs = ", ".join(f"{k} {1e3 * v:+.0f} ({1e3 * expect[k]:+.0f})" for k, v in (table.a / table.b).items())
    fact("projection_term_largest_mas", 1e3 * expect.abs().max())
    print(
        f"\nprojection: x*y term along the scan, mas at a frame corner, measured (and expected at that Dec):\n  {pairs}"
    )


def report_colour(s: SimpleNamespace) -> None:
    """Refraction lifts blue stars more than red ones, so Gaia minus frame grows with colour toward the zenith."""
    colour, high = s.g.bp_rp.to_numpy(), s.e.airmass.to_numpy()[s.frame]
    use = s.small & s.keep & np.isfinite(colour)
    edges = [0.4, 0.8, 1.0, 1.4, 1.8, 2.2, 2.6, 3.2]
    print("\ncolour: mean residual of bright stars, static part removed, mas")
    print("  BP-RP " + "".join(f"{f'{a}-{b}':>9s}" for a, b in zip(edges[:-1], edges[1:], strict=True)))
    for k, name in enumerate(("along ", "across")):
        cells = [use & (colour >= a) & (colour < b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        print(f"  {name}" + "".join(f"{1e3 * s.res[c, k].mean():9.1f}" for c in cells))
    for label, pick in (("below 1.25", use & (high < 1.25)), ("above 1.40", use & (high > 1.40))):
        slope = [np.polyfit(colour[pick], s.res[pick, k], 1)[0] for k in range(2)]
        print(f"  slope at airmass {label}: {mas(slope[0])} along, {mas(slope[1])} across (mas per mag of BP-RP)")
    slopes = without_colour(s, s.res, use)[1]
    print(f"  slope run by run, 5/50/95% of runs: along {spread(slopes.along)}, across {spread(slopes.across)}")
    for axis in slopes:
        fact_range(f"colour_slope_{axis}_mas_per_mag", 1e3 * slopes[axis], (5, 50, 95))
    report_refraction(s, use & (colour > 0.3) & (colour < 3.5))


def report_refraction(s: SimpleNamespace, use: np.ndarray) -> None:
    """The colour term split in two: refraction, one number times tan z toward the zenith, and the camera's own, a constant
    of each CCD. A wrong sign or angle in `parang` would show here. Errors from a bootstrap over runs."""
    frame, w, rng = s.frame[use], 1 / s.sigma[use] ** 2, np.random.default_rng(3)
    run, ccd = pd.factorize(s.run[use])[0], np.eye(6)[s.e.ccd.to_numpy()[frame] - 1]

    def centred(v: np.ndarray) -> np.ndarray:  # the affine of the frame has taken out its mean
        return v - (np.bincount(frame, w * v, len(s.e)) / np.maximum(np.bincount(frame, w, len(s.e)), 1e-9))[frame]

    colour, q = centred(s.g.bp_rp.to_numpy()[use]), np.radians(s.e.parang.to_numpy()[frame])
    a, b = [], []  # normal equations of every run, for (k, along on 6 CCDs, across on 6 CCDs), from each axis
    for axis, toward in enumerate((np.sin(q), np.cos(q))):
        x = np.zeros((len(frame), 13))
        x[:, 0], x[:, 1 + 6 * axis : 7 + 6 * axis] = colour * s.e.tanz.to_numpy()[frame] * toward, colour[:, None] * ccd
        a.append(np.array([[np.bincount(run, w * x[:, i] * x[:, j]) for j in range(13)] for i in range(13)]))
        b.append(np.array([np.bincount(run, w * x[:, i] * centred(1e3 * s.res[use, axis])) for i in range(13)]))

    def solve(axes, draws=300) -> tuple[np.ndarray, np.ndarray]:
        n, m = sum(a[i] for i in axes), sum(b[i] for i in axes)
        free = np.flatnonzero(np.diag(n.sum(axis=2)) > 0)
        n, m = n[np.ix_(free, free)], m[free]
        picks = [np.arange(n.shape[2])] + [rng.integers(n.shape[2], size=n.shape[2]) for _ in range(draws)]
        out = np.array([np.linalg.solve(n[:, :, i].sum(axis=2), m[:, i].sum(axis=1)) for i in picks])
        return out[0], out[1:].std(axis=0)

    (k, dk), along, across = solve((0, 1)), solve((0,)), solve((1,))
    for name, (v, dv) in (
        ("refraction", (k, dk)),
        ("refraction_from_along", along),
        ("refraction_from_across", across),
    ):
        fact(f"{name}_mas_per_mag", v[0]), fact(f"{name}_error_mas_per_mag", dv[0])
    # the constants across the scan grow with the distance of the CCD from the middle of the camera: lateral colour of the
    # optics. The constant along the scan then says how far from the middle the row of r-band CCDs is.
    centre = 60 * s.e[s.e.strip == "N"].groupby("ccd").dec0.median()
    gradient = np.polyfit(centre, k[7:], 1)[0]
    fact("camera_colour_along_mas_per_mag", k[1:7].mean()), fact("camera_colour_gradient_mas_per_mag_arcmin", gradient)
    fact("camera_colour_across_first_ccd_mas_per_mag", k[7]), fact("camera_colour_across_last_ccd_mas_per_mag", k[12])
    fact("camera_row_distance_from_colour_arcmin", k[1:7].mean() / gradient)
    print(f"  split in two: refraction of {k[0]:.2f} +- {dk[0]:.2f} mas per mag at tan z = 1, toward the zenith (from the along-scan "
          f"residuals alone {along[0][0]:.2f} +- {along[1][0]:.2f}, across {across[0][0]:.2f} +- {across[1][0]:.2f}),\n"
          f"    and the camera's own colour term, mas per mag for CCDs 1 to 6: along {' '.join(f'{v:.1f}' for v in k[1:7])}; "
          f"across {' '.join(f'{v:.1f}' for v in k[7:])} (each +- {dk[1:].max():.1f}).\n"
          f"    That is {gradient:.3f} mas per mag and arcmin from the middle of the camera, if the r-band CCDs are "
          f"{k[1:7].mean() / gradient:.0f} arcmin from it along the scan")  # fmt: skip


def report_shifts(s: SimpleNamespace) -> None:
    """If a date or a sign were wrong, part of the predicted shift would still be in the residuals.

    Bright stars only, and with the colour slope of each run taken out of both sides: red stars are nearby and move, so
    refraction would otherwise pass for parallax.
    """
    rng = np.random.default_rng(1)
    use = s.keep & s.g.bp_rp.notna().to_numpy() & (s.g.phot_g_mean_mag < 18).to_numpy()
    left, w, star = without_colour(s, s.res, use)[0], 1 / s.sigma[use] ** 2, s.d.star.to_numpy()[use]
    print(
        "\nshare of the predicted shift left in the residuals, G < 18 (0 is right; errors from a bootstrap over stars)"
    )
    for name, shift in (("proper motion", s.motion), ("parallax", s.annual)):
        v = without_colour(s, shift, use)[0]
        sums = (
            pd.DataFrame({"a": w * (v * left).sum(axis=1), "b": w * (v**2).sum(axis=1)}).groupby(star).sum().to_numpy()
        )
        draws = [sums[rng.integers(len(sums), size=len(sums))].sum(axis=0) for _ in range(300)]
        share, error = sums[:, 0].sum() / sums[:, 1].sum(), np.std([a / b for a, b in draws])
        fact(f"{name.replace(' ', '_')}_share_left", share), fact(f"{name.replace(' ', '_')}_share_left_error", error)
        print(f"  {name:14s} {share:+.4f} +- {error:.4f}   ({use.sum():,d} detections of {len(sums):,d} stars)")


def report_repeats(s: SimpleNamespace) -> None:
    """How much of a bright star's residual is the same at every epoch?"""
    use = s.small & s.keep & s.g.bp_rp.notna().to_numpy()
    stars = pd.DataFrame(without_colour(s, s.res, use)[0]).groupby(s.d.star.to_numpy()[use])
    n, mean, var = stars.size(), stars.mean(), stars.var()
    many = n >= 40
    scatter = np.sqrt(var[many].mean())
    common = np.sqrt(np.maximum((mean[many] ** 2).mean() - var[many].div(n[many], axis=0).mean(), 0))
    for k, name in enumerate(("along", "across")):
        fact(f"bright_star_epoch_scatter_{name}_mas", 1e3 * scatter[k])
        fact(f"bright_star_constant_offset_{name}_mas", 1e3 * common[k])
    print(f"\nrepeats: {many.sum():,d} bright stars with 40 measurements or more scatter by {mas(*scatter)} mas "
          f"(along, across) from epoch to epoch;\n  the part of the residual that is the same at every epoch is "
          f"{mas(*common)} mas (static and colour terms removed)")  # fmt: skip


def report_errors(s: SimpleNamespace) -> None:
    """Quoted errors plus one floor per frame, measured on its brightest stars: is that enough at every magnitude?"""
    mag, n = s.d.mag.to_numpy(), len(s.e)
    quoted = s.centroid**2 + s.gaia_error**2
    bright = s.keep & (mag < 18)
    count = np.bincount(s.frame, bright, n)
    excess = np.column_stack([np.bincount(s.frame, bright * (s.res[:, k] ** 2 - quoted[:, k]), n) for k in range(2)])
    floor = np.maximum(excess / np.maximum(count, 1)[:, None], 0.004**2)
    enough = count >= 15
    z = np.abs(s.res) / np.sqrt(quoted + floor[s.frame])
    fact_range("noise_floor_along_mas", 1e3 * np.sqrt(floor[enough, 0]), (5, 50, 95))
    fact_range("noise_floor_across_mas", 1e3 * np.sqrt(floor[enough, 1]), (5, 50, 95))
    print(f"\nquoted errors: scatter of bright stars (r < 18) beyond them, one floor per frame, 5/50/95% of frames: along "
          f"{spread(np.sqrt(floor[enough, 0]))}, across {spread(np.sqrt(floor[enough, 1]))} mas\n"
          "  with that floor added, scatter / expected scatter (robust), static part removed\n"
          "    r mag   detections   along across   beyond 5 sigma    median errors (mas): centroid, Gaia at epoch")  # fmt: skip
    ratios = []
    for lo, hi in ((14, 16), (16, 17), (17, 18), (18, 19), (19, 20), (20, 20.5), (20.5, 21), (21, 22)):
        m = enough[s.frame] & (mag >= lo) & (mag < hi)
        ratios.append(1.4826 * np.median(z[m], axis=0))
        print(f"  {lo:4.1f}-{hi:4.1f} {m.sum():10,d}    {ratios[-1][0]:.3f} {ratios[-1][1]:.3f}   "
              f"{100 * (z[m] > 5).any(axis=1).mean():10.2f}%"
              f"{1e3 * np.median(s.centroid[m]):27.1f} {1e3 * np.median(s.gaia_error[m]):8.1f}")  # fmt: skip
    fact("quoted_error_ratio_smallest", np.min(ratios)), fact("quoted_error_ratio_largest", np.max(ratios))


def predicted_r(s: SimpleNamespace, g, bp_rp) -> np.ndarray:
    return g + np.interp(bp_rp, s.r_minus_g.colour, s.r_minus_g["diff"])


def report_magnitudes(s: SimpleNamespace) -> None:
    """A wrong match would usually be a star of the wrong brightness."""
    g, colour = s.g.phot_g_mean_mag.to_numpy(), s.g.bp_rp.to_numpy()
    known = np.isfinite(colour)
    diff = s.d.mag.to_numpy() - g
    # r - G against colour: medians in bins of 0.1 mag, which frames taken through cloud do not disturb
    fit = known & (g > 15) & (g < 19)
    bins = pd.DataFrame({"colour": colour[fit], "diff": diff[fit]}).groupby(np.floor(10 * colour[fit]))
    s.r_minus_g = bins.median()[bins.size() >= 200]
    diff = diff - predicted_r(s, 0.0, colour)
    use = known & (g > 15) & (g < 19.5)
    zero = pd.Series(diff[use]).groupby(s.frame[use]).agg(["median", "size"])
    zero = zero["median"][zero["size"] >= 8]
    left = diff - pd.Series(s.frame).map(zero).to_numpy()
    wrong = [100 * np.nanmean(np.abs(left[known & (g >= lo) & (g < hi)]) > 0.75) for lo, hi in ((13, 19), (19, 20))]
    fact("cloudy_frames", (zero.abs() > 0.2).sum()), fact("cloudy_frames_percent", 100 * (zero.abs() > 0.2).mean())
    fact("wrong_magnitude_bright_percent", wrong[0]), fact("wrong_magnitude_faint_percent", wrong[1])
    print(f"\nmagnitudes: the r-band zero point is off by more than 0.2 mag in {(zero.abs() > 0.2).sum()} of {len(zero):,d} frames "
          f"(cloud, or run 5759), by up to {zero.abs().max():.1f} mag\n"
          f"  after a zero point per frame, r disagrees with Gaia by over 0.75 mag for {wrong[0]:.2f}% of the detections at "
          f"G 13-19 and {wrong[1]:.2f}% at G 19-20: few wrong matches")  # fmt: skip


def report_survey(s: SimpleNamespace) -> None:
    """The survey's own calibrated positions: can they be rebuilt from the pixels, and how do they compare with Gaia?"""
    p = s.e.iloc[s.frame].reset_index(drop=True)
    x, y = s.d.x.to_numpy(), s.d.y.to_numpy()
    row = y + sum(p[f"sdss_drow{k}"] * x**k for k in range(4))
    col = x + sum(p[f"sdss_dcol{k}"] * x**k for k in range(4))
    ra, dec = p.sdss_a + p.sdss_b * row + p.sdss_c * col, p.sdss_d + p.sdss_e * row + p.sdss_f * col
    level = ~np.isin(s.run, (94, 125))  # these two runs followed a great circle tilted by 0.008 deg
    off = 3600 * np.c_[ra - s.d.ra, dec - s.d.dec][level]
    diff = 3600 * np.c_[(s.d.ra - s.gaia_ra) * np.cos(np.radians(s.gaia_dec)), s.d.dec - s.gaia_dec]
    shift = s.e[["survey_dra", "survey_ddec"]].to_numpy()
    wrong = np.hypot(*shift.T) > 0.5
    good = ~wrong & np.isfinite(shift).all(axis=1)
    centred = diff - np.nan_to_num(shift[s.frame])
    far = np.hypot(*centred.T)
    use = s.small & s.keep & good[s.frame]  # the bright stars, as above
    whole, left = np.sqrt((diff[use] ** 2).mean(axis=0)), np.sqrt((frame_rms(s, centred, use) ** 2).mean(axis=1))
    for k, axis in enumerate(("ra", "dec")):
        fact(f"survey_offset_{axis}_median_mas", 1e3 * np.median(shift[good, k]))
        fact(f"survey_offset_{axis}_frame_scatter_mas", 1e3 * robust(shift[good, k]))
        fact(f"survey_rms_{axis}_mas", 1e3 * whole[k])
    fact("survey_rms_without_frame_offset_median_mas", 1e3 * np.median(left))
    fact("survey_miscalibrated_frames", wrong.sum())
    fact("survey_miscalibration_largest_arcsec", np.hypot(*shift[wrong].T).max())
    print(f"\nthe survey's own ra, dec\n  rebuilt from x, y with the sdss_* columns, no colour term: median offset "
          f"{mas(*np.median(off, axis=0))} mas, 95% within {mas(np.percentile(np.abs(off), 95))}\n"
          f"  minus Gaia at epoch, median of each frame: {mas(*np.median(shift[good], axis=0))} mas (RA, Dec) with a frame-to-frame "
          f"scatter of {mas(robust(shift[good, 0]), robust(shift[good, 1]))},\n  except for {wrong.sum()} frames that are off by "
          f"0.5 to {np.hypot(*shift[wrong].T).max():.1f} arcsec: {s.e[wrong].groupby('run').size().to_dict()} (run: frames)\n"
          f"  bright stars in the other frames: {mas(*whole)} mas rms from Gaia (RA, Dec), or {spread(left)} per coordinate "
          f"with the offset of each frame taken out (5/50/95% of frames)\n"
          f"  separation of the matches after that offset: 99.9% within {np.percentile(far, 99.9):.2f} arcsec, largest "
          f"{far.max():.2f}")  # fmt: skip


def should_hold(s: SimpleNamespace, g: pd.DataFrame, margin=10) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of a frame and a star of `g` (sorted by ra) that should lie in it, `margin` pixels or more from its edge.

    A frame is flat in RA and Dec, x points north and y east. The survey's own offset is put back in, since the centre of
    the frame has it too.
    """
    ra, dec, cos = g.ra.to_numpy(), g.dec.to_numpy(), np.cos(np.radians(g.dec.to_numpy()))
    pm, parallax, epoch = g[["pmra", "pmdec"]].to_numpy(), g.parallax.to_numpy(), g.ref_epoch.to_numpy()
    shift = s.e[["survey_dra", "survey_ddec"]].fillna(0).to_numpy()
    half = (ROWS / 2 - margin) * PIXEL, (COLS / 2 - margin) * PIXEL
    frames, stars = [], []
    for k, (ra0, dec0) in enumerate(s.e[["ra0", "dec0"]].to_numpy()):
        i = slice(*np.searchsorted(ra, [ra0 - 0.1, ra0 + 0.1]))
        p, years = parallax_factors(s.earth[:, k], ra[i], dec[i]), s.epoch[k] - epoch[i]
        east = 3600 * (ra[i] - ra0) * cos[i] + (pm[i, 0] * years + parallax[i] * p[0]) / 1e3 + shift[k, 0]
        north = 3600 * (dec[i] - dec0) + (pm[i, 1] * years + parallax[i] * p[1]) / 1e3 + shift[k, 1]
        inside = np.flatnonzero((np.abs(east) < half[0]) & (np.abs(north) < half[1]))
        frames.append(np.full(len(inside), k)), stars.append(inside + i.start)
    return np.concatenate(frames), np.concatenate(stars)


def report_fast(s: SimpleNamespace) -> None:
    """Is a star that moves matched as often as a star of the same brightness that does not?

    Of all Gaia stars that pass the cuts, matched or not. Brightness is r as predicted from G and BP-RP, since fast stars
    are red. The others are the stars below 20 mas/yr, in bins of 0.25 mag.
    """
    g = s.source[passes(s.source) & s.source.bp_rp.notna()].sort_values("ra").reset_index(drop=True)
    frame, star = should_hold(s, g)
    place = pd.Series(np.arange(len(g)), index=g.source_id)
    known = s.d.star.isin(place.index).to_numpy()
    seen = s.frame[known].astype(np.int64) * len(g) + place.loc[s.d.star[known]].to_numpy()
    met = np.isin(frame.astype(np.int64) * len(g) + star, seen)
    g["due"], g["met"] = np.bincount(star, minlength=len(g)), np.bincount(star, met, len(g)).astype(int)
    g["pm"] = np.hypot(g.pmra, g.pmdec)
    g["r"] = predicted_r(s, g.phot_g_mean_mag, g.bp_rp)
    g = g[(g.due > 0) & g.r.between(15, 21.5)]
    cell = np.floor(4 * g.r)
    slow = g[g.pm < 20].groupby(cell)[["due", "met"]].sum()
    g["model"] = g.due * cell.map(slow.met / slow.due)
    rng = np.random.default_rng(2)
    print("\nfast stars: how often is a star matched in the frames that should hold it? predicted r of 15 to 21.5\n"
          "  mas/yr       stars   never matched   star-frames   matched   others of that r   ratio")  # fmt: skip
    for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 200), (200, np.inf), (FAST, np.inf)):
        t = g[(g.pm >= lo) & (g.pm < hi)]
        v = t[["met", "model"]].to_numpy(float)
        ratio = v[:, 0].sum() / v[:, 1].sum()
        error = np.std([np.divide(*v[rng.integers(len(v), size=len(v))].sum(axis=0)) for _ in range(300)])
        rate, others = 100 * t.met.sum() / t.due.sum(), 100 * t.model.sum() / t.due.sum()
        name = f"{lo}-{hi}" if np.isfinite(hi) else f"over {lo}"
        print(f"  {name:10s}{len(t):8,d}{(t.met == 0).sum():16,d}{t.due.sum():14,d}{rate:9.1f}%{others:18.1f}%   "
              f"{ratio:.3f} +- {error:.3f}")  # fmt: skip
    fact("fast_star_limit_mas_per_year", FAST), fact("fast_stars_expected", len(t))
    fact("fast_stars_never_matched", (t.met == 0).sum()), fact("fast_star_frames_expected", t.due.sum())
    fact("fast_star_match_percent", rate), fact("same_brightness_match_percent", others)
    fact("fast_star_match_ratio", ratio), fact("fast_star_match_ratio_error", error)
    lost = [f"{a.source_id} (r {a.r:.1f}, {a.pm:.0f} mas/yr, {a.due} frames)" for a in t[t.met == 0].itertuples()]
    if lost:
        print(f"  never matched: {', '.join(lost)}")
    pm = np.hypot(s.r.pmra, s.r.pmdec)
    fact("stars_above_fifty_mas_per_year", (pm > 50).sum()), fact("fast_stars", (pm > FAST).sum())
    fact("fastest_star_mas_per_year", pm.max()), fact("largest_motion_arcsec", np.hypot(*s.motion.T).max())
    print(f"  in the data set: {(pm > 50).sum()} stars above 50 mas/yr, {(pm > FAST).sum()} above {FAST}, the fastest at "
          f"{pm.max():.0f}; they move by up to {np.hypot(*s.motion.T).max():.1f} arcsec from the frame to J2017.5")  # fmt: skip


def fate(stars: pd.DataFrame, sources: pd.DataFrame) -> pd.Series:
    """Why each of these stars would not be used if `sources` were the reference: what is at its place there?"""
    years = sources.ref_epoch.iloc[0] - stars.ref_epoch.iloc[0]
    ra = stars.ra + stars.pmra * years / 3.6e6 / np.cos(np.radians(stars.dec))
    here = 3600 * np.c_[ra, stars.dec + stars.pmdec * years / 3.6e6]
    tree = cKDTree(3600 * sources[["ra", "dec"]].to_numpy())
    distance, nearest = tree.query(here)
    near = sources.iloc[nearest]
    names = {
        "no source: none within 0.5 arcsec": distance > 0.5,
        "no motion: neither proper motion nor parallax": near.pmra.isna().to_numpy(),
        "no ruwe: a motion, but not from the single-star solution": near.ruwe.isna().to_numpy(),
        "high ruwe: RUWE of 1.4 or more": (near.ruwe >= 1.4).to_numpy(),
        "too faint: G of 21 or more, or none": ~(near.phot_g_mean_mag < 21).to_numpy(),
        "ambiguous: another source within 1.3 arcsec": tree.query_ball_point(here, 1.3, return_length=True) > 1,
    }
    failed = np.column_stack([*names.values(), np.ones(len(stars), bool)])
    return pd.Series(np.array([*names, "other: it passes the cuts"])[failed.argmax(axis=1)], index=stars.source_id)


def report_against_dr3(s: SimpleNamespace) -> None:
    """What changed from the version made with Gaia DR3, which starts from the same SDSS objects.

    A detection is the same if its frame and pixel position are, and a star is the same if any of its detections is.
    """
    if not (OLD / "detections.parquet").exists():
        print("\nno DR3 version on disk to compare with")
        return
    key = ["exposure", "x", "y"]
    # Int64 keeps the ids exact where one side is missing; a plain merge would turn them into floats
    old = pd.read_parquet(OLD / "detections.parquet", columns=[*key, "star"]).astype({"star": "Int64"})
    t = s.d[[*key, "star"]].astype({"star": "Int64"})
    t = t.merge(old, on=key, how="outer", suffixes=("_new", "_old"), indicator="where")
    both = t[t["where"] == "both"]
    link = both[["star_new", "star_old"]].drop_duplicates()
    new, gone = t[t["where"] == "left_only"], t[t["where"] == "right_only"]
    new_stars, gone_stars = set(s.d.star) - set(link.star_new), set(old.star) - set(link.star_old)
    renamed = (link.star_new != link.star_old).sum()
    print(f"\nagainst the version made with Gaia DR3 ({len(old):,d} detections of {old.star.nunique():,d} stars)\n"
          f"  in both: {len(both):,d} detections, {link.star_new.nunique():,d} stars, {renamed} of them under another source_id\n"
          f"  only with DR4: {len(new):,d} detections, {new.star_new.isin(new_stars).sum():,d} of them of {len(new_stars):,d} new stars\n"
          f"  only with DR3: {len(gone):,d} detections, {gone.star_old.isin(gone_stars).sum():,d} of them of {len(gone_stars):,d} lost stars")  # fmt: skip
    for name, v in (("detections_in_both_versions", both), ("detections_gained_with_new_gaia", new),
                    ("detections_lost_with_new_gaia", gone), ("stars_gained_with_new_gaia", new_stars),
                    ("stars_lost_with_new_gaia", gone_stars)):  # fmt: skip
        fact(name, len(v))
    fact("stars_in_both_versions", link.star_new.nunique()), fact("stars_renamed_with_new_gaia", renamed)

    ref = pd.read_parquet(OLD / "reference.parquet")
    why, count = fate(ref[ref.source_id.isin(gone_stars)], s.source), gone.star_old.value_counts()
    print("  the lost stars, by what DR4 has at their place:")
    for name, ids in why.groupby(why).groups.items():
        print(f"    {name:60s}{len(ids):6,d} stars {count.reindex(ids).sum():8,d} detections")
        fact(f"stars_lost_{name.split(':')[0].replace(' ', '_')}", len(ids))
    slice_of_dr3 = DATA / "dr3_slice.parquet"  # every DR3 source in one degree of the scan
    if slice_of_dr3.exists():
        fresh = s.r[s.r.source_id.isin(new_stars) & s.r.ra.between(342, 343)]
        why = fate(fresh, pd.read_parquet(slice_of_dr3))
        print(f"  the new stars at RA 342 to 343 ({len(fresh):,d}), by what DR3 has at their place:")
        for name, ids in why.groupby(why).groups.items():
            print(f"    {name:60s}{len(ids):6,d} stars {100 * len(ids) / len(fresh):7.1f}%")
            fact(f"stars_gained_{name.split(':')[0].replace(' ', '_')}_percent", 100 * len(ids) / len(fresh))


def report_dwarfs(s: SimpleNamespace) -> None:
    """The second data set, of the frames that hold fast white dwarfs: how many epochs does each have, and does it follow
    its Gaia track?

    Every frame is tied to Gaia by an affine, with the static distortion from above, from all its stars but the white dwarfs.
    """
    t = load("dwarf_")
    frames, t.e = t.e, t.e.drop(columns="dwarf").drop_duplicates("exposure").reset_index(drop=True)
    assert not frames.duplicated(["exposure", "dwarf"]).any(), "a pair of frame and white dwarf appears twice"
    dwarfs = frames.dwarf.unique()
    check_format(t, s.source)
    shared = [v[v.exposure.isin(s.e.exposure) & v.exposure.isin(t.e.exposure)] for v in (s.d, t.d)]
    assert shared[0].reset_index(drop=True).equals(shared[1].reset_index(drop=True)), "the data sets differ"
    index(t), add_gaia(t)
    error = np.hypot(t.centroid, 0.014).max(axis=1)  # with the typical floor of a frame
    t.sigma[t.d.star.isin(dwarfs)] = np.inf  # no weight in the tie
    off = affine(t, t.gaia - s.static[t.cell])[1]
    count = json.loads((DATA / "dwarf_cuts.json").read_text())
    print(f"\nfast white dwarfs: {len(t.d):,d} detections of {len(t.r):,d} stars in the {len(t.e)} frames that hold one of "
          f"{len(dwarfs)} white dwarfs\n  (of {count['frames_holding_a_white_dwarf']}; the others have fewer than 10 stars); "
          f"{t.e.exposure.isin(s.e.exposure).sum()} of the frames are in the main data set too, with the same detections\n"
          "  own detections against the DR4 track, in frames tied by the other stars; epochs are runs with a detection\n"
          "  source_id                 G  mas/yr  RUWE  frames  matched  epochs    first       last      moved   "
          "rms (mas)     largest (arcsec, sigma)")  # fmt: skip
    rows, sources = [], s.source.set_index("source_id")
    for dwarf in dwarfs:
        own, g = (t.d.star == dwarf).to_numpy(), sources.loc[dwarf]
        speed = np.hypot(g.pmra, g.pmdec)
        row = {
            "source_id": str(dwarf),
            "g_mag": round(float(g.phot_g_mean_mag), 3),
            "proper_motion_mas_per_year": round(float(speed), 2),
            "ruwe": round(float(g.ruwe), 3),
            "frames": int((frames.dwarf == dwarf).sum()),
            "detections": int(own.sum()),
            "epochs": len(set(t.run[own])),
        }
        text = f"  {dwarf}  {g.phot_g_mean_mag:5.2f}{speed:8.1f}{g.ruwe:6.2f}{row['frames']:8d}{own.sum():9d}{row['epochs']:8d}"
        if own.any():
            distance, dates = np.hypot(*off[own].T), t.e.mjd.to_numpy()[t.frame[own]]
            first, last = (Time(d, format="mjd").iso[:10] for d in (dates.min(), dates.max()))
            rms = 1e3 * np.sqrt((off[own] ** 2).mean(axis=0))
            row |= {
                "first_date": first,
                "last_date": last,
                "moved_arcsec": round(float(speed * np.ptp(dates) / 365250), 3),
            }
            row |= {"rms_along_mas": round(float(rms[0]), 1), "rms_across_mas": round(float(rms[1]), 1)}
            row["largest_distance_arcsec"] = round(float(distance.max()), 3)
            row["detections_within_tolerance"] = int((distance < 0.3).sum())
            sigma = (distance / error[own])[distance.argmax()]
            assert ((distance < 0.3) | (distance < 4 * error[own])).all(), f"{dwarf} leaves its track"
            text += f"  {first} {last}{row['moved_arcsec']:7.2f}  {rms[0]:5.1f} {rms[1]:5.1f}{distance.max():13.3f}  {sigma:.1f}"
        else:
            near = 3600 * np.hypot((sources.ra - g.ra) * np.cos(np.radians(g.dec)), sources.dec - g.dec).drop(dwarf)
            text += f"  never: {near.min():.1f} arcsec from a star of G {sources.phot_g_mean_mag[near.idxmin()]:.1f}"
            row["nearest_source_arcsec"] = round(float(near.min()), 2)
            row["nearest_source_g_mag"] = round(float(sources.phot_g_mean_mag[near.idxmin()]), 2)
        rows.append(row)
        print(text)
    seen = [r for r in rows if r["detections"]]
    epochs, far = [r["epochs"] for r in seen], max(r["largest_distance_arcsec"] for r in seen)
    total, close = (sum(r[k] for r in seen) for k in ("detections", "detections_within_tolerance"))
    print(f"  {len(seen)} of {len(rows)} are seen, at {min(epochs)} to {max(epochs)} epochs; {close} of {total} detections are within 0.3 "
          f"arcsec of the track, and the others within 4 sigma of it, in poor seeing")  # fmt: skip
    for name in ("frames", "stars", "detections", "frames_holding_a_white_dwarf", "removed_frames_with_few_stars"):
        fact(f"dwarf_set_{name}", count[name])
    fact("white_dwarfs", len(rows)), fact("white_dwarfs_seen", len(seen))
    fact("white_dwarf_epochs_fewest", min(epochs)), fact("white_dwarf_epochs_most", max(epochs))
    fact("white_dwarf_detections", total), fact("white_dwarf_track_tolerance_arcsec", 0.3)
    fact("white_dwarf_detections_within_tolerance", close)
    fact("white_dwarf_largest_distance_from_track_arcsec", far)
    facts["white_dwarf_table"] = rows


def main() -> None:
    iers.conf.auto_download = False  # the tables that come with astropy cover these dates
    s = load("")
    s.source = pd.read_parquet(GAIA)
    index(s)
    report_counts(s)
    for name, value in json.loads((DATA / "cuts.json").read_text()).items():
        assert facts.get(name, value) == value, f"cuts.json is of another build: {name}"
        fact(name, value)
    report_dates(s)
    report_pointing(s)
    report_twins(s)
    add_gaia(s)
    for report in (
        report_affine,
        report_static,
        report_projection,
        report_colour,
        report_shifts,
        report_repeats,
        report_errors,
        report_magnitudes,
        report_survey,
        report_fast,
        report_against_dr3,
        report_dwarfs,
    ):
        report(s)
    (DATA / "facts.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(f"\n{len(facts)} facts written to data/sdss/facts.json")


if __name__ == "__main__":
    main()
