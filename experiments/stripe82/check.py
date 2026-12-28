#!/usr/bin/env python
"""Check the Stripe 82 data set: is the format right, and do the pixel positions agree with Gaia as well as they should?

    .venv/bin/python experiments/stripe82/check.py

For every frame, a least-squares affine map from (x, y) to the Gaia tangent plane, with the stars moved to the date of the
frame. The residuals are then looked at against CCD column, colour, magnitude and the quoted errors. All residuals are
Gaia minus frame, in mas; "along" is along the scan (xi, east, y) and "across" is across it (eta, north, x).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers

DATA = Path(__file__).resolve().parents[2] / "data" / "stripe82"
DETECTION_COLUMNS = "exposure star x y sx sy rho ra dec mag mag_err color".split()
EXPOSURE_COLUMNS = "exposure field mjd band exptime ra0 dec0".split()
REFERENCE_COLUMNS = (
    "source_id ra dec ref_epoch parallax pmra pmdec ra_error dec_error parallax_error pmra_error pmdec_error "
    "ra_dec_corr ra_parallax_corr ra_pmra_corr ra_pmdec_corr dec_parallax_corr dec_pmra_corr dec_pmdec_corr "
    "parallax_pmra_corr parallax_pmdec_corr pmra_pmdec_corr phot_g_mean_mag bp_rp ruwe astrometric_params_solved"
).split()

PIXEL = 0.396  # arcsec, only used to turn quoted pixel errors into arcsec
ROWS_PER_FIELD = 1361  # the next frame of a run starts this many rows later
SMALL = 0.02  # px (8 mas): what counts as a small quoted error; about r < 19.3
BINS = 32  # of 64 columns each, for the static distortion
APO = EarthLocation(lon=-105.820417 * u.deg, lat=32.780361 * u.deg, height=2788 * u.m)


def mas(*values) -> str:
    return " ".join(f"{1e3 * v:.1f}" for v in np.ravel(values))


def spread(values, q=(5, 50, 95)) -> str:
    return "/".join(mas(v) for v in np.percentile(values, q))


def robust(x) -> float:
    return 1.4826 * np.median(np.abs(x - np.median(x)))


# ---------------------------------------------------------------- the pieces


def check_format(d: pd.DataFrame, e: pd.DataFrame, r: pd.DataFrame) -> None:
    assert list(d.columns) == DETECTION_COLUMNS, "detections columns"
    assert list(e.columns[:7]) == EXPOSURE_COLUMNS, "exposures columns"
    assert set(r.columns) == set(REFERENCE_COLUMNS), "reference columns"
    assert e.exposure.is_unique and r.source_id.is_unique, "ids are not unique"
    assert set(d.exposure) == set(e.exposure) and set(d.star) == set(r.source_id), "tables do not refer to each other"
    assert not d.duplicated(["exposure", "star"]).any(), "a star appears twice in one frame"
    assert np.isfinite(d.drop(columns=["exposure", "color"]).to_numpy(float)).all(), "missing values"
    assert (d.sx > 0).all() and (d.sy > 0).all(), "bad centroid errors"
    assert d.x.between(0, 2048).all() and d.y.between(0, 1489).all(), "pixels outside the frame"
    assert r.astrometric_params_solved.isin([31, 95]).all() and (r.ruwe < 1.4).all(), "Gaia cuts"
    assert (r.phot_g_mean_mag < 21).all() and (r.ref_epoch == 2016).all(), "Gaia cuts"
    assert r[REFERENCE_COLUMNS[:22]].notna().all().all(), "missing Gaia astrometry"
    patches = d.exposure.map(e.set_index("exposure").field).groupby(d.star).nunique()
    assert (patches == 1).all(), "a star is shared between patches"
    print("format: as in docs/design.md, and no star is shared between patches")


def tangent_plane(ra, dec, ra0, dec0) -> np.ndarray:
    """Gnomonic projection: xi east, eta north, arcsec."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.degrees(np.c_[xi, eta]) * 3600


def add_gaia(s: SimpleNamespace) -> None:
    """Every detected star at the date of its frame: tangent-plane position and 1-sigma error, and the two shifts that
    were applied to the J2016.0 position (all arcsec)."""
    s.g = g = s.r.set_index("source_id").loc[s.d.star].reset_index()
    t = Time(s.e.mjd.to_numpy(), format="mjd", scale="utc")
    years = (t.tcb.jyear - 2016.0)[s.frame]
    earth = get_body_barycentric("earth", t).xyz.to_value("au")[:, s.frame]
    ra, dec = np.radians(g.ra.to_numpy()), np.radians(g.dec.to_numpy())
    p_ra = earth[0] * np.sin(ra) - earth[1] * np.cos(ra)
    p_dec = (earth[0] * np.cos(ra) + earth[1] * np.sin(ra)) * np.sin(dec) - earth[2] * np.cos(dec)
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
    s.gaia_ra, s.gaia_dec = g.ra.to_numpy() + shift[:, 0] / np.cos(dec), g.dec.to_numpy() + shift[:, 1]
    s.gaia = tangent_plane(s.gaia_ra, s.gaia_dec, s.e.ra0.to_numpy()[s.frame], s.e.dec0.to_numpy()[s.frame])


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


def column_means(s: SimpleNamespace, res: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Mean residual in each cell of CCD and column."""
    total = np.column_stack([np.bincount(s.cell, use * res[:, k], 6 * BINS) for k in range(2)])
    return total / np.bincount(s.cell, use, 6 * BINS)[:, None]


def without_line(profile: np.ndarray) -> np.ndarray:
    """Take a straight line in column out of each CCD's profile: that part is absorbed by the affine anyway."""
    line = np.c_[np.ones(BINS), np.arange(BINS) - (BINS - 1) / 2]
    profile = profile.reshape(6, BINS, 2)
    return profile - np.einsum("ij,cjk->cik", line @ np.linalg.pinv(line), profile)


def without_colour(s: SimpleNamespace, values: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Take a mean and a slope with BP-RP out of `values` for every run, fitted to the stars in `use`.

    Refraction in the r band shifts red stars against blue ones by an amount that depends on the hour angle of the run.
    Returns what is left of values[use], and the slopes (run, axis).
    """
    colour = s.g.bp_rp.to_numpy()[use] - 1.4
    run, w = pd.factorize(s.run[use])[0], 1 / s.sigma[use] ** 2
    n = run.max() + 1
    h = np.c_[np.ones(len(colour)), colour]
    a = np.array([[np.bincount(run, w * h[:, i] * h[:, j], n) for j in range(2)] for i in range(2)])
    b = np.array([[np.bincount(run, w * h[:, i] * values[use, k], n) for k in range(2)] for i in range(2)])
    beta = np.linalg.solve(a.transpose(2, 0, 1), b.transpose(2, 0, 1))
    return values[use] - np.einsum("ni,nik->nk", h, beta[run]), beta[:, 1]


# ---------------------------------------------------------------- the report


def report_counts(s: SimpleNamespace) -> None:
    d, e, r = s.d, s.e, s.r
    q = [0, 5, 50, 95, 100]
    print(f"{len(d):,d} detections of {len(r):,d} Gaia DR3 stars in {len(e):,d} frames: "
          f"{e.run.nunique()} runs, {e.field.nunique()} patches")  # fmt: skip
    check_format(d, e, r)
    epochs = pd.Series(s.run).groupby(d.star.to_numpy()).nunique()
    patch = e.groupby("field").agg(frames=("run", "size"), runs=("run", "nunique"))
    print("\n                          min    5%   50%   95%   max")
    for name, v in (
        ("Gaia stars per frame", np.bincount(s.frame)),
        ("epochs (runs) per star", epochs),
        ("frames per patch", patch.frames),
        ("epochs (runs) per patch", patch.runs),
    ):
        print(f"{name:24s}" + "".join(f"{p:6.0f}" for p in np.percentile(v, q)))
    for name, v in (("seeing (arcsec)", e.seeing), ("airmass", e.airmass)):
        print(f"{name:24s}" + "".join(f"{p:6.2f}" for p in np.percentile(v, q)))
    print(f"{(epochs >= 40).sum():,d} stars have 40 epochs or more; dates {Time(e.mjd.min(), format='mjd').iso[:10]} to "
          f"{Time(e.mjd.max(), format='mjd').iso[:10]}; g-i missing for {100 * d.color.isna().mean():.1f}% of the "
          f"detections, BP-RP for {r.bp_rp.isna().sum()} stars")  # fmt: skip


def report_dates(s: SimpleNamespace) -> None:
    """SDSS computed the airmass from its own mid-exposure time, so away from the meridian the airmass is a clock."""
    e = s.e[s.e.airmass > 1.35]
    e = e.sample(min(len(e), 600), random_state=1)
    seconds, computed = np.array([-60.0, 0.0, 60.0]), []
    for dt in seconds:
        site = AltAz(obstime=Time(e.mjd.to_numpy(), format="mjd", scale="utc") + dt * u.s, location=APO,
                     pressure=720 * u.hPa, temperature=5 * u.deg_C, relative_humidity=0.3, obswl=0.62 * u.um)  # fmt: skip
        z = 1 / np.cos(
            np.pi / 2 - SkyCoord(e.ra0.to_numpy() * u.deg, e.dec0.to_numpy() * u.deg).transform_to(site).alt.rad
        )
        computed.append(z - 0.0018167 * (z - 1) - 0.002875 * (z - 1) ** 2 - 0.0008083 * (z - 1) ** 3)
    slope = (computed[2] - computed[0]) / 120
    late = (e.airmass.to_numpy() - computed[1]) / slope
    print(f"\ndates: SDSS's tabulated airmass is matched {np.median(late):+.1f} s from our mid-exposure times "
          f"(median of {len(e)} frames; TAI taken for UTC would give about 33 s)")  # fmt: skip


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
    print(f"\none affine per frame, (x, y) -> (xi east, eta north); {100 * (~s.keep).mean():.2f}% of detections clipped\n"
          f"  matrix (arcsec/px), median: {np.median(jac, axis=0).round(6).tolist()}\n"
          f"  parity: det < 0 in {(det < 0).sum():,d} of {len(det):,d} frames (x points north, y points east)\n"
          f"  scale: {scale[1]:.6f} arcsec/px (5-95% of frames: {scale[0]:.6f} to {scale[2]:.6f})\n"
          f"  rms residual of stars with sx, sy < {SMALL} px, 5/50/95% of frames: along {spread(rms[:, 0])}, "
          f"across {spread(rms[:, 1])}, per coordinate {spread(np.sqrt((rms**2).mean(axis=1)))} mas")  # fmt: skip


def report_static(s: SimpleNamespace) -> None:
    """The mean residual against column, fitted in turn with the affines so that neither hides part of the other."""
    s.cell = (s.e.ccd.to_numpy()[s.frame] - 1) * BINS + np.minimum((s.d.x // (2048 / BINS)).astype(int), BINS - 1)
    static = np.zeros((6 * BINS, 2))
    for _ in range(5):
        _, s.res, s.keep = affine(s, s.gaia - static[s.cell])
        static += column_means(s, s.res, s.small & s.keep)
    profile = without_line(static)
    show = [0, 4, 8, 12, 16, 20, 24, 28, 31]
    print("\nstatic distortion: mean residual of bright stars against colc, straight line removed, mas")
    for k, name in enumerate(("along ", "across")):
        print(f"  {name}  colc " + "".join(f"{(b + 0.5) * 2048 / BINS:6.0f}" for b in show) + "     rms")
        for ccd in range(6):
            values = "".join(f"{1e3 * profile[ccd, b, k]:6.0f}" for b in show)
            print(f"          ccd {ccd + 1}{values}  {1e3 * profile[ccd, :, k].std():6.1f}")
    late = s.e.mjd.to_numpy()[s.frame] > 53500
    change = without_line(
        column_means(s, s.res, s.small & s.keep & late) - column_means(s, s.res, s.small & s.keep & ~late)
    )
    rms = frame_rms(s, s.res, s.small & s.keep)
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
    expected = -np.sin(dec) * (744.5 * PIXEL) * (1024 * PIXEL) / 206264.8
    pairs = ", ".join(f"{k} {1e3 * v:+.0f} ({1e3 * expected[k]:+.0f})" for k, v in (table.a / table.b).items())
    print(
        f"\nprojection: x*y term along the scan, mas at a frame corner, measured (and expected at that Dec):\n  {pairs}"
    )


def report_colour(s: SimpleNamespace) -> None:
    colour, airmass = s.g.bp_rp.to_numpy(), s.e.airmass.to_numpy()[s.frame]
    use = s.small & s.keep & np.isfinite(colour)
    edges = [0.4, 0.8, 1.0, 1.4, 1.8, 2.2, 2.6, 3.2]
    print("\ncolour: mean residual of bright stars, static part removed, mas")
    print("  BP-RP " + "".join(f"{f'{a}-{b}':>9s}" for a, b in zip(edges[:-1], edges[1:], strict=True)))
    for k, name in enumerate(("along ", "across")):
        cells = [use & (colour >= a) & (colour < b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
        print(f"  {name}" + "".join(f"{1e3 * s.res[c, k].mean():9.1f}" for c in cells))
    for label, pick in (("below 1.25", use & (airmass < 1.25)), ("above 1.40", use & (airmass > 1.40))):
        slope = [np.polyfit(colour[pick], s.res[pick, k], 1)[0] for k in range(2)]
        print(f"  slope at airmass {label}: {mas(slope[0])} along, {mas(slope[1])} across (mas per mag of BP-RP)")
    slopes = without_colour(s, s.res, use)[1]
    print(f"  slope run by run, 5/50/95% of runs: along {spread(slopes[:, 0])}, across {spread(slopes[:, 1])}")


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
        print(f"  {name:14s} {share:+.4f} +- {error:.4f}   ({use.sum():,d} detections of {len(sums):,d} stars)")


def report_repeats(s: SimpleNamespace) -> None:
    """How much of a bright star's residual is the same at every epoch?"""
    use = s.small & s.keep & s.g.bp_rp.notna().to_numpy()
    stars = pd.DataFrame(without_colour(s, s.res, use)[0]).groupby(s.d.star.to_numpy()[use])
    n, mean, var = stars.size(), stars.mean(), stars.var()
    many = n >= 40
    common = np.sqrt(np.maximum((mean[many] ** 2).mean() - var[many].div(n[many], axis=0).mean(), 0))
    print(f"\nrepeats: {many.sum():,d} bright stars with 40 measurements or more scatter by {mas(*np.sqrt(var[many].mean()))} mas "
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
    print(f"\nquoted errors: scatter of bright stars (r < 18) beyond them, one floor per frame, 5/50/95% of frames: along "
          f"{spread(np.sqrt(floor[enough, 0]))}, across {spread(np.sqrt(floor[enough, 1]))} mas\n"
          "  with that floor added, scatter / expected scatter (robust), static part removed\n"
          "    r mag   detections   along across   beyond 5 sigma    median errors (mas): centroid, Gaia at epoch")  # fmt: skip
    for lo, hi in ((14, 16), (16, 17), (17, 18), (18, 19), (19, 20), (20, 20.5), (20.5, 21), (21, 22)):
        m = enough[s.frame] & (mag >= lo) & (mag < hi)
        ratio = 1.4826 * np.median(z[m], axis=0)
        print(f"  {lo:4.1f}-{hi:4.1f} {m.sum():10,d}    {ratio[0]:.3f} {ratio[1]:.3f}   {100 * (z[m] > 5).any(axis=1).mean():10.2f}%"
              f"{1e3 * np.median(s.centroid[m]):27.1f} {1e3 * np.median(s.gaia_error[m]):8.1f}")  # fmt: skip


def report_magnitudes(s: SimpleNamespace) -> None:
    """A wrong match would usually be a star of the wrong brightness."""
    g, colour = s.g.phot_g_mean_mag.to_numpy(), s.g.bp_rp.to_numpy()
    known = np.isfinite(colour)
    colour = np.where(known, colour, 1.2)
    diff = s.d.mag.to_numpy() - g
    fit = known & (g > 15) & (g < 19)
    for _ in range(4):  # r - G as a smooth function of colour, ignoring frames taken through cloud
        curve = np.polyval(np.polyfit(colour[fit], diff[fit], 4), colour)
        fit = known & (g > 15) & (g < 19) & (np.abs(diff - curve) < 0.2)
    diff = diff - curve
    use = known & (g > 15) & (g < 19.5)
    zero = pd.Series(diff[use]).groupby(s.frame[use]).agg(["median", "size"])
    zero = zero["median"][zero["size"] >= 8]
    left = diff - pd.Series(s.frame).map(zero).to_numpy()
    wrong = [100 * np.nanmean(np.abs(left[known & (g >= lo) & (g < hi)]) > 0.75) for lo, hi in ((13, 19), (19, 20))]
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
    far = np.hypot(*(diff - np.nan_to_num(shift[s.frame])).T)
    print(f"\nthe survey's own ra, dec\n  rebuilt from x, y with the sdss_* columns, no colour term: median offset "
          f"{mas(*np.median(off, axis=0))} mas, 95% within {mas(np.percentile(np.abs(off), 95))}\n"
          f"  minus Gaia at epoch, median of each frame: {mas(*np.median(shift[good], axis=0))} mas (RA, Dec) with a frame-to-frame "
          f"scatter of {mas(robust(shift[good, 0]), robust(shift[good, 1]))},\n  except for {wrong.sum()} frames that are off by "
          f"0.5 to {np.hypot(*shift[wrong].T).max():.1f} arcsec: {s.e[wrong].groupby('run').size().to_dict()} (run: frames)\n"
          f"  separation of the matches after that offset: 99.9% within {np.percentile(far, 99.9):.2f} arcsec, largest "
          f"{far.max():.2f}")  # fmt: skip


def main() -> None:
    iers.conf.auto_download = False  # the tables that come with astropy cover these dates
    s = SimpleNamespace()
    s.d, s.e, s.r = (pd.read_parquet(DATA / f"{name}.parquet") for name in ("detections", "exposures", "reference"))
    s.frame = s.d.exposure.map(pd.Series(np.arange(len(s.e)), index=s.e.exposure)).to_numpy()
    s.run, s.seeing = s.e.run.to_numpy()[s.frame], s.e.seeing.to_numpy()[s.frame]
    s.small = ((s.d.sx < SMALL) & (s.d.sy < SMALL)).to_numpy()
    report_counts(s)
    report_dates(s)
    report_twins(s)
    add_gaia(s)
    s.centroid = PIXEL * np.c_[s.d.sy, s.d.sx]  # xi runs along y, eta along x
    s.sigma = np.sqrt((s.centroid**2 + s.gaia_error**2).mean(axis=1) + 0.03**2)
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
    ):
        report(s)


if __name__ == "__main__":
    main()
