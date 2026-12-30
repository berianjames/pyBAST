#!/usr/bin/env python
"""Build the SDSS Stripe 82 data set: single-epoch r-band pixel positions of Gaia DR4 stars, ~70 epochs per patch of sky.

    .venv/bin/python experiments/gaia/dr4.py sources sdss             # first: every Gaia DR4 source in the area
    .venv/bin/python experiments/sdss/fetch.py frames objects build dwarfs   # then check.py; later, to free the disk:
    .venv/bin/python experiments/sdss/fetch.py clean

Stages, in order. Every downloaded chunk is cached in data/sdss/raw/, so a stage that is interrupted picks up where it
stopped.
  frames   scan geometry and the per-frame table (SDSS Stripe 82 database)
  objects  clean point sources in the frames that are used (SDSS Stripe 82 database)
  build    match, cut, and write detections / exposures / reference .parquet in the format of docs/design.md, and
           cuts.json with what every cut removed
  dwarfs   the same for every frame that holds one of the fast white dwarfs, in a patch or not, as dwarf_*.parquet and
           dwarf_cuts.json; downloads the frames that are not on disk yet
  clean    delete data/sdss/raw/ once the final files read back correctly

An exposure is one r-band frame, "run-camcol-field", 2048 (x = colc) by 1489 (y = rowc) pixels of 0.396".
See README.md beside this file for the queries, the cuts and what was found.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import EarthLocation, HADec, SkyCoord, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parents[2] / "data" / "sdss"
RAW = OUT / "raw"
GAIA = OUT.parent / "gaia" / "sdss_sources.parquet"

# The runs of the 2005-2007 supernova survey are only in the DR7-era Stripe 82 database; DR8 and later leave them out.
SDSS_URL = "https://skyserver.sdss.org/stripe82/en/tools/search/x_sql.asp"
WORKERS = 4  # simultaneous requests, at most
MIN_INTERVAL = 1.0  # seconds between the starts of two requests
SDSS_ROW_LIMIT = 100_000

RA_MIN, RA_MAX, BLOCK = 340.0, 346.0, 0.5  # deg; patches are BLOCK wide in RA
COADD_RUNS = (106, 206)
R_LIMIT = 22.0  # costs 0.1% of the matches with G < 21, all of them faint red stars
G_LIMIT, RUWE_LIMIT = 21.0, 1.4
MATCH_ARCSEC = 1.0
OFFSET_SEARCH = 15.0  # arcsec, for the error of the survey's own calibration of a frame
MIN_STARS = 10  # frames with fewer matched stars are dropped

# White dwarfs in Gaia DR4: parallax over error above 5, below the main sequence in the color-magnitude diagram (kinds() in experiments/gaia/chromatic.py), proper motion above 100 mas/yr, 340 < RA < 346, |Dec| < 1.29.
DWARFS = (
    2651505207011569152,
    2650215312368206976,
    2654423998066862464,
    2653414337154467200,
    2650863985573885568,
    2650889617938853504,
    2653645788647249408,
    2651755105388951552,
    2653083216651266688,
    2654447362688530432,
    2650240532416751104,
)

NROW, NCOL, PIXEL = 1489, 2048, 0.396  # rows, columns, arcsec
EXPTIME = 53.907456  # s, the time a star takes to cross the 2048 rows of the CCD
ROW_TIME = EXPTIME / 2048  # s per row
CENTRE_ROW, CENTRE_COL = NROW / 2, NCOL / 2
APO = EarthLocation(lon=-105.8203 * u.deg, lat=32.7803 * u.deg)  # the height does not matter without refraction

FIELD_COLUMNS = (
    "run rerun camcol field mjd_r a_r b_r c_r d_r e_r f_r dRow0_r dRow1_r dRow2_r dRow3_r dCol0_r dCol1_r dCol2_r dCol3_r "
    "csRow_r csCol_r ccRow_r ccCol_r riCut_r airmass_r psfWidth_r quality"
).split()
OBJECT_COLUMNS = (
    "camcol field obj rowc_r colc_r rowcErr_r colcErr_r ra dec psfMag_r psfMagErr_r psfMag_g psfMagErr_g "
    "psfMag_i psfMagErr_i psfMag_u psfMagErr_u psfMag_z psfMagErr_z"
).split()
SHORT = {"mjd_r": "18, 9"} | {f"psfMag{e}_{b}": "7, 3" for b in "uz" for e in ("", "Err")}  # str() with so many digits

# Clean point sources in the r band. In words: final (deblended, not BRIGHT) objects of type star, detected in the
# unbinned image (BINNED1), with none of EDGE, PEAKCENTER, NOPROFILE, SATURATED, NOTCHECKED, PSF_FLUX_INTERP,
# BAD_COUNTS_ERROR; DEBLEND_NOPEAK only if the magnitude error is small; not INTERP_CENTER together with COSMIC_RAY.
CLEAN = (
    "p.type = 6 and p.nChild = 0 and p.psfMag_r < {r_limit} "
    "and (p.flags_r & 0x10000000) != 0 and (p.flags_r & 0x8100000c00a4) = 0 "
    "and ((p.flags_r & 0x400000000000) = 0 or p.psfMagErr_r <= 0.2) "
    "and ((p.flags_r & 0x100000000000) = 0 or (p.flags_r & 0x1000) = 0)"
)


def select(table: str, columns: list[str]) -> str:
    return ", ".join(f"str({table}.{c}, {SHORT[c]}) as {c}" if c in SHORT else f"{table}.{c}" for c in columns)


SEGMENT_SQL = "select run, rerun, camCol as camcol, strip, node, incl from Segment order by run, camCol"
FIELD_SQL = (
    f"select {select('f', FIELD_COLUMNS)} from Field f "
    "where f.camcol = {camcol} and f.a_r between {lo} and {hi} order by f.run, f.field"
)
OBJECT_SQL = (
    f"select {select('p', OBJECT_COLUMNS)}, count(*) over() as ntot from PhotoObjAll p "
    "where p.run = {run} and {frames} and " + CLEAN.format(r_limit=R_LIMIT)
)


# ---------------------------------------------------------------- downloading


_clock, _last = threading.Lock(), [0.0]


def request(url: str, **kwargs) -> str:
    """One polite request: rate limited, retried with growing pauses when the server is busy."""
    pause = 5.0
    for _ in range(14):
        with _clock:
            time.sleep(max(0.0, _last[0] + MIN_INTERVAL - time.monotonic()))
            _last[0] = time.monotonic()
        try:
            reply = requests.get(url, timeout=(10, 300), **kwargs)
            if reply.status_code == 200:
                return reply.text
            problem = f"HTTP {reply.status_code}"
            if 400 <= reply.status_code < 500 and reply.status_code not in (408, 429):  # asking again will not help
                raise RuntimeError(f"{problem} from {url}: {reply.text[:600]}")
        except requests.RequestException as error:
            problem = type(error).__name__
        print(f"  {problem}, retrying in {pause:.0f} s", flush=True)
        time.sleep(pause)
        pause = min(2 * pause, 120.0)
    raise RuntimeError(f"gave up on {url}")


def sdss(sql: str, columns: list[str]) -> pd.DataFrame:
    """Run one query on the Stripe 82 database. It reports errors as text in a normal reply, so check for them."""
    text = request(SDSS_URL, params={"cmd": sql, "format": "csv"})
    if "SQL returned the following error" in text or not text.startswith(columns[0] + ","):
        raise RuntimeError(f"SDSS query failed: {text[:600]}")
    table = pd.read_csv(io.StringIO(text), na_values=["*" * 7])  # str() writes stars for a number that does not fit
    if list(table.columns) != columns or len(table) >= SDSS_ROW_LIMIT:
        raise RuntimeError(f"SDSS reply is not what was asked for: {len(table)} rows, columns {list(table.columns)}")
    return table


def cached(name: str, make) -> pd.DataFrame:
    """Return raw/<name>.csv.gz, downloading it first if it is not there. Written whole or not at all."""
    path = RAW / f"{name}.csv.gz"
    if not path.exists():
        table = make()
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        table.to_csv(partial, index=False, compression="gzip")
        partial.rename(path)
        print(f"  {name}: {len(table)} rows", flush=True)
    return pd.read_csv(path)


def fetch_frames() -> None:
    cached("segment", lambda: sdss(SEGMENT_SQL, ["run", "rerun", "camcol", "strip", "node", "incl"]))
    for camcol in range(1, 7):
        sql = FIELD_SQL.format(camcol=camcol, lo=RA_MIN - 0.2, hi=RA_MAX)
        cached(f"field_{camcol}", lambda sql=sql: sdss(sql, FIELD_COLUMNS))


def fetch_objects() -> None:
    jobs = []
    for run, group in used_frames()[0].groupby("run"):
        fields = ",".join(map(str, sorted(group.field_number.unique())))
        for part, camcols in (("a", "1,2,3"), ("b", "4,5,6")):  # halves, to stay under the server's 4 MB reply limit
            jobs.append((f"objects_{run:04d}{part}", run, f"p.camcol in ({camcols}) and p.field in ({fields})"))
    fetch_chunks(jobs)


def fetch_chunks(jobs: list[tuple[str, int, str]]) -> None:
    """The clean point sources of each (file name, run, frames in SQL) that is not on disk yet."""

    def one(job: tuple[str, int, str]) -> int:
        name, run, frames = job

        def make() -> pd.DataFrame:
            table = sdss(OBJECT_SQL.format(run=run, frames=frames), [*OBJECT_COLUMNS, "ntot"])
            if len(table) and len(table) != table.ntot.iloc[0]:
                raise RuntimeError(f"{name}: {len(table)} rows arrived, the server counted {table.ntot.iloc[0]}")
            return table.drop(columns="ntot")

        return len(cached(name, make))

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = sum(pool.map(one, jobs))
    print(f"objects: {rows} clean point sources from {len(jobs)} queries")


# ---------------------------------------------------------------- geometry


def great_circle_to_sky(mu, nu, node, incl):
    """SDSS scan coordinates to J2000 RA, Dec (deg). Stripe 82 runs along the equator, so this is nearly the identity."""
    m, v, i = np.radians(mu - node), np.radians(nu), np.radians(incl)
    x = np.cos(m) * np.cos(v)
    y = np.sin(m) * np.cos(v) * np.cos(i) - np.sin(v) * np.sin(i)
    z = np.sin(m) * np.cos(v) * np.sin(i) + np.sin(v) * np.cos(i)
    return (np.degrees(np.arctan2(y, x)) + node) % 360, np.degrees(np.arcsin(z))


def all_frames() -> tuple[pd.DataFrame, dict]:
    """Every r-band frame of the area but those of the coadds, with its centre and date; and how many there are.

    `field` is made of the strip, the camera column and the start of the 0.5 deg block of RA that holds the centre.
    """
    fields = pd.concat([pd.read_csv(RAW / f"field_{c}.csv.gz") for c in range(1, 7)], ignore_index=True)
    segments = pd.read_csv(RAW / "segment.csv.gz")
    f = fields.merge(segments, on=["run", "rerun", "camcol"], validate="many_to_one")
    count = {"frames_in_area_with_coadds": len(f), "runs_in_area_with_coadds": f.run.nunique()}
    f = f[~f.run.isin(COADD_RUNS)].rename(columns={"field": "field_number"})
    count |= {"frames_in_area": len(f), "runs_in_area": f.run.nunique()}
    f["strip"] = f.strip.map({0: "S", 1: "N"})
    mu = f.a_r + f.b_r * CENTRE_ROW + f.c_r * CENTRE_COL
    nu = f.d_r + f.e_r * CENTRE_ROW + f.f_r * CENTRE_COL
    f["ra0"], f["dec0"] = great_circle_to_sky(mu, nu, f.node, f.incl)
    block = RA_MIN + BLOCK * np.floor((f.ra0 - RA_MIN) / BLOCK)
    f["field"] = [f"{s}{c}_{b:.1f}" for s, c, b in zip(f.strip, f.camcol, block, strict=True)]
    f["exposure"] = [f"{r}-{c}-{n}" for r, c, n in zip(f.run, f.camcol, f.field_number, strict=True)]
    if f.exposure.duplicated().any():
        raise RuntimeError("the same frame appears twice")
    # mjd_r is TAI when row 0 was read out, which ends the exposure of row 0. A star in row r is exposed for EXPTIME
    # before row r is read. This gives the middle of the exposure for the central row, in UTC.
    middle = f.mjd_r + (CENTRE_ROW * ROW_TIME - EXPTIME / 2) / 86400
    f["mjd"] = Time(middle.to_numpy(), format="mjd", scale="tai").utc.mjd
    return f.sort_values(["run", "camcol", "field_number"]).reset_index(drop=True), count


def used_frames() -> tuple[pd.DataFrame, dict]:
    """Frames that lie wholly inside one patch, and how many there were before.

    A patch is one CCD column of one strip in one 0.5 deg block of RA. N-strip runs are used in the even blocks and
    S-strip runs in the odd ones: camera columns of the same strip are 12' apart, and columns of the other strip (which
    overlap them by 1') are never used in the same block. So no star can belong to two patches.
    """
    f, count = all_frames()
    corner_ra = []
    for row, col in ((0, 0), (0, NCOL), (NROW, 0), (NROW, NCOL)):
        mu, nu = f.a_r + f.b_r * row + f.c_r * col, f.d_r + f.e_r * row + f.f_r * col
        corner_ra.append(great_circle_to_sky(mu, nu, f.node, f.incl)[0])
    first = np.floor((np.min(corner_ra, axis=0) - RA_MIN) / BLOCK)
    last = np.floor((np.max(corner_ra, axis=0) - RA_MIN) / BLOCK)
    inside = (first == last) & (first >= 0) & (first < round((RA_MAX - RA_MIN) / BLOCK))
    f = f[inside & (first % 2 == np.where(f.strip == "N", 0, 1))].reset_index(drop=True)
    count["frames_inside_patches"] = len(f)
    return f, count


def frames_with(targets: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Every pair of a frame and a star of `targets` that lies in it, with the star moved to the date of the run.

    A frame is flat in RA and Dec: x points north and y east, to better than a pixel.
    """
    pairs = []
    for _, group in frames.groupby("run"):
        for star, ra, dec in zip(targets.source_id, *star_positions(targets, group.mjd.mean()), strict=True):
            x = CENTRE_COL + 3600 / PIXEL * (dec - group.dec0)
            y = CENTRE_ROW + 3600 / PIXEL * (ra - group.ra0) * np.cos(np.radians(dec))
            inside = x.between(0, NCOL) & y.between(0, NROW)
            pairs.append(pd.DataFrame({"exposure": group.exposure[inside], "dwarf": star}))
    return pd.concat(pairs, ignore_index=True)


def pointing(mjd_utc, ra, dec) -> pd.DataFrame:
    """Hour angle and parallactic angle (deg), and tangent of the zenith distance, for J2000 positions seen from APO.

    The hour angle is positive west of the meridian. The parallactic angle is the direction to the zenith, from north
    through east. The zenith distance is the geometric one: refraction would make it smaller by 42" tan z.
    """
    iers.conf.auto_download = False  # the tables that come with astropy cover these dates
    here = HADec(obstime=Time(mjd_utc, format="mjd", scale="utc"), location=APO)
    star = SkyCoord(ra * u.deg, dec * u.deg).transform_to(here)
    h, d, lat = star.ha.rad, star.dec.rad, APO.lat.rad
    cos_z = np.sin(lat) * np.sin(d) + np.cos(lat) * np.cos(d) * np.cos(h)
    q = np.arctan2(np.cos(lat) * np.sin(h), np.sin(lat) * np.cos(d) - np.cos(lat) * np.sin(d) * np.cos(h))
    return pd.DataFrame({"ha": np.degrees(h), "parang": np.degrees(q), "tanz": np.sqrt(1 - cos_z**2) / cos_z})


def star_positions(ref: pd.DataFrame, mjd_utc: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaia positions (deg) moved from their reference epoch to one date with proper motion and parallax.

    Sources without a motion stay where they are."""
    t = Time(mjd_utc, format="mjd", scale="utc")
    years = t.tcb.jyear - ref.ref_epoch.to_numpy()
    x, y, z = get_body_barycentric("earth", t).xyz.to_value("au")
    ra, dec = np.radians(ref.ra.to_numpy()), np.radians(ref.dec.to_numpy())
    p_ra = x * np.sin(ra) - y * np.cos(ra)
    p_dec = (x * np.cos(ra) + y * np.sin(ra)) * np.sin(dec) - z * np.cos(dec)
    pmra, pmdec, parallax = (ref[c].fillna(0).to_numpy() for c in ("pmra", "pmdec", "parallax"))
    d_ra = (pmra * years + parallax * p_ra) / np.cos(dec)
    d_dec = pmdec * years + parallax * p_dec
    return ref.ra.to_numpy() + d_ra / 3.6e6, ref.dec.to_numpy() + d_dec / 3.6e6


# ---------------------------------------------------------------- matching and output


def pairs_within(a: np.ndarray, b: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Indices of all pairs (a, b) closer than radius."""
    hits = cKDTree(b).query_ball_point(a, radius)
    size = np.fromiter(map(len, hits), int, len(hits))
    return np.repeat(np.arange(len(a)), size), np.fromiter((j for h in hits for j in h), int, size.sum())


def survey_offsets(objects: pd.DataFrame, stars: pd.DataFrame, sky: np.ndarray) -> pd.DataFrame:
    """SDSS position minus Gaia position for each frame, arcsec: the error of the survey's own calibration.

    It is about 0.1" for nearly every frame, but run 5759 is wrong by up to 6", too much for a 1" match. Every pair of a
    bright object and a bright Gaia star within OFFSET_SEARCH votes; the offset with the most votes within 0.3" wins. It
    needs five votes and half of the frame's bright objects, otherwise it is NaN.
    """
    bright = objects[objects.psfMag_r < 20.5]
    ref = np.flatnonzero((stars.pmra.notna() & (stars.phot_g_mean_mag < 20.5)).to_numpy())
    seen = 3600 * bright[["ra", "dec"]].to_numpy()
    i, j = pairs_within(seen, sky[ref], OFFSET_SEARCH)
    difference = seen[i] - sky[ref[j]]
    exposure, number = bright.exposure.to_numpy(), bright.exposure.value_counts()
    offsets = {}
    for name, k in pd.Series(range(len(i))).groupby(exposure[i]):
        v = difference[k.to_numpy()]
        near = cKDTree(v).query_ball_point(v, 0.3)
        votes = max(near, key=len)
        offsets[name] = np.median(v[votes], axis=0) if len(votes) >= max(5, number[name] / 2) else (np.nan, np.nan)
    return pd.DataFrame.from_dict(offsets, orient="index", columns=["survey_dra", "survey_ddec"])


def match_run(objects: pd.DataFrame, sky: np.ndarray, offsets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """One-to-one matches within 1", after taking out the offset of each frame. Returns object and star indices.

    A pair is kept only if neither side has a second candidate in the same frame. `sky` holds every Gaia source, so a
    detection with two sources inside 1" is dropped even if one of them is too poor to be used.
    """
    seen = 3600 * objects[["ra", "dec"]].to_numpy() - offsets.reindex(objects.exposure).fillna(0).to_numpy()
    i, j = pairs_within(seen, sky, MATCH_ARCSEC)
    pairs = pd.DataFrame({"object": i, "exposure": objects.exposure.to_numpy()[i], "star": j})
    single = ~pairs.duplicated("object", keep=False) & ~pairs.duplicated(["exposure", "star"], keep=False)
    return i[single], j[single], pairs.object[~single].nunique()


def star_cuts(stars: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """The first cut that each Gaia source fails, as an index into the names; -1 for the stars that are used."""
    cuts = {
        "no_proper_motion": stars.pmra.isna(),
        "no_ruwe": stars.ruwe.isna(),  # where gaia_source does not hold the single-star solution
        "high_ruwe": stars.ruwe >= RUWE_LIMIT,
        "too_faint": stars.phot_g_mean_mag >= G_LIMIT,
    }
    failed = np.column_stack(list(cuts.values()))
    return list(cuts), np.where(failed.any(axis=1), failed.argmax(axis=1), -1)


def gaia_sources() -> pd.DataFrame:
    stars = pd.read_parquet(GAIA)
    if stars.source_id.duplicated().any():
        raise RuntimeError("duplicate Gaia sources")
    return stars


def read_objects(run: int, frames: pd.DataFrame) -> pd.DataFrame:
    """The clean point sources of these frames of a run, from all chunks on disk that may hold some."""
    chunks = [
        RAW / f"objects_{run:04d}a.csv.gz",
        RAW / f"objects_{run:04d}b.csv.gz",
        RAW / f"dwarfs/objects_{run:04d}.csv.gz",
    ]
    objects = pd.concat([pd.read_csv(path) for path in chunks if path.exists()], ignore_index=True)
    objects = objects.drop_duplicates(["camcol", "field", "obj"])  # a few frames are in two chunks
    return objects.merge(
        frames[["camcol", "field_number", "exposure"]], left_on=["camcol", "field"], right_on=["camcol", "field_number"]
    )


def match(
    frames: pd.DataFrame, stars: pd.DataFrame, use: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    """All detections of the Gaia sources in `use` in these frames.

    Also returns the survey's offset of each frame, the number of matches of every Gaia source, used or not, and counts.
    """
    parts, offsets, matches = [], [], np.zeros(len(stars), int)
    tally, bad_centroids = np.zeros(3, int), 0
    for run, group in frames.groupby("run"):
        objects = read_objects(run, group)
        # All frames of a run in this area are taken within half an hour, so one date serves for matching. Within 1.3 deg
        # of the equator, RA and Dec are a flat grid to 3 parts in 10^4.
        sky = 3600 * np.column_stack(star_positions(stars, group.mjd.mean()))
        offsets.append(survey_offsets(objects, stars, sky))
        found, star, ambiguous = match_run(objects, sky, offsets[-1])
        np.add.at(matches, star, 1)
        tally += (len(objects), ambiguous, len(found))
        matched = objects.iloc[found]
        usable = ((matched.colcErr_r > 0) & (matched.rowcErr_r > 0)).to_numpy()
        bad_centroids += int((use[star] & ~usable).sum())
        keep = use[star] & usable
        m = matched[keep]
        colour = m.psfMag_g - m.psfMag_i
        noisy = ~(np.hypot(m.psfMagErr_g, m.psfMagErr_i) < 0.5)
        part = {
            "exposure": m.exposure,
            "star": stars.source_id.to_numpy()[star[keep]],
            "x": m.colc_r,
            "y": m.rowc_r,
            "sx": m.colcErr_r,
            "sy": m.rowcErr_r,
            "rho": 0.0,
            "ra": m.ra,
            "dec": m.dec,
            "mag": m.psfMag_r,
            "mag_err": m.psfMagErr_r,
            "color": colour.mask(noisy),
        }
        for b in "ugiz":  # the other four bands, from the same pass of the camera; SDSS writes -9999 for no measurement
            value, error = m[f"psfMag_{b}"], m[f"psfMagErr_{b}"]
            known = (value > 0) & (error > 0)
            part |= {f"mag_{b}": value.where(known).astype("f4"), f"mag_err_{b}": error.where(known).astype("f4")}
        parts.append(pd.DataFrame(part))
    count = {
        "clean_point_sources": int(tally[0]),
        "removed_ambiguous_detections": int(tally[1]),
        "removed_unmatched_detections": int(tally[0] - tally[1] - tally[2]),
        "matched_detections": int(tally[2]),
        "removed_bad_centroid_error_detections": bad_centroids,
    }
    return pd.concat(parts, ignore_index=True), pd.concat(offsets), matches, count


def tables(
    detections: pd.DataFrame, frames: pd.DataFrame, offsets: pd.DataFrame, stars: pd.DataFrame, count: dict
) -> list:
    """Detections, exposures and reference in their final form, without the frames that hold too few stars."""
    per_frame = detections.exposure.value_counts()
    enough = per_frame.index[per_frame >= MIN_STARS]
    final = detections[detections.exposure.isin(enough)]
    count["removed_frames_with_few_stars"] = len(frames) - len(enough)
    count["removed_frames_without_any_star"] = len(frames) - len(per_frame)
    count["removed_few_star_frame_detections"] = len(detections) - len(final)
    count["removed_few_star_frame_stars"] = detections.star.nunique() - final.star.nunique()
    frames = frames[frames.exposure.isin(enough)].reset_index(drop=True)

    exposures = pd.DataFrame(
        {
            "exposure": frames.exposure,
            "field": frames.field,
            "mjd": frames.mjd,
            "band": "r",
            "exptime": EXPTIME,
            "ra0": frames.ra0,
            "dec0": frames.dec0,
        }
    )
    exposures = exposures.join(pointing(frames.mjd.to_numpy(), frames.ra0.to_numpy(), frames.dec0.to_numpy()))
    for name, column in (("airmass", "airmass_r"), ("seeing", "psfWidth_r"), ("ccd", "camcol")):
        exposures[name] = frames[column]
    for name in ("run", "strip", "field_number", "quality"):
        exposures[name] = frames[name]
    # The SDSS astrometric solution of the frame, so that `ra, dec` can be rebuilt from `x, y` (see the README).
    for c in "abcdef":
        exposures[f"sdss_{c}"] = frames[f"{c}_r"]
    for axis in ("Row", "Col"):
        for k in range(4):
            exposures[f"sdss_d{axis.lower()}{k}"] = frames[f"d{axis}{k}_r"]
        exposures[f"sdss_cs{axis.lower()}"] = frames[f"cs{axis}_r"]
    exposures = exposures.join(offsets, on="exposure")
    exposures["n_stars"] = exposures.exposure.map(per_frame)

    reference = stars[stars.source_id.isin(final.star.unique())].sort_values("source_id")
    rank = final.exposure.map(pd.Series(exposures.index, index=exposures.exposure))
    final = final.assign(rank=rank).sort_values(["rank", "star"]).drop(columns="rank")
    count |= {"frames": len(exposures), "stars": len(reference), "detections": len(final)}
    return [final, exposures, reference]


def write(prefix: str, count: dict, detections: pd.DataFrame, exposures: pd.DataFrame, reference: pd.DataFrame) -> None:
    for name, table in (("detections", detections), ("exposures", exposures), ("reference", reference)):
        table.reset_index(drop=True).to_parquet(OUT / f"{prefix}{name}.parquet", index=False, compression="zstd")
    (OUT / f"{prefix}cuts.json").write_text(json.dumps(count, indent=1) + "\n")
    print("\n".join(f"{k:<45s}{v:>10,d}" for k, v in count.items()))


def build() -> None:
    frames, count = used_frames()
    stars = gaia_sources()
    names, cut = star_cuts(stars)
    count |= {"gaia_sources_in_area": len(stars), "gaia_sources_with_proper_motion": int(stars.pmra.notna().sum())}
    count["gaia_sources_after_cuts"] = int((cut < 0).sum())
    detections, offsets, matches, tally = match(frames, stars, cut < 0)
    count |= tally | {"matched_stars": int((matches > 0).sum())}
    for k, name in enumerate(names):
        count[f"removed_{name}_detections"] = int(matches[cut == k].sum())
        count[f"removed_{name}_stars"] = int((matches[cut == k] > 0).sum())

    # Safety net for the promise that patches share no star (there should be nothing to drop).
    patch = detections.exposure.map(frames.set_index("exposure").field)
    shared = patch.groupby(detections.star).transform("nunique") > 1
    count["removed_star_in_two_patches_detections"] = int(shared.sum())
    write("", count, *tables(detections[~shared], frames, offsets, stars, count))


def dwarfs() -> None:
    """The frames of any run and strip that hold a white dwarf of DWARFS, with all their stars, through the same steps."""
    stars, (frames, _) = gaia_sources(), all_frames()
    held = frames_with(stars.set_index("source_id").loc[list(DWARFS)].reset_index(), frames)
    frames = frames[frames.exposure.isin(held.exposure)].reset_index(drop=True)
    jobs = []
    for run, group in frames[~frames.exposure.isin(used_frames()[0].exposure)].groupby("run"):
        by_column = [(c, ",".join(map(str, sorted(g.field_number)))) for c, g in group.groupby("camcol")]
        where = " or ".join(f"p.camcol = {c} and p.field in ({fields})" for c, fields in by_column)
        jobs.append((f"dwarfs/objects_{run:04d}", run, f"({where})"))
    fetch_chunks(jobs)

    count = {"white_dwarfs": len(DWARFS), "frames_holding_a_white_dwarf": len(frames)}
    detections, offsets, _, tally = match(frames, stars, star_cuts(stars)[1] < 0)
    count |= tally
    detections, exposures, reference = tables(detections, frames, offsets, stars, count)
    # one row for each pair of a frame and the white dwarf it is for, in the order of the list and then of time
    exposures = exposures.merge(held, on="exposure")
    order = exposures.dwarf.map({star: k for k, star in enumerate(DWARFS)})
    exposures = exposures.assign(order=order).sort_values(["order", "mjd"]).drop(columns="order")
    write("dwarf_", count, detections, exposures, reference)


def clean() -> None:
    """Delete the raw chunks, after making sure the final files are complete and consistent."""
    for prefix in ("", "dwarf_"):
        d, e, r = (pd.read_parquet(OUT / f"{prefix}{n}.parquet") for n in ("detections", "exposures", "reference"))
        if not (set(d.exposure) == set(e.exposure) and set(d.star) == set(r.source_id) and len(d) > 0):
            raise RuntimeError("the final files do not agree with each other; keeping the raw chunks")
    size = sum(p.stat().st_size for p in RAW.rglob("*"))
    shutil.rmtree(RAW)
    print(f"deleted {size / 1e6:.0f} MB of raw chunks")


STAGES = {"frames": fetch_frames, "objects": fetch_objects, "build": build, "dwarfs": dwarfs, "clean": clean}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    for stage in parser.parse_args().stages:
        begin = time.monotonic()
        STAGES[stage]()
        print(f"{stage}: done in {time.monotonic() - begin:.0f} s", flush=True)
