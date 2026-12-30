#!/usr/bin/env python
"""Build the SDSS Stripe 82 data set: single-epoch r-band pixel positions of Gaia DR3 stars, ~70 epochs per patch of sky.

    .venv/bin/python experiments/stripe82/fetch.py frames gaia objects build     # then check.py, then:
    .venv/bin/python experiments/stripe82/fetch.py clean

Stages, in order. Every downloaded chunk is cached in data/stripe82/raw/, so a stage that is interrupted picks up where
it stopped.
  frames   scan geometry and the per-frame table (SDSS Stripe 82 database)
  gaia     every Gaia DR3 source in the area (ESA archive)
  objects  clean point sources in the frames that are used (SDSS Stripe 82 database)
  build    match, cut, and write detections / exposures / reference .parquet in the format of docs/design.md
  clean    delete data/stripe82/raw/ once the final files read back correctly

An exposure is one r-band frame, "run-camcol-field", 2048 (x = colc) by 1489 (y = rowc) pixels of 0.396".
See README.md beside this file for the queries, the cuts and what was found.
"""

from __future__ import annotations

import argparse
import io
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parents[2] / "data" / "stripe82"
RAW = OUT / "raw"

# The runs of the 2005-2007 supernova survey are only in the DR7-era Stripe 82 database; DR8 and later leave them out.
SDSS_URL = "https://skyserver.sdss.org/stripe82/en/tools/search/x_sql.asp"
GAIA_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
WORKERS = 4  # simultaneous requests, at most
MIN_INTERVAL = 1.0  # seconds between the starts of two requests
SDSS_ROW_LIMIT = 100_000

RA_MIN, RA_MAX, BLOCK = 340.0, 346.0, 0.5  # deg; patches are BLOCK wide in RA
COADD_RUNS = (106, 206)
R_LIMIT = 22.0  # no Gaia star with G < 21 is lost here: at most 0.05% of the matches are fainter
MATCH_ARCSEC = 1.0
OFFSET_SEARCH = 15.0  # arcsec, for the error of the survey's own calibration of a frame
MIN_STARS = 10  # frames with fewer matched stars are dropped

NROW, NCOL = 1489, 2048
EXPTIME = 53.907456  # s, the time a star takes to cross the 2048 rows of the CCD
ROW_TIME = EXPTIME / 2048  # s per row
CENTRE_ROW, CENTRE_COL = NROW / 2, NCOL / 2

FIELD_COLUMNS = (
    "run rerun camcol field mjd_r a_r b_r c_r d_r e_r f_r dRow0_r dRow1_r dRow2_r dRow3_r dCol0_r dCol1_r dCol2_r dCol3_r "
    "csRow_r csCol_r ccRow_r ccCol_r riCut_r airmass_r psfWidth_r quality"
).split()
OBJECT_COLUMNS = (
    "camcol field obj rowc_r colc_r rowcErr_r colcErr_r ra dec psfMag_r psfMagErr_r psfMag_g psfMagErr_g "
    "psfMag_i psfMagErr_i"
).split()
GAIA_COLUMNS = (
    "source_id ra dec ref_epoch parallax pmra pmdec ra_error dec_error parallax_error pmra_error pmdec_error "
    "ra_dec_corr ra_parallax_corr ra_pmra_corr ra_pmdec_corr dec_parallax_corr dec_pmra_corr dec_pmdec_corr "
    "parallax_pmra_corr parallax_pmdec_corr pmra_pmdec_corr phot_g_mean_mag bp_rp ruwe astrometric_params_solved"
).split()

# Clean point sources in the r band. In words: final (deblended, not BRIGHT) objects of type star, detected in the
# unbinned image (BINNED1), with none of EDGE, PEAKCENTER, NOPROFILE, SATURATED, NOTCHECKED, PSF_FLUX_INTERP,
# BAD_COUNTS_ERROR; DEBLEND_NOPEAK only if the magnitude error is small; not INTERP_CENTER together with COSMIC_RAY.
CLEAN = (
    "p.type = 6 and p.nChild = 0 and p.psfMag_r < {r_limit} "
    "and (p.flags_r & 0x10000000) != 0 and (p.flags_r & 0x8100000c00a4) = 0 "
    "and ((p.flags_r & 0x400000000000) = 0 or p.psfMagErr_r <= 0.2) "
    "and ((p.flags_r & 0x100000000000) = 0 or (p.flags_r & 0x1000) = 0)"
)

SEGMENT_SQL = "select run, rerun, camCol as camcol, strip, node, incl from Segment order by run, camCol"
FIELD_SQL = (
    "select "
    + ", ".join("str(f.mjd_r, 18, 9) as mjd_r" if c == "mjd_r" else f"f.{c}" for c in FIELD_COLUMNS)
    + " from Field f where f.camcol = {camcol} and f.a_r between {lo} and {hi} order by f.run, f.field"
)
OBJECT_SQL = (
    "select "
    + ", ".join(f"p.{c}" for c in OBJECT_COLUMNS)
    + ", count(*) over() as ntot from PhotoObjAll p where p.run = {run} and p.camcol in ({camcols}) "
    + "and p.field in ({fields}) and "
    + CLEAN.format(r_limit=R_LIMIT)
)
GAIA_WHERE = "FROM gaiadr3.gaia_source WHERE ra >= {lo:.4f} AND ra < {hi:.4f} AND dec BETWEEN -1.32 AND 1.32"


# ---------------------------------------------------------------- downloading


_clock, _last = threading.Lock(), [0.0]


def request(method: str, url: str, **kwargs) -> str:
    """One polite request: rate limited, retried with growing pauses when the server is busy."""
    pause = 5.0
    for _ in range(14):
        with _clock:
            time.sleep(max(0.0, _last[0] + MIN_INTERVAL - time.monotonic()))
            _last[0] = time.monotonic()
        try:
            reply = requests.request(method, url, timeout=300, **kwargs)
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
    text = request("GET", SDSS_URL, params={"cmd": sql, "format": "csv"})
    if "SQL returned the following error" in text or not text.startswith(columns[0] + ","):
        raise RuntimeError(f"SDSS query failed: {text[:600]}")
    table = pd.read_csv(io.StringIO(text))
    if list(table.columns) != columns or len(table) >= SDSS_ROW_LIMIT:
        raise RuntimeError(f"SDSS reply is not what was asked for: {len(table)} rows, columns {list(table.columns)}")
    return table


def gaia(adql: str) -> pd.DataFrame:
    data = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    return pd.read_csv(io.StringIO(request("POST", GAIA_URL, data=data)))


def cached(name: str, make) -> pd.DataFrame:
    """Return raw/<name>.csv.gz, downloading it first if it is not there. Written whole or not at all."""
    path = RAW / f"{name}.csv.gz"
    if not path.exists():
        table = make()
        RAW.mkdir(parents=True, exist_ok=True)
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


def fetch_gaia() -> None:
    """All DR3 sources, whatever their quality: the poor ones are needed to recognise ambiguous matches."""
    edges = np.arange(RA_MIN - 0.02, RA_MAX + 0.02, 0.5)
    slices = list(zip(edges, np.append(edges[1:], RA_MAX + 0.02), strict=True))

    def one(k: int) -> int:
        where = GAIA_WHERE.format(lo=slices[k][0], hi=slices[k][1])
        return len(cached(f"gaia_{k:02d}", lambda: gaia(f"SELECT {', '.join(GAIA_COLUMNS)} {where}")))

    with ThreadPoolExecutor(WORKERS) as pool:
        got = sum(pool.map(one, range(len(slices))))
    where = GAIA_WHERE.format(lo=slices[0][0], hi=slices[-1][1])
    want = int(cached("gaia_count", lambda: gaia(f"SELECT COUNT(*) AS n {where}")).n.iloc[0])
    if got != want:
        raise RuntimeError(f"Gaia slices hold {got} sources, the archive counts {want}")
    print(f"gaia: {got} sources, the same as the archive's own count")


def fetch_objects() -> None:
    frames = used_frames()
    jobs = []
    for run, group in frames.groupby("run"):
        fields = ",".join(map(str, sorted(group.field_number.unique())))
        for part, camcols in (("a", "1,2,3"), ("b", "4,5,6")):  # halves, to stay under the server's 4 MB reply limit
            jobs.append((f"objects_{run:04d}{part}", OBJECT_SQL.format(run=run, camcols=camcols, fields=fields)))

    def one(job: tuple[str, str]) -> int:
        def make() -> pd.DataFrame:
            table = sdss(job[1], [*OBJECT_COLUMNS, "ntot"])
            if len(table) and len(table) != table.ntot.iloc[0]:
                raise RuntimeError(f"{job[0]}: {len(table)} rows arrived, the server counted {table.ntot.iloc[0]}")
            return table.drop(columns="ntot")

        return len(cached(job[0], make))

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


def used_frames() -> pd.DataFrame:
    """Frames that lie wholly inside one patch.

    A patch is one CCD column of one strip in one 0.5 deg block of RA. N-strip runs are used in the even blocks and
    S-strip runs in the odd ones: camera columns of the same strip are 12' apart, and columns of the other strip (which
    overlap them by 1') are never used in the same block. So no star can belong to two patches.
    """
    fields = pd.concat([pd.read_csv(RAW / f"field_{c}.csv.gz") for c in range(1, 7)], ignore_index=True)
    segments = pd.read_csv(RAW / "segment.csv.gz")
    f = fields.merge(segments, on=["run", "rerun", "camcol"], validate="many_to_one")
    f = f[~f.run.isin(COADD_RUNS)].rename(columns={"field": "field_number"})
    f["strip"] = f.strip.map({0: "S", 1: "N"})

    corner_ra = []
    for row, col in ((0, 0), (0, NCOL), (NROW, 0), (NROW, NCOL)):
        mu, nu = f.a_r + f.b_r * row + f.c_r * col, f.d_r + f.e_r * row + f.f_r * col
        corner_ra.append(great_circle_to_sky(mu, nu, f.node, f.incl)[0])
    first = np.floor((np.min(corner_ra, axis=0) - RA_MIN) / BLOCK)
    last = np.floor((np.max(corner_ra, axis=0) - RA_MIN) / BLOCK)
    inside = (first == last) & (first >= 0) & (first < round((RA_MAX - RA_MIN) / BLOCK))
    keep = inside & (first % 2 == np.where(f.strip == "N", 0, 1))
    f = f[keep].copy()
    f["field"] = [f"{s}{c}_{RA_MIN + BLOCK * b:.1f}" for s, c, b in zip(f.strip, f.camcol, first[keep], strict=True)]

    mu = f.a_r + f.b_r * CENTRE_ROW + f.c_r * CENTRE_COL
    nu = f.d_r + f.e_r * CENTRE_ROW + f.f_r * CENTRE_COL
    f["ra0"], f["dec0"] = great_circle_to_sky(mu, nu, f.node, f.incl)
    f["exposure"] = [f"{r}-{c}-{n}" for r, c, n in zip(f.run, f.camcol, f.field_number, strict=True)]
    if f.exposure.duplicated().any():
        raise RuntimeError("the same frame appears twice")
    # mjd_r is TAI when row 0 was read out, which ends the exposure of row 0. A star in row r is exposed for EXPTIME
    # before row r is read. This gives the middle of the exposure for the central row, in UTC.
    middle = f.mjd_r + (CENTRE_ROW * ROW_TIME - EXPTIME / 2) / 86400
    f["mjd"] = Time(middle.to_numpy(), format="mjd", scale="tai").utc.mjd
    return f.sort_values(["run", "camcol", "field_number"]).reset_index(drop=True)


def star_positions(ref: pd.DataFrame, mjd_utc: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaia positions (deg) moved to one date with proper motion and parallax; stars without them stay at J2016.0."""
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
    ref = np.flatnonzero(((stars.astrometric_params_solved > 3) & (stars.phot_g_mean_mag < 20.5)).to_numpy())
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


def build() -> None:
    frames = used_frames()
    stars = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("gaia_[0-9]*.csv.gz"))], ignore_index=True)
    if stars.source_id.duplicated().any():
        raise RuntimeError("duplicate Gaia sources")
    good = (stars.astrometric_params_solved > 3) & (stars.ruwe < 1.4) & (stars.phot_g_mean_mag < 21)
    count = {"frames inside patches": len(frames), "Gaia DR3 sources in the area": len(stars)}
    count["  5- or 6-parameter, ruwe < 1.4, G < 21"] = int(good.sum())

    parts, offsets, tally = [], [], np.zeros(4, int)
    for run, group in frames.groupby("run"):
        objects = pd.concat([pd.read_csv(RAW / f"objects_{run:04d}{part}.csv.gz") for part in "ab"], ignore_index=True)
        objects = objects.merge(
            group[["camcol", "field_number", "exposure"]],
            left_on=["camcol", "field"],
            right_on=["camcol", "field_number"],
        )
        # All frames of a run in this area are taken within half an hour, so one date serves for matching. Within 1.3 deg
        # of the equator, RA and Dec are a flat grid to 3 parts in 10^4.
        sky = 3600 * np.column_stack(star_positions(stars, group.mjd.mean()))
        offsets.append(survey_offsets(objects, stars, sky))
        found, star, ambiguous = match_run(objects, sky, offsets[-1])
        matched = objects.iloc[found]
        usable = (matched.colcErr_r > 0) & (matched.rowcErr_r > 0)
        keep = good.to_numpy()[star] & usable.to_numpy()
        tally += (len(objects), ambiguous, len(matched), keep.sum())
        m = matched[keep]
        colour = m.psfMag_g - m.psfMag_i
        noisy = ~(np.hypot(m.psfMagErr_g, m.psfMagErr_i) < 0.5)
        parts.append(
            pd.DataFrame(
                {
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
            )
        )
    detections = pd.concat(parts, ignore_index=True)
    names = (
        "clean SDSS point sources",
        "  dropped: ambiguous match",
        '  matched one-to-one within 1"',
        "  and Gaia cuts",
    )
    count.update(zip(names, map(int, tally), strict=True))

    # Safety net for the promise that patches share no star (there should be nothing to drop).
    patch = detections.exposure.map(frames.set_index("exposure").field)
    shared = patch.groupby(detections.star).transform("nunique") > 1
    count["  detections of stars seen in two patches (dropped)"] = int(shared.sum())
    detections = detections[~shared]

    per_frame = detections.exposure.value_counts()
    enough = per_frame.index[per_frame >= MIN_STARS]
    count[f"  frames with fewer than {MIN_STARS} stars (dropped)"] = len(frames) - len(enough)
    detections = detections[detections.exposure.isin(enough)]
    frames = frames[frames.exposure.isin(enough)]

    exposures = pd.DataFrame(
        {
            "exposure": frames.exposure,
            "field": frames.field,
            "mjd": frames.mjd,
            "band": "r",
            "exptime": EXPTIME,
            "ra0": frames.ra0,
            "dec0": frames.dec0,
            "airmass": frames.airmass_r,
            "seeing": frames.psfWidth_r,
            "ccd": frames.camcol,
            "run": frames.run,
            "strip": frames.strip,
            "field_number": frames.field_number,
            "quality": frames.quality,
        }
    )
    # The SDSS astrometric solution of the frame, so that `ra, dec` can be rebuilt from `x, y` (see the README).
    for c in "abcdef":
        exposures[f"sdss_{c}"] = frames[f"{c}_r"]
    for axis in ("Row", "Col"):
        for k in range(4):
            exposures[f"sdss_d{axis.lower()}{k}"] = frames[f"d{axis}{k}_r"]
        exposures[f"sdss_cs{axis.lower()}"] = frames[f"cs{axis}_r"]
    exposures = exposures.join(pd.concat(offsets), on="exposure")
    exposures["n_stars"] = exposures.exposure.map(per_frame)

    reference = stars[stars.source_id.isin(detections.star.unique())].sort_values("source_id")
    order = exposures.exposure.reset_index(drop=True)
    rank = detections.exposure.map(pd.Series(order.index, index=order))
    detections = detections.assign(rank=rank).sort_values(["rank", "star"]).drop(columns="rank")
    for name, table in (("detections", detections), ("exposures", exposures), ("reference", reference)):
        table.reset_index(drop=True).to_parquet(OUT / f"{name}.parquet", index=False, compression="zstd")
        count[f"rows in {name}.parquet"] = len(table)
    count["patches"] = exposures.field.nunique()
    count["runs"] = exposures.run.nunique()
    count['frames whose survey calibration is off by more than 0.5"'] = int(
        (np.hypot(exposures.survey_dra, exposures.survey_ddec) > 0.5).sum()
    )
    print("\n".join(f"{k:<55s}{v:>10,d}" for k, v in count.items()))


def clean() -> None:
    """Delete the raw chunks, after making sure the final files are complete and consistent."""
    d, e, r = (pd.read_parquet(OUT / f"{n}.parquet") for n in ("detections", "exposures", "reference"))
    if not (set(d.exposure) == set(e.exposure) and set(d.star) == set(r.source_id) and len(d) > 0):
        raise RuntimeError("the final files do not agree with each other; keeping the raw chunks")
    size = sum(p.stat().st_size for p in RAW.glob("*"))
    shutil.rmtree(RAW)
    print(f"deleted {size / 1e6:.0f} MB of raw chunks")


STAGES = {"frames": fetch_frames, "gaia": fetch_gaia, "objects": fetch_objects, "build": build, "clean": clean}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=STAGES)
    for stage in parser.parse_args().stages:
        begin = time.monotonic()
        STAGES[stage]()
        print(f"{stage}: done in {time.monotonic() - begin:.0f} s", flush=True)
