#!/usr/bin/env python
"""Build the dense DECam data set (docs/design.md format) from public catalogues.

One sky patch, the middle two CCDs of a field that DECam observed in g, r, i, z several
hundred times between 2012 and 2019, and matched to Gaia DR4. fields.py lists the fields:
the DES supernova field E1 and, with FIELD=short, a calibration field with short exposures.

    fetch.py tables   catalogue tables for the patch (DES classes, NSC objects, CCD list)
    fetch.py meas     single-exposure measurements, in resumable chunks
    fetch.py build    match to Gaia at each epoch, convert errors to pixels, write parquet
    fetch.py galaxies the same exposures' measurements of isolated galaxies, which do not move
    fetch.py verify   check the final files
    fetch.py clean    verify, then delete the folder raw/ of the field's data
    fetch.py all      everything except clean

Gaia is not queried: its rows are data/gaia/<field>_sources.parquet, from experiments/gaia/.
Every finished request is a file in raw/, named after a hash of its query, so any
step can be re-run after a failure and only fetches what is missing or has changed.
Anonymous access to Astro Data Lab, at most 3 requests at a time.
"""
import hashlib
import io
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import fields
import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body_barycentric
from astropy.time import Time
from astropy.utils import iers
from scipy.spatial import cKDTree

OUT = fields.DATA
RAW = OUT / "raw"
GAIA = fields.SOURCES  # DR4, positions at its ref_epoch, J2017.5

FIELD = fields.NAME
BOX = fields.BOX  # ra_min, ra_max, dec_min, dec_max (deg): stars
MARGIN = 0.010  # deg, for the catalogue tables, so matches near the edge are complete
BANDS = ("g", "r", "i", "z")
EXPTIME = fields.EXPTIME  # s
STAR_RMAX = fields.FAINTEST  # DES r (PSF) limit for stars that are not in Gaia
AUTO_I = (19, 25)  # DES i for which the coadd's MAG_AUTO is trusted; it is far too faint for saturated stars
MATCH = 0.5  # arcsec, Gaia match at the epoch of the exposure
EDGE = 30  # pixels: closer to a CCD edge, DECam positions are pulled by up to 0.2"
NX, NY = 2046, 4094  # size of a trimmed DECam CCD image
MIN_GAIA, MIN_STARS = 15, 40  # per CCD exposure
MIN_DET = 10  # CCD exposures, for a star that is not in Gaia
CHUNK, WORKERS = 40, 3
CELLS = 6  # the patch in 6 x 6 cells, for queries by position: many times faster per row than queries by object
GAL_R, GAL_APART, GAL_FAINTER = (18.0, 21.7), 5.0, 2.5  # DES r of the galaxies; no neighbour within so many arcsec that is less than so many mag fainter
CENTER = ((BOX[0] + BOX[1]) / 2, (BOX[2] + BOX[3]) / 2)  # of the patch, deg
LAT, LON, HEIGHT = -30.1697, -70.8065, 2207.0  # the Blanco telescope: deg, deg east, m

QUERY_URL = "https://datalab.noirlab.edu/query/query"
HEADERS = {"User-Agent": "python-requests", "X-DL-AuthToken": "anonymous.0.0.anon_access"}
AS = 3600.0
D2R = np.pi / 180.0

MEAS_COLS = (
    "measid,objectid,exposure,ccdnum,x,y,ra,dec,raerr,decerr,mag_auto,magerr_auto,"
    "asemierr,bsemierr,thetaerr,fwhm,flags"
)
CHIP_COLS = (
    "exposure,expnum,ccdnum,mjd,filter,exptime,airmass,ra,dec,nmeas,fwhm,rarms,decrms,"
    "ngaiamatch,depth95"
)
OBJ_COLS = "id,ra,dec,mjd,ndet,ndetg,ndetr,ndeti,ndetz,class_star"
DES_COLS = (
    "coadd_object_id,alphawin_j2000,deltawin_j2000,extended_class_coadd,extended_class_wavg,"
    + ",".join(f"wavg_mag_psf_{b},mag_auto_{b},flags_{b}" for b in "griz")
)


# ---------------------------------------------------------------- requests

def datalab(sql, timeout=300, tries=60):
    """Run one query, backing off while the service is busy. Returns CSV text."""
    for k in range(tries):
        try:
            r = requests.get(QUERY_URL, headers=HEADERS, timeout=timeout,
                             params={"sql": sql, "ofmt": "csv", "async": "False"})
            if r.status_code == 200 and not r.text.lstrip().lower().startswith("error"):
                return r.text
            why = f"HTTP {r.status_code}: {r.text.strip()[:120]!r}"
        except requests.RequestException as e:
            why = type(e).__name__
        wait = min(5 * 2**k, 60)
        print(f"  busy ({why}); retry in {wait} s", flush=True)
        time.sleep(wait)
    raise RuntimeError("Data Lab query failed: " + sql[:200])


def cached(name, sql, note="", fetch=True, keep=None):
    """Fetch a query once, to raw/<name>-<hash>.csv.gz; the file appears only when complete. ``keep``: which rows of the reply are worth keeping."""
    path = RAW / f"{name}-{hashlib.md5(sql.encode()).hexdigest()[:8]}.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    if not fetch:
        sys.exit(f"{path.name} is missing: run 'fetch.py meas' first")
    t = time.time()
    df = pd.read_csv(io.StringIO(datalab(sql)))
    if keep is not None:
        note, df = f"{note} {len(df)} rows before the choice of objects".strip(), df[keep(df)]
    tmp = path.with_suffix(".part")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)
    log(name, sql, len(df), note)
    print(f"{name}: {len(df)} rows in {time.time() - t:.0f} s", flush=True)
    return df


def log(name, sql, rows, note=""):
    with open(OUT / "queries.jsonl", "a") as f:
        f.write(json.dumps({"name": name, "utc": datetime.now(UTC).isoformat(" ", "seconds"),
                            "rows": rows, "note": note, "sql": sql}) + "\n")


def wide_box(margin=MARGIN):
    m = margin / np.cos(BOX[2] * D2R)
    return BOX[0] - m, BOX[1] + m, BOX[2] - margin, BOX[3] + margin


def box_sql(ra="ra", dec="dec", margin=MARGIN):
    a, b, c, d = wide_box(margin)
    return f"{ra} between {a:.5f} and {b:.5f} and {dec} between {c:.5f} and {d:.5f}"


# ---------------------------------------------------------------- tables

def gaia_table():
    """Gaia DR4 in the patch and its margin, all columns, from the file that is already on disk."""
    if not GAIA.exists():
        sys.exit(f"{GAIA} is missing: run experiments/gaia/dr4.py and chromatic.py first")
    g = pd.read_parquet(GAIA)
    a, b, c, d = wide_box()
    return g[g.ra.between(a, b) & g.dec.between(c, d)].sort_values("source_id").reset_index(drop=True)


def tables():
    RAW.mkdir(parents=True, exist_ok=True)
    g = gaia_table()
    des = cached("des", f"select {DES_COLS} from des_dr2.main where {box_sql()}")
    obj = cached("objects", f"select {OBJ_COLS} from nsc_dr2.object where {box_sql()}")
    bands = ",".join(f"'{b}'" for b in BANDS)
    # CCD centres up to half a CCD plus a dither outside the box
    chips = cached("chips", (
        f"select {CHIP_COLS} from nsc_dr2.chip where instrument='c4d' and filter in ({bands}) "
        f"and exptime between {EXPTIME[0]} and {EXPTIME[1]} "
        f"and {box_sql(margin=0.17)}"))
    return g, des, obj, chips


# ---------------------------------------------------------------- star list

def plane(ra, dec, ra0=CENTER[0], dec0=CENTER[1]):
    """Gnomonic projection to (xi east, eta north) in arcsec."""
    ra, dec = np.asarray(ra) * D2R, np.asarray(dec) * D2R
    a, d = ra - ra0 * D2R, dec0 * D2R
    c = np.sin(d) * np.sin(dec) + np.cos(d) * np.cos(dec) * np.cos(a)
    xi = np.cos(dec) * np.sin(a) / c
    eta = (np.cos(d) * np.sin(dec) - np.sin(d) * np.cos(dec) * np.cos(a)) / c
    return np.column_stack([xi, eta]) * AS / D2R


def at_epoch(g, mjd):
    """Gaia ra, dec (deg) at a UTC mjd, with proper motion and parallax where known."""
    t = Time(mjd, format="mjd", scale="utc")
    dt = t.tcb.jyear - g.ref_epoch.values
    e = get_body_barycentric("earth", t).xyz.to_value("au")
    a, d = g.ra.values * D2R, g.dec.values * D2R
    plx, pmra, pmdec = (np.nan_to_num(g[c].values) for c in ("parallax", "pmra", "pmdec"))
    dra = pmra * dt + plx * (e[0] * np.sin(a) - e[1] * np.cos(a))
    ddec = pmdec * dt + plx * ((e[0] * np.cos(a) + e[1] * np.sin(a)) * np.sin(d) - e[2] * np.cos(d))
    return g.ra.values + dra / np.cos(d) / (AS * 1e3), g.dec.values + ddec / (AS * 1e3)


def star_list(g, des, obj):
    """NSC object ids worth fetching, and what each one is.

    Stars are (a) every Gaia source and (b) DES DR2 high-confidence stars to r = STAR_RMAX.
    An NSC object belongs to a star if it lies within 1.2" of it (plus 4 yr of proper motion).
    Several objects can belong to one star, because NSC split fast movers and shredded some
    bright stars; `primary` is the one with the most detections, and names the star.
    """
    r = des.wavg_mag_psf_r.where(des.wavg_mag_psf_r.between(10, 30))
    good = (des.extended_class_coadd == 0) | \
        ((des.extended_class_coadd == 1) & (des.extended_class_wavg == 0))
    good &= r < STAR_RMAX
    s = des[good & (des[["flags_r", "flags_i"]].max(axis=1) < 4)].reset_index()
    po = plane(obj.ra, obj.dec)
    tree = cKDTree(po)
    owner = {}
    pm = np.nan_to_num(np.hypot(g.pmra, g.pmdec).values) / 1e3
    pg = plane(*at_epoch(g, 57200.0))
    for k, near in enumerate(tree.query_ball_point(pg, 1.2 + 4 * pm)):
        for j in near:
            owner.setdefault(j, ("gaia", k))
    ps = plane(s.alphawin_j2000, s.deltawin_j2000)
    dg, _ = cKDTree(pg).query(ps)
    for k, near in enumerate(tree.query_ball_point(ps, 1.2)):
        if dg[k] < 1.0:
            continue  # the Gaia source itself
        for j in near:
            owner.setdefault(j, ("des", k))
    rows = [(obj.id[j], kind, k, obj.ndet[j]) for j, (kind, k) in owner.items()]
    o = pd.DataFrame(rows, columns=["objectid", "kind", "k", "ndet"])
    o = o.sort_values(["kind", "k", "ndet"], ascending=[True, True, False]).reset_index(drop=True)
    o["primary"] = o.groupby(["kind", "k"]).objectid.transform("first")
    return o, s


def galaxy_list(des, obj):
    """Isolated galaxies of the DES coadd that NSC has as one object."""
    r = des.mag_auto_r.where(des.mag_auto_r.between(10, 30))
    good = (des.extended_class_coadd == 3) & r.between(*GAL_R) & (des[[f"flags_{b}" for b in BANDS]].max(axis=1) < 4)
    P, po = plane(des.alphawin_j2000, des.deltawin_j2000), plane(obj.ra, obj.dec)
    tree, nsc, rows = cKDTree(P), cKDTree(po), []
    for i in np.flatnonzero(good):
        near = [j for j in tree.query_ball_point(P[i], GAL_APART) if j != i and not r[j] > r[i] + GAL_FAINTER]
        mine = nsc.query_ball_point(P[i], 1.0)
        if not near and len(mine) == 1:
            rows.append(dict(objectid=obj.id[mine[0]], ra=des.alphawin_j2000[i], dec=des.deltawin_j2000[i], color=des.mag_auto_g[i] - des.mag_auto_i[i], **{b: des[f"mag_auto_{b}"][i] for b in BANDS}))
    return pd.DataFrame(rows).drop_duplicates("objectid", keep=False).reset_index(drop=True)


def by_position(ids, fetch):
    """All measurements of these objects on the two main CCDs, cell by cell of the patch."""
    ids, bands = set(ids), ",".join(f"'{b}'" for b in BANDS)
    tag = hashlib.md5(",".join(sorted(ids)).encode()).hexdigest()[:4]
    a, b, c, d = wide_box()
    ra, dec = np.linspace(a, b, CELLS + 1), np.linspace(c, d, CELLS + 1)

    def one(k):
        i, j = divmod(k, CELLS)
        return cached(f"cell_{k:02d}_{tag}", f"select {MEAS_COLS} from nsc_dr2.meas where ra between {ra[i]:.5f} and {ra[i + 1]:.5f} and dec between {dec[j]:.5f} and {dec[j + 1]:.5f} "
                      f"and ccdnum in (28,35) and filter in ({bands})", fetch=fetch, keep=lambda t: t.objectid.isin(ids))

    with ThreadPoolExecutor(WORKERS) as pool:
        return pd.concat(list(pool.map(one, range(CELLS**2))), ignore_index=True)


def measurements(o, fetch):
    """All g, r, i, z measurements of the listed NSC objects, in chunks of CHUNK objects."""
    if FIELD in fields.POINTINGS:  # with those of the galaxies, in one go
        _, des, obj, _ = tables()
        m = by_position(set(o.objectid) | set(galaxy_list(des, obj).objectid), fetch)
        return m[m.objectid.isin(o.objectid)].reset_index(drop=True)
    ids = sorted(o.objectid)
    parts = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)]
    bands = ",".join(f"'{b}'" for b in BANDS)

    def one(k):
        inlist = ",".join(f"'{i}'" for i in parts[k])
        return cached(f"meas_{k:03d}", f"select {MEAS_COLS} from nsc_dr2.meas "
                      f"where objectid in ({inlist}) and filter in ({bands})", fetch=fetch)

    with ThreadPoolExecutor(WORKERS) as pool:
        return pd.concat(list(pool.map(one, range(len(parts)))), ignore_index=True)


def meas():
    g, des, obj, _ = tables()
    o, _ = star_list(g, des, obj)
    print(f"{len(o)} NSC objects near {o.groupby(['kind', 'k']).ngroups} stars")
    print(f"{len(measurements(o, fetch=True))} measurements")


# ---------------------------------------------------------------- build

def galaxies():
    """Measurements of the galaxies in the exposures that build() kept: galaxies.parquet, one row per detection, and galaxy_list.parquet."""
    g, des, obj, chips = tables()
    q = galaxy_list(des, obj)
    ids = set(q.objectid) | (set(star_list(g, des, obj)[0].objectid) if FIELD in fields.POINTINGS else set())
    m = by_position(ids, fetch=True).drop_duplicates("measid")
    m = m[m.objectid.isin(q.objectid) & (m["flags"] & 7 == 0) & m.x.between(EDGE, NX - EDGE) & m.y.between(EDGE, NY - EDGE)]
    m = m[m.ra.between(*BOX[:2]) & m.dec.between(*BOX[2:])].assign(exposure=m.exposure + "-" + m.ccdnum.astype(str))
    x = pd.read_parquet(OUT / "exposures.parquet")
    m = m[m.exposure.isin(x.exposure)]
    out = []
    for exp, e in m.groupby("exposure", sort=True):
        if len(e) < 10:
            continue
        X = np.column_stack([np.ones(len(e)), e.x - e.x.mean(), e.y - e.y.mean()])
        J = np.linalg.lstsq(X, plane(e.ra, e.dec), rcond=None)[0][1:].T
        sx, sy, rho = pixel_errors(e, J)
        f = pd.DataFrame(dict(exposure=exp, galaxy=[nsc_star_id(i) for i in e.objectid], x=e.x.values, y=e.y.values, sx=sx, sy=sy, rho=rho, ra=e.ra.values, dec=e.dec.values, mag=e.mag_auto.values, fwhm=e.fwhm.values))
        out.append(f[np.isfinite(f.sx) & np.isfinite(f.sy) & ~f.duplicated("galaxy", keep=False)])
    d = pd.concat(out, ignore_index=True)
    q["galaxy"] = [nsc_star_id(i) for i in q.objectid]
    q = q[q.galaxy.isin(d.galaxy)].reset_index(drop=True)
    d.to_parquet(OUT / "galaxies.parquet", index=False, compression="zstd")
    q.to_parquet(OUT / "galaxy_list.parquet", index=False, compression="zstd")
    print(f"{FIELD}: {len(d)} detections of {len(q)} galaxies in {d.exposure.nunique()} CCD exposures")


def nsc_star_id(objectid):
    """'165118_193208' -> -1651180000193208: negative, reversible, the same in every exposure."""
    pix, num = objectid.split("_")
    return -(int(pix) * 10**10 + int(num))


def build():
    g, des, obj, chips = tables()
    o, s = star_list(g, des, obj)
    m = measurements(o, fetch=False).drop_duplicates("measid")
    left = {"measurements fetched": len(m)}  # detections that are left after each cut
    m = m.merge(o, on="objectid").merge(
        chips.rename(columns={"ra": "ra0", "dec": "dec0", "fwhm": "seeing"}),
        on=["exposure", "ccdnum"])
    left[f"in a {EXPTIME[0] + 1}-{EXPTIME[1] - 1} s exposure"] = len(m)
    listed = chips[chips.ccdnum == 28]
    kept = listed.exposure.isin(m.exposure[m.ccdnum == 28])
    m = m[(m["flags"] & 4) == 0]
    left["not saturated"] = len(m)
    m = m[m.ra.between(*BOX[:2]) & m.dec.between(*BOX[2:])]
    left["inside the patch"] = len(m)
    m = m[m.x.between(EDGE, NX - EDGE) & m.y.between(EDGE, NY - EDGE)]
    left[f"at least {EDGE} px from the CCD edges"] = len(m)

    # DES stars that are not in Gaia keep the NSC id; Gaia stars are matched epoch by epoch
    sr = plane(s.alphawin_j2000, s.deltawin_j2000)
    cs, cg, dg, ig = colours(g, des, s)
    gi, gcol = cs.color.values, cg.color.values
    # class 3 is a resolved galaxy, except for bright stars that saturate the DES coadds
    galaxy = (dg < 1.0) & (des.extended_class_coadd.values[ig] == 3) & (g.phot_g_mean_mag.values > 17)
    out, exps = [], []
    for (exp, ccd), e in m.groupby(["exposure", "ccdnum"], sort=True):
        c = e.iloc[0]
        mid = c.mjd + c.exptime / 2 / 86400  # NSC mjd is the start of the exposure
        pe = plane(e.ra, e.dec)
        star, dist, color = np.zeros(len(e), np.int64), np.full(len(e), np.inf), np.full(len(e), np.nan)
        pg = plane(*at_epoch(g, mid))
        tg, te = cKDTree(pg), cKDTree(pe)
        d, k = tg.query(pe, distance_upper_bound=MATCH)
        for i in np.flatnonzero(np.isfinite(d)):
            if te.query(pg[k[i]])[1] == i:  # mutual nearest neighbours
                star[i], dist[i], color[i] = g.source_id.values[k[i]], d[i], gcol[k[i]]
                if galaxy[k[i]]:
                    star[i] = 0
        for i in np.flatnonzero((e.kind == "des").values & ~np.isfinite(d)):
            q = e.k.values[i]
            star[i] = nsc_star_id(e.primary.values[i])
            dist[i], color[i] = np.hypot(*(pe[i] - sr[q])), gi[q]
        # local pixel scale matrix, from the survey's own positions
        X = np.column_stack([np.ones(len(e)), e.x - e.x.mean(), e.y - e.y.mean()])
        if len(e) < 10:
            continue
        J = np.linalg.lstsq(X, pe, rcond=None)[0][1:].T
        sx, sy, rho = pixel_errors(e, J)
        f = pd.DataFrame({
            "exposure": f"{exp}-{ccd}", "star": star, "x": e.x.values, "y": e.y.values,
            "sx": sx, "sy": sy, "rho": rho, "ra": e.ra.values, "dec": e.dec.values,
            "mag": e.mag_auto.values, "mag_err": e.magerr_auto.values, "color": color, "_d": dist})
        f = f[(f.star != 0) & np.isfinite(f.sx) & np.isfinite(f.sy)]
        f = f.sort_values("_d").drop_duplicates("star").sort_values("star")
        ng = int((f.star > 0).sum())
        ha, parang = sky_angles(mid, c.ra0, c.dec0)
        exps.append(dict(
            exposure=f"{exp}-{ccd}", parent=exp, ccd=int(ccd), field=FIELD, mjd=mid, band=c["filter"],
            exptime=float(c.exptime), ra0=c.ra0, dec0=c.dec0, airmass=c.airmass, seeing=c.seeing,
            ha=ha, parang=parang, expnum=int(c.expnum), n_star=len(f), n_gaia=ng, nsc_rarms=c.rarms, nsc_decrms=c.decrms,
            depth95=c.depth95))
        out.append(f.drop(columns="_d"))
    x = pd.DataFrame(exps)
    d = pd.concat(out, ignore_index=True)
    left["matched to a star"] = len(d)
    d = d[(d.star > 0) | (d.groupby("star").star.transform("size") >= MIN_DET)]
    left[f"in Gaia or seen >= {MIN_DET} times"] = len(d)
    images = {"with at least 10 measurements": len(x)}
    ok = (x.n_gaia >= MIN_GAIA) & (x.n_star >= MIN_STARS) & (x.nsc_rarms < 1) & (x.nsc_decrms < 1)
    x = x[ok].sort_values(["mjd", "ccd"]).reset_index(drop=True)
    d = d[d.exposure.isin(x.exposure)].reset_index(drop=True)
    n = d.groupby("exposure").star.agg(["size", lambda v: int((v > 0).sum())]).reindex(x.exposure)
    x["n_star"], x["n_gaia"] = n.iloc[:, 0].values, n.iloc[:, 1].values
    x.insert(x.columns.get_loc("parang") + 1, "tanz", tan_zenith(x.mjd.values))
    images[f"with >= {MIN_GAIA} Gaia stars, >= {MIN_STARS} stars and a valid NSC fit"] = len(x)
    left["in a CCD exposure that is kept"] = len(d)
    count = {"detections left after each cut": left, "CCD exposures left": images,
             "exposures listed for CCD 28": len(listed), "of these, with no measurement in NSC": int((~kept).sum())}
    inbox = g.ra.between(*BOX[:2]) & g.dec.between(*BOX[2:]) | g.source_id.isin(d.star)
    ref = g[inbox].reset_index(drop=True)
    own = o[o.kind == "des"].drop_duplicates("k")
    stars = pd.concat([
        pd.concat([g[["source_id", "ra", "dec"]].rename(columns={"source_id": "star"}), cg], axis=1),
        cs.iloc[own.k].assign(star=own.primary.map(nsc_star_id).values, ra=s.alphawin_j2000.values[own.k],
                              dec=s.deltawin_j2000.values[own.k])], ignore_index=True)
    stars = stars[stars.star.isin(d.star)].sort_values("star").reset_index(drop=True)
    stars["in_gaia"] = stars.star > 0
    d.to_parquet(OUT / "detections.parquet", index=False, compression="zstd")
    x.to_parquet(OUT / "exposures.parquet", index=False, compression="zstd")
    ref.to_parquet(OUT / "reference.parquet", index=False, compression="zstd")
    stars.to_parquet(OUT / "stars.parquet", index=False, compression="zstd")
    (OUT / "counts.json").write_text(json.dumps(count, indent=1))
    print(json.dumps(count, indent=1))
    verify()


def colours(g, des, s):
    """DES magnitudes and g-i for every star, so that Gaia and non-Gaia stars share one colour.

    g, r, i, z are the single-epoch PSF magnitude where DES has one, else the coadd's MAG_AUTO.
    `color` is g-i in PSF magnitudes; else in MAG_AUTO (red stars that are too faint in g for one
    exposure); else, for stars that saturate in DES, from Gaia BP-RP through a cubic fitted to this
    patch; else NaN. `color_from` says which.

    Returns this table for the rows of `s` and for the rows of `g`, and the distance (arcsec) and
    row of the DES object nearest to each Gaia source.
    """
    def ok(m):
        return m.where(m.between(10, 30))

    # The coadd masks the cores of saturated stars, which makes their MAG_AUTO magnitudes too faint
    faint = des.mag_auto_i.between(*AUTO_I)
    psf = pd.DataFrame({b: ok(des[f"wavg_mag_psf_{b}"]) for b in BANDS})
    auto = pd.DataFrame({b: ok(des[f"mag_auto_{b}"]).where(faint & (des[f"flags_{b}"] < 4)) for b in BANDS})
    c_psf, c_auto = psf["g"] - psf["i"], auto["g"] - auto["i"]
    t = psf.fillna(auto)
    t["color"] = c_psf.fillna(c_auto)
    t["color_from"] = np.select([c_psf.notna(), c_auto.notna()], ["psf", "auto"], "")

    d, i = cKDTree(plane(des.alphawin_j2000, des.deltawin_j2000)).query(plane(*at_epoch(g, 57200.0)))
    tg = t.iloc[i].reset_index(drop=True)
    tg.loc[d >= 1.0] = [np.nan] * 5 + [""]
    gcol, bp_rp = tg.color.values.copy(), g.bp_rp.values
    fit = g.phot_g_mean_mag.between(15.5, 20, inclusive="neither").values & np.isfinite(gcol) & np.isfinite(bp_rp)
    for _ in range(4):
        p = np.polyfit(bp_rp[fit], gcol[fit], 3)
        fit = fit & (np.abs(gcol - np.polyval(p, bp_rp)) < 0.3)
    by_gaia = ~np.isfinite(gcol) & (bp_rp >= bp_rp[fit].min()) & (bp_rp <= bp_rp[fit].max())
    tg.loc[by_gaia, "color"], tg.loc[by_gaia, "color_from"] = np.polyval(p, bp_rp[by_gaia]), "bp_rp"
    return t.loc[s["index"]].reset_index(drop=True), tg, d, i


def sky_angles(mjd, ra, dec, lat=LAT * D2R, lon=LON * D2R):
    """Hour angle and parallactic angle (north through east) at the Blanco telescope, deg."""
    era = 2 * np.pi * (0.779057273264 + 1.00273781191135448 * (mjd - 51544.5))
    ha = (era + lon - ra * D2R + np.pi) % (2 * np.pi) - np.pi
    q = np.arctan2(np.sin(ha), np.tan(lat) * np.cos(dec * D2R) - np.sin(dec * D2R) * np.cos(ha))
    return ha / D2R, q / D2R


def tan_zenith(mjd, ra=CENTER[0], dec=CENTER[1]):
    """Tangent of the true (not refracted) zenith distance at the Blanco telescope, at UTC mjds."""
    site = EarthLocation(lat=LAT * u.deg, lon=LON * u.deg, height=HEIGHT * u.m)
    with iers.conf.set_temp("auto_download", False):  # the Earth orientation that astropy ships will do
        sky = AltAz(obstime=Time(mjd, format="mjd", scale="utc"), location=site)
        return np.tan(SkyCoord(ra * u.deg, dec * u.deg).transform_to(sky).zen.rad)


def pixel_errors(e, J):
    """SExtractor's centroid error ellipse (sky axes, arcsec) as sx, sy, rho in pixels.

    NSC calls ERRA_WORLD, ERRB_WORLD and ERRTHETA_WORLD `asemierr`, `bsemierr` and `thetaerr`.
    The angle runs from east towards north. `raerr` is not used: it includes the CCD's fit rms.
    """
    a, b, t = e.asemierr.values, e.bsemierr.values, e.thetaerr.values * D2R
    c, s = np.cos(t), np.sin(t)
    C = np.empty((len(e), 2, 2))
    C[:, 0, 0] = (a * c) ** 2 + (b * s) ** 2
    C[:, 1, 1] = (a * s) ** 2 + (b * c) ** 2
    C[:, 0, 1] = C[:, 1, 0] = (a**2 - b**2) * s * c
    Ji = np.linalg.inv(J)
    P = Ji @ C @ Ji.T
    sx, sy = np.sqrt(P[:, 0, 0]), np.sqrt(P[:, 1, 1])
    return sx, sy, P[:, 0, 1] / (sx * sy)


# ---------------------------------------------------------------- verify

def verify():
    names = ("detections", "exposures", "reference", "stars")
    d, x, g, s = (pd.read_parquet(OUT / f"{n}.parquet") for n in names)
    assert list(d.columns) == ["exposure", "star", "x", "y", "sx", "sy", "rho", "ra", "dec",
                               "mag", "mag_err", "color"]
    assert not d.duplicated(["exposure", "star"]).any(), "a star appears twice in an exposure"
    assert x.exposure.is_unique and set(d.exposure) == set(x.exposure)
    assert not x.duplicated(["expnum", "ccd"]).any(), "one raw exposure appears under two names"
    assert g.source_id.is_unique and set(d.star[d.star > 0]) <= set(g.source_id)
    source = pd.read_parquet(GAIA).set_index("source_id")
    pd.testing.assert_frame_equal(g.set_index("source_id"), source.loc[g.source_id])  # every column, unchanged
    need = ["x", "y", "sx", "sy", "rho", "ra", "dec", "mag", "mag_err"]
    assert np.isfinite(d[need]).all().all() and (d.sx > 0).all() and (d.sy > 0).all()
    assert (d.rho.abs() < 1).all()
    assert d.x.between(EDGE, NX - EDGE).all() and d.y.between(EDGE, NY - EDGE).all()
    assert x.band.isin(BANDS).all() and x.exptime.between(*EXPTIME).all()
    assert s.star.is_unique and set(s.star) == set(d.star) and (s.in_gaia == s.star.isin(g.source_id)).all()
    assert d.groupby("star").color.nunique(dropna=False).max() == 1
    assert d.groupby("star").color.first().equals(s.set_index("star").color.rename_axis("star"))
    # the archive's airmass is that of the start of the exposure, to two decimals
    off = np.hypot(1, tan_zenith(x.mjd.values - x.exptime.values / 2 / 86400)) - x.airmass
    assert off.abs().max() < 0.05 and off.abs().median() < 0.005, off.describe()
    size = sum((OUT / f"{n}.parquet").stat().st_size for n in names)
    print(f"verified: {len(d)} detections of {d.star.nunique()} stars "
          f"({d.star[d.star > 0].nunique()} Gaia) in {len(x)} CCD exposures of {x.parent.nunique()} "
          f"exposures; {len(g)} Gaia rows; {size / 1e6:.1f} MB")


def clean():
    verify()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("removed", RAW)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step == "all":
        meas()
        build()
    else:
        {"tables": tables, "meas": meas, "build": build, "galaxies": galaxies, "verify": verify, "clean": clean}[step]()
