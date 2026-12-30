#!/usr/bin/env python
"""SDSS Stripe 82 around the 19 sources of Lang, Hogg, Jester & Rix (2009): single-epoch z-band positions of each source and of the stars around it.

  python experiments/benchmark/fetch.py          resumable; what has arrived is a file in data/benchmark/raw/

The detections of a source, in all runs, come from the Stripe 82 database of the seventh data release, as for experiments/sdss: the runs of the supernova
survey are in no later one. The stars of the images in which it was found come from the object lists (tsObj) of the same release in the Data Archive
Server, about 2 MB for each image, of which a few columns are kept.
"""

import importlib.util
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[2]
# the queries of experiments/sdss, whose file has the name of this one
_spec = importlib.util.spec_from_file_location("sdss_fetch", ROOT / "experiments" / "sdss" / "fetch.py")
sdss = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sdss)

OUT = ROOT / "data" / "benchmark"
TABLE = Path(__file__).with_name("lang2009.tsv")
ARCHIVE = "https://das.sdss.org/imaging/{run}/{rerun}/calibChunks/{camcol}/tsObj-{run:06d}-{camcol}-{rerun}-{field:04d}.fit"
FAINTEST, WORKERS = 20.3, 3  # z magnitude of the stars; files at a time
NEAR = 8 / 3600  # deg around a source, for the source itself, of any brightness
SOURCE = "run rerun camcol field obj ra dec rowc_z colc_z rowcErr_z colcErr_z psfMag_z psfMagErr_z psfMag_i type nChild".split()


def sources():
    return pd.read_csv(TABLE, sep="\t", comment="#")


def detections(q):
    """All detections within 8 arcsec of the place of a source."""
    f = OUT / "raw" / f"source_{q.name}.csv"
    if not f.exists():
        columns = ", ".join(f"p.{c}" for c in SOURCE)
        w = f"p.ra between {q.ra - NEAR} and {q.ra + NEAR} and p.dec between {q.dec - NEAR} and {q.dec + NEAR} and p.nChild = 0 and p.psfMag_z < 22"
        t = sdss.sdss(f"select {columns}, f.mjd_z from PhotoObjAll p join Field f on p.fieldID = f.fieldID where {w}", [*SOURCE, "mjd_z"])
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")
        t.to_csv(part, index=False)
        part.rename(f)
        print(f"{q.name}: {len(t)} detections", flush=True)
    return pd.read_csv(f)


def on_track(s, q, radius=1.2):
    """The detections of the source itself: very red, and near the path that Lang et al. found. One in each run."""
    yr = (s.mjd_z - 53000) / 365.25
    dx = (s.ra - q.ra) * 3600 * np.cos(np.radians(q.dec)) - q.pmra * yr
    dy = (s.dec - q.dec) * 3600 - q.pmdec * yr
    s = s[(np.hypot(dx, dy) < radius) & (s.psfMag_i - s.psfMag_z > 1.0) & (s.rowcErr_z > 0) & (s.rowcErr_z < 0.6) & (s.colcErr_z < 0.6)]
    return s.sort_values("psfMagErr_z").drop_duplicates("run").sort_values("mjd_z")


def stars(job):
    """The clean stars of one image in the z band: the flags are those of experiments/sdss/fetch.py for the r band."""
    run, rerun, camcol, field = job
    f = OUT / "raw" / "stars" / f"{run:06d}_{camcol}_{field:04d}.parquet"
    if f.exists():
        return 0
    for k in range(40):  # the archive is there at one moment and gone at the next
        try:
            r = requests.get(ARCHIVE.format(run=run, rerun=rerun, camcol=camcol, field=field), timeout=(10, 120))
            r.raise_for_status()
            d = fits.open(io.BytesIO(r.content))[1].data
            break
        except (requests.RequestException, OSError) as e:
            if getattr(getattr(e, "response", None), "status_code", 0) == 404:
                print(f"{f.stem}: not in the archive", flush=True)
                return None
            time.sleep(min(2 * 1.5**k, 30))
    else:
        return None
    z, flags = 4, d["flags"][:, 4]
    ok = (d["objc_type"] == 6) & (d["nchild"] == 0) & ((flags & 0x10000000) != 0) & ((flags & 0x000C00A4) == 0) & ((d["flags2"][:, z] & 0x8100) == 0) & (d["psfCounts"][:, z] < FAINTEST) & (d["rowcErr"][:, z] > 0)
    t = pd.DataFrame({k: np.asarray(v[ok], float) for k, v in dict(ra=d["ra"], dec=d["dec"], rowc_z=d["rowc"][:, z], colc_z=d["colc"][:, z], rowcErr_z=d["rowcErr"][:, z], colcErr_z=d["colcErr"][:, z], psfMag_z=d["psfCounts"][:, z], psfMag_i=d["psfCounts"][:, 3]).items()})
    f.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(f, index=False)
    print(f"{f.stem}: {len(t)} stars, attempt {k + 1}", flush=True)
    return len(r.content)


def main():
    jobs, missing = [], []
    for q in sources().itertuples(index=False):
        if "stars" in sys.argv[1:] and not (OUT / "raw" / f"source_{q.name}.csv").exists():
            missing.append(q.name)
            continue
        jobs += [tuple(map(int, v)) for v in on_track(detections(q), q)[["run", "rerun", "camcol", "field"]].to_numpy()]
    t = time.time()
    with ThreadPoolExecutor(WORKERS) as p:
        n = list(p.map(stars, dict.fromkeys(jobs)))
    print(f"{len(n)} images, {n.count(None)} of them not found, {sum(v or 0 for v in n) / 1e6:.0f} MB in {time.time() - t:.0f} s; sources without detections so far: {missing}")


if __name__ == "__main__":
    main()
