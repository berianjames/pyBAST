#!/usr/bin/env python
"""SDSS Stripe 82 around the 19 sources of Lang, Hogg, Jester & Rix (2009): single-epoch z-band positions of each source and of the stars around it.

  python experiments/benchmark/fetch.py          resumable; each reply of the server is a file in data/benchmark/raw/

The runs of the supernova survey are only in the database of the seventh data release for Stripe 82, as for experiments/sdss. Two requests at a time.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "sdss"))
import fetch as sdss

OUT = ROOT / "data" / "benchmark"
TABLE = Path(__file__).with_name("lang2009.tsv")
WIDE, TALL, FAINTEST = 0.13, 0.23, 20.3  # deg around a source: along the scan, and across it (the width of a camera column); z magnitude of the stars
NEAR = 8 / 3600  # deg around a source, for the source itself, of any brightness
SOURCE = "run rerun camcol field obj ra dec rowc_z colc_z rowcErr_z colcErr_z psfMag_z psfMagErr_z psfMag_i type nChild".split()
STAR = "run camcol field obj ra dec rowc_z colc_z rowcErr_z colcErr_z psfMag_z psfMagErr_z psfMag_i psfMag_r".split()
# as in experiments/sdss/fetch.py, for the flags of the z band
CLEAN = "p.type = 6 and p.nChild = 0 and (p.flags_z & 0x10000000) != 0 and (p.flags_z & 0x8100000c00a4) = 0"


def sources():
    return pd.read_csv(TABLE, sep="\t", comment="#")


def cached(name, sql, columns):
    f = OUT / "raw" / f"{name}.csv"
    if not f.exists():
        t = sdss.sdss(sql, columns)
        f.parent.mkdir(parents=True, exist_ok=True)
        part = f.with_suffix(".part")
        t.to_csv(part, index=False)
        part.rename(f)
        print(f"{name}: {len(t)} rows", flush=True)
    return pd.read_csv(f)


def query(columns, where):
    return "select " + ", ".join(f"p.{c}" for c in columns) + f", f.mjd_z from PhotoObjAll p join Field f on p.fieldID = f.fieldID where {where}"


def one(job):
    q, part = job
    if part == 0:
        w = f"p.ra between {q.ra - NEAR} and {q.ra + NEAR} and p.dec between {q.dec - NEAR} and {q.dec + NEAR} and p.nChild = 0 and p.psfMag_z < 22"
        return len(cached(f"source_{q.name}", query(SOURCE, w), [*SOURCE, "mjd_z"]))
    low, high = (q.dec - TALL, q.dec) if part == 1 else (q.dec, q.dec + TALL)
    w = f"p.ra between {q.ra - WIDE} and {q.ra + WIDE} and p.dec between {low} and {high} and p.psfMag_z < {FAINTEST} and {CLEAN}"
    return len(cached(f"stars{part}_{q.name}", query(STAR, w), [*STAR, "mjd_z"]))


def main():
    jobs = [(q, part) for q in sources().itertuples(index=False) for part in (0, 1, 2)]
    with ThreadPoolExecutor(2) as p:
        n = list(p.map(one, jobs))
    print(f"{len(jobs)} replies, {sum(n)} rows")


if __name__ == "__main__":
    main()
