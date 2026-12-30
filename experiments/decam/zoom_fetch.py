"""One detector of many DECam exposures, from NOIRLab's image archive (public images; no login).

  python experiments/decam/zoom_fetch.py E1 11 g 5      field, detector, band, nights in a year: data/zoom/<field>_<exposure>_<band>_<detector>.fits.fz and a list of them
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from fields import POINTINGS

OUT = Path(__file__).resolve().parents[2] / "data" / "zoom"
API = "https://astroarchive.noirlab.edu/api/"
COLUMNS = ["md5sum", "archive_filename", "ra_center", "dec_center", "exposure", "ifilter", "dateobs_center", "proposal", "release_date"]
AT = {"E1": (7.8744, -43.0096), **POINTINGS}
NEAR, SHORTEST, UNTIL = 0.05, 60.0, "2026-12-29"  # deg from the usual pointing; s; released by
DEAD = "20131130", "20161228"  # detector 2 did not work between these nights and is missing in the files, so that all later ones move up by one


def listing(field):
    f = OUT / f"{field}_archive.csv"
    if not f.exists():
        ra, dec = AT[field]
        r = requests.post(API + "adv_search/find/?limit=20000&format=json", timeout=170, json={"outfields": COLUMNS, "search": [
            ["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"], ["ra_center", ra - NEAR, ra + NEAR], ["dec_center", dec - NEAR, dec + NEAR]]})
        r.raise_for_status()
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(r.json()[1:]).to_csv(f, index=False)
    return pd.read_csv(f)


def choose(d, band, per_year):
    """The longest exposure of a night, in its latest version, and up to ``per_year`` nights evenly spread over each year."""
    d = d.assign(name=d.archive_filename.str.split("/").str[-1], year=d.dateobs_center.str[:4].astype(int))
    d["raw"] = d.name.str[:17]
    d = d[d.name.str.contains("_ooi_") & (d.release_date <= UNTIL) & (d.ifilter.str[0] == band) & (d.exposure >= SHORTEST)]
    d["night"] = (pd.to_datetime(d.dateobs_center) - pd.Timedelta(hours=16)).dt.strftime("%Y%m%d")
    d = d.sort_values(["exposure", "name"]).drop_duplicates("raw", keep="last").drop_duplicates("night", keep="last").sort_values("night")
    return pd.concat([g.iloc[np.unique(np.linspace(0, len(g) - 1, min(per_year, len(g))).round().astype(int))] for _, g in d.groupby("year")])


def fetch(job):
    k, field, band, ccd = job
    f = OUT / f"{field}_{k.raw}_{band}_{ccd}.fits.fz"
    if f.exists():
        return "had"
    first = ccd - 1 if DEAD[0] < k.night < DEAD[1] and ccd > 2 else ccd
    for n in range(8):
        for h in (first, 2 * ccd - 1 - first):
            try:
                r = requests.get(f"{API}retrieve/{k.md5sum}/", params={"hdus": f"0,{h}"}, timeout=170)
                r.raise_for_status()
                part = f.with_suffix(f".{os.getpid()}.part")
                part.write_bytes(r.content)
                if fits.open(part)[1].header.get("CCDNUM") == ccd:
                    part.rename(f)
                    print(f.name, flush=True)
                    return "new"
            except (requests.RequestException, OSError, IndexError, TypeError) as e:
                print(k.raw, type(e).__name__, flush=True)
                time.sleep(min(5 * 2**n, 60))
                break
    return "failed"


def main(field, ccd, band, per_year):
    for k in range(6):
        try:
            pick, t = choose(listing(field), band, int(per_year)), time.time()
            break
        except requests.RequestException as e:
            print(field, type(e).__name__, flush=True)
            time.sleep(20 * (k + 1))
    pick.to_csv(OUT / f"{field}_{band}_{ccd}.csv", index=False)
    print(len(pick), "exposures", pick.groupby("year").size().to_dict(), flush=True)
    with ThreadPoolExecutor(5) as p:
        R = list(p.map(fetch, [(k, field, band, int(ccd)) for k in pick.itertuples()]))
    print({v: R.count(v) for v in sorted(set(R))}, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
