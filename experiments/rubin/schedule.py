"""The visits that Rubin's official simulated schedule makes to a place on the sky in ten years.

The schedule is a public file of the survey-strategy team (736 MB); only the visits that contain the place are kept.

  python experiments/rubin/schedule.py <baseline_v5.3.7_10yrs.db>     data/rubin/visits.parquet and experiments/results/rubin/schedule.json
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import record

from pybast import refraction

URL = "https://s3df.slac.stanford.edu/data/rubin/sim-data/sims_featureScheduler_runs5.3/baseline/baseline_v5.3.7_10yrs.db"
OUT = record.ROOT / "data" / "rubin"
RA, DEC = 345.002, 0.001  # the middle of the DECam field with short exposures (experiments/decam/fields.py)
RADIUS = 1.75  # deg: of the field of view
SITE = (-30.2446, -70.7494)  # Cerro Pachon: latitude, longitude east
COLUMNS = dict(observationStartMJD="start", band="band", visitExposureTime="exptime", airmass="airmass", seeingFwhmEff="fwhm", fiveSigmaDepth="m5", rotSkyPos="rotation", night="night", scheduler_note="note", fieldRA="ra", fieldDec="dec")


def main(path):
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    v = pd.read_sql(f"select {', '.join(f'{a} as {b}' for a, b in COLUMNS.items())} from observations where abs(fieldDec - {DEC}) < {RADIUS + 0.1}", db)
    a, d, d0 = np.radians(v.ra - RA), np.radians(v.dec), np.radians(DEC)
    v = v[np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a) > np.cos(np.radians(RADIUS))].sort_values("start").reset_index(drop=True)
    v["mjd"] = v.start + v.exptime / 2 / 86400
    v["tanz"], v["q"] = refraction.zenith(RA, DEC, v.mjd.to_numpy(), *SITE)
    assert np.abs(np.hypot(1, v.tanz) - v.airmass).median() < 0.02  # the schedule gives the airmass of the middle of its field of view
    deep = v.note.fillna("").str.contains("ddf", case=False)
    OUT.mkdir(parents=True, exist_ok=True)
    v[~deep].drop(columns=["note", "start"]).to_parquet(OUT / "visits.parquet", index=False)
    v = v[~deep]
    n = v.groupby("night").size()
    out = dict(url=URL, name=Path(path).name, ra=RA, dec=DEC, visits=len(v), deep=int(deep.sum()), nights=int(v.night.nunique()), years=float(np.ptp(v.mjd) / 365.25), by_band=v.band.value_counts().to_dict(), pairs=float((n == 2).mean()),
               fwhm=float(v.fwhm.median()), airmass=dict(zip(("p5", "median", "p95"), np.percentile(np.hypot(1, v.tanz), [5, 50, 95]), strict=True)), m5=v.groupby("band").m5.median().to_dict(), exptime=float(v.exptime.median()))
    print(out)
    record.save("rubin/schedule", out, [OUT / "visits.parquet"], dict(radius=RADIUS, sha256=record.sha256(path)))


if __name__ == "__main__":
    main(sys.argv[1])
