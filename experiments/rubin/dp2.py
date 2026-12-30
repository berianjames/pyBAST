"""The real visits of Rubin's Data Preview 2 to the two DECam fields: the queries, ready to run by someone with an account on the Rubin Science Platform.

E1 lies in the ELAIS-S1 deep field, which Data Preview 2 observed in 799 visits on 62 nights within 192 days (between April 2025 and January 2026). The field with short
exposures is close to the ecliptic, which its wide survey follows, and may be in it. DECam observed both between 2012 and 2019, so that the two cameras
together span more than twelve years.

The catalogs are proprietary until December 2028. Holders of Rubin data rights may use them and publish results, but the tables must not be passed on: they
belong in data/, which is not part of the repository. The queries have been checked against the published table descriptions (sdm-schemas.lsst.io/dp2.html,
2026-12-16), not yet against the service, which was offline when they were written (2026-12-29).

  python experiments/rubin/dp2.py             print the queries, for the Portal of https://data.lsst.cloud
  from dp2 import fetch; fetch("E1")          in a notebook there: writes dp2_E1_sources.parquet and so on, to be copied to data/rubin/
  python experiments/rubin/dp2.py count       what the files in data/rubin/ hold
"""

import sys
from pathlib import Path

FIELDS = {"E1": (7.875, -43.0075, 0.24), "short": (345.002, 0.001, 0.24)}  # ra, dec, radius (deg), wide enough for the box of each field
LEAST = 15  # S/N: fainter detections say little about a visit
SOURCES = """SELECT s.sourceId, s.visit, s.detector, s.band, s.x, s.y, s.xErr, s.yErr, s.ra, s.dec, s.raErr, s.decErr, s.ra_dec_Cov,
  s.psfFlux, s.psfFluxErr, s.extendedness, s.ixx, s.iyy, s.ixy, s.ixxPSF, s.iyyPSF, s.ixyPSF
FROM dp2.Source AS s
WHERE CONTAINS(POINT('ICRS', s.ra, s.dec), CIRCLE('ICRS', {ra}, {dec}, {radius})) = 1
  AND s.psfFlux > {least} * s.psfFluxErr AND s.sky_source = 0 AND s.deblend_nChild = 0
  AND s.centroid_flag = 0 AND s.psfFlux_flag = 0 AND s.pixelFlags_saturatedCenter = 0 AND s.pixelFlags_edge = 0"""
VISITS = """SELECT v.visit, v.band, v.ra, v.dec, v.skyRotation, v.airmass, v.zenithDistance, v.azimuth, v.expTime, v.expMidptMJD
FROM dp2.Visit AS v
WHERE CONTAINS(POINT('ICRS', v.ra, v.dec), CIRCLE('ICRS', {ra}, {dec}, 2.1)) = 1"""
MOTIONS = """SELECT *
FROM dp2.IsolatedStarStellarMotions AS m
WHERE CONTAINS(POINT('ICRS', m.ra, m.dec), CIRCLE('ICRS', {ra}, {dec}, {radius})) = 1"""  # what the pipeline itself finds, to be compared with


def queries(field):
    ra, dec, radius = FIELDS[field]
    return {k: q.format(ra=ra, dec=dec, radius=radius, least=LEAST) for k, q in dict(visits=VISITS, sources=SOURCES, motions=MOTIONS).items()}


def fetch(field, where="."):
    """Run the queries on the platform, one after the other."""
    from lsst.rsp import RSPDiscovery

    service = RSPDiscovery("dp2").get_tap_client()
    for name, sql in queries(field).items():
        job = service.submit_job(sql)
        job.run()
        job.wait(phases=["COMPLETED", "ERROR"])
        if job.phase == "ERROR":
            job.raise_if_error()
        t = job.fetch_result().to_table().to_pandas()
        t.to_parquet(Path(where) / f"dp2_{field}_{name}.parquet", index=False)
        print(f"{field} {name}: {len(t)} rows")
        job.delete()


def count():
    import pandas as pd

    for f in FIELDS:
        p = Path(__file__).resolve().parents[2] / "data" / "rubin" / f"dp2_{f}_sources.parquet"
        if not p.exists():
            print(f"{f}: {p.name} is not there")
            continue
        s, v = pd.read_parquet(p), pd.read_parquet(p.with_name(f"dp2_{f}_visits.parquet")).set_index("visit")
        v = v.loc[v.index.intersection(s.visit.unique())]
        print(f"{f}: {len(s)} detections in {len(v)} visits on {(v.expMidptMJD - 0.7).astype(int).nunique()} nights, {v.expMidptMJD.max() - v.expMidptMJD.min():.0f} days; {v.band.value_counts().to_dict()}")


if __name__ == "__main__":
    if sys.argv[1:] == ["count"]:
        count()
    else:
        for f in FIELDS:
            for k, q in queries(f).items():
                print(f"-- {f}, {k}\n{q}\n")
