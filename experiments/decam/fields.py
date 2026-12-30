"""The DECam fields of the experiments. The environment variable FIELD picks one; every script of this folder works on the field it names.

  E1      the DES supernova field E1: 60 to 300 s exposures, for a deep stack
  short   the DES calibration field SDSS J2300+0000: exposures of 14 to 31 s, about as long as a visit of Rubin

Both fall on the same two CCDs, in nearly every exposure, and were observed on about 200 nights over seven years.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = os.environ.get("FIELD", "E1")
_FIELDS = {
    # data: folder under data/; results: folder under experiments/results/; gaia: prefix of the files in data/gaia/; box: ra_min, ra_max, dec_min, dec_max
    # (deg) of the stars; exptime: s; faintest: limit in DES r of stars that are not in Gaia; turbulence: first guess of its size (arcsec); family: kernel of
    # the distortion. In short exposures turbulence dominates, and a curl-free kernel describes the known stars far better (log density +2003 +- 103)
    "E1": dict(data="decam4", results="decam", gaia="decam", box=(7.655, 8.095, -43.175, -42.840), exptime=(59, 301), faintest=23.75, turbulence=0.006, family="matern32"),
    "short": dict(data="short", results="short", gaia="short", box=(344.841, 345.163, -0.1665, 0.1685), exptime=(14, 31), faintest=22.75, turbulence=0.018, family="curlfree"),
}
if NAME not in _FIELDS:
    raise SystemExit(f"FIELD={NAME}: use one of {', '.join(_FIELDS)}")
_f = _FIELDS[NAME]
DATA, RESULTS, BOX, EXPTIME, FAINTEST, TURBULENCE, FAMILY = ROOT / "data" / _f["data"], _f["results"], _f["box"], _f["exptime"], _f["faintest"], _f["turbulence"], _f["family"]
SPECTRA = ROOT / "data" / "gaia"
SOURCES, CHROMATIC = (SPECTRA / f"{_f['gaia']}_{x}.parquet" for x in ("sources", "chromatic"))
