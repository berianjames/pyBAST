"""The DECam fields of the experiments. The environment variable FIELD picks one; every script of this folder works on the field it names.

  E1      the DES supernova field E1: 60 to 300 s exposures, for a deep stack
  short   the DES calibration field SDSS J2300+0000: exposures of 14 to 31 s, about as long as a visit of Rubin

  C1 C2 E2 S1 S2 X1 X2    the other seven shallow supernova fields of DES, observed like E1: seven more deep stacks

All of them fall on the same two CCDs, in nearly every exposure, and were observed on more than 100 nights over seven years.
"""

import os
from math import cos, radians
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
# where DES pointed the telescope for its shallow supernova fields (deg). The patch around it is as large as in E1, and falls on the same two CCDs
POINTINGS = {"C1": (54.2743, -27.1116), "C2": (54.2743, -29.0884), "E2": (9.5000, -43.9980), "S1": (42.8200, 0.0000), "S2": (41.1944, -0.9884), "X1": (34.4757, -4.9295), "X2": (35.6645, -6.4121)}


def patch(ra, dec, width=0.1609, height=0.1675):
    """Box around a pointing: half its width on the sky and half its height, in degrees."""
    return round(ra - width / cos(radians(dec)), 4), round(ra + width / cos(radians(dec)), 4), round(dec + 0.0021 - height, 4), round(dec + 0.0021 + height, 4)


for _k, _at in POINTINGS.items():
    _FIELDS[_k] = dict(_FIELDS["E1"], data=f"deep/{_k}", results=f"deep/{_k}", gaia=_k, box=patch(*_at))
if NAME not in _FIELDS:
    raise SystemExit(f"FIELD={NAME}: use one of {', '.join(_FIELDS)}")
_f = _FIELDS[NAME]
DATA, RESULTS, BOX, EXPTIME, FAINTEST, TURBULENCE, FAMILY = ROOT / "data" / _f["data"], _f["results"], _f["box"], _f["exptime"], _f["faintest"], _f["turbulence"], _f["family"]
SPECTRA = ROOT / "data" / "gaia"
SOURCES, CHROMATIC = (SPECTRA / f"{_f['gaia']}_{x}.parquet" for x in ("sources", "chromatic"))
