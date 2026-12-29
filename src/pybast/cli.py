"""Command line: tie a list of pixel positions to a reference catalogue."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .hyper import Hyper
from .tie import tie_catalogs


def _table(path):
    from astropy.table import Table

    return Table.read(path)


def _hyper(path):
    if not path:
        return Hyper(amp=(0.02, 0.02), scale=(300.0, 300.0), jitter=(0.005, 0.005), amp_spread=0.5, p_out=0.02)
    plain = lambda v: tuple(plain(x) for x in v) if isinstance(v, list) else float(v) if isinstance(v, int) else v
    return Hyper(**{k: plain(v) for k, v in json.load(open(path)).items()})


def main(argv=None):
    p = argparse.ArgumentParser(prog="pybast", description="Tie pixel positions to a reference catalogue with honest errors.")
    p.add_argument("stars", help="table of matched reference stars: x, y, sx, sy (pixels) and Gaia-style ra, dec, parallax, pmra, pmdec and their _error columns")
    p.add_argument("targets", help="table of positions to transfer: x, y and optionally sx, sy (pixels)")
    p.add_argument("--mjd", type=float, required=True, help="epoch of the image")
    p.add_argument("--hyper", help="JSON file of hyperparameters (see pybast.Hyper); defaults suit a 1 min ground-based exposure")
    p.add_argument("--out", help="write the result here (format from the extension) instead of printing it")
    a = p.parse_args(argv)
    s, t = _table(a.stars), _table(a.targets)
    f = tie_catalogs(s["x"], s["y"], s["sx"], s["sy"], s, a.mjd, _hyper(a.hyper))
    zero = np.zeros(len(t))
    ra, dec, C = f.to_sky(t["x"], t["y"], t["sx"] if "sx" in t.colnames else zero, t["sy"] if "sy" in t.colnames else zero)
    t["ra"], t["dec"] = ra, dec
    t["err_east_mas"], t["err_north_mas"] = 1e3 * np.sqrt(C[:, 0, 0]), 1e3 * np.sqrt(C[:, 1, 1])
    t["corr"] = C[:, 0, 1] / np.sqrt(C[:, 0, 0] * C[:, 1, 1])
    bad = np.flatnonzero(f.tie.p_bad > 0.5)
    if len(bad):
        print(f"reference stars judged bad (row numbers): {bad.tolist()}", file=sys.stderr)
    if a.out:
        t.write(a.out, overwrite=True)
    else:
        t.pprint_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
