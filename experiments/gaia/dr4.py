"""Gaia DR4 for the fields of the experiments: every source with its full astrometric covariance, and the BP/RP spectra of the stars.

Reads ESA's public bulk files over HTTP, without a login, and moves only the columns and row groups it needs: about 60 MB for the sources of
both fields and 230 MB for their spectra. What it keeps is much smaller.

  python experiments/gaia/dr4.py sources [field ...]    data/gaia/<field>_sources.parquet
  python experiments/gaia/dr4.py spectra [field ...]    data/gaia/<field>_spectra.parquet     for the sources with G < SPECTRA_G
"""

import io
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from astropy import units as u
from astropy_healpix import HEALPix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "decam"))
import fields as decam_fields

OUT = ROOT / "data" / "gaia"
CDN = "https://cdn.gea.esac.esa.int/Gaia/gdr4"
# ra_min, ra_max, dec_min, dec_max in degrees, a little wider than the images
FIELDS = {"sdss": (339.98, 346.02, -1.32, 1.32), "decam": (7.62, 8.13, -43.20, -42.81), "zoom": (8.10, 8.59, -42.60, -42.32)} | {k: decam_fields.patch(*at, width=0.187, height=0.195) for k, at in decam_fields.POINTINGS.items()}
# around each of the 19 sources of experiments/benchmark
_lang = pd.read_csv(Path(__file__).resolve().parents[1] / "benchmark" / "lang2009.tsv", sep="\t", comment="#")
BENCHMARK = {f"lang{i:02d}": (q.ra - 0.14, q.ra + 0.14, q.dec - 0.24, q.dec + 0.24) for i, q in enumerate(_lang.itertuples())}
FIELDS |= BENCHMARK
SPECTRA_G = 21.0
CORR = [f"{a}_{b}_corr" for i, a in enumerate(("ra", "dec", "parallax", "pmra", "pmdec")) for b in ("ra", "dec", "parallax", "pmra", "pmdec")[i + 1:]]
SOURCES = ["source_id", "ref_epoch", "ra", "ra_error", "dec", "dec_error", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", *CORR, "tentative_parallax_bias", "astrometric_params",
           "astrometric_excess_noise", "ruwe", "ipd_frac_multi_peak", "visibility_periods_used", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "bp_rp", "phot_bp_mean_flux_over_error",
           "phot_rp_mean_flux_over_error", "classprob_dsc_combmod_quasar", "classprob_dsc_combmod_galaxy", "teff", "logg"]
SPECTRA = ["source_id", "bp_n_relevant_bases", "rp_n_relevant_bases", "bp_standard_deviation", "rp_standard_deviation", "bp_coefficients", "bp_coefficient_errors", "rp_coefficients", "rp_coefficient_errors"]
_moved = [0]
_local = threading.local()


def _get(url, start=None, end=None, tries=5):
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers.update({"User-Agent": "python-requests", "Accept-Encoding": "identity"})
    h = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    for k in range(tries):
        try:
            r = _local.s.get(url, headers=h, timeout=120)
            if r.status_code == (200 if start is None else 206) and (start is None or len(r.content) == end - start):
                _moved[0] += len(r.content)
                return r.content
            why = f"HTTP {r.status_code}, {len(r.content)} bytes"
        except requests.RequestException as e:
            why = type(e).__name__
        time.sleep(2 * 2**k)
    raise RuntimeError(f"{url}: {why}")


class Remote(io.RawIOBase):
    """A file on the server that pyarrow can seek in. Small reads are widened, so that a footer costs one request."""

    def __init__(self, url, size):
        self.url, self.size, self.pos, self.tail = url, size, 0, None

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        a, b = self.pos, self.size if n is None or n < 0 else min(self.size, self.pos + n)
        self.pos = b
        near_end = max(0, self.size - (1 << 17))
        if a >= near_end:
            if self.tail is None:
                self.tail = _get(self.url, near_end, self.size)
            return self.tail[a - near_end : b - near_end]
        return _get(self.url, a, b) if b > a else b""


def listing(table):
    """Every file of a table with its size; kept on disk, since the longest list is 12 MB."""
    f = OUT / "listings" / (table.replace("/", "_") + ".txt")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(_get(f"{CDN}/{table}/_data_file_sizes.txt"))
    rows = [line.split() for line in f.read_text().splitlines() if line.strip().endswith(tuple("0123456789")) and ".parquet" in line]
    return [(p.removeprefix("./"), int(n)) for p, n, *_ in rows]


def pixels(box):
    """Nested level-12 HEALPix pixels that the box touches: a source_id divided by 2^35."""
    ra, dec = np.meshgrid(np.arange(box[0], box[1] + 0.005, 0.005), np.arange(box[2], box[3] + 0.005, 0.005))
    return np.unique(HEALPix(nside=4096, order="nested").lonlat_to_healpix(ra.ravel() * u.deg, dec.ravel() * u.deg))


def _span(path):
    """The level-12 pixels of a file's region: its name is the base pixel (0-9, A, B) and then one base-4 digit per level."""
    r = path.split("region=")[1].split("/")[0]
    first, depth = int(r[0], 16), len(r) - 1
    k = first * 4**depth + (int(r[1:], 4) if depth else 0)
    return k * 4 ** (12 - depth), (k + 1) * 4 ** (12 - depth)


def read(table, pix, columns, keep):
    """Rows of a table whose source_id falls in the pixels, and which ``keep`` accepts, from the row groups that can hold them."""
    lo, hi = pix.min(), pix.max()
    files = [(p, n) for p, n in listing(table) for a, b in [_span(p)] if a <= hi and b > lo and ((pix >= a) & (pix < b)).any()]

    def groups(file):
        path, size = file
        md = pq.ParquetFile(pa.PythonFile(Remote(f"{CDN}/{table}/{path}", size), mode="r")).metadata
        j = [md.schema.column(i).path for i in range(md.num_columns)].index("source_id")
        out = []
        for g in range(md.num_row_groups):
            s = md.row_group(g).column(j).statistics
            if ((pix >= s.min >> 35) & (pix <= s.max >> 35)).any():
                out.append((path, size, g))
        return out

    def rows(job):
        path, size, g = job
        t = pq.ParquetFile(pa.PythonFile(Remote(f"{CDN}/{table}/{path}", size), mode="r"), pre_buffer=True).read_row_group(g, columns=columns)
        return keep(t)

    with ThreadPoolExecutor(6) as ex:
        jobs = [j for js in ex.map(groups, files) for j in js]
        print(f"{table}: {len(files)} candidate files, {len(jobs)} row groups")
        return pa.concat_tables(list(ex.map(rows, jobs)))


def sources(field):
    box = FIELDS[field]

    def keep(t):
        ra, dec = t["ra"].to_numpy(), t["dec"].to_numpy()
        return t.filter(pa.array((ra >= box[0]) & (ra < box[1]) & (dec >= box[2]) & (dec < box[3])))

    t = read("GaiaSource", pixels(box), SOURCES, keep).to_pandas().sort_values("source_id").reset_index(drop=True)
    assert t.source_id.is_unique
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / f"{field}_sources.parquet")
    five = t.pmra_error.notna()
    print(f"{field}: {len(t)} sources, {five.sum()} with proper motions, {(five & (t.ruwe < 1.4) & (t.phot_g_mean_mag < 21)).sum()} of them single stars with G < 21; reference epoch {sorted(set(t.ref_epoch))}; {_moved[0] / 1e6:.0f} MB moved so far")


def spectra(field):
    s = pd.read_parquet(OUT / f"{field}_sources.parquet", columns=["source_id", "phot_g_mean_mag", "pmra_error"])
    ids = np.sort(s.source_id[(s.phot_g_mean_mag < SPECTRA_G) & s.pmra_error.notna()].to_numpy())
    t = read("Spectroscopy/XpContinuousMeanSpectrum", np.unique(ids >> 35), SPECTRA, lambda t: t.filter(pa.array(np.isin(t["source_id"].to_numpy(), ids))))
    pq.write_table(t, OUT / f"{field}_spectra.parquet", compression="zstd")
    print(f"{field}: spectra of {t.num_rows} of {len(ids)} sources; {_moved[0] / 1e6:.0f} MB moved so far, {(OUT / f'{field}_spectra.parquet').stat().st_size / 1e6:.0f} MB kept")


def main(step, *fields):
    t0 = time.time()
    for f in fields or FIELDS:
        {"sources": sources, "spectra": spectra}[step](f)
    print(json.dumps(dict(step=step, moved_mb=round(_moved[0] / 1e6, 1), seconds=round(time.time() - t0))))


if __name__ == "__main__":
    main(*sys.argv[1:])
