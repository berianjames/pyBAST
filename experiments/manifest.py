"""Checksums of the data behind the results: every downloaded reply and every table built from them.

  python experiments/manifest.py write     experiments/results/manifest.tsv: path, bytes, SHA-256, and what made the file
  python experiments/manifest.py check     compare the files on this disk with it; files that are not here are listed, not counted as errors
"""

import sys

import record

DATA, OUT = record.ROOT / "data", record.RESULTS / "manifest.tsv"
MADE = {  # first match wins
    "gaia/*_chromatic.parquet": "experiments/gaia/chromatic.py", "gaia/rubin_*": "experiments/gaia/chromatic.py", "gaia/short_*": "experiments/gaia/chromatic.py", "gaia/chromatic.json": "experiments/gaia/chromatic.py", "gaia/*": "experiments/gaia/dr4.py: ESA's public bulk files of Gaia DR4",
    "sdss/raw/**/*": "experiments/sdss/fetch.py: reply of the SDSS Stripe 82 database", "sdss/*.parquet": "experiments/sdss/fetch.py", "sdss/*.json": "experiments/sdss/fetch.py, check.py",
    "decam4/raw/**/*": "experiments/decam/fetch.py: reply of Astro Data Lab", "decam4/neighbors.parquet": "experiments/decam/isolate.py", "decam4/*.parquet": "experiments/decam/fetch.py", "decam4/*.json*": "experiments/decam/fetch.py, check.py",
    "short/raw/**/*": "experiments/decam/fetch.py: reply of Astro Data Lab", "short/neighbors.parquet": "experiments/decam/isolate.py", "short/*.parquet": "experiments/decam/fetch.py", "short/*.json*": "experiments/decam/fetch.py, check.py",
    "zoom/*.fits.fz": "experiments/decam/zoom_fetch.py or experiments/benchmark/decam.py: single detectors of DECam images from NOIRLab's archive", "zoom/*.csv": "the same: lists of the exposures", "zoom/*.parquet": "experiments/decam/zoom.py", "pixels/*.parquet": "experiments/decam/pixels.py",
    "benchmark/raw/stars/*": "experiments/benchmark/fetch.py: from the object lists in the Data Archive Server of SDSS", "benchmark/raw/source_*": "experiments/benchmark/fetch.py: reply of the SDSS Stripe 82 database", "benchmark/ultracool/*.csv": "the UltracoolSheet 2.1.0, doi:10.5281/zenodo.15802304",
    "rings.npz": "experiments/decam/rings.py", "rubin/visits.parquet": "experiments/rubin/schedule.py: from the official schedule of Rubin",
    "stripe82/*.parquet": "experiments/stripe82/fetch.py, run.py, unseal.py (frozen; Gaia DR3)",
}
SKIP = ("motions", "check_fits", "check.json", "residuals")  # intermediate results of run.py, and reports


def files():
    seen = {}
    for pattern, made in MADE.items():
        for p in sorted(DATA.glob(pattern)):
            if p.is_file() and p not in seen and not p.name.startswith(".") and not any(s in p.name for s in SKIP):
                seen[p] = made
    return dict(sorted(seen.items()))


def write():
    rows = [f"{p.relative_to(DATA)}\t{p.stat().st_size}\t{record.sha256(p)}\t{made}" for p, made in files().items()]
    OUT.write_text("path under data/\tbytes\tsha256\tmade by\n" + "\n".join(rows) + "\n")
    print(f"{len(rows)} files, {sum(int(r.split(chr(9))[1]) for r in rows) / 1e6:.0f} MB -> {OUT.relative_to(record.ROOT)}")


def check():
    bad = gone = 0
    for line in OUT.read_text().splitlines()[1:]:
        path, size, digest, _ = line.split("\t")
        p = DATA / path
        if not p.exists():
            gone += 1
        elif p.stat().st_size != int(size) or record.sha256(p) != digest:
            bad += 1
            print("differs:", path)
    print(f"{bad} files differ, {gone} are not on this disk")
    return bad == 0


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        sys.exit(0 if check() else 1)
    write()
