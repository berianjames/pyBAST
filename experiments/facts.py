"""Facts about the data sets (sizes, dates, cuts), as counted by experiments/*/check.py, copied to the results with where they come from, and the
limits that experiments/*/fetch.py used to select them.

  python experiments/facts.py
"""

import importlib.util
import json

import record

LIMITS = {"sdss": ("RA_MIN", "RA_MAX", "G_LIMIT", "RUWE_LIMIT")}
for name, script, folder in (("sdss", "sdss", "sdss"), ("decam", "decam", "decam4"), ("short", "decam", "short")):
    p, limits = record.ROOT / "data" / folder, {}
    if name in LIMITS:
        spec = importlib.util.spec_from_file_location(f"fetch_{name}", record.ROOT / "experiments" / script / "fetch.py")
        fetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fetch)
        limits = {k.lower(): getattr(fetch, k) for k in LIMITS[name]}
    out = dict(facts=json.loads((p / "facts.json").read_text()), limits=limits, written_by=f"experiments/{script}/check.py")
    record.save(f"{name}/facts", out, [p / f"{t}.parquet" for t in ("detections", "exposures", "reference")])
