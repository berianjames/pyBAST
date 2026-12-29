"""Facts about the data sets (sizes, dates, cuts), as counted by experiments/*/check.py, copied to the results with where they come from, and the
limits that experiments/*/fetch.py used to select them.

  python experiments/facts.py
"""

import importlib.util
import json

import record

LIMITS = {"sdss": ("RA_MIN", "RA_MAX", "G_LIMIT", "RUWE_LIMIT"), "decam": ()}
for name, folder in (("sdss", "sdss"), ("decam", "decam4")):
    p = record.ROOT / "data" / folder
    spec = importlib.util.spec_from_file_location(f"fetch_{name}", record.ROOT / "experiments" / name / "fetch.py")
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    out = dict(facts=json.loads((p / "facts.json").read_text()), limits={k.lower(): getattr(fetch, k) for k in LIMITS[name]}, written_by=f"experiments/{name}/check.py")
    record.save(f"{name}/facts", out, [p / f"{t}.parquet" for t in ("detections", "exposures", "reference")])
