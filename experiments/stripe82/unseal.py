"""Open Gaia DR4, once, after the method is frozen.

Refuses to run unless the package, this experiment and the stored predictions are exactly those recorded in frozen.json, which must be
committed. `freeze` writes that record.

  python experiments/stripe82/unseal.py freeze
  python experiments/stripe82/unseal.py fetch     needs dr4kit on PYTHONPATH (public DR4 bulk files, no login)
  python experiments/stripe82/unseal.py compare
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "stripe82"
RECORD = Path(__file__).with_name("frozen.json")
CODE = [*sorted((ROOT / "src" / "pybast").glob("*.py")), Path(__file__).with_name("run.py")]
COLUMNS = ["source_id", "ra", "dec", "ref_epoch", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "pmra_pmdec_corr", "phot_g_mean_mag", "ruwe"]


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def state():
    return dict(code=digest(CODE), predictions=digest([DATA / "predictions.parquet"]), hyper=digest([DATA / "hyper.pkl"]))


def freeze():
    p = pd.read_parquet(DATA / "predictions.parquet")
    RECORD.write_text(json.dumps({**state(), "stars": int(p.source_id.nunique()), "note": "written before any Gaia DR4 data for these stars were read"}, indent=1) + "\n")
    print(RECORD.read_text())


def check():
    want = json.loads(RECORD.read_text())
    now = state()
    bad = [k for k in now if now[k] != want[k]]
    tracked = subprocess.run(["git", "status", "--porcelain", "--", str(RECORD), *map(str, CODE)], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if bad or tracked:
        raise SystemExit(f"not frozen: changed since the record: {bad or 'nothing'}; uncommitted: {tracked or 'nothing'}")


def fetch():
    check()
    from dr4kit import pages

    ids = pd.read_parquet(DATA / "predictions.parquet").source_id.unique()
    print(pages.read_sources("GaiaSource", ids, COLUMNS, dry_run=True))
    d = pages.read_sources("GaiaSource", ids, COLUMNS, max_bytes=400e6)
    d.to_parquet(DATA / "dr4.parquet")
    print(f"{len(d)} of {len(ids)} stars found in DR4 under the same source_id")


def compare():
    check()
    p, d4 = pd.read_parquet(DATA / "predictions.parquet"), pd.read_parquet(DATA / "dr4.parquet").set_index("source_id")
    d3 = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    p = p[p.source_id.isin(d4.index[(d4.ruwe < 1.4) & d4.pmra_error.notna()])]
    out = {}
    for m, o in p.groupby("method"):
        a, b = d4.loc[o.source_id], d3.loc[o.source_id]
        res = {}
        for name, G in (("all", (0, 30)), ("G<18", (0, 18)), ("18-19.5", (18, 19.5)), ("19.5-20.5", (19.5, 20.5)), ("G>20.5", (20.5, 30))):
            k = (o.G.to_numpy() >= G[0]) & (o.G.to_numpy() < G[1])
            if k.sum() < 20:
                continue
            row = dict(n=int(k.sum()))
            for src in ("sdss", "both", "dr3"):
                z, e, w = [], [], []
                for q in ("pmra", "pmdec"):
                    if src == "dr3":
                        v, s = b[q].to_numpy(), b[q + "_error"].to_numpy()
                    else:
                        v, s = b[q].to_numpy() + o[f"{src}_{q}"].to_numpy(), o[f"{src}_{q}_err"].to_numpy()
                    dv, s4 = v - a[q].to_numpy(), a[q + "_error"].to_numpy()
                    z.append((dv / np.hypot(s, s4))[k]), e.append(dv[k]), w.append(s[k])
                z, e, w = np.concatenate(z), np.concatenate(e), np.concatenate(w)
                ok = np.abs(z) < 5
                row[src] = dict(ratio=float(np.sqrt(np.mean(z[ok] ** 2))), cov68=float(np.mean(np.abs(z) < 1)), cov95=float(np.mean(np.abs(z) < 2)), beyond5=float(1 - ok.mean()), err=float(np.median(w)), scatter=float(1.4826 * np.median(np.abs(e))))
            row["dr4_err"] = float(np.median(a.pmra_error.to_numpy()[k]))
            res[name] = row
        out[m] = res
        print(f"\n{m}: proper motion against DR4   (error ratio; median quoted error; robust scatter of the difference, mas/yr)")
        for name, r in res.items():
            print(f"  {name:10s} n={r['n']:5d}  DR4 err {r['dr4_err']:.3f}  " + "  ".join(f"{s}: {r[s]['ratio']:.2f} {r[s]['err']:.3f} {r[s]['scatter']:.3f} (>5s {100 * r[s]['beyond5']:.1f}%)" for s in ("sdss", "both", "dr3")))
    json.dump(out, open(DATA / "dr4_compare.json", "w"), indent=1)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
