"""Open Gaia DR4, once for each half of the sky, after the method is frozen.

Refuses to run unless the package, this experiment and the stored predictions are exactly those recorded in frozen.json (frozen_b.json for
the swapped halves, FOLD=1), which must be committed. `freeze` writes that record.

History. The first half was opened at commit 4a49fd0: motions from SDSS alone were right, but those that also used DR3 were overconfident,
because a star's SDSS positions share an offset that no number of epochs reveals. The offset model in run.py was added then, learned
without DR4. The second half stayed sealed until that model was frozen too, and is its test.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import DATA, FOLD, ROOT, path

RECORD = Path(__file__).with_name("frozen_b.json" if FOLD else "frozen.json")
CODE = [*sorted((ROOT / "src" / "pybast").glob("*.py")), Path(__file__).with_name("run.py")]
COLUMNS = ["source_id", "ra", "ra_error", "dec", "dec_error", "ref_epoch", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "pmra_pmdec_corr", "phot_g_mean_mag", "ruwe"]


def digest(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def state():
    return dict(code=digest(CODE), predictions=digest([path("predictions.parquet")]), hyper=digest([path("hyper.pkl"), path("offset.json")]))


def freeze():
    p = pd.read_parquet(path("predictions.parquet"))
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

    ids = pd.read_parquet(path("predictions.parquet")).source_id.unique()
    print(pages.read_sources("GaiaSource", ids, COLUMNS, dry_run=True))
    d = pages.read_sources("GaiaSource", ids, COLUMNS, max_bytes=400e6)
    d.to_parquet(path("dr4.parquet"))
    print(f"{len(d)} of {len(ids)} stars found in DR4 under the same source_id")


def tests(o, a, b):
    """Every comparison with DR4 as arrays (N, 2): difference, our error, DR4's error, and the variance if DR4 already contains DR3's data."""
    pair = lambda t, q: np.c_[t[q[0]].to_numpy(), t[q[1]].to_numpy()]
    pm, epm = ("pmra", "pmdec"), ("pmra_error", "pmdec_error")
    v3, s3, v4, s4 = pair(b, pm), pair(b, epm), pair(a, pm), pair(a, epm)
    out = {"dr3": (v3 - v4, s3, s4, s3**2 - s4**2)}
    for src in ("sdss", "naive", "both"):
        v, s = v3 + pair(o, [f"{src}_{q}" for q in pm]), pair(o, [f"{src}_{q}_err" for q in pm])
        # DR3 enters `both` with weight s^2 / s3^2; that part of it is common to DR4 if DR4 reuses all of DR3's data
        out[src] = (v - v4, s, s4, s**2 + s4**2 * (1 - 2 * s**2 / s3**2) if src != "sdss" else s**2 + s4**2)
    # position: SDSS's mean position against the DR4 track at the mean SDSS epoch, without and with the offset
    yr = (np.c_[o.mean_east_mjd, o.mean_north_mjd] - 57388.5) / 365.25
    dt = 2016.0 - a.ref_epoch.to_numpy()[:, None]
    move = np.c_[(a.ra.to_numpy() - b.ra.to_numpy()) * np.cos(np.radians(b.dec.to_numpy())), a.dec.to_numpy() - b.dec.to_numpy()] * 3.6e6 + v4 * dt + (v4 - v3) * yr
    s, t4 = pair(o, ("mean_east_err", "mean_north_err")), np.hypot(pair(a, ("ra_error", "dec_error")) if "ra_error" in a else 0.0, s4 * (yr + dt))
    d = pair(o, ("mean_east", "mean_north")) - move
    out["position, no offset"], out["position"] = (d, s, t4, s**2 + t4**2), (d, np.hypot(s, o.offset_sd.to_numpy()[:, None]), t4, s**2 + o.offset_sd.to_numpy()[:, None] ** 2 + t4**2)
    return out


def compare():
    check()
    p, d4 = pd.read_parquet(path("predictions.parquet")), pd.read_parquet(path("dr4.parquet")).drop_duplicates("source_id").set_index("source_id")
    d3 = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    p = p[p.source_id.isin(d4.index[(d4.ruwe < 1.4) & d4.pmra_error.notna()])]
    out = {}
    for m, o in p.groupby("method"):
        T, res = tests(o, d4.loc[o.source_id], d3.loc[o.source_id]), {}
        print(f"\n{m}, against DR4: error ratio if the errors are independent (and if DR4 contains DR3) | median quoted error | robust scatter | beyond 5 sigma")
        for name, G in (("all", (0, 30)), ("G<18", (0, 18)), ("18-19", (18, 19)), ("19-20", (19, 20)), ("G>20", (20, 30))):
            k = (o.G.to_numpy() >= G[0]) & (o.G.to_numpy() < G[1])
            row = dict(n=int(k.sum()))
            for src, (d, s, s4, nested) in T.items():
                z, zn = (d / np.hypot(s, s4))[k], (d / np.sqrt(np.maximum(nested, 0.1 * s**2)))[k]
                ok = np.abs(z) < 5
                row[src] = dict(ratio=float(np.sqrt(np.mean(z[ok] ** 2))), nested=float(np.sqrt(np.mean(zn[ok] ** 2))), cov68=float(np.mean(np.abs(z) < 1)), cov95=float(np.mean(np.abs(z) < 2)), beyond5=float(1 - ok.mean()), err=float(np.median(s[k])), dr4=float(np.median(s4[k])), scatter=float(1.4826 * np.median(np.abs(d[k]))))
            res[name] = row
            print(f"  {name:6s} n={row['n']:5d}  " + "  ".join(f"{src}: {row[src]['ratio']:.2f} ({row[src]['nested']:.2f}) | {row[src]['err']:.3f} | {row[src]['scatter']:.3f} | {100 * row[src]['beyond5']:.1f}%" for src in T))
        out[m] = res
    json.dump(out, open(path("dr4_compare.json"), "w"), indent=1)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
