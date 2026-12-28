"""What the cuts in the comparison with Gaia DR4 leave out. unseal.py, which made the comparison, is kept exactly as it was when the second
half of the sky was opened; this script repeats its test without the 5 sigma cut and with the stars it dropped, and counts the losses.

  FOLD=1 python experiments/stripe82/dr4_cuts.py        writes data/stripe82/dr4_cuts_b.json
"""

import json

import numpy as np
import pandas as pd
from run import DATA, load, path
from unseal import tests


def main():
    p = pd.read_parquet(path("predictions.parquet"))
    p = p[p.method == "joint + plate prior"]
    d4 = pd.read_parquet(path("dr4.parquet")).drop_duplicates("source_id").set_index("source_id")
    d3 = pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    every = len({s for f in load("test") for s in f["star"]})
    known = p[p.source_id.isin(d4.index)]
    motion = known[known.source_id.isin(d4.index[d4.pmra_error.notna()])]
    single = motion[motion.source_id.isin(d4.index[d4.ruwe < 1.4])]
    out = dict(stars=every, predicted=len(p), missing=len(p) - len(known), no_motion=len(known) - len(motion), ruwe=len(motion) - len(single), used=len(single))
    print(out)
    for name, o in (("used", single), ("with_ruwe", motion)):
        out[name + "_tests"] = {}
        for src, (d, s, s4, nested) in tests(o, d4.loc[o.source_id], d3.loc[o.source_id]).items():
            z, zn = d / np.hypot(s, s4), d / np.sqrt(np.maximum(nested, 0.1 * s**2))
            ok = np.abs(z) < 5
            r = dict(clipped=float(np.sqrt(np.mean(z[ok] ** 2))), all=float(np.sqrt(np.mean(z**2))), all_nested=float(np.sqrt(np.mean(zn**2))), median=float(1.4826 * np.median(np.abs(z))), beyond5=float(1 - ok.mean()), cov68=float(np.mean(np.abs(z) < 1)), cov95=float(np.mean(np.abs(z) < 2)))
            out[name + "_tests"][src] = r
            print(f"  {name:10s} {src:20s} within 5 sigma {r['clipped']:.2f}, all {r['all']:.2f}, from the median {r['median']:.2f}, beyond 5 sigma {100 * r['beyond5']:.2f}%, coverage {100 * r['cov68']:.1f}/{100 * r['cov95']:.1f}%")
    json.dump(out, open(path("dr4_cuts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
