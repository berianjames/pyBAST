"""The blind test of experiments/stripe82, summarized for the paper after DR4 was opened. This is the one place where Gaia DR3 is used: its motions
and the SDSS epochs predicted those of DR4, and the predictions were frozen first (commits 4a49fd0 and 1b74732; see experiments/stripe82/README.md).

  python experiments/blind.py       writes experiments/results/stripe82/summary.json
"""

import json

import numpy as np
import pandas as pd
import record

DATA = record.ROOT / "data" / "stripe82"
DWARF = 2650215312368206976  # SDSS J224845.93-005407.0, the example of the 2012 and 2014 talks


def main():
    p, d4, d3 = pd.read_parquet(DATA / "predictions_b.parquet"), pd.read_parquet(DATA / "dr4_b.parquet"), pd.read_parquet(DATA / "reference.parquet").set_index("source_id")
    d4 = d4.drop_duplicates("source_id").set_index("source_id")
    d4 = d4[(d4.ruwe < 1.4) & d4.pmra_error.notna()]
    p = p[(p.method == "joint + plate prior") & p.source_id.isin(d4.index)].set_index("source_id")
    a, b = d4.loc[p.index], d3.loc[p.index]
    edges, out = np.arange(-5, 5.01, 0.25), dict(stars=len(p))
    # differences from DR4 over their predicted errors
    out["histogram"] = dict(edges=edges, density={})
    for s in ("naive", "sdss", "both"):
        z = np.concatenate([(b[q] + p[f"{s}_{q}"] - a[q]).to_numpy() / np.hypot(p[f"{s}_{q}_err"], a[f"{q}_error"]).to_numpy() for q in ("pmra", "pmdec")])
        out["histogram"]["density"][s] = np.histogram(z, edges)[0] / len(z) / 0.25
    G, mag, rows = p.G.to_numpy(), np.arange(15, 21.1, 0.5), []
    for lo, hi in zip(mag[:-1], mag[1:], strict=True):
        k = (G >= lo) & (G < hi)
        if k.sum() > 15:
            rows.append(dict(G=0.5 * (lo + hi), n=int(k.sum()), sdss=np.median(p.sdss_pmra_err[k]), dr3=np.median(b.pmra_error[k]), both=np.median(p.both_pmra_err[k]), dr4=np.median(a.pmra_error[k])))
    out["errors"] = rows
    # how much the SDSS epochs, a dozen years earlier, would still add to DR4
    dt = a.ref_epoch.to_numpy() - (2016.0 + (p.mean_east_mjd.to_numpy() - 57388.5) / 365.25)
    old = np.sqrt(p.mean_east_err**2 + p.offset_sd**2 + a.ra_error**2).to_numpy() / dt
    new = 1 / np.sqrt(1 / a.pmra_error.to_numpy() ** 2 + 1 / old**2)
    out["adds_to_dr4"] = {f"{lo}-{hi}": 100 * (1 - np.median((new / a.pmra_error.to_numpy())[(G >= lo) & (G < hi)])) for lo, hi in ((19, 20), (20, 21))}
    r, x, y = p.loc[DWARF], d3.loc[DWARF], d4.loc[DWARF]
    out["dwarf"] = dict(epochs=int(r.epochs), predicted=[x[c] + r[f"both_{c}"] for c in ("pmra", "pmdec")], predicted_err=[r[f"both_{c}_err"] for c in ("pmra", "pmdec")], dr3=[x.pmra, x.pmdec], dr3_err=[x.pmra_error, x.pmdec_error], dr4=[y.pmra, y.pmdec], dr4_err=[y.pmra_error, y.pmdec_error])
    print(json.dumps(record.plain({k: v for k, v in out.items() if k != "histogram"}), indent=1)[:1500])
    record.save("stripe82/summary", out, [DATA / f for f in ("predictions_b.parquet", "dr4_b.parquet", "reference.parquet")])


if __name__ == "__main__":
    main()
