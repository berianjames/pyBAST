"""Write every number the paper quotes, as LaTeX macros, from the experiments' result files.

  python experiments/paper_numbers.py            writes results.tex in the manuscript folder (PYBAST_PAPER, default ~/MyPapers/astrometry-paper)

Macro names spell numbers out, since LaTeX names take letters only: \\SimPlateRmsFour is the rms with 4 reference stars. A result that does
not exist yet is written as a bold TODO, so a half-finished paper cannot pass for a finished one.
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAPER = Path(os.environ.get("PYBAST_PAPER", Path.home() / "MyPapers" / "astrometry-paper"))
WORD = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 8: "Eight", 12: "Twelve", 20: "Twenty", 40: "Forty", 100: "Hundred", 300: "ThreeHundred"}
METHOD = {"joint + plate prior": "Plate", "joint": "Joint", "no distortion": "Affine", "no distortion + plate prior": "AffinePlate", "frozen": "Frozen", "fit_then_gp": "Frozen", "local_linear": "Local"}
macros = {}


def load(p):
    return json.load(open(DATA / p)) if (DATA / p).exists() else None


def put(name, value, fmt="{:.2f}"):
    macros[name] = fmt.format(value).replace("-", "$-$") if value is not None else r"\textbf{TODO}"


def table(prefix, t):
    for m, rows in t.items():
        for n, r in rows.items():
            k = METHOD[m] + "{}" + WORD[int(n)]
            put(prefix + k.format("Ratio"), r["ratio"])
            put(prefix + k.format("Rms"), r["rms"], "{:.0f}" if r["rms"] >= 20 else "{:.1f}")


def main():
    for w, p in (("model", "SimModel"), ("screen", "Sim"), ("outliers", "SimBad")):
        d = load(f"simulations/{w}.json")
        if d:
            table(p, d["table"])
            r = [v["ratio"] for v in d["table"]["joint + plate prior"].values()]
            put(p + "PlateRatioMin", min(r)), put(p + "PlateRatioMax", max(r))
    d = load("stripe82/score.json")
    if d:
        table("Sdss", d)
        r = [v["ratio"] for v in d["joint + plate prior"].values()]
        put("SdssPlateRatioMin", min(r)), put("SdssPlateRatioMax", max(r))
    for f in sorted((DATA / "simulations").glob("rubin_*.json"), key=lambda q: int(q.stem.split("_")[1]))[-1:]:
        d = json.load(open(f))
        put("RubinVisits", d["visits"], "{:d}"), put("RubinGaia", d["n_gaia"], "{:d}"), put("RubinFaint", d["n_faint"], "{:d}")
        for (_, row), w in zip(d["table"].items(), ("Bright", "Mid", "Faint"), strict=True):
            for m, v in row.items():
                put(f"Rubin{m.title()}Pm{w}", v["pm"]), put(f"Rubin{m.title()}Ratio{w}", v["ratio"])
    d = load("stripe82/dr4_compare.json")
    if d:
        for m, name in (("joint + plate prior", "Plate"), ("no distortion", "Affine")):
            for b, w in (("all", "All"), ("G<18", "Bright"), ("18-19.5", "Mid"), ("19.5-20.5", "Faint"), ("G>20.5", "Faintest")):
                r = d.get(m, {}).get(b)
                if not r:
                    continue
                put(f"Four{name}N{w}", r["n"], "{:d}")
                for s, t in (("sdss", "Sdss"), ("both", "Both"), ("dr3", "Three")):
                    put(f"Four{name}{t}Ratio{w}", r[s]["ratio"]), put(f"Four{name}{t}Err{w}", r[s]["err"])
    f = PAPER / "results.tex"
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    f.write_text("% Written by pyBAST/experiments/paper_numbers.py. Do not edit: rerun it.\n" + body)
    print(f"{len(macros)} numbers written to {f}")


if __name__ == "__main__":
    main()
