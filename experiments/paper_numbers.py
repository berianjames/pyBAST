"""Write every number the paper quotes, as LaTeX macros, from the experiments' result files.

  python experiments/paper_numbers.py            writes results.tex in the manuscript folder (PYBAST_PAPER, default ~/MyPapers/astrometry-paper)

Macro names spell numbers out, since LaTeX names take letters only: \\SimPlateRmsFour is the rms with 4 reference stars. A result that does
not exist yet is left undefined, so the paper does not build until it exists.
"""

import json
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "experiments" / "dense")]
from fewstar import NS, pool

DATA = ROOT / "data"
PAPER = Path(os.environ.get("PYBAST_PAPER", Path.home() / "MyPapers" / "astrometry-paper"))
WORD = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 8: "Eight", 12: "Twelve", 20: "Twenty", 40: "Forty", 100: "Hundred", 300: "ThreeHundred"}
METHOD = {"joint + plate prior": "Plate", "joint": "Joint", "no distortion": "Affine", "no distortion + plate prior": "AffinePlate", "fit_then_gp": "Frozen", "fit_then_gp chosen": "Chosen", "local_linear": "Local"}
macros = {}


def load(p):
    """Read a result file, and keep a copy in experiments/results/, which is under version control; data/ is not."""
    if not (DATA / p).exists():
        return None
    (ROOT / "experiments" / "results" / p).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(DATA / p, ROOT / "experiments" / "results" / p)
    return json.load(open(DATA / p))


def put(name, value, fmt="{:.2f}"):
    macros[name] = fmt.format(value).replace(",", "{,}") if not isinstance(value, str) else value


def mas(v):
    return f"{v:.0f}" if v >= 20 else f"{v:.1f}"


def table(prefix, t):
    """Error ratio, rms and coverage of every method at every number of stars, and the range over all numbers of stars."""
    for m, rows in t.items():
        if m == "info":
            continue
        k = METHOD[m]
        for n, r in rows.items():
            put(f"{prefix}{k}Ratio{WORD[int(n)]}", r["ratio"]), put(f"{prefix}{k}Rms{WORD[int(n)]}", mas(r["rms"]))
            put(f"{prefix}{k}Cov{WORD[int(n)]}", 100 * r["cov68"], "{:.0f}"), put(f"{prefix}{k}CovTwo{WORD[int(n)]}", 100 * r["cov95"], "{:.0f}")
        r = [v["ratio"] for v in rows.values()]
        put(f"{prefix}{k}RatioMin", min(r)), put(f"{prefix}{k}RatioMax", max(r))
        put(f"{prefix}{k}RatioSe", max(v["ratio_se"] for v in rows.values()))
        put(f"{prefix}{k}RatioMinFour", min(v["ratio"] for n, v in rows.items() if int(n) >= 4))
    for n in t["joint + plate prior"]:  # gains of our tie, percent
        a = t["joint + plate prior"][n]["rms"]
        for m, w in (("no distortion", "Affine"), ("fit_then_gp chosen", "Chosen")):
            if n in t[m]:
                put(f"{prefix}Gain{w}{WORD[int(n)]}", 100 * (1 - a / t[m][n]["rms"]), "{:.0f}")


def few_star_table(sdss, decam):
    """The paper's table of error ratios and rms errors."""
    names = {"joint + plate prior": "Joint, learned plate prior", "joint": "Joint, no plate prior", "no distortion": "Affine + scatter", "fit_then_gp": "Affine fitted first, then GP", "fit_then_gp chosen": "Same, order chosen at each $N$", "local_linear": "Locally weighted, rescaled"}
    out = []
    for title, t in (("SDSS Stripe 82", sdss), ("DECam", decam)):
        out.append(f"\\cutinhead{{{title}}}")
        for m, name in names.items():
            r = t[m]
            out.append(f"{name} & " + " & ".join(f"{r[str(n)]['ratio']:.2f} ({mas(r[str(n)]['rms'])})" if str(n) in r else r"\nodata" for n in NS) + r" \\")
    (PAPER / "table_fewstar.tex").write_text("% Written by pyBAST/experiments/paper_numbers.py. Do not edit: rerun it.\n" + "\n".join(out) + "\n")


def hyperparameters():
    """What was learned about the two instruments."""
    a, b = (pickle.load(open(DATA / "stripe82" / f, "rb"))["joint + plate prior"] for f in ("hyper.pkl", "hyper_b.pkl"))
    d = pickle.load(open(DATA / "decam" / "few.pkl", "rb"))["hyper"]["joint + plate prior"]
    put("SdssPlateSd", 1e3 * (a.plate_sd[1] + b.plate_sd[1]) / 2, "{:.0f}"), put("DecamPlateSd", 1e3 * d.plate_sd[1], "{:.0f}")
    put("SdssPlateParts", (a.plate_sd[1] + b.plate_sd[1]) / 2 / 300 * 1e4, "{:.1f}"), put("DecamPlateParts", d.plate_sd[1] / 300 * 1e4, "{:.1f}")
    # distortion between two stars 1 and 5 arcmin apart: rms difference, mean of the two axes and halves
    diff = lambda h, r, f: np.sqrt(np.mean(2 * np.square(1e3 * np.array(h.amp)) * np.exp(2 * h.amp_spread**2) * (1 - f(r / np.array(h.scale)))))
    ex, m32 = (lambda x: np.exp(-x)), (lambda x: (1 + np.sqrt(3) * x) * np.exp(-np.sqrt(3) * x))
    kernel = {"exp": ex, "matern32": m32}
    for r, w in ((60, "One"), (300, "Five")):
        put(f"SdssDistort{w}", (diff(a, r, kernel[a.family]) + diff(b, r, kernel[b.family])) / 2, "{:.0f}"), put(f"DecamDistort{w}", diff(d, r, kernel[d.family]), "{:.0f}")
    put("SdssKernel", {"exp": "exponential", "matern32": "Mat\\'ern-3/2"}[a.family]), put("DecamKernel", {"exp": "exponential", "matern32": "Mat\\'ern-3/2"}[d.family])


def sdss_with_dr4():
    """How much the SDSS epochs would still add to DR4, from the predicted errors of the blind half: positions a dozen years earlier."""
    p = pd.read_parquet(DATA / "stripe82" / "predictions_b.parquet")
    p = p[p.method == "joint + plate prior"].set_index("source_id")
    q = pd.read_parquet(DATA / "stripe82" / "dr4_b.parquet").drop_duplicates("source_id").set_index("source_id")
    k = p.index.intersection(q.index[(q.ruwe < 1.4) & q.pmra_error.notna()])
    p, q = p.loc[k], q.loc[k]
    dt = q.ref_epoch.to_numpy() - (2016.0 + (p.mean_east_mjd.to_numpy() - 57388.5) / 365.25)
    old = np.sqrt(p.mean_east_err**2 + p.offset_sd**2 + q.ra_error**2).to_numpy() / dt
    new = 1 / np.sqrt(1 / q.pmra_error.to_numpy() ** 2 + 1 / old**2)
    for lo, hi, w in ((19, 20, "Faint"), (20, 21, "Faintest")):
        g = ((p.G >= lo) & (p.G < hi)).to_numpy()
        put(f"AddToFour{w}", 100 * (1 - np.median(new[g] / q.pmra_error.to_numpy()[g])), "{:.0f}")
    # the white dwarf that started this project
    s = 2650215312368206976
    r, a, b = p.loc[s], pd.read_parquet(DATA / "stripe82" / "reference.parquet").set_index("source_id").loc[s], q.loc[s]
    for c, w in (("pmra", "Ra"), ("pmdec", "Dec")):
        sign = lambda v: f"{v:.2f}"  # used inside math
        put(f"Dwarf{w}", sign(a[c] + r[f"both_{c}"])), put(f"Dwarf{w}Err", r[f"both_{c}_err"]), put(f"DwarfFour{w}", sign(b[c])), put(f"DwarfFour{w}Err", b[f"{c}_error"]), put(f"DwarfThree{w}", sign(a[c])), put(f"DwarfThree{w}Err", a[f"{c}_error"])
    put("DwarfEpochs", int(r.epochs), "{:d}")


def main():
    for w, p in (("model", "SimModel"), ("screen", "Sim"), ("outliers", "SimBad")):
        d = load(f"simulations/{w}.json")
        if d:
            table(p, d["table"])
    a, b = load("stripe82/score.json"), load("stripe82/score_b.json")
    t = pool([a, b])
    table("Sdss", t)
    for k, v in t["info"].items():
        put("Sdss" + k.title(), 100 * v if k == "blunders" else v, "{:.1f}" if k == "blunders" else "{:,d}")
    halves = [r["ratio"] for h in (a, b) for r in h["joint + plate prior"].values()]
    put("SdssHalfMin", min(halves)), put("SdssHalfMax", max(halves))
    d = load("decam/score.json")
    hyperparameters(), sdss_with_dr4()
    if d:
        few_star_table(t, d)
        table("Decam", d)
        for k, v in d["info"].items():
            put("Decam" + k.title(), 100 * v if k == "blunders" else v, "{:.0f}" if k == "blunders" else "{:,d}")
    d = load("stripe82/sensitivity.json")
    if d:
        for k, w in (("exp 10", "Ten"), ("exp 20", "Twenty"), ("exp 40", "Forty"), ("matern32 160", "Matern"), ("curlfree 160", "CurlFree")):
            r = [v["ratio"] for v in d[k].values()]
            put(f"Train{w}Min", min(r)), put(f"Train{w}Max", max(r))
            put(f"Train{w}Worse", 100 * max(d[k][n]["rms"] / d["exp 160"][n]["rms"] - 1 for n in d[k]), "{:.0f}")
        for n, w in (("5", "Five"), ("20", "Twenty")):
            put(f"Outside{w}", 100 * d["hull"][n]["outside"], "{:.0f}"), put(f"OutsideRatio{w}", d["hull"][n]["ratio_outside"]), put(f"InsideRatio{w}", d["hull"][n]["ratio_inside"])
    # Gaia DR4: first half as first opened, then the second half
    first = load("stripe82/first/dr4_compare.json")
    if first:
        for s, w in (("sdss", "Sdss"), ("both", "Both")):
            put(f"FirstOpened{w}", first["joint + plate prior"]["all"][s]["ratio"])
    for f, h in (("stripe82/dr4_compare.json", "Again"), ("stripe82/dr4_compare_b.json", "Blind")):
        d = load(f)
        if not d or "naive" not in d["joint + plate prior"]["all"]:
            continue
        for m, name in (("joint + plate prior", ""), ("no distortion", "Affine")):
            for g, w in (("all", ""), ("G<18", "Bright"), ("18-19", "Mid"), ("19-20", "Faint"), ("G>20", "Faintest")):
                r = d[m][g]
                put(f"{h}{name}N{w}", r["n"], "{:,d}")
                for s, k in (("dr3", "Three"), ("sdss", "Sdss"), ("naive", "Naive"), ("both", "Both"), ("position, no offset", "PosNaive"), ("position", "Pos")):
                    put(f"{h}{name}{k}Ratio{w}", r[s]["ratio"]), put(f"{h}{name}{k}Nested{w}", r[s]["nested"]), put(f"{h}{name}{k}Err{w}", r[s]["err"])
                put(f"{h}{name}Gain{w}", 100 * (1 - r["both"]["err"] / r["dr3"]["err"]), "{:.0f}")
    for f, h in (("stripe82/offset.json", "A"), ("stripe82/offset_b.json", "B")):
        d = load(f)
        if d:
            q = d["joint + plate prior"]
            put(f"Offset{h}Floor", q["floor"], "{:.1f}"), put(f"Offset{h}Frac", 100 * q["frac"], "{:.0f}"), put(f"Offset{h}Bad", 100 * q["bad"], "{:.0f}"), put(f"Offset{h}Wide", q["wide"], "{:.0f}")
    d = load("decam/single.json")
    if d:
        put("SingleStars", d["stars"], "{:d}"), put("SingleDetections", d["detections"], "{:,d}"), put("SingleKnown", d["known"], "{:.0f}"), put("SingleAll", d["all"], "{:.0f}")
        r = []
        for g, w in (("15-18", "Bright"), ("18-19", "Mid"), ("19-20", "Faint"), ("20-21.5", "Faintest")):
            v = d[f"own track {g}"]
            for m in ("plain", "tied", "joint"):
                put(f"Single{m.title()}Rms{w}", v[m]["rms"], "{:.1f}"), put(f"Single{m.title()}Ratio{w}", v[m]["ratio"]), put(f"Single{m.title()}Frame{w}", v[m]["frame"], "{:.1f}")
                r.append(v[m]["ratio"])
                if m != "plain":
                    put(f"Single{m.title()}Gain{w}", 100 * (1 - v[m]["relative"]), "{:.0f}"), put(f"Single{m.title()}GainSe{w}", 100 * v[m]["relative_se"], "{:.0f}" if v[m]["relative_se"] > 0.0095 else "{:.1f}")
            g3 = d[f"DR3 {g}"]
            put(f"SingleGaiaJointRatio{w}", g3["joint"]["ratio"]), put(f"SingleGaiaPlainRatio{w}", g3["plain"]["ratio"]), put(f"SingleGaiaJointGain{w}", 100 * (1 - g3["joint"]["relative"]), "{:.0f}")
        put("SingleRatioMin", min(r)), put("SingleRatioMax", max(r))
    d = load("decam/motions.json")
    if d:
        for m, v in d["methods"].items():
            put(f"Stack{m.title()}Ratio", v["ratio"]), put(f"Stack{m.title()}RatioSe", v["ratio_se"]), put(f"Stack{m.title()}Rms", v["rms"]), put(f"Stack{m.title()}Relative", v["relative"]), put(f"Stack{m.title()}RelativeSe", v["relative_se"])
        for k in ("Stars", "Gaia", "Exposures", "Withheld", "Seasons", "Blocks"):
            put("Stack" + k, d[k.lower()], "{:,d}")
        put("StackYears", d["years"], "{:.0f}"), put("StackMotions", d["n"], "{:d}")
        for k, v in d["noise"].items():
            put("Noise" + k.title().replace("_", ""), 100 * v if k in ("frac", "slope", "bad", "offset_frac") else v, "{:.0f}" if k in ("frac", "slope", "bad", "offset_frac", "wide") else "{:.1f}")
    for f in sorted((DATA / "simulations").glob("rubin_*.json"), key=lambda q: int(q.stem.split("_")[1]))[-1:]:
        d = load(f"simulations/{f.name}")
        put("RubinVisits", d["visits"], "{:d}"), put("RubinGaia", d["n_gaia"], "{:d}"), put("RubinFaint", d["n_faint"], "{:d}")
        for row, w in zip(d["table"].values(), ("Bright", "Mid", "Faint"), strict=True):
            for m, v in row.items():
                put(f"Rubin{m.title()}Pm{w}", v["pm"]), put(f"Rubin{m.title()}Ratio{w}", v["ratio"]), put(f"Rubin{m.title()}All{w}", v["ratio_all"])
    f = PAPER / "results.tex"
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    f.write_text("% Written by pyBAST/experiments/paper_numbers.py. Do not edit: rerun it.\n" + body)
    print(f"{len(macros)} numbers written to {f}")


if __name__ == "__main__":
    main()
