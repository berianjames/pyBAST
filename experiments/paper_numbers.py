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
from simulate_rubin import pooled

DATA = ROOT / "data"
PAPER = Path(os.environ.get("PYBAST_PAPER", Path.home() / "MyPapers" / "astrometry-paper"))
WORD = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 8: "Eight", 12: "Twelve", 20: "Twenty", 40: "Forty", 100: "Hundred", 300: "ThreeHundred"}
METHOD = {"joint + plate prior": "Plate", "joint": "Joint", "no distortion": "Affine", "no distortion + plate prior": "AffinePlate", "fit_then_gp": "Frozen", "fit_then_gp tuned": "Tuned", "fit_then_gp chosen": "Chosen", "local_linear": "Local"}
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
    """Every method at every number of stars: error ratio, the same from the median, rms, the median tie's rms, coverage, and ranges over N."""
    for m, rows in t.items():
        if m not in METHOD:
            continue
        k = METHOD[m]
        for n, r in rows.items():
            w = WORD[int(n)]
            put(f"{prefix}{k}Ratio{w}", r["ratio"]), put(f"{prefix}{k}RatioSe{w}", r["ratio_se"]), put(f"{prefix}{k}Rms{w}", mas(r["rms"]))
            put(f"{prefix}{k}Cov{w}", 100 * r["cov68"], "{:.0f}"), put(f"{prefix}{k}CovTwo{w}", 100 * r["cov95"], "{:.0f}")
            if "ratio_median" in r:
                put(f"{prefix}{k}Median{w}", r["ratio_median"]), put(f"{prefix}{k}Typical{w}", mas(r["rms_median"])), put(f"{prefix}{k}Worst{w}", 100 * r["worst_e"], "{:.0f}")
                put(f"{prefix}{k}FrameLo{w}", r["frame_lo"]), put(f"{prefix}{k}FrameHi{w}", r["frame_hi"])
        r = {int(n): v["ratio"] for n, v in rows.items()}
        for w, v in (("", list(r.values())), ("Four", [x for n, x in r.items() if n >= 4]), ("Twelve", [x for n, x in r.items() if n >= 12]), ("Hundred", [x for n, x in r.items() if n <= 100])):
            if v:
                put(f"{prefix}{k}RatioMin{w}", min(v)), put(f"{prefix}{k}RatioMax{w}", max(v))
        put(f"{prefix}{k}RatioSe", max(v["ratio_se"] for v in rows.values()))
    ours = t["joint + plate prior"]
    for m, w in (("no distortion", "Affine"), ("no distortion + plate prior", "AffinePlate"), ("fit_then_gp tuned", "Tuned"), ("fit_then_gp", "Frozen"), ("joint", "Joint")):  # percent by which our rms is smaller
        if m in t:
            g = {n: 100 * (1 - ours[n]["rms"] / t[m][n]["rms"]) for n in ours if n in t[m]}
            for n, v in g.items():
                put(f"{prefix}Gain{w}{WORD[int(n)]}", v, "{:.0f}")
            put(f"{prefix}Gain{w}Min", min(g.values()), "{:.0f}"), put(f"{prefix}Gain{w}Max", max(g.values()), "{:.0f}"), put(f"{prefix}{w}Agree", np.ceil(max(abs(v) for v in g.values())), "{:.0f}")
            print(prefix, w, "our rms is smaller by (%):", {n: round(v, 1) for n, v in g.items()})
    if "joint" in t and "rms_median" in t["joint"]["4"]:
        for n in ("4", "5"):
            put(f"{prefix}PriorTypical{WORD[int(n)]}", 100 * (1 - ours[n]["rms_median"] / t["joint"][n]["rms_median"]), "{:.0f}")


def few_star_table(sdss, decam):
    """The paper's table of error ratios and rms errors."""
    names = {"joint + plate prior": "Joint, plate prior", "joint": "Joint, no plate prior", "no distortion + plate prior": "Affine + scatter, plate prior", "no distortion": "Affine + scatter",
             "fit_then_gp": "Affine first, then GP", "fit_then_gp tuned": "Same, tuned at each $N$", "local_linear": "Locally weighted"}
    out = []
    for title, t in (("SDSS Stripe 82", sdss), ("DECam", decam)):
        out.append(f"\\hline\n\\multicolumn{{{len(NS) + 1}}}{{c}}{{{title}}} \\\\\n\\hline" if out else f"\\multicolumn{{{len(NS) + 1}}}{{c}}{{{title}}} \\\\\n\\hline")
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
    ra, rb = (pickle.load(open(DATA / "stripe82" / f, "rb"))["joint + plate prior"].err_scale for f in ("hyper.pkl", "hyper_b.pkl"))
    put("SdssErrScale", (ra + rb) / 2), put("DecamErrScale", pickle.load(open(DATA / "decam" / "few.pkl", "rb"))["hyper"]["joint + plate prior"].err_scale)
    d = load("decam/score.json")
    hyperparameters(), sdss_with_dr4()
    if d:
        few_star_table(t, d)
        table("Decam", d)
        for k, v in d["info"].items():
            put("Decam" + k.title(), 100 * v if k == "blunders" else v, "{:.0f}" if k == "blunders" else "{:,d}")
    d = load("stripe82/sensitivity.json")
    for n, v in d["training"].items():
        w = {"10": "Ten", "40": "Forty"}[n]
        put(f"Train{w}Draws", v["draws"], "{:d}"), put(f"Train{w}Mean", v["mean"]), put(f"Train{w}Sd", v["sd"]), put(f"Train{w}Lo", v["lo"]), put(f"Train{w}Hi", v["hi"]), put(f"Train{w}Worse", 100 * v["worse"], "{:.0f}"), put(f"Train{w}Percent", 100 * v["sd"], "{:.0f}")
    q = d["kernel"]
    base = q["ours"]["joint + plate prior"]
    for k, w in (("matern32", "Matern"), ("curlfree", "CurlFree")):
        r = [v["ratio"] for v in q["ours"][k].values()]
        put(f"Kernel{w}Min", min(r)), put(f"Kernel{w}Max", max(r)), put(f"Kernel{w}Worse", 100 * max(q["ours"][k][n]["rms"] / base[n]["rms"] - 1 for n in base), "{:.0f}")
    bare = q["no color"]["joint + plate prior"]
    put("NoColorWorse", 100 * max(abs(bare[n]["rms"] / base[n]["rms"] - 1) for n in base), "{:.1f}")
    for shape, w in (("M32", "Smooth"), ("exp", "Rough")):
        for m, k in (("fit_then_gp chosen", "Chosen"), ("fit_then_gp tuned", "Tuned")):
            r = q[f"rival {shape}"].get(m, a[m] if m in a else None)
            for n in ("3", "4", "5", "8"):
                put(f"Rival{w}{k}{WORD[int(n)]}", r[n]["ratio"])
            put(f"Rival{w}{k}Min", min(v["ratio"] for v in r.values())), put(f"Rival{w}{k}Max", max(v["ratio"] for v in r.values()))
    worse = [100 * (q["rival exp"]["fit_then_gp tuned"][n]["rms"] / base[n]["rms"] - 1) for n in ("3", "4", "5", "6")]
    put("RivalRoughTunedWorseMin", min(worse), "{:.0f}"), put("RivalRoughTunedWorseMax", max(worse), "{:.0f}")
    for n, w in (("5", "Five"), ("20", "Twenty")):
        put(f"Outside{w}", 100 * d["hull"][n]["outside"], "{:.0f}"), put(f"OutsideRatio{w}", d["hull"][n]["ratio_outside"]), put(f"InsideRatio{w}", d["hull"][n]["ratio_inside"])
    put("StrongRatio", d["strength"]["4"]["ratio"]), put("WeakRatio", d["strength"]["0"]["ratio"]), put("StrongAmp", d["strength"]["4"]["amp"] / d["strength"]["2"]["amp"], "{:.1f}")
    for n, v in d["alone"].items():
        w = WORD[int(n)]
        put(f"AloneNaive{w}", 100 * v["naive95"], "{:.0f}"), put(f"AloneWider{w}", v["half95"] / v["ours_half95"], "{:.1f}")
    for k, w in (("cov68", "Cov"), ("cov95", "CovTwo")):
        r = [100 * v[k] for v in d["alone"].values()]
        put(f"Alone{w}Min", min(r), "{:.0f}"), put(f"Alone{w}Max", max(r), "{:.0f}")
    d = load("stripe82/dr4_cuts_b.json")
    for k, w in (("stars", "Stars"), ("predicted", "Predicted"), ("missing", "Missing"), ("no_motion", "NoMotion"), ("ruwe", "Ruwe")):
        put(f"Cut{w}", d[k], "{:,d}")
    put("CutLost", d["missing"] + d["no_motion"] + d["ruwe"], "{:,d}")
    for k, w in (("both", "Both"), ("naive", "Naive"), ("dr3", "Three"), ("sdss", "Sdss"), ("position", "Pos"), ("position, no offset", "PosNaive")):
        put(f"All{w}", d["used_tests"][k]["all"]), put(f"AllRuwe{w}", d["with_ruwe_tests"][k]["all"]), put(f"AllMedian{w}", d["used_tests"][k]["median"])
        put(f"AllCov{w}", 100 * d["used_tests"][k]["cov68"], "{:.0f}"), put(f"AllCovTwo{w}", 100 * d["used_tests"][k]["cov95"], "{:.0f}")
    for n, v in load("decam/score_loose.json")["joint + plate prior"].items():
        put(f"DecamLoosePlateRatio{WORD[int(n)]}", v["ratio"]), put(f"DecamLoosePlateRatioSe{WORD[int(n)]}", v["ratio_se"])
    tests = [load(f"simulations/{w}.json")["table"] for w in ("model", "screen", "outliers")] + [t, load("decam/score.json")]
    put("FrozenManyExcess", max(v["ratio"] - q["joint + plate prior"][n]["ratio"] for q in tests for n, v in q["fit_then_gp"].items() if int(n) >= 20))
    put("SimBadTunedPercent", np.ceil(100 * max(abs(v["ratio"] - 1) for n, v in tests[2]["fit_then_gp tuned"].items() if int(n) >= 4)), "{:.0f}")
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
    put("SingleStars", d["stars"], "{:d}"), put("SingleDetections", d["detections"], "{:,d}"), put("SingleKnown", d["known"], "{:.0f}"), put("SingleAll", d["all"], "{:.0f}")
    name = {"plain": "Plain", "plain all": "PlainAll", "tied": "Tied", "joint": "Joint"}
    spread = {"Bright": [], "Faint": []}
    for g, w in (("15-18", "Bright"), ("18-19", "Mid"), ("19-20", "Faint"), ("20-21.5", "Faintest")):
        for truth, t2 in (("own track", ""), ("DR3", "Gaia"), ("DR3, displaced star left out", "GaiaClean")):
            v = d[f"{truth} {g}"]
            put(f"Single{t2}N{w}", v["stars"], "{:d}")
            for m, k in name.items():
                put(f"Single{t2}{k}Rms{w}", v[m]["rms"], "{:.1f}"), put(f"Single{t2}{k}Ratio{w}", v[m]["ratio"]), put(f"Single{t2}{k}RatioSe{w}", v[m]["ratio_se"])
                put(f"Single{t2}{k}Gain{w}", 100 * (1 - v[m]["relative"]), "{:.0f}"), put(f"Single{t2}{k}GainSe{w}", 100 * v[m]["relative_se"], "{:.0f}")
                if truth == "own track":
                    spread["Bright" if w in ("Bright", "Mid") else "Faint"].append(v[m]["ratio"])
    for w, r in spread.items():
        put(f"SingleRatioMin{w}", min(r)), put(f"SingleRatioMax{w}", max(r))
    d = load("decam/motions.json")
    if d:
        for m, v in d["methods"].items():
            put(f"Stack{m.title()}Ratio", v["ratio"]), put(f"Stack{m.title()}RatioSe", v["ratio_se"]), put(f"Stack{m.title()}Rms", v["rms"]), put(f"Stack{m.title()}Relative", v["relative"]), put(f"Stack{m.title()}RelativeSe", v["relative_se"])
        for k in ("Stars", "Gaia", "Exposures", "Withheld", "Seasons", "Blocks"):
            put("Stack" + k, d[k.lower()], "{:,d}")
        put("StackYears", d["years"], "{:.0f}"), put("StackMotions", d["n"], "{:d}")
        for k, v in d["noise"].items():
            put("Noise" + k.title().replace("_", ""), 100 * v if k in ("frac", "slope", "bad", "offset_frac") else v, "{:.0f}" if k in ("frac", "slope", "bad", "offset_frac", "wide") else "{:.1f}")
    for f in (DATA / "simulations").glob("rubin_150_*.json"):
        load(f"simulations/{f.name}")
    d = pooled()
    put("RubinVisits", d["visits"], "{:d}"), put("RubinStacks", {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}[d["stacks"]]), put("RubinGaia", d["n_gaia"], "{:.0f}"), put("RubinFaint", d["n_faint"], "{:.0f}")
    for row, w in zip(d["table"].values(), ("Bright", "Mid", "Faint"), strict=True):
        for m, v in row.items():
            k = m.title()
            put(f"Rubin{k}Pm{w}", v["pm"], "{:.3f}"), put(f"Rubin{k}PmSe{w}", v["pm_se"], "{:.3f}"), put(f"Rubin{k}Ratio{w}", v["ratio"]), put(f"Rubin{k}All{w}", v["ratio_all"]), put(f"Rubin{k}AllSe{w}", v["ratio_all_se"])
            put(f"Rubin{k}Over{w}", 100 * (v["over_joint"] - 1), "{:.0f}"), put(f"Rubin{k}OverSe{w}", 100 * v["over_joint_se"], "{:.0f}")
    f = PAPER / "results.tex"
    body = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    f.write_text("% Written by pyBAST/experiments/paper_numbers.py. Do not edit: rerun it.\n" + body)
    print(f"{len(macros)} numbers written to {f}")


if __name__ == "__main__":
    main()
