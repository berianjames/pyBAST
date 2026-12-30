"""Every number of our own in the two manuscripts, as a LaTeX macro that says where it comes from.

  python experiments/paper.py write     the macro files and tables in the manuscripts' folder, and experiments/results/index.tsv
  python experiments/paper.py check     do the manuscripts' files agree with the results in this repository? Are numbers typed where a macro belongs?

  ms.tex        Paper I: ties with priors on the camera, the air and the objects      results.tex
  stacks.tex    Paper II: deep stacks                                                 results_stacks.tex

The chain is  public data -> experiments/*/fetch.py -> experiments/*/run.py -> experiments/results/*.json -> this script -> macro -> text.
Each line of a macro file ends with the result file and the place in it; index.tsv adds the value in full, the papers that use it, and the command that
made the file. A value that does not come from a result file raises an error here, and a macro that is used but not defined stops LaTeX.

The manuscripts' folder is PYBAST_PAPER, by default ~/MyPapers/astrometry-paper. Macro names spell numbers out, since LaTeX names take letters only.
"""

import json
import math
import os
import re
import sys
from pathlib import Path

import record
from record import Value, load

PAPER = Path(os.environ.get("PYBAST_PAPER", Path.home() / "MyPapers" / "astrometry-paper"))
PAPERS = {"ms.tex": ("results.tex", "sec:data"), "stacks.tex": ("results_stacks.tex", "sec:decam")}  # its macros, and the section where our own work begins
OTHERS = {"ms.tex": ("sec:app_previous", "sec:app_model")}  # from here to there an appendix is about the work of others
NS = (3, 4, 5, 6, 8, 12, 20, 40)
WORD = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 8: "Eight", 12: "Twelve", 20: "Twenty", 40: "Forty", 100: "Hundred", 300: "ThreeHundred"}
SMALL = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
METHOD = {"joint + plate prior": "Plate", "joint": "Joint", "no distortion": "Affine", "no distortion + plate prior": "AffinePlate", "fit_then_gp": "Frozen", "fit_then_gp tuned": "Tuned", "fit_then_gp chosen": "Chosen", "local_linear": "Local"}
MAIN = "joint + plate prior"
FAINTNESS = {12.0: "Mid", 25.0: "Faint", 50.0: "Fainter"}  # centroid errors (mas) at which the shift of DECam centroids with brightness is quoted
macros, unclean = {}, set()


def put(name, value, fmt="{:.2f}"):
    """Define a macro. The value must come from a result file; ``fmt`` may be a function."""
    if not getattr(value, "src", None):
        raise TypeError(f"{name}: this value cannot say which result it comes from")
    if name in macros:
        raise KeyError(f"{name} is defined twice")
    text = fmt(value) if callable(fmt) else fmt.format(float(value))
    macros[name] = re.sub(r"(?<=\d),(?=\d)", "{,}", text).replace("-", "-" if callable(fmt) else "$-$"), value


def prefixed(pre):
    """put, for one of several data sets that go through the same code."""
    return lambda name, *a: put(pre + name, *a)


def text(name, words, source):
    """A word instead of a number, such as the name of a kernel; source is a value of the same file."""
    macros[name] = words, source


def signed(d, plus=False):
    """For use inside math: the sign as it is, or always one, but never a minus zero."""
    return lambda v: f"{round(float(v), d) + 0.0:{'+' if plus and round(float(v), d) else ''}.{d}f}"


def mas(v):
    return f"{float(v):.0f}" if v >= 20 else f"{float(v):.1f}"


def count(v):
    """As the AAS Journals set it: four digits closed up, five or more with commas."""
    return f"{int(v):,d}" if abs(v) >= 1e4 else f"{int(v)}"


def word(v):
    """A small number as a word, a larger one in digits."""
    return SMALL[int(v)] if v < len(SMALL) else count(v)


def up(v):
    return Value(math.ceil(v), v.src)


def tenth_log(v):
    """The common logarithm."""
    return Value(math.log10(v), v.src)


def root(v):
    return v**0.5


def effective(logp):
    """The effective error (mas, per axis) of positions with this mean log predictive density; see pybast.metrics.effective_error."""
    return math.e ** (-0.5 * logp - 0.5 * math.log(2 * math.pi) - 0.5)


def minutes(v):
    """An angle in arcminutes as AASTeX sets it."""
    return f"{int(v)}\\farcm{round(10 * (float(v) % 1))}"


def degrees(v):
    return f"{int(v)}\\fdg{100 * (float(v) % 1):02.0f}"


def arcsec(v):
    return f"{int(v)}\\farcs{round(10 * (float(v) % 1))}"


def month(v):
    """Year and month of an ISO date, in the order of the AAS Journals."""
    return f"{v[:4]} {('January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December')[int(v[5:7]) - 1]}"


# --- the parts of the paper ---------------------------------------------------------------------------------------------------


def table(prefix, t):
    """Every method at every number of stars: error ratio, the same from the median, rms, the median tie's rms, coverage, and ranges over N."""
    for m, rows in t.items():
        if m not in METHOD:
            continue
        k = METHOD[m]
        for n, r in rows.items():
            w = WORD[int(n)]
            put(f"{prefix}{k}Ratio{w}", r["ratio"]), put(f"{prefix}{k}RatioSe{w}", r["ratio_se"]), put(f"{prefix}{k}Rms{w}", r["rms"], mas)
            put(f"{prefix}{k}Cov{w}", 100 * r["cov68"], "{:.0f}"), put(f"{prefix}{k}CovTwo{w}", 100 * r["cov95"], "{:.0f}"), put(f"{prefix}{k}Eff{w}", effective(r["logp"]), mas)
            if "ratio_median" in r:
                put(f"{prefix}{k}Median{w}", r["ratio_median"]), put(f"{prefix}{k}Typical{w}", r["rms_median"], mas), put(f"{prefix}{k}Worst{w}", 100 * r["worst_e"], "{:.0f}")
                put(f"{prefix}{k}FrameLo{w}", r["frame_lo"]), put(f"{prefix}{k}FrameHi{w}", r["frame_hi"])
        r = {int(n): v["ratio"] for n, v in rows.items()}
        for w, v in (("", list(r.values())), ("Four", [x for n, x in r.items() if n >= 4]), ("Hundred", [x for n, x in r.items() if n <= 100])):
            if v:
                put(f"{prefix}{k}RatioMin{w}", min(v)), put(f"{prefix}{k}RatioMax{w}", max(v))
        put(f"{prefix}{k}RatioSe", max(v["ratio_se"] for v in rows.values()))
    ours = t[MAIN]
    for m, rows in t.items():  # how much larger the effective error is than ours
        for n, r in rows.items() if m in METHOD and m != MAIN else ():
            if n in ours:
                put(f"{prefix}{METHOD[m]}EffOver{WORD[int(n)]}", effective(r["logp"]) / effective(ours[n]["logp"]), "{:.2f}")
    for m, w in (("no distortion", "Affine"), ("no distortion + plate prior", "AffinePlate"), ("fit_then_gp tuned", "Tuned"), ("fit_then_gp", "Frozen"), ("joint", "Joint")):  # percent by which our rms is smaller
        if m in t:
            g = {n: 100 * (1 - ours[n]["rms"] / t[m][n]["rms"]) for n in ours if n in t[m]}
            for n, v in g.items():
                put(f"{prefix}Gain{w}{WORD[int(n)]}", v, "{:.0f}")
            put(f"{prefix}Gain{w}Min", min(g.values()), "{:.0f}"), put(f"{prefix}Gain{w}Max", max(g.values()), "{:.0f}"), put(f"{prefix}{w}Agree", up(max(abs(v) for v in g.values())), "{:.0f}")
    if "joint" in t and "rms_median" in t["joint"]["4"]:
        for n in ("4", "5"):
            put(f"{prefix}PriorTypical{WORD[int(n)]}", 100 * (1 - ours[n]["rms_median"] / t["joint"][n]["rms_median"]), "{:.0f}")


def simulations():
    T = []
    for w, p in (("model", "SimModel"), ("screen", "Sim"), ("outliers", "SimBad")):
        d = load(f"simulations/{w}")
        table(p, d["table"])
        T.append(d["table"])
    s = d["made"]["settings"]
    for k, n, f in (("query", "Query", word), ("exposures", "Exposures", count), ("exposures_beyond_40", "ExposuresBeyond", count), ("training", "Training", count), ("fewest", "Fewest", count), ("most", "Most", count), ("shift_mas", "Shift", "{:.0f}"), ("linear_mas", "Linear", "{:.0f}"), ("amplitude_mas", "Amp", "{:.0f}"), ("amplitude_factor", "AmpFactor", "{:.1f}"), ("jitter_mas", "Jitter", "{:.0f}"), ("bad_percent", "Bad", "{:.0f}"), ("bad_arcsec", "BadSize", arcsec), ("width", "Width", "{:.0f}"), ("height", "Height", "{:.0f}"), ("centroid_lo", "CentroidLo", "{:.0f}"), ("centroid_hi", "CentroidHi", "{:.0f}")):
        put(f"SimSet{n}", s[k], f)
    x = load("simulations/reach")
    put("SimSetReachLo", min(x["screen"], x["kernel"]), "{:.0f}"), put("SimSetReachHi", max(x["screen"], x["kernel"]), "{:.0f}")
    put("SimBadTunedPercent", up(100 * max(abs(v["ratio"] - 1) for n, v in T[2]["fit_then_gp tuned"].items() if int(n) >= 4)), "{:.0f}")
    return T


KERNEL = {"exp": "exponential", "matern32": "Mat\\'ern-3/2"}


def learned(prefix, d):
    text(f"{prefix}Kernel", KERNEL[d["kernel"]], d["plate_sd"])
    put(f"{prefix}PlateSd", d["plate_sd"], "{:.0f}"), put(f"{prefix}PlateParts", d["plate_parts"], "{:.1f}"), put(f"{prefix}ErrScale", d["err_scale"])
    put(f"{prefix}DistortOne", d["distortion_1arcmin"], "{:.0f}"), put(f"{prefix}DistortFive", d["distortion_5arcmin"], "{:.0f}")
    put(f"{prefix}SigOut", d["sig_out"], arcsec), put(f"{prefix}Pout", 100 * d["p_out"], "{:.1f}")
    x = d["linear"]
    put(f"{prefix}LinearLeast", x["least"], "{:.0f}"), put(f"{prefix}LinearMost", x["most"], "{:.0f}"), put(f"{prefix}Rotation", x["rotation"], "{:.0f}"), put(f"{prefix}Scale", x["scale"], "{:.0f}")
    put(f"{prefix}ShearLo", min(x["shear_plus"], x["shear_cross"]), "{:.0f}"), put(f"{prefix}ShearHi", max(x["shear_plus"], x["shear_cross"]), "{:.0f}")


def sdss():
    i, f = load("sdss/images"), load("sdss/facts")
    for k, n, fmt in (("frames", "Images", count), ("scans", "Scans", count), ("patches", "Patches", count), ("stars", "AllStars", count), ("detections", "AllDetections", count), ("median_stars", "MedianStars", "{:.0f}")):
        put(f"Sdss{n}", i[k], fmt)
    put("SdssFirstYear", i["first_year"], lambda v: f"{int(v)}"), put("SdssLastYear", i["last_year"], lambda v: f"{int(v)}")
    x, y = f["facts"], f["limits"]
    put("SdssExposure", x["exposure_time_s"], "{:.0f}"), put("SdssAcross", x["frame_across_scan_arcmin"], minutes), put("SdssAlong", x["frame_along_scan_arcmin"], minutes)
    put("SdssRaLo", y["ra_min"], "{:.0f}"), put("SdssRaHi", y["ra_max"], "{:.0f}"), put("SdssGLimit", y["g_limit"], "{:.0f}"), put("SetRuwe", y["ruwe_limit"], "{:.1f}")
    lost = next(w for w in x["white_dwarf_table"] if w["epochs"] == 0)
    put("WdSelected", x["white_dwarfs"], word), put("WdLostDistance", lost["nearest_source_arcsec"], arcsec), put("WdLostNeighbor", lost["nearest_source_g_mag"], "{:.0f}")
    s = i["made"]["settings"]
    put("SetTrain", s["n_train"], count), put("SetTest", s["n_test"], count), put("SetReps", s["reps"], word), put("SetClip", s["limit"], "{:.0f}"), put("SetGp", s["n_gp"], count)
    p = load("sdss/pooled")
    t = p["table"]
    table("Sdss", t), learned("Sdss", p["learned"]), put("SetPlateScale", p["learned"]["plate_scale"], "{:.0f}")
    for k, v in t["info"].items():
        put("Sdss" + k.title(), 100 * v if k == "blunders" else v, "{:.1f}" if k == "blunders" else count)
    put("SdssHalfMin", p["halves"][0]), put("SdssHalfMax", p["halves"][1])
    put("SdssOff", up(100 * max(abs(v["ratio"] - 1) for v in t[MAIN].values()) - 0.5), "{:.0f}")
    put("SharedError", up(10 * p["learned"]["shared_error"]) / 10, "{:.1f}"), put("OwnColor", 100 * p["learned"]["extra_sd"], "{:.0f}")
    return t


def refraction():
    r, c, d, b = load("sdss/refraction"), load("sdss/refraction_color"), load("decam/refraction"), load("gaia/refraction_published")
    for k, n in (("one", "AirOne"), ("east", "AirEast"), ("north", "AirNorth"), ("without_optics", "AirAlone")):
        put(n, r[k], "{:.3f}"), put(n + "Err", r[k + "_err"], "{:.3f}")
    put("AirEastLo", r["zenith_east"][0], signed(2)), put("AirEastHi", r["zenith_east"][1], signed(2)), put("AirNorthLo", r["zenith_north"][0]), put("AirNorthHi", r["zenith_north"][1])
    put("HourLo", r["hour_angle"][0], signed(0)), put("HourHi", r["hour_angle"][1], signed(0))
    put("LateralNorth", abs(r["lateral_north"]), "{:.4f}"), put("LateralEast", abs(r["lateral_east"]), "{:.4f}"), put("ScanScatter", r["scan_scatter"][0]), put("AirAloneBias", 100 * (r["one"] - r["without_optics"]) / r["one"], "{:.0f}")
    put("OpticsFirst", r["optics"][0][1][0], signed(2, plus=True)), put("OpticsLast", r["optics"][-1][1][0], signed(2, plus=True))
    # what the departure of the north component from the common strength means for a star: over the range of tan z cos q, for the 5-95% range of colors
    put("AirNorthEffect", (r["north"] - r["one"]) * (r["zenith_north"][1] - r["zenith_north"][0]) * c["span"] / 2, "{:.1f}")
    put("AirTemperature", b["air"]["sdss"]["temperature"], "{:.0f}"), put("ColorZero", c["zero"], "{:.1f}")
    # DECam's shift with brightness along the direction of the zenith, relative to a star whose centroid is good to TiltZero mas
    t = d["tilt"]
    same = t["same"]["r, i, z"]
    put("TiltZero", t["zero"], "{:.0f}"), put("TiltSameChi", same["chi2"], "{:.0f}"), put("TiltSameDof", same["dof"], "{:.0f}")
    for band in "griz":
        for e, v, se in zip(t["error"], d["bands"][band]["tilt"], d["bands"][band]["tilt_se"], strict=True):
            if FAINTNESS.get(float(e)) == "Faint":
                put(f"Tilt{band.upper()}", abs(v), "{:.1f}"), put(f"Tilt{band.upper()}Err", se, "{:.1f}")
    for e, v, se in zip(same["error"], same["mean"], same["se"], strict=True):
        if float(e) in FAINTNESS:
            w = FAINTNESS[float(e)]
            put(f"Tilt{w}Error", e, "{:.0f}"), put(f"Tilt{w}", abs(v), "{:.1f}"), put(f"Tilt{w}Err", se, "{:.1f}")
    put("ColorBins", Value(len(c["bins"]), c["span"].src), word), put("ColorSpan", c["span"], "{:.0f}")
    put("ColorStrength", c["strength_without_reddest"], "{:.3f}"), put("ColorStrengthErr", c["strength_without_reddest_se"], "{:.3f}"), put("ColorStrengthAll", c["strength"], "{:.3f}"), put("ColorStrengthAllErr", c["strength_se"], "{:.3f}")
    *most, red = c["bins"]
    d_ = [x["measured"] - x["predicted"] for x in most]
    put("ColorRms", (sum(x**2 for x in d_) / len(d_)) ** 0.5, "{:.1f}"), put("ColorLargest", max(abs(x) for x in d_), "{:.1f}"), put("ColorReddest", red["low"], "{:.1f}")
    put("ColorRedMeasured", red["measured"], signed(1)), put("ColorRedMeasuredErr", red["err"], "{:.1f}"), put("ColorRedPredicted", red["predicted"], signed(1))
    for v in b["bands"].values():
        assert v["measured"].src
    for band, w in (("g", "G"), ("r", "R"), ("i", "I"), ("z", "Z")):
        v, q = d["bands"][band], b["bands"][band]
        put(f"Air{w}Mag", v["per_mag"], "{:.1f}"), put(f"Air{w}MagErr", v["per_mag_se"], "{:.1f}"), put(f"Air{w}Predicted", v["per_mag_predicted"], "{:.1f}"), put(f"Air{w}Published", q["measured"], "{:.1f}")
        put(f"Air{w}Slope", v["slope"]), put(f"Air{w}SlopeErr", v["slope_se"], "{:.3f}"), put(f"Air{w}Stars", v["stars"], count)
    put("AirGNaiveErr", d["bands"]["g"]["naive_se"], "{:.3f}")
    ratio = b["bands"]["g"]["predicted"] / b["bands"]["r"]["predicted"]
    put("AirGOverR", Value(round(ratio), ratio.src), word)


def color():
    s, d = load("sdss/color_pooled"), load("decam/color")
    for pre, t in (("Col", s["table"]), ("ColG", d["bands"]["g"]["table"]), ("ColR", d["bands"]["r"]["table"])):
        for m, groups in t.items():
            for g, rows in groups.items():
                for n, v in rows.items():
                    k = f"{pre}{m.title()}{g.title()}"
                    w = WORD[int(n)]
                    put(f"{k}Rms{w}", v["rms"], mas), put(f"{k}Ratio{w}", v["ratio"]), put(f"{k}Toward{w}", -v["up"], signed(1)), put(f"{k}TowardErr{w}", v["up_se"], "{:.1f}")  # how far measured positions are displaced toward the zenith
    put("ColGBlueStars", d["bands"]["g"]["table"]["predicted"]["blue"]["20"]["stars"], word)
    for h, w in (("", "A"), ("_b", "B")):
        m = load(f"sdss/motions{h}")
        put(f"MotionStars{w}", m["stars"], count)
    p = load("sdss/motions_pooled")
    put("MotionStars", p["stars"], count), put("MotionFar", p["far"], word), put("SetEpochs", p["min_epochs"], count)
    for m, k in (("ours", "Ours"), ("fixed color", "Fixed"), ("no color", "NoColor"), ("affine", "Affine")):
        for g, v in p["methods"][m].items():
            w = {"all": "", "G<18": "Bright", "18-19": "Mid", "19-20": "Faint", "G>20": "Faintest"}.get(g, g.title())
            put(f"Px{k}{w}", v["parallax"]["mean"], signed(1, plus=True)), put(f"Px{k}{w}Err", v["parallax"]["mean_se"], "{:.1f}"), put(f"Px{k}{w}Ratio", v["parallax"]["ratio"])
            put(f"Pm{k}{w}Ratio", root((v["pmra"]["ratio"] ** 2 + v["pmdec"]["ratio"] ** 2) / 2)), put(f"PmRa{k}{w}", v["pmra"]["mean"], signed(2, plus=True)), put(f"PmRa{k}{w}Err", v["pmra"]["mean_se"])
            put(f"PxErr{k}{w}", v["parallax"]["quoted"], "{:.1f}"), put(f"PmErr{k}{w}", v["pmra"]["quoted"])


def sensitivity(ours):
    d = load("sdss/sensitivity")
    for n, v in d["training"].items():
        w = {"10": "Ten", "40": "Forty"}[n]
        put(f"Train{w}Draws", v["draws"], word), put(f"Train{w}Mean", v["mean"]), put(f"Train{w}Sd", v["sd"]), put(f"Train{w}Lo", v["lo"]), put(f"Train{w}Hi", v["hi"]), put(f"Train{w}Worse", 100 * v["worse"], "{:.0f}"), put(f"Train{w}Percent", 100 * v["sd"], "{:.0f}")
    q = d["kernel"]
    base = q["ours"][MAIN]
    for k, w in (("exp", "Exp"), ("matern32", "Matern"), ("curlfree", "CurlFree")):
        if k in q["ours"]:
            r = [v["ratio"] for v in q["ours"][k].values()]
            worse = [100 * (q["ours"][k][n]["rms"] / base[n]["rms"] - 1) for n in base]
            put(f"Kernel{w}Min", min(r)), put(f"Kernel{w}Max", max(r)), put(f"Kernel{w}Worse", max(worse), "{:.0f}"), put(f"Kernel{w}Agree", up(max(abs(v) for v in worse)), "{:.0f}")
            put(f"Kernel{w}Few", up(max(abs(v) for v, n in zip(worse, base, strict=True) if int(n) <= 5)), "{:.0f}")
    for shape, w in (("M32", "Smooth"), ("exp", "Rough")):
        for m, k in (("fit_then_gp chosen", "Chosen"), ("fit_then_gp tuned", "Tuned")):
            r = q[f"rival {shape}"].get(m)
            if r is None:
                continue
            for n in ("3", "4", "5", "8"):
                put(f"Rival{w}{k}{WORD[int(n)]}", r[n]["ratio"])
            put(f"Rival{w}{k}Min", min(v["ratio"] for v in r.values())), put(f"Rival{w}{k}Max", max(v["ratio"] for v in r.values()))
            worse = [100 * (r[n]["rms"] / base[n]["rms"] - 1) for n in ("3", "4", "5", "6")]
            put(f"Rival{w}{k}WorseMin", min(worse), "{:.0f}"), put(f"Rival{w}{k}WorseMax", max(worse), "{:.0f}")
    for n, w in (("5", "Five"), ("20", "Twenty")):
        put(f"Outside{w}", 100 * d["hull"][n]["outside"], "{:.0f}"), put(f"OutsideRatio{w}", d["hull"][n]["ratio_outside"]), put(f"InsideRatio{w}", d["hull"][n]["ratio_inside"])
    put("StrongRatio", d["strength"]["4"]["ratio"]), put("WeakRatio", d["strength"]["0"]["ratio"]), put("StrongAmp", d["strength"]["4"]["amp"] / d["strength"]["2"]["amp"], "{:.1f}")
    for n, v in d["alone"].items():
        w = WORD[int(n)]
        put(f"AloneNaive{w}", 100 * v["naive95"], "{:.0f}"), put(f"AloneWider{w}", v["half95"] / v["ours_half95"], "{:.1f}")
    for k, w in (("cov68", "Cov"), ("cov95", "CovTwo")):
        r = [100 * v[k] for v in d["alone"].values()]
        put(f"Alone{w}Min", min(r), "{:.0f}"), put(f"Alone{w}Max", max(r), "{:.0f}")
    x = load("sdss/example_distortion")
    put("ExAffine", x["rms_affine"], "{:.0f}"), put("ExTie", x["rms_tie"], "{:.0f}"), put("ExHeld", x["held_out"], count), put("ExStars", x["reference_stars"], count), put("ExAmp", x["amplitude"] / x["typical_amplitude"], "{:.1f}")


def short(name):
    """J2248$-$0054 for J224845.98-005407.3."""
    return re.sub(r"^J(\d{4})[\d.]*([+-])(\d{4}).*", lambda m: f"J{m[1]}{'$-$' if m[2] == '-' else '$+$'}{m[3]}", name)


def white_dwarfs():
    d, f = load("sdss/dwarfs"), load("sdss/dwarfs_few")
    S = d["stars"]
    put("WdStars", d["n"], word), put("WdEpochsMin", min(r["epochs"] for r in S.values()), count), put("WdEpochsMax", max(r["epochs"] for r in S.values()), count), put("WdFast", d["made"]["settings"]["fast"], count), put("WdNearest", d["made"]["settings"]["nearest"], count)
    name = {"survey": "Survey", "shift": "Shift", "affine, shift": "AffineShift", "affine": "Affine", "affine + GP": "Frozen", "local": "Local", "no color": "NoColor", "ours": "Ours"}
    for pre, summary in (("Wd", d["summary"]), ("WdFew", f["summary"])):
        for m, v in summary.items():
            put(f"{pre}{name[m]}Over", v["pm_over_ours"]), put(f"{pre}{name[m]}OverLo", v["pm_over_ours_lo"], "{:.1f}"), put(f"{pre}{name[m]}OverHi", v["pm_over_ours_hi"], "{:.1f}")
            put(f"{pre}{name[m]}PxMean", v["parallax_mean"], signed(1, plus=True)), put(f"{pre}{name[m]}PxMeanErr", v["parallax_mean_err"], "{:.1f}")
            put(f"{pre}{name[m]}Rms", v["pm_rms"], "{:.1f}"), put(f"{pre}{name[m]}Ratio", v["pm_ratio"]), put(f"{pre}{name[m]}Quoted", v["pm_median_err"], "{:.1f}"), put(f"{pre}{name[m]}Px", v["parallax_rms"], "{:.1f}"), put(f"{pre}{name[m]}PxRatio", v["parallax_ratio"])
    for pre, summary in (("Wd", d["summary"]), ("WdFew", f["summary"])):
        others = [summary[m] for m in ("shift", "affine", "affine + GP", "local")]
        put(f"{pre}OverLo", min(v["pm_over_ours_lo"] for v in others), "{:.1f}"), put(f"{pre}OverHi", max(v["pm_over_ours_hi"] for v in others), "{:.1f}"), put(f"{pre}OverLeast", min(v["pm_over_ours"] for v in others)), put(f"{pre}OverMost", max(v["pm_over_ours"] for v in others))
    put("WdFewStars", f["made"]["settings"]["few"], word), put("WdFewDraws", f["made"]["settings"]["draws"], count), put("WdFewBright", f["made"]["settings"]["bright"], "{:.0f}"), put("SurveyScatterLo", min(v for h in d["survey_scatter"] for v in h), "{:.0f}"), put("SurveyScatterHi", max(v for h in d["survey_scatter"] for v in h), "{:.0f}")
    total = lambda v, e: (root(v[0] ** 2 + v[1] ** 2), root((v[0] * e[0]) ** 2 + (v[1] * e[1]) ** 2) / root(v[0] ** 2 + v[1] ** 2))
    for star, w in (("2650215312368206976", "Talk"), ("2654423998066862464", "Second")):
        r = S[star]
        for key, k in (("ours", "Ours"), ("affine", "Affine"), ("survey", "Survey")):
            v, e = total(r[key]["value"][3:], r[key]["err"][3:])
            put(f"{w}{k}", v, "{:.1f}"), put(f"{w}{k}Err", e, "{:.1f}")
        v, e = total(r["dr4"][3:], r["dr4_err"][3:])
        put(f"{w}DrFour", v, "{:.1f}"), put(f"{w}DrFourErr", e, "{:.1f}"), put(f"{w}Published", r["published"][0], "{:.0f}"), put(f"{w}PublishedErr", r["published"][1], "{:.0f}"), put(f"{w}Epochs", r["epochs"], count), put(f"{w}G", r["G"], "{:.1f}")
    q = load("sdss/dwarfs_posterior")
    M, x, s = q["stars"], q["summary"], q["made"]["settings"]
    c = M[q["shown"]]
    text("CornerName", short(c["name"]), c["G"]), put("CornerEpoch", c["epoch"], lambda v: f"{math.floor(v)}")
    put("CornerPx", c["median"][2], "{:.1f}"), put("CornerPxPlus", c["plus"][2], "{:.1f}"), put("CornerPxMinus", c["minus"][2], "{:.1f}"), put("CornerPxFour", c["dr4"][2]), put("CornerPxFourErr", c["dr4_err"][2])
    put("McWalkers", s["walkers"], count), put("McSteps", s["steps"], count), put("McFewest", x["fewest_samples"], lambda v: count(100 * math.floor(v / 100))), put("McRatio", x["ratio"]), put("McDetected", x["detected"], word)
    put("McWider", 100 * (x["wider"] - 1), "{:.0f}"), put("McWiderMost", 100 * (x["wider_most"] - 1), "{:.0f}"), put("McErrLeast", min(v["sd"][2] for v in M.values()), "{:.0f}"), put("McErrMost", max(v["sd"][2] for v in M.values()), "{:.0f}")
    cell = lambda v, e, plus="+": f"${float(v):{plus}.1f}$ ({float(e):.1f})"
    rows = []
    for k, r in S.items():
        c = [short(r["name"]), f"{float(r['G']):.1f}", f"{float(r['bp_rp']):.2f}", f"{int(r['epochs'])}", f"${float(r['dr4'][3]):.1f}$", f"${float(r['dr4'][4]):.1f}$", f"{float(r['dr4'][2]):.2f} ({float(r['dr4_err'][2]):.2f})"]
        c += [cell(r[m]["delta"][j], r[m]["err"][j]) for m in ("survey", "ours") for j in (3, 4)] + [cell(M[k]["median"][2], M[k]["sd"][2], "")]
        rows.append(" & ".join(c) + r" \\")
    return "\n".join(rows)


def blind():
    d = load("stripe82/dr4_cuts_b")
    for k, w in (("stars", "Stars"), ("predicted", "Predicted"), ("missing", "Missing"), ("no_motion", "NoMotion"), ("ruwe", "Ruwe")):
        put(f"Cut{w}", d[k], count)
    put("CutLost", d["missing"] + d["no_motion"] + d["ruwe"], count)
    for k, w in (("both", "Both"), ("naive", "Naive"), ("dr3", "Three"), ("sdss", "Sdss"), ("position", "Pos"), ("position, no offset", "PosNaive")):
        put(f"All{w}", d["used_tests"][k]["all"]), put(f"AllRuwe{w}", d["with_ruwe_tests"][k]["all"])
    first = load("stripe82/first/dr4_compare")[MAIN]["all"]
    put("FirstOpenedSdss", first["sdss"]["ratio"]), put("FirstOpenedBoth", first["both"]["ratio"])
    d = load("stripe82/dr4_compare_b")[MAIN]
    for g, w in (("all", ""), ("G<18", "Bright"), ("18-19", "Mid"), ("19-20", "Faint"), ("G>20", "Faintest")):
        r = d[g]
        put(f"BlindN{w}", r["n"], count), put(f"BlindGain{w}", 100 * (1 - r["both"]["err"] / r["dr3"]["err"]), "{:.0f}")
        for s, k in (("dr3", "Three"), ("sdss", "Sdss"), ("naive", "Naive"), ("both", "Both"), ("position, no offset", "PosNaive"), ("position", "Pos")):
            put(f"Blind{k}Ratio{w}", r[s]["ratio"]), put(f"Blind{k}Nested{w}", r[s]["nested"])
    q = load("stripe82/offset_b")[MAIN]
    put("OffsetFloor", q["floor"], "{:.1f}"), put("OffsetFrac", 100 * q["frac"], "{:.0f}"), put("OffsetBad", 100 * q["bad"], "{:.0f}"), put("OffsetWide", q["wide"], "{:.0f}")
    s = load("stripe82/summary")
    put("AddToFourFaint", s["adds_to_dr4"]["19-20"], "{:.0f}"), put("AddToFourFaintest", s["adds_to_dr4"]["20-21"], "{:.0f}")
    w = s["dwarf"]
    put("DwarfEpochs", w["epochs"], count)
    for i, c in enumerate(("Ra", "Dec")):
        for k, n in (("predicted", ""), ("dr3", "Three"), ("dr4", "Four")):
            put(f"Dwarf{n}{c}", w[k][i], signed(2)), put(f"Dwarf{n}{c}Err", w[k + "_err"][i])


def decam():
    f = load("decam/facts")
    x = f["facts"]
    text("DecamFirst", month(x["first_date_utc"]), x["exposures"]), text("DecamLast", month(x["last_date_utc"]), x["exposures"])
    put("DecamWidth", x["field_width_deg"], degrees), put("DecamHeight", x["field_height_deg"], degrees), put("DecamExpMin", x["exposure_time_s"]["min"], "{:.0f}"), put("DecamExpMax", x["exposure_time_s"]["max"], "{:.0f}")
    d = load("decam/score")
    table("Decam", d["table"]), learned("Decam", d["learned"])
    for k, v in d["table"]["info"].items():
        put("Decam" + k.title(), 100 * v if k == "blunders" else v, "{:.0f}" if k == "blunders" else count)
    put("DecamRefs", d["reference_stars"], "{:.0f}"), put("RedG", abs(d["learned"]["red"]), "{:.0f}"), put("RedLimit", d["learned"]["red_limit"], "{:.0f}")
    x = load("decam/score_width")["table"]
    for n, w in (("3", "Three"), ("4", "Four"), ("5", "Five")):
        put(f"OneWidthRms{w}", x["one width"][n]["rms"], mas), put(f"OneWidthRatio{w}", x["one width"][n]["ratio"]), put(f"OneWidthWorse{w}", 100 * (x["one width"][n]["rms"] / x[MAIN][n]["rms"] - 1), "{:.0f}")
    x = load("decam/score_loose")
    put("DecamLooseLeft", x["left_out"], word)
    for n, v in x["table"][MAIN].items():
        put(f"DecamLoosePlateRatio{WORD[int(n)]}", v["ratio"])
    stack("decam", "")
    return d["table"]


def stack(folder, pre):
    """One exposure at full density, and the motions from the stack, for a DECam field."""
    s = load(f"{folder}/single")
    put(f"{pre}SingleStars", s["stars"], count), put(f"{pre}SingleDetections", s["detections"], count), put(f"{pre}SingleKnown", s["known"], "{:.0f}"), put(f"{pre}SingleAll", s["all"], "{:.0f}")
    spread = {"Bright": [], "Faint": []}
    for g, w in (("15-18", "Bright"), ("18-19", "Mid"), ("19-20", "Faint"), ("20-21.5", "Faintest")):
        for truth, t in (("own track", ""), ("DR4", "Gaia"), ("DR4, displaced star left out", "GaiaClean")):
            v = s[f"{truth} {g}"]
            put(f"{pre}Single{t}N{w}", v["stars"], count)
            for m, k in {"plain": "Plain", "plain all": "PlainAll", "tied": "Tied", "joint": "Joint"}.items():
                put(f"{pre}Single{t}{k}Rms{w}", v[m]["rms"], "{:.1f}"), put(f"{pre}Single{t}{k}Ratio{w}", v[m]["ratio"]), put(f"{pre}Single{t}{k}RatioSe{w}", v[m]["ratio_se"])
                put(f"{pre}Single{t}{k}Gain{w}", 100 * (1 - v[m]["relative"]), "{:.0f}"), put(f"{pre}Single{t}{k}GainSe{w}", 100 * v[m]["relative_se"], "{:.0f}")
                if truth == "own track":
                    spread["Bright" if w in ("Bright", "Mid") else "Faint"].append(v[m]["ratio"])
    for w, r in spread.items():
        put(f"{pre}SingleRatioMin{w}", min(r)), put(f"{pre}SingleRatioMax{w}", max(r))
    m = load(f"{folder}/motions")
    for k, v in m["methods"].items():
        w = k.title()
        put(f"{pre}Stack{w}Ratio", v["ratio"]), put(f"{pre}Stack{w}RatioSe", v["ratio_se"]), put(f"{pre}Stack{w}Rms", v["rms"]), put(f"{pre}Stack{w}Relative", v["relative"]), put(f"{pre}Stack{w}RelativeSe", v["relative_se"])
        put(f"{pre}Stack{w}RatioEast", v["axes"][0]), put(f"{pre}Stack{w}RatioNorth", v["axes"][1])
    for k in ("stars", "gaia", "exposures", "withheld", "seasons", "blocks", "nights"):
        put(f"{pre}Stack" + k.title(), m[k], count)
    put(f"{pre}StackKnown", m["gaia"] - m["withheld"], count)
    put(f"{pre}StackYears", m["years"], "{:.0f}"), put(f"{pre}StackMotions", m["n"], count), put(f"{pre}StackBeyond", m["beyond5"], word), put(f"{pre}NoiseFrac", 100 * m["noise"]["frac"], "{:.0f}"), put(f"{pre}NoiseFloor", m["noise"]["floor"], "{:.1f}")


KNOWN = {"0": "Zero", "1": "One", "3": "Three", "5": "Five", "10": "Ten", "20": "Twenty", "40": "Forty"}  # stars with a Gaia motion
TREATED = {"left out": "Out", "at rest": "Rest", "wide": "Wide", "wide, centered": "Centered", "learned": "Learned", "learned, around": "Around"}
PIXEL, SEEING = 200.0, 700.0  # mas: a pixel of the Rubin camera; width at half maximum of a typical image


def objects():
    """Two occasions of the DECam field tied to each other with DR4 hidden for most stars, and the population that is learned."""
    d = load("decam/hidden")
    for part, pre in (("real", "Obj"), ("simulated", "ObjSim")):
        for how, row in d[part]["0-19"].items():
            for k, v in row.items():
                n = f"{pre}{TREATED[how]}", KNOWN[k]
                put("Rms".join(n), v["rms"], "{:.1f}"), put("RmsSe".join(n), v["rms_se"], "{:.1f}"), put("Ratio".join(n), v["ratio"]), put("RatioSe".join(n), v["ratio_se"]), put("Eff".join(n), v["effective"], "{:.1f}")
        r = [v["ratio"] for how in ("learned", "learned, around") for v in d[part]["0-19"][how].values()]
        put(f"{pre}LearnedRatioMin", min(r)), put(f"{pre}LearnedRatioMax", max(r))
    t = d["real"]["0-19"]
    for k, n, f in (("pairs", "Pairs", count), ("gap", "Gap", "{:.1f}"), ("others", "Others", "{:.0f}"), ("without_gaia", "NoGaia", "{:.0f}"), ("targets", "Targets", "{:.0f}"), ("quasars", "Quasars", word), ("around", "AroundStars", count), ("images", "Images", "{:.0f}")):
        put(f"Obj{n}", d[k], f)
    drift = root(t["at rest"]["1"]["rms"] ** 2 - t["learned"]["40"]["rms"] ** 2) / d["gap_rms"]  # of the frame, per axis: what a good tie would leave is taken off
    put("ObjDrift", drift, "{:.0f}"), put("ObjDriftDecade", 10 * drift, "{:.0f}"), put("ObjDriftPixels", 10 * drift / PIXEL, "{:.1f}")
    smear, seeing = (10 * drift) ** 2 * 2 / 12, (SEEING / 2.3548) ** 2  # variances along the drift (both axes together, spread evenly over ten years) and of the image
    put("StackSmear", 100 * smear / (2 * seeing + smear), "{:.1f}")
    put("ObjOwnNoise", t["at rest"]["1"]["size"], "{:.0f}"), put("ObjLearnedRatioSe", max(v["ratio_se"] for how in ("learned", "learned, around") for v in t[how].values()))
    p = load("decam/hidden_population")
    q = p["population"]
    put("PopN", p["n"], count), put("PopHalf", 100 * p["half"], "{:.0f}"), put("PopInner", 100 * p["inner"], "{:.0f}"), put("PopYears", p["years"], "{:.1f}"), put("PopDof", q["dof"], "{:.1f}")
    put("PopFainter", 100 * (1 - math.e ** q["slope"][0]), "{:.0f}"), put("PopRedder", math.e ** q["slope"][1], "{:.1f}")
    rows = []
    for how, name in (("at rest", "Assumed to be at rest"), ("left out", "Omitted"), ("wide", "Wide prior around zero"), ("wide, centered", "Wide prior around their mean"), ("learned", "Inferred population"), ("learned, around", "Same, with DR4 stars around the images")):
        rows.append(f"{name} & " + " & ".join(f"{t[how][k]['rms']:.1f} ({t[how][k]['ratio']:.2f})" if k in t[how] else r"\nodata" for k in KNOWN) + r" \\")
    return "\n".join(rows)


def epochs():
    """The same with many occasions: proper motions of stars withheld from the solution, and of stars that Gaia does not have."""
    d = load("decam/hidden_epochs")
    N = {"2": "Two", "3": "Three", "5": "Five", "9": "Nine", "17": "Seventeen"}
    put("EpSets", d["sets"], word)
    for K in ("5", "40"):
        for group, by in (("withheld", {"0-19": ""}), ("faint", {"20-22": "Mid", "22-24": "Faint"})):
            for lim, w in by.items():
                for how, row in d[K][group][lim].items():
                    for n, v in row.items():
                        k = f"Ep{KNOWN[K]}{TREATED[how]}{w}", N[n]
                        put("Rms".join(k), v["rms"], "{:.1f}"), put("RmsSe".join(k), v["rms_se"], "{:.1f}"), put("Ratio".join(k), v["ratio"])
        for lim, w in (("20-22", "Mid"), ("22-24", "Faint")):  # percent by which the learned population makes the motions of stars beyond Gaia more accurate
            g = {n: 100 * (1 - d[K]["faint"][lim]["learned"][n]["rms"] / d[K]["faint"][lim]["wide"][n]["rms"]) for n in N}
            put(f"Ep{KNOWN[K]}{w}GainMin", min(g.values()), "{:.0f}"), put(f"Ep{KNOWN[K]}{w}GainMax", max(g.values()), "{:.0f}")
        r = [v["ratio"] for lim in ("20-22", "22-24") for v in d[K]["faint"][lim]["learned"].values()] + [v["ratio"] for v in d[K]["withheld"]["0-19"]["learned"].values()]
        put(f"Ep{KNOWN[K]}LearnedRatioMin", min(r)), put(f"Ep{KNOWN[K]}LearnedRatioMax", max(r))
        rest = [v["rms"] for v in d[K]["withheld"]["0-19"]["at rest"].values()]
        put(f"Ep{KNOWN[K]}RestMin", min(rest), "{:.1f}"), put(f"Ep{KNOWN[K]}RestMax", max(rest), "{:.1f}")


BRIGHTNESS = {"G 15-19": "Bright", "G 19-20": "Mid", "G 20-21.5": "Dim", "r 21-22": "TwentyOne", "r 22-23": "TwentyTwo", "r 23-24.5": "TwentyThree"}


def whole(folder="decam", pre=""):
    """A complete DECam stack as one fit, the shift with brightness that it reveals, and the same with DR4 hidden from most stars."""
    d, k, m = load(f"{folder}/whole"), load(f"{folder}/whole_known"), load(f"{folder}/whole_simulated")
    put = prefixed(pre)
    for q, f in (("known", count), ("quasars", word), ("drawn", count), ("exposures", count), ("detections", count), ("occasions", count)):
        put("Whole" + q.title(), d[q], f)
    last = d["rounds"][-1]
    put("WholeRounds", Value(len(d["rounds"]), d["known"].src), word), put("WholeMoved", 100 * last["moved"], "{:.0f}"), put("WholeLeft", last["left_out"], count)
    for how, w in (("wide", "Wide"), ("learned", "Learned")):
        for g, x in (("withheld", ""), ("withheld, all", "All")):
            v = d["methods"][how][g]
            put(f"Whole{w}{x}Rms", v["rms"]), put(f"Whole{w}{x}RmsSe", v["rms_se"]), put(f"Whole{w}{x}Ratio", v["ratio"]), put(f"Whole{w}{x}RatioSe", v["ratio_se"]), put(f"Whole{w}{x}N", v["n"], count)
        for g, x in (("20-22", "Mid"), ("22-23", "Faint"), ("23-24", "Faintest")):
            if g in d["methods"][how]["faint"]:
                put(f"Whole{w}Err{x}", d["methods"][how]["faint"][g]["error"], "{:.1f}")
    q = last["population"]
    put("WholeFainter", 100 * (1 - math.e ** q["slope"][0]), "{:.0f}"), put("WholeRedder", math.e ** q["slope"][1], "{:.1f}"), put("WholeHalf", 100 * d["inside"]["half"], "{:.0f}"), put("WholeInner", 100 * d["inside"]["inner"], "{:.0f}"), put("WholeInsideN", d["inside"]["n"], count)
    # false parallaxes, by what is done about the shift with brightness
    for how, w in (("left out", "Out"), ("from Gaia stars", "Gaia"), ("from all stars", "All")):
        for g, x in BRIGHTNESS.items():
            if g not in d["parallax"][how]:
                continue
            v = d["parallax"][how][g]
            put(f"WholePx{w}{x}", v["mean"], signed(1, plus=True)), put(f"WholePx{w}{x}Err", v["mean_se"], "{:.1f}")
        put(f"WholePx{w}Largest", max(abs(v["mean"]) for v in d["parallax"][how].values()), "{:.1f}")
        beyond = [v["mean"] for g, v in d["parallax"][how].items() if g.startswith("r")]
        put(f"WholePx{w}Min", min(beyond), signed(1)), put(f"WholePx{w}Max", max(beyond), signed(1))
    put("WholePxOutPc", 1000 / d["parallax"]["left out"]["r 22-23"]["mean"], lambda v: f"{round(float(v), -1):.0f}")
    t = d["tilt"]
    for e, v, se in zip(t["error"], t["all"], t["all_se"], strict=True):
        if float(e) in FAINTNESS:
            put(f"WholeTilt{FAINTNESS[float(e)]}", abs(v), "{:.1f}"), put(f"WholeTilt{FAINTNESS[float(e)]}Err", se, "{:.1f}")
    put("WholeTiltChi", d["rounds"][0]["tilt_chi2"], "{:.0f}")
    # with K stars that have a Gaia motion
    put("WkDraws", k["draws"], count), put("WkEvery", k["all_known"], count)
    names = KNOWN | {"all": "Every"}
    for x, pre in ((k, "Wk"), (m, "Ws")):
        for how, row in x["withheld"].items():
            for n, v in row.items():
                w = f"{pre}{TREATED[how]}", names[n]
                put("Rms".join(w), v["rms"], "{:.2f}" if v["rms"] < 1.995 else "{:.1f}"), put("RmsSe".join(w), v["rms_se"], "{:.2f}" if v["rms"] < 1.995 else "{:.1f}"), put("Ratio".join(w), v["ratio"]), put("RatioSe".join(w), v["ratio_se"])
        for how, row in x["withheld, all"].items():
            for n, v in row.items():
                w = f"{pre}All{TREATED[how]}", names[n]
                put("Rms".join(w), v["rms"], "{:.1f}"), put("Ratio".join(w), v["ratio"]), put("RatioSe".join(w), v["ratio_se"])
        r = [v["ratio"] for v in x["withheld"]["learned"].values()]
        put(f"{pre}LearnedRatioMin", min(r)), put(f"{pre}LearnedRatioMax", max(r))
        r = [v["rms"] for v in x["withheld"]["at rest"].values()]
        put(f"{pre}RestRmsMin", min(r), "{:.1f}"), put(f"{pre}RestRmsMax", max(r), "{:.1f}")
    put("WsStacks", m["simulations"], word)
    for n, v in m["each"].items():  # single simulated stacks
        put(f"WsEach{names[n]}Lo", v["ratio"][0]), put(f"WsEach{names[n]}Hi", v["ratio"][-1])
    # with five Gaia stars: how many times smaller the errors become with the learned population
    put("WkGainFive", k["withheld"]["left out"]["5"]["rms"] / k["withheld"]["learned"]["5"]["rms"], "{:.1f}"), put("WkGainOne", k["withheld"]["left out"]["1"]["rms"] / k["withheld"]["learned"]["1"]["rms"], "{:.1f}")
    # are the quasars at rest?
    q = load(f"{folder}/whole_quasars")
    put("QsoN", q["n"], word)
    put("QsoRatio", q["ratio"], "{:.1f}")
    for i, w in enumerate(("Ra", "Dec")):
        put(f"QsoMean{w}", q["mean"][i], signed(1, plus=True)), put(f"QsoMean{w}Err", q["mean_err"][i], "{:.1f}"), put(f"QsoOff{w}", q["frame_off"][i], signed(1, plus=True))
    r = [v["ratio"] for g in ("20-22", "22-23", "23-24") if g in m for v in m[g]["learned"].values()]
    put("WsFaintRatioMin", min(r)), put("WsFaintRatioMax", max(r))


def short_exposures():
    """The DES calibration field with exposures as short as those of Rubin, and the rings of the two detectors that both fields fall on."""
    x = load("short/facts")["facts"]
    text("ShortFirst", month(x["first_date_utc"]), x["exposures"]), text("ShortLast", month(x["last_date_utc"]), x["exposures"])
    for k, n, f in (("exposures", "Exposures", count), ("nights", "Nights", count), ("detector_images", "Images", count)):
        put(f"Short{n}", x[k], f)
    for k, n, f in (("exposure_time_s", "Exp", "{:.0f}"), ("airmass", "Airmass", "{:.1f}")):
        put(f"Short{n}Min", x[k]["min"], f), put(f"Short{n}Median", x[k]["median"], f), put(f"Short{n}Max", x[k]["max"], f)
    # how far the pointing drifted in declination: the seasons with the field farthest to one side and to the other, among those with enough images
    at = {k: v["x"] for k, v in x["pointing_by_season_pixels"].items() if v["images"] >= 20}
    a, b = sorted((max(at, key=at.get), min(at, key=at.get)))
    put("ShortDrift", abs(at[a] - at[b]), "{:.0f}"), text("ShortDriftFrom", a, at[a]), text("ShortDriftTo", b, at[b])
    stack("short", "Short"), whole("short", "Short")
    # the turbulence: variance of both axes together, averaged over exposures (mas^2), and what the measurements of Rubin and DES imply for this exposure time
    h = load("short/motions")["turbulence"]
    put("ShortVariance", h["variance"], lambda v: f"{10 * round(v / 10):d}")
    for band, q in load("short/refraction")["bands"].items():  # the strength of the refraction in each band, relative to the prediction
        put(f"ShortAir{band.upper()}", q["slope"]), put(f"ShortAir{band.upper()}Err", q["slope_se"])
    k = load("short/kernels")  # by how much a curl-free kernel describes the known stars better, in summed log density
    put("ShortKernelGain", k["gain"], count), put("ShortKernelGainErr", k["gain_se"], "{:.0f}")
    r = load("decam/rings")
    for f, w in (("E1", ""), ("short", "Short")):
        put(f"Rings{w}Rms", r[f]["rms"], "{:.0f}"), put(f"Rings{w}Largest", r[f]["largest"], "{:.0f}"), put(f"Rings{w}Predicted", 100 * r[f]["predicted"] / r[f]["own"], "{:.0f}")
        put(f"Rings{w}NoiseBefore", 100 * r[f]["noise"]["frac"], "{:.0f}")
    put("RingsWeaker", 100 * (1 - r["E1"]["strength"]["z"] / r["E1"]["strength"]["g"]), "{:.0f}")


def zoom():
    """Real DECam images of a star that moves and of a quasar that does not, stacked in different ways."""
    d = load("zoom/stacks")
    put("ZoomExposures", d["exposures"], count), text("ZoomFirst", str(int(d["first"])), d["first"]), text("ZoomLast", str(int(d["last"])), d["last"]), put("ZoomYears", d["last"] - d["first"], "{:.0f}"), put("ZoomPath", d["path"], "{:.1f}")
    put("ZoomSeeing", d["seeing"], "{:.1f}"), put("ZoomStars", d["stars"], "{:.0f}")
    for k in ("min", "median", "max"):
        put(f"ZoomExp{k.title()}", d["exptime"][k], "{:.0f}")
    q, m = d["truth"], d["images"]
    speed = root(q["motion"][0] ** 2 + q["motion"][1] ** 2)
    put("ZoomStarG", q["G"], "{:.1f}"), put("ZoomStarPm", speed, "{:.0f}"), put("ZoomStarSpeed", speed / 1000, lambda v: f"0\\farcs{round(100 * float(v)):02d}"), put("ZoomStarPc", 1000 / q["parallax"], "{:.0f}"), put("ZoomTrueRa", q["motion"][0], signed(1)), put("ZoomTrueDec", q["motion"][1], signed(1))
    put("ZoomSingleSnr", d["star"]["single"], "{:.0f}"), put("ZoomStillSnr", m["start"], "{:.0f}"), put("ZoomMovingSnr", m["snr"], "{:.0f}"), put("ZoomDeeper", 2.5 * tenth_log(m["snr"] / m["start"]), "{:.1f}")
    for k, w in (("rest", "Rest"), ("affine", "Affine"), ("ours", "Ours")):
        v = m["ways"][k]
        for a, n in ((0, "Ra"), (1, "Dec")):
            put(f"Zoom{w}{n}", v["motion"][a], signed(1)), put(f"Zoom{w}{n}Err", v["errors"][a], "{:.1f}")
        put(f"Zoom{w}Snr", v["snr"], "{:.0f}"), put(f"Zoom{w}Off", root((v["motion"][0] - q["motion"][0]) ** 2 + (v["motion"][1] - q["motion"][1]) ** 2), "{:.0f}")
        put(f"Zoom{w}Sigma", root(((v["motion"][0] - q["motion"][0]) / v["errors"][0]) ** 2 + ((v["motion"][1] - q["motion"][1]) / v["errors"][1]) ** 2), "{:.1f}")
        s = d["halves"]["shift"][k]
        for a, n in (("ra", "Ra"), ("dec", "Dec")):
            put(f"ZoomShift{w}{n}", s[a]["median"], signed(0)), put(f"ZoomShift{w}{n}Err", s[a]["se"], "{:.0f}")
        put(f"ZoomQuasar{w}Up", 100 * d["quasar"][k]["up"], "{:.0f}"), put(f"ZoomQuasar{w}Down", 100 * d["quasar"][k]["down"], "{:.0f}")
    s = d["halves"]["shift"]["rest"]
    put("ZoomRestDrift", root(s["ra"]["median"] ** 2 + s["dec"]["median"] ** 2), "{:.0f}")
    put("ZoomStillN", d["still"], count), put("ZoomShiftN", d["halves"]["objects"], count), put("ZoomGalaxiesN", d["halves"]["objects"] - 1, count), put("ZoomStillLoss", 100 * (1 - d["relative"]["rest"]["median"]), "{:.1f}"), put("ZoomStillLossErr", 100 * d["relative"]["rest"]["se"], "{:.1f}")
    put("ZoomHalfYears", d["halves"]["years"], "{:.0f}"), text("ZoomEarlyEnd", str(int(d["halves"]["until"])), d["halves"]["until"]), text("ZoomLateStart", str(int(d["halves"]["since"])), d["halves"]["since"]), put("ZoomEarlyN", d["halves"]["early"], count), put("ZoomLateN", d["halves"]["late"], count)
    p = load("zoom/images")
    put("ZoomWide", 2 * p["half"], "{:.0f}"), put("ZoomTrialMax", p["search"]["trial"][-1], "{:.0f}")
    b = d["brighter"]
    put("ZoomQuasarG", b["G"], "{:.1f}"), put("ZoomQuasarBrighter", 100 * (b["quasar"] / b["others"] - 1), "{:.0f}"), put("ZoomOthersScatter", 100 * b["scatter"], "{:.0f}")


def image_fields():
    """Eight deep fields measured in their images: what holds the frame, and whether the galaxies are at rest."""
    d = load("pixels/pooled")
    each = {f: load(f"pixels/{f}") for f in d["fields"]}
    images = [v["images"] for v in each.values()]
    put("PixFields", Value(len(images), images[0].src), word), put("PixImages", d["images"], count), put("PixImagesMin", min(images), count), put("PixImagesMax", max(images), count)
    text("PixFirst", str(int(d["first"])), d["first"]), text("PixLast", str(int(d["last"])), d["last"]), put("PixYears", d["last"] - d["first"], "{:.0f}")
    for k, n in (("gaia", "Gaia"), ("faint", "Faint"), ("galaxy", "Galaxies"), ("quasar", "Quasars")):
        put(f"Pix{n}", d["objects"][k], count)
    put("PixGalaxiesMin", d["galaxies"][0], count), put("PixGalaxiesMax", d["galaxies"][1], count), put("PixQuasarsMin", d["quasars"][0], word), put("PixQuasarsMax", d["quasars"][1], word)
    put("PixWithheld", d["withheld"], count), put("PixTest", d["made"]["settings"]["test"], "{:.1f}"), put("PixColor", d["made"]["settings"]["color_galaxy"], "{:.0f}")
    r = d["at_rest"]
    put("PixRestRatio", r["ratio"]), put("PixRestExtra", r["extra"]), put("PixRestError", min(v["error"][0] for v in r["each"].values())), put("PixRestErrorMax", max(v["error"][0] for v in r["each"].values())), put("PixRestRms", r["rms"]), text("PixMoving", "none" if r["moving"] == 0 else word(r["moving"]), r["moving"])
    put("PixImitated", d["imitated"]["motion"]), put("PixImitatedErr", d["imitated"]["error"])
    for how, w in (("Gaia stars", "Gaia"), ("all stars", "Stars"), ("stars and galaxies", "Both"), ("galaxies", "Alone")):
        for K, v in d["table"][how].items():
            n = {"0": "Zero", "5": "Five", "20": "Twenty", "all": "Every"}[K]
            put(f"Pix{w}Rms{n}", v["rms"]), put(f"Pix{w}Rms{n}Se", v["rms_se"]), put(f"Pix{w}Ratio{n}", v["ratio"]), put(f"Pix{w}Ratio{n}Se", v["ratio_se"])
    put("PixBothRatioZeroExcess", 100 * abs(d["table"]["stars and galaxies"]["0"]["ratio"] - 1), "{:.0f}")
    for k, w in (("galaxies", "Galaxy"), ("faint", "Faint")):  # weighted means over the fields
        q = d["air"][k]
        total = sum(1 / v[1] ** 2 for v in q)
        put(f"PixAir{w}", sum(v[0] / v[1] ** 2 for v in q) / total, signed(1)), put(f"PixAir{w}Err", total**-0.5, "{:.1f}")
    for N, v in d["table"]["galaxies in part"].items():
        n = {"10": "Ten", "30": "Thirty", "100": "Hundred"}[N]
        put(f"PixSomeRms{n}", v["rms"]), put(f"PixSomeRms{n}Se", v["rms_se"]), put(f"PixSomeRatio{n}", v["ratio"]), put(f"PixSomeRatio{n}Se", v["ratio_se"])
    e = d["table"]["all stars"]["0"]["each"]
    put("PixStarsRatioZeroMin", min(v[1] for v in e.values()), "{:.1f}"), put("PixStarsRatioZeroMax", max(v[1] for v in e.values()), "{:.1f}")
    for k, w in (("faint", "Faint"), ("galaxies", "Galaxy")):
        put(f"Pix{w}Px", d["parallax"][k][0], signed(1)), put(f"Pix{w}PxErr", d["parallax"][k][1], "{:.1f}")


def benchmark():
    """The brown dwarfs of Lang et al. (2009): their motions, ours from the same survey, and those from later DECam images."""
    d, c = load("benchmark/motions"), load("benchmark/decam")
    S, s = d["sources"], d["score"]["decam"]
    put("BenchSources", Value(len(S), d["images"].src), count), put("BenchImages", d["images"], count), put("BenchFew", d["few"], count), put("BenchMany", d["many"], count), text("BenchFirst", str(int(d["first"])), d["first"]), text("BenchLast", str(int(d["last"])), d["last"])
    later = c["sources"].values()
    put("BenchDecamImages", c["images"], count), text("BenchDecamFirst", str(int(min(v["first"] for v in later))), min(v["first"] for v in later)), text("BenchDecamLast", str(int(max(v["last"] for v in later))), max(v["last"] for v in later)), put("BenchDecamError", s["error"], "{:.1f}"), put("BenchKnown", s["objects"], count)
    for k, w in (("lang", "Lang"), ("ours, all", "Ours"), ("survey, all", "Survey"), ("affine, all", "Affine"), ("ours, coadd", "Early"), ("survey, coadd", "EarlySurvey")):
        v = s[k]
        put(f"Bench{w}Rms", v["rms"], "{:.1f}"), put(f"Bench{w}Ratio", v["ratio"]), put(f"Bench{w}Error", v["error"], "{:.1f}")
        for a, n in ((0, "Ra"), (1, "Dec")):
            put(f"Bench{w}Off{n}", v["offset"][a], signed(1)), put(f"Bench{w}Off{n}Err", v["offset_se"][a], "{:.1f}")
    old, new = (sum(v[k]["ours"]["images"] for v in S.values()) for k in ("coadd", "all"))
    put("BenchNewShare", 100 * (1 - old / new), "{:.0f}")
    q = S["J033035.23-002537.2"]
    for w, v, e in (("True", q["dr4"]["motion"], q["dr4"]["errors"]), ("Decam", q["decam"]["motion"], q["decam"]["errors"][1:]), ("", q["all"]["ours"]["motion"], q["all"]["ours"]["errors"][1:]), ("Early", q["coadd"]["ours"]["motion"], q["coadd"]["ours"]["errors"][1:]), ("EarlySurvey", q["coadd"]["survey"]["motion"], q["coadd"]["survey"]["errors"][1:]), ("Lang", q["lang"]["motion"], q["lang"]["errors"])):
        for a, n in ((0, "Ra"), (1, "Dec")):
            put(f"BenchStar{w}{n}", v[a], signed(1)), put(f"BenchStar{w}{n}Err", e[a], "{:.1f}")
    for w, v, e in (("True", q["dr4"]["parallax"], q["dr4"]["parallax_error"]), ("", q["all"]["ours"]["parallax"], q["all"]["ours"]["errors"][0]), ("Lang", q["lang"]["parallax"], q["lang"]["parallax_error"])):
        put(f"BenchStar{w}Px", v, "{:.0f}" if w == "Lang" else "{:.1f}"), put(f"BenchStar{w}PxErr", e, "{:.0f}" if w == "Lang" else "{:.1f}")
    rows, cell = [], lambda v, e, n: f"${float(v):+.{n}f}$ ({float(e):.{n}f})"
    for n, v in S.items():
        a, b, z = v["all"]["ours"], v["decam"], v["lang"]
        name = f"J{n[1:5]}{'$-$' if n[10] == '-' else '+'}{n[11:15]}"
        rows.append(" & ".join([name, f"{float(v['z']):.1f}", str(int(v["images"])), *(cell(z["motion"][k], z["errors"][k], 0) for k in (0, 1)), *(cell(a["motion"][k], a["errors"][k + 1], 1) for k in (0, 1)), *((cell(b["motion"][k], b["errors"][k + 1], 1) for k in (0, 1)) if b else (r"\nodata", r"\nodata"))]) + r" \\")
    return "\n".join(rows)


SOLVED = {"affine": "Affine", "pipeline": "Pipeline", "sequential": "Sequential", "joint": "Joint", "population": "Population"}


def rubin():
    """Ten years of visits of Rubin to the field with short exposures: the official schedule, and the simulated stacks."""
    s = load("rubin/schedule")
    put("RubinVisitsAll", s["visits"], count), put("RubinNights", s["nights"], count), put("RubinYears", s["years"], "{:.0f}"), put("RubinSeeing", s["fwhm"] * 1.0, "{:.1f}"), put("RubinAirmass", s["airmass"]["median"], "{:.1f}"), put("RubinAirmassHigh", s["airmass"]["p95"], "{:.1f}")
    for name, pre in (("rubin/stacks", "Rubin"), ("rubin/stack_shareds", "RubinShared")):
        d = load(name)
        for k, n, f in (("stacks", "Stacks", word), ("visits", "Visits", count), ("known", "Gaia", "{:.0f}"), ("quasars", "Quasars", word), ("faint", "Faint", "{:.0f}"), ("known_per_visit", "GaiaPerVisit", "{:.0f}"), ("stars_per_visit", "StarsPerVisit", "{:.0f}")):
            put(pre + n, d[k], f)
        for m, w in (("at rest", "Rest"), ("affine", "Affine"), ("from Gaia stars", "Tied"), ("joint", "Joint")):
            v = d["registration"][m]
            put(f"{pre}Off{w}", v["rms"], mas)
            put(f"{pre}Smear{w}", 100 * (v["along"] ** 2 - v["across"] ** 2) / (2 * (SEEING / 2.3548) ** 2 + v["along"] ** 2 + v["across"] ** 2), "{:.2f}")
        put(f"{pre}OffGain", d["registration"]["affine"]["rms"] / d["registration"]["joint"]["rms"], "{:.1f}")
        for g, w in (("20.8-21.8", "Bright"), ("21.8-22.8", "Mid"), ("22.8-23.75", "Dim"), ("all", "")):
            for m, k in SOLVED.items():
                v = d["table"][g][m]
                put(f"{pre}{k}Pm{w}", v["pm"]), put(f"{pre}{k}PmFine{w}", v["pm"], "{:.3f}"), put(f"{pre}{k}PmFineSe{w}", v["pm_se"], "{:.3f}"), put(f"{pre}{k}Px{w}", v["px"]), put(f"{pre}{k}PxSe{w}", v["px_se"])
                put(f"{pre}{k}PmRatio{w}", v["pm_z"]), put(f"{pre}{k}PxRatio{w}", v["px_z"]), put(f"{pre}{k}All{w}", v["all_z"]), put(f"{pre}{k}AllSe{w}", v["all_z_se"])
                put(f"{pre}{k}PmOver{w}", v["pm_over"], "{:.1f}"), put(f"{pre}{k}PxOver{w}", v["px_over"], "{:.1f}"), put(f"{pre}{k}Slope{w}", v["px_slope"], signed(2, plus=True)), put(f"{pre}{k}SlopeSize{w}", abs(v["px_slope"]), "{:.1f}"), put(f"{pre}{k}SlopeSe{w}", v["px_slope_se"])
            t = d["table"][g]
            put(f"{pre}GainPm{w}", t["affine"]["pm"] / t["population"]["pm"], "{:.1f}"), put(f"{pre}GainPx{w}", t["affine"]["px"] / t["population"]["px"], "{:.1f}"), put(f"{pre}PipelineGainPx{w}", t["pipeline"]["px"] / t["population"]["px"], "{:.1f}")


def traditional():
    """The white dwarfs with an ordinary affine tie and one Gaussian error per image, against ours, with DR4 as the truth."""
    d, q = load("sdss/dwarfs_traditional"), load("sdss/dwarfs_posterior")
    S, Z = d["summary"], d["scores"]
    for where, w in (("all", ""), ("five", "Few")):
        for tie, k in (("ours", "Ours"), ("scatter", "Scatter"), ("standard error", "Mean")):
            for how, h in (("sampled", ""), ("quoted", "Quoted")):
                v = S[where][tie][how]
                put(f"Trad{w}{k}{h}PxErr", v["parallax_err"], "{:.1f}"), put(f"Trad{w}{k}{h}PxRatio", v["parallax_ratio"]), put(f"Trad{w}{k}{h}PmErr", v["pm_err"]), put(f"Trad{w}{k}{h}PmRatio", v["pm_ratio"])
                for part, x in (("parallax", "Px"), ("pm", "Pm")):
                    z = Z[where][tie][f"{how} {part}"]
                    put(f"Trad{w}{k}{h}{x}Eff", z["effective"], "{:.1f}" if x == "Px" else "{:.2f}")
                    if tie != "ours":
                        put(f"Trad{w}{k}{h}{x}Over", z["over_ours"]), put(f"Trad{w}{k}{h}{x}OverLo", z["over_ours_range"][0], "{:.1f}"), put(f"Trad{w}{k}{h}{x}OverHi", z["over_ours_range"][1], "{:.1f}")
                        put(f"Trad{w}{k}{h}{x}Epochs", z["over_ours"] ** 2, "{:.1f}"), put(f"Trad{w}{k}{h}{x}Better", z["better_for_ours"], word)
            put(f"Trad{w}{k}Extra", S[where][tie]["extra"], "{:.0f}")
            if tie != "ours":
                put(f"Trad{w}{k}Wider", S[where][tie]["wider_parallax"]), put(f"Trad{w}{k}WiderLo", S[where][tie]["wider_parallax_range"][0], "{:.1f}"), put(f"Trad{w}{k}WiderHi", S[where][tie]["wider_parallax_range"][1], "{:.1f}")
    rows = d["stars"]["scatter"].values()
    middle = lambda v: (sorted(v)[len(v) // 2] + sorted(v)[(len(v) - 1) // 2]) / 2
    put("TradScatter", middle([r["scatter"] for r in rows]), "{:.0f}"), put("TradStars", middle([r["references"] for r in rows]), lambda v: f"{10 * round(v / 10)}")
    s = d["made"]["settings"]
    put("TradBright", s["bright"], "{:.0f}"), put("TradClip", s["clip"], "{:.0f}"), put("TradDraws", s["draws"], count)
    v = [x[k] for name, x in d["variants"].items() for k in ("scatter",) if name != "as above"]
    put("TradVariantScatterLo", min(v), "{:.0f}"), put("TradVariantScatterHi", max(v), "{:.0f}")
    v = [x["parallax_err"] for name, x in d["variants"].items() if name != "as above"]
    put("TradVariantPxLo", min(v), "{:.1f}"), put("TradVariantPxHi", max(v), "{:.1f}")
    star = q["shown"]
    for r, k in ((q["stars"][star], "ShownOurs"), (d["stars"]["scatter"][star], "ShownTrad"), (d["five"]["ours"], "ShownFewOurs"), (d["five"]["scatter"], "ShownFewTrad")):
        put(f"{k}Px", r["median"][2], "{:.1f}"), put(f"{k}PxErr", r["sd"][2], "{:.1f}")


def published():
    """Published ties of supernovae to images from before the explosion, and what quoting the scatter does to their errors."""
    d = load("published/supernovae")
    for k, n, f in (("listed", "Listed", count), ("supernovae", "Supernovae", count), ("ties", "Ties", count), ("stars_median", "StarsMedian", "{:.0f}"), ("stars_least", "StarsLeast", "{:.0f}"), ("stars_most", "StarsMost", "{:.0f}"), ("too_large", "TooLarge", "{:.1f}"), ("too_large_least", "TooLargeLeast", "{:.1f}"), ("too_large_most", "TooLargeMost", "{:.1f}"), ("area", "Area", word),
                    ("years_most", "YearsMost", "{:.0f}"), ("accepted", "Accepted", word), ("accepted_ratio", "AcceptedRatio", "{:.2f}"), ("accepted_ratio_se", "AcceptedRatioSe", "{:.2f}"), ("honest_within_two_sigma", "AcceptedHonest", "{:.2f}")):
        put(f"Sn{n}", d[k], f)
    rows = []
    one = lambda v, fmt="{:.0f}": r"\nodata" if v is None else fmt.format(float(v))
    for r in d["rows"]:
        name, band = (r["supernova"] + " ").split(" ")[:2]
        off = one(r["offset_mas"]) + (f"$\\,\\pm\\,${one(r['offset_error_mas'])}" if r["offset_error_mas"] else "") + ("\\tablenotemark{c}" if r["candidate"] == "not accepted" else "")
        note = {"2008bk": "\\tablenotemark{a}", "2011fe": "\\tablenotemark{b}", "2022acko": "\\tablenotemark{d}"}.get(name, "")
        rows.append(f"{name}{note} & {r['images']}{f' ({band})' if band else ''} & {one(r['years'])} & {one(r['stars'])} & {one(r['error_mas'])} & {one(r['independent_mas'])} & {off} & \\citet{{{r['reference']}}} \\\\")
    return "\n".join(rows)


def few_star_table(sdss, decam):
    names = {MAIN: "Our model", "joint": "Our model, no plate prior", "no distortion + plate prior": "Our model, no distortion", "no distortion": "Affine + scatter, no plate prior", "fit_then_gp": "Sequential method", "fit_then_gp tuned": "Same, tuned at each $N$", "local_linear": "Locally weighted"}
    out = []
    for title, t in (("SDSS Stripe 82", sdss), ("DECam", decam)):
        out.append(f"\\hline\n\\multicolumn{{{len(NS) + 1}}}{{c}}{{{title}}} \\\\\n\\hline" if out else f"\\multicolumn{{{len(NS) + 1}}}{{c}}{{{title}}} \\\\\n\\hline")
        for m, name in names.items():
            r = t[m]
            out.append(f"{name} & " + " & ".join(f"{r[str(n)]['ratio']:.2f} ({mas(r[str(n)]['rms'])})" if str(n) in r else r"\nodata" for n in NS) + r" \\")
    return "\n".join(out)


def timing():
    t = load("timing")["seconds"]
    for n, w in (("5", "Five"), ("100", "Hundred"), ("1000", "Thousand")):
        put(f"Time{w}", t[n], lambda v: f"about {1e3 * float(v):.0f}~ms" if v < 0.0995 else f"about {float(v):.1f}~s" if v < 0.995 else f"about {float(v):.0f}~s")


def everything():
    T = simulations()
    timing()
    s = sdss()
    refraction(), color(), sensitivity(s)
    dwarf_rows = white_dwarfs()
    traditional(), blind()
    d = decam()
    object_rows = objects()
    epochs(), whole(), short_exposures(), zoom(), image_fields(), rubin()
    bench_rows = benchmark()
    put("FrozenManyExcess", max(v["ratio"] - q[MAIN][n]["ratio"] for q in [*T, s, d] for n, v in q["fit_then_gp"].items() if int(n) >= 20))
    return {"table_fewstar.tex": few_star_table(s, d), "table_dwarfs.tex": dwarf_rows, "table_objects.tex": object_rows, "table_benchmark.tex": bench_rows, "table_supernovae.tex": published()}


# --- writing and checking -------------------------------------------------------------------------------------------------------

HEADER = "% Written by experiments/paper.py in the pyBAST repository. Do not edit: rerun it.\n"


def manuscripts():
    return [name for name in PAPERS if (PAPER / name).exists()]


def manuscript(name):
    return re.sub(r"(?<!\\)%.*", "", (PAPER / name).read_text())


def used(name):
    return set(re.findall(r"\\([A-Za-z]+)", manuscript(name)))


def files():
    """The contents of every file this script writes, by path."""
    tables, out, where = everything(), {}, {}
    for name in manuscripts():
        mine = {k: v for k, v in sorted(macros.items()) if k in used(name)}
        for k in mine:
            where.setdefault(k, []).append(name.removesuffix(".tex"))
        out[PAPER / PAPERS[name][0]] = HEADER + "% Each line ends with the result file in experiments/results/ and the place in it that the number comes from.\n" + f"\\newcommand{{\\MacroCount}}{{{len(mine)}}} % how many of them there are\n" + "".join(f"\\newcommand{{\\{k}}}{{{t}}} % {'; '.join(v.src[:4]) + (' ...' if len(v.src) > 4 else '')}\n" for k, (t, v) in mine.items())
        for t in tables:
            if t in manuscript(name):
                out[PAPER / t] = HEADER + tables[t] + "\n"
    made, keep = {}, {k: macros[k] for k in sorted(where)}
    for _, v in keep.values():
        for s in v.src:
            f = s.split(":/")[0]
            made.setdefault(f, json.loads((record.RESULTS / f).read_text()).get("made", {"command": "see experiments/stripe82/README.md", "clean": True}))
    unclean.update(f for f, m in made.items() if not m["clean"])
    out[record.RESULTS / "index.tsv"] = "macro\tprinted\tvalue\tpaper\tsource\tcommand\n" + "".join(f"{k}\t{t}\t{float(v)!r}\t{', '.join(where[k])}\t{'; '.join(v.src)}\t{'; '.join(dict.fromkeys(made[s.split(':/')[0]]['command'] for s in v.src))}\n" for k, (t, v) in keep.items())
    return out


def write():
    for p, body in files().items():
        p.write_text(body)
        print(p)
    print("; ".join(f"{name}: {len([k for k in macros if k in used(name)])} numbers" for name in manuscripts()) + f"; {len(macros)} available")


# Digits that may stand in the text as they are, because they name something and are not a result: a survey, an object or a release; units,
# exponents and constants of a definition; and the number of stars or the range of magnitude or color for which a result is quoted. Everything else in
# the sections on our own work must be a macro. Published values are typed, with their citation in the same sentence.
STARS = r"(reference |test |control |of these )?(stars|exposures|ones)"
ALLOWED = [
    r"Stripe~?82", r"DR\d", r"BP3M", r"\bE1\b", r"SHA-256", r"SN~?\d+\w*", r"J\d{4,6}[.\d]*(\$-\$|\$\+\$|\+)\d+[.\d]*", r"(20(12|14)|2005\.0)",
    r"\\citep?(\[[^\]]*\])*\{[^}]*\}", r"\\(ref|label|eqref)\{[^}]*\}", r"\\(texttt|url|includegraphics|plotone|input|tableinput)\{[^}]*\}", r"\d\\times\d",
    r"yr\$?\^\{-1\}", r"\$?1/e\$?", r"1\\sigma", r"\$?-?\$?3/2\$?", r"tan ?z ?= ?1", r"68\.3\\%", r"95\.4\\%", r"\$[15]'\$", r"which is 1 if",
    r"(90|1)\\% of the (exposures|predictions|SDSS images)", r"\\chi\^2", r"\$-0\.2<g-i<1\.8\$", r"95\\% ranges?", r"68\\% and 95\\% of the posterior", r"68\\% interval", r"below 10~mas", r"\$?(\d+(\.\d)?<)?[Gr]\$? ?([<>]|between) ?\d+(\.\d)?( and \d+(\.\d)?)?", r"(\})?[<>]\d(\.\d)?\$",
    rf"([Ff]rom |[Ww]ith |up to |with more than about |fewer than |[Bb]y |of |for )?\d+ (to \d+ )?(or more )?{STARS}", r"(from|with) \d+ to \d+", r"[Bb]y 20 it is", r"with 20[.,]", r"and 40 are better", r"up to 40", r"with 40 exposures", r"twenty",
    r"Rubin's visits last about 30~s", r"Data Preview~2", r"4~m telescope", r"R\.A\.~\$345\^\\circ\$, decl\.~\$0\^\\circ\$", r"clean to \$r=[\d.]+\$",
    # the tests with hidden motions: numbers of Gaia stars and of occasions, and the priors that define the treatments
    r"([Ff]rom|or|by|and|to|[Ww]ith|takes|but|about|of|are) (40|20|17|10)( Gaia stars| occasions| images| stars)?\b", r"\$0(\.5)?\\pm\d+\$", r"100 times the covariance", r"(90|1)\\% of the images", r"68\\% (bands|region)", r"the model at \d\.\d",
    r"step \(\d\)", r"\\sqrt\{[13]/N\}", r"It should be 1,", r"0\\farcs7",
]


def typed(name):
    """Sentences of the experimental sections with a digit in them that is neither a macro, nor allowed above, nor next to a citation."""
    s, at = manuscript(name), lambda label: s.index(f"\\label{{{label}}}")
    own = s[at(PAPERS[name][1]) : s.index("\\begin{acknowledgments}")]
    if "\\appendix" in s:
        end = s.index("\\bibliography{")
        a, b = map(at, OTHERS[name]) if name in OTHERS else (s.index("\\appendix"),) * 2
        own += s[s.index("\\appendix") : a] + s[b:end]
    body = re.sub(r"\\begin\{(equation|align|verbatim|deluxetable\*?)\}.*?\\end\{\1\}", " ", own, flags=re.S)
    body = re.sub(r"\\[hm]box\{([^{}]*)\}", r"\1", body)  # names of surveys and instruments, protected from hyphenation
    out = []
    for sentence in re.split(r"(?<=[.?!])\s+(?=[A-Z\\])", body):
        t = sentence
        cited = re.search(r"\\cite", t)
        for a in ALLOWED:
            t = re.sub(a, " ", t)
        if re.search(r"\d", t) and not cited:
            out.append(re.sub(r"\s+", " ", sentence).strip())
    return out


def check():
    bad = [str(p) for p, body in files().items() if not p.exists() or p.read_text() != body]
    for f in sorted(unclean):
        print("made with code that was not committed:", f)
    for b in bad:
        print("differs from the results:", b)
    wrong = []
    for name in manuscripts():
        known = set(re.findall(r"\\(?:new|provide)command\{\\([A-Za-z]+)\}", (PAPER / name).read_text())) | {"MacroCount"}
        wrong += [f"{name}: used but not defined: {m}" for m in sorted(used(name)) if m[0].isupper() and m not in macros and m not in known and m not in LATEX]
        wrong += [f"{name}: typed number: {t[:220]}" for t in typed(name)]
    print("\n".join(wrong))
    return not (bad or unclean or wrong)


LATEX = {"NAT", "Delta", "Gamma", "Lambda", "Omega", "Phi", "Pi", "Psi", "Sigma", "Theta", "Upsilon", "Xi", "TODO", "Big", "Bigg", "AA", "LaTeX"}

if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        sys.exit(0 if check() else 1)
    write()
