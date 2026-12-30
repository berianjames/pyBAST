"""The paper's figures, from the result files in experiments/results and nothing else. (procedure is a diagram and shows no results.)

  python experiments/figures.py [name ...]     all of them by default
    Paper I     distortion fewstar air objects dwarf posterior procedure; in its appendices sims color tracks blind
    Paper II    brightness dense epochs fields zoom brown
    not in the papers, kept beside the results: five dwarfs corner corners rubin
Writes PDFs to the manuscript's figures folder (PYBAST_FIGURES, default ~/MyPapers/astrometry-paper/figs).
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
OUT = Path(os.environ.get("PYBAST_FIGURES", Path.home() / "MyPapers" / "astrometry-paper" / "figs"))
INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
COL, FULL = 3.38, 7.1  # AASTeX column and page widths, inches

# one colour and one marker per method, the same in every figure
STYLE = {
    "joint + plate prior": dict(color="#257de0", marker="o", ls="-", label="our model"),
    "joint": dict(color="#00b894", marker="s", ls="-", label="our model, no plate prior"),
    "no distortion": dict(color="#6a4ce2", marker="^", ls="--", label="affine + scatter, no plate prior"),
    "fit_then_gp": dict(color="#f47230", marker="D", ls="-.", label="sequential method"),
    "fit_then_gp tuned": dict(color="#f47230", marker="D", ls=(0, (1, 1.2)), mfc="white", label="sequential, tuned at each $N$"),
    "no distortion + plate prior": dict(color="#6a4ce2", marker="^", ls=(0, (1, 1.2)), mfc="white", label="our model, no distortion"),
    "local_linear": dict(color="#f2a600", marker="v", ls=":", label="locally weighted, rescaled"),
}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9, "axes.edgecolor": SOFT, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "legend.frameon": False, "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


BLUE, GREEN, VIOLET, ORANGE, YELLOW = "#257de0", "#00b894", "#6a4ce2", "#f47230", "#f2a600"
CRIMSON = "#c23b6b"  # for a second posterior over the blue one; violet is too close to blue there
CHANGE = LinearSegmentedColormap.from_list("fainter, brighter", ["#12417a", "#257de0", "#9cc4f4", "#f4f4f2", "#f5b08c", "#e0562a", "#7a2408"])
HUE = LinearSegmentedColormap.from_list("one hue", ["#f2f7fe", "#9cc4f4", "#257de0", "#12417a", "#08203d"])
TIME = LinearSegmentedColormap.from_list("time", ["#f2a600", "#f47230", "#c23b6b", "#6a4ce2", "#1f4fa8"])  # early to late, light to dark


def result(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def plain_log(ax, axis, ticks):
    """A logarithmic axis with these ticks and no others."""
    a = getattr(ax, f"{axis}axis")
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}ticks")(ticks, [f"{t:g}" for t in ticks])
    a.set_minor_locator(matplotlib.ticker.NullLocator())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(OUT / f"{name}.pdf")


def lines(ax, table, methods, key, se=None, jitter=0.0):
    for i, m in enumerate(methods):
        if m not in table or not table[m]:
            continue
        s = STYLE[m]
        n = np.array(sorted(int(k) for k in table[m]))
        v = np.array([table[m][str(k)][key] for k in n])
        e = np.array([table[m][str(k)][se] for k in n]) if se else None
        hollow = "mfc" in s
        ax.errorbar(n * (1 + jitter * (i - len(methods) / 2)), v, yerr=e, color=s["color"], marker=s["marker"], ls=s["ls"], lw=1.1 if hollow else 1.4, ms=3.6 if hollow else 4.2, mfc=s.get("mfc", s["color"]), mec=s["color"] if hollow else "white",
                    mew=0.8 if hollow else 0.5, elinewidth=0.8, capsize=0, label=s["label"], zorder=3 + (m == "joint + plate prior"))


def number_axis(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Number of reference stars")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def honest(ax, top):
    ax.axhline(1, color=INK, lw=0.7, zorder=2)
    ax.set_yscale("log")
    t = [v for v in (0.8, 1, 1.5, 2, 3, 5, 10) if v <= top]
    ax.set_yticks(t, [f"{v:g}" for v in t])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.75, top)


def sims():
    worlds = [("model", "Distortion from the assumed kernel"), ("screen", "Random phase screen"), ("outliers", "Phase screen, 3% bad stars")]
    fig, ax = plt.subplots(2, 3, figsize=(FULL, 4.0), sharex=True, sharey="row")
    M = ["fit_then_gp", "fit_then_gp tuned", "no distortion", "joint", "joint + plate prior"]
    for j, (w, title) in enumerate(worlds):
        t = result(f"simulations/{w}")["table"]
        lines(ax[0, j], t, M, "ratio", "ratio_se")
        lines(ax[1, j], t, M, "rms", "rms_se")
        honest(ax[0, j], 10)
        ax[0, j].set_title(title, fontsize=9)
        ax[1, j].set_yscale("log")
        ax[1, j].set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
        ax[1, j].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for i in (0, 1):
            number_axis(ax[i, j], [3, 5, 10, 20, 50, 100, 300])
        ax[0, j].set_xlabel("")
    ax[0, 0].set_ylabel("Error ratio\n(1 = calibrated)")
    ax[1, 0].set_ylabel("rms error per axis (mas)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.045), columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "sims")


def few_star_tables():
    return result("sdss/pooled")["table"], result("decam/score")["table"]


def effective(table):
    """A few-star table with the effective error (mas) of every method at every number of stars; see pybast.metrics.effective_error."""
    return {m: {n: dict(r, effective=np.exp(-0.5 * r["logp"] - 0.5 * np.log(2 * np.pi) - 0.5)) for n, r in rows.items()} for m, rows in table.items() if m != "info"}


def fewstar():
    """Four of the seven methods, by the two measures of the paper. The others are in the table."""
    fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.1), sharex=True, sharey="row")
    M = ["fit_then_gp", "joint", "no distortion + plate prior", "joint + plate prior"]
    for j, (t, title) in enumerate(zip(few_star_tables(), ("SDSS Stripe 82 (drift scan, 54 s)", "DECam (60–300 s)"), strict=True)):
        lines(ax[0, j], t, M, "ratio", "ratio_se")
        lines(ax[1, j], effective(t), M, "effective")
        honest(ax[0, j], 4.5)
        plain_log(ax[1, j], "y", [20, 30, 50, 100])
        ax[1, j].set_ylim(16, 150)
        ax[0, j].set_title(title, fontsize=9)
        for i in (0, 1):
            number_axis(ax[i, j], [3, 4, 5, 6, 8, 12, 20, 40])
        ax[0, j].set_xlabel("")
    ax[0, 0].set_ylabel("Error ratio (1 = calibrated)")
    ax[1, 0].set_ylabel("Effective error (mas)")
    ax[0, 1].legend(loc="upper right")
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, "fewstar")


def five():
    """What three recipes claim about one real image tied with five stars: the predicted error across it. Not in the paper; kept beside the results."""
    d = result("sdss/example_five")
    a, b = np.array(d["ref"]), np.array(d["targets"])
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.75), sharex=True, sharey=True, layout="constrained")
    for x, (key, title) in zip(ax, (("frozen", "Affine fitted first, then GP"), ("joint", "Joint, no plate prior"), ("prior", "Joint, learned plate prior")), strict=True):
        r = d["recipes"][key]
        im = x.pcolormesh(d["x"], d["y"], np.array(r["sd"]), cmap=HUE, norm=matplotlib.colors.LogNorm(8, 200), rasterized=True)
        z = np.array(r["z"])
        x.scatter(*b[z <= 2].T, s=9, fc="none", ec=INK, lw=0.6)
        x.scatter(*b[z > 2].T, s=16, marker="X", fc=ORANGE, ec="white", lw=0.4, zorder=5)
        x.plot(*a.T, marker="*", ls="", color="white", ms=9, mec=INK, mew=0.7, zorder=6)
        x.set_title(f"{title}\nerror ratio {r['ratio']:.1f}", fontsize=8.5)
        x.set_aspect("equal")
        x.set_xlabel(r"$\xi$ (arcsec)")
    ax[0].set_ylabel(r"$\eta$ (arcsec)")
    cb = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.9, ticks=[10, 20, 50, 100, 200])
    cb.ax.set_yticklabels(["10", "20", "50", "100", "200"])
    cb.set_label("Predicted uncertainty per axis (mas)")
    keep(fig, "example_five")


def _arrows(ax, p, v, scale, **kw):
    """Arrows of v (mas) at p (arcsec), drawn ``scale`` arcsec long per mas."""
    v = np.asarray(v) * scale
    return ax.quiver(p[:, 0], p[:, 1], v[:, 0], v[:, 1], angles="xy", scale_units="xy", scale=1, **kw)


def distortion():
    """The two parts of a tie in one real image, after the figure of the 2014 talk: the affine transformation, then the map of what is left."""
    d = result("sdss/example_distortion")
    ref, out = ({k: np.array(v) for k, v in d[q].items()} for q in ("ref", "out"))
    own = np.sqrt((ref["S"][:, 0] + ref["S"][:, 2]) / 2)
    good, poor = own < 15, (own >= 15) & (own < 40)
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 4.25), sharex=True, sharey=True)
    scale, ink = 0.8, dict(width=0.0045, headwidth=3.4, headlength=4.0)
    light = lambda c: LinearSegmentedColormap.from_list("light", ["#ffffff", *c])
    x, y, V = (np.array(d["field"][k]) for k in ("x", "y", "vector"))
    # 1: what the stars show, and the affine part of it
    _arrows(ax[0], ref["p"][good], ref["linear"][good], scale, color=BLUE, width=0.011, headwidth=2.4, headlength=2.8, alpha=0.4, zorder=2)
    _arrows(ax[0], ref["p"][poor], ref["offset"][poor], scale, color="#b9b9b9", width=0.003, headwidth=3.4, headlength=4.0, zorder=1)
    _arrows(ax[0], ref["p"][good], ref["offset"][good], scale, color=INK, zorder=3, **ink)
    ax[0].set_title("Step 1: affine transformation", fontsize=9)
    # 2: what is left, with its errors, and the map learned from it
    im = [None, ax[1].pcolormesh(x, y, np.hypot(V[..., 0], V[..., 1]), cmap=light(["#d9e8fc", "#8db9f2"]), vmin=0, shading="gouraud", rasterized=True)]
    g = np.stack(np.meshgrid(x, y), -1)[1::3, 1::3].reshape(-1, 2)
    _arrows(ax[1], g, V[1::3, 1::3].reshape(-1, 2), scale, color=BLUE, width=0.007, headwidth=2.8, headlength=3.2, zorder=2)
    for p, v, S in zip(ref["p"][good], ref["residual"][good], ref["S"][good], strict=True):
        w, U = np.linalg.eigh([[S[0], S[1]], [S[1], S[2]]])
        ax[1].add_patch(Ellipse(p + v * scale, *(2 * scale * np.sqrt(w[::-1])), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fc="white", ec=INK, lw=0.4, alpha=0.75, zorder=3))
    _arrows(ax[1], ref["p"][good], ref["residual"][good], scale, color=INK, zorder=4, **ink)
    ax[1].set_title("Step 2: map of the distortion", fontsize=9)
    # 3: its error, and stars that had no part in it
    e = d["error"]
    im.append(ax[2].pcolormesh(e["x"], e["y"], np.array(e["sd"]), cmap=light(["#ddd9f9", "#8f7fe8"]), vmin=0, rasterized=True))
    _arrows(ax[2], out["p"], out["affine"], scale, color=ORANGE, width=0.011, headwidth=2.4, headlength=2.8, zorder=3)
    _arrows(ax[2], out["p"], out["tie"], scale, color=INK, zorder=4, **ink)
    ax[2].plot(*out["p"].T, ls="", marker="o", ms=2.8, color=INK, mec="white", mew=0.4, zorder=5)
    ax[2].set_title(f"Withheld stars: rms {d['rms_affine']:.0f} $\\to$ {d['rms_tie']:.0f} mas", fontsize=9)
    for a in ax:
        a.set_aspect("equal")
        a.set_xlabel(r"$\xi$ (arcsec)")
        a.set_xlim(x[0] - 12, x[-1] + 12), a.set_ylim(y[0] - 12, y[-1] + 12)
        a.spines[["top", "right"]].set_visible(True)
    ax[0].set_ylabel(r"$\eta$ (arcsec)")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.94, bottom=0.215, wspace=0.05)
    fig.canvas.draw()
    boxes = [a.get_position() for a in ax]
    # below the first panel a key to its arrows, below the others their color bars
    k = fig.add_axes([boxes[0].x0, 0.045, boxes[0].width, 0.05])
    k.set_xlim(0, boxes[0].width), k.set_ylim(0, 1), k.axis("off")
    per = boxes[0].width / (x[-1] - x[0] + 24)  # figure units per arcsec
    for y0, c, lw, lab in ((0.85, INK, 1.2, "star, 100 mas"), (0.0, BLUE, 3.0, "affine part, 100 mas")):
        k.annotate("", (100 * scale * per, y0), (0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, alpha=0.45 if c == BLUE else 1, shrinkA=0, shrinkB=0, mutation_scale=8), annotation_clip=False)
        k.text(100 * scale * per + 0.012, y0, lab, va="center", fontsize=8)
    for b, m, lab in zip(boxes[1:], im[1:], ("Size of the distortion (mas)", "Predicted uncertainty of the tie (mas)"), strict=True):
        cb = fig.colorbar(m, cax=fig.add_axes([b.x0, 0.075, b.width, 0.018]), orientation="horizontal", label=lab)
        cb.outline.set_linewidth(0.4)
    save(fig, "distortion")


TREAT = {"ignored": dict(color=VIOLET, marker="^", ls="--", label="color ignored"), "fixed": dict(color=YELLOW, marker="v", ls=":", label="fixed term per detector"), "free": dict(color=ORANGE, marker="D", ls="-.", label="free term per image"), "predicted": dict(color=BLUE, marker="o", ls="-", label="refraction predicted")}


def _by_color(ax):
    """Refraction of stars of each color, measured in SDSS images and predicted."""
    c = result("sdss/refraction_color")
    b = {k: np.array([r[k] for r in c["bins"]], float) for k in c["bins"][0]}
    o, col, pred = np.argsort(b["color"]), np.r_[b["color"], c["zero"]], np.r_[b["predicted"], 0.0]
    q = np.argsort(col)
    ax.plot(col[q], pred[q], color=INK, lw=1.2, label="predicted from spectra", zorder=2)
    ax.errorbar(b["color"][o], b["measured"][o], yerr=b["err"][o], color=BLUE, marker="o", ls="", ms=4.4, mec="white", mew=0.5, elinewidth=0.9, label="measured in images", zorder=3)
    ax.set_xlabel("$G_{\\rm BP}-G_{\\rm RP}$ (mag)"), ax.set_ylabel("Refraction at $\\tan z=1$ (mas)")
    ax.set_title("SDSS $r$, stars by color", fontsize=9)
    ax.legend(loc="upper right")
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True)


def _by_star(ax):
    """The same for single stars in three filters of DECam."""
    d = result("decam/refraction")
    for band, color, mk in (("g", GREEN, "s"), ("r", ORANGE, "D"), ("i", VIOLET, "^")):
        p = {k: np.array(v, float) for k, v in d["bands"][band]["points"].items()}
        for k, strong in ((p["measured_err"] >= 4, False), (p["measured_err"] < 4, True)):  # the less certain ones in the background
            ax.errorbar(p["predicted"][k], p["measured"][k], xerr=p["predicted_err"][k], yerr=p["measured_err"][k], color=color, marker=mk, ls="", ms=3.0 if strong else 1.8, mec="white", mew=0.3 if strong else 0, elinewidth=0.4, alpha=0.85 if strong else 0.3, label=f"${band}$" if strong else None, zorder=3 if strong else 2)
    lim = np.array([-85, 75])
    ax.plot(lim, lim, color=INK, lw=0.7, zorder=1)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("Predicted from spectrum (mas)"), ax.set_ylabel("Measured in images (mas)")
    ax.set_title("DECam, star by star", fontsize=9)
    ax.legend(loc="upper left", handletextpad=0.2)
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True)


def _optics(ax):
    """The color term of the optics of the SDSS camera."""
    s = result("sdss/refraction")
    x, O, E = np.array(s["column_offset"]), np.array(s["optics"])[:, :, 0], np.array(s["optics_err"])[:, :, 0]
    for i, (lab, color, mk) in enumerate((("along the scan", SOFT, "s"), ("across the scan", BLUE, "o"))):
        ax.errorbar(x, O[:, i], yerr=E[:, i], color=color, marker=mk, ls="", ms=4.4, mec="white", mew=0.5, elinewidth=0.9, label=lab, zorder=3)
    line = np.array([-70, 70])
    ax.plot(line, np.polyval(np.polyfit(x, O[:, 1], 1), line), color=BLUE, lw=0.9, zorder=2)
    ax.axhline(36 * s["lateral_north"], color=SOFT, lw=0.9, ls="--", zorder=2)
    ax.set_xlabel("Camera column, from the axis (arcmin)"), ax.set_ylabel("Displacement by the optics\n(refraction at $\\tan z=1$)")
    ax.set_title("SDSS, color term of the optics", fontsize=9)
    ax.legend(loc="upper right", handletextpad=0.2)
    ax.grid(color=GRID, lw=0.5), ax.set_axisbelow(True)


def _treatments(ax, t, title, n_max):
    """The few-star test with four treatments of color."""
    for i, (k, st) in enumerate(TREAT.items()):
        n = np.array(sorted(int(v) for v in t[k]))
        ax.errorbar(n * (1 + 0.02 * (i - 1.5)), [t[k][str(v)]["rms"] for v in n], yerr=[t[k][str(v)]["rms_se"] for v in n], lw=1.4, ms=4.2, mec="white", mew=0.5, elinewidth=0.8, **st)
    plain_log(ax, "y", [10, 15, 20, 30, 40, 60])
    number_axis(ax, [v for v in (3, 4, 5, 6, 8, 12, 20, 40) if v <= n_max])
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("rms error of bright stars (mas)")


def _parallax_error(ax):
    """Mean error of parallaxes from SDSS alone, by color of the star."""
    m, names = result("sdss/motions_pooled")["methods"], ("blue", "middle", "red")
    for i, (k, st) in enumerate((("no color", "ignored"), ("fixed color", "fixed"), ("ours", "predicted"))):
        v = [m[k][n]["parallax"] for n in names]
        ax.errorbar(np.arange(3) + 0.12 * (i - 1), [q["mean"] for q in v], yerr=[q["mean_se"] for q in v], color=TREAT[st]["color"], marker=TREAT[st]["marker"], ls="", ms=5, mec="white", mew=0.5, elinewidth=1)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(3), ["blue\n$<0.7$", "middle\n$0.7$–$2$", "red\n$>2$"])
    ax.set_xlabel("$G_{\\rm BP}-G_{\\rm RP}$ (mag)"), ax.set_ylabel("Mean parallax error (mas)")
    ax.set_title("SDSS $r$, many epochs", fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.5), ax.set_axisbelow(True)


def air():
    """Refraction from Gaia spectra: is the prediction right, and what is it worth for one tie and for many epochs?"""
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.75), layout="constrained")
    _by_color(ax[0])
    _treatments(ax[1], {k: v["all"] for k, v in result("decam/color")["bands"]["g"]["table"].items()}, "DECam $g$, a single tie", 20)
    _parallax_error(ax[2])
    fig.legend(*ax[1].get_legend_handles_labels(), loc="outside upper right", ncol=4, columnspacing=1.6, handlelength=2.4)
    save(fig, "air")


def color():
    """More of the same: single stars, the optics of the SDSS camera, and the few-star test for blue stars in SDSS."""
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.6), layout="constrained")
    _by_star(ax[0]), _optics(ax[1])
    _treatments(ax[2], {k: v["blue"] for k, v in result("sdss/color_pooled")["table"].items()}, "SDSS $r$, blue stars", 40)
    ax[2].legend(loc="upper right", fontsize=7, handlelength=2.2, borderaxespad=0.1)
    save(fig, "color")


YEAR = lambda mjd: 2000 + (np.asarray(mjd) - 51544.5) / 365.25
WD = {"survey": ("#8a8a8a", "s", "SDSS coordinates"), "shift": (YELLOW, "v", "shift of nearest stars"), "affine": (VIOLET, "^", "affine tie"), "affine + GP": (ORANGE, "D", "sequential method"), "local": ("#c23b6b", "P", "locally weighted"), "no color": (GREEN, "s", "our tie, color ignored"), "ours": (BLUE, "o", "our tie")}


def _track(r, mjd):
    """DR4 track (arcsec east and north) relative to its place at the middle of the epochs."""
    from pybast import geometry

    A = geometry.motion_design(r["ra"], r["dec"], np.atleast_1d(mjd), geometry.MJD_J2017_5)
    par = np.r_[0, 0, r["dr4"][2:]]
    return (A @ par - (geometry.motion_design(r["ra"], r["dec"], np.array([np.mean(r["mjd"])]), geometry.MJD_J2017_5) @ par)) / 1e3


def dwarf(star="2650215312368206976"):
    """The white dwarf of the 2012 and 2014 talks: its place on the sky at every SDSS epoch, colored by time, and how its motion becomes known."""
    r = result("sdss/dwarfs")["stars"][star]
    t = np.array(r["mjd"])
    year, norm = YEAR(t), matplotlib.colors.Normalize(1998.5, 2008)
    fig = plt.figure(figsize=(FULL, 3.75))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], left=0.07, right=0.99, top=0.94, bottom=0.115, hspace=0.3, wspace=0.27)
    sky = [fig.add_subplot(grid[i, 0]) for i in (0, 1)]
    fine = np.linspace(t.min() - 60, t.max() + 60, 600)
    for a, m, title in zip(sky, ("survey", "ours"), ("Coordinates given by SDSS", "Our tie to Gaia DR4"), strict=True):
        a.plot(*_track(r, fine).T, color=INK, lw=0.8, zorder=4)
        e = r[m]["epochs"]
        for x, d, S, y in zip(_track(r, t), np.array(e["offset"]) / 1e3, np.array(e["cov"]) / 1e6, year, strict=True):
            w, U = np.linalg.eigh([[S[0], S[1]], [S[1], S[2]]])
            c = TIME(norm(y))
            a.add_patch(Ellipse(x + d, *(2 * np.sqrt(w[::-1])), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fc=(*c[:3], 0.16), ec=c, lw=0.7, zorder=3))
        a.set_aspect("equal")
        a.set_xlim(0.86, -1.42), a.set_ylim(-0.42, 0.72)
        a.set_title(title, fontsize=9, loc="left")
        a.set_ylabel("North (arcsec)")
        a.spines[["top", "right"]].set_visible(True)
        a.text(0.02, 0.92, rf"$\mu={np.hypot(*r[m]['value'][3:]):.1f}\pm{np.hypot(*(np.array(r[m]['value'][3:]) * r[m]['err'][3:])) / np.hypot(*r[m]['value'][3:]):.1f}$ mas yr$^{{-1}}$", transform=a.transAxes, va="top", fontsize=8.5)
    sky[1].set_xlabel("East (arcsec)")
    sky[0].text(0.02, 0.79, rf"DR4: $\mu={np.hypot(*r['dr4'][3:]):.1f}\pm{np.hypot(*(np.array(r['dr4'][3:]) * r['dr4_err'][3:])) / np.hypot(*r['dr4'][3:]):.1f}$", transform=sky[0].transAxes, va="top", fontsize=8.5)
    fig.canvas.draw()
    box = sky[1].get_position()
    bar = fig.add_axes([box.x1 - 0.215, box.y0 + 0.075, 0.2, 0.016])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, TIME), cax=bar, orientation="horizontal", ticks=[1999, 2002, 2005, 2008])
    cb.ax.tick_params(labelsize=7, length=2, pad=1), cb.outline.set_linewidth(0.4)
    # what is left after the DR4 track, along the direction of motion
    a = fig.add_subplot(grid[0, 1])
    u = np.array(r["dr4"][3:]) / np.hypot(*r["dr4"][3:])
    for m, kw in (("survey", dict(color="#c9c9c9", zorder=1, label="SDSS coordinates")), ("ours", dict(zorder=3))):
        e = r[m]["epochs"]
        d, S = np.array(e["offset"]) @ u, np.array(e["cov"])
        sd = np.sqrt(S[:, 0] * u[0] ** 2 + 2 * S[:, 1] * u[0] * u[1] + S[:, 2] * u[1] ** 2)
        d = d - np.average(d, weights=1 / sd**2)
        if m == "survey":
            a.errorbar(year, d, yerr=sd, ls="", marker="s", ms=2.4, elinewidth=0.6, **kw)
        else:
            for y, v, q in zip(year, d, sd, strict=True):
                a.errorbar(y, v, yerr=q, ls="", marker="o", ms=2.8, elinewidth=0.6, color=TIME(norm(y)), **kw)
            a.plot([], [], marker="o", ls="", ms=3.4, color=TIME(0.6), label="our tie")
    a.axhline(0, color=INK, lw=0.7, zorder=2)
    a.set_ylabel("Position minus DR4\ntrack (mas)")
    a.set_ylim(-190, 190)
    a.legend(loc="upper left", ncol=2, handletextpad=0.1, columnspacing=0.8, borderpad=0.1)
    # the motion as epochs accumulate
    b = fig.add_subplot(grid[1, 1])
    for m in ("survey", "ours"):
        q = r[m]["running"]
        v, e = np.array(q["pm"]) @ u, np.sqrt((np.array(q["err"]) ** 2) @ u**2)
        c, z = ("#9a9a9a", 1) if m == "survey" else (BLUE, 3)
        b.fill_between(YEAR(q["mjd"]), v - e, v + e, color=c, alpha=0.25, lw=0, zorder=z)
        b.plot(YEAR(q["mjd"]), v, color=c, lw=1.3, zorder=z + 1, label=WD[m][2])
    b.axhline(0, color=INK, lw=0.7, zorder=2)
    b.set_ylim(-18, 18)
    b.set_ylabel("Proper motion minus DR4\n(mas yr$^{-1}$)")
    b.set_xlabel("Year of the last epoch used")
    b.legend(loc="lower left", ncol=2, handlelength=1.4, columnspacing=1.0)
    for q in (a, b):
        q.set_xlim(1998.3, 2008.4)
        q.grid(axis="y", color=GRID, lw=0.5)
        q.set_axisbelow(True)
    save(fig, "dwarf")


def tracks(stars=("2651505207011569152", "2654423998066862464", "2653414337154467200", "2650889617938853504")):
    """Four more white dwarfs at all epochs: place minus the DR4 track, averaged by season, for three ties, and the motion that ours gives."""
    D = result("sdss/dwarfs")["stars"]
    fig, ax = plt.subplots(2, 4, figsize=(FULL, 3.5), sharex=True, sharey=True)
    for j, s in enumerate(stars):
        r = D[s]
        year = YEAR(r["mjd"])
        season = np.floor(year - 0.45).astype(int)  # the field is observed from August to January
        for i in (0, 1):
            a = ax[i, j]
            for k, m in enumerate(("survey", "affine", "ours")):
                e, (c, mk, lab) = r[m]["epochs"], WD[m]
                use = np.array(e["used"])
                d, v = np.array(e["offset"])[:, i], np.array(e["cov"])[:, 2 * i]
                mean = np.average(d[use], weights=1 / v[use])
                x, y, q = [], [], []
                for g in np.unique(season[use]):
                    n = use & (season == g)
                    w = 1 / v[n]
                    x.append(np.average(year[n], weights=w)), y.append(np.average(d[n], weights=w) - mean), q.append(w.sum() ** -0.5)
                a.errorbar(np.array(x) + 0.14 * (k - 1), y, yerr=q, ls="", marker=mk, color=c, ms=3.4, mec="white", mew=0.4, elinewidth=0.8, label=lab, zorder=2 + k)
            # our fitted motion minus DR4's, with its error, through the mean of the epochs
            v = np.array(r["ours"]["epochs"]["cov"])[:, 2 * i]
            t0, t = np.average(year, weights=1 / v), np.linspace(1998.4, 2008.2, 50)
            slope, err = r["ours"]["delta"][3 + i], r["ours"]["err"][3 + i]
            a.fill_between(t, (slope - err) * (t - t0), (slope + err) * (t - t0), color=BLUE, alpha=0.18, lw=0, zorder=1)
            a.axhline(0, color=INK, lw=0.7, zorder=1)
            a.set_ylim(-75, 75)
            a.set_xlim(1998.1, 2008.5)
            a.set_xticks([2000, 2004, 2008])
            a.grid(axis="y", color=GRID, lw=0.5)
            a.set_axisbelow(True)
        ax[0, j].set_title(f"{r['name'][:5]}{r['name'][10:15]}, $G={r['G']:.1f}$\n" + rf"$\mu={np.hypot(*r['dr4'][3:]):.0f}$ mas yr$^{{-1}}$", fontsize=8.5)
        ax[1, j].set_xlabel("Year")
    ax[0, 0].set_ylabel("East $-$ DR4 (mas)")
    ax[1, 0].set_ylabel("North $-$ DR4 (mas)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), handletextpad=0.1, columnspacing=1.6)
    fig.tight_layout(w_pad=0.4, h_pad=0.5, rect=(0, 0, 1, 0.98))
    save(fig, "tracks")


def _density(X, limits, contours):
    """Smoothed density of samples (N, 2) on a grid, and the levels that enclose these fractions of it, from the lowest up."""
    from scipy.stats import gaussian_kde

    gx, gy = np.meshgrid(*(np.linspace(*v, 70) for v in limits))
    p = gaussian_kde(X.T)(np.stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    level = np.sort(p.ravel())[::-1]
    return gx, gy, p, [level[np.searchsorted(np.cumsum(level) / level.sum(), c)] for c in contours][::-1]


def _corner(axes, r, names, contours=(0.6827, 0.9545), other=None, lim=None):
    """Corner plot of posterior samples: 68% and 95% regions, marginal distributions, DR4 (orange) and the least-squares solution (dashed). With
    ``other``, a second posterior is drawn over it in crimson, and the dashed curves are the least-squares solution of that one."""
    from scipy.stats import gaussian_kde

    X, dr4 = (np.array(r[k]) for k in ("samples", "dr4"))
    ls, V = (np.array((other or r)[k]) for k in ("least_squares", "least_squares_cov"))
    use = [("east", "north", "parallax", "pmra", "pmdec").index(n) for n in names]
    if lim is None:
        lim = {i: (min(q["median"][i] - 3.4 * q["sd"][i] for q in (r, other or r)), max(q["median"][i] + 3.4 * q["sd"][i] for q in (r, other or r))) for i in use}
    fill = LinearSegmentedColormap.from_list("posterior", ["#cfe2f9", "#6aa7ea"])
    n, dash = len(use), CRIMSON if other else INK
    for a, i in enumerate(use):
        for b, j in enumerate(use):
            ax = axes[a][b]
            if b > a:
                ax.set_visible(False)
                continue
            ax.set_xlim(lim[j])
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune="both"))
            ax.tick_params(length=2, labelsize=7.2)
            if a == b:
                ax.hist(X[:, i], np.linspace(*lim[i], 26), density=True, color="#cfe2f9", ec="none")
                g = np.linspace(*lim[i], 200)
                ax.plot(g, gaussian_kde(X[:, i])(g), color=BLUE, lw=1.3)
                if other:
                    ax.plot(g, gaussian_kde(np.array(other["samples"])[:, i])(g), color=CRIMSON, lw=1.3)
                ax.plot(g, np.exp(-0.5 * (g - ls[i]) ** 2 / V[i, i]) / np.sqrt(2 * np.pi * V[i, i]), color=dash, lw=0.8, ls=(0, (3, 2)))
                ax.set_yticks([])
                ax.spines["left"].set_visible(False)
                ax.axvspan(dr4[i] - r["dr4_err"][i], dr4[i] + r["dr4_err"][i], color=ORANGE, alpha=0.25, lw=0)
                ax.axvline(dr4[i], color=ORANGE, lw=1.2)
            else:
                ax.set_ylim(lim[i])
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune="both"))
                gx, gy, p, level = _density(X[:, [j, i]], (lim[j], lim[i]), contours)
                ax.contourf(gx, gy, p, [*level, p.max()], cmap=fill)
                ax.contour(gx, gy, p, level, colors=BLUE, linewidths=0.9)
                if other:
                    gx, gy, p, level = _density(np.array(other["samples"])[:, [j, i]], (lim[j], lim[i]), contours)
                    ax.contour(gx, gy, p, level, colors=CRIMSON, linewidths=1.0)
                else:
                    w, U = np.linalg.eigh(V[np.ix_([j, i], [j, i])])
                    for c in contours:
                        s = np.sqrt(-2 * np.log(1 - c))
                        ax.add_patch(Ellipse(ls[[j, i]], *(2 * s * np.sqrt(w[::-1])), angle=np.degrees(np.arctan2(U[1, 1], U[0, 1])), fc="none", ec=INK, lw=0.7, ls=(0, (3, 2)), zorder=3))
                ax.axvline(dr4[j], color=ORANGE, lw=0.8, zorder=4), ax.axhline(dr4[i], color=ORANGE, lw=0.8, zorder=4)
                ax.plot(dr4[j], dr4[i], marker="s", ms=4, color=ORANGE, mec="white", mew=0.5, zorder=5)
                ax.spines[["top", "right"]].set_visible(True)
            if a < n - 1:
                ax.set_xticklabels([])
            if b > 0 or a == 0:
                ax.set_yticklabels([])


CORNER = {"east": "$\\Delta{\\alpha*}$ (mas)", "north": "$\\Delta\\delta$ (mas)", "parallax": "$\\varpi$ (mas)", "pmra": "$\\mu_{\\alpha*}$ (mas yr$^{-1}$)", "pmdec": "$\\mu_\\delta$ (mas yr$^{-1}$)"}


def corner():
    """What the SDSS epochs of one white dwarf say about its position, parallax and motion, and the parallaxes of all ten against DR4. Not in the paper; kept
    beside the results."""
    d = result("sdss/dwarfs_posterior")
    star, d = d["shown"], d["stars"]
    r, names = d[star], list(CORNER)
    fig, ax = plt.subplots(5, 5, figsize=(FULL, 6.5), gridspec_kw=dict(left=0.085, right=0.99, top=0.965, bottom=0.075, hspace=0.07, wspace=0.07))
    _corner(ax, r, names)
    for i, n in enumerate(names):
        ax[4, i].set_xlabel(CORNER[n], fontsize=8.5)
        if i:
            ax[i, 0].set_ylabel(CORNER[n], fontsize=8.5)
        ax[i, i].set_title(f"${round(r['median'][i], 1) + 0.0:.1f}^{{+{r['plus'][i]:.1f}}}_{{-{r['minus'][i]:.1f}}}$", fontsize=8.5, pad=3)
    fig.align_ylabels(ax[1:, 0]), fig.align_xlabels(ax[4])
    # all ten parallaxes
    a = fig.add_axes([0.63, 0.625, 0.355, 0.335])
    a.plot([-2, 23], [-2, 23], color=INK, lw=0.7, zorder=1)
    for k, q in d.items():
        x, y = q["dr4"][2], q["median"][2]
        mine = k == star
        a.errorbar(x, y, xerr=q["dr4_err"][2], yerr=[[q["minus"][2]], [q["plus"][2]]], color=BLUE, marker="o", ms=5 if mine else 4, mec=INK if mine else "white", mew=0.9 if mine else 0.5, elinewidth=1.1 if q["sd"][2] < 10 else 0.6, alpha=1 if q["sd"][2] < 10 else 0.5, zorder=3 if q["sd"][2] < 10 else 2)
    a.annotate(f"{r['name'][:5]}{r['name'][10:15]}".replace("-", "$-$"), (r["dr4"][2], r["median"][2]), xytext=(-6, 4), textcoords="offset points", ha="right", va="bottom", fontsize=7.8)
    a.set_xlim(0, 22), a.set_ylim(-19, 36)
    a.set_xlabel("Parallax in Gaia DR4 (mas)", fontsize=8.5), a.set_ylabel("Parallax from SDSS alone (mas)", fontsize=8.5)
    a.grid(color=GRID, lw=0.5), a.set_axisbelow(True)
    key = [matplotlib.patches.Patch(fc="#9cc4f4", ec=BLUE, lw=0.9, label="SDSS epochs, MCMC: 68% and 95%"), plt.Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2)), label="same, least squares"), plt.Line2D([], [], color=ORANGE, lw=1.2, marker="s", ms=4, mec="white", mew=0.5, label="Gaia DR4")]
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(0.285, 0.975), fontsize=7.8, handlelength=1.8)
    keep(fig, "dwarf_corner")


def corners():
    """The same for all ten, parallax and proper motion only. Not in the paper; kept beside the results."""
    d = result("sdss/dwarfs_posterior")["stars"]
    fig = plt.figure(figsize=(12.5, 5.9))
    outer = fig.add_gridspec(2, 5, left=0.045, right=0.995, top=0.935, bottom=0.075, hspace=0.36, wspace=0.27)
    names = ("parallax", "pmra", "pmdec")
    for q, r in enumerate(d.values()):
        ax = outer[q // 5, q % 5].subgridspec(3, 3, hspace=0.08, wspace=0.08).subplots()
        _corner(ax, r, names)
        for i, n in enumerate(names):
            ax[2, i].set_xlabel(CORNER[n], fontsize=7)
            if i:
                ax[i, 0].set_ylabel(CORNER[n], fontsize=7)
            for j in range(3):
                ax[i, j].tick_params(labelsize=6)
        ax[0, 0].text(1.15, 0.98, f"{r['name'][:5]}{r['name'][10:15]}, $G={r['G']:.1f}$".replace("-", "$-$") + f"\n$\\varpi={r['median'][2]:.1f}^{{+{r['plus'][2]:.1f}}}_{{-{r['minus'][2]:.1f}}}$ mas\nDR4: ${r['dr4'][2]:.2f}\\pm{r['dr4_err'][2]:.2f}$", transform=ax[0, 0].transAxes, va="top", fontsize=8)
    keep(fig, "dwarfs_corners")


def posterior():
    """The posterior of one white dwarf with our tie and with an ordinary one that has a single Gaussian error per image: from all reference stars, and
    from five. The same for all ten, from all reference stars, is kept beside the results."""
    d, t = result("sdss/dwarfs_posterior"), result("sdss/dwarfs_traditional")
    star, names = d["shown"], ("parallax", "pmra", "pmdec")
    n = round(np.median([r["references"] for r in t["stars"]["scatter"].values()]), -1)
    cases = ((f"All reference stars, about {n:.0f} per image", d["stars"][star], t["stars"]["scatter"][star]), ("Five reference stars per image", t["five"]["ours"], t["five"]["scatter"]))
    lim = {i: (min(q["median"][i] - 3.2 * q["sd"][i] for c in cases for q in c[1:]), max(q["median"][i] + 3.2 * q["sd"][i] for c in cases for q in c[1:])) for i in (2, 3, 4)}
    fig = plt.figure(figsize=(FULL, 3.95))
    outer = fig.add_gridspec(1, 2, left=0.075, right=0.995, top=0.85, bottom=0.115, wspace=0.17)
    for k, (title, ours, other) in enumerate(cases):
        ax = outer[k].subgridspec(3, 3, hspace=0.07, wspace=0.07).subplots()
        _corner(ax, ours, names, other=other, lim=lim)
        for i, m in enumerate(names):
            ax[2, i].set_xlabel(CORNER[m], fontsize=8.5)
            if i:
                ax[i, 0].set_ylabel(CORNER[m], fontsize=8.5)
        fig.align_ylabels(ax[1:, 0]), fig.align_xlabels(ax[2])
        top, x0 = ax[0, 0], ax[0, 0].get_position()
        fig.text(x0.x0, 0.885, title, fontsize=9.5, va="bottom")
        rows = [("", "$\\varpi$", "$\\mu_{\\alpha*}$", "$\\mu_\\delta$")] + [(name, *(f"{round(q[v][i], 1) + 0.0:.1f}$\\,\\pm\\,${q[e][i]:.1f}" for i in (2, 3, 4))) for name, q, v, e in (("our tie", ours, "median", "sd"), ("affine fit", other, "median", "sd"), ("DR4", ours, "dr4", "dr4_err"))]
        for a, row in enumerate(rows):
            for b, (cell, x) in enumerate(zip(row, (1.12, 2.02, 2.62, 3.2), strict=True)):
                top.text(x, 0.93 - 0.17 * a, cell.replace("-", "$-$"), transform=top.transAxes, fontsize=7.4, ha="left" if b == 0 else "center", va="baseline")
    key = [matplotlib.patches.Patch(fc="#9cc4f4", ec=BLUE, lw=0.9, label="our tie"), plt.Line2D([], [], color=CRIMSON, lw=1.3, label="affine fit, one Gaussian uncertainty per image"), plt.Line2D([], [], color=CRIMSON, lw=0.8, ls=(0, (3, 2)), label="same, uncertainty as quoted"), plt.Line2D([], [], color=ORANGE, lw=1.2, marker="s", ms=4, mec="white", mew=0.5, label="Gaia DR4")]
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(0.065, 1.0), ncol=4, fontsize=8.2, handlelength=1.8, columnspacing=1.6)
    save(fig, "posterior")
    # all ten
    fig = plt.figure(figsize=(12.5, 6.1))
    outer = fig.add_gridspec(2, 5, left=0.045, right=0.995, top=0.9, bottom=0.075, hspace=0.36, wspace=0.27)
    for q, (k, r) in enumerate(d["stars"].items()):
        o = t["stars"]["scatter"][k]
        ax = outer[q // 5, q % 5].subgridspec(3, 3, hspace=0.08, wspace=0.08).subplots()
        _corner(ax, r, names, other=o)
        for i, m in enumerate(names):
            ax[2, i].set_xlabel(CORNER[m], fontsize=7)
            if i:
                ax[i, 0].set_ylabel(CORNER[m], fontsize=7)
            for j in range(3):
                ax[i, j].tick_params(labelsize=6)
        ax[0, 0].text(1.12, 1.0, f"{r['name'][:5]}{r['name'][10:15]}".replace("-", "$-$") + f", $G={r['G']:.1f}$\nour tie: $\\varpi={r['median'][2]:.1f}\\pm{r['sd'][2]:.1f}$ mas\naffine fit: ${o['median'][2]:.1f}\\pm{o['sd'][2]:.1f}$\nDR4: ${r['dr4'][2]:.2f}\\pm{r['dr4_err'][2]:.2f}$", transform=ax[0, 0].transAxes, va="top", fontsize=7.8)
    fig.legend(handles=[key[0], key[1], key[3]], loc="upper left", bbox_to_anchor=(0.035, 1.0), ncol=3, fontsize=9, handlelength=1.8, columnspacing=1.8)
    keep(fig, "dwarfs_corners_traditional")


def keep(fig, name, where="sdss"):
    """A figure that is not in the paper: a PDF beside the results it shows."""
    fig.savefig(RESULTS / where / f"{name}.pdf")
    plt.close(fig)
    print(RESULTS / where / f"{name}.pdf")


def dwarfs():
    """All ten white dwarfs: proper motions minus DR4's by method, and what five reference stars per image give. Not in the paper, whose table has the
    values; kept beside the results."""
    d, few = result("sdss/dwarfs"), result("sdss/dwarfs_few")["summary"]
    stars = list(d["stars"].values())
    fig, ax = plt.subplots(1, 4, figsize=(FULL, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1.35, 1, 1]))
    show = ("survey", "affine", "ours")
    for j, a in enumerate(ax[:2]):
        for i, r in enumerate(stars):
            for k, m in enumerate(show):
                c, mk, lab = WD[m]
                a.errorbar(r[m]["delta"][3 + j], -i - 0.22 * (k - 1), xerr=np.hypot(r[m]["err"][3 + j], r["dr4_err"][3 + j]), color=c, marker=mk, ms=3.6, mec="white", mew=0.4, elinewidth=0.9, label=lab if i == 0 else None)
        a.axvline(0, color=INK, lw=0.7, zorder=1)
        a.set_xlim(-11, 13)
        a.set_ylim(-len(stars) + 0.4, 0.6)
        a.set_xlabel(rf"$\Delta\mu_{{{('alpha*', 'delta')[j]}}}$ (mas yr$^{{-1}}$)".replace("{alpha*}", r"{\alpha*}").replace("{delta}", r"{\delta}"))
        a.set_yticks(-np.arange(len(stars)), [r["name"][:5] + r["name"][10:13] + r["name"][13:15] for r in stars] if j == 0 else [])
        a.grid(axis="x", color=GRID, lw=0.5)
        a.set_axisbelow(True)
    ax[0].tick_params(axis="y", labelsize=7.6, length=0)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.1, 1.0), ncol=3, handlelength=1.6, handletextpad=0.5, columnspacing=1.4)
    order = ("shift", "local", "affine + GP", "affine", "ours")
    for a, key, lab in ((ax[2], "pm_rms", "rms difference\nfrom DR4 (mas yr$^{-1}$)"), (ax[3], "pm_ratio", "error ratio\n(1 = calibrated)")):
        for i, m in enumerate(order):
            c, mk, name = WD[m]
            v = few[m][key]
            a.plot([0 if key == "pm_rms" else 1, v], [-i, -i], color=c, lw=1.2, alpha=0.5, solid_capstyle="butt")
            a.plot(v, -i, marker=mk, color=c, ms=5.5, mec="white", mew=0.5)
            a.annotate(f"{v:.2f}", (v, -i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.8)
        a.set_yticks(-np.arange(len(order)), [WD[m][2].replace("shift of nearest stars", "shift").replace("affine first, then GP", "affine first,\nthen GP") for m in order] if key == "pm_rms" else [])
        a.tick_params(axis="y", labelsize=7.6, length=0)
        a.set_ylim(-len(order) + 0.4, 0.6)
        a.set_xlabel(lab)
        a.set_axisbelow(True)
    ax[2].set_xlim(0, 4.9), ax[3].set_xlim(0.7, 4.1)
    ax[3].axvline(1, color=INK, lw=0.7, zorder=1)
    fig.text(0.79, 0.975, "Five reference stars per image", ha="center", va="top", fontsize=9)
    fig.tight_layout(w_pad=0.9, rect=(0, 0, 1, 0.94))
    keep(fig, "dwarfs_motions")


def blind():
    """The second, blind half of Stripe 82: motions predicted from SDSS and Gaia DR3 against Gaia DR4."""
    from scipy.stats import norm

    d = result("stripe82/summary")
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.7))
    e = np.array(d["histogram"]["edges"])
    for src, c, ls, lab in (("naive", VIOLET, (0, (2, 1)), "SDSS + DR3, offset ignored"), ("sdss", ORANGE, "-", "SDSS alone"), ("both", BLUE, "-", "SDSS + DR3")):
        ax[0].stairs(d["histogram"]["density"][src], e, color=c, lw=1.4, ls=ls, label=lab)
    x = np.linspace(-5, 5, 300)
    ax[0].plot(x, norm.pdf(x), color=INK, lw=0.9, label="calibrated")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-4, 2.5)
    ax[0].set_xlim(-5, 5)
    ax[0].set_xlabel("(predicted motion $-$ DR4) / predicted uncertainty")
    ax[0].set_ylabel("Density")
    ax[0].legend(loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.8)
    G = [r["G"] for r in d["errors"]]
    for k, c, mk, ls, lab in (("sdss", ORANGE, "D", "-.", "SDSS alone"), ("dr3", SOFT, "s", "--", "Gaia DR3"), ("both", BLUE, "o", "-", "SDSS + DR3"), ("dr4", GREEN, "^", ":", "Gaia DR4")):
        ax[1].plot(G, [r[k] for r in d["errors"]], color=c, marker=mk, ls=ls, lw=1.4, ms=4.2, mec="white", mew=0.5, label=lab)
    plain_log(ax[1], "y", [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    ax[1].set_xlabel("$G$ (mag)")
    ax[1].set_ylabel("Proper-motion uncertainty (mas yr$^{-1}$)")
    ax[1].grid(axis="y", color=GRID, lw=0.5)
    ax[1].legend(loc="lower right")
    fig.tight_layout(w_pad=1.5)
    save(fig, "blind")


TIES = {"plain": dict(color=VIOLET, marker="^", ls="--", label="affine, Gaia stars"), "plain all": dict(color=VIOLET, marker="^", ls=(0, (1, 1.2)), mfc="white", label="affine, all stars"),
        "tied": dict(color=GREEN, marker="s", ls="-", label="distortion from Gaia stars"), "joint": dict(color=BLUE, marker="o", ls="-", label="joint solution")}


def dense():
    """One DECam exposure at full density, for the deep field and for the one with exposures as short as those of Rubin: the error of a withheld star
    relative to that of an affine tie to the known Gaia stars."""
    fig, ax = plt.subplots(1, 2, figsize=(COL, 2.35), sharey=True, gridspec_kw=dict(left=0.14, right=0.995, top=0.76, bottom=0.17, wspace=0.08))
    bins = ("15-18", "18-19", "19-20", "20-21.5")
    x = np.arange(len(bins))
    for a, field, name in ((ax[0], "decam", "60\u2013300 s"), (ax[1], "short", "15\u201330 s")):
        d = result(f"{field}/single")
        for k, m in enumerate(("tied", "plain all", "joint")):
            v, st = [d[f"own track {b}"][m] for b in bins], TIES[m]
            a.errorbar(x + 0.07 * (k - 1), [q["relative"] for q in v], yerr=[q["relative_se"] for q in v], elinewidth=0.8, lw=1.4, ms=4.2, mec=st["color"] if "mfc" in st else "white", mew=0.8 if "mfc" in st else 0.5, **st)
        a.axhline(1, color=VIOLET, ls="--", lw=1.4, label=TIES["plain"]["label"])
        a.set_xticks(x, ["<18", "18\u201319", "19\u201320", ">20"], fontsize=7.6), a.set_xlabel("$G$ (mag)"), a.set_title(name, fontsize=8.5)
        a.grid(axis="y", color=GRID, lw=0.5), a.set_axisbelow(True)
    ax[0].set_ylim(0.7, 1.05), ax[0].set_ylabel("rms error relative to affine tie")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=2.2, columnspacing=1.2, fontsize=7.4)
    save(fig, "dense")


SOLUTIONS = {"affine": dict(color=VIOLET, marker="^", ls="--", label="affine ties to Gaia stars"), "pipeline": dict(color=ORANGE, marker="D", ls="-.", label="pipeline, as in Data Preview 2"),
             "sequential": dict(color=ORANGE, marker="D", ls=(0, (1, 1.2)), mfc="white", label="same, refraction removed"), "joint": dict(color=BLUE, marker="o", ls=(0, (1, 1.2)), mfc="white", label="joint solution"),
             "population": dict(color=BLUE, marker="o", ls="-", label="joint, with inferred population")}


def rubin():
    """Simulated stacks of ten years of Rubin visits. First panel: how far a galaxy at a random place is off in one visit, by how the visit is registered.
    Others: errors of the proper motions and parallaxes of stars beyond Gaia, by magnitude, and their calibration."""
    d = result("rubin/stacks")
    t, off = d["table"], d["registration"]
    bins = [g for g in t if g != "all"]
    x = np.array([np.mean([float(v) for v in g.split("-")]) for g in bins])
    fig, ax = plt.subplots(1, 4, figsize=(FULL, 2.5), gridspec_kw=dict(left=0.115, right=0.995, top=0.84, bottom=0.17, wspace=0.42, width_ratios=[0.86, 1, 1, 1]))
    rows = (("at rest", "stars at rest", YELLOW, "v"), ("affine", "affine tie", VIOLET, "^"), ("from Gaia stars", "distortion,\nGaia stars", GREEN, "s"), ("joint", "joint\nsolution", BLUE, "o"))
    for y, (m, _, hue, mark) in enumerate(rows[::-1]):
        v = off[m]["rms"]
        ax[0].plot([1, v], [y, y], color=hue, lw=1.4, solid_capstyle="butt"), ax[0].plot(v, y, mark, color=hue, ms=5.5, mec="white", mew=0.5)
        ax[0].text(v * 1.3, y, f"{v:.0f}" if v > 20 else f"{v:.1f}", va="center", fontsize=8)
    plain_log(ax[0], "x", (1, 3, 10, 30)), ax[0].set_xlim(1, 130), ax[0].set_ylim(-0.6, 3.6)
    ax[0].set_yticks(range(4), [r[1] for r in rows[::-1]], fontsize=8), ax[0].tick_params(axis="y", length=0), ax[0].spines["left"].set_visible(False)
    ax[0].set_xlabel("Registration error (mas)")
    for k, (m, st) in enumerate(SOLUTIONS.items()):
        kw = dict(elinewidth=0.8, lw=1.4, ms=4.4, mec=st["color"] if "mfc" in st else "white", mew=0.8 if "mfc" in st else 0.5, zorder=3 + k, **st)
        for a, q in zip(ax[1:], ("pm", "px", "all_z"), strict=True):
            a.errorbar(x + 0.03 * (k - 2), [t[g][m][q] for g in bins], yerr=[t[g][m][f"{q}_se"] for g in bins], **kw)
    for a, name, ticks, ends in ((ax[1], "Proper motion error (mas yr$^{-1}$)", (0.2, 0.3, 0.5, 1), (0.19, 1.2)), (ax[2], "Parallax error (mas)", (0.2, 0.3, 0.5, 1, 2), (0.14, 3))):
        plain_log(a, "y", ticks), a.set_ylim(*ends), a.set_ylabel(name)
    ax[3].axhline(1, color=INK, lw=0.7), ax[3].set_ylabel("Error ratio (1 = calibrated)")
    for a in ax[1:]:
        a.set_xlabel("$r$ (mag)"), a.set_xticks([21, 22, 23]), a.set_xlim(20.9, 23.7), a.grid(axis="y", color=GRID, lw=0.5), a.set_axisbelow(True)
    h, lab = ax[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.53, 1.02), handlelength=2.3, columnspacing=1.2, fontsize=7.6)
    keep(fig, "stacks", "rubin")


HIDDEN = {
    "at rest": dict(color=YELLOW, marker="v", ls=":", label="assumed to be at rest"),
    "left out": dict(color=CRIMSON, marker="^", ls="--", label="omitted"),
    "wide": dict(color=GREEN, marker="s", ls="-.", label="given a wide prior around zero"),
    "wide, centered": dict(color=CRIMSON, marker="^", ls=(0, (1, 1.2)), mfc="white", label="given a wide prior around their mean"),
    "learned": dict(color=BLUE, marker="o", ls="-", label="drawn from an inferred population"),
    "learned, around": dict(color=BLUE, marker="o", ls=(0, (1, 1.2)), mfc="white", label="same, with DR4 stars around the images"),
}


def objects(stars="0-19"):
    """A field with few Gaia stars or none: the motions of the others, and how well two occasions years apart are tied, by what is assumed of them."""
    d, q = result("decam/hidden"), result("decam/hidden_population")
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.9), gridspec_kw=dict(left=0.065, right=0.995, top=0.755, bottom=0.15, wspace=0.27, width_ratios=[1.05, 1, 1]))
    r, gi, v = (np.array(q["stars"][k]) for k in ("r", "g_i", "speed"))
    for c, color, k, name, xy in (("0.6", "#12417a", gi < 1.2, "blue stars", (23.85, 0.42)), ("2.6", "#b5472f", gi > 1.8, "red stars", (17.1, 74))):
        ax[0].fill_between(q["mag"], q["curve"][c]["lo"], q["curve"][c]["hi"], color=color, alpha=0.16, lw=0)
        ax[0].plot(q["mag"], q["curve"][c]["speed"], color=color, lw=1.3)
        ax[0].plot(r[k], v[k], ".", color=color, ms=3.4, mew=0, alpha=0.75)
        ax[0].text(*xy, name, color=INK, fontsize=8, ha="right" if c == "0.6" else "left")
    ax[0].set_yscale("log"), ax[0].set_ylim(0.3, 110), ax[0].set_xlim(16.8, 24)
    ax[0].set_yticks([1, 10, 100], ["1", "10", "100"])
    ax[0].set_xlabel("$r$ magnitude"), ax[0].set_ylabel("Proper motion (mas yr$^{-1}$)")
    ks = sorted({int(k) for m in d["real"][stars].values() for k in m})
    for m, st in HIDDEN.items():
        t = d["real"][stars][m]
        x = [ks.index(int(k)) for k in t]
        for a, key in ((ax[1], "rms"), (ax[2], "ratio")):
            a.errorbar(x, [t[k][key] for k in t], yerr=[t[k][f"{key}_se"] for k in t], ms=4.4, mec=st["color"] if "mfc" in st else "white", mew=0.8 if "mfc" in st else 0.5, lw=1.4, elinewidth=0.8, zorder=4 if m.startswith("learned") else 3, **{k: v for k, v in st.items()})
    for a in ax[1:]:
        a.set_xticks(range(len(ks)), [str(k) for k in ks]), a.set_xlabel("Gaia stars used")
        a.grid(axis="y", color=GRID, lw=0.5), a.set_axisbelow(True)
    ax[1].set_ylim(0, 42), ax[1].set_ylabel("rms error (mas)")
    ax[2].axhline(1, color=INK, lw=0.7, zorder=2), ax[2].set_yscale("log"), ax[2].set_ylim(0.8, 5.6)
    ax[2].set_yticks([1, 1.5, 2, 3, 5], ["1", "1.5", "2", "3", "5"]), ax[2].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[2].set_ylabel("Error ratio (1 = calibrated)")
    h, lab = ax[1].get_legend_handles_labels()
    fig.text(0.355, 0.975, f"The other stars, about {round(d['others'], -1):.0f}, are", fontsize=8.4, va="top")
    fig.text(0.02, 0.975, "Points: motions that were hidden.\nBands: the population inferred from\ntwo epochs and five Gaia stars.", fontsize=7.6, va="top", linespacing=1.25)
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.345, 0.95), ncol=2, fontsize=7.6, handlelength=2.4, columnspacing=1.6, handletextpad=0.5)
    save(fig, "objects")


def brightness():
    """The shift of DECam centroids with brightness along the direction of the zenith, and the false parallaxes it makes in a stack."""
    w = result("decam/whole")
    t, px = w["tilt"], w["parallax"]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(left=0.075, right=0.995, top=0.93, bottom=0.17, wspace=0.2, width_ratios=[1, 1.25]))
    x, at = np.array(t["error"], float), lambda v: np.insert(np.array(v, float), 1, 0.0)
    x = np.insert(x, 1, float(t["zero"]))
    for k, name, st in (("gaia", "known Gaia stars", dict(color=ORANGE, marker="D", ls="--", mfc="white", mec=ORANGE, mew=0.9)), ("all", "all stars", dict(color=BLUE, marker="o", ls="-", mec="white", mew=0.5))):
        ax[0].errorbar(x, at(t[k]), yerr=at(t[f"{k}_se"]), lw=1.4, ms=4.4, elinewidth=0.8, label=f"learned from {name}", **st)
    ax[0].axhline(0, color=INK, lw=0.7)
    ax[0].set_xscale("log"), ax[0].set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"]), ax[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].set_xlabel("Centroid uncertainty in the exposure (mas)"), ax[0].set_ylabel("Shift toward the zenith (mas)")
    ax[0].legend(loc="lower left")
    for (k, name, st), dx in zip((("left out", "ignored", dict(color=VIOLET, marker="^")), ("from Gaia stars", "from known Gaia stars", dict(color=ORANGE, marker="D", mfc="white", mec=ORANGE, mew=0.9)), ("from all stars", "from all stars", dict(color=BLUE, marker="o"))), (-0.09, 0, 0.09), strict=True):
        v = list(px[k].values())
        ax[1].errorbar([q["mag"] + dx for q in v], [q["mean"] for q in v], yerr=[q["mean_se"] for q in v], ls="", ms=5, elinewidth=0.9, label=name, **dict(dict(mec="white", mew=0.5), **st))
    edge = (px["left out"]["G 20-21.5"]["mag"] + px["left out"]["r 21-22"]["mag"]) / 2
    ax[1].axvline(edge, color=SOFT, lw=0.7, ls=":")
    ax[1].axhline(0, color=INK, lw=0.7)
    ax[1].set_xlabel("$r$ magnitude"), ax[1].set_ylabel("Mean parallax (mas)")
    top = ax[1].get_ylim()[1]
    ax[1].set_ylim(top=1.18 * top)
    ax[1].text(edge - 0.08, 1.15 * top, "withheld stars, minus DR4", ha="right", va="top", fontsize=7.8), ax[1].text(edge + 0.08, 1.15 * top, "stars beyond Gaia", va="top", fontsize=7.8)
    ax[1].legend(loc="center left", title="Shift with brightness", title_fontsize=8, alignment="left")
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.5), a.set_axisbelow(True)
    save(fig, "brightness")


def epochs():
    """A stack with DR4 hidden for most stars, for four treatments of these. Left: proper motions of withheld stars by the number of occasions, with five
    Gaia stars; the last point is the complete stack. Middle: in the complete stack, by the number of Gaia stars. Right: of stars too faint for Gaia."""
    d, w, o = result("decam/hidden_epochs"), result("decam/whole_known"), result("decam/whole")["occasions"]
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.95), gridspec_kw=dict(left=0.06, right=0.995, top=0.765, bottom=0.15, wspace=0.24))
    kw = lambda st: dict(ms=4.4, mec=st["color"] if "mfc" in st else "white", mew=0.8 if "mfc" in st else 0.5, lw=1.4, elinewidth=0.8, **st)
    ns = [2, 3, 5, 9, 17, int(o)]
    ks = [k for k in ("0", "1", "3", "5", "10", "20", "40", "all") if k in w["withheld"]["learned"]]
    for m in ("at rest", "left out", "wide", "learned"):
        z = 4 if m == "learned" else 3
        t = [d["5"]["withheld"]["0-19"][m][str(n)] for n in ns[:-1]] + [w["withheld"][m]["5"]]
        ax[0].errorbar(ns, [v["rms"] for v in t], yerr=[v["rms_se"] for v in t], zorder=z, **kw(HIDDEN[m]))
        t = w["withheld"][m]
        ax[1].errorbar([ks.index(k) for k in ks if k in t], [t[k]["rms"] for k in ks if k in t], yerr=[t[k]["rms_se"] for k in ks if k in t], zorder=z, **kw(HIDDEN[m]))
    for m in ("wide", "learned"):
        for K, hollow in (("5", True), ("40", False)):
            t, st = d[K]["faint"]["22-24"][m], dict(HIDDEN[m], label=None)
            if hollow:
                st.update(mfc="white", ls=(0, (1, 1.2)))
            ax[2].errorbar(ns[:-1], [t[str(n)]["rms"] for n in ns[:-1]], yerr=[t[str(n)]["rms_se"] for n in ns[:-1]], **kw(st))
    ax[0].set_title("Withheld stars, five Gaia stars", fontsize=9), ax[1].set_title("Withheld stars, complete stack", fontsize=9), ax[2].set_title("Stars beyond Gaia, $22<r<24$", fontsize=9)
    ax[2].set_ylim(0, 12.6)
    ax[2].legend(handles=[plt.Line2D([], [], color=SOFT, marker="o", ls=(0, (1, 1.2)), mfc="white", ms=4, label="5 Gaia stars"), plt.Line2D([], [], color=SOFT, marker="o", mec="white", ms=4.4, label="40 Gaia stars")], loc="lower left", handlelength=2.2)
    for a, n in ((ax[0], ns), (ax[2], ns[:-1])):
        a.set_xscale("log"), a.set_xticks(n, [str(k) for k in n]), a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()), a.set_xlabel("Epochs in the stack")
    ax[1].set_xticks(range(len(ks)), ks), ax[1].set_xlabel("Gaia stars used")
    for a in ax[:2]:
        a.set_yscale("log"), a.set_ylim(0.3, 12), a.set_yticks([0.3, 0.5, 1, 2, 5, 10], ["0.3", "0.5", "1", "2", "5", "10"]), a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.5), a.set_axisbelow(True)
    ax[0].set_ylabel("rms proper-motion error (mas yr$^{-1}$)")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.01), handlelength=2.4, columnspacing=1.6, title="Stars without a Gaia motion are", title_fontsize=8.2, alignment="left")
    save(fig, "epochs")


HELD = {
    "Gaia stars": dict(color=CRIMSON, marker="^", ls="--", label="the Gaia stars alone"),
    "all stars": dict(color=VIOLET, marker="D", ls="-.", label="all stars, and quasars at rest"),
    "stars and galaxies": dict(color=BLUE, marker="o", ls="-", label="all stars, and galaxies at rest"),
    "galaxies": dict(color=GREEN, marker="s", ls="none", label="galaxies alone"),
}


def fields():
    """Eight deep fields measured in their images: proper motions of withheld stars, by what holds the frame; and how the galaxies of each field move on average."""
    d = result("pixels/pooled")
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.75), gridspec_kw=dict(left=0.06, right=0.995, top=0.78, bottom=0.165, wspace=0.27))
    ks = ["0", "5", "20", "all"]
    for i, (how, st) in enumerate(HELD.items()):
        t = d["table"][how]
        x = [ks.index(k) + 0.05 * (i - 1.5) for k in ks if k in t]
        for a, v, e in ((ax[0], "rms", "rms_se"), (ax[1], "ratio", "ratio_se")):
            a.errorbar(x, [t[k][v] for k in ks if k in t], yerr=[t[k][e] for k in ks if k in t], ms=4.6, mec="white", mew=0.5, lw=1.4, elinewidth=0.8, zorder=3 + i, **st)
    plain_log(ax[0], "y", (0.3, 0.5, 1, 2)), ax[0].set_ylim(0.24, 2.6), ax[0].set_ylabel("rms proper-motion error (mas yr$^{-1}$)")
    ax[1].axhline(1, color=INK, lw=0.7), ax[1].set_ylabel("Error ratio (1 = calibrated)"), ax[1].set_ylim(0.8, None)
    for a in ax[:2]:
        a.set_xticks(range(len(ks)), ks), a.set_xlim(-0.35, 3.35), a.set_xlabel("Gaia stars used"), a.grid(axis="y", color=GRID, lw=0.5), a.set_axisbelow(True)
    a, r = ax[2], d["at_rest"]
    a.axhline(0, color=GRID, lw=0.8, zorder=0), a.axvline(0, color=GRID, lw=0.8, zorder=0)
    a.add_patch(Ellipse((0, 0), 2 * r["extra"], 2 * r["extra"], fc="#eef4fc", ec=BLUE, lw=0.7, zorder=0.5))
    for f, v in r["each"].items():
        (x, y), (ex, ey) = v["mean"], v["error"]
        a.errorbar(x, y, xerr=ex, yerr=ey, fmt="o", color=BLUE, ms=4, mec="white", mew=0.5, elinewidth=0.8), a.annotate(f, (x, y), (3.5, -9) if f in ("E2", "E1") else (3.5, 4), textcoords="offset points", fontsize=7.4)
    lim = 1.06 * max(abs(m) + e for v in r["each"].values() for m, e in zip(v["mean"], v["error"], strict=True))
    a.set_xlim(lim, -lim), a.set_ylim(-lim, lim), a.set_aspect("equal"), a.set_xlabel("$\\mu_{\\alpha*}$ (mas yr$^{-1}$)"), a.set_ylabel("$\\mu_\\delta$ (mas yr$^{-1}$)", labelpad=0)
    a.set_title("Galaxies, if the Gaia stars\nhold the frame", fontsize=8.5)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=2, bbox_to_anchor=(0.045, 1.02), handlelength=2.4, columnspacing=1.6, title="The frame is held by", title_fontsize=8.2, alignment="left")
    save(fig, "fields")


def brown():
    """The proper motions of the sources of Lang et al. (2009) minus those from later DECam images: as they were published, and from the single images of the
    same survey with our registration."""
    d = result("benchmark/motions")["sources"]
    S = [v for v in d.values() if v.get("decam")]
    fig, ax = plt.subplots(1, 1, figsize=(COL, 3.0), gridspec_kw=dict(left=0.16, right=0.985, top=0.985, bottom=0.14))
    ax.axhline(0, color=GRID, lw=0.8, zorder=0), ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    lim = 62
    for hue, mark, name, get, z in ((ORANGE, "D", "Lang et al. (2009)", lambda v: (v["lang"]["motion"], v["lang"]["errors"]), 2), (BLUE, "o", "this work", lambda v: (v["all"]["ours"]["motion"], v["all"]["ours"]["errors"][1:]), 3)):
        x = np.array([np.subtract(get(v)[0], v["decam"]["motion"]) for v in S])
        e = np.array([np.hypot(get(v)[1], v["decam"]["errors"][1:]) for v in S])
        ax.errorbar(*x.T, xerr=e[:, 0], yerr=e[:, 1], fmt=mark, color=hue, ms=4.2, mec="white", mew=0.5, elinewidth=0.7, label=name, zorder=z)
        out = np.abs(x).max(1) > lim
        if out.any():
            print(name, "outside the panel:", x[out].round(0).tolist())
    ax.set_xlim(lim, -lim), ax.set_ylim(-lim, lim), ax.set_aspect("equal")
    ax.set_xlabel("$\\Delta\\mu_{\\alpha*}$ (mas yr$^{-1}$)"), ax.set_ylabel("$\\Delta\\mu_\\delta$ (mas yr$^{-1}$)", labelpad=0)
    ax.legend(loc="upper left", handletextpad=0.2, borderpad=0.1)
    save(fig, "brown")


def zoom():
    """Real images of a faint star that moves and of a quasar that does not, stacked in different ways. All panels have north up and east to the left."""
    d, r = result("zoom/images"), result("zoom/stacks")
    fig, ax = plt.subplots(2, 4, figsize=(FULL, 4.15), gridspec_kw=dict(left=0.03, right=0.945, top=0.95, bottom=0.09, wspace=0.07, hspace=0.42))
    h = d["half"]
    picture = lambda a, v, **kw: a.imshow(np.array(v)[:, ::-1] / 10, origin="lower", extent=[h, -h, -h, h], interpolation="nearest", **kw)
    snr = r["images"]
    (x0, y0), (x1, y1) = d["path"]
    for a, k, title, says in zip(ax[0], ("single", "ours", "moving"), ("One exposure", f"All {r['exposures']} exposures", "The same, following the star"), (r["star"]["single"], snr["start"], snr["snr"]), strict=False):
        picture(a, d["star"][k], cmap="gray_r", vmin=-2, vmax=12)
        a.set_title(title, fontsize=8.5, pad=3)
        a.text(0.04, 0.045, f"signal-to-noise {says:.0f}" if says >= 10 else f"signal-to-noise {says:.1f}", transform=a.transAxes, fontsize=7.6, bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85))
        if k == "ours":
            a.annotate("", (x1, y1 - 2.1), (x0, y0 - 2.1), arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=ORANGE, lw=1.1, shrinkA=0, shrinkB=0))
            a.text((x0 + x1) / 2, y0 - 2.6, f"{int(r['first'])} to {int(r['last'])}", ha="center", va="top", fontsize=7.4, color=INK, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.75))
    a = ax[0, 0]
    a.plot([9.5, 4.5], [9.2, 9.2], color=INK, lw=1.4, solid_capstyle="butt"), a.text(7, 8.5, "5 arcsec", ha="center", va="top", fontsize=7.4, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.75))
    c = d["single"]
    a.plot([c[0] + 1.6, c[0] + 3.2], [c[1], c[1]], color=ORANGE, lw=1.1), a.plot([c[0], c[0]], [c[1] + 1.6, c[1] + 3.2], color=ORANGE, lw=1.1)
    # every trial motion
    a, s = ax[0, 3], d["search"]
    t, z = np.array(s["trial"]), np.array(s["snr"])
    a.contourf(t, t, z, np.arange(0, np.ceil(z.max()) + 1, 1.0), cmap=HUE, antialiased=False)
    c = a.contour(t, t, z, (10, 20, 30), colors="white", linewidths=0.5)
    a.clabel(c, fontsize=6.8, fmt="%d", inline_spacing=2, manual=[(-190, 250), (320, -300), (320, 60)])
    a.plot(0, 0, "+", color=INK, ms=6, mew=1), a.text(-22, -12, "at rest", fontsize=7.4, va="top")
    a.plot(*r["truth"]["motion"], "o", ms=7, mfc="none", mec=ORANGE, mew=1.2), a.text(r["truth"]["motion"][0], r["truth"]["motion"][1] - 62, "Gaia DR4", color="white", fontsize=7.4, ha="center", va="top")
    a.set_xlim(520, -300), a.set_ylim(-430, 390), a.set_aspect("equal")
    a.set_title("Signal-to-noise by trial motion", fontsize=8.5, pad=3), a.set_xlabel("$\\mu_{\\alpha*}$ (mas yr$^{-1}$)", labelpad=1), a.set_ylabel("$\\mu_\\delta$ (mas yr$^{-1}$)", labelpad=0)
    a.yaxis.set_label_position("right"), a.yaxis.tick_right()
    # what is left of a quasar in the difference of late and early years
    for a, k, title in zip(ax[1], ("rest", "affine", "ours"), ("Stars taken to be at rest", "Affine ties", "Our solution"), strict=False):
        picture(a, d["quasar"][k], cmap=CHANGE, vmin=-14, vmax=14)
        a.set_title(title, fontsize=8.5, pad=3)
        q = r["quasar"][k]
        a.text(0.04, 0.045, f"$+{100 * q['up']:.0f}$%" + (f", $-{100 * q['down']:.0f}$%" if q["down"] > 0.02 else "") + " of the peak", transform=a.transAxes, fontsize=7.6, bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85))
    for a in [*ax[0, :3], *ax[1, :3]]:
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True)
    # where the objects are that do not move
    a = ax[1, 3]
    a.axhline(0, color=GRID, lw=0.8, zorder=0), a.axvline(0, color=GRID, lw=0.8, zorder=0)
    for k, hue, mark, name, at in (("rest", YELLOW, "v", "stars at rest", (-20, 205)), ("ours", BLUE, "o", "our solution", (95, -118))):
        v = np.array(d["still"][k])
        a.plot(*v.T, mark, color=hue, ms=3.6, mec="white", mew=0.4)
        a.text(*at, name, fontsize=7.6, color=INK, ha="center", va="top")
    a.set_xlim(235, -235), a.set_ylim(-235, 235), a.set_aspect("equal"), a.set_xticks([200, 0, -200]), a.set_yticks([-200, 0, 200])
    a.set_title("Objects at rest, late minus early", fontsize=8.5, pad=3), a.set_xlabel("Shift to the east (mas)", labelpad=1), a.set_ylabel("Shift to the north (mas)", labelpad=0)
    for b, words in ((ax[0, 0], "A star that moves"), (ax[1, 0], "A quasar, late minus early")):
        b.set_ylabel(words, fontsize=8.5, labelpad=3)
    a.yaxis.set_label_position("right"), a.yaxis.tick_right()
    save(fig, "zoom")


def procedure():
    """How to make a tie, as a flow diagram. The numbers are those of the list in Section 10.1 of Paper I; keep the two in step."""
    high = 4.72
    fig = plt.figure(figsize=(FULL, high))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, FULL), ax.set_ylim(0, high), ax.axis("off")
    placed = []

    def write(x, y, w, h, words, size=7.9, **kw):
        placed.append((ax.text(x + w / 2, y + h / 2, words, ha="center", va="center", fontsize=size, linespacing=1.22, zorder=5, **{"color": INK, **kw}), w, h))

    def step(x, y, w, h, words, number=None, hue=SOFT, fill="white", **kw):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fill, ec=hue if fill == "white" else fill, lw=0.9, zorder=3))
        write(x, y, w, h, words, **kw)
        if number:
            ax.add_patch(plt.Circle((x + 0.02, y + h - 0.02), 0.098, fc=hue, ec="white", lw=0.8, zorder=6))
            ax.text(x + 0.02, y + h - 0.025, str(number), ha="center", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=7)

    def ask(x, y, w, h, words, number=None, hue=SOFT):
        """A question: a box with pointed ends."""
        d = h / 2.6
        ax.add_patch(plt.Polygon([(x, y + h / 2), (x + d, y + h), (x + w - d, y + h), (x + w, y + h / 2), (x + w - d, y), (x + d, y)], closed=True, fc="white", ec=hue, lw=0.9, joinstyle="round", zorder=3))
        write(x + d / 2, y, w - d, h, words, style="italic")
        if number:
            ax.add_patch(plt.Circle((x + d, y + h - 0.01), 0.098, fc=hue, ec="white", lw=0.8, zorder=6))
            ax.text(x + d, y + h - 0.015, str(number), ha="center", va="center", fontsize=7.4, color="white", fontweight="bold", zorder=7)

    def go(*points, head=True, words=None, at=None, **kw):
        ax.plot(*zip(*points, strict=True), color=SOFT, lw=1.0, solid_joinstyle="round", solid_capstyle="butt", zorder=2)
        if head:
            ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=SOFT, lw=1.0, shrinkA=0, shrinkB=0), zorder=2)
        if words:
            ax.text(*at, words, fontsize=7.6, color=INK, style="italic", **{"ha": "left", "va": "center", **kw})

    blue, orange, green = "#1f66b8", "#c2511a", "#0b7d66"  # darker than in the plots, to carry white digits
    top, low = 3.98, 1.86  # of the three panels
    panels = ((0.0, 3.12, "The camera", blue, "#eaf2fc"), (3.24, 1.7, "The atmosphere", orange, "#fdefe8"), (5.06, 1.9, "The objects", green, "#e6f6f2"))
    step(2.0, high - 0.36, 3.1, 0.33, "An image, a reference catalog, and a target")
    bus = 4.17
    go((3.55, high - 0.36), (3.55, bus), head=False), go((1.56, bus), (6.01, bus), head=False)
    for x, w, name, hue, tint in panels:
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, low), w, top - low, boxstyle="round,pad=0,rounding_size=0.08", fc=tint, ec="none", zorder=1))
        ax.text(x + 0.1, top - 0.13, name, fontsize=8.6, fontweight="bold", color=hue, va="center", zorder=5)
        go((x + w / 2, bus), (x + w / 2, top))
    # the camera
    ask(0.42, 3.27, 2.28, 0.4, "Other images from this camera?", hue=blue)
    go((0.8, 3.31), (0.8, 2.98), words="yes", at=(0.86, 3.12)), go((2.32, 3.31), (2.32, 2.98), words="no", at=(2.38, 3.12))
    step(0.1, 1.98, 1.42, 1.0, "Learn from them the\nscatter, the distortion,\nthe plate terms, and the\ncolor terms of the optics\n(ten or more images)", 1, blue)
    step(1.62, 1.98, 1.4, 1.0, "Affine transformation\nonly; noise from the\nscatter of stars of\nsimilar brightness;\nStudent\u2019s $t$", 2, blue)
    # the atmosphere
    step(3.36, 1.98, 1.46, 1.62, "Compute the\ndifferential refraction\nof every star from its\nGaia spectrum or color.\nRemove it, and the\ncolor terms of the\noptics if known", 3, orange)
    # the objects
    step(5.18, 1.98, 1.66, 1.62, "", 4, green)
    rows = (("Gaia motion", "keep it"), ("Quasar", "at rest"), ("Galaxy, or poor\nGaia solution", "do not\nuse"), ("Any other star", "draw from\npopulation"))
    for y, (kind, prior) in zip((3.44, 3.18, 2.8, 2.32), rows, strict=True):
        ax.text(5.27, y, kind, fontsize=7.5, va="center", linespacing=1.15, color=INK, zorder=5), ax.text(6.79, y, prior, fontsize=7.5, va="center", ha="right", linespacing=1.15, color=green, zorder=5)
    for y in (3.31, 3.03, 2.57):
        ax.plot([5.27, 6.76], [y, y], color=GRID, lw=0.6, zorder=4)
    # one fit
    join = 1.69
    for x, w, *_ in panels[1:]:
        go((x + w / 2, low), (x + w / 2, join), head=False)
    go((0.81, 1.98), (0.81, join), head=False), go((2.32, 1.98), (2.32, join), head=False)
    go((0.81, join), (6.01, join), head=False), go((3.55, join), (3.55, 1.52))
    step(1.8, 1.17, 3.5, 0.35, "Marginalize over the plate terms, the distortion, and the motions", 5)
    go((3.55, 1.17), (3.55, 1.02))
    ask(1.35, 0.6, 4.4, 0.42, "Predict each reference star from the others. Do the errors\nagree with the predicted uncertainties?", 6)
    go((3.55, 0.6), (3.55, 0.42), words="yes", at=(3.61, 0.525))
    step(1.55, 0.03, 4.0, 0.39, "Quote the predicted uncertainty at the position of the target,\nnot the scatter of the reference stars", 7, "#12417a", fill="#12417a", color="white")
    back = FULL - 0.035
    go((5.75, 0.81), (back, 0.81), (back, bus), (6.01, bus), words="no: exclude spurious\nstars or revise the priors", at=(5.86, 1.06), linespacing=1.15)
    fig.canvas.draw()
    for t, w, h in placed:  # no words outside their box
        b = t.get_window_extent().transformed(ax.transData.inverted())
        assert not t.get_text() or (b.width < w - 0.05 and b.height < h - 0.02), (t.get_text(), b.width, w, b.height, h)
    save(fig, "procedure")


ALL = (distortion, fewstar, air, objects, dwarf, posterior, procedure, sims, color, tracks, blind, brightness, dense, epochs, fields, zoom, brown, rubin, five, dwarfs, corner, corners)

if __name__ == "__main__":
    for f in ALL:
        if f.__name__ in sys.argv[1:] or not sys.argv[1:]:
            f()
