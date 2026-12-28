"""The paper's figures, from the result files the experiments write.

  python experiments/figures.py [name ...]     sims stripe82 epoch dr4 dense
Writes PDFs to the manuscript's figures folder (PYBAST_FIGURES, default ~/MyPapers/astrometry-paper/figs).
"""

import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("PYBAST_FIGURES", Path.home() / "MyPapers" / "astrometry-paper" / "figs"))
INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
COL, FULL = 3.38, 7.1  # AASTeX column and page widths, inches

# one colour and one marker per method, the same in every figure
STYLE = {
    "joint + plate prior": dict(color="#257de0", marker="o", ls="-", label="joint, learned plate prior"),
    "joint": dict(color="#00b894", marker="s", ls="-", label="joint, no plate prior"),
    "no distortion": dict(color="#6a4ce2", marker="^", ls="--", label="affine + scatter"),
    "frozen": dict(color="#f47230", marker="D", ls="-.", label="fit, freeze, then GP"),
    "fit_then_gp": dict(color="#f47230", marker="D", ls="-.", label="fit, freeze, then GP"),
    "local_linear": dict(color="#f2a600", marker="v", ls=":", label="locally weighted, rescaled"),
}
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9, "axes.edgecolor": SOFT, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "legend.frameon": False, "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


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
        ax.errorbar(n * (1 + jitter * (i - len(methods) / 2)), v, yerr=e, color=s["color"], marker=s["marker"], ls=s["ls"], lw=1.4, ms=4.2, mec="white", mew=0.5, elinewidth=0.8, capsize=0, label=s["label"], zorder=3 + (m == "joint + plate prior"))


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
    M = ["frozen", "no distortion", "joint", "joint + plate prior"]
    for j, (w, title) in enumerate(worlds):
        t = json.load(open(DATA / "simulations" / f"{w}.json"))["table"]
        lines(ax[0, j], t, M, "ratio", "ratio_se")
        lines(ax[1, j], t, M, "rms", "rms_se")
        honest(ax[0, j], 15)
        ax[0, j].set_title(title, fontsize=9)
        ax[1, j].set_yscale("log")
        ax[1, j].set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"])
        ax[1, j].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        for i in (0, 1):
            number_axis(ax[i, j], [3, 5, 10, 20, 50, 100, 300])
        ax[0, j].set_xlabel("")
    ax[0, 0].set_ylabel("Error ratio\n(1 = honest)")
    ax[1, 0].set_ylabel("rms error per axis (mas)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.045))
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "sims")


def stripe82():
    t = json.load(open(DATA / "stripe82" / "score.json"))
    M = [m for m in ("local_linear", "fit_then_gp", "no distortion", "joint", "joint + plate prior") if m in t]
    fig, ax = plt.subplots(2, 1, figsize=(COL, 4.8), sharex=True)
    lines(ax[0], t, M, "ratio", "ratio_se")
    lines(ax[1], t, M, "rms", "rms_se")
    honest(ax[0], 3.6)
    ax[1].set_yscale("log")
    ax[1].set_yticks([10, 15, 20, 30, 50, 80], ["10", "15", "20", "30", "50", "80"])
    ax[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for a in ax:
        number_axis(a, [3, 4, 5, 6, 8, 12, 20, 40])
    ax[0].set_xlabel("")
    ax[0].set_ylabel("Error ratio (1 = honest)")
    ax[1].set_ylabel("rms error of bright stars (mas)")
    ax[0].legend(loc="upper right")
    fig.tight_layout(h_pad=0.6)
    save(fig, "stripe82")


def dr4():
    from scipy.stats import norm

    d4 = pd.read_parquet(DATA / "stripe82" / "dr4.parquet").set_index("source_id")
    d3 = pd.read_parquet(DATA / "stripe82" / "reference.parquet").set_index("source_id")
    p = pd.read_parquet(DATA / "stripe82" / "predictions.parquet")
    p = p[(p.method == "joint + plate prior") & p.source_id.isin(d4.index[(d4.ruwe < 1.4) & d4.pmra_error.notna()])]
    a, b = d4.loc[p.source_id], d3.loc[p.source_id]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.7))
    x = np.linspace(-4.5, 4.5, 200)
    for src, c, lab in (("both", "#257de0", "SDSS + DR3"), ("sdss", "#f47230", "SDSS alone")):
        z = np.concatenate([((b[q].to_numpy() + p[f"{src}_{q}"].to_numpy() - a[q].to_numpy()) / np.hypot(p[f"{src}_{q}_err"], a[q + "_error"].to_numpy())) for q in ("pmra", "pmdec")])
        ax[0].hist(z, np.arange(-4.5, 4.51, 0.25), density=True, histtype="step", color=c, lw=1.4, label=lab)
    ax[0].plot(x, norm.pdf(x), color=INK, lw=0.8, label="honest errors")
    ax[0].set_xlabel("(prediction − DR4) / predicted error")
    ax[0].set_ylabel("Density")
    ax[0].legend(loc="upper right")
    G = p.G.to_numpy()
    e = np.arange(15, 21.1, 0.5)
    mid = 0.5 * (e[1:] + e[:-1])
    md = lambda v: [np.nanmedian(v[(G >= lo) & (G < hi)]) if ((G >= lo) & (G < hi)).sum() > 15 else np.nan for lo, hi in zip(e[:-1], e[1:], strict=True)]
    for v, c, mk, ls, lab in ((p.sdss_pmra_err.to_numpy(), "#f47230", "D", "-.", "SDSS alone"), (b.pmra_error.to_numpy(), SOFT, "s", "--", "Gaia DR3"), (p.both_pmra_err.to_numpy(), "#257de0", "o", "-", "SDSS + DR3"), (a.pmra_error.to_numpy(), "#00b894", "^", ":", "Gaia DR4")):
        ax[1].plot(mid, md(v), color=c, marker=mk, ls=ls, lw=1.4, ms=4.2, mec="white", mew=0.5, label=lab)
    ax[1].set_yscale("log")
    ax[1].set_xlabel("$G$ (mag)")
    ax[1].set_ylabel("Proper-motion error (mas yr$^{-1}$)")
    ax[1].grid(axis="y", color=GRID, lw=0.5)
    ax[1].legend(loc="upper left", ncol=2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "dr4")


def epoch():
    """One exposure tied with six stars: the offset field, its error ellipses, and where held-out stars really were."""
    from matplotlib.patches import Ellipse

    from pybast import Tie

    H = pickle.load(open(DATA / "stripe82" / "hyper.pkl", "rb"))
    F = [f for f in pickle.load(open(DATA / "stripe82" / "frames.pkl", "rb"))["frames"] if f["role"] == "test" and len(f["star"]) > 60]
    f = F[len(F) // 3]
    rng = np.random.default_rng(4)
    k = rng.permutation(len(f["star"]))
    a, b = k[:6], k[6:]
    b = b[np.sqrt(f["S"][b, 0, 0]) < 0.012]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 3.4), sharex=True, sharey=True)
    for x, m, t in ((ax[0], "joint", "No plate prior"), (ax[1], "joint + plate prior", "Learned plate prior")):
        T = Tie(f["p"][a], f["u"][a], f["S"][a], H[m], center=f["center"], extra=f["extra"][a])
        base = np.average(f["u"][a], axis=0, weights=1 / f["S"][a, 0, 0])
        mu, C = T.predict(f["p"][b], f["S"][b], extra=f["extra"][b])
        zoom = 700.0
        for q, p in zip(a, f["p"][a], strict=True):
            x.plot(*p, marker="*", color=INK, ms=8, mec="white", mew=0.5, zorder=5)
        for i, q in enumerate(b):
            o = f["p"][q]
            w, v = np.linalg.eigh(C[i])
            x.add_patch(Ellipse(o + zoom * (mu[i] - base), *(2 * zoom * np.sqrt(w)), angle=np.degrees(np.arctan2(v[1, 0], v[0, 0])), fc="#257de0", ec="#257de0", alpha=0.18, lw=0.8))
            x.plot(*(o + zoom * (f["u"][q] - base)), ".", color="#f47230", ms=4)
            x.plot(*np.c_[o, o + zoom * (mu[i] - base)], color="#257de0", lw=0.7)
        x.set_title(t, fontsize=9)
        x.set_aspect("equal")
        x.set_xlabel(r"$\xi$ (arcsec)")
    ax[0].set_ylabel(r"$\eta$ (arcsec)")
    fig.tight_layout()
    save(fig, "epoch")


def dense():
    f = sorted((DATA / "simulations").glob("rubin_*.json"), key=lambda p: int(p.stem.split("_")[1]))[-1]
    d = json.load(open(f))
    fig, ax = plt.subplots(1, 2, figsize=(COL * 1.35, 2.4))
    S = {"plain": ("#6a4ce2", "affine + scatter"), "tied": ("#00b894", "tied, one star at a time"), "joint": ("#257de0", "joint solution")}
    x = np.arange(len(d["table"]))
    for i, (m, (c, lab)) in enumerate(S.items()):
        ax[0].bar(x + 0.27 * (i - 1), [r[m]["ratio"] for r in d["table"].values()], 0.25, color=c, label=lab)
        ax[1].bar(x + 0.27 * (i - 1), [r[m]["pm"] for r in d["table"].values()], 0.25, color=c)
    ax[0].axhline(1, color=INK, lw=0.7)
    ax[0].set_ylabel("Error ratio (1 = honest)")
    ax[1].set_ylabel("rms proper-motion error (mas yr$^{-1}$)")
    for a in ax:
        a.set_xticks(x, [k.replace("-", "–") for k in d["table"]])
        a.set_xlabel("$r$ (mag)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "dense_sim")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
