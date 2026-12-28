"""The paper's figures, from the result files the experiments write.

  python experiments/figures.py [name ...]     sims fewstar dr4 dense map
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
sys.path[:0] = [str(ROOT / "experiments" / d) for d in (".", "baselines", "dense")]
OUT = Path(os.environ.get("PYBAST_FIGURES", Path.home() / "MyPapers" / "astrometry-paper" / "figs"))
INK, SOFT, GRID = "#191919", "#666666", "#e3e3e3"
COL, FULL = 3.38, 7.1  # AASTeX column and page widths, inches

# one colour and one marker per method, the same in every figure
STYLE = {
    "joint + plate prior": dict(color="#257de0", marker="o", ls="-", label="joint, learned plate prior"),
    "joint": dict(color="#00b894", marker="s", ls="-", label="joint, no plate prior"),
    "no distortion": dict(color="#6a4ce2", marker="^", ls="--", label="affine + scatter"),
    "fit_then_gp": dict(color="#f47230", marker="D", ls="-.", label="affine fitted first, then GP"),
    "fit_then_gp tuned": dict(color="#f47230", marker="D", ls=(0, (1, 1.2)), mfc="white", label="same, tuned at each $N$"),
    "no distortion + plate prior": dict(color="#6a4ce2", marker="^", ls=(0, (1, 1.2)), mfc="white", label="affine + scatter, plate prior"),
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
        t = json.load(open(DATA / "simulations" / f"{w}.json"))["table"]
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
    ax[0, 0].set_ylabel("Error ratio\n(1 = honest)")
    ax[1, 0].set_ylabel("rms error per axis (mas)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.045), columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "sims")


def tables():
    """The few-star results: SDSS with its two halves of the sky pooled, and DECam."""
    from fewstar import pool

    read = lambda p: json.load(open(DATA / p))
    return pool([read("stripe82/score.json"), read("stripe82/score_b.json")]), read("decam/score.json")


def fewstar():
    fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.6), sharex=True, sharey="row")
    M = ["local_linear", "fit_then_gp", "fit_then_gp tuned", "no distortion", "no distortion + plate prior", "joint", "joint + plate prior"]
    for j, (t, title) in enumerate(zip(tables(), ("SDSS Stripe 82 (drift scan, 54 s)", "DECam (60–300 s)"), strict=True)):
        lines(ax[0, j], t, M, "ratio", "ratio_se")
        lines(ax[1, j], t, M, "rms", "rms_se")
        honest(ax[0, j], 4.5)
        ax[1, j].set_yscale("log")
        ax[1, j].set_yticks([10, 15, 20, 30, 50, 80], ["10", "15", "20", "30", "50", "80"])
        ax[1, j].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax[0, j].set_title(title, fontsize=9)
        for i in (0, 1):
            number_axis(ax[i, j], [3, 4, 5, 6, 8, 12, 20, 40])
        ax[0, j].set_xlabel("")
    ax[0, 0].set_ylabel("Error ratio (1 = honest)")
    ax[1, 0].set_ylabel("rms error of bright stars (mas)")
    ax[0, 1].legend(loc="upper right")
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, "fewstar")


def dr4():
    """The second, blind half of Stripe 82 against Gaia DR4."""
    from scipy.stats import norm

    d4 = pd.read_parquet(DATA / "stripe82" / "dr4_b.parquet").drop_duplicates("source_id").set_index("source_id")
    d3 = pd.read_parquet(DATA / "stripe82" / "reference.parquet").set_index("source_id")
    p = pd.read_parquet(DATA / "stripe82" / "predictions_b.parquet")
    p = p[(p.method == "joint + plate prior") & p.source_id.isin(d4.index[(d4.ruwe < 1.4) & d4.pmra_error.notna()])]
    a, b = d4.loc[p.source_id], d3.loc[p.source_id]
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.7))
    x = np.linspace(-5, 5, 300)
    for src, c, ls, lab in (("naive", "#6a4ce2", (0, (2, 1)), "SDSS + DR3, offset ignored"), ("sdss", "#f47230", "-", "SDSS alone"), ("both", "#257de0", "-", "SDSS + DR3")):
        z = np.concatenate([((b[q].to_numpy() + p[f"{src}_{q}"].to_numpy() - a[q].to_numpy()) / np.hypot(p[f"{src}_{q}_err"], a[q + "_error"].to_numpy())) for q in ("pmra", "pmdec")])
        ax[0].hist(z, np.arange(-5, 5.01, 0.25), density=True, histtype="step", color=c, lw=1.4, ls=ls, label=lab)
    ax[0].plot(x, norm.pdf(x), color=INK, lw=0.9, label="honest errors")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-4, 2.5)
    ax[0].set_xlim(-5, 5)
    ax[0].set_xlabel("(predicted motion $-$ DR4) / predicted error")
    ax[0].set_ylabel("Density")
    ax[0].legend(loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.8)
    G = p.G.to_numpy()
    e = np.arange(15, 21.1, 0.5)
    mid = 0.5 * (e[1:] + e[:-1])
    md = lambda v: [np.nanmedian(v[(G >= lo) & (G < hi)]) if ((G >= lo) & (G < hi)).sum() > 15 else np.nan for lo, hi in zip(e[:-1], e[1:], strict=True)]
    for v, c, mk, ls, lab in ((p.sdss_pmra_err.to_numpy(), "#f47230", "D", "-.", "SDSS alone"), (b.pmra_error.to_numpy(), SOFT, "s", "--", "Gaia DR3"), (p.both_pmra_err.to_numpy(), "#257de0", "o", "-", "SDSS + DR3"), (a.pmra_error.to_numpy(), "#00b894", "^", ":", "Gaia DR4")):
        ax[1].plot(mid, md(v), color=c, marker=mk, ls=ls, lw=1.4, ms=4.2, mec="white", mew=0.5, label=lab)
    ax[1].set_yscale("log")
    ax[1].set_yticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], ["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax[1].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[1].set_xlabel("$G$ (mag)")
    ax[1].set_ylabel("Proper-motion error (mas yr$^{-1}$)")
    ax[1].grid(axis="y", color=GRID, lw=0.5)
    ax[1].legend(loc="lower right")
    fig.tight_layout(w_pad=1.5)
    save(fig, "dr4")


def map():
    """What the two recipes claim about one real exposure tied with five stars: the predicted error across the frame."""
    import methods as M
    from matplotlib.colors import LinearSegmentedColormap

    from pybast import Tie

    H, R = (pickle.load(open(DATA / "stripe82" / f, "rb")) for f in ("hyper.pkl", "rivals.pkl"))
    F = [f for f in pickle.load(open(DATA / "stripe82" / "frames.pkl", "rb"))["frames"] if f["role"] == "test" and len(f["star"]) > 80]
    f = F[len(F) // 3]
    k = np.random.default_rng(12).permutation(len(f["star"]))
    a, b = k[:5], k[5:]
    b = b[np.sqrt(f["S"][b, 0, 0]) < 0.012]
    g = [np.linspace(f["p"][:, i].min() - 5, f["p"][:, i].max() + 5, 60) for i in (0, 1)]
    q = np.stack(np.meshgrid(*g), -1).reshape(-1, 2)
    zero = np.zeros((len(q), 2, 2))
    q2 = R["err_scale"] ** 2
    train = dict(xy=f["p"][a], u=f["u"][a], S=q2 * f["S"][a], mag=f["G"][a])
    ours = lambda h, x, S, z: Tie(f["p"][a], f["u"][a], f["S"][a], h, center=f["center"], extra=f["extra"][a]).predict(x, S, extra=z)
    show = [("Affine fitted first, then GP", lambda x, S, z: M.predict_star(M.fit_then_gp, train, x, q2 * S, R["fit_then_gp"], np.full(len(x), 17.0))),
            ("Joint, no plate prior", lambda x, S, z: ours(H["joint"], x, S, z)), ("Joint, learned plate prior", lambda x, S, z: ours(H["joint + plate prior"], x, S, z))]
    cmap = LinearSegmentedColormap.from_list("one hue", ["#f2f7fe", "#9cc4f4", "#257de0", "#12417a", "#08203d"])
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.75), sharex=True, sharey=True, layout="constrained")
    for x, (title, predict) in zip(ax, show, strict=True):
        s = 1e3 * np.sqrt(np.einsum("nii->n", predict(q, zero, np.zeros((len(q), f["extra"].shape[1])))[1]) / 2)
        im = x.pcolormesh(*g, s.reshape(60, 60), cmap=cmap, norm=matplotlib.colors.LogNorm(8, 200), rasterized=True)
        mu, C = predict(f["p"][b], f["S"][b], f["extra"][b])
        z = np.sqrt((np.linalg.solve(np.linalg.cholesky(C), (f["u"][b] - mu)[..., None])[..., 0] ** 2).sum(1) / 2)
        x.scatter(*f["p"][b][z <= 2].T, s=9, fc="none", ec="#191919", lw=0.6)
        x.scatter(*f["p"][b][z > 2].T, s=16, marker="X", fc="#f47230", ec="white", lw=0.4, zorder=5)
        x.plot(*f["p"][a].T, marker="*", ls="", color="white", ms=9, mec=INK, mew=0.7, zorder=6)
        x.set_title(f"{title}\nerror ratio {np.sqrt(np.mean(z**2)):.1f}", fontsize=8.5)
        x.set_aspect("equal")
        x.set_xlabel(r"$\xi$ (arcsec)")
        print(f"{title}: median predicted error {np.median(s):.0f} mas, error ratio {np.sqrt(np.mean(z**2)):.2f}, beyond 2 sigma {(z > 2).sum()} of {len(z)}")
    ax[0].set_ylabel(r"$\eta$ (arcsec)")
    cb = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.9, ticks=[10, 20, 50, 100, 200])
    cb.ax.set_yticklabels(["10", "20", "50", "100", "200"])
    cb.set_label("Predicted error per axis (mas)")
    save(fig, "map")


def dense():
    """Left: DECam, one exposure at full density. Middle and right: motions of faint stars in a simulated Rubin-like stack."""
    S = {"plain": ("#6a4ce2", "^", "--", "affine + scatter"), "tied": ("#00b894", "s", "-", "distortion from Gaia stars only"), "sequential": ("#f47230", "D", "-.", "polynomials first, then GP"), "repeated": ("#f47230", "D", (0, (1, 1.2)), "same, repeated five times"),
         "joint": ("#257de0", "o", "-", "joint solution")}
    kw = lambda m: dict(color=S[m][0], marker=S[m][1], ls=S[m][2], lw=1.1 if m == "repeated" else 1.4, ms=3.6 if m == "repeated" else 4.4, mfc="white" if m == "repeated" else S[m][0], mec=S[m][0] if m == "repeated" else "white", mew=0.8 if m == "repeated" else 0.5)
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.45))
    d = json.load(open(DATA / "decam" / "single.json"))
    bins = ("15-18", "18-19", "19-20", "20-21.5")
    x = np.arange(len(bins))
    S["plain all"] = ("#6a4ce2", "^", (0, (1, 1.2)), "affine + scatter, all stars")
    kw_all = lambda m: dict(kw("plain"), mfc="white", mec=S["plain"][0], ls=S["plain all"][2], mew=0.8, ms=3.6) if m == "plain all" else kw(m)
    for j, m in enumerate(("tied", "plain all", "joint")):
        v = [d[f"own track {b}"][m] for b in bins]
        ax[0].errorbar(x + 0.06 * (j - 1), [q["relative"] for q in v], yerr=[q["relative_se"] for q in v], elinewidth=0.8, label=S[m][3] if m == "plain all" else None, **kw_all(m))
    ax[0].set_xticks(x, [b.replace("-", "–") for b in bins])
    ax[0].axhline(1, color=S["plain"][0], ls=S["plain"][2], lw=1.4)
    ax[0].set_ylim(0.75, 1.05)
    ax[0].set_xlabel("$G$ (mag)")
    ax[0].set_ylabel("rms error relative to affine tie")
    ax[0].set_title("DECam", fontsize=9)
    from simulate_rubin import pooled

    t = pooled()["table"]
    x = np.arange(len(t))
    for m in ("plain", "tied", "sequential", "repeated", "joint"):
        ax[1].errorbar(x, [r[m]["pm"] for r in t.values()], yerr=[r[m]["pm_se"] for r in t.values()], elinewidth=0.8, label=S[m][3], **kw(m))
        ax[2].errorbar(x, [r[m]["ratio_all"] for r in t.values()], yerr=[r[m]["ratio_all_se"] for r in t.values()], elinewidth=0.8, **kw(m))
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("rms proper-motion error (mas yr$^{-1}$)")
    ax[2].axhline(1, color=INK, lw=0.7)
    ax[2].set_ylim(0.8, 3)
    ax[2].set_ylabel("Error ratio (1 = honest)")
    for a in ax[1:]:
        a.set_xticks(x, [k.replace("-", "–") for k in t])
        a.set_xlabel("$r$ (mag)")
        a.set_title("Simulated Rubin-like stack", fontsize=9)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.5)
        a.set_axisbelow(True)
    h, lab = (a + b for a, b in zip(ax[1].get_legend_handles_labels(), ax[0].get_legend_handles_labels(), strict=True))
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15), columnspacing=1.4, handlelength=2.4)
    fig.tight_layout(w_pad=1.2)
    save(fig, "dense")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        globals()[n]()
