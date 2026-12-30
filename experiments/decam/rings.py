"""The rings of the two detectors: a displacement of every star along the radius of concentric rings, the same in each exposure.

Slow changes of the doping while a silicon crystal grows leave circular bands in the wafers that CCDs are cut from. Their electric fields push the charge
sideways, by a few mas in DECam, inward or outward depending on the distance from the middle of the wafer (Plazas et al. 2014; Bernstein et al. 2017). A
polynomial cannot follow them. As long as a field returns to the same pixels they only displace each star by a constant, but when the pointing drifts over
the years they look like proper motion, and small dithers turn them into noise that the exposures of one place have in common.

Every star that dithers over the pattern says something about it, and both fields of fields.py fall on the same two CCDs. The displacement is a radial
function times a strength in each band (red light reaches deeper and is pushed less), both learned with a free place for every star, along with the center.
A field gets the rings from the known Gaia stars of its own images and all Gaia stars of the other field; its withheld stars have no part in it.

  FIELD=<each> python experiments/decam/run.py first     the residuals of the Gaia stars before the rings are known
  python experiments/decam/rings.py                      data/rings.npz, and results/decam/rings.json: what they are, and how well they predict the other field
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import coo_matrix

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / x) for x in ("dense", "")]
import record
from noise import learn_noise

DATA = record.ROOT / "data"
OUT, FOLDERS = DATA / "rings.npz", {"E1": "decam4", "short": "short"}
CCDS, BANDS = (28, 35), ("g", "r", "i", "z")
STEP, FAR = 12.0, 9000.0  # pixels: distance between the values of the radial function, and its reach
SIZE, CHANGE = 8.0, 10.0  # mas: prior on a value, and on its difference from the next one
CLIP, FLOOR = 4.0, 10.0  # detections this many predicted errors away are left out; mas added to the predicted error for that purpose
START = {28: (-1000.0, 3100.0), 35: (3100.0, 1000.0)}  # from a coarse search over centers
NODES = STEP * np.arange(int(FAR / STEP) + 2)


def shift(xy, ccd, band, rings):
    """How far the rings displace a star at pixel xy (N, 2), in mas along x and y."""
    d = np.asarray(xy, float) - rings["centers"][CCDS.index(ccd)]
    r = np.hypot(*d.T)
    return (rings["strength"][BANDS.index(band)] * np.interp(r, NODES, rings["radial"][CCDS.index(ccd)]) / r)[:, None] * d


def load(field):
    """The rings to use in a field. The other deep fields, which fall on the same detectors, have no part in them and take those of E1."""
    z = np.load(OUT)
    field = field if field in FOLDERS else "E1"
    return {k: z[f"{field}_{k}"] for k in ("centers", "radial", "strength")}


def prior():
    D = np.diff(np.eye(len(NODES)), axis=0)
    return np.eye(len(NODES)) / SIZE**2 + D.T @ D / CHANGE**2


def information(t, center, strength):
    """What the residuals of one CCD say about the radial function, with a free place for every star."""
    X, w = t[["x", "y"]].to_numpy() - center, 1 / t["var"].to_numpy()
    r, s = np.hypot(*X.T), np.unique(t.star, return_inverse=True)[1]
    j, i, n, m = (r / STEP).astype(int), np.arange(len(t)), len(t), len(NODES)
    a, L, h, k = r / STEP - j, np.zeros((m, m)), np.zeros(m), strength[t.band.map(BANDS.index).to_numpy()]
    S = coo_matrix((w, (s, i)), shape=(s.max() + 1, n)).tocsr()
    total = np.asarray(S.sum(1)).ravel()
    for axis in (0, 1):
        c = k * X[:, axis] / r
        B = coo_matrix((np.r_[c * (1 - a), c * a], (np.r_[i, i], np.r_[j, j + 1])), shape=(n, m)).tocsr()
        y, SB = t[("u", "v")[axis]].to_numpy(), (S @ B).toarray()
        L += (B.T @ B.multiply(w[:, None])).toarray() - SB.T @ (SB / total[:, None])
        h += B.T @ (w * y) - SB.T @ ((S @ y) / total)
    return L, h


def fit(T, rounds=3):
    """Centers, radial functions and the strength in each band; the mean strength over bands is one."""
    K, strength, centers, f = prior(), np.ones(len(BANDS)), {}, {}
    for _ in range(rounds):
        for c in CCDS:
            t = T[T.ccd == c]

            def lost(p, t=t):
                L, h = information(t, p, strength)
                return -h @ np.linalg.solve(L + K, h)

            x = centers.get(c, np.array(START[c]))
            centers[c] = minimize(lost, x, method="Nelder-Mead", options=dict(xatol=3, fatol=2, initial_simplex=[x, x + [80, 0], x + [0, 80]])).x
            L, h = information(t, centers[c], strength)
            f[c] = np.linalg.solve(L + K, h)
        top, bottom = np.zeros(len(BANDS)), np.zeros(len(BANDS))
        for c in CCDS:
            for i, b in enumerate(BANDS):
                L, h = information(T[(T.ccd == c) & (T.band == b)], centers[c], np.ones(len(BANDS)))
                top[i], bottom[i] = top[i] + h @ f[c], bottom[i] + f[c] @ L @ f[c]
        strength = top / bottom
        strength, f = strength / strength.mean(), {c: v * strength.mean() for c, v in f.items()}
    return dict(centers=np.array([centers[c] for c in CCDS]), radial=np.array([f[c] for c in CCDS]), strength=strength), bottom**-0.5


def gain(T, rings):
    """By how much these rings lower chi2 for these residuals, which had no part in them."""
    out = 0.0
    for i, c in enumerate(CCDS):
        L, h = information(T[T.ccd == c], rings["centers"][i], rings["strength"])
        out += 2 * h @ rings["radial"][i] - rings["radial"][i] @ L @ rings["radial"][i]
    return out


def shared_noise(field):
    """What the exposures of a block and of a season have in common for a known star while the rings are still in its positions; see dense/noise.py."""
    T = pd.read_parquet(DATA / FOLDERS[field] / "residuals.parquet")
    return vars(learn_noise({s: (g[["ra", "dec"]].to_numpy(), *(g[c].to_numpy() for c in ("var", "block", "season", "mjd"))) for s, g in T[~T["all"]].groupby("star")})[0])


def residuals(field):
    """Residuals of the Gaia stars (see ``first`` in run.py), as displacements on the detector: x runs along -Dec, y along +RA."""
    T = pd.read_parquet(DATA / FOLDERS[field] / "residuals.parquet")
    T = T[np.hypot(T.ra, T.dec) < CLIP * np.sqrt(2 * (T["var"] + FLOOR**2))]
    return T.assign(u=-T.dec, v=T.ra, star=field + T.star.astype(str))


def main():
    R, keep, out = {f: residuals(f) for f in FOLDERS}, {}, {}
    for field, other in (("E1", "short"), ("short", "E1")):
        own, all_other = R[field][~R[field]["all"]], R[other][R[other]["all"]]
        rings, se = fit(pd.concat([own, all_other]))
        alone, _ = fit(all_other)
        best, _ = fit(own)
        seen = np.array([np.diag(information(pd.concat([own, all_other]).query("ccd == @c"), rings["centers"][i], rings["strength"])[0]) > 1 for i, c in enumerate(CCDS)])
        out[field] = dict(predicted=gain(own, alone), own=gain(own, best), detections=len(own) + len(all_other), stars=int(own.star.nunique() + all_other.star.nunique()), rms=np.sqrt(np.mean(rings["radial"][seen] ** 2)), largest=np.abs(rings["radial"][seen]).max(),
                          strength=dict(zip(BANDS, rings["strength"], strict=True)), strength_se=dict(zip(BANDS, se, strict=True)), centers=rings["centers"], noise=shared_noise(field))
        keep |= {f"{field}_{k}": v for k, v in rings.items()}
        v = out[field]
        print(f"{field}: rings of {v['rms']:.1f} mas (rms), at most {v['largest']:.0f}; centers {rings['centers'].round(0).tolist()}; strength in g, r, i, z {rings['strength'].round(2)} ± {se.round(2)}; those of the other field alone lower chi2 by {v['predicted']:.0f}, those learned here by {v['own']:.0f}")
    np.savez(OUT, **keep)
    record.save("decam/rings", out, [DATA / f / "residuals.parquet" for f in FOLDERS.values()], dict(step=STEP, size=SIZE, change=CHANGE, clip=CLIP))


if __name__ == "__main__":
    main()
