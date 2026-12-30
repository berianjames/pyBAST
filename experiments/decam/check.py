#!/usr/bin/env python
"""Is the DECam set fit for the joint solution? Prints the numbers quoted in README.md.

Run it after fetch.py and isolate.py. It reads only what they wrote to the folder of the field, and adds
    facts.json          what the data set is, for the paper: counts, dates, ranges, cuts
    check.json          every number printed here
    check_fits.parquet  the affine and cubic rms of each CCD exposure

Units are mas on a tangent plane at the patch centre unless stated otherwise. `rms` values
are per coordinate and corrected for the number of fitted terms.
"""
import json
import os
import sys
from multiprocessing import Pool

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np
import pandas as pd
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from fetch import BANDS, BOX, CENTER, D2R, EXPTIME, FIELD, LON, NX, NY, OUT, at_epoch, plane, tan_zenith
from isolate import reasons

PIX = 263.7  # mas per pixel
MAIN = (28, 35)  # the two CCDs that cover the patch in every E1 pointing
BRIGHT = (15.52, 19.02)  # Gaia G: 15.5 to 19 on the scale of DR3, which is 0.02 mag brighter than DR4's
PIVOT = 1.5  # g-i of a typical star
SPLITS = 5  # random halves of the stars, for the list of stars that scatter too much
RESULT = {}


def show(name, value):
    RESULT[name] = value
    print(f"\n== {name}\n{json.dumps(value, indent=1) if isinstance(value, dict) else value}")


def rsd(z):
    z = np.asarray(z)
    return 1.4826 * np.median(np.abs(z - np.median(z)))


def load():
    d, x, g = (pd.read_parquet(OUT / f"{n}.parquet") for n in ("detections", "exposures", "reference"))
    x["year"] = np.floor((x.mjd - 51544.5) / 365.25 + 2000).astype(int)
    x["night"] = np.floor(x.mjd + LON / 360 - 0.5).astype(int)  # changes at local noon
    # DR4 has no RUWE for sources without its ordinary solution (astrometric_params = 95), and no motion for some bright stars
    g["tie"] = g.pmra_error.notna() & (g.ruwe < 1.4)
    return d, x, g


def powers(x, y, degree):
    """Polynomial terms in pixel position scaled to about -1..1; constant first, then x and y."""
    u, v = (np.asarray(x) - 1023) / 1023, (np.asarray(y) - 2047) / 2047
    return np.column_stack([u**i * v**(n - i) for n in range(degree + 1) for i in range(n, -1, -1)])


def clipped_fit(A, a, nsig=4.0, floor=5.0):
    """Unweighted least squares with outlier rejection. Returns residuals, kept rows, rms."""
    keep = np.ones(len(a), bool)
    for _ in range(8):
        c = np.linalg.lstsq(A[keep], a[keep], rcond=None)[0]
        r = a - A @ c
        s = np.maximum(1.4826 * np.median(np.abs(r[keep]), axis=0), floor)
        new = (np.abs(r) < nsig * s).all(axis=1)
        if (new == keep).all() or new.sum() < A.shape[1] + 8:
            break
        keep = new
    rms = np.sqrt((r[keep] ** 2).sum(axis=0) / (keep.sum() - A.shape[1]))
    return c, r, keep, rms


# ---------------------------------------------------------------- 1, 2: coverage

def both_main(x):
    """One row per exposure that has both main CCDs: the telescope pointed at the field's centre."""
    k = x[x.ccd.isin(MAIN)]
    return k[k.groupby("parent").parent.transform("size") == 2].drop_duplicates("parent")


def zenith(x):
    """The archive's airmass against sec z from our own `tanz`, at three times in each exposure."""
    p, out = both_main(x), {}
    for name, f in (("start", -0.5), ("middle", 0.0), ("end", 0.5)):
        d = np.hypot(1, tan_zenith(p.mjd.values + f * p.exptime.values / 86400)) - p.airmass
        out[name] = {"median": round(float(d.median()), 4), "rms": round(float((d**2).mean() ** 0.5), 4),
                     "largest": round(float(d.abs().max()), 3)}
    assert np.allclose(tan_zenith(x.mjd.values), x.tanz)
    show("sec z minus the archive's airmass (two decimals), by time in the exposure", out)


def coverage(d, x, s):
    p = x.drop_duplicates("parent")
    show("exposures", {
        "parent exposures": len(p), "CCD exposures": len(x),
        "with both main CCDs": len(both_main(x)),
        "nights": int(p.night.nunique()),
        "span (yr)": round((p.mjd.max() - p.mjd.min()) / 365.25, 2),
        "exptime (s) 5/50/95%": np.percentile(p.exptime, [5, 50, 95]).tolist(),
        "seeing (arcsec) 5/50/95%": np.percentile(p.seeing, [5, 50, 95]).round(2).tolist()})
    print(pd.crosstab(p.band, p.year, margins=True))
    RESULT["exposures per band and year"] = {b: q.groupby("year").size().to_dict() for b, q in p.groupby("band")}
    show("stars per CCD exposure (5/50/95%)", {
        int(c): {"all": np.percentile(q.n_star, [5, 50, 95]).tolist(),
                 "Gaia": np.percentile(q.n_gaia, [5, 50, 95]).tolist(), "CCD exposures": len(q)}
        for c, q in list(x[x.ccd.isin(MAIN)].groupby("ccd")) + [(-1, x[~x.ccd.isin(MAIN)])]})
    show("median stars per main CCD exposure (all, Gaia)", {
        b: [float(q.n_star.median()), float(q.n_gaia.median())] for b, q in x[x.ccd.isin(MAIN)].groupby("band")})
    n = d.groupby("star").size()
    show("stars", {"all": len(n), "Gaia": int((n.index > 0).sum()), "not in Gaia": int((n.index < 0).sum()),
                   "median detections per star": float(n.median()),
                   "DES r of stars not in Gaia 5/50/95%":
                       np.percentile(s.r[~s.in_gaia].dropna(), [5, 50, 95]).round(2).tolist(),
                   "colour from": s.color_from.replace("", "nothing").value_counts().to_dict()})


# ---------------------------------------------------------------- 3: affine and cubic fits

def fits(d, x, g, shift=None):
    """Affine and cubic maps from pixels to Gaia for each CCD exposure, bright stars only.

    With `shift`, which refraction() found, the refraction of each star is taken out first.
    Returns the rms of each fit, the residuals, and the affine coefficients.
    """
    tie = g[g.tie & g.phot_g_mean_mag.between(*BRIGHT)].reset_index(drop=True)
    row = pd.Series(np.arange(len(tie)), index=tie.source_id)
    b = {k: v for k, v in d[d.star.isin(row.index)].groupby("exposure")}
    table, res, affine = [], [], {}
    for e in x.itertuples():
        q = b.get(e.exposure)
        out = {"exposure": e.exposure, "n_bright": 0 if q is None else len(q)}
        if q is not None and len(q) >= 25:
            a = plane(*at_epoch(tie.iloc[row.loc[q.star]], e.mjd)) * 1e3
            C = np.column_stack([q.color - PIVOT, (q.color - PIVOT) ** 2])
            if shift:
                up = e.tanz * np.nan_to_num(C) @ shift[e.band]
                a += up[:, None] * [np.sin(e.parang * D2R), np.cos(e.parang * D2R)]
            f = pd.DataFrame({"exposure": e.exposure, "parent": e.parent, "ccd": e.ccd, "mjd": e.mjd,
                              "star": q.star.values, "x": q.x.values, "y": q.y.values,
                              "a1": a[:, 0], "a2": a[:, 1], "quoted2": PIX**2 * (q.sx.values**2 + q.sy.values**2) / 2})
            for name, deg in (("affine", 1), ("cubic", 3)):
                P = powers(q.x, q.y, deg)
                c, r, keep, rms = clipped_fit(P, a)
                out[f"{name}_xi"], out[f"{name}_eta"], out[f"{name}_n"] = *rms, int(keep.sum())
                f[f"{name}1"], f[f"{name}2"] = np.where(keep[:, None], r, np.nan).T
                if deg == 1:
                    affine[e.parent, e.ccd] = c
            keep = keep & np.isfinite(C).all(axis=1)  # the part of the colours that the cubic cannot take up
            C = C - P @ np.linalg.lstsq(P[keep], C[keep], rcond=None)[0]
            f["c1"], f["c2"] = np.where(keep[:, None], C, np.nan).T
            res.append(f)
        table.append(out)
    t = pd.DataFrame(table)
    m = t.merge(x, on="exposure")
    m = m[m.ccd.isin(MAIN)]
    show("rms of bright stars about the map to Gaia, 16/50/84% of CCD exposures"
         + (", refraction removed" if shift else ""), {
        band: {k: np.nanpercentile(q[k], [16, 50, 84]).round(1).tolist()
               for k in ("affine_xi", "affine_eta", "cubic_xi", "cubic_eta")}
        for band, q in [("all", m)] + [(b, m[m.band == b]) for b in BANDS]})
    return t, res, affine


def archive_map(d, x):
    """The archive's own positions should be an exact cubic of the pixel positions on each CCD."""
    band, worst = x.set_index("exposure").band, dict.fromkeys(BANDS, 0.0)
    for e, q in d.groupby("exposure"):
        P, a = powers(q.x, q.y, 3), plane(q.ra, q.dec) * 1e3
        off = np.abs(a - P @ np.linalg.lstsq(P, a, rcond=None)[0]).max()
        worst[band[e]] = max(worst[band[e]], round(float(off), 3))
    show("largest departure of the archive's ra, dec from a cubic in x, y (mas)", worst)


def refraction(res, x):
    """Differential refraction, seen directly: how far a star shifts towards the zenith at tan z = 1,
    as a (g-i - 1.5) + b (g-i - 1.5)^2 in each band. The shift across that direction should be zero,
    which tests `tanz`, `parang` and the colours. Bright stars; errors from a bootstrap over nights.
    Returns a and b."""
    R = pd.concat(res).merge(x[["exposure", "band", "night", "tanz", "parang"]], on="exposure")
    R = R[R.ccd.isin(MAIN) & R.c1.notna()]
    sin, cos, h1, h2 = np.sin(R.parang * D2R), np.cos(R.parang * D2R), R.tanz * R.c1, R.tanz * R.c2
    # a residual is Gaia minus DECam, so the star's image is displaced by minus the residual
    up, side = -(R.cubic1 * sin + R.cubic2 * cos), -(R.cubic1 * cos - R.cubic2 * sin)
    sums = pd.DataFrame({"band": R.band, "night": R.night, "11": h1 * h1, "12": h1 * h2, "22": h2 * h2,
                         "u1": h1 * up, "u2": h2 * up, "s1": h1 * side, "s2": h2 * side})
    out, found, rng = {}, {}, np.random.default_rng(0)
    for b in BANDS:
        n = sums[sums.band == b].drop(columns="band").groupby("night").sum().values
        k = np.concatenate([[np.arange(len(n))], rng.integers(0, len(n), (500, len(n)))])  # all nights, then the draws
        k = n[k].sum(1)
        v = np.linalg.solve(k[:, [0, 1, 1, 2]].reshape(-1, 2, 2), k[:, 3:].reshape(-1, 2, 2).transpose(0, 2, 1))
        e, found[b] = v[1:].std(0), v[0, :, 0]
        out[b] = {"per magnitude": round(v[0, 0, 0], 2), "+-": round(e[0, 0], 2),
                  "per magnitude squared": round(v[0, 1, 0], 2), "+- squared": round(e[1, 0], 2),
                  "across, per magnitude": round(v[0, 0, 1], 2), "+- across": round(e[0, 1], 2)}
    show(f"shift towards the zenith at tan z = 1, in powers of g-i - {PIVOT} (mas)", out)
    return found


# ---------------------------------------------------------------- 4: two-point correlation

EDGES = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22])


def pair_sums(X, r, B):
    """Sums over star pairs of r_i.r_j / 2, its parts along and across the separation, the
    element H_ij of the fit's projection matrix (B is the design matrix), and 1."""
    i, j = np.triu_indices(len(r), 1)
    dx = X[j] - X[i]
    sep = np.hypot(*dx.T)
    b = np.digitize(sep, EDGES) - 1
    ok = b < len(EDGES) - 1
    i, j, b, e = i[ok], j[ok], b[ok], dx[ok] / sep[ok, None]
    along = (r[i] * e).sum(1) * (r[j] * e).sum(1)
    n = np.column_stack([-e[:, 1], e[:, 0]])
    across = (r[i] * n).sum(1) * (r[j] * n).sum(1)
    H = (B @ np.linalg.pinv(B))[i, j]
    k = len(EDGES) - 1
    return [np.bincount(b, w, minlength=k)
            for w in ((along + across) / 2, along, across, H, np.ones(len(b)))]


def correlation(groups, label, seed=0):
    """Correlation function of the residuals, with bootstrap errors over exposures.

    groups: (positions in arcmin, residuals, design matrix of the fit), one per fit. Fitting p
    terms to n stars leaves even white noise anti-correlated, by -white * H_ij; `corrected`
    has that removed.
    """
    S = np.array([pair_sums(*g) for g in groups if len(g[0]) > 10])
    n = np.maximum(S[:, -1].sum(0), 1)
    var = float(np.concatenate([(g[1] ** 2).mean(1) for g in groups]).mean())
    xi = S[:, 0].sum(0) / n
    white = var - S[:, 0, :2].sum() / S[:, -1, :2].sum()
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(300):
        k = rng.integers(0, len(S), len(S))
        boot.append(S[k, 0].sum(0) / np.maximum(S[k, -1].sum(0), 1))
    good = xi + white * S[:, 3].sum(0) / n
    small = (S[:, 0, :2] + white * S[:, 3, :2]).sum(1) / np.maximum(S[:, -1, :2].sum(1), 1)
    out = {"variance per axis": round(var, 1), "of which uncorrelated between stars": round(white, 1),
           "separation (arcmin)": [f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)],
           "xi (mas^2)": xi.round(1).tolist(), "error": np.std(boot, 0).round(1).tolist(),
           "corrected": good.round(1).tolist(),
           "along": (S[:, 1].sum(0) / n).round(1).tolist(), "across": (S[:, 2].sum(0) / n).round(1).tolist(),
           "pairs": n.astype(int).tolist(),
           "corrected xi below 2 arcmin, 16/50/84% of exposures": np.percentile(small, [16, 50, 84]).round(1).tolist()}
    print(f"\n== {label}: variance {var:.1f} mas^2 per axis, {white:.1f} of it uncorrelated between stars")
    print(pd.DataFrame({k: v for k, v in out.items() if isinstance(v, list) and len(v) == len(EDGES) - 1})
          .to_string(index=False))
    print("corrected xi below 2 arcmin, 16/50/84% of exposures:",
          out["corrected xi below 2 arcmin, 16/50/84% of exposures"])
    RESULT[label] = out


def drop_static(R, cols, key=("ccd", "star"), nmin=100, unstable=15.0):
    """Subtract each star's median residual on each CCD (optics, detector, catalogue error)."""
    k = R.groupby(list(key))
    static = k[cols].transform("median")
    D = R.copy()
    D[cols] = R[cols] - static
    sd = 1.4826 * D[cols].abs().groupby([D[c] for c in key]).transform("median").max(axis=1)
    ok = (k[cols[0]].transform("count") >= nmin) & (sd < unstable) & (D[cols].abs() < 45).all(axis=1)
    s = R.loc[k.cumcount() == 0].index
    return D[ok], static.loc[s][k[cols[0]].transform("count").loc[s] >= nmin]


def turbulence(res, A):
    R = pd.concat(res, ignore_index=True)
    R = R[R.ccd.isin(MAIN)].reset_index(drop=True)
    for name in ("affine", "cubic"):
        D, static = drop_static(R, [f"{name}1", f"{name}2"])
        show(f"static part of the {name} residuals (robust sd over stars, xi and eta)",
             [round(float(rsd(static.iloc[:, k])), 1) for k in (0, 1)])
        deg = 1 if name == "affine" else 3
        correlation([(q[["a1", "a2"]].values / 6e4, q[[f"{name}1", f"{name}2"]].values, powers(q.x, q.y, deg))
                     for _, q in D.groupby("exposure")], f"xi: one {name} fit per CCD, static part removed")
        if name == "cubic":
            pixel_pattern(R, D)

    # One affine for both CCDs, so that coherence beyond a CCD's 9' width is not fitted away
    both = [p for p in R.parent.unique() if (p, MAIN[0]) in A and (p, MAIN[1]) in A]
    M = []
    for p in both:  # CCD 28 pixel frame -> CCD 35 pixel frame
        a, b = A[(p, MAIN[0])], A[(p, MAIN[1])]
        Bi = np.linalg.inv(b[1:].T)
        M.append(np.column_stack([Bi @ (a[0] - b[0]), Bi @ a[1:].T]))
    M = np.median(M, axis=0)
    R = R[R.parent.isin(both)].reset_index(drop=True)
    w = powers(R.x, R.y, 1)[:, 1:]
    k = (R.ccd == MAIN[0]).values
    w[k] = w[k] @ M[:, 1:].T + M[:, 0]
    R["j"] = pd.factorize(R.star.astype(str) + "-" + R.ccd.astype(str))[0]
    static = np.zeros((R.j.max() + 1, 2))
    groups, a = list(R.groupby("parent").indices.values()), R[["a1", "a2"]].values
    r = np.empty_like(a)
    for _ in range(12):  # alternate between exposure maps and static star offsets
        y = a - static[R.j.values]
        for ix in groups:
            B = np.column_stack([np.ones(len(ix)), w[ix]])
            r[ix] = clipped_fit(B, y[ix], nsig=4, floor=10)[1]
        s = pd.DataFrame(r).groupby(R.j.values).median()
        static[s.index] += s.values
    R["r1"], R["r2"] = r.T
    R["w1"], R["w2"], R["one"] = w[:, 0], w[:, 1], 1.0
    D, _ = drop_static(R, ["r1", "r2"])
    correlation([(q[["a1", "a2"]].values / 6e4, q[["r1", "r2"]].values, q[["one", "w1", "w2"]].values)
                 for _, q in D.groupby("parent")], "xi: one affine fit for both CCDs, static part removed")
    show("mean square of the quoted centroid errors of these stars, per axis (mas^2)", round(float(D.quoted2.mean()), 1))


def pixel_pattern(R, D):
    """Does a star repeat better when it returns to the same pixel, or within minutes?

    Half the squared difference of a star's residual between two exposures is its scatter
    without whatever the two exposures share.
    """
    edges = np.array([0, 5, 10, 20, 40, 80, 160])
    B, nb = R.loc[D.index], len(edges) - 1
    num, cnt = np.zeros((2, nb, 2)), np.zeros((2, nb))
    for _, q in B.groupby(["ccd", "star"]):
        i, j = np.triu_indices(len(q), 1)
        X, r, t = q[["x", "y"]].values, q[["cubic1", "cubic2"]].values, q.mjd.values
        b = np.digitize(np.hypot(*(X[i] - X[j]).T), edges) - 1
        dt = np.abs(t[i] - t[j])
        h = (r[i] - r[j]) ** 2 / 2
        for m, k in enumerate((dt > 0.5, dt < 15 / 1440)):
            k = k & (b < nb)
            num[m] += np.column_stack([np.bincount(b[k], h[k, c], minlength=nb) for c in (0, 1)])
            cnt[m] += np.bincount(b[k], minlength=nb)
    v = num / np.maximum(cnt, 1)[..., None]

    def row(m, c):
        return [round(float(z), 1) if n else None for z, n in zip(v[m, :, c], cnt[m], strict=True)]

    show("half the squared difference of a star's residual between two exposures (mas^2)", {
        "pixel offset": [f"{a}-{b}" for a, b in zip(edges[:-1], edges[1:], strict=True)],
        "different nights, xi": row(0, 0), "different nights, eta": row(0, 1),
        "within 15 min, xi": row(1, 0), "within 15 min, eta": row(1, 1),
        "pairs within 15 min": cnt[1].astype(int).tolist(),
        "fixed pixel pattern (mas, xi and eta)": np.sqrt(np.maximum(v[0, -2] - v[0, 0], 0)).round(1).tolist()})


# ---------------------------------------------------------------- 5, 6: errors, motions, parallax

def held_out_positions(d, x, g, extra, seed=5):
    """Every star's position in every exposure, from a frame fitted without that star.

    Cubic map per CCD exposure; with `extra`, also g-i (1 term) and magnitude (2 terms).
    """
    tie = g[g.tie & g.phot_g_mean_mag.between(15.5, 21)].reset_index(drop=True)
    row = pd.Series(np.arange(len(tie)), index=tie.source_id)
    x = x[x.ccd.isin(MAIN)]
    d = d[d.exposure.isin(x.exposure)].merge(x[["exposure", "band"]], on="exposure")
    d["m"] = d.groupby(["star", "band"]).mag.transform("median") - 19.0
    d["c"] = d.color.fillna(1.5) - 1.5
    stars = np.sort(d.star.unique())
    half = pd.Series(np.random.default_rng(seed).integers(0, 2, len(stars)), index=stars)
    d["half"] = half.loc[d.star].values
    b, out = {k: v for k, v in d.groupby("exposure")}, []
    for e in x.itertuples():
        q = b[e.exposure]
        P = powers(q.x, q.y, 3)
        if extra:
            P = np.column_stack([P, q.c, q.m / 3, q.m**2 / 3])
        prior = np.r_[np.full(10, 1e-4), np.full(P.shape[1] - 10, 1 / 20.0)]  # 1/mas
        istie = q.star.isin(row.index).values
        sig = np.hypot(1.35 * PIX * np.hypot(q.sx, q.sy).values / np.sqrt(2), 7.0)
        pos = np.full((len(q), 2), np.nan)
        for h in (0, 1):
            fit = istie & (q.half.values != h)
            t = tie.iloc[row.loc[q.star[fit]]]
            a = plane(*at_epoch(t, e.mjd)) * 1e3
            dt = np.abs((e.mjd - 51544.5) / 365.25 + 2000 - t.ref_epoch.values)
            s = np.hypot(sig[fit], np.hypot(t.pmra_error, t.pmdec_error).values * dt / np.sqrt(2))
            keep = np.ones(len(a), bool)
            for _ in range(6):
                w = 1 / s[keep]
                A = np.vstack([P[fit][keep] * w[:, None], np.diag(prior)])
                y = np.vstack([a[keep] * w[:, None], np.zeros((len(prior), 2))])
                c = np.linalg.lstsq(A, y, rcond=None)[0]
                new = (np.abs(a - P[fit] @ c) < 4 * s[:, None]).all(axis=1)
                if (new == keep).all():
                    break
                keep = new
            k = q.half.values == h
            pos[k] = P[k] @ c
        out.append(pd.DataFrame({"ccd": e.ccd, "mjd": e.mjd, "g": e.band == "g", "star": q.star.values, "xi": pos[:, 0],
                                 "eta": pos[:, 1], "sx": q.sx.values * PIX, "sy": q.sy.values * PIX,
                                 "sig": sig, "snr": 1.0857 / q.mag_err.values}))
    return pd.concat(out, ignore_index=True)


def five_parameters(T):
    """Position, motion and parallax of each star on each CCD, and the residuals."""
    e = get_body_barycentric("earth", Time(T.mjd.unique(), format="mjd", scale="utc")).xyz.to_value("au")
    a, dd = (BOX[0] + BOX[1]) / 2 * D2R, (BOX[2] + BOX[3]) / 2 * D2R
    F = pd.DataFrame({"f1": e[0] * np.sin(a) - e[1] * np.cos(a),
                      "f2": (e[0] * np.cos(a) + e[1] * np.sin(a)) * np.sin(dd) - e[2] * np.cos(dd)},
                     index=T.mjd.unique())
    # on this CCD x runs along dec and y along RA, so sy is the error in xi
    rows, res = [], []
    for (ccd, star), z in T.groupby(["ccd", "star"]):
        n = len(z)
        if n < 100:
            continue
        one, o, t = np.ones(n), np.zeros(n), (z.mjd.values - 57200.0) / 365.25
        f = F.loc[z.mjd].values
        A = np.vstack([np.column_stack([one, o, t, o, f[:, 0]]), np.column_stack([o, one, o, t, f[:, 1]])])
        y, s = np.r_[z.xi, z.eta], np.r_[z.sig, z.sig]
        keep = np.ones(2 * n, bool)
        for _ in range(8):
            w = 1 / s[keep]
            p = np.linalg.lstsq(A[keep] * w[:, None], y[keep] * w, rcond=None)[0]
            new = np.abs(y - A @ p) < 4 * s
            if (new == keep).all():
                break
            keep = new
        cov = np.linalg.inv((A[keep] / s[keep, None]).T @ (A[keep] / s[keep, None]))
        rows.append([ccd, star, n, *p[2:], *np.sqrt(np.diag(cov))[2:]])
        r = y - A @ p
        res.append(pd.DataFrame({"star": star, "g": z.g.values, "r1": r[:n], "r2": r[n:], "q1": z.sy.values,
                                 "q2": z.sx.values, "snr": z.snr.values}))
    S = pd.DataFrame(rows, columns="ccd star n pmra pmdec parallax pmra_e pmdec_e parallax_e".split())
    return S, pd.concat(res, ignore_index=True)


def against_gaia(S, g, label):
    S = S.merge(g[g.tie], left_on="star", right_on="source_id", suffixes=("", "_g"))
    out = {}
    for name, lo, hi in (("G<19", 15, 19), ("19<G<20", 19, 20), ("20<G<21", 20, 21)):
        s = S[S.phot_g_mean_mag.between(lo, hi)]
        o = {"stars": len(s)}
        for c in ("parallax", "pmra", "pmdec"):
            dlt = s[c] - s[c + "_g"]
            o[c] = {"median": round(float(np.median(dlt)), 2), "+-": round(1.25 * rsd(dlt) / len(s) ** 0.5, 2),
                    "robust sd": round(rsd(dlt), 2), "Gaia error": round(float(s[c + "_error"].median()), 2)}
        out[name] = o
    print(f"\n== DECam minus Gaia, held-out stars: {label} (mas, mas/yr)")
    for k, o in out.items():
        print(f"{k:8s} n={o['stars']:3d} " + "  ".join(
            f"{c} {v['median']:+.2f}+-{v['+-']:.2f} sd {v['robust sd']:.2f} (Gaia {v['Gaia error']:.2f})"
            for c, v in o.items() if c != "stars"))
    RESULT[f"DECam minus Gaia, held-out stars: {label}"] = out


def centroid_errors(Q):
    """Observed scatter about each star's own motion against the quoted centroid error."""
    edges = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    q = pd.DataFrame({"r": np.r_[Q.r1, Q.r2], "q": np.r_[Q.q1, Q.q2], "snr": np.r_[Q.snr, Q.snr]})
    t = q.groupby(pd.cut(q.q, edges)).agg(quoted=("q", "median"), observed=("r", rsd), snr=("snr", "median"),
                                          n=("r", "size")).reset_index(drop=True)
    use = t.quoted < 45
    # observed^2 = (k quoted)^2 + floor^2
    A = np.column_stack([t.quoted**2, np.ones(len(t))])[use]
    y, w = t.observed[use].values ** 2, 1 / t.observed[use].values ** 2
    k2, f2 = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    t["ratio"] = np.sqrt(np.maximum(t.observed**2 - f2, 0)) / t.quoted
    print(f"\n== quoted centroid error against observed scatter: k = {k2**0.5:.2f}, floor = {f2**0.5:.1f} mas")
    print(t.round(2).to_string(index=False))
    RESULT["centroid errors: observed^2 = (k quoted)^2 + floor^2"] = {
        "k": round(k2**0.5, 3), "floor (mas)": round(f2**0.5, 2), **t.round(2).to_dict("list")}
    return k2, f2


def scatter(Q, k2, f2):
    """Each star's scatter about its own motion, in units of what the centroid errors predict."""
    z = np.r_[Q.r1, Q.r2] / np.sqrt(k2 * np.r_[Q.q1, Q.q2] ** 2 + f2)
    return pd.Series(z).groupby(np.r_[Q.star, Q.star]).agg(rsd)


def _split(a):
    d, x, g, seed, k2, f2 = a
    return scatter(five_parameters(held_out_positions(d, x, g, True, seed))[1], k2, f2)


def suspects(d, x, g, s, Q, k2, f2):
    """Stars that scatter more than twice as much as expected.

    The median over several random halves: near the corner of a CCD, a cubic from the other half of the stars can be far off. Listed,
    not removed: cutting on scatter would flatter any later test of the errors.
    """
    with Pool(4) as pool:
        more = pool.map(_split, [(d, x, g, seed, k2, f2) for seed in range(1, SPLITS)])
    ratio = pd.concat([scatter(Q, k2, f2), *more], axis=1).median(axis=1)
    bad = ratio[ratio > 2].sort_values(ascending=False)
    clean, colour = pd.read_parquet(OUT / "neighbors.parquet").clean, s.set_index("star").color
    # a blend of two colours has another place in g than in the redder bands
    by = Q.groupby(["star", "g"])
    place = by[["r1", "r2"]].median()[by.size() >= 30].unstack().dropna()
    apart = np.hypot(place.r1[True] - place.r1[False], place.r2[True] - place.r2[False])
    k = clean.reindex(apart.index)
    show("distance between a star's places in g and in r, i, z (mas), clean stars", {
        "stars": int(k.sum()), "50/84/95%": np.percentile(apart[k], [50, 84, 95]).round(0).tolist(),
        "largest": {str(i): round(float(v)) for i, v in apart[k].nlargest(3).items()}})
    at = d[d.exposure.isin(x.exposure[x.ccd.isin(MAIN)])].groupby("star")[["x", "y"]].median()
    edge = pd.concat([at.x, NX - at.x, at.y, NY - at.y], axis=1).min(axis=1)
    show("stars that scatter more than twice as much as expected", {
        str(k): {"ratio": round(float(v), 1), "clean by catalogue flags": bool(clean[k]), "g-i": round(float(colour[k]), 2),
                 "pixels from the nearest CCD edge": int(edge[k]), "g minus r i z (mas)": round(float(apart.get(k, np.nan)))
                 if k in apart else None} for k, v in bad.items()})


# ---------------------------------------------------------------- the data set in numbers

def pointing(d, x):
    """Where a season finds the field on the two main detectors, in pixels from the mean place of each star there: the median over detector images. x runs
    along declination, y along right ascension. A season is named after the year in which it begins (the field is not observed in March and April)."""
    d = d[["exposure", "star", "x", "y"]].merge(x.loc[x.ccd.isin(MAIN), ["exposure", "ccd", "mjd"]], on="exposure")
    d[["x", "y"]] -= d.groupby(["ccd", "star"])[["x", "y"]].transform("mean")
    q = d.groupby("exposure").agg(x=("x", "median"), y=("y", "median"), mjd=("mjd", "first"))
    season = np.floor(2000 + (q.mjd - 51544.5) / 365.25 - 0.3).astype(int)
    return {str(k): {"x": round(float(v.x), 1), "y": round(float(v.y), 1), "images": int(n)} for (k, v), n in zip(q.groupby(season)[["x", "y"]].median().iterrows(), q.groupby(season).size(), strict=True)}


def facts(d, x, g, s):
    """What the data set is, for the paper. A key that ends in _by_band holds one value per band."""
    p, n = x.drop_duplicates("parent"), pd.read_parquet(OUT / "neighbors.parquet")
    count = json.loads((OUT / "counts.json").read_text())
    left, images = (list(count[k].values()) for k in ("detections left after each cut", "CCD exposures left"))
    cuts = (f"exposure_time_outside_{EXPTIME[0] + 1}_to_{EXPTIME[1] - 1}_s", "saturated", "outside_the_field", "within_30_pixels_of_a_detector_edge",
            "no_matching_star", "star_not_in_gaia_and_seen_fewer_than_10_times", "detector_image_rejected")
    per_star, why = d.groupby("star").size(), reasons(n)
    alone = why.sum(axis=1) == 1
    bands = lambda f, q=p: {b: f(q[q.band == b]) for b in BANDS}
    span = lambda v: {"min": round(float(v.min()), 3), "median": round(float(v.median()), 3), "max": round(float(v.max()), 3)}
    at = lambda m: Time(m, format="mjd", scale="utc").strftime("%Y-%m-%d")
    out = {
        "field_name": FIELD,
        "field_center_ra_deg": round(CENTER[0], 4), "field_center_dec_deg": round(CENTER[1], 4),
        "field_width_deg": round((BOX[1] - BOX[0]) * np.cos(CENTER[1] * D2R), 3), "field_height_deg": round(BOX[3] - BOX[2], 3),
        "gaia_reference_epoch": float(g.ref_epoch.unique().item()),
        "exposures": len(p), "exposures_by_band": bands(len),
        "detector_images": len(x), "detector_images_by_band": bands(len, x),
        "exposures_with_both_main_detectors": len(both_main(x)), "pointing_by_season_pixels": pointing(d, x),
        "nights": int(p.night.nunique()), "nights_by_band": bands(lambda q: int(q.night.nunique())),
        "first_date_utc": at(p.mjd.min()), "last_date_utc": at(p.mjd.max()), "span_years": round((p.mjd.max() - p.mjd.min()) / 365.25, 2),
        "exposure_time_s": span(p.exptime), "exposure_time_s_by_band": bands(lambda q: span(q.exptime)),
        "airmass": span(p.airmass), "airmass_by_band": bands(lambda q: span(q.airmass)),
        "exposures_with_airmass_above_1.5_by_band": bands(lambda q: int((q.airmass > 1.5).sum())),
        "tan_zenith_distance_by_band": bands(lambda q: span(q.tanz)),
        "seeing_arcsec": span(p.seeing),
        "stars": len(s), "stars_in_gaia": int(s.in_gaia.sum()), "stars_not_in_gaia": int((~s.in_gaia).sum()),
        "stars_clean": int(n.clean.sum()), "stars_clean_in_gaia": int((n.clean & (n.index > 0)).sum()),
        "stars_clean_not_in_gaia": int((n.clean & (n.index < 0)).sum()),
        "gaia_sources_in_field": len(g), "gaia_sources_never_detected": int((~g.source_id.isin(s.star)).sum()),
        "gaia_stars_without_a_proper_motion": int(g[g.source_id.isin(s.star)].pmra.isna().sum()),
        "des_r_mag_of_stars_not_in_gaia": span(s.r[~s.in_gaia]),
        "detections": len(d), "detections_by_band": bands(lambda q: int(q.n_star.sum()), x),
        "detections_of_gaia_stars": int((d.star > 0).sum()),
        "detections_per_star": span(per_star), "stars_per_detector_image": span(x.n_star), "gaia_stars_per_detector_image": span(x.n_gaia),
        "detections_before_cuts": left[0],
        "detections_removed_by": {k: a - b for k, a, b in zip(cuts, left[:-1], left[1:], strict=True)},
        "detector_images_before_cuts": images[0], "detector_images_removed_too_few_stars_or_bad_fit": images[0] - images[1],
        "exposures_listed_for_one_detector": count["exposures listed for CCD 28"],
        "exposures_listed_for_one_detector_but_rejected_by_nsc": count["of these, with no measurement in NSC"],
        "stars_failing_each_clean_test": {c.replace(" ", "_"): int(why[c].sum()) for c in why},
        "stars_failing_only_that_clean_test": {c.replace(" ", "_"): int((why[c] & alone).sum()) for c in why}}
    assert out["detections"] == left[-1] and out["detector_images"] == images[-1] and set(n.index) == set(s.star)
    (OUT / "facts.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "facts.json")


def main():
    d, x, g = load()
    s = pd.read_parquet(OUT / "stars.parquet")
    facts(d, x, g, s)
    if sys.argv[1:] == ["facts"]:  # enough for the paper; the short exposures have too few bright stars for the rest
        return
    zenith(x)
    coverage(d, x, s)
    archive_map(d, x)
    t, res, _ = fits(d, x, g)
    shift = refraction(res, x)
    t2, res, affine = fits(d, x, g, shift)
    rms = ["affine_xi", "affine_eta", "cubic_xi", "cubic_eta"]
    t.join(t2[rms].add_suffix("_no_refraction")).to_parquet(OUT / "check_fits.parquet", index=False)
    turbulence(res, affine)
    terms = "cubic map, colour and magnitude terms"
    for bands, extra, label in ((BANDS, False, "cubic map only"), (BANDS[1:], True, terms + ", r i z only"), (BANDS, True, terms)):
        S, Q = five_parameters(held_out_positions(d, x[x.band.isin(bands)], g, extra))
        against_gaia(S, g, label)
    suspects(d, x, g, s, Q, *centroid_errors(Q))
    (OUT / "check.json").write_text(json.dumps(RESULT, indent=1))
    print("\nwrote", OUT / "check.json")


if __name__ == "__main__":
    main()
