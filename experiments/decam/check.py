#!/usr/bin/env python
"""Is the DECam set fit for the joint solution? Prints the numbers quoted in README.md.

Writes data/decam/check.json (every number) and data/decam/check_fits.parquet (the affine
and cubic rms of each CCD exposure). Uses only the three final files; about 10 s.

Units are mas on a tangent plane at the patch centre unless stated otherwise. `rms` values
are per coordinate and corrected for the number of fitted terms.
"""
import json

import numpy as np
import pandas as pd
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from fetch import BOX, D2R, OUT, at_epoch, plane

PIX = 263.7  # mas per pixel
MAIN = (28, 35)  # the two CCDs that cover the patch in every E1 pointing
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
    g["tie"] = (g.astrometric_params_solved >= 31) & (g.ruwe < 1.4)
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

def coverage(d, x):
    p = x.drop_duplicates("parent")
    show("exposures", {
        "parent exposures": len(p), "CCD exposures": len(x),
        "with both main CCDs": int((x[x.ccd.isin(MAIN)].groupby("parent").size() == 2).sum()),
        "nights": int(np.floor(p.mjd).nunique()),
        "span (yr)": round((p.mjd.max() - p.mjd.min()) / 365.25, 2),
        "exptime (s) 5/50/95%": np.percentile(p.exptime, [5, 50, 95]).tolist(),
        "seeing (arcsec) 5/50/95%": np.percentile(p.seeing, [5, 50, 95]).round(2).tolist()})
    print(pd.crosstab(p.band, p.year, margins=True))
    RESULT["exposures per band and year"] = {b: q.groupby("year").size().to_dict() for b, q in p.groupby("band")}
    show("stars per CCD exposure (5/50/95%)", {
        int(c): {"all": np.percentile(q.n_star, [5, 50, 95]).tolist(),
                 "Gaia": np.percentile(q.n_gaia, [5, 50, 95]).tolist(), "CCD exposures": len(q)}
        for c, q in list(x[x.ccd.isin(MAIN)].groupby("ccd")) + [(-1, x[~x.ccd.isin(MAIN)])]})
    n = d.groupby("star").size()
    m = d[d.exposure.isin(x.exposure[x.band == "r"])].groupby("star").mag.median()
    show("stars", {"all": len(n), "Gaia": int((n.index > 0).sum()), "not in Gaia": int((n.index < 0).sum()),
                   "median detections per star": float(n.median()),
                   "r mag of stars not in Gaia 5/50/95%":
                       np.percentile(m[m.index < 0].dropna(), [5, 50, 95]).round(2).tolist()})


# ---------------------------------------------------------------- 3: affine and cubic fits

def fits(d, x, g, gmin=15.5, gmax=19.0):
    """Affine and cubic maps from pixels to Gaia for each CCD exposure, bright stars only.

    Returns the residuals and the affine coefficients.
    """
    tie = g[g.tie & g.phot_g_mean_mag.between(gmin, gmax)].reset_index(drop=True)
    row = pd.Series(np.arange(len(tie)), index=tie.source_id)
    b = {k: v for k, v in d[d.star.isin(row.index)].groupby("exposure")}
    table, res, affine = [], [], {}
    for e in x.itertuples():
        q = b.get(e.exposure)
        out = {"exposure": e.exposure, "n_bright": 0 if q is None else len(q)}
        if q is not None and len(q) >= 25:
            a = plane(*at_epoch(tie.iloc[row.loc[q.star]], e.mjd)) * 1e3
            f = pd.DataFrame({"exposure": e.exposure, "parent": e.parent, "ccd": e.ccd, "mjd": e.mjd,
                              "star": q.star.values, "x": q.x.values, "y": q.y.values,
                              "a1": a[:, 0], "a2": a[:, 1]})
            for name, deg in (("affine", 1), ("cubic", 3)):
                c, r, keep, rms = clipped_fit(powers(q.x, q.y, deg), a)
                out[f"{name}_xi"], out[f"{name}_eta"], out[f"{name}_n"] = *rms, int(keep.sum())
                f[f"{name}1"], f[f"{name}2"] = np.where(keep[:, None], r, np.nan).T
                if deg == 1:
                    affine[e.parent, e.ccd] = c
            res.append(f)
        table.append(out)
    t = pd.DataFrame(table)
    t.to_parquet(OUT / "check_fits.parquet", index=False)
    m = t.merge(x, on="exposure")
    m = m[m.ccd.isin(MAIN)]
    show("rms of bright stars (Gaia G 15.5-19) about the map to Gaia, 16/50/84% of CCD exposures", {
        band: {k: np.nanpercentile(q[k], [16, 50, 84]).round(1).tolist()
               for k in ("affine_xi", "affine_eta", "cubic_xi", "cubic_eta")}
        for band, q in [("all", m)] + list(m.groupby("band"))})
    return res, affine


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

def held_out_positions(d, x, g, extra):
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
    half = pd.Series(np.random.default_rng(5).integers(0, 2, len(stars)), index=stars)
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
            dt = abs(e.mjd - 57388.5) / 365.25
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
        out.append(pd.DataFrame({"ccd": e.ccd, "mjd": e.mjd, "star": q.star.values, "xi": pos[:, 0],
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
        res.append(pd.DataFrame({"star": star, "r1": r[:n], "r2": r[n:], "q1": z.sy.values,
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

    # Listed, not removed: cutting on scatter would flatter any later test of the errors
    z = pd.DataFrame({"star": np.r_[Q.star, Q.star],
                      "z": np.r_[Q.r1, Q.r2] / np.sqrt(k2 * np.r_[Q.q1, Q.q2] ** 2 + f2)})
    ratio = z.groupby("star").z.agg(rsd)
    bad = ratio[ratio > 2].sort_values(ascending=False)
    show("stars that scatter more than twice as much as expected (probably blends)", {
        "in Gaia": {str(k): round(float(v), 1) for k, v in bad.items() if k > 0},
        "not in Gaia": {str(k): round(float(v), 1) for k, v in bad.items() if k < 0}})


def main():
    d, x, g = load()
    coverage(d, x)
    turbulence(*fits(d, x, g))
    for extra, label in ((False, "cubic map only"), (True, "cubic map, colour and magnitude terms")):
        S, Q = five_parameters(held_out_positions(d, x, g, extra))
        against_gaia(S, g, label)
    centroid_errors(Q)
    (OUT / "check.json").write_text(json.dumps(RESULT, indent=1))
    print("\nwrote", OUT / "check.json")


if __name__ == "__main__":
    main()
