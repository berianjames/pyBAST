"""Which DECam stars are clean point sources? From the DES DR2 coadd, which is several magnitudes deeper than one exposure, and Gaia DR4.

A star is clean if DES's g, r, i and z detections carry no flag (no blending, no neighbor biasing the photometry) and look like a star, no
neighbor within 4 arcsec is bright enough to pull the centroid by more than 5 mas, and, for Gaia stars, Gaia saw no second peak. The SDSS
sample gets the equivalent cut from its own flags. Nothing here looks at astrometric residuals. Writes neighbors.parquet beside the detections.

DR4 lists many close pairs as two sources and then gives one of them, or both, no image flags at all: ipd_frac_multi_peak is 0 because it
was not measured. So the 5 mas rule is also applied to the neighbors in Gaia itself, which splits pairs that DES sees as one star.

  python experiments/decam/isolate.py       after fetch.py
"""

import numpy as np
import pandas as pd
from fetch import BANDS, DES_COLS, OUT, RAW, at_epoch, box_sql, cached, gaia_table, plane
from scipy.spatial import cKDTree

RADIUS = 4.0  # arcsec: about twice the size of the isophote of a faint star in typical seeing
PULL = 5.0  # mas
PEAKS = 2  # percent of Gaia's transits with more than one peak


def reasons(n):
    """Why a star is not clean: one column per criterion, for the table that main() writes."""
    known = n.pull.notna()
    return pd.DataFrame({
        "not in the DES coadd": ~known,
        "DES neighbor pulls by more than 5 mas": n.pull > PULL,
        "DES flag": known & (n.des_flag > 0),
        "not starlike in DES": known & (n.des_class > 1),
        "second peak in Gaia": n.multi_peak > PEAKS,
        "Gaia neighbor pulls by more than 5 mas": n.gaia_pull > PULL})


def deep_catalog():
    """The DES DR2 coadd in the patch."""
    RAW.mkdir(parents=True, exist_ok=True)
    return cached("des", f"select {DES_COLS} from des_dr2.main where {box_sql('ra', 'dec')}", "again, for neighbors")


def judge(det, des):
    """Every criterion, and the verdict ``clean``, for stars given by their places ra, dec; the index holds source_ids of DR4 where they are positive."""
    ra0, dec0 = det.ra.median(), det.dec.median()
    xy = lambda ra, dec: np.c_[(ra - ra0) * np.cos(np.radians(dec0)), dec - dec0] * 3600
    flux = []
    for b in BANDS:  # the PSF magnitude where there is one, else the total
        m = des[f"wavg_mag_psf_{b}"].where(des[f"wavg_mag_psf_{b}"].between(10, 30), des[f"mag_auto_{b}"])
        flux.append(10 ** (-0.4 * m.where(m.between(10, 28), 28.0)))
    flux = np.array(flux)
    flag = des[[f"flags_{b}" for b in BANDS]].max(axis=1).to_numpy()
    kind = des[["extended_class_coadd", "extended_class_wavg"]].max(axis=1).to_numpy()
    P, Q = xy(det.ra.to_numpy(), det.dec.to_numpy()), xy(des.alphawin_j2000.to_numpy(), des.deltawin_j2000.to_numpy())
    rows = []
    for near, p in zip(cKDTree(Q).query_ball_point(P, RADIUS), P, strict=True):
        near = np.array(near, int)
        d = np.hypot(*(Q[near] - p).T)
        if len(near) == 0 or d.min() > 0.7:
            rows.append((np.nan, np.nan, 0, 99, 9))
            continue
        me, others = near[d.argmin()], np.delete(near, d.argmin())
        f = (flux[:, others] / flux[:, [me]]).max(0)  # the band in which it matters most
        pull = f[:, None] * (Q[others] - Q[me]) * 1e3
        rows.append((float(np.hypot(*pull.sum(0))), float(np.hypot(*(Q[others] - Q[me]).T).min()) if len(others) else np.inf, len(others), int(flag[me]), int(kind[me])))
    out = pd.DataFrame(rows, index=det.index, columns=["pull", "nearest", "neighbors", "des_flag", "des_class"])

    g = gaia_table().set_index("source_id")
    out["multi_peak"] = g.ipd_frac_multi_peak.where(g.visibility_periods_used > 0).reindex(out.index)
    G, f = plane(*at_epoch(g, 57200.0)), 10 ** (-0.4 * g.phot_g_mean_mag.to_numpy())
    pull = [np.hypot(*(f[n] / f[k] @ (G[n] - G[k]))) * 1e3 for k, n in enumerate(cKDTree(G).query_ball_point(G, RADIUS))]
    out["gaia_pull"] = pd.Series(pull, index=g.index).reindex(out.index)
    why = reasons(out)
    out["clean"] = ~why.any(axis=1)
    return out, why


def main():
    out, why = judge(pd.read_parquet(OUT / "detections.parquet", columns=["star", "ra", "dec"]).groupby("star").median(), deep_catalog())
    out.to_parquet(OUT / "neighbors.parquet")
    alone = why.sum(axis=1) == 1
    print(f"{len(out)} stars; neighbors within {RADIUS:.0f} arcsec: {100 * (out.neighbors > 0).mean():.0f}% of stars; clean {out.clean.sum()} ({(out.clean & (out.index > 0)).sum()} in Gaia)")
    print("stars that fail each test, and fail only that one:")
    for c in why:
        print(f"  {c:42s} {why[c].sum():4d} {(why[c] & alone).sum():4d}")


if __name__ == "__main__":
    main()
