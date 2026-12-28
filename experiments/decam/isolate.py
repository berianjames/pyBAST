"""Which DECam stars are clean point sources? From the DES DR2 coadd, which is several magnitudes deeper than one exposure, and Gaia's flags.

A star is clean if DES's r, i and z detections carry no flag (no blending, no neighbor biasing the photometry) and look like a star, no
neighbor within 4 arcsec is bright enough to pull the centroid by more than 5 mas, and, for Gaia stars, Gaia saw no second peak. The SDSS
sample gets the equivalent cut from its own flags. Nothing here looks at astrometric residuals. Writes data/decam/neighbors.parquet.

  python experiments/decam/isolate.py
"""


import numpy as np
import pandas as pd
from fetch import DES_COLS, OUT, RAW, box_sql, cached
from scipy.spatial import cKDTree

RADIUS = 4.0  # arcsec: about twice the size of the isophote of a faint star in typical seeing
FLAGS = "source_id,ra,dec,phot_g_mean_mag,ipd_frac_multi_peak,ipd_frac_odd_win,ipd_gof_harmonic_amplitude,astrometric_excess_noise,astrometric_excess_noise_sig,phot_bp_rp_excess_factor,duplicated_source,visibility_periods_used"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    des = cached("des", f"select {DES_COLS} from des_dr2.main where {box_sql('ra', 'dec')}", "again, for neighbors")
    det = pd.read_parquet(OUT / "detections.parquet", columns=["star", "ra", "dec"]).groupby("star").median()
    ra0, dec0 = det.ra.median(), det.dec.median()
    xy = lambda ra, dec: np.c_[(ra - ra0) * np.cos(np.radians(dec0)), dec - dec0] * 3600
    flux = []
    for b in "riz":  # the PSF magnitude where there is one, else the total
        m = des[f"wavg_mag_psf_{b}"].where(des[f"wavg_mag_psf_{b}"].between(10, 30), des[f"mag_auto_{b}"])
        flux.append(10 ** (-0.4 * m.where(m.between(10, 28), 28.0)))
    flux = np.array(flux)
    flag, kind = des[["flags_r", "flags_i", "flags_z"]].max(axis=1).to_numpy(), des[["extended_class_coadd", "extended_class_wavg"]].max(axis=1).to_numpy()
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
    gaia = cached("gaiaflags", f"SELECT {FLAGS} FROM gaia_dr3.gaia_source WHERE {box_sql()}", "quality flags").set_index("source_id")
    out["multi_peak"] = gaia.ipd_frac_multi_peak.reindex(out.index)
    out["clean"] = (out.pull <= 5) & (out.des_flag == 0) & (out.des_class <= 1) & ~(out.multi_peak > 2)
    out.to_parquet(OUT / "neighbors.parquet")
    print(f"{len(out)} stars; {out.pull.isna().sum()} not in the coadd; neighbors within {RADIUS:.0f} arcsec: {100 * (out.neighbors > 0).mean():.0f}% of stars; DES flags {100 * (out.des_flag > 0).mean():.0f}%, not starlike {100 * (out.des_class > 1).mean():.0f}%, two Gaia peaks {100 * (out.multi_peak > 2).mean():.0f}%; clean {out.clean.sum()} ({(out.clean & (out.index > 0)).sum()} in Gaia)")


if __name__ == "__main__":
    main()
