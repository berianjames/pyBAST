"""How strongly the atmosphere refracts each star in each filter, from its Gaia DR4 spectrum.

For every star and band this gives the chromatic coordinate k of pybast.refraction: the photon-weighted mean refraction, in mas at tan z = 1,
relative to a star of BP-RP = 1.5 on the main relation. The estimates are combined with their errors:

  - the star's own BP/RP spectrum, externally calibrated with GaiaXPy and carried through the passband;
  - what stars of its colors, BP-RP and G-RP, usually show: smooth relations fitted to bright stars. Quasars get their own. White dwarfs, whose
    spectra have few and weak features in r, get that of a blackbody of their color: most of the red ones in the catalog are blends with a red star,
    and a relation fitted to them would give a cool white dwarf the refraction of an M dwarf.

  python experiments/gaia/chromatic.py                 data/gaia/<field>_chromatic.parquet for both fields, and the relations between color and k
  python experiments/gaia/chromatic.py published       the predicted strength in the bands of DECam against what the Dark Energy Survey measured
  python experiments/gaia/chromatic.py short           a small field inside the first one that DECam observed as well: its sources, and k in the bands of DECam
  python experiments/gaia/chromatic.py rubin           the same field in the bands of Rubin, and k against g-i in these bands
  python experiments/gaia/chromatic.py X1              a deep field of DES with sources and spectra of its own (experiments/decam/fields.py); the relations stay the same
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LSQUnivariateSpline

from pybast import refraction

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "decam"))
import fields as decam_fields

OUT = HERE.parents[1] / "data" / "gaia"
WAVE = np.arange(340.0, 1021.0, 1.0)  # nm
# air pressure at the observatories (hPa), from their altitudes of 2788 m, 2207 m and 2663 m
AIR = {"sdss": dict(pressure=725.0, temperature=10.0, vapor=5.0), "decam": dict(pressure=780.0, temperature=10.0, vapor=5.0), "rubin": dict(pressure=740.0, temperature=10.0, vapor=5.0)}
BANDS = {"sdss": ("g", "r", "i", "z"), "decam": ("g", "r", "i", "z"), "rubin": ("g", "r", "i", "z", "y")}
CAMERA = {"sdss": "SDSS", "decam": "DECam", "rubin": "LSST"}
FIELDS = ("sdss", "decam")
_SHORT = 344.82, 345.18, -0.19, 0.19  # ra_min, ra_max, dec_min, dec_max; see experiments/decam/fields.py
PARTS = {"short": ("sdss", _SHORT, "decam"), "rubin": ("sdss", _SHORT, "rubin")}  # the field that it is a part of, where, and seen by which camera
ZERO = 1.5  # BP-RP of the star that defines zero
# Bernstein et al. 2017, Table 3: mas per mag of g-i at tan z = 1, from star flats and supernova fields; stars of -0.2 < g-i < 1.8
PUBLISHED, PUBLISHED_RANGE = {"g": 45.0, "r": 8.4, "i": 3.2, "z": 1.4}, (-0.2, 1.8)


def passband(camera, band):
    w, t = np.loadtxt(HERE / "passbands" / f"{camera}.{band}.dat").T
    return np.interp(WAVE, w / 10, t, left=0.0, right=0.0)


def basis():
    """Calibrated flux of a spectrum with a single unit coefficient, for each of the 106: calibration is linear, so these make every spectrum."""
    from gaiaxpy import calibrate

    n = {"bp": 51, "rp": 55}
    rows = []
    for a in n:
        for j in range(n[a]):
            r = {"source_id": len(rows) + 1}
            for b, m in n.items():
                r |= {f"{b}_coefficients": np.zeros(m), f"{b}_coefficient_errors": np.ones(m), f"{b}_coefficient_correlations": np.zeros(m * (m - 1) // 2), f"{b}_n_parameters": m, f"{b}_standard_deviation": 1.0, f"{b}_n_relevant_bases": m}
            r[f"{a}_coefficients"][j] = 1.0
            rows.append(r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f, w = calibrate(pd.DataFrame(rows), sampling=WAVE, save_file=False, release="DR4", input_correction=False, disable_info=True)
    assert np.allclose(w, WAVE)
    return np.stack(f.set_index("source_id").flux.loc[np.arange(1, len(rows) + 1)])


def coefficients(x):
    """BP and RP coefficients side by side, with the brightness-dependent correction that DR4 spectra need, and their errors."""
    from gaiaxpy.input_reader.input_correction import correct_coefficients, prepare_corrections

    corr = prepare_corrections()
    c = [np.stack([correct_coefficients(np.asarray(v, float), corr[b], b) for v in x[f"{b}_coefficients"]]) for b in ("bp", "rp")]
    return np.hstack(c), np.hstack([np.stack(x[f"{b}_coefficient_errors"].to_numpy()).astype(float) for b in ("bp", "rp")])


def from_spectra(coef, err, B, T, air):
    """k and its error for each star (S, 106) and band (B, W), given the basis fluxes. Errors of the coefficients are taken as independent."""
    n = refraction.RAD * refraction.refractivity(WAVE, **air)
    top, bottom = B @ (T * WAVE * n).T, B @ (T * WAVE).T  # (106, bands)
    N, D = coef @ top, coef @ bottom
    k = N / D
    var = np.stack([(err**2 * ((top[:, b] - k[:, [b]] * bottom[:, b]) / D[:, [b]]) ** 2).sum(1) for b in range(len(T))], 1)
    return k, np.sqrt(var)


def kinds(s):
    """star, dwarf (white dwarf) or quasar, from the DR4 source table."""
    M = s.phot_g_mean_mag + 5 * np.log10(np.maximum(s.parallax, 1e-3) / 100)
    wd = (s.parallax / s.parallax_error > 5) & (M > 5.5 + 5.0 * s.bp_rp.clip(upper=1.2)) & (M > 9.5) & (s.bp_rp < 1.6)
    moving = np.hypot(s.pmra / s.pmra_error, s.pmdec / s.pmdec_error) > 5
    qso = (s.classprob_dsc_combmod_quasar > 0.5) & ~moving & ~(s.parallax / s.parallax_error > 5)
    return np.where(wd, "dwarf", np.where(qso, "quasar", "star"))


def relation(color, k, err, knots, limit=30.0, reddest=9.0):
    """Smooth k(color) and the scatter about it beyond the errors, with outliers clipped. Beyond ``reddest``, where blends and galaxies outnumber
    stars, it is not fitted but continued as a straight line."""
    usable = np.isfinite(color) & np.isfinite(k) & (err < limit) & (color < reddest)
    ok = usable
    for _ in range(5):
        o = np.argsort(color[ok])
        x, y = color[ok][o] + 1e-9 * np.arange(ok.sum()), k[ok][o]
        w = 1 / np.hypot(err[ok][o], 1.5)
        t = [v for v in knots if x[8] < v < x[-9]]
        f = LSQUnivariateSpline(x, y, t, w=w, k=min(3, 1 + len(t)), ext=3)
        r = k - f(color)
        s = min(1.4826 * np.nanmedian(np.abs(r[ok])), 5.0)
        new = usable & (np.abs(r) < 4 * np.hypot(s, err))
        if (new == ok).all():
            break
        ok = new
    good = ok & (err < 3)  # judged from the stars whose own errors do not hide it
    extra = np.sqrt(max(np.median(r[good] ** 2) / 0.4549 - np.median(err[good] ** 2), 0.25))
    end = min(reddest, float(np.nanmax(color[ok])))
    slope = float(f(end) - f(end - 0.1)) / 0.1 if reddest < 9 else 0.0
    return (lambda c: f(np.minimum(c, end)) + slope * np.clip(c - end, 0, 0.5)), float(extra), int(ok.sum())


def bright_stars(low=14.0, high=17.5):
    """Coefficients and errors of the stars of the larger field whose spectra are best."""
    s = pd.read_parquet(OUT / "sdss_sources.parquet").set_index("source_id")
    x = complete(pd.read_parquet(OUT / "sdss_spectra.parquet").set_index("source_id"))
    G = s.phot_g_mean_mag.reindex(x.index)
    return x[(G > low) & (G < high)]


def synthetic(x, B, seen="decam"):
    """AB magnitudes in the camera's bands, and k with its error, of each star from its spectrum."""
    T = np.array([passband(CAMERA[seen], b) for b in BANDS[seen]])
    c, e = coefficients(x)
    counts, flat = (c @ B * WAVE) @ T.T, (1 / WAVE**2 * WAVE) @ T.T  # photons, of the star and of a source of constant f_nu
    with np.errstate(invalid="ignore"):
        m = -2.5 * np.log10(counts / flat)
    return m, *from_spectra(c, e, B, T, AIR[seen])


def published():
    """Strength of the refraction per magnitude of g-i, with nothing fitted but a straight line to the predictions."""
    import sys

    sys.path.insert(0, str(HERE.parent))
    import record

    x = bright_stars()
    m, k, ke = synthetic(x, basis())
    gi = m[:, 0] - m[:, 2]
    q = np.isfinite(gi) & (gi > PUBLISHED_RANGE[0]) & (gi < PUBLISHED_RANGE[1])
    out = {}
    for j, (b, v) in enumerate(PUBLISHED.items()):
        slope = -np.polyfit(gi[q], k[q, j], 1, w=1 / np.maximum(ke[q, j], 0.5))[0]
        out[b] = dict(predicted=slope, measured=v)
        print(f"{b}: predicted {slope:.1f} mas per mag of g-i at tan z = 1, measured {v:.1f}")
    record.save("gaia/refraction_published", dict(bands=out, stars=int(q.sum()), color=PUBLISHED_RANGE, air=AIR), [OUT / "sdss_spectra.parquet", OUT / "sdss_sources.parquet"])


def color_relation(B, seen="decam"):
    """k in each band of a camera against g-i of DES, for stars that have DES colors but no spectrum: medians in steps of color, relative to g-i = 1."""
    x, n = bright_stars(14.0, 18.5), len(BANDS[seen])
    m, k, ke = synthetic(x, B)
    if seen != "decam":
        _, k, ke = synthetic(x, B, seen)
    gi, edges = m[:, 0] - m[:, 2], np.r_[-0.5, np.arange(0.2, 3.41, 0.1), 3.7, 4.2]
    ok, out = np.isfinite(gi) & (ke < 8).all(1), {"g_i": [], "k": []}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        q = ok & (gi >= lo) & (gi < hi)
        if q.sum() >= 8:
            out["g_i"].append(float(np.median(gi[q]))), out["k"].append(np.median(k[q], 0).tolist())
    g, kk = np.array(out["g_i"]), np.array(out["k"])
    zero = np.array([np.interp(1.0, g, kk[:, j]) for j in range(n)])
    # the scatter of single stars about it says how well color alone predicts refraction
    r = np.array([k[ok, j] - np.interp(gi[ok], g, kk[:, j]) for j in range(n)])
    return dict(g_i=g.tolist(), k=(kk - zero).tolist(), bands=list(BANDS[seen]), scatter=(1.4826 * np.median(np.abs(r), axis=1)).tolist(), zero=zero.tolist(), stars=int(ok.sum()))


def complete(x):
    """Sources with both halves of the spectrum."""
    return x[x.bp_coefficients.map(lambda v: v is not None and len(v) == 51) & x.rp_coefficients.map(lambda v: v is not None and len(v) == 55)]


VEGA = {"Gbp": 3552.01, "Grp": 2554.95, "G": 3228.75}  # zero points in Jy, from the SVO Filter Profile Service


def blackbodies(T, bands_k):
    """BP-RP and G-RP of blackbodies of temperatures T, and their k in each band (temperatures, bands)."""
    w = np.arange(320.0, 1100.0, 1.0)
    F = w**-5 / np.expm1(1.43877688e7 / (w * np.asarray(T, float)[:, None]))
    m = {}
    for g, zero in VEGA.items():
        x, t = np.loadtxt(HERE / "passbands" / f"GAIA3.{g}.dat").T
        t = np.interp(w, x / 10, t, left=0.0, right=0.0)
        m[g] = -2.5 * np.log10((F * t * w).sum(1) / (t / w).sum() / zero)
    inside = (w >= WAVE[0]) & (w <= WAVE[-1])
    k = refraction.chromatic_coordinate(w[inside], F[:, inside], np.array([np.interp(w[inside], WAVE, t) for t in bands_k["T"]]), **bands_k["air"])
    return m["Gbp"] - m["Grp"], m["G"] - m["Grp"], k


KNOTS = {"bp_rp": (0.7, 0.9, 1.2, 1.6, 2.0, 2.4, 2.8), "g_rp": (0.45, 0.6, 0.8, 1.0, 1.15)}
REDDEST = {"bp_rp": 3.2, "g_rp": 1.3}


def load(field):
    s = pd.read_parquet(OUT / f"{field}_sources.parquet").set_index("source_id")
    s = s[s.pmra_error.notna()]
    s["g_rp"] = s.phot_g_mean_mag - s.phot_rp_mean_mag
    noise = {"bp": 1.0857 / s.phot_bp_mean_flux_over_error, "rp": 1.0857 / s.phot_rp_mean_flux_over_error}
    s["bp_rp_err"], s["g_rp_err"] = np.hypot(noise["bp"], noise["rp"]), np.hypot(noise["rp"], 0.004)
    s["kind"] = kinds(s)
    return s, complete(pd.read_parquet(OUT / f"{field}_spectra.parquet").set_index("source_id"))


def inside(part):
    """Which sources of the larger field a part has."""
    f, (a, b, c, d), _ = PARTS[part]
    s = pd.read_parquet(OUT / f"{f}_sources.parquet")
    return f, s[s.ra.between(a, b) & s.dec.between(c, d)]


def main(part=None):
    """Relations from the stars of both fields with hardly any noise in that color; every star then gets the mean of what its two colors and its
    own spectrum say, weighted by their errors. Faint red stars have almost no blue flux, and only G-RP and the relation help them. For a ``part``
    the relations are those of the camera that sees it."""
    own = part in decam_fields.POINTINGS
    B, facts, data = basis(), {}, {f: load(f) for f in (*FIELDS, *([part] if own else []))}
    if part and not own:
        whole, sources = inside(part)
        sources.to_parquet(OUT / f"{part}_sources.parquet")
        print(f"{part}: {len(sources)} sources")
    for field in FIELDS if part is None else [part]:
        seen = "decam" if own else PARTS[part][2] if part else field
        T = np.array([passband(CAMERA[seen], b) for b in BANDS[seen]])
        K = {f: from_spectra(*coefficients(x), B, T, AIR[seen]) for f, (_, x) in data.items()}
        K = {f: [pd.DataFrame(v, data[f][1].index).reindex(data[f][0].index).to_numpy() for v in kk] for f, kk in K.items()}
        every, k_all, e_all = pd.concat([data[f][0] for f in FIELDS]), np.concatenate([K[f][0] for f in FIELDS]), np.concatenate([K[f][1] for f in FIELDS])
        if part and not own:
            (s, x), here = data[whole], data[whole][0].index.isin(sources.source_id)
            s, x, (k, ke), facts[field] = s[here].copy(), x[x.index.isin(sources.source_id)], (v[here] for v in K[whole]), {}
        else:
            (s, x), (k, ke), facts[field] = data[field], K[field], {}
        bb = blackbodies(np.geomspace(2600, 90000, 300)[::-1], dict(T=T, air=AIR[seen]))
        locus = lambda c: np.interp(c, bb[0], bb[1])  # G-RP of a blackbody of this BP-RP
        for t in (s, every):  # a white dwarf whose RP flux is far too high for its color shares its light with a neighbor or a companion
            blend = (t.kind == "dwarf") & (t.g_rp - locus(t.bp_rp) > 0.15 + 3 * np.hypot(t.g_rp_err, 0.5 * t.bp_rp_err))
            t.loc[blend, "kind"] = "blend"
        out = pd.DataFrame(dict(kind=s.kind, bp_rp=s.bp_rp, g_rp=s.g_rp, G=s.phot_g_mean_mag), index=s.index)
        for j, b in enumerate(BANDS[seen]):
            usual, prec = np.zeros(len(s)), np.zeros(len(s))  # weighted sum of the estimates, and their weights
            for name in ("star", "dwarf", "quasar"):
                for c in ("bp_rp", "g_rp") if name != "quasar" else ("bp_rp",):
                    q = (every.kind == name).to_numpy() & ((every[f"{c}_err"] < 0.03).to_numpy() | (name != "star"))
                    if name == "dwarf":
                        color = every[c].to_numpy()[q]
                        r = k_all[q, j] - np.interp(color, bb[c == "g_rp"], bb[2][:, j])
                        good = e_all[q, j] < {"g": 8, "y": 6}.get(b, 3)
                        shift, n = np.median(r[good]), int(good.sum())
                        f = lambda v, c=c, j=j, shift=shift: np.interp(v, bb[c == "g_rp"], bb[2][:, j]) + shift  # noqa: B008
                        extra = float(np.hypot(1.4826 * np.median(np.abs(r[good] - shift)), 1.0))
                        facts[field][f"{b} dwarf {c} shift"] = dict(blackbody=float(shift), n=n)
                    else:
                        f, extra, n = relation(every[c].to_numpy()[q], k_all[q, j], e_all[q, j], KNOTS[c] if name == "star" else (0.6,), reddest=REDDEST[c] if name == "star" else 9.0)
                    if name == "star" and c == "bp_rp":
                        zero = float(f(ZERO))
                    m = (s.kind == name).to_numpy() & s[c].notna().to_numpy()
                    v = s[c].to_numpy()[m]
                    err = np.minimum(np.nan_to_num(s[f"{c}_err"].to_numpy()[m], nan=1.0), 1.0)
                    slope = np.abs(f(v + 0.05) - f(v - 0.05)) / 0.1
                    w = 1 / (extra**2 + (slope * err) ** 2)
                    usual[m] += w * f(v)
                    prec[m] += w
                    facts[field][f"{b} {name} {c}"] = dict(n=n, scatter=extra, at={str(a): float(f(a)) for a in ((-0.2, 0.0, 0.3, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0) if c == "bp_rp" else (0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.5))})
            none = prec == 0  # no color at all: the average star, or its spectrum
            usual, prec = np.where(none, zero, usual / np.where(none, 1, prec)), np.where(none, 25.0**-2, prec)
            good = np.isfinite(k[:, j]) & np.isfinite(ke[:, j]) & (ke[:, j] < 20)
            w1 = np.where(good, 1 / np.maximum(np.nan_to_num(ke[:, j], nan=1e9), 0.3) ** 2, 0.0)
            out[f"k_{b}"] = (prec * usual + w1 * np.where(good, k[:, j], 0.0)) / (prec + w1) - zero
            out[f"k_{b}_err"], out[f"usual_{b}"], out[f"own_{b}"], out[f"own_{b}_err"] = np.sqrt(1 / (prec + w1)), usual - zero, k[:, j] - zero, ke[:, j]
            facts[field][f"{b} star"] = dict(zero=zero)
            for v in facts[field].values():
                if "at" in v and "zero" not in v:
                    v["at"], v["zero"] = {a: y - zero for a, y in v["at"].items()}, zero
        out.to_parquet(OUT / f"{field}_chromatic.parquet")
        facts[field]["counts"] = {n: int((s.kind == n).sum()) for n in ("star", "dwarf", "quasar", "blend")} | {"spectra": len(x), "sources": len(s)}
        print(field, facts[field]["counts"])
        for a, v in facts[field].items():
            if "at" in v:
                print(f"  {a:16s} from {v['n']:6d} spectra, scatter {v['scatter']:.1f} mas; k at " + "  ".join(f"{x}: {y:+.1f}" for x, y in v["at"].items()))
    if part:
        if not own and PARTS[part][2] != "decam":  # that of DECam is in chromatic.json
            (OUT / f"{part}_color.json").write_text(json.dumps(dict(color_relation(B, seen), star_zero=[facts[part][f"{b} star"]["zero"] for b in BANDS[seen]]), indent=1))
        return
    facts["decam color"] = r = color_relation(B)
    print("k (mas) in g, r, i, z against DES g-i, relative to g-i = 1:", {round(a, 2): np.round(b, 1).tolist() for a, b in list(zip(r["g_i"], r["k"], strict=True))[::4]}, "scatter", np.round(r["scatter"], 1))
    (OUT / "chromatic.json").write_text(json.dumps(facts, indent=1))


if __name__ == "__main__":
    published() if sys.argv[1:] == ["published"] else main(*sys.argv[1:2])
