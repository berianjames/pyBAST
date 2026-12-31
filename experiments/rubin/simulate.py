"""Ten years of Rubin visits to a real field, simulated with what Rubin has measured of itself.

The field is the one that DECam observed with exposures as short as those of Rubin (experiments/decam, FIELD=short). Real are

  the stars        place, brightness and color of every clean star to r = 23.75 in DES DR2; for those in Gaia the values, errors and correlations of DR4;
                   and the quasars that DR4 lists, which do not move
  the visits       date, band, hour angle, seeing and depth of those in g to y that the official ten-year schedule makes to this place (schedule.py)
  the turbulence   its mean correlation in 28,517 visits of Data Preview 2 (turbulence.tsv); a random curl-free field with that correlation is drawn for each
                   visit, and its strength varies from visit to visit as in Data Preview 2
  the refraction   of each star through Rubin's passbands, from its DR4 spectrum or its color (experiments/gaia/chromatic.py rubin)

The motions of the stars that Gaia does not have are drawn from the population that DECam finds in this field. A centroid has the photon noise of its visit
and 2 mas more, about what the detectors contribute in Data Preview 2. With ``shared``, a star's errors are also in part common to the visits of a night and
to those of a season, as they are in DECam's exposures of the same field. Everything a solution needs besides the priors on the objects is learned from the
simulated positions of the Gaia stars. The solutions are

  affine           each visit tied to the Gaia stars by an affine transformation; the motion of every other star fitted on its own
  pipeline         the steps and terms of Data Preview 2: transformations and motions of all stars together, a Gaussian process on what is left of each
                   visit, the motions again; no correction for refraction
  sequential       the same steps with the refraction removed
  joint            transformations, distortions and motions in one solution, refraction removed
  population       the same with the stars that Gaia does not have drawn from a population that is learned in the fit

  python experiments/rubin/simulate.py <seed> [shared]     one stack; about two minutes on 14 cores
  python experiments/rubin/simulate.py pool [shared]       all stacks together
"""

import json
import os
import sys
import time
from functools import cache
from pathlib import Path

os.environ["FIELD"] = "short"
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / x) for x in ("decam", "dense", "")]
from stacks import EPOCH, WIDE, joint, learn, reference, sequential, tie_then_fit, track_cov  # noqa: I001  sets the thread limits before numpy is loaded

import fetch
import isolate
import numpy as np
import pandas as pd
import record
from decam.run import relation
from scipy.optimize import nnls
from scipy.special import j0

from pybast import Hyper, Tie, geometry, metrics, refraction
from pybast.joint import Equations, Exposure, normal_equations
from pybast.population import AT_REST, Population, fit_population

DATA, GAIA, OUT = record.ROOT / "data" / "rubin", record.ROOT / "data" / "gaia", record.RESULTS / "rubin"
TURBULENCE = Path(__file__).resolve().parent / "turbulence.tsv"
BANDS = ("g", "r", "i", "z", "y")  # the calibrated spectra of Gaia begin at 336 nm, and do not cover the blue end of the u band
SATURATED = dict(g=16.5, r=16.5, i=16.5, z=16.0, y=14.6)  # LSST Science Book, Section 3.2, which is for 15 s and a seeing of 0.7 arcsec, and 0.75 mag fainter for 30 s
GAMMA, FLOOR, SPREAD, SEEN, LEAST = 0.039, 0.002, 0.49, 0.93, 8.0  # photon noise as in Ivezic et al. 2019, Equation 5; arcsec; spread in ln of the turbulence; share of visits in which a star is not in a gap; least S/N
FAINTEST, FAR = 23.75, 300.0
FIXED = np.diag(np.square([FAR, FAR, *AT_REST]))
STEPS, BURN = 600, 300
RANGES = ((20.8, 21.8), (21.8, 22.8), (22.8, 23.75))
INF = float("inf")
SETTINGS = dict(bands=BANDS, floor_mas=1e3 * FLOOR, spread=SPREAD, seen=SEEN, least_sn=LEAST, faintest=FAINTEST, steps=STEPS, burn=BURN, ranges=RANGES)


# --- the field ------------------------------------------------------------------------------------------------------------


@cache
def field():
    """The stars: DR4 rows where Gaia has them, magnitudes, refraction as predicted (k, mas at tan z = 1, and its error), and what each is."""
    fetch.STAR_RMAX = FAINTEST
    des, g = isolate.deep_catalog(), fetch.gaia_table()
    g = g[g.pmra_error.notna() & (g.ruwe < 1.4)].reset_index(drop=True)
    r = des.wavg_mag_psf_r.where(des.wavg_mag_psf_r.between(10, 30))
    s = des[((des.extended_class_coadd == 0) | ((des.extended_class_coadd == 1) & (des.extended_class_wavg == 0))) & (r < FAINTEST) & (des[["flags_r", "flags_i"]].max(axis=1) < 4)].reset_index()
    cs, cg, _, _ = fetch.colours(g, des, s)
    far = isolate.cKDTree(fetch.plane(*fetch.at_epoch(g, 57200.0))).query(fetch.plane(s.alphawin_j2000, s.deltawin_j2000))[0] > 1.0  # not in Gaia
    t = pd.concat([pd.concat([g[["source_id", "ra", "dec"]].rename(columns=dict(source_id="star")), cg], axis=1), cs[far].assign(star=-s.coadd_object_id[far], ra=s.alphawin_j2000[far], dec=s.deltawin_j2000[far])], ignore_index=True).set_index("star")
    t = t[t.ra.between(*fetch.BOX[:2]) & t.dec.between(*fetch.BOX[2:]) & np.isfinite(t[["g", "r", "i", "z", "color"]]).all(axis=1)]
    t = t[isolate.judge(t[["ra", "dec"]], des)[0].clean.to_numpy()]
    t["y"] = t.z - 0.45 * (t.i - t.z)
    c, rel = pd.read_parquet(GAIA / "rubin_chromatic.parquet").reindex(t.index), json.load(open(GAIA / "rubin_color.json"))
    k, err = np.zeros((len(t), len(BANDS))), np.zeros((len(t), len(BANDS)))
    for j, b in enumerate(BANDS):  # from the spectrum where there is one, else from g-i; both relative to a star of g-i = 1
        own, e = (c[f"k_{b}"] + rel["star_zero"][j] - rel["zero"][j]).to_numpy(), c[f"k_{b}_err"].to_numpy()
        has = np.isfinite(own) & (e < 10)
        k[:, j], err[:, j] = np.where(has, own, relation(t.color.to_numpy(), np.array(rel["g_i"]), np.array(rel["k"])[:, j])), np.where(has, e, rel["scatter"][j])
    q = g.set_index("source_id").reindex(t.index)
    known = (t.index > 0) & (c.kind != "quasar").to_numpy()
    cov = np.tile(WIDE, (len(t), 1, 1))
    cov[t.index > 0] = geometry.gaia_covariance({a: v[t.index > 0].to_numpy() for a, v in q.items() if v.dtype.kind == "f" or a == "ra"})
    dr4 = np.where(known[:, None], np.c_[np.zeros((len(t), 2)), q[["parallax", "pmra", "pmdec"]].to_numpy(float)], 0.0)
    return dict(ra=t.ra.to_numpy(), dec=t.dec.to_numpy(), mag=t[list(BANDS)].to_numpy(), r=t.r.to_numpy(), gi=np.clip(t.color.to_numpy(), -0.5, 3.6), k=k, k_err=err, known=known, quasar=(c.kind == "quasar").to_numpy(), cov=cov, dr4=dr4)


def population():
    q = record.load("short/whole")["rounds"][-1]["population"]
    return Population(np.array(q["mean"], float), np.array(q["cov"], float), np.array(q["slope"], float), float(q["dof"]), tuple(map(float, q["pivot"])))


@cache
def measured_turbulence(waves=300):
    """Wave numbers (per arcsec) and amplitudes (arcsec) of plane waves k cos(k x) that add up to the measured mean correlation of the E mode."""
    sep, e, _ = np.loadtxt(TURBULENCE).T
    r, k = sep, np.geomspace(2 * np.pi / 3.0, 2 * np.pi / 0.02, waves)  # deg, per degree
    J = j0(np.outer(r, k))
    a2 = nnls(np.vstack([J, 0.3 * np.diff(np.eye(waves), 2, axis=0)]), np.r_[e, np.zeros(waves - 2)])[0]  # a smooth spectrum that is nowhere negative
    return k / 3600, np.sqrt(2 * a2) / 1e3


def screen(rng, waves):
    """One visit's displacement field, curl-free, as a function of position; its strength is lognormal with the measured mean square."""
    k, a = waves
    th, ph, f = rng.uniform(0, 2 * np.pi, len(k)), rng.uniform(0, 2 * np.pi, len(k)), np.exp(SPREAD * rng.normal() - SPREAD**2)
    u = np.c_[np.cos(th), np.sin(th)]
    return lambda x: (f * a * np.cos(x @ (k[:, None] * u).T + ph)) @ u


# --- one stack ------------------------------------------------------------------------------------------------------------


def centroid(m, visit):
    """Photon noise of a centroid (arcsec) for PSF photometry, and the S/N."""
    x = 10 ** (0.4 * (m - visit.m5))
    noise = np.sqrt((0.04 - GAMMA) * x + GAMMA * x**2)
    return 0.6 * visit.fwhm * noise, 1 / noise


def simulate(d, visits, rng, shared=None):
    """Positions relative to a fixed place (y), with the refraction still in them (y_air), and the truth. shared: the noise model of a real stack."""
    n, P, waves = len(d["ra"]), population(), measured_turbulence()
    truth = d["dr4"] + np.einsum("nij,nj->ni", np.linalg.cholesky(d["cov"]), rng.normal(size=(n, 5)))
    beyond = ~d["known"] & ~d["quasar"]
    truth[beyond] = np.c_[rng.normal(0, 30, (beyond.sum(), 2)), P.draw(d["r"][beyond], d["gi"][beyond], rng)]
    truth[d["quasar"], 2:] = 0
    k = d["k"] + d["k_err"] * rng.normal(size=d["k"].shape)
    ra0, dec0 = fetch.CENTER
    p = geometry.project(d["ra"], d["dec"], ra0, dec0)
    typical = np.array([np.median([centroid(d["mag"][i, BANDS.index(v.band)], v)[0] for v in visits.itertuples()][::7]) for i in range(n)]) * 1e3 if shared else None
    season = np.r_[0, np.cumsum(np.diff(visits.mjd) > 60)]
    slow, night = {}, {}
    out = []
    for i, v in enumerate(visits.itertuples()):
        b = BANDS.index(v.band)
        sd, sn = centroid(d["mag"][:, b], v)
        s = np.flatnonzero((rng.random(n) < SEEN) & (sn > LEAST) & (d["mag"][:, b] > SATURATED[v.band]))
        A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(len(s), v.mjd), EPOCH)
        plate = np.c_[np.ones(len(s)), p[s] / 300] @ (rng.normal(size=(3, 2)) * [[0.05], [0.02], [0.02]])
        bend = screen(rng, waves)
        y = np.einsum("nij,nj->ni", A, truth[s]) / 1e3 - bend(p[s]) - plate + rng.normal(size=(len(s), 2)) * np.hypot(sd[s], FLOOR)[:, None]
        if shared:
            sb = shared.frac * typical
            if season[i] not in slow:
                slow[season[i]] = rng.normal(size=(n, 2)) * shared.season(sb)[:, None]
            if v.night not in night:
                night[v.night] = rng.normal(size=(n, 2)) * sb[:, None]
            y += (slow[season[i]] + night[v.night])[s] / 1e3
        z = 1e-3 * refraction.toward_zenith(v.tanz, v.q)
        air = k[s, b][:, None] * z
        Sm, Sk = (sd[s] ** 2)[:, None, None] * np.eye(2), (d["k_err"][s, b] ** 2)[:, None, None] * np.outer(z, z)
        out.append(dict(star=s, p=p[s], y=y + air - d["k"][s, b][:, None] * z, y_air=y + air, S=Sm + Sk, Sm=Sm, mjd=v.mjd, frame=(bend, plate_of(plate, p[s])), group=int(season[i]), block=int(v.night)))
    return out, truth


def plate_of(plate, p):
    """The affine transformation behind these offsets, as a function of position."""
    c = np.linalg.lstsq(np.c_[np.ones(len(p)), p / 300], plate, rcond=None)[0]
    return lambda x: np.c_[np.ones(len(x)), x / 300] @ c


def about_tracks(ex, d, raw=False):
    """The same positions relative to the DR4 tracks of the Gaia stars, as experiments/dense/stacks.py wants them."""
    out = []
    for e in ex:
        A = geometry.motion_design(d["ra"][e["star"]], d["dec"][e["star"]], np.full(len(e["star"]), e["mjd"]), EPOCH)
        out.append(dict({k: v for k, v in e.items() if k not in ("frame", "y_air", "Sm")}, y=e["y_air" if raw else "y"] - np.einsum("nij,nj->ni", A, d["dr4"][e["star"]]) / 1e3, S=e["Sm" if raw else "S"]))
    return out


def registration(ex, tracks, d, truth, prior, plain, h, res, rng, n=12):
    """How far a galaxy at a random place would be off in each visit, if the visit were registered by each method: rms per axis, and rms along the
    direction in which it is largest and across (mas). "at rest" puts all stars where they were on average in the first year."""
    err = {m: [] for m in ("at rest", "affine", "from Gaia stars", "joint")}
    par, cov = res["joint"]
    first = np.mean([e["mjd"] for e in ex if e["mjd"] < ex[0]["mjd"] + 365.25])
    for e, t in zip(ex, tracks, strict=True):
        x = rng.uniform(e["p"].min(0), e["p"].max(0), (n, 2))
        true = e["frame"][0](x) + e["frame"][1](x)
        p, u, S, _, _ = reference(t, d["ra"], d["dec"], prior, d["known"])
        for m, hh in (("affine", plain), ("from Gaia stars", h)):
            err[m].append(Tie(p, u, S, hh).predict(x)[0] - true)
        A, A0 = (geometry.motion_design(d["ra"][t["star"]], d["dec"][t["star"]], np.full(len(t["star"]), day), EPOCH) for day in (t["mjd"], first))
        err["at rest"].append(Tie(t["p"], np.einsum("nij,nj->ni", A0, truth[t["star"]] * [1, 1, 0, 1, 1]) / 1e3 - e["y"], t["S"], h).predict(x)[0] - true)
        err["joint"].append(Tie(t["p"], np.einsum("nij,nj->ni", A, par[t["star"]]) / 1e3 - t["y"], t["S"] + track_cov(t, d["ra"], d["dec"], cov, t["star"]), h).predict(x)[0] - true)
    out = {}
    for m, v in err.items():
        v = 1e3 * np.concatenate(v)
        w = np.linalg.eigvalsh(v.T @ v / len(v))
        out[m] = dict(rms=np.sqrt(w.mean()), across=np.sqrt(w[0]), along=np.sqrt(w[1]))
    return out


def score(par, cov, truth, stars, gi):
    """Errors of the parallaxes and motions of these stars, their error ratios, and how the parallax error depends on color."""
    e, C = (par - truth)[stars], cov[stars]
    ok = np.isfinite(e).all(1)
    e, C, c = e[ok], C[ok], gi[stars][ok]
    whole = np.linalg.solve(np.linalg.cholesky(C), e[..., None])[..., 0]
    w = 1 / C[:, 2, 2]
    x = c - np.average(c, weights=w)
    return dict(n=len(e), pm2=float(np.mean(e[:, 3:] ** 2)), px2=float(np.mean(e[:, 2] ** 2)), pm_z2=float(np.mean(metrics.whiten(e[:, 3:], C[:, 3:, 3:]) ** 2)), px_z2=float(np.mean(e[:, 2] ** 2 / C[:, 2, 2])), all_z2=float(np.mean(whole**2)),
                pm_quoted2=float(np.mean(C[:, [3, 4], [3, 4]])), px_quoted2=float(np.mean(C[:, 2, 2])), px_slope=float((w * x * e[:, 2]).sum() / (w * x * x).sum()), pm_mean=e[:, 3:].mean(0).tolist(), px_mean=float(np.average(e[:, 2], weights=w)))


def main(seed=1, shared=False):
    t0, rng, d = time.time(), np.random.default_rng([31, seed]), field()
    say = lambda text: print(f"{text} [{time.time() - t0:.0f} s]", flush=True)
    visits = pd.read_parquet(DATA / "visits.parquet")
    visits = visits[visits.band.isin(BANDS)].sort_values("mjd").reset_index(drop=True)
    noise = None
    if shared:
        from noise import Noise

        noise = Noise(**{k: float(v) for k, v in record.load("short/motions")["noise"].items()})
    ex, truth = simulate(d, visits, rng, noise)
    ra, dec, known = d["ra"], d["dec"], d["known"]
    say(f"{known.sum()} Gaia stars, {d['quasar'].sum()} quasars, {(~known & ~d['quasar']).sum()} fainter stars, {len(ex)} visits, {np.median([len(e['star']) for e in ex]):.0f} stars and {np.median([known[e['star']].sum() for e in ex]):.0f} Gaia stars in each")
    prior = np.where(known[:, None, None], d["cov"], WIDE)
    good, raw = about_tracks(ex, d), about_tracks(ex, d, raw=True)
    start = Hyper(amp=(0.013, 0.013), scale=(300.0, 300.0), jitter=(0.003, 0.003), amp_spread=0.5, plate_sd=(INF, INF), p_out=0.0, family="curlfree")
    res, hyper = {}, {}
    for name, E in (("good", good), ("raw", raw)):
        h = learn(E, ra, dec, prior, known, start, ("amp", "scale", "jitter", "amp_spread"), n=40, robust=False, max_stars=100)
        hyper[name] = h, learn(E, ra, dec, prior, known, h.without_distortion(), ("jitter",), n=40, robust=False, max_stars=100)
        say(f"{name}: {h}")
    h, plain = hyper["good"]
    # the solutions about the DR4 tracks; what is wanted are motions about a fixed place
    *res["affine"], _ = tie_then_fit(good, ra, dec, prior, known, plain)
    *_, amps = tie_then_fit(good, ra, dec, prior, known, h)
    res["pipeline"] = sequential(raw, ra, dec, prior, *hyper["raw"])
    say("affine, pipeline")
    res["sequential"] = sequential(good, ra, dec, prior, h, plain)
    res["joint"] = joint(good, ra, dec, prior, h, amps)
    say("sequential, joint")
    off = registration(ex, good, d, truth, prior, plain, h, res, rng)
    say("registration of a visit at a random place, rms per axis (mas): " + "  ".join(f"{m} {v['rms']:.1f}" for m, v in off.items()))
    res = {m: (p + d["dr4"], c) for m, (p, c) in res.items()}
    eq = normal_equations(ra, dec, [Exposure(e["star"], e["p"], e["y"], e["S"], e["mjd"], h, amp=a) for e, a in zip(ex, amps, strict=True)], EPOCH)
    eq = Equations(eq.info, eq.rhs, eq.n, eq.q, None, None)
    drawn = ~known & ~d["quasar"]
    f = fit_population(eq, d["dr4"], np.where(d["quasar"][:, None, None], FIXED, prior), drawn, d["r"], d["gi"], (d["dr4"][known][:, 2:], d["cov"][known][:, 2:, 2:], d["r"][known], d["gi"][known]), steps=STEPS, burn=BURN, seed=seed)
    res["population"] = f.par, f.cov
    say("population")
    table = {f"{lo}-{hi}": {m: score(p, c, truth, np.flatnonzero(drawn & (d["r"] >= lo) & (d["r"] < hi)), d["gi"]) for m, (p, c) in res.items()} for lo, hi in RANGES}
    table["all"] = {m: score(p, c, truth, np.flatnonzero(drawn & (d["r"] < 22.8)), d["gi"]) for m, (p, c) in res.items()}
    for g, row in table.items():
        print(f"r = {g}: rms error of proper motion (mas/yr) and parallax (mas), error ratios, parallax error per mag of g-i")
        for m, v in row.items():
            print(f"  {m:11s} {v['n']:4d}  {v['pm2'] ** 0.5:6.3f} {v['px2'] ** 0.5:6.3f}   {v['pm_z2'] ** 0.5:5.2f} {v['px_z2'] ** 0.5:5.2f} {v['all_z2'] ** 0.5:5.2f}   {v['px_slope']:+.3f}")
    record.save(f"rubin/stack{'_shared' if shared else ''}_{seed}", dict(seed=seed, shared=shared, known=int(known.sum()), quasars=int(d["quasar"].sum()), faint=int(drawn.sum()), visits=len(ex), stars_per_visit=np.median([len(e["star"]) for e in ex]), known_per_visit=np.median([known[e["star"]].sum() for e in ex]), registration=off, hyper=repr(h), table=table),
                [DATA / "visits.parquet", TURBULENCE, GAIA / "rubin_chromatic.parquet", GAIA / "short_sources.parquet"], SETTINGS)


def pooled(shared=False):
    """All stacks together: root mean squares over all their stars, and standard errors from the scatter between stacks."""
    name = "stack_shared" if shared else "stack"
    files = sorted(p for p in OUT.glob(f"{name}_*.json") if p.stem.removeprefix(f"{name}_").isdigit())
    D = [record.load(f"rubin/{f.stem}") for f in files]
    mean = lambda k: float(np.mean([d[k] for d in D]))
    out = dict(stacks=len(D), shared=shared, visits=D[0]["visits"], known=mean("known"), quasars=mean("quasars"), faint=mean("faint"), stars_per_visit=mean("stars_per_visit"), known_per_visit=mean("known_per_visit"), registration={}, table={})
    for m in D[0]["registration"]:
        v = np.array([[d["registration"][m][k] for k in ("rms", "along", "across")] for d in D], float)
        out["registration"][m] = dict(zip(("rms", "along", "across"), np.sqrt((v**2).mean(0)), strict=True)) | dict(rms_se=v[:, 0].std(ddof=1) / len(D) ** 0.5)
    for g in D[0]["table"]:
        for m in D[0]["table"][g]:
            r = [d["table"][g][m] for d in D]
            n, row = np.array([x["n"] for x in r], float), {}
            for k in ("pm2", "px2", "pm_z2", "px_z2", "all_z2", "pm_quoted2", "px_quoted2"):
                v = np.array([x[k] for x in r], float)
                row[k.removesuffix("2").rstrip("_")] = np.sqrt((n * v).sum() / n.sum())
                row[k.removesuffix("2").rstrip("_") + "_se"] = np.sqrt(v).std(ddof=1) / len(D) ** 0.5
            v = np.array([x["px_slope"] for x in r], float)
            row |= dict(px_slope=v.mean(), px_slope_rms=np.sqrt((v**2).mean()), px_slope_se=v.std(ddof=1) / len(D) ** 0.5, n=int(n.sum()))
            for k in ("pm2", "px2"):  # relative to the joint solution of the same stack
                v = np.sqrt([float(x[k]) / float(d["table"][g]["joint"][k]) for x, d in zip(r, D, strict=True)])
                row[k[:2] + "_over"], row[k[:2] + "_over_se"] = v.mean(), v.std(ddof=1) / len(D) ** 0.5
            out["table"].setdefault(g, {})[m] = row
    print(f"{len(D)} stacks; registration of a visit at a random place (mas per axis): " + "  ".join(f"{m} {v['rms']:.1f}" for m, v in out["registration"].items()))
    for g, row in out["table"].items():
        print(f"r = {g}: proper motion (mas/yr), parallax (mas), ratios, all five, parallax error per mag of g-i")
        for m, v in row.items():
            print(f"  {m:11s} {v['pm']:6.3f}±{v['pm_se']:.3f} {v['px']:6.3f}±{v['px_se']:.3f}   {v['pm_z']:.2f} {v['px_z']:.2f} {v['all_z']:.2f}±{v['all_z_se']:.2f}   {v['px_slope']:+.2f}±{v['px_slope_se']:.2f}   over joint {v['pm_over']:.2f} {v['px_over']:.2f}")
    record.save(f"rubin/{name}s", out, files, SETTINGS)


if __name__ == "__main__":
    if sys.argv[1] == "pool":
        pooled("shared" in sys.argv[2:])
    else:
        main(int(sys.argv[1]), "shared" in sys.argv[2:])
