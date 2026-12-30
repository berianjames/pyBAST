"""The complete DECam stack as one fit: every exposure, every object, and the population that the faint stars are drawn from.

run.py solves the stack with a wide prior for each star that Gaia does not have. Here these stars are drawn from a population that is learned in the same fit
(pybast.population), quasars are at rest, and the noise of every star is estimated again from what the fit leaves over. So is the shift with brightness,
which run.py learns from Gaia stars alone: most stars of the stack are fainter than those. hidden.py asks the same of two to 17 occasions; this is all of them.

  python experiments/decam/whole.py turns     the fit made in turns: objects and population, the shift with brightness, each star's noise, and again.
                                              Motions of the withheld stars against DR4, what the population adds for stars that Gaia does not have, and
                                              the parallaxes with and without the shift
  python experiments/decam/whole.py known     how many stars with a Gaia motion does the stack need? DR4 hidden from all but K, four treatments of the others
  python experiments/decam/whole.py simulated the same with simulated positions on the same exposures. Their true motions are known, for faint stars as well
  python experiments/decam/whole.py quasars   are the quasars at rest? Their motions when they are free and the Gaia stars hold the frame; and by how much the
                                              frame is off when the quasars alone hold it

``turns`` keeps the equations of the stack in whole.pkl beside the data, for ``known``, and the shift with brightness in hyper.pkl, for hidden.py.
"""

import pickle
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hidden as H  # noqa: I001  sets the thread limits before numpy is loaded

import numpy as np
import record
from stacks import EPOCH, _one_tie, _own_noise, against_tracks, by_star, effective, white

from pybast import geometry, kernels, metrics, refraction
from pybast.joint import Equations, Exposure, normal_equations
from pybast.population import Population
from pybast.tie import _basis

D = H.D
KEPT = D.DATA / "whole.pkl"
ROUNDS, DRAWS, KS, HOW = 3, 12, (0, 1, 3, 5, 10, 20, 40), ("left out", "at rest", "wide", "learned")
SIMULATIONS, SIMULATED = 12, (0, 5, 40)
SETTINGS = dict(rounds=ROUNDS, draws=DRAWS, simulations=SIMULATIONS, steps=H.STEPS, burn=H.BURN, limit=H.LIMIT)
BRIGHT, FAINT = 19.0, ((20, 22), (22, 23), (23, 24))  # limit in G of the withheld stars; ranges in r of the stars that Gaia does not have


@cache
def stack(shared="shared, all stars"):
    """The stack of hidden.py, all exposures, with positions relative to a fixed place on the sky, without objects that are no references; and the
    solution of run.py, whose noise is the starting point. ``shared``: which shared terms are taken out of the positions."""
    d, X = H.field(shared), pickle.load(open(D.DATA / "solution.pkl", "rb"))
    ex = []
    for e, drop in zip(d["exposures"], X["drop"], strict=True):
        k = d["used"][e["star"]]
        s = e["star"][k]
        A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(len(s), e["mjd"]), EPOCH)
        ex.append(dict(star=s, p=e["p"][k], y=e["y"][k] + np.einsum("nij,nj->ni", A, d["dr4"][s]) / 1e3, S=e["S"][k], extra=e["extra"][k], mjd=e["mjd"], block=e["block"], group=e["group"], drop=drop[k],
                       tilt=D.brightness(D.own_error(e)[k])[:, None, :] * refraction.toward_zenith(e["tanz"], e["q"])[None, :, None]))
    return d, ex, X


def amplitudes(d, X):
    """How strong the distortion of each exposure is, from the Gaia stars that the solution knows."""
    used, hh = effective(d["exposures"], d["h"], *X["stars"])
    with Pool(D.WORKERS) as p:
        return [r[1] for r in p.map(_one_tie, [(e, white(r, d["h"]), d["ra"], d["dec"], d["prior"], X["known"], hh) for e, r in zip(used, d["exposures"], strict=True)], chunksize=8)]


def equations(d, ex, amps, noise, scale, block_sd, members=None, threads=8, tilt=False):
    """Plate terms, distortions and the stars' seasonal offsets integrated out. With ``members`` only these stars are used and numbered, and their
    indices are returned as well. With ``tilt`` the shift with brightness is an unknown of the stack, and the equations are not reduced."""
    used, hh = effective(ex, d["h"], scale, block_sd)
    index = np.arange(len(d["r"])) if members is None else np.flatnonzero(members)
    new = np.full(len(d["r"]), -1)
    new[index] = np.arange(len(index))
    out = []
    for e, a in zip(used, amps, strict=True):
        k = ~e["drop"] & (new[e["star"]] >= 0)
        if k.sum() > 2:
            out.append(Exposure(new[e["star"][k]], e["p"][k], e["y"][k], e["S"][k], e["mjd"], hh, amp=a, group=e["group"], extra=e["extra"][k], common=e["tilt"][k] if tilt else None))
    eq = normal_equations(d["ra"][index], d["dec"][index], out, EPOCH, threads=threads, group_sd=noise.season(block_sd[index]))
    return (eq if tilt else eq.reduced()), index


def known_stars(d, K, seed):
    """K of the Gaia stars that the solution may know, or all of them."""
    every = np.flatnonzero(d["usable"] & ~d["quasar"])
    known = np.zeros(len(d["r"]), bool)
    known[every if K == "all" else np.random.default_rng([K, seed]).permutation(every)[:K]] = True
    return known


def solve(d, ex, eq, extra, known, how, seed=0, **steps):
    """As in hidden.py. To leave stars out takes equations of its own; ``extra`` is what they need."""
    if how == "left out":
        small, index = equations(d, ex, *extra, members=(known | d["target"]) & d["used"], threads=1)
        sub = {k: d[k][index] for k in ("target", "quasar", "dr4", "prior_gaia")}
        par, cov = np.full((len(known), 5), np.nan), np.full((len(known), 5, 5), np.nan)
        par[index], cov[index], _ = H.solve(sub, None, small, known[index], "wide", seed)
        return par, cov, None
    if steps:
        old, (H.STEPS, H.BURN) = (H.STEPS, H.BURN), (steps["steps"], steps["burn"])
        try:
            return H.solve(d, None, eq, known, how, seed)
        finally:
            H.STEPS, H.BURN = old
    return H.solve(d, None, eq, known, how, seed)


def score(rows, resample=1000):
    """rms error per axis of the proper motions and error ratio, over draws and stars. The same stars come back in every draw, so standard errors come from
    resampling the stars. rows: (star, error (2,), covariance (2, 2)); differences beyond LIMIT predicted errors are left out, unless all stars are at rest."""
    s, e, C = (np.array(v) for v in zip(*[r[:3] for r in rows], strict=True))
    q = (metrics.whiten(e, C) ** 2).mean(1)
    k = q < (np.inf if rows[0][3] == "at rest" else H.LIMIT**2)
    ids, i = np.unique(s[k], return_inverse=True)
    n, z2, e2 = (np.bincount(i, x) for x in (np.ones(k.sum()), q[k], (e[k] ** 2).mean(1)))
    w = np.random.default_rng(0).integers(0, len(ids), (resample, len(ids)))
    x = metrics.effective_error(e[k], C[k])
    return dict(rms=np.sqrt(e2.sum() / n.sum()), rms_se=np.sqrt(e2[w].sum(1) / n[w].sum(1)).std(), ratio=np.sqrt(z2.sum() / n.sum()), ratio_se=np.sqrt(z2[w].sum(1) / n[w].sum(1)).std(), quoted=np.sqrt(np.median(np.einsum("nii->n", C[k]) / 2)), effective=x["effective"], n=int(k.sum()), stars=len(ids), beyond=int((~k).sum()))


def motions(d, par, cov, stars, how, truth=None):
    """Rows for score: fitted minus true motion of these stars, with the error of the truth in the covariance if it has one."""
    C = cov[stars][:, 3:, 3:] + (d["motion_cov"][stars][:, 3:, 3:] if truth is None else 0)
    e = (par - (d["motion"] if truth is None else truth))[stars][:, 3:]
    return [(s, *x, how) for s, *x in zip(stars, e, C, strict=True)]


def groups(d, faint):
    """Which stars are judged together: withheld ones by brightness, and those without a Gaia motion."""
    out = {"withheld": np.flatnonzero(d["target"] & (d["G"] < BRIGHT)), "withheld, all": np.flatnonzero(d["target"])}
    if faint:
        out |= {f"{lo}-{hi}": np.flatnonzero(d["used"] & ~d["gaia"] & (d["r"] >= lo) & (d["r"] < hi)) for lo, hi in FAINT}
    return {g: k for g, k in out.items() if len(k)}


def wide_prior(d, known):
    """What is known of the objects before anything is said about the population."""
    cov = np.where(known[:, None, None], d["prior_gaia"], H.WIDE)
    return np.where(known[:, None], d["dr4"], 0.0), np.where(d["quasar"][:, None, None], H.FIXED, cov)


def parallaxes(d, par, cov):
    """Mean parallax by magnitude, minus that of DR4 for the withheld stars."""
    out, sd = {}, np.sqrt(cov[:, 2, 2])
    none = d["used"] & ~d["gaia"] & ~d["quasar"] & (sd < 4.5)
    for name, k, x, truth in [(f"G {lo}-{hi}", d["target"] & (d["G"] >= lo) & (d["G"] < hi), d["dr4"], True) for lo, hi in ((15, 19), (19, 20), (20, 21.5))] + [(f"r {lo}-{hi}", none & (d["r"] >= lo) & (d["r"] < hi), np.zeros_like(d["dr4"]), False) for lo, hi in ((21, 22), (22, 23), (23, 24.5))]:
        if not k.any():  # the short exposures do not go as deep
            continue
        v = cov[k, 2, 2] + (d["motion_cov"][k, 2, 2] if truth else 1.0)  # the last: how much the parallaxes of such stars differ
        e, w = par[k, 2] - x[k, 2], 1 / v
        out[name] = dict(mean=np.average(e, weights=w), mean_se=w.sum() ** -0.5, n=int(k.sum()), mag=np.mean(d["r"][k])) | (dict(ratio=np.sqrt(np.mean(e**2 / v))) if truth else {})
    return out


def turns():
    d, ex, X = stack("shared")
    N, h, ra, dec, shared = X["hyper"][f"{D.FAMILY} noise"], d["h"], d["ra"], d["dec"], X["hyper"]["shared"]
    amps, known, first = amplitudes(d, X), known_stars(d, "all", 0), D.Shared("bands").tilt
    at, prior = first + np.arange(len(D.TILT) - 1), wide_prior(d, known)
    (scale, block_sd), rounds, before, gaia = (v.copy() for v in X["stars"]), [], None, shared[0][at].copy()
    # the parallaxes if the shift with brightness is left out, or taken from the Gaia stars alone
    px, y0 = {}, [e["y"] for e in ex]
    for name, back in (("left out", 1.0), ("from Gaia stars", 0.0)):
        eq, _ = equations(d, [dict(e, y=y + back * e["tilt"] @ gaia / 1e3) for e, y in zip(ex, y0, strict=True)], amps, N, scale, block_sd)
        px[name] = parallaxes(d, *solve(d, ex, eq, None, known, "wide")[:2])
    tilt = gaia.copy()
    for it in range(ROUNDS):
        full, _ = equations(d, ex, amps, N, scale, block_sd, tilt=True)
        c, V = full.common_terms(*prior)
        eq = full.reduced()
        par, cov, f = solve(d, ex, eq, None, known, "learned", it, steps=800, burn=400)
        P, seen = f.population, d["used"] & (np.sqrt(cov[:, 3, 3]) < 20)
        step = np.nan if before is None else np.sqrt(np.mean((par - before)[seen][:, 3:] ** 2 / np.einsum("nii->ni", cov)[seen][:, 3:]))
        rounds.append(dict(population=dict(vars(P), pivot=list(P.pivot)), se=dict(mean=f.samples["mean"].std(0), slope=f.samples["slope"].std(0), dof=f.samples["dof"].std()), moved=step, left_out=int(sum(e["drop"].sum() for e in ex)), tilt=tilt + c, tilt_se=np.sqrt(np.diag(V)), tilt_chi2=c @ np.linalg.solve(V, c)))
        print(f"round {it + 1}: {P}\n  shift with brightness " + "  ".join(f"{a:.0f}: {v:+.1f}±{e:.1f}" for a, v, e in zip(np.delete(D.TILT, D.TILT_ZERO), tilt + c, np.sqrt(np.diag(V)), strict=True)) + f"; changed by chi2 = {rounds[-1]['tilt_chi2']:.0f}\n  motions moved by {step:.2f} of their errors (rms); {rounds[-1]['left_out']} detections left out", flush=True)
        before, tilt = par, tilt + c
        for e in ex:
            e["y"] = e["y"] - e["tilt"] @ c / 1e3
        if it < ROUNDS - 1:  # the noise of every star again, from what this fit leaves over
            used, hh = effective(ex, h, scale, block_sd)
            S = by_star(against_tracks(used, hh, ex, h, ra, dec, par, cov, [e["drop"] for e in ex]))
            with Pool(D.WORKERS) as p:
                Q = p.map(_own_noise, [(*S[s][:5], par[s], ra[s], dec[s], N.frac, N.spread) for s in S], chunksize=4)
            for s, (a, c, keep) in zip(S, Q, strict=True):
                scale[s], block_sd[s] = a, c
                for i, j in zip(S[s][5][~keep], S[s][6][~keep], strict=True):
                    ex[i]["drop"][j] = True
    px["from all stars"] = parallaxes(d, *solve(d, ex, eq, None, known, "wide")[:2])
    for name, row in px.items():
        print(f"parallaxes, shift {name}: " + "  ".join(f"{k}: {v['mean']:+.2f}±{v['mean_se']:.2f}" for k, v in row.items()))
    # from here on the shift is known
    K = pickle.load(open(D.DATA / "hyper.pkl", "rb"))
    theta, C = shared[0].copy(), shared[1].copy()
    theta[at], C[np.ix_(at, at)] = tilt, V
    K["shared, all stars"] = theta, C
    pickle.dump(K, open(D.DATA / "hyper.pkl", "wb"))
    last, _ = equations(d, ex, amps, N, scale, block_sd)
    pickle.dump(dict(info=last.info, rhs=last.rhs, n=last.n, amps=amps, noise=N, scale=scale, block_sd=block_sd, drop=[e["drop"] for e in ex]), open(KEPT, "wb"))
    out, G = {}, groups(d, False)
    for how in ("wide", "learned"):
        p_, c_ = (par, cov) if how == "learned" else solve(d, ex, eq, None, known, how)[:2]
        sd = np.sqrt((c_[:, 3, 3] + c_[:, 4, 4]) / 2)
        out[how] = dict({g: score(motions(d, p_, c_, k, how)) for g, k in G.items()}, faint={f"{lo}-{hi}": dict(error=np.median(sd[k]), n=int(k.sum())) for lo, hi in FAINT for k in [d["used"] & ~d["gaia"] & (d["r"] >= lo) & (d["r"] < hi)] if k.any()})
        print(f"{how:8s} " + "  ".join(f"{g}: {v['rms']:.2f}±{v['rms_se']:.2f} mas/yr, ratio {v['ratio']:.2f}±{v['ratio_se']:.2f}" for g, v in out[how].items() if g != "faint") + "  predicted errors " + str({g: round(float(v["error"]), 2) for g, v in out[how]["faint"].items()}))
    # the population against the motions of DR4 that it was not told
    from scipy.stats import f as F

    k = d["target"]
    m, C = P.moments(d["r"], d["gi"])
    r = (d["dr4"][:, 2:] - m)[k][:, 1:]
    u = F.cdf(np.einsum("ni,nij,nj->n", r, np.linalg.inv(C[k][:, 1:, 1:]), r) / 2, 2, P.dof)
    inside = dict(n=int(k.sum()), half=np.mean(u < 0.5), inner=np.mean(u < 0.6827))
    print("withheld motions in the central half and 68% of the population:", inside)
    # for a figure: every star's motion, and the population's
    shown = d["used"] & ~d["quasar"]
    mag = np.arange(16, 24.01, 0.25)
    speed = lambda c, v: np.percentile(np.hypot(*P.draw(np.full(20000, v), c, np.random.default_rng(1))[:, 1:].T), [15.87, 50, 84.13])
    stars = dict(r=d["r"][shown], g_i=d["gi"][shown], speed=np.hypot(*par[shown][:, 3:].T), err=np.sqrt((cov[shown][:, 3, 3] + cov[shown][:, 4, 4]) / 2), gaia=d["gaia"][shown])
    record.save(f"{D.RESULTS}/whole", dict(rounds=rounds, methods=out, inside=inside, parallax=px, tilt=dict(error=np.delete(D.TILT, D.TILT_ZERO), zero=D.TILT[D.TILT_ZERO], gaia=gaia, gaia_se=np.sqrt(np.diag(shared[1])[at]), all=tilt, all_se=np.sqrt(np.diag(V))), known=int(known.sum()), quasars=int((d["quasar"] & d["used"]).sum()), drawn=int((d["used"] & ~known & ~d["target"] & ~d["quasar"]).sum()), exposures=len(ex), detections=int(sum((~e["drop"]).sum() for e in ex)), occasions=len({e["block"] for e in ex}), stars=stars, mag=mag, curve={str(c): np.array([speed(c, v) for v in mag]).T for c in (0.6, 2.6)}), INPUTS, SETTINGS)


@cache
def kept():
    """What ``turns`` left: the stack with its last noise, and its equations."""
    d, ex, _ = stack()
    Y = pickle.load(open(KEPT, "rb"))
    for e, k in zip(ex, Y["drop"], strict=True):
        e["drop"] = k
    return d, ex, Equations(Y["info"], Y["rhs"], Y["n"], 5, None, None), (Y["amps"], Y["noise"], Y["scale"], Y["block_sd"])


def _known(a):
    K, seed = a
    d, ex, eq, extra = kept()
    known, out = known_stars(d, K, seed), []
    for how in HOW:
        if K == 0 and how != "learned":
            continue
        par, cov, _ = solve(d, ex, eq, extra, known, how, seed)
        out += [(str(K), how, g, r) for g, k in groups(d, False).items() for r in motions(d, par, cov, k, how)]
    return out


def tabulate(R, what):
    """{group: {treatment: {K: score}}} from rows of (K, treatment, group, row)."""
    B, out = {}, {}
    for K, how, g, r in R:
        B.setdefault((g, how, K), []).append(r)
    for (g, how, K), rows in B.items():
        out.setdefault(g, {}).setdefault(how, {})[K] = score(rows)
    for g, x in out.items():
        print(f"{what}, {g}: rms (mas/yr), error ratio")
        for how, row in x.items():
            print(f"  {how:10s}" + "  ".join(f"{k:>3s}: {v['rms']:5.2f}±{v['rms_se']:.2f} {v['ratio']:.2f}±{v['ratio_se']:.2f}" for k, v in row.items()))
    return out


def known():
    with Pool(D.WORKERS) as p:
        R = p.map(_known, [(K, i) for K in KS for i in range(DRAWS)] + [("all", 0)], chunksize=1)
    d = stack()[0]
    record.save(f"{D.RESULTS}/whole_known", dict(tabulate([x for r in R for x in r], "whole stack"), draws=DRAWS, all_known=int(known_stars(d, "all", 0).sum())), [*INPUTS, KEPT], SETTINGS)


def simulate(d, ex, extra, rng):
    """Positions as the model of the stack has them: the motions known for each star (drawn from the learned population where Gaia has none), with plate terms,
    distortion, independent noise, and the offsets that a star has within an occasion and within a season."""
    amps, N, scale, block_sd = extra
    P = json_population()
    truth = d["motion"].copy()
    k = ~d["gaia"] & ~d["quasar"]
    truth[k, 2:] = P.draw(d["r"][k], d["gi"][k], rng)
    truth[d["quasar"], 2:] = 0
    truth[:, :2] = rng.normal(0, 20, (len(truth), 2))
    n, h = len(truth), d["h"]
    season = {g: rng.normal(size=(n, 2)) * N.season(block_sd)[:, None] for g in {e["group"] for e in ex}}
    block = {b: rng.normal(size=(n, 2)) * block_sd[:, None] for b in {e["block"] for e in ex}}
    out = []
    for e, a in zip(ex, amps, strict=True):
        s, p, x, m = e["star"], e["p"], e["extra"], len(e["star"])
        A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(m, e["mjd"]), EPOCH)
        bend = np.linalg.cholesky(kernels.cov(p, p, h, a) + 1e-12 * np.eye(2 * m)) @ rng.normal(size=2 * m)
        plate = _basis(p, p.mean(0), h, x)[0] @ (rng.normal(size=(3 + x.shape[1], 2)) * np.r_[0.1, 0.03, 0.03, h.extra_sd][:, None])
        own = np.einsum("nij,nj->ni", np.linalg.cholesky(scale[s][:, None, None] * white(e, h)), rng.normal(size=(m, 2)))
        y = (np.einsum("nij,nj->ni", A, truth[s]) + season[e["group"]][s] + block[e["block"]][s]) / 1e3 - bend.reshape(m, 2) - plate + own
        out.append(dict(e, y=y))
    return out, truth


def json_population():
    q = record.load(f"{D.RESULTS}/whole")["rounds"][-1]["population"]
    return Population(np.array(q["mean"], float), np.array(q["cov"], float), np.array(q["slope"], float), float(q["dof"]), tuple(map(float, q["pivot"])))


def _simulated(seed):
    d, ex, _, extra = kept()
    ex, truth = simulate(d, ex, extra, np.random.default_rng([11, seed]))
    # a Gaia star keeps its true motion within the errors of DR4, as in the sky
    d = dict(d, dr4=np.where(d["gaia"][:, None], truth + np.einsum("nij,nj->ni", np.linalg.cholesky(d["prior_gaia"]), np.random.default_rng([12, seed]).normal(size=truth.shape)), 0.0))
    d["dr4"][:, :2] = np.where(d["gaia"][:, None], d["dr4"][:, :2], 0.0)
    eq, _ = equations(d, ex, *extra, threads=1)
    out = []
    for K in SIMULATED:
        k = known_stars(d, K, seed)
        for how in ("at rest", "wide", "learned"):
            if K == 0 and how != "learned":
                continue
            par, cov, _ = solve(d, ex, eq, extra, k, how, seed)
            out += [(str(K), how, g, r) for g, i in groups(d, True).items() for r in motions(d, par, cov, i, how, truth)]
    return out


def simulated():
    """All stars of a stack share the error of its frame. When few objects hold the frame, a single stack can thus have a ratio far from 1 although the
    errors are honest on average, and resampling its stars does not show that. Hence also the ratio of every simulated stack by itself."""
    with Pool(min(D.WORKERS, SIMULATIONS)) as p:
        R = p.map(_simulated, range(SIMULATIONS), chunksize=1)
    each = {}
    for K in map(str, SIMULATED):
        rows = [[x[3] for x in r if x[:3] == (K, "learned", "withheld")] for r in R]
        each[K] = {q: sorted(score(v)[q] for v in rows) for q in ("rms", "ratio")}
        print(f"withheld stars, learned population, {K} Gaia stars, stack by stack: " + "; ".join(f"{q} " + " ".join(f"{v:.2f}" for v in each[K][q]) for q in ("rms", "ratio")))
    record.save(f"{D.RESULTS}/whole_simulated", dict(tabulate([x for r in R for x in r], "simulated stack"), simulations=SIMULATIONS, each=each), [*INPUTS, KEPT], SETTINGS)


def quasars():
    d, ex, eq, extra = kept()
    q = np.flatnonzero(d["quasar"] & d["used"])
    par, cov, _ = solve(dict(d, quasar=np.zeros(len(d["r"]), bool)), ex, eq, extra, known_stars(d, "all", 0), "wide")
    e, C = par[q][:, 3:], cov[q][:, 3:, 3:]
    w = np.linalg.inv(C)
    M = np.linalg.inv(w.sum(0))
    mean, ratio = M @ np.einsum("nij,nj->i", w, e), np.sqrt((metrics.whiten(e, C) ** 2).mean())
    p, sp = par[q, 2], np.sqrt(cov[q, 2, 2])
    print(f"motions of {len(q)} quasars when free: ratio {ratio:.2f}, mean {mean[0]:+.2f} ± {M[0, 0] ** 0.5:.2f}, {mean[1]:+.2f} ± {M[1, 1] ** 0.5:.2f} mas/yr; parallaxes: ratio {np.sqrt(np.mean((p / sp) ** 2)):.2f}")
    par, _, _ = solve(d, ex, eq, extra, known_stars(d, 0, 0), "learned")
    t = groups(d, False)["withheld"]
    off = (par - d["dr4"])[t][:, 3:]
    print(f"no Gaia star: the motions of {len(t)} withheld stars are off by {off.mean(0).round(2)} mas/yr on average, and scatter by {off.std(0).round(2)} around that")
    record.save(f"{D.RESULTS}/whole_quasars", dict(n=len(q), motion=e, motion_err=np.sqrt(np.einsum("nii->ni", C)), mean=mean, mean_err=np.sqrt(np.diag(M)), ratio=ratio, parallax=p, parallax_err=sp, parallax_ratio=np.sqrt(np.mean((p / sp) ** 2)), frame_off=off.mean(0), frame_scatter=off.std(0), stars=len(t)), [*INPUTS, KEPT], SETTINGS)


INPUTS = H.INPUTS

if __name__ == "__main__":
    for step in sys.argv[1:]:
        dict(turns=turns, known=known, simulated=simulated, quasars=quasars)[step]()
