"""A field in which few stars, or none, have a Gaia motion. What must a tie be told about all the others?

Two occasions of the DECam field, years apart, are tied to each other. DR4 is hidden for all but K of the stars, as it would be in a small field or a
very deep image. How far a withheld star moved between the two dates is then predicted from the images and compared with DR4. The withheld stars have no
part in anything that is learned here, and each has a wide prior of its own. With K = 0 only quasars, held at rest, and the population connect the images to
the frame of Gaia. The other stars without a Gaia motion are

  left out         only the K Gaia stars make the tie
  at rest          references that do not move
  wide             given a wide prior on parallax and motion, centered on zero and independent from star to star
  wide, centered   the same around the mean motion of the stars, as BP3M has it (McKinnon et al. 2024): 100 times the covariance of the stars' motions, and
                   parallaxes of 0.5 +- 10 mas. The frame first comes from the Gaia stars alone; mean and covariance then from what it says of all, twice
  learned          drawn from the population of the field, which is learned in the same fit (pybast.population); quasars are at rest
  learned, around  the same, and the population also has to agree with the DR4 stars around the images

Of the distortion, the noise and the refraction nothing is new: they are as learned for the stack (run.py learn).

  python experiments/decam/hidden.py pairs        two occasions, against K; also with simulated positions, whose true motions are known
  python experiments/decam/hidden.py epochs       from two occasions to many, with five and with forty Gaia stars
  python experiments/decam/hidden.py population   the population of the field, against the motions that were hidden
"""

import pickle
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as D  # noqa: I001  sets the thread limits before numpy is loaded

import numpy as np
import pandas as pd
import record
from stacks import EPOCH, WIDE, effective

from pybast import geometry, kernels, metrics
from pybast.joint import Exposure, Joint, normal_equations
from pybast.population import AT_REST, fit_population, object_priors
from pybast.tie import _basis

HOW = ("left out", "at rest", "wide", "wide, centered", "learned", "learned, around")
KS, NS, FEW_MANY = (0, 1, 3, 5, 10, 20, 40), (2, 3, 5, 9, 17), (5, 40)
YEARS, PAIRS, SETS, LEAST = (4.0, 7.0), 36, 10, 8  # gap between two occasions; how many pairs, and sets of many occasions; images in an occasion
SIMULATED = (0, 1, 5, 20)  # of KS
STEPS, BURN, LIMIT = 320, 200, 5.0
SETTINGS = dict(years=YEARS, pairs=PAIRS, sets=SETS, least_images=LEAST, steps=STEPS, burn=BURN, limit=LIMIT)
FIXED = np.diag(np.square([300.0, 300.0, *AT_REST]))
LOOSE = np.diag(np.square([300.0, 300.0, 10.0, 1e3, 1e3]))  # stars that say nothing about the frame
LOW, HIGH = -0.5, 3.6  # range of g-i in which the population may depend on it


@cache
def field(shared="shared, all stars"):
    """The stack of run.py with everything this test needs. Motions are those of DR4, or of the whole stack for stars that Gaia does not have. The shift with
    brightness is taken out as whole.py has learned it from all stars of the stack."""
    d, X = D.load(shared=shared), pickle.load(open(D.DATA / "solution.pkl", "rb"))
    g, des = pd.read_parquet(D.SPECTRA / "decam_sources.parquet").set_index("source_id"), pd.read_parquet(D.DATA / "stars.parquet").set_index("star")
    s, q = des.loc[d["ids"]], g.reindex(d["ids"])
    r, gi = s.r.fillna(pd.Series(d["mag"], index=d["ids"])).to_numpy(float), (s.g - s.i).fillna(s.color).to_numpy(float)
    gi = np.clip(np.where(np.isfinite(gi), gi, np.nanmedian(gi)), LOW, HIGH)
    used, _, mean, _ = object_priors(dict({c: q[c].to_numpy(float) for c in q.columns if q[c].dtype.kind == "f"}, ra=d["ra"]))
    par, cov = X["res"]["joint"]
    dr4 = np.c_[np.zeros((len(r), 2)), np.nan_to_num(q[["parallax", "pmra", "pmdec"]].to_numpy(float))]
    typical = X["hyper"]["matern32 noise"].frac * X["one"]
    quasar = (q.classprob_dsc_combmod_quasar > 0.5).to_numpy()
    d.update(r=r, gi=gi, used=used, quasar=quasar, target=d["withheld"] & used & ~quasar, dr4=dr4, prior_gaia=X["prior"], usable=X["known"] & used, h=X["hyper"]["matern32"],
             own_sd=np.hypot(typical, X["hyper"]["matern32 noise"].season(typical)), motion=np.where(d["gaia"][:, None], dr4, np.c_[np.zeros((len(r), 2)), (par + dr4)[:, 2:]]), motion_cov=np.where(d["gaia"][:, None, None], d["cov"], cov))
    # DR4 stars around the images, with r and g-i from G and BP-RP by the stars that have both
    f = lambda c: np.vander(np.clip(c, 0.2, HIGH), 4, increasing=True)
    k = d["gaia"] & np.isfinite(q.bp_rp.to_numpy(float))
    to = np.linalg.lstsq(f(q.bp_rp.to_numpy(float)[k]), np.c_[r - q.phot_g_mean_mag.to_numpy(float), gi][k], rcond=None)[0]
    a = g[~g.index.isin(des.index) & g.pmra_error.notna() & g.bp_rp.notna() & g.phot_g_mean_mag.between(15, 20.5)]
    ok, drawn, _, C = object_priors({c: a[c].to_numpy(float) for c in a.columns if a[c].dtype.kind == "f"})
    ok &= ~drawn & (a.classprob_dsc_combmod_quasar < 0.5).to_numpy()
    y = f(a.bp_rp.to_numpy(float)) @ to
    d["around"] = tuple(v[ok] for v in (a[["parallax", "pmra", "pmdec"]].to_numpy(float), C[:, 2:, 2:], a.phot_g_mean_mag.to_numpy(float) + y[:, 0], np.clip(y[:, 1], LOW, HIGH)))
    b = {}
    for i, e in enumerate(d["exposures"]):
        b.setdefault(e["block"], []).append(i)
    d["occasions"] = {k: (float(np.mean([d["exposures"][i]["mjd"] for i in v])), v) for k, v in b.items() if len(v) >= LEAST}
    return d


def images(d, occasions, rng=None):
    """The exposures of these occasions, with the noise of each star that they share in its covariance, and positions relative to a fixed place on the sky.
    With ``rng``, the positions are simulated: the motions above, with distortion, plate terms and noise drawn from the model of the images."""
    ex, h = effective([d["exposures"][i] for k in occasions for i in d["occasions"][k][1]], d["h"], np.ones(len(d["r"])), d["own_sd"])
    out, amp = [], float(np.exp(d["h"].amp_spread ** 2))  # root mean square of the distortion's amplitude over exposures
    for e in ex:
        k = d["used"][e["star"]]
        s, p, S, x, n = e["star"][k], e["p"][k], e["S"][k], e["extra"][k], k.sum()
        A = geometry.motion_design(d["ra"][s], d["dec"][s], np.full(n, e["mjd"]), EPOCH)
        if rng is None:
            y = e["y"][k] + np.einsum("nij,nj->ni", A, d["dr4"][s]) / 1e3  # was relative to the DR4 track
        else:
            bend = np.linalg.cholesky(kernels.cov(p, p, h, np.exp(d["h"].amp_spread * rng.normal())) + 1e-12 * np.eye(2 * n)) @ rng.normal(size=2 * n)
            plate = _basis(p, p.mean(0), h, x)[0] @ (rng.normal(size=(3 + x.shape[1], 2)) * np.r_[0.1, 0.03, 0.03, h.extra_sd][:, None])
            y = np.einsum("nij,nj->ni", A, d["motion"][s]) / 1e3 - bend.reshape(n, 2) - plate + np.einsum("nij,nj->ni", np.linalg.cholesky(S), rng.normal(size=(n, 2)))
        out.append(Exposure(s, p, y, S, e["mjd"], h, amp=amp, extra=x))
    return out


def solve(d, ex, eq, known, how, seed=0):
    """Position, parallax and motion of every object, with their covariance, by how the stars without a Gaia motion are treated."""
    target, quasar = d["target"], d["quasar"]
    other = ~known & ~target
    mean, cov = np.where(known[:, None], d["dr4"], 0.0), np.where(known[:, None, None], d["prior_gaia"], WIDE)
    if how == "left out":
        part = [Exposure(e.star[k], e.p[k], e.y[k], e.S[k], e.mjd, e.hyper, amp=e.amp, extra=e.extra[k]) for e in ex for k in [~other[e.star]]]
        eq = normal_equations(d["ra"], d["dec"], part, EPOCH, threads=1)
    if how.startswith("learned"):
        cov = np.where(quasar[:, None, None], FIXED, cov)
        k = known & ~d["quasar"]
        star = d["dr4"][k][:, 2:], d["cov"][k][:, 2:, 2:], d["r"][k], d["gi"][k]
        if how == "learned, around":
            star = tuple(np.concatenate(v) for v in zip(star, d["around"], strict=True))
        f = fit_population(eq, mean, cov, other & ~quasar, d["r"], d["gi"], star, steps=STEPS, burn=BURN, seed=seed)
        return f.par, f.cov, f
    if how == "wide, centered":
        first, last = np.full(len(other), np.inf), np.full(len(other), -np.inf)
        for e in ex:
            first[e.star], last[e.star] = np.minimum(first[e.star], e.mjd), np.maximum(last[e.star], e.mjd)
        moving = (known | other) & (last - first > 365)
        J = Joint.from_equations(eq, mean, np.where(other[:, None, None], LOOSE, cov))
        for _ in range(2):
            x, C = J.par[moving, 3:], LOOSE.copy()
            C[3:, 3:] = 100 * np.cov(x.T)
            J = Joint.from_equations(eq, np.where(other[:, None], np.r_[0, 0, 0.5, x.mean(0)], mean), np.where(other[:, None, None], C, cov))
        return J.par, J.covariance(), None
    J = Joint.from_equations(eq, mean, np.where(other[:, None, None], FIXED, cov) if how == "at rest" else cov)
    return J.par, J.covariance(), None


def seen(d, occasions):
    """How many of these occasions show each star."""
    n = np.zeros(len(d["r"]), int)
    for k in occasions:
        n[np.unique(np.concatenate([d["exposures"][i]["star"] for i in d["occasions"][k][1]]))] += 1
    return n


def few_known(d, there, K, seed):
    known = np.zeros(len(d["r"]), bool)
    known[np.random.default_rng(seed).permutation(np.flatnonzero(d["usable"] & there & ~d["quasar"]))[:K]] = True
    return known


def _pair(a):
    pair, seed, simulated = a
    d = field()
    ex = images(d, pair, np.random.default_rng([7, seed]) if simulated else None)
    eq, both, out = normal_equations(d["ra"], d["dec"], ex, EPOCH, threads=1), seen(d, pair) == 2, []
    test = np.flatnonzero(d["target"] & both)
    A = np.subtract(*(geometry.motion_design(d["ra"][test], d["dec"][test], np.full(len(test), d["occasions"][k][0]), EPOCH) for k in pair[::-1]))
    for K in SIMULATED if simulated else KS:
        for how in HOW:
            if (K == 0 and not how.startswith("learned")) or (K > 5 and how == "learned, around"):
                continue
            par, cov, _ = solve(d, ex, eq, few_known(d, both, K, seed), how, seed)
            e = np.einsum("nij,nj->ni", A, (par - d["motion"])[test])
            C = np.einsum("nij,njk,nlk->nil", A, cov[test] + (0 if simulated else d["cov"][test]), A)
            out += [(seed, K, how, s, *x, *c.ravel()[[0, 1, 3]]) for s, x, c in zip(test, e, C, strict=True)]
    return out


def table(T, by, limits=((0, 19), (0, 99)), mag=None, resample=1000):
    """rms error, error ratio and effective error by ``by`` and treatment, with standard errors from resampling the sets of images. Differences beyond LIMIT
    predicted errors are left out, except where all stars are assumed to be at rest."""
    G, out = field()["G"] if mag is None else mag, {}
    for lo, hi in limits:
        for (v, how), t in T[(G[T.star] >= lo) & (G[T.star] < hi)].groupby([by, "how"]):
            e, C = t[["east", "north"]].to_numpy(), t[["c00", "c01", "c11"]].to_numpy()[:, [[0, 1], [1, 2]]]
            q = (metrics.whiten(e, C) ** 2).mean(1)
            k = q < (np.inf if how == "at rest" else LIMIT**2)
            m, z2, e2 = (np.bincount(t.set[k], x, minlength=T.set.max() + 1) for x in (np.ones(k.sum()), q[k], (e[k] ** 2).mean(1)))
            w = np.random.default_rng(0).integers(0, len(m), (resample, len(m)))
            x = metrics.effective_error(e[k], C[k])
            out.setdefault(f"{lo}-{hi}", {}).setdefault(how, {})[str(v)] = dict(rms=np.sqrt(e2.sum() / m.sum()), rms_se=np.sqrt(e2[w].sum(1) / m[w].sum(1)).std(), ratio=np.sqrt(z2.sum() / m.sum()), ratio_se=np.sqrt(z2[w].sum(1) / m[w].sum(1)).std(), effective=x["effective"], size=x["size"], bias=x["bias"], spread=x["spread"], n=int(k.sum()), beyond=int((~k).sum()))
    return out


def show(S, what):
    for r, x in S.items():
        print(f"{what}, G={r}: rms, error ratio, effective error")
        for how, row in x.items():
            print(f"  {how:16s}" + "  ".join(f"{k:>2s}: {v['rms']:5.2f} {v['ratio']:.2f}±{v['ratio_se']:.2f} {min(v['effective'], 999):5.1f}" for k, v in row.items()))


def pairs():
    d = field()
    keys, rng, used, pick = sorted(d["occasions"]), np.random.default_rng(1), {}, []
    gap = {(a, b): (d["occasions"][b][0] - d["occasions"][a][0]) / 365.25 for a in keys for b in keys}
    every = [p for p, y in gap.items() if YEARS[0] <= y <= YEARS[1]]
    for i in rng.permutation(len(every)):  # each occasion at most twice
        if len(pick) < PAIRS and all(used.get(k, 0) < 2 for k in every[i]):
            pick.append(every[i])
            used.update({k: used.get(k, 0) + 1 for k in every[i]})
    with Pool(D.WORKERS) as p:
        R = p.map(_pair, [(q, i, s) for s in (False, True) for i, q in enumerate(pick) if not (s and i % 2)], chunksize=1)
    out = {}
    for name, part in (("real", R[: len(pick)]), ("simulated", R[len(pick) :])):
        T = pd.DataFrame([x for r in part for x in r], columns=["set", "K", "how", "star", "east", "north", "c00", "c01", "c11"])
        out[name] = table(T, "K")
        show(out[name], f"{name} images, displacement in mas against the number of Gaia stars")
    n = lambda k: np.median([int(((seen(d, q) == 2) & k).sum()) for q in pick])
    record.save("decam/hidden", dict(out, pairs=len(pick), gap=np.median([gap[q] for q in pick]), gap_rms=np.sqrt(np.mean([gap[q] ** 2 for q in pick])), others=n(d["used"] & ~d["target"] & ~d["quasar"]), without_gaia=n(d["used"] & ~d["gaia"]), targets=n(d["target"]), quasars=n(d["quasar"]), around=len(d["around"][0]), images=np.median([len(d["occasions"][k][1]) for q in pick for k in q])), INPUTS, SETTINGS)


def _set(a):
    n, seed, K = a
    d, rng = field(), np.random.default_rng([n, seed])
    keys = np.array(sorted(d["occasions"]))
    t = np.array([d["occasions"][k][0] for k in keys])
    pick = sorted({int(keys[np.argmin(np.abs(t - g) + rng.uniform(0, 25, len(t)))]) for g in np.linspace(t[0] + rng.uniform(0, 200), t[-1] - rng.uniform(0, 200), n)})
    ex = images(d, pick)
    eq, there, out = normal_equations(d["ra"], d["dec"], ex, EPOCH, threads=1), seen(d, pick) >= max(2, 0.6 * len(pick)), []
    known, test = few_known(d, there, K, seed), np.flatnonzero(there & (d["target"] | (d["used"] & ~d["gaia"])))
    for how in HOW[:-1]:
        par, cov, _ = solve(d, ex, eq, known, how, seed)
        e, C = (par - d["motion"])[test][:, 3:], (cov + d["motion_cov"])[test][:, 3:, 3:]
        out += [(seed, n, K, how, s, *x, *c.ravel()[[0, 1, 3]]) for s, x, c in zip(test, e, C, strict=True)]
    return out


def epochs():
    d = field()
    with Pool(D.WORKERS) as p:
        R = p.map(_set, [(n, i, K) for n in NS[::-1] for i in range(SETS) for K in FEW_MANY], chunksize=1)
    T, out = pd.DataFrame([x for r in R for x in r], columns=["set", "n", "K", "how", "star", "east", "north", "c00", "c01", "c11"]), {}
    for K in FEW_MANY:
        t = T[T.K == K]
        gaia, r = d["gaia"][t.star], np.where(d["gaia"], np.nan, d["r"])
        out[str(K)] = dict(withheld=table(t[gaia], "n"), faint=table(t[~gaia & t.how.isin(("wide", "learned"))], "n", ((20, 22), (22, 24)), r))  # the others by their r magnitude
        show(out[str(K)]["withheld"], f"{K} Gaia stars, proper motion in mas/yr against the number of occasions, withheld stars")
        show(out[str(K)]["faint"], f"{K} Gaia stars, the same for stars that Gaia does not have, against the whole stack")
    record.save("decam/hidden_epochs", dict(out, sets=SETS), INPUTS, SETTINGS)


def population():
    """The population from the last and the first good occasion of the field with five Gaia stars, against the motions of all stars it was not told."""
    d = field()
    keys = [k for k in sorted(d["occasions"]) if seen(d, [k])[d["usable"]].sum() > 0.8 * d["usable"].sum()]
    pair = [keys[0], keys[-1]]
    ex = images(d, pair)
    known = few_known(d, seen(d, pair) == 2, 5, 0)
    f = solve(d, ex, normal_equations(d["ra"], d["dec"], ex, EPOCH), known, "learned")[2]
    test = d["used"] & ~known & ~d["quasar"]
    P, x = f.population, d["motion"][:, 2:]
    m, C = P.moments(d["r"], d["gi"])
    z = np.einsum("ni,nij,nj->n", (x - m)[:, 1:], np.linalg.inv(C[:, 1:, 1:] + d["motion_cov"][:, 3:, 3:]), (x - m)[:, 1:])
    # squared distance of a two-dimensional Student t: twice an F variable, so these are uniform if the population is right
    from scipy.stats import f as F

    u = F.cdf(z[test] / 2, 2, P.dof)
    mag = np.arange(17, 24.01, 0.25)
    curve = {str(c): dict(scale=P.scale(mag, c), speed=[np.median(np.hypot(*P.draw(np.full(20000, v), c, np.random.default_rng(1))[:, 1:].T)) for v in mag], lo=[np.percentile(np.hypot(*P.draw(np.full(20000, v), c, np.random.default_rng(1))[:, 1:].T), 15.87) for v in mag], hi=[np.percentile(np.hypot(*P.draw(np.full(20000, v), c, np.random.default_rng(1))[:, 1:].T), 84.13) for v in mag]) for c in (0.6, 2.6)}
    half, inner = float(np.mean(u < 0.5)), float(np.mean(u < 0.6827))
    print(f"{pair}: {f.population}\nof {test.sum()} motions it was not told, {100 * half:.0f}% lie in the inner half of the population, {100 * inner:.0f}% in the inner 68%")
    record.save("decam/hidden_population", dict(population=dict(vars(P), pivot=list(P.pivot)), se=dict(mean=f.samples["mean"].std(0), slope=f.samples["slope"].std(0), dof=f.samples["dof"].std()), curve=curve, mag=mag, half=half, inner=inner, n=int(test.sum()), years=(d["occasions"][pair[1]][0] - d["occasions"][pair[0]][0]) / 365.25,
                                                stars=dict(r=d["r"][test], g_i=d["gi"][test], speed=np.hypot(*x[test][:, 1:].T), gaia=d["gaia"][test], err=np.sqrt(np.einsum("nii->n", d["motion_cov"][test][:, 3:, 3:]) / 2))), INPUTS, SETTINGS)


INPUTS = [D.DATA / "stack.pkl", D.DATA / "hyper.pkl", D.DATA / "solution.pkl", D.DATA / "stars.parquet", D.SPECTRA / "decam_sources.parquet"]

if __name__ == "__main__":
    for step in sys.argv[1:]:
        dict(pairs=pairs, epochs=epochs, population=population)[step]()
