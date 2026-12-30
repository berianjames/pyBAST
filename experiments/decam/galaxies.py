"""Galaxies as objects at rest in a DECam stack: do they hold the frame when few stars, or none, have a Gaia motion?

A galaxy does not move, but its centroid is not that of a star. It depends on the band, because the parts of a galaxy differ in color, and it is noisier than
the photons say, because it depends on the seeing. So a galaxy enters once for each band, with a free place in each, and its noise is estimated from its own
scatter, as for the stars. Its spectrum is not that of a star of its color either, so its refraction is less well known (EXTRA). The places of the galaxies are
then integrated out of the equations of the stack, exactly, and what is left says about the stars what it said before and what the galaxies add.

  FIELD=E1 python experiments/decam/galaxies.py noise      the galaxies in the exposures of the stack, their noise, and whether they are at rest: galaxies.pkl
  FIELD=E1 python experiments/decam/galaxies.py known      motions of the withheld stars against DR4, by how many stars have a Gaia motion, with and without
                                                           the galaxies; and with the galaxies alone

After fetch.py galaxies, and whole.py turns.
"""

import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import whole as W  # noqa: I001  sets the thread limits before numpy is loaded

import numpy as np
import pandas as pd
import record
import rings
from scipy.linalg import solve_triangular
from stacks import EPOCH, _own_noise, against_tracks, by_star, effective

from pybast import geometry, instrument
from pybast.joint import Equations, Exposure, _in_turn, _reduce

D, H = W.D, W.H
KEPT, BOTH = D.DATA / "galaxies.pkl", D.DATA / "galaxies_equations.pkl"
EXTRA = np.array([12.0, 5.0, 3.0, 2.0])  # mas at tan z = 1, in g, r, i, z: how far the refraction of a galaxy may be from that of a star of its g-i
LEAST, APART, PLACE = 30, 0.4, 300.0  # exposures in a band; arcsec from the galaxy's place in the DES coadd; mas, prior on its place
KS, DRAWS = (0, 1, 3, 5, 10, 20), 6
SETTINGS = dict(extra=EXTRA, least=LEAST, apart=APART, draws=DRAWS, steps=H.STEPS, burn=H.BURN)


def placed():
    """The galaxies in each exposure of the stack, placed on the sky as run.py places the stars: fixed distortion, rings, and the exposure's own affine,
    which are read off the stars, whose places are known before and after. One object for each galaxy and band."""
    d = D.load(shared="shared, all stars")
    t, L = pd.read_parquet(D.DATA / "galaxies.parquet"), pd.read_parquet(D.DATA / "galaxy_list.parquet").set_index("galaxy")
    hyper, disks = pickle.load(open(D.DATA / "hyper.pkl", "rb")), rings.load(D.fields.NAME)
    inst = instrument.Instrument(D.Shared("bands"), hyper[D.FAMILY], *hyper["shared, all stars"])

    def ringed(e, xy):
        u = 1e-3 * rings.shift(xy, e["ccd"], e["band"], disks)
        return np.c_[u[:, 1], -u[:, 0]]

    P, Y = {}, {}
    for e in d["exposures"]:
        g = e["ccd"], e["band"]
        P.setdefault(g, []).append(D._poly(*e["pix"].T, 3)[:, 3:]), Y.setdefault(g, []).append(e["static"] + ringed(e, e["pix"]))
    cubic = {g: np.linalg.lstsq(np.concatenate(P[g]), np.concatenate(Y[g]), rcond=None)[0] for g in P}
    K, Kerr = D.chromatic(L.assign(color=np.clip(L.color, H.LOW, H.HIGH)), np.ones(len(L), bool))
    Kerr = np.hypot(Kerr, EXTRA)
    nominal = geometry.project(L.ra.to_numpy(), L.dec.to_numpy(), d["ra0"], d["dec0"])
    row, m0 = pd.Series(np.arange(len(L)), L.index), (t.groupby("galaxy").mag.median().reindex(L.index).to_numpy() - 20) / 2
    index, out = {e["name"]: i for i, e in enumerate(d["exposures"])}, {}
    for name, q in t[t.exposure.isin(index)].groupby("exposure"):
        e = d["exposures"][index[name]]
        b, j, xy = D.BANDS.index(e["band"]), row[q.galaxy].to_numpy(), q[["x", "y"]].to_numpy(float)
        affine = np.linalg.lstsq(D._poly(*e["pix"].T, 1), e["p"] - e["static"], rcond=None)[0]
        p = D._poly(*xy.T, 1) @ affine + D._poly(*xy.T, 3)[:, 3:] @ cubic[e["ccd"], e["band"]] - ringed(e, xy)
        Sm = np.einsum("ij,njk,lk->nil", e["jac"], geometry.pixel_covariance(q.sx.to_numpy(), q.sy.to_numpy(), q.rho.to_numpy()), e["jac"])
        g = dict(star=j, y=p - nominal[j], p=p, Sm=Sm, tanz=e["tanz"], q=e["q"], band=e["band"], ccd=e["ccd"], pix=xy, red=np.clip(L.color.to_numpy()[j] - D.RED, 0, None), extra=np.c_[np.zeros(len(j)), m0[j], m0[j] ** 2])
        g = D.refracted(g, K, Kerr)
        g["y"] = g["y"] + inst.mean(dict(g, bright=g["extra"][:, 1:], own=D.own_error(g)))
        ok = np.isfinite(g["y"]).all(1) & (np.hypot(*g["y"].T) < APART)
        out[index[name]] = {k: g[k][ok] for k in ("star", "y", "p", "S", "extra")} | dict(band=b)
    return L, out


def extended():
    """The stack of whole.py with the galaxies added to its exposures as further objects, numbered after the stars, and their places on the sky."""
    d, ex, _, extra = W.kept()
    L, G = placed()
    n = len(d["r"])
    count = np.zeros((len(L), len(D.BANDS)), int)
    for g in G.values():
        np.add.at(count, (g["star"], g["band"]), 1)
    number = np.full(count.shape, -1)
    number[count >= LEAST] = np.arange((count >= LEAST).sum())
    which = np.argwhere(count >= LEAST)  # galaxy and band of each object
    which = which[np.argsort(number[which[:, 0], which[:, 1]])]
    more = []
    for i, e in enumerate(ex):
        g = G.get(i)
        k = np.zeros(0, int) if g is None else np.flatnonzero(number[g["star"], g["band"]] >= 0)
        if len(k) == 0:
            more.append(dict(e))
            continue
        more.append(dict(e, star=np.r_[e["star"], n + number[g["star"][k], g["band"]]], drop=np.r_[e["drop"], np.zeros(len(k), bool)], **{c: np.concatenate([e[c], g[c][k]]) for c in ("p", "y", "S", "extra")}))
    ra, dec = np.r_[d["ra"], L.ra.to_numpy()[which[:, 0]]], np.r_[d["dec"], L.dec.to_numpy()[which[:, 0]]]
    return d, more, extra, L, which, ra, dec


def noise():
    """Every galaxy against the frame that the stars hold, all known Gaia stars included: its own noise, its blunders, and its motion."""
    d, ex, (amps, N, scale, block_sd), L, which, ra, dec = extended()
    n, m = len(d["r"]), len(which)
    _, _, eq, extra = W.kept()
    par, cov, _ = W.solve(d, ex, eq, extra, W.known_stars(d, "all", 0), "learned", 0)
    free = np.diag(np.square([1e4, 1e4, 1.0, 1.0, 1.0]))  # a galaxy whose place is not known yet has no say in the tie
    par, cov = np.r_[par, np.zeros((m, 5))], np.r_[cov, np.tile(free, (m, 1, 1))]
    scale, block_sd = np.r_[scale, np.ones(m)], np.r_[block_sd, np.full(m, 1.0)]
    used, hh = effective(ex, d["h"], scale, block_sd)
    S = {s: v for s, v in by_star(against_tracks(used, hh, ex, d["h"], ra, dec, par, cov, [e["drop"] for e in ex])).items() if s >= n}
    keys, first = list(S), []
    for s in keys:  # the median place first
        first.append((*S[s][:5], np.r_[1e3 * np.median(S[s][0], axis=0), 0, 0, 0], ra[s], dec[s], N.frac, N.spread))
    for _ in range(2):
        with Pool(D.WORKERS) as p:
            Q = p.map(_own_noise, first, chunksize=4)
        again = []
        for s, (a, c, keep) in zip(keys, Q, strict=True):
            scale[s], block_sd[s] = a, c
            v = 1e6 * np.einsum("nii->n", S[s][1]) / 2 * a + c**2
            again.append((*S[s][:5], np.r_[1e3 * np.average(S[s][0][keep], axis=0, weights=1 / v[keep]), 0, 0, 0], ra[s], dec[s], N.frac, N.spread))
        first = again
    drop, motion = [e["drop"].copy() for e in ex], []
    for s, (_, _, keep), job in zip(keys, Q, first, strict=True):
        for i, j in zip(S[s][5][~keep], S[s][6][~keep], strict=True):
            drop[i][j] = True
        par[s] = job[5]
        motion.append(moving(*[x[keep] for x in S[s][:4]], scale[s], block_sd[s]))
    motion = np.array(motion)
    typical = 1e3 * np.sqrt([np.median(np.einsum("nii->n", S[s][1]) / 2) * scale[s] for s in keys])
    w = 1 / motion[:, 2:] ** 2
    mean, err = (w * motion[:, :2]).sum(0) / w.sum(0), w.sum(0) ** -0.5
    each = {}
    for (g, _), x in zip(which, motion, strict=True):
        each.setdefault(int(g), []).append(x)
    each = np.array([np.r_[(np.array(x)[:, :2] / np.array(x)[:, 2:] ** 2).sum(0) * (1 / (1 / np.array(x)[:, 2:] ** 2).sum(0)), (1 / np.array(x)[:, 2:] ** 2).sum(0) ** -0.5] for x in each.values()])
    ratio = float(np.sqrt(np.mean((each[:, :2] / each[:, 2:]) ** 2)))
    out = dict(galaxies=len({int(g) for g, _ in which}), objects=m, detections=int(sum(len(S[s][0]) for s in keys)), noise=float(np.median(typical)), scale=float(np.median(scale[n:])), block=float(np.median(block_sd[n:])), mean=mean, mean_err=err, error=float(np.median(each[:, 2:])), ratio=ratio)
    print(f"{out['galaxies']} galaxies, {m} with their bands counted apart; error in one exposure {out['noise']:.0f} mas (median), {out['scale']:.1f} times the variance in the catalog, {out['block']:.0f} mas in common in an occasion\n"
          f"their motions when free: mean {mean[0]:+.3f} ± {err[0]:.3f}, {mean[1]:+.3f} ± {err[1]:.3f} mas/yr; of one galaxy ± {out['error']:.2f}, ratio {ratio:.2f}")
    pickle.dump(dict(scale=scale, block_sd=block_sd, drop=drop, which=which), open(KEPT, "wb"))
    record.save(f"{D.RESULTS}/galaxies", out, [D.DATA / "galaxies.parquet", D.DATA / "galaxy_list.parquet", W.KEPT], SETTINGS)


def moving(y, C, t, block, scale, block_sd):
    """Motion (mas/yr) of one object along both axes, with errors, by least squares on the means of its occasions."""
    v = 1e6 * np.einsum("nii->n", C) / 2 * scale
    b = np.unique(block, return_inverse=True)[1]
    w = np.bincount(b, 1 / v)
    z = np.stack([np.bincount(b, 1e3 * y[:, k] / v) / w for k in (0, 1)], 1)
    T = np.bincount(b, t / v) / w / 365.25
    u = 1 / (1 / w + block_sd**2)
    T = T - np.average(T, weights=u)
    s = (u * T**2).sum()
    return np.r_[(u * T) @ z / s, s**-0.5, s**-0.5]


def equations(d, ex, amps, N, scale, block_sd, ra, dec, members=None, threads=8):
    """The equations of the stack for its stars alone, with the places of the galaxies, which do not move, integrated out. ``members``: which stars take part."""
    n = len(d["r"])
    used, hh = effective(ex, d["h"], scale, block_sd)
    seasons = 1 + max(e["group"] for e in ex)
    q, m = 5 + 2 * seasons, len(ra) - n
    take = np.ones(n, bool) if members is None else members
    ss, sg, gg, bs, bg = np.zeros((q * n, q * n)), np.zeros((q * n, 2 * m)), np.eye(2 * m) / PLACE**2, np.zeros(q * n), np.zeros(2 * m)
    i = (np.arange(n)[:, None] * q + np.arange(5, q)).ravel()
    ss[i, i] = np.repeat(np.maximum(N.season(block_sd[:n]), 1e-4) ** -2.0, q - 5)
    jobs, where = [], []
    for e, a in zip(used, amps, strict=True):
        s = e["star"]
        k = ~e["drop"] & np.where(s < n, take[np.minimum(s, n - 1)], True)
        if k.sum() < 4:
            continue
        s = s[k]
        A = np.zeros((len(s), 2, 7))
        A[:, :, :5] = geometry.motion_design(ra[s], dec[s], np.full(len(s), e["mjd"]), EPOCH)
        A[:, :, 5:] = np.eye(2)
        A[s >= n] = 0
        A[s >= n, :, :2] = np.eye(2)
        jobs.append((Exposure(s, e["p"][k], e["y"][k], e["S"][k], e["mjd"], hh, amp=a, extra=e["extra"][k]), A))
        r, c = np.flatnonzero(s < n), np.r_[np.arange(5), 5 + 2 * e["group"], 6 + 2 * e["group"]]
        u = np.flatnonzero(s >= n)
        where.append(((r[:, None] * 7 + np.arange(7)).ravel(), (s[r][:, None] * q + c).ravel(), (u[:, None] * 7 + np.arange(2)).ravel(), ((s[u] - n)[:, None] * 2 + np.arange(2)).ravel()))
    with ThreadPoolExecutor(threads) as pool:
        for (r, c, u, g), (M, v, _) in zip(where, _in_turn(pool, _reduce, jobs, threads + 2), strict=True):
            M, v = M.reshape(v.size, v.size), v.ravel()
            ss[np.ix_(c, c)] += M[np.ix_(r, r)]
            sg[np.ix_(c, g)] += M[np.ix_(r, u)]
            gg[np.ix_(g, g)] += M[np.ix_(u, u)]
            bs[c] += v[r]
            bg[g] += v[u]
    C = np.linalg.cholesky(gg)
    X, x = solve_triangular(C, sg.T, lower=True, check_finite=False), solve_triangular(C, bg, lower=True, check_finite=False)
    return Equations(ss - X.T @ X, bs - X.T @ x, n, q, None, None).reduced()


@cache
def ready():
    d, ex, (amps, N, _, _), _, _, ra, dec = extended()
    Y = pickle.load(open(KEPT, "rb"))
    for e, k in zip(ex, Y["drop"], strict=True):
        e["drop"] = k
    return d, ex, (amps, N, Y["scale"], Y["block_sd"]), ra, dec


@cache
def solved():
    """The equations of the stack with the galaxies in them, from the file that ``known`` leaves for its workers."""
    return Equations(*pickle.load(open(BOTH, "rb")), 5, None, None)


def _known(a):
    K, seed = a
    d, out = W.kept()[0], []
    known = W.known_stars(d, K, seed)
    for name, eq in (("stars", W.kept()[2]), ("stars and galaxies", solved())):
        par, cov, _ = H.solve(d, None, eq, known, "learned", seed)
        out += [(str(K), name, g, r) for g, k in W.groups(d, False).items() for r in W.motions(d, par, cov, k, "learned")]
    return out


def known():
    d, ex, extra, ra, dec = ready()
    both = equations(d, ex, *extra, ra, dec)
    pickle.dump((both.info, both.rhs, both.n), open(BOTH, "wb"))
    # the galaxies alone: no star but the one that is judged takes part, as in surveys that measured motions against galaxies
    alone = equations(d, ex, *extra, ra, dec, members=d["target"] & d["used"])
    none = np.zeros(len(d["r"]), bool)
    par, cov, _ = H.solve(dict(d, target=np.ones(len(none), bool)), None, alone, none, "wide", 0)
    R = [[("0", "galaxies", g, r) for g, k in W.groups(d, False).items() for r in W.motions(d, par, cov, k, "wide")]]
    with Pool(min(D.WORKERS, 6)) as p:
        R += p.map(_known, [(K, i) for K in KS for i in range(DRAWS if K else 2)] + [("all", 0)], chunksize=1)
    record.save(f"{D.RESULTS}/galaxies_known", dict(W.tabulate([x for r in R for x in r], f"{D.fields.NAME}, with galaxies"), draws=DRAWS), [*W.INPUTS, W.KEPT, KEPT, D.DATA / "galaxies.parquet"], SETTINGS)


if __name__ == "__main__":
    for step in sys.argv[1:]:
        dict(noise=noise, known=known)[step]()
