"""The few-star test, the same for every telescope: predict stars of an exposure from N others, with every method.

A frame is a dict:
  p       (n, 2)     nominal tangent-plane positions, arcsec, from a map that was not fitted to this exposure
  u       (n, 2)     reference position minus p, arcsec
  S       (n, 2, 2)  covariance of u from the catalogs alone, arcsec^2
  extra   (n, k)     covariates such as color; G (n,) magnitudes; star (n,) ids; center (2,); mjd
  field              the unit that is resampled for standard errors: a patch of sky, or a night
  ref, target        optional masks: which stars may serve as references, and which are predicted; all by default
"""

import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from pybast import Tie, fit_hyper, metrics

sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))

NS = (3, 4, 5, 6, 8, 12, 20, 40)
LEAST = {"fit_then_gp": 4, "local_linear": 5, "joint": 4, "no distortion": 4}  # stars a method needs before it can be scored at all
INF = float("inf")


def subset(frames, n, seed):
    return [frames[i] for i in np.sort(np.random.default_rng(seed).permutation(len(frames))[:n])]


def learn(frames, start, families, workers):
    """Hyperparameters of our model and of the same model with parts removed, from training frames."""
    ex = []
    for f in frames:
        k = f.get("ref", np.ones(len(f["p"]), bool))
        ex.append((f["p"][k], f["u"][k], f["S"][k], f["center"], f["extra"][k]))
    t0, out = time.time(), {}
    for fam in families:
        out[fam] = fit_hyper(ex, replace(start, family=fam), free=("amp", "scale", "jitter", "amp_spread", "err_scale", "plate_sd", "extra_sd"), workers=workers)
        print(f"{fam:9s} lnZ {out[fam].logz:.1f}  {out[fam].hyper}  [{time.time() - t0:.0f} s]")
    full = out[max(out, key=lambda k: out[k].logz)].hyper
    nod = fit_hyper(ex, full.without_distortion(), free=("jitter", "err_scale", "plate_sd"), workers=workers).hyper
    nodf = fit_hyper(ex, nod.flat(), free=("jitter", "err_scale"), workers=workers).hyper
    flat = fit_hyper(ex, full.flat(), free=("amp", "scale", "jitter", "amp_spread", "err_scale"), workers=workers).hyper
    H = {"joint + plate prior": full, "joint": flat, "no distortion + plate prior": nod, "no distortion": nodf}
    for k, v in H.items():
        print(k, v)
    return H


def _fit_rival(method, exposures, kw):
    return method.fit_hyper(exposures, **kw)


def learn_rivals(frames, workers, n_gp=80, clip=5.0, local=True):
    """The rivals get the same training frames, and the static and color corrections, which are common to all methods. Fit-then-GP is tuned
    twice: with the affine that the published recipe calls for, and with the polynomial order chosen at each number of stars by
    cross-validation on the training frames, which is the kindest version we know."""
    import methods as M

    ex = []
    for f in frames:
        k = f.get("ref", np.ones(len(f["p"]), bool))
        ex.append(dict(xy=f["p"][k], u=f["u"][k], S=f["S"][k], mag=f["G"][k]))
    jobs = {("order", o): (M.fit_then_gp, ex[:n_gp], dict(order=o, clip=clip)) for o in (0, 1, 2)}
    if local:
        jobs.update({("local_linear", n): (M.local_linear, ex, dict(n_ref=n, grid=(60.0, 90.0, 150.0, 300.0, 600.0))) for n in NS if n >= 5})
    with Pool(min(len(jobs), workers)) as p:
        out = dict(zip(jobs, p.starmap(_fit_rival, jobs.values()), strict=True))
        orders = [out.pop(("order", o)) for o in (0, 1, 2)]
        out["fit_then_gp"] = orders[1]
        out.update(zip([("fit_then_gp chosen", n) for n in NS], p.starmap(M.choose, [(M.fit_then_gp, orders, ex[:n_gp], n) for n in NS]), strict=True))
    for k, v in out.items():
        print(k, {a: np.round(b, 5).tolist() if isinstance(b, np.ndarray) else b for a, b in v.items()})
    return out


def _clean(args):
    """Stars that are not blunders, judged once from all the frame's other stars, so that every method is scored on the same ones."""
    f, h = args
    T = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"])
    r, _, C = T.leave_one_out()
    return (T.p_bad < 0.5) & (np.sqrt((metrics.whiten(r, C) ** 2).sum(1) / 2) < 5)


def _score_frame(args):
    f, N, reps, seed, H, methods, rivals = args
    rng = np.random.default_rng([seed, N])
    n = len(f["star"])
    ref, target = (np.flatnonzero(f[k]) if k in f else np.arange(n) for k in ("ref", "target"))
    out = {m: [] for m in methods}
    for _ in range(reps):
        a = ref[rng.permutation(len(ref))[:N]]
        b = np.setdiff1d(target, a)
        b = b[f["clean"][b]]  # reference stars may still be bad: the tie has to cope with those
        if len(b) == 0:
            continue
        for m in methods:
            try:
                if m in H:
                    mu, C = Tie(f["p"][a], f["u"][a], f["S"][a], H[m], center=f["center"], extra=f["extra"][a]).predict(f["p"][b], f["S"][b], extra=f["extra"][b])
                else:
                    import methods as M

                    h = rivals.get((m, N), rivals.get(m))
                    mu, C = M.predict_star(getattr(M, m.split()[0]), dict(xy=f["p"][a], u=f["u"][a], S=f["S"][a], mag=f["G"][a]), f["p"][b], f["S"][b], h, f["G"][b])
            except (ValueError, np.linalg.LinAlgError):
                continue
            out[m].append((f["u"][b] - mu, C, f["S"][b]))
    return f["field"], N, {m: tuple(np.concatenate([g[i] for g in v]) for i in range(3)) for m, v in out.items() if v}


def score(frames, H, rivals, workers, reps=6, seed=0):
    """Table of metrics per method and number of stars."""
    methods = list(H) + (["fit_then_gp", "fit_then_gp chosen", "local_linear"] if rivals else [])
    count = lambda f: int(f["ref"].sum()) if "ref" in f else len(f["star"]) - 5
    jobs = [(f, N, reps, seed + i, H, [m for m in methods if N >= LEAST.get(m, 3)], rivals) for i, f in enumerate(frames) for N in NS if count(f) >= N]
    t0 = time.time()
    with Pool(workers) as p:
        for f, c in zip(frames, p.map(_clean, [(f, H["joint + plate prior"]) for f in frames], chunksize=4), strict=True):
            f["clean"] = c
        res = p.map(_score_frame, jobs, chunksize=2)
    every = [f.get("target", np.ones(len(f["star"]), bool)) for f in frames]
    clean = np.concatenate([f["clean"][k] for f, k in zip(frames, every, strict=True)])
    stars = np.concatenate([f["star"][k & f["clean"]] for f, k in zip(frames, every, strict=True)])
    info = dict(frames=len(frames), stars=len(set(stars)), detections=int(clean.sum()), blunders=float(1 - clean.mean()), fields=len({f["field"] for f in frames}))
    print(f"{info['frames']} test frames, {info['stars']} distinct stars, {info['fields']} units for the bootstrap; {100 * info['blunders']:.2f}% of test stars set aside as blunders [{time.time() - t0:.0f} s]")
    return dict(info=info, **summarise(res, methods))


def summarise(res, methods, lim=5.0):
    """Metrics per method and number of stars, on the same clean stars for all methods. No residual is dropped here; the fraction beyond
    ``lim`` predicted sigma is reported. Standard errors come from resampling fields, using sums per field."""
    table = {m: {} for m in methods}
    rng = np.random.default_rng(0)
    for N in NS:
        for m in methods:
            G = {}
            for field, n, o in res:
                if n == N and m in o:
                    G.setdefault(field, []).append(o[m])
            if not G:
                continue
            sums, E, CC, SS, lost = [], [], [], [], 0
            for v in G.values():
                e, C, S = (np.concatenate([x[i] for x in v]) for i in range(3))
                z = metrics.whiten(e, C)
                lost += int((np.sqrt((z**2).sum(1) / 2) > lim).sum())
                b = np.sqrt(np.einsum("nii->n", S) / 2) < 0.010
                sums.append([(z**2).sum(), 2 * len(z), (e[b] ** 2).sum(), 2 * b.sum()])
                E.append(e), CC.append(C), SS.append(S)
            s = metrics.summary(np.concatenate(E), np.concatenate(CC), np.concatenate(SS))
            table[m][N] = {**s, "beyond5": lost / s["n"], **_from_sums(np.array(sums), rng), "sums": np.array(sums).tolist()}
    show(table, methods, lim)
    return table


def _from_sums(q, rng):
    """Error ratio and rms, with standard errors from resampling fields; q has one row per field: sum z^2, its count, sum e^2, its count."""
    t = q[rng.integers(0, len(q), (1000, len(q)))].sum(1)
    a = q.sum(0)
    return dict(ratio=float(np.sqrt(a[0] / a[1])), ratio_se=float(np.std(np.sqrt(t[:, 0] / t[:, 1]))), rms=float(1e3 * np.sqrt(a[2] / a[3])), rms_se=float(1e3 * np.std(np.sqrt(t[:, 2] / t[:, 3]))))


def pool(tables):
    """One table from several that share no field, such as the two halves of the sky. Tables as read back from JSON."""
    rng, out = np.random.default_rng(0), {"info": {k: sum(t["info"][k] for t in tables) for k in ("frames", "stars", "detections", "fields")}}
    out["info"]["blunders"] = sum(t["info"]["blunders"] * t["info"]["detections"] for t in tables) / out["info"]["detections"]
    for m in tables[0]:
        if m == "info":
            continue
        out[m] = {}
        for N in tables[0][m]:
            r = [t[m][N] for t in tables if N in t[m]]
            n = np.array([x["n"] for x in r], float)
            out[m][N] = {**{k: float(sum(x[k] * w for x, w in zip(r, n, strict=True)) / n.sum()) for k in ("cov68", "cov95", "ell68", "ell95", "logp", "beyond5")}, "n": int(n.sum()), **_from_sums(np.concatenate([x["sums"] for x in r]), rng)}
    return out


def show(table, methods, lim=5.0):
    print(f"error ratio / rms of bright stars (mas) / % beyond {lim:.0f} sigma\n{'N':28s}" + "".join(f"{n:>17d}" for n in NS))
    for m in methods:
        print(f"{m:28s}" + "".join(f"{table[m][n]['ratio']:6.2f}/{table[m][n]['rms']:5.1f}/{100 * table[m][n]['beyond5']:4.1f} " if n in table[m] else f"{'-':>17s}" for n in NS))
    print("one-dimensional 68.3% / 95.4% coverage")
    for m in methods:
        print(f"{m:28s}" + "".join(f"{100 * table[m][n]['cov68']:9.1f}/{100 * table[m][n]['cov95']:5.1f}  " if n in table[m] else f"{'-':>17s}" for n in NS))
