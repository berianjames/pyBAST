"""The few-star test, the same for every telescope: predict stars of an exposure from N others, with every method.

A frame is a dict:
  p       (n, 2)     nominal tangent-plane positions, arcsec, from a map that was not fitted to this exposure
  u       (n, 2)     reference position minus p, arcsec
  S       (n, 2, 2)  covariance of u from the catalogs alone, arcsec^2
  extra   (n, k)     covariates such as color; G (n,) magnitudes; star (n,) ids; center (2,); mjd
  field              the unit that is resampled for standard errors: a patch of sky, or a night
  ref, target        optional masks: which stars may serve as references, and which are predicted; all by default

Every method gets the same draws of reference stars, the same corrections to the positions, and the same factor on the quoted errors.
"""

import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

from pybast import Hyper, Tie, fit_hyper, metrics, plate_covariance

sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))

NS = (3, 4, 5, 6, 8, 12, 20, 40)
LEAST = {"fit_then_gp": 4, "fit_then_gp chosen": 3, "local_linear": 5, "joint": 4, "no distortion": 4}  # stars a method needs before it can be scored at all
INF = float("inf")


def subset(frames, n, seed):
    return [frames[i] for i in np.sort(np.random.default_rng(seed).permutation(len(frames))[:n])]


def exposures(frames):
    """The reference stars of each frame, as pybast.fit_hyper wants them."""
    pick = lambda f: f.get("ref", np.ones(len(f["p"]), bool))
    return [(f["p"][k], f["u"][k], f["S"][k], f["center"], f["extra"][k]) for f in frames for k in [pick(f)]]


def learn(frames, start, workers):
    """Hyperparameters of our model and of the same model with parts removed, from training frames."""
    ex, t0 = exposures(frames), time.time()
    full = fit_hyper(ex, start, free=("amp", "scale", "jitter", "amp_spread", "err_scale", "plate_sd", "plate_cov", "extra_sd"), workers=workers).hyper
    print(f"[{time.time() - t0:.0f} s]")
    nod = fit_hyper(ex, full.without_distortion(), free=("jitter", "err_scale", "plate_sd", "plate_cov"), workers=workers).hyper
    nodf = fit_hyper(ex, nod.flat(), free=("jitter", "err_scale"), workers=workers).hyper
    flat = fit_hyper(ex, full.flat(), free=("amp", "scale", "jitter", "amp_spread", "err_scale"), workers=workers).hyper
    H = {"joint + plate prior": full, "joint": flat, "no distortion + plate prior": nod, "no distortion": nodf}
    for k, v in H.items():
        print(k, v)
    return H


def distortion_difference(h, r):
    """rms difference per axis (mas) between the distortions of two stars r arcsec apart, over both axes and both directions."""
    k = {"exp": lambda x: np.exp(-x), "matern32": lambda x: (1 + np.sqrt(3) * x) * np.exp(-np.sqrt(3) * x)}[h.family]
    return float(1e3 * np.sqrt(np.exp(2 * h.amp_spread**2) * np.mean([2 * a**2 * (1 - k(r / s)) for a in h.amp for s in h.scale])))


def linear_terms(frames, h, workers):
    """How much images differ in scale, rotation and the two shears: standard deviations, as displacements in mas at plate_scale from the centre.
    From the frames alone, without the pull toward equal terms that the prior has."""
    A = np.array([[1, 0, 0, 1], [0, 1, -1, 0], [1, 0, 0, -1], [0, 1, 1, 0]]) / 2  # columns: x to east, x to north, y to east, y to north
    C = plate_covariance(exposures(frames), h, workers=workers)
    each = 1e3 * np.sqrt(np.diag(C))
    return dict(zip(("scale", "rotation", "shear_plus", "shear_cross"), map(float, 1e3 * np.sqrt(np.diag(A @ C @ A.T))), strict=True)) | dict(least=float(each.min()), most=float(each.max()))


def _fit_rival(method, exposures, kw):
    return method.fit_hyper(exposures, **kw)


def _tune(args):
    """The recipe tuned for ties on N stars: Gaussian process and scatter by its own leave-one-out predictions, for one polynomial order."""
    import methods as M

    ex, order, N, clip, shape = args
    return M.fit_then_gp.fit_hyper(ex, order=order, objective="loo", n_ref=N, clip=clip, shape=shape)


def learn_rivals(frames, workers, n_gp=80, clip=5.0, local=True, shape="M32", err_scale=None, chosen=False, tuned=True):
    """Settings of the rival methods, from the same training frames.

    fit_then_gp          an affine fitted first and frozen, then a Gaussian process; one set of hyperparameters for every N, by marginal likelihood
    fit_then_gp tuned    the same recipe tuned separately for each N, both the polynomial order and the process, by how well it predicts
                         training stars. This is the kindest version we know.
    fit_then_gp chosen   only the order is chosen at each N; the process keeps its one set of hyperparameters
    local_linear         El-Badry et al. 2026, for each N and for all stars of an image
    The factor on the quoted errors that our model learns is a property of the catalogs, so the rivals get it too; it is learned here with the
    plain affine model. The Gaussian processes are fitted to the first n_gp frames, which takes most of the time. ``chosen``, ``tuned`` and
    ``local`` say which of the last three are wanted.
    """
    import methods as M

    pick = lambda f: f.get("ref", np.ones(len(f["p"]), bool))
    if err_scale is None:
        err_scale = fit_hyper(exposures(frames), Hyper(amp=(1e-9, 1e-9), jitter=(0.01, 0.01), amp_spread=0.0, p_out=0.02, sig_out=0.2), free=("jitter", "err_scale"), workers=workers).hyper.err_scale
    ex = [dict(xy=f["p"][k], u=f["u"][k], S=f["S"][k] * err_scale**2, mag=f["G"][k]) for f in frames for k in [pick(f)]]
    jobs = {("order", o): (M.fit_then_gp, ex[:n_gp], dict(order=o, clip=clip, shape=shape)) for o in (0, 1, 2)}
    if local:
        jobs.update({("local_linear", n or "all"): (M.local_linear, ex, dict(n_ref=n, grid=(60.0, 90.0, 150.0, 300.0, 600.0))) for n in (*NS, None) if n is None or n >= 5})
    tune = [(ex[:n_gp], o, n, clip, shape) for n in NS for o in (0, 1, 2) if tuned and n >= (3, 5, 12)[o]]
    with Pool(workers) as p:
        fits = p.starmap_async(_fit_rival, jobs.values(), chunksize=1)
        best = p.map(_tune, tune, chunksize=1)
        out = dict(zip(jobs, fits.get(), strict=True))
        orders = [out.pop(("order", o)) for o in (0, 1, 2)]
        out["fit_then_gp"] = orders[1]
        if tuned:
            per = {n: [h for t, h in zip(tune, best, strict=True) if t[2] == n] for n in NS}
            out.update(zip([("fit_then_gp tuned", n) for n in NS], p.starmap(M.choose, [(M.fit_then_gp, per[n], ex[:n_gp], n) for n in NS]), strict=True))
        if chosen:
            out.update(zip([("fit_then_gp chosen", n) for n in NS], p.starmap(M.choose, [(M.fit_then_gp, orders, ex[:n_gp], n) for n in NS]), strict=True))
    out["err_scale"] = float(err_scale)
    for k, v in out.items():
        print(k, {a: np.round(b, 5).tolist() if isinstance(b, np.ndarray) else b for a, b in v.items()} if isinstance(v, dict) else round(v, 3))
    return out


def _clean(args):
    """Stars within ``limit`` sigma of the prediction from all the frame's other stars, and not in ``skip``. Judged once, so that every method
    is scored on the same ones."""
    f, h, limit, skip = (*args, 5.0, ())[:4]
    r, _, C = Tie(f["p"], f["u"], f["S"], h, center=f["center"], extra=f["extra"]).leave_one_out()
    return (np.sqrt((metrics.whiten(r, C) ** 2).sum(1) / 2) < limit) & ~np.isin(f["star"], list(skip))


def _score_frame(args):
    f, N, reps, seed, H, methods, rivals = args
    rng = np.random.default_rng([seed, N])
    n = len(f["star"])
    ref, target = (np.flatnonzero(f[k]) if k in f else np.arange(n) for k in ("ref", "target"))
    out = {m: [] for m in methods}
    for rep in range(reps):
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

                    h, q = rivals.get((m, N), rivals.get(m)), rivals["err_scale"] ** 2
                    mu, C = M.predict_star(getattr(M, m.split()[0]), dict(xy=f["p"][a], u=f["u"][a], S=q * f["S"][a], mag=f["G"][a]), f["p"][b], q * f["S"][b], h, f["G"][b])
            except (ValueError, np.linalg.LinAlgError):
                continue
            out[m].append((f["u"][b] - mu, C, f["S"][b], f["star"][b], np.full(len(b), rep)))
    return f["field"], N, {m: tuple(np.concatenate([g[i] for g in v]) for i in range(5)) for m, v in out.items() if v}


def score(frames, H, rivals, workers, reps=6, seed=0, stars_too=False, limit=5.0, skip=()):
    """Table of metrics per method and number of stars. With stars_too, standard errors come from resampling stars as well as fields, which
    is needed when the same few stars are in every frame. Stars beyond ``limit`` sigma, or in ``skip``, are not scored."""
    methods = list(H) + [m for m in ("fit_then_gp", "fit_then_gp tuned", "fit_then_gp chosen", "local_linear") if rivals and (m in rivals or (m, NS[-1]) in rivals)]
    count = lambda f: int(f["ref"].sum()) if "ref" in f else len(f["star"]) - 5
    jobs = [(f, N, reps, seed + i, H, [m for m in methods if N >= LEAST.get(m, 3)], rivals) for i, f in enumerate(frames) for N in NS if count(f) >= N]
    t0 = time.time()
    with Pool(workers) as p:
        for f, c in zip(frames, p.map(_clean, [(f, H["joint + plate prior"], limit, skip) for f in frames], chunksize=4), strict=True):
            f["clean"] = c
        res = p.map(_score_frame, jobs, chunksize=2)
    every = [f.get("target", np.ones(len(f["star"]), bool)) for f in frames]
    clean = np.concatenate([f["clean"][k] for f, k in zip(frames, every, strict=True)])
    stars = np.concatenate([f["star"][k & f["clean"]] for f, k in zip(frames, every, strict=True)])
    info = dict(frames=len(frames), stars=len(set(stars)), detections=int(clean.sum()), blunders=float(1 - clean.mean()), fields=len({f["field"] for f in frames}))
    print(f"{info['frames']} test frames, {info['stars']} distinct stars, {info['fields']} units for the bootstrap; {100 * info['blunders']:.2f}% of test stars set aside as blunders [{time.time() - t0:.0f} s]")
    return dict(info=info, **summarise(res, methods, stars_too))


def _worst(q, share=0.01):
    """The part of a sum of squares that its largest values contribute."""
    q = np.sort(q)
    return float(q[-max(1, int(round(share * len(q)))):].sum() / q.sum())


def summarise(res, methods, stars_too=False):
    """Metrics per method and number of stars, on the same stars for all methods. Nothing is dropped here.

    ratio, rms           root mean squares over all predictions; rms over bright stars, mas
    ratio_median         the same ratio judged from the median, for the typical star
    rms_median           the median over ties of the rms error of a tie's bright stars, mas
    worst_z, worst_e     share of the sum of squares that comes from the worst 1% of predictions, for the ratio and for the rms
    frame_lo, frame_hi   5th and 95th percentile of the ratio of single frames
    """
    table = {m: {} for m in methods}
    rng = np.random.default_rng(0)
    for N in NS:
        for m in methods:
            cells, E, CC, SS, ties, single = {}, [], [], [], [], []
            for field, n, o in res:
                if n != N or m not in o:
                    continue
                e, C, S, star, rep = o[m]
                z2 = (metrics.whiten(e, C) ** 2).sum(1)
                e2, b = (e**2).sum(1), np.sqrt(np.einsum("nii->n", S) / 2) < 0.010
                single.append(np.sqrt(z2.mean() / 2))
                ties += [np.sqrt(e2[b & (rep == r)].mean() / 2) for r in np.unique(rep) if (b & (rep == r)).any()]
                keys = star if stars_too else np.zeros(len(star), int)
                for s in np.unique(keys):
                    k = keys == s
                    c = cells.setdefault((field, int(s)), np.zeros(4))
                    c += [z2[k].sum(), 2 * k.sum(), e2[k & b].sum(), 2 * (k & b).sum()]
                E.append(e), CC.append(C), SS.append(S)
            if not cells:
                continue
            E, CC, SS = (np.concatenate(x) for x in (E, CC, SS))
            z, bright = metrics.whiten(E, CC), np.sqrt(np.einsum("nii->n", SS) / 2) < 0.010
            q, unit = np.array(list(cells.values())), [np.unique(u, return_inverse=True)[1] for u in zip(*cells, strict=True)]
            table[m][N] = dict(n=len(E), cov68=metrics.coverage_1d(z), cov95=metrics.coverage_1d(z, 0.9545), logp=metrics.log_density(E, CC), beyond5=float(((z**2).sum(1) / 2 > 25).mean()), ratio_median=float(1.4826 * np.median(np.abs(z))), rms_median=float(1e3 * np.median(ties)),
                               worst_z=_worst((z**2).sum(1)), worst_e=_worst((E[bright] ** 2).sum(1)), frame_lo=float(np.percentile(single, 5)), frame_hi=float(np.percentile(single, 95)), **_from_sums(q, rng, unit if stars_too else unit[:1]))
            if not stars_too:
                table[m][N]["sums"] = q.tolist()
    show(table, methods)
    return table


def _from_sums(q, rng, units=None, n=1000):
    """Error ratio and rms, with standard errors from resampling every kind of unit; q has one row per cell: sum z^2, its count, sum e^2, its count."""
    w = np.ones((n, len(q)))
    for u in units if units is not None else [np.arange(len(q))]:
        k = u.max() + 1
        w *= np.array([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n)])[:, u]
    t, a = w @ q, q.sum(0)
    return dict(ratio=float(np.sqrt(a[0] / a[1])), ratio_se=float(np.std(np.sqrt(t[:, 0] / t[:, 1]))), rms=float(1e3 * np.sqrt(a[2] / a[3])), rms_se=float(1e3 * np.std(np.sqrt(t[:, 2] / t[:, 3]))))


def pool(tables):
    """One table from several that share no field, such as the two halves of the sky. Tables as read back from JSON. Medians and percentiles
    are averaged."""
    rng, out = np.random.default_rng(0), {"info": {k: sum(t["info"][k] for t in tables) for k in ("frames", "stars", "detections", "fields")}}
    out["info"]["blunders"] = sum(t["info"]["blunders"] * t["info"]["detections"] for t in tables) / out["info"]["detections"]
    for m in tables[0]:
        if m == "info":
            continue
        out[m] = {}
        for N in tables[0][m]:
            r = [t[m][N] for t in tables if N in t[m]]
            n = np.array([x["n"] for x in r], float)
            mean = {k: float(sum(x[k] * w for x, w in zip(r, n, strict=True)) / n.sum()) for k in r[0] if k not in ("n", "sums", "ratio", "ratio_se", "rms", "rms_se")}
            out[m][N] = {**mean, "n": int(n.sum()), **_from_sums(np.concatenate([x["sums"] for x in r]), rng)}
    return out


def show(table, methods):
    line = lambda m, f, w: f"{m:28s}" + "".join(f(table[m][n]) if n in table[m] else f"{'-':>{w}s}" for n in NS)
    print(f"error ratio / rms of bright stars (mas) / median tie's rms\n{'N':28s}" + "".join(f"{n:>18d}" for n in NS))
    for m in methods:
        print(line(m, lambda r: f"{r['ratio']:6.2f}/{r['rms']:5.1f}/{r['rms_median']:5.1f}", 18))
    print("ratio from the median, and coverage of nominal 68.3 / 95.4% intervals")
    for m in methods:
        print(line(m, lambda r: f"{r['ratio_median']:6.2f}/{100 * r['cov68']:5.1f}/{100 * r['cov95']:5.1f}", 18))
