"""Ties judged by the color of the star that is predicted, for several treatments of color. Shared by the experiments on both telescopes."""

from multiprocessing import Pool

import fewstar
import numpy as np

from pybast import Tie, metrics

NS = (3, 4, 5, 6, 8, 12, 20, 40)
GROUPS = {"blue": (-1.0, 0.7), "middle": (0.7, 2.0), "red": (2.0, 6.0), "all": (-1.0, 6.0)}  # BP-RP


def _frame(args):
    fs, hyper, seed, reps, ns = args
    f = next(iter(fs.values()))
    ref, target = (np.flatnonzero(f[k]) if k in f else np.arange(len(f["star"])) for k in ("ref", "target"))
    out = []
    for N in ns:
        rng = np.random.default_rng([seed, N])
        if len(ref) < N + ("ref" not in f) * 5:
            continue
        for _ in range(reps):
            a = ref[rng.permutation(len(ref))[:N]]
            b = np.setdiff1d(target, a)
            b = b[f["clean"][b] & np.isfinite(f["color"][b])]
            for i, (t, g) in enumerate(fs.items()):
                mu, C = Tie(g["p"][a], g["u"][a], g["S"][a], hyper[t], center=g["center"], extra=g["extra"][a]).predict(g["p"][b], g["S"][b], extra=g["extra"][b])
                e = g["u"][b] - mu
                z = np.array([np.sin(g["q"]), np.cos(g["q"])])  # toward the zenith
                bright = np.sqrt(np.einsum("nii->n", g["S"][b]) / 2) < 0.010
                out.append(np.c_[np.full(len(b), N), np.full(len(b), i), g["color"][b], bright, e, metrics.whiten(e, C), e @ z, np.full(len(b), g["tanz"]), g["star"][b] % 2**40])
    return f["field"], np.concatenate(out) if out else np.zeros((0, 11))


def pool(tables):
    """One table from several that share no star: mean squares weighted by the number of predictions, and standard errors to match."""
    out = {}
    for t in tables[0]:
        out[t] = {}
        for g in tables[0][t]:
            out[t][g] = {}
            for N in tables[0][t][g]:
                r = [x[t][g][N] for x in tables if N in x[t].get(g, {})]
                n, b = (np.array([v[c] for v in r], float) for c in ("n", "bright"))
                get = lambda c: np.array([v[c] for v in r])  # noqa: B023
                ratio, rms = np.sqrt((n * get("ratio") ** 2).sum() / n.sum()), np.sqrt((b * get("rms") ** 2).sum() / b.sum())
                out[t][g][N] = dict(n=int(n.sum()), bright=int(b.sum()), stars=int(get("stars").sum()), ratio=ratio, ratio_se=np.sqrt(((n * get("ratio") * get("ratio_se")) ** 2).sum()) / n.sum() / ratio, rms=rms, rms_se=np.sqrt(((b * get("rms") * get("rms_se")) ** 2).sum()) / b.sum() / rms,
                                    up=(b * get("up")).sum() / b.sum(), up_se=np.sqrt(((b * get("up_se")) ** 2).sum()) / b.sum())
    return out


def score(versions, hyper, workers, reps=6, seed=5, ns=NS, stars_too=False):
    """versions[treatment] = the same frames, corrected in that way. Error ratio, rms and mean error toward the zenith of bright stars, by color.

    Standard errors come from resampling the frames' fields, and with stars_too also the stars, as in fewstar.score."""
    names = list(versions)
    frames = [dict(zip(names, fs, strict=True)) for fs in zip(*versions.values(), strict=True)]
    with Pool(workers) as p:
        clean = p.map(fewstar._clean, [(f[names[-1]], hyper[names[-1]]) for f in frames], chunksize=4)
        for f, c in zip(frames, clean, strict=True):
            for g in f.values():
                g["clean"] = c
        R = p.map(_frame, [(f, hyper, seed + i, reps, ns) for i, f in enumerate(frames)], chunksize=2)
    X = np.concatenate([np.c_[np.full(len(r), i), r] for i, (_, r) in enumerate(R)])
    units = [np.unique([u for u, _ in R], return_inverse=True)[1][X[:, 0].astype(int)]]
    if stars_too:
        units.append(np.unique(X[:, 11], return_inverse=True)[1])
    cells, cell = np.unique(np.stack(units, 1), axis=0, return_inverse=True)
    cell = cell.ravel()
    rng, table = np.random.default_rng(0), {t: {} for t in names}
    W = np.ones((500, len(cells)))  # weight of each cell in each resampling
    for u in cells.T:
        n = u.max() + 1
        W *= np.array([np.bincount(d, minlength=n) for d in rng.integers(0, n, (500, n))])[:, u]
    sums = lambda v, k: np.bincount(cell[k], v[k], minlength=len(cells))
    for i, t in enumerate(names):
        for N in ns:
            for g, (lo, hi) in GROUPS.items():
                k = (X[:, 1] == N) & (X[:, 2] == i) & (X[:, 3] >= lo) & (X[:, 3] < hi)
                b = k & (X[:, 4] == 1)
                if b.sum() < 30:
                    continue
                e2, z2, up = (X[:, 5:7] ** 2).mean(1), (X[:, 7:9] ** 2).mean(1), X[:, 9]
                stat = lambda v, q, root: (lambda s, n: ((s.sum() / n.sum()) ** root, (W @ s / np.maximum(W @ n, 1)) ** root if root != 1 else W @ s / np.maximum(W @ n, 1)))(sums(v, q), sums(np.ones(len(X)), q))
                (r, rs), (m, ms), (u, us) = stat(z2, k, 0.5), stat(e2, b, 0.5), stat(up, b, 1)
                table[t].setdefault(g, {})[N] = dict(n=int(k.sum()), bright=int(b.sum()), stars=len(np.unique(X[k, 11])), ratio=r, ratio_se=rs.std(), rms=1e3 * m, rms_se=1e3 * ms.std(), up=1e3 * u, up_se=1e3 * us.std())
    for g in GROUPS:
        print(f"{g}: error ratio / rms (mas) / mean error toward the zenith (mas), bright stars")
        for t in names:
            print(f"  {t:10s}" + "".join(f"{v['ratio']:6.2f}/{v['rms']:5.1f}/{v['up']:+5.1f}" for v in table[t].get(g, {}).values()))
    return dict(table=table, groups={g: list(v) for g, v in GROUPS.items()}, frames=len(frames), reps=reps, hyper={t: {k: v for k, v in vars(h).items()} for t, h in hyper.items()})
