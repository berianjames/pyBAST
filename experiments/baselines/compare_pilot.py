"""Compare the rival methods on the pilot's data: 68 SDSS Stripe 82 epochs of one field, 22 or 23 stars each, Gaia DR3.

Every star is predicted from N other stars of its own epoch. The epochs are split into two halves by alternate dates, as in
the pilot, and everything a method learns comes from the half it is not tested on. The random reference stars are the
pilot's and are the same for every method.

    OMP_NUM_THREADS=1 python compare_pilot.py [--procs 6]
    OMP_NUM_THREADS=1 python compare_pilot.py --unknown-affine 5e-4   (as if the plate of each epoch were unknown)
    OMP_NUM_THREADS=1 python compare_pilot.py --local-linear   (why the full recipe differs from the pilot's version)

Set PYBAST_PILOT if the pilot is not in ~/MyPapers/astrometry-paper/pilot.
"""

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
PILOT = Path(os.environ.get("PYBAST_PILOT", Path.home() / "MyPapers/astrometry-paper/pilot"))
sys.path[:0] = [str(HERE), str(PILOT)]
sys.dont_write_bytecode = True  # leave no __pycache__ in the pilot's folder

import common as pilot  # noqa: E402
import methods as M  # noqa: E402

NS = (5, 6, 8, 10, 15, None)  # None: all the others, 21 or 22
BRIGHT = 0.010  # arcsec; a coordinate counts as bright if its own quoted error is below this


# --------------------------------------------------------------------------------------------------------------- data


def load(slope=0.0):
    """The pilot's epochs in the form methods.py takes, with Gaia G magnitudes, as two halves. With slope, each epoch gets
    a random affine with that rms per element, because SDSS has already calibrated these positions."""
    epochs = pilot.epochs()
    with open(PILOT / "gaia_dr3_field.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["pmra"]]
    col = lambda *names: np.array([[float(r[n]) for n in names] for r in rows])
    place, motion, g = pilot.tan(*col("ra", "dec").T), col("pmra", "pmdec") / 1e3, col("phot_g_mean_mag")[:, 0]
    out = []
    for e in epochs:
        d = (e["x"] + e["u"])[:, None] - (place + motion * (e["mjd"] - 57388.5) / 365.25)
        d = np.hypot(*np.moveaxis(d, -1, 0))  # x + u is the Gaia position at this epoch, so the match is exact
        assert d.min(1).max() < 1e-6
        out.append(dict(xy=e["x"], u=e["u"], S=e["s2"][:, :, None] * np.eye(2), mag=g[d.argmin(1)], mjd=e["mjd"]))
    rng = np.random.default_rng(77)
    for e in out:
        e["u"] = e["u"] + slope * e["xy"] @ rng.normal(size=(2, 2))
    return pilot.halves(out)


def trials(test, half, n):
    """(exposure number, reference stars, target) for ties on n stars: the pilot's draws, in the pilot's order."""
    rng = np.random.default_rng(10 * half + NS.index(n))
    for k, e in enumerate(test):
        m = len(e["xy"])
        for i in range(m):
            o = np.setdiff1d(np.arange(m), [i])
            s = o if n is None or n >= len(o) else rng.choice(o, n, replace=False)
            if np.linalg.cond(pilot.H(e["xy"][s])) <= 60:
                yield k, s, i


# --------------------------------------------------------------------------------------------------------- the methods


def joint(train, query, hyper):
    """For reference, the pilot's joint tie (ours): the same Gaussian process, with the polynomial marginalised."""
    q, o, met = np.atleast_2d(query), hyper["order"], M._metric(hyper)
    c, s = M._frame(train["xy"])
    P, Q = M._poly(train["xy"], o, c, s), M._poly(q, o, c, s)
    m, C = np.empty((len(q), 2)), np.zeros((len(q), 2, 2))
    for a in (0, 1):
        k = lambda x, y, a=a: hyper["amp"][a] ** 2 * M._corr(M._r2(x, y, met[a]), hyper["shape"])
        L = np.linalg.cholesky(k(train["xy"], train["xy"]) + np.diag(train["S"][:, a, a] + hyper["scatter"][a] ** 2))
        A, y, B = np.split(np.linalg.solve(L, np.c_[P, train["u"][:, a], k(train["xy"], q)]), [P.shape[1], P.shape[1] + 1], axis=1)
        G = np.linalg.inv(A.T @ A)
        b = G @ A.T @ y
        R = Q - B.T @ A
        m[:, a] = (Q @ b + B.T @ (y - A @ b))[:, 0]
        C[:, a, a] = hyper["amp"][a] ** 2 + hyper["scatter"][a] ** 2 - (B**2).sum(0) + np.einsum("mi,ij,mj->m", R, G, R)
    return m, C


FUNCTIONS = dict(M.METHODS, joint=joint)
EITHER = [dict(order=1), dict(order=0)]
# label, method, whose fit_hyper, candidate settings, whether they are refitted at each N. With more than one candidate,
# cross-validation on the training half picks between them at each N.
ROWS = [
    ("affine, quoted errors", "affine_quoted", "affine_quoted", [{}], False),
    ("affine + fitted scatter (BP3M stand-in)", "affine_scatter", "affine_scatter", [{}], False),
    ("affine frozen, then GP", "fit_then_gp", "fit_then_gp", [{}], False),
    ("  the same through treegp", "treegp", "treegp", [{}], False),
    ("  hyperparameters tuned at each N", "fit_then_gp", "fit_then_gp", [dict(objective="loo")], True),
    ("local linear + control stars", "local_linear", "local_linear", [{}], True),
    ("  L may be up to 600 arcsec", "local_linear", "local_linear", [dict(grid=(60.0, 90.0, 150.0, 300.0, 600.0))], True),
    ("shift or affine + scatter", "affine_scatter", "affine_scatter", EITHER, False),
    ("shift or affine frozen, then GP", "fit_then_gp", "fit_then_gp", EITHER, False),
    ("  the same through treegp", "treegp", "treegp", EITHER, False),
    ("OURS (pilot): joint, affine", "joint", "fit_then_gp", [{}], False),
    ("OURS (pilot): joint, shift or affine", "joint", "fit_then_gp", EITHER, False),
]

_DATA = None


def _start(slope=0.0):
    global _DATA
    _DATA = load(slope)


def _fit(task):
    fitter, half, kw = task
    return M.METHODS[fitter].fit_hyper(_DATA[half], **kw)


def _choose(task):
    name, half, n, hypers = task
    return hypers[0] if len(hypers) == 1 else M.choose(FUNCTIONS[name], hypers, _DATA[half], n)


def _predict(task):
    """One line per target: epoch, residual (2), whitened residual (2), log density in mas^-2, bright (2)."""
    name, half, n, hyper = task
    test, out = _DATA[1 - half], []
    for k, s, i in trials(test, half, n):
        e, j = test[k], slice(i, i + 1)
        m, C = M.predict_star(FUNCTIONS[name], dict(xy=e["xy"][s], u=e["u"][s], S=e["S"][s], mag=e["mag"][s]), e["xy"][j], e["S"][j], hyper, e["mag"][j])
        r, L = e["u"][i] - m[0], np.linalg.cholesky(C[0])
        z = np.linalg.solve(L, r)
        own = np.diag(e["S"][i])
        out.append((2 * k + half, *r, *z, -0.5 * z @ z - np.log(np.diag(L)).sum() - np.log(2 * np.pi) - 2 * np.log(1e3), *(own < BRIGHT**2)))
    return np.array(out)


def run(rows=ROWS, ns=NS, procs=6, slope=0.0):
    """Fit, choose and predict. Returns {(row number, n): array of _predict} and {(row number, n): hyper used by half}."""
    with Pool(procs, initializer=_start, initargs=(slope,)) as pool:
        fits = {}
        for _, _, fitter, cands, per_n in rows:
            for half in (0, 1):
                for n in ns if per_n else (None,):
                    for kw in cands:
                        fits[fitter, half, repr(kw), n] = (fitter, half, dict(kw, n_ref=n) if per_n else kw)
        fits = dict(zip(fits, pool.map(_fit, fits.values(), chunksize=1), strict=True))
        keys = [(r, n, half) for r in range(len(rows)) for n in ns for half in (0, 1)]
        get = lambda r, n, half: [fits[rows[r][2], half, repr(kw), n if rows[r][4] else None] for kw in rows[r][3]]
        hyper = pool.map(_choose, [(rows[r][1], half, n, get(r, n, half)) for r, n, half in keys], chunksize=1)
        pred = pool.map(_predict, [(rows[r][1], half, n, h) for (r, n, half), h in zip(keys, hyper, strict=True)], chunksize=1)
    out, used = {}, {}
    for (r, n, _), p, h in zip(keys, pred, hyper, strict=True):
        out[r, n] = np.concatenate([out[r, n], p]) if (r, n) in out else p
        used.setdefault((r, n), []).append(h)
    return out, used


# --------------------------------------------------------------------------------------------------------- the metrics


def metrics(p, draws=400, seed=0):
    """Each metric as (value, bootstrap error over epochs), plus the epoch sums of the log density for paired tests."""
    epochs = np.arange(int(p[:, 0].max()) + 1)
    hot = (p[:, 0].astype(int)[:, None] == epochs).astype(float)
    z, b = p[:, 3:5], p[:, 6:8]
    cols = np.stack([np.ones(len(p)), z.sum(1), (z**2).sum(1), (np.abs(z) < 1).sum(1), (np.abs(z) < 2).sum(1), (b * p[:, 1:3] ** 2).sum(1), b.sum(1), p[:, 5]], axis=1)
    sums = hot.T @ cols
    w = np.random.default_rng(seed).multinomial(len(epochs), np.full(len(epochs), 1 / len(epochs)), draws)

    def f(s):
        n, z1, z2, c68, c95, r2, nb, lp = s.T
        return np.stack([np.sqrt(z2 / (2 * n) - (z1 / (2 * n)) ** 2), 100 * c68 / (2 * n), 100 * c95 / (2 * n), 1e3 * np.sqrt(r2 / nb), lp / n])

    value, error = f(sums.sum(0)[None])[:, 0], f(w @ sums).std(1)
    return dict(zip(("ratio", "cov68", "cov95", "rms", "logp"), zip(value, error, strict=True), strict=True)), (sums[:, 7], sums[:, 0], w)


def report(out, rows=ROWS, ns=NS):
    res = {k: metrics(p) for k, p in out.items()}
    names = ["all (~22)" if n is None else str(n) for n in ns]

    def block(title, cell, width=13):
        print(f"\n{title}\n{'reference stars':42s}" + "".join(f"{n:>{width}s}" for n in names))
        for r, row in enumerate(rows):
            print(f"{row[0]:42s}" + "".join(f"{cell(r, n):>{width}s}" for n in ns))

    pm = lambda key, d: lambda r, n: f"{res[r, n][0][key][0]:.{d}f} +- {res[r, n][0][key][1]:.{d}f}"
    block("ERROR RATIO: standard deviation of the whitened residuals; 1.00 is honest, more is overconfident", pm("ratio", 2))
    block("COVERAGE of the nominal 68.3 / 95.4% intervals, in %", lambda r, n: f"{res[r, n][0]['cov68'][0]:.0f} / {res[r, n][0]['cov95'][0]:.0f}")
    block("RMS per coordinate where the star's own error is below 10 mas, in mas", pm("rms", 1))
    block("MEAN LOG PREDICTIVE DENSITY per star, natural log, positions in mas", lambda r, n: f"{res[r, n][0]['logp'][0]:.3f}")
    ref = next((r for r, row in enumerate(rows) if row[0].startswith("OURS")), None)
    if ref is not None:

        def gain(r, n):
            (a, m, w), (b, _, _) = res[r, n][1], res[ref, n][1]
            d = (w @ (a - b)) / (w @ m)
            return f"{(a - b).sum() / m.sum():+.3f} +- {d.std():.3f}"

        block(f"LOG DENSITY MINUS THAT OF '{rows[ref][0]}', same stars, bootstrap over epochs", gain, 18)
    return res


def local_linear_steps():
    """From the pilot's simplified local-linear recipe to the full one, all other stars as references: a list of
    (what changed, array of _predict)."""
    global _DATA
    import kernels as simple

    _DATA = load()
    old = [[dict(x=e["xy"], u=e["u"], s2=np.einsum("naa->na", e["S"])) for e in half] for half in _DATA]
    rows = lambda half, L: [np.stack([simple.local(e, a, L) for a in (0, 1)]) for e in half]  # (coordinate, star, 3)
    L = [min((60.0, 90.0, 150.0, 300.0), key=lambda L, h=h: pilot.score(np.concatenate([r.reshape(-1, 3) for r in rows(h, L)]))[0]) for h in old]
    first = []
    for h in (0, 1):
        for k, r in enumerate(rows(old[1 - h], L[h])):
            z = r[..., 0] / np.sqrt(r[..., 1])
            logp = -0.5 * (z**2 + np.log(r[..., 1])).sum(0) - np.log(2 * np.pi) - 2 * np.log(1e3)
            first.append(np.c_[np.full(z.shape[1], 2 * k + h), r[..., 0].T, z.T, logp, r[..., 2].T < BRIGHT**2])
    steps = [(f"the pilot's code (L = {L[0]:.0f}, {L[1]:.0f} arcsec for the two halves)", np.concatenate(first))]
    kw = dict(per_coordinate=True, clip_about="mad", match_mag=False, floor_how="minimum")
    for label, change in (("query star kept out of its controls' fits too", {}), ("one factor over both coordinates", dict(per_coordinate=False)),
                          ("beyond 4 sigma means 4 x rms, not 4 x MAD", dict(clip_about="rms")), ("controls within 1.5-2 mag", dict(match_mag=True)),
                          ("5 mas floor added in quadrature, not a minimum: the full recipe", dict(floor_how="added"))):
        kw = dict(kw, **change)
        steps.append((label, np.concatenate([_predict(("local_linear", h, None, dict(kw, L=L[h]))) for h in (0, 1)])))
    return steps


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--unknown-affine", type=float, default=0.0, metavar="SLOPE", help="add a random affine with this rms slope to every epoch")
    ap.add_argument("--local-linear", action="store_true", help="explain the local-linear recipe step by step, and stop")
    args = ap.parse_args()
    if args.local_linear:
        for label, p in local_linear_steps():
            v = metrics(p)[0]
            print(f"{label:62s} error ratio {v['ratio'][0]:.2f}  coverage {v['cov68'][0]:.0f} / {v['cov95'][0]:.0f}  rms {v['rms'][0]:.1f} mas")
        sys.exit()
    t = time.time()
    out, used = run(procs=args.procs, slope=args.unknown_affine)
    report(out)
    print("\nchosen at each N, for the two halves:")
    for r, row in enumerate(ROWS):
        if len(row[3]) > 1:
            print(f"{row[0]:42s} polynomial order {[tuple(h['order'] for h in used[r, n]) for n in NS]}")
        elif row[1] == "local_linear":
            print(f"{row[0]:42s} L (arcsec) {[tuple(int(h['L']) for h in used[r, n]) for n in NS]}")
    print(f"\n{sum(len(p) for p in out.values())} predictions, {len(out[0, None])} per method with all stars; {time.time() - t:.0f} s with {args.procs} processes")
