"""What the posteriors of posterior.py would be without our tie: an ordinary fit to the reference stars, with one number per image for its error.

At each epoch the coordinates that SDSS gives are carried to Gaia by an affine transformation, fitted by unweighted least squares to the reference
stars brighter than G = 20, leaving out one by one those farther off than three times the scatter. Nothing that we learned from other images is
used, and color is ignored. The error of the tie is a single number, the same everywhere in the image and along both axes:

  scatter          the rms distance of the reference stars from the fit, per axis, for the degrees of freedom that are left
  standard error   the same divided by the square root of the number of stars

It is added to the error ellipse of the centroid of the white dwarf, which stays a 2 x 2 matrix. The sampler, the model of the epochs and the
priors are those of posterior.py. "As quoted" is the least-squares solution, which takes these errors at their word.

  python experiments/sdss/traditional.py       after dwarfs.py and posterior.py; writes experiments/results/sdss/dwarfs_traditional.json
"""

import json
from multiprocessing import Pool

import dwarfs
import numpy as np
import posterior
import record

from pybast import geometry, metrics

BRIGHT, CLIP, FEW = 20.0, 3.0, dwarfs.FEW
DRAWS, STEPS, BURN = 16, 3000, 1500  # draws of five reference stars for each white dwarf, and the length of their chains
ERRORS = ("scatter", "standard error")
VARIANTS = {"as above": {}, "stars to G=19": dict(bright=19.0), "stars to G=18": dict(bright=18.0), "all stars": dict(bright=30.0), "quadratic": dict(order=2), "our distortion of the camera": dict(survey=False)}


def one_number(f, d, refs=None, bright=BRIGHT, order=1, survey=True):
    """The white dwarf d in one image: offset from its DR4 track (mas), covariance of its centroid (mas^2), scatter of the reference stars about the
    fit (mas), and their number. ``refs`` limits the reference stars (their Gaia ids)."""
    i = int(np.flatnonzero(f["star"] == d)[0])
    good = np.flatnonzero((f["star"] != d) & (f["G"] < bright)) if refs is None else np.flatnonzero(np.isin(f["star"], refs))
    if refs is None and len(good) < 12:  # an image with few bright stars: take the twelve brightest
        o = np.argsort(f["G"])
        good = o[o != i][:12]
    u, (x, y) = f["a"] - f["survey"] if survey else f["u"], f["p"].T / 100
    A = np.c_[np.ones(len(x)), x, y, x**2, x * y, y**2][:, : 3 * order]
    while True:
        c = np.linalg.lstsq(A[good], u[good], rcond=None)[0]
        r = np.abs(u - A @ c)
        s = np.sqrt((r[good] ** 2).sum() / 2 / (len(good) - A.shape[1]))
        worst = good[np.argmax(r[good].max(1))]
        if r[worst].max() <= CLIP * s or len(good) <= A.shape[1] + 2:
            return 1e3 * (A[i] @ c - u[i]), 1e6 * (f["Sb"][i] - f["Sk"][i]), 1e3 * s, len(good)
        good = good[good != worst]


def ties(frames, d, which, refs=None, **how):
    """All epochs of one white dwarf: offsets and covariances for one choice of the error, and the median scatter and number of stars."""
    v = [one_number(f, d, None if refs is None else r, **how) for f, r in zip(frames, refs or frames, strict=True)]
    y, C, s, n = (np.array([q[i] for q in v]) for i in range(4))
    e = s if which == "scatter" else s / np.sqrt(n)
    return y, C + (e**2)[:, None, None] * np.eye(2), float(np.median(s)), float(np.median(n))


def sampled(r, G, y, C, k_err, seed, star, full):
    """The posterior for these epochs, by the code of posterior.py. A short chain and its summary unless ``full``."""
    r = dict(r, k_err=k_err, ours=dict(epochs=dict(offset=y, cov=C[:, [0, 0, 1], [0, 1, 1]])))
    if full:
        out = posterior.one((star, r, G, seed))[1]
        return dict(out, sampled_cov=np.cov(np.array(out["samples"]).T))
    t, z = np.array(r["mjd"]), k_err * np.c_[r["tanz_east"], r["tanz_north"]]
    w = 1 / np.trace(C, axis1=1, axis2=2)
    mid = (w * t).sum() / w.sum()
    chain, _, (m, V) = posterior.sample(y, C, geometry.motion_design(r["ra"], r["dec"], t, mid), z, seed=seed, steps=STEPS, burn=BURN)
    x, dr4, J = chain.reshape(-1, chain.shape[2]), np.r_[0, 0, r["dr4"][2:]], np.eye(5)
    J[0, 3] = J[1, 4] = (mid - geometry.MJD_J2017_5) / 365.25
    return dict(median=np.median(x[:, :5], 0) + dr4, sd=x[:, :5].std(0), sampled_cov=np.cov(x[:, :5].T), dr4=dr4, dr4_err=np.sqrt(np.diag(J @ G @ J.T)), least_squares=m + dr4, least_squares_cov=V, extra=np.percentile(x[:, 6], [50, 95]), bad=np.percentile(x[:, 7], [50, 95]))


def _all(a):
    star, r, G, frames, error, seed = a
    y, C, s, n = ties([f[1] for f in frames], int(star), error)
    return error, star, dict(sampled(r, G, y, C, 0.0, seed, star, True), scatter=s, references=n)


def _few(a):
    """One draw of five reference stars per image: our tie and the traditional ones from the same stars. The first draw is kept in full for one star."""
    star, r, G, frames, H, draw = a
    d, rng, full = int(star), np.random.default_rng([draw, int(star) % 2**31]), draw == 0 and star == posterior.SHOWN
    refs = [rng.choice(f["star"][(f["star"] != d) & (f["G"] < BRIGHT)], FEW, replace=False) for f, _, _ in frames]
    v = [dwarfs.place(o, p, d, H[i], q, ("ours",))["ours"] for (o, p, i), q in zip(frames, refs, strict=True)]
    out = dict(ours=sampled(r, G, 1e3 * np.array([x[0] for x in v]), 1e6 * np.array([x[1] for x in v]), r["k_err"], draw, star, full))
    for error in ERRORS:
        y, C, s, _ = ties([p for _, p, _ in frames], d, error, refs)
        out[error] = dict(sampled(r, G, y, C, 0.0, draw, star, full), scatter=s)
    return star, draw, out


PARTS = {"parallax": [2], "pm": [3, 4]}


def scores(rows, ours, stars, resample=4000):
    """How good the errors are, with DR4 as the truth: the effective error of pybast.metrics and its parts, for the sampled posterior and as quoted, and
    relative to our tie on the same rows, with the 95% range when the white dwarfs are resampled. Its square is how many times more epochs of the same kind
    the method needs for the same score."""
    stars = np.unique(stars, return_inverse=True)[1]
    n = stars.max() + 1
    w = np.array([np.bincount(b, minlength=n) for b in np.random.default_rng(0).integers(0, n, (resample, n))])
    one = lambda x, how, i: metrics.effective_error((np.array([r["median" if how == "sampled" else "least_squares"] for r in x]) - np.array([r["dr4"] for r in x]))[:, i],
                                                    np.array([r["sampled_cov" if how == "sampled" else "least_squares_cov"] for r in x])[np.ix_(range(len(x)), i, i)] + np.array([np.diag(np.square(r["dr4_err"])) for r in x])[np.ix_(range(len(x)), i, i)])
    out = {}
    for how in ("sampled", "quoted"):
        for name, i in PARTS.items():
            a, b = one(rows, how, i), one(ours, "sampled", i)
            d = np.bincount(stars, a["score"] - b["score"], minlength=n) / np.bincount(stars, minlength=n)
            q = np.exp((w @ d) / n)
            out[f"{how} {name}"] = dict({k: v for k, v in a.items() if k != "score"}, over_ours=np.exp(d.mean()), over_ours_range=np.percentile(q, [2.5, 97.5]), better_for_ours=int((d > 0).sum()))
    return out


def summary(rows, ours):
    """Over all rows (a white dwarf, or one draw for it): typical errors of parallax and proper motion, their ratios to the true differences from DR4, for
    the sampled posterior and as quoted; ``ours`` are the same rows with our tie, for the width relative to it."""
    get = lambda k, x=rows: np.array([r[k] for r in x])
    d, dr4_err, out = get("median") - get("dr4"), get("dr4_err"), {}
    q, V = get("least_squares") - get("dr4"), get("least_squares_cov")
    for name, delta, err in (("sampled", d, get("sd")), ("quoted", q, np.sqrt(np.einsum("nii->ni", V)))):
        tot = np.hypot(err, dr4_err)
        z = delta / tot
        out[name] = dict(parallax_err=np.median(err[:, 2]), parallax_ratio=np.sqrt(np.mean(z[:, 2] ** 2)), parallax_rms=np.sqrt(np.mean(delta[:, 2] ** 2)), pm_err=np.median(err[:, 3:]), pm_ratio=np.sqrt(np.mean(z[:, 3:] ** 2)), pm_rms=np.sqrt(np.mean(delta[:, 3:] ** 2)),
                         parallax_mean=np.average(delta[:, 2], weights=1 / tot[:, 2] ** 2), parallax_mean_err=(1 / tot[:, 2] ** 2).sum() ** -0.5)
    w = get("sd") / get("sd", ours)
    out.update(wider_parallax=np.median(w[:, 2]), wider_parallax_range=[w[:, 2].min(), w[:, 2].max()], wider_pm=np.median(w[:, 3:]), extra=np.median(get("extra")[:, 0]), bad=np.median(get("bad")[:, 0]), detected=int((get("median")[:, 2] > 3 * get("sd")[:, 2]).sum()))
    return out


def main():
    D = json.loads((record.RESULTS / "sdss" / "dwarfs.json").read_text())["stars"]
    ours = json.loads((record.RESULTS / "sdss" / "dwarfs_posterior.json").read_text())["stars"]
    G, X, H = dwarfs.catalog([int(k) for k in D])[1], dwarfs.corrected(), dwarfs.hypers()
    frames = {k: [X[q] for q in sorted((q for q in X if q[0] == int(k)), key=lambda q: X[q][0]["mjd"])] for k in D}
    with Pool(posterior.WORKERS) as p:
        A = p.map_async(_all, [(k, D[k], G[int(k)], frames[k], e, i) for i, k in enumerate(D) for e in ERRORS], chunksize=1)
        F = p.map(_few, [(k, D[k], G[int(k)], frames[k], H, n) for n in range(DRAWS) for k in D], chunksize=1)
        A = A.get()
    out = {e: {k: o for q, k, o in A if q == e} for e in ERRORS}
    S = {"all": {e: summary([out[e][k] for k in D], [ours[k] for k in D]) for e in ERRORS} | dict(ours=summary(list(ours.values()), list(ours.values())))}
    S["five"] = {m: summary([o[m] for _, _, o in F], [o["ours"] for _, _, o in F]) for m in ("ours", *ERRORS)}
    five = next(o for k, n, o in F if n == 0 and k == posterior.SHOWN)
    for o in ours.values():
        o["sampled_cov"] = np.cov(np.array(o["samples"]).T)
    Z = {"all": {m: scores(list((ours if m == "ours" else out[m]).values()), list(ours.values()), list(D)) for m in ("ours", *ERRORS)}, "five": {m: scores([o[m] for _, _, o in F], [o["ours"] for _, _, o in F], [k for k, _, _ in F]) for m in ("ours", *ERRORS)}}
    # does the picture depend on how the ordinary tie is made? Errors as quoted, no sampling
    V = {}
    for name, how in VARIANTS.items():
        rows = []
        for k, r in D.items():
            t = np.array(r["mjd"])
            y, C, s, _ = ties([f[1] for f in frames[k]], int(k), "scatter", **how)
            m, cov = posterior.least_squares(y, C, geometry.motion_design(r["ra"], r["dec"], t, t.mean()), np.zeros((len(t), 2)))
            rows.append((m[2], cov[2, 2] ** 0.5, r["dr4_err"][2], s))
        m, e, g, s = np.array(rows).T
        V[name] = dict(scatter=np.median(s), parallax_err=np.median(e), parallax_ratio=np.sqrt(np.mean(m**2 / (e**2 + g**2))))
    for where, x in S.items():
        for m, v in x.items():
            a, b = v["sampled"], v["quoted"]
            print(f"{where:4s} {m:14s} parallax ±{a['parallax_err']:.1f} mas (ratio {a['parallax_ratio']:.2f}), as quoted ±{b['parallax_err']:.1f} ({b['parallax_ratio']:.2f}); motion ±{a['pm_err']:.2f} ({a['pm_ratio']:.2f}), as quoted ±{b['pm_err']:.2f} ({b['pm_ratio']:.2f}); "
                  f"mean parallax difference {a['parallax_mean']:+.1f}±{a['parallax_mean_err']:.1f}; {v['wider_parallax']:.2f} ({v['wider_parallax_range'][0]:.2f} to {v['wider_parallax_range'][1]:.2f}) times as wide as ours; extra scatter {v['extra']:.0f} mas; {v['detected']} above 3 sigma")
    for where, x in Z.items():
        for m, v in x.items():
            for what, q in v.items():
                print(f"{where:4s} {m:14s} {what:17s} effective error {q['effective']:6.2f} = size {q['size']:.2f}, spread {q['spread']:.2f}, bias {q['bias']:.2f}; {q['over_ours']:.2f} ({q['over_ours_range'][0]:.2f} to {q['over_ours_range'][1]:.2f}) times ours; ours better for {q['better_for_ours']} of {len(D)}")
    for m, v in V.items():
        print(f"{m:30s} scatter {v['scatter']:.1f} mas, parallax ±{v['parallax_err']:.1f}, ratio {v['parallax_ratio']:.2f}")
    record.save("sdss/dwarfs_traditional", dict(stars=out, five=five, summary=S, scores=Z, variants=V, shown=posterior.SHOWN), [record.RESULTS / "sdss" / n for n in ("dwarfs.json", "dwarfs_posterior.json")] + dwarfs._inputs(),
                dict(bright=BRIGHT, clip=CLIP, few=FEW, draws=DRAWS, steps=STEPS, burn=BURN, steps_all=posterior.STEPS))


if __name__ == "__main__":
    main()
