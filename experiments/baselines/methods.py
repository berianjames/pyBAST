"""Rival methods for tying an image to a reference frame, all behind one interface.

    mean, cov = method(train, query, hyper)

train   dict(xy=(N,2), u=(N,2), S=(N,2,2)), optionally mag=(N,). Positions and offsets u = reference - measured in
        arcsec; S is the total measurement covariance of each star (reference + centroid) in arcsec^2.
query   (M,2) positions in arcsec.
hyper   dict, normally from method.fit_hyper(list_of_exposures), each exposure being a dict like train.
mean    (M,2) predicted u.
cov     (M,2,2) covariance of the frame there. It leaves out the query star's own centroid noise and includes any
        extra scatter the method claims: hyper["scatter"]**2 on the diagonal for affine_scatter, fit_then_gp and
        treegp_method, and the rescaling of the errors for local_linear (see its docstring).

To score a measured star use predict_star(), which adds the star's own noise the way each recipe does. No method is given
the query star's u. The caller leaves the query star out of train, and its exposure out of the list for fit_hyper.

README.md gives the source of each recipe, the choices made where a paper is ambiguous, and what each choice costs.
"""

import contextlib
import functools
import io
import warnings

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import gamma, kv

# ---------------------------------------------------------------------------------------------------- shared pieces


def _frame(xy):
    """Centre and size of a star field, so that polynomials are well conditioned wherever the origin is."""
    c = xy.mean(0)
    return c, np.sqrt(((xy - c) ** 2).sum(1).mean()) or 1.0


def _n_terms(order):
    return (order + 1) * (order + 2) // 2


def _poly(xy, order, c, s):
    """All terms x^i y^j with i + j <= order."""
    x, y = ((xy - c) / s).T
    return np.stack([x ** (d - j) * y**j for d in range(order + 1) for j in range(d + 1)], axis=1)


def _tie(xy, u, S, q, order):
    """Polynomial tie by generalised least squares with a 2x2 covariance per star.

    Returns the prediction at q, its covariance from S alone, and the residuals of the fitted stars."""
    k = _n_terms(order)
    if len(xy) < k:
        raise ValueError(f"{len(xy)} stars cannot fix the {k} terms per coordinate of an order-{order} tie")
    c, s = _frame(xy)
    P, Q = _poly(xy, order, c, s), _poly(q, order, c, s)
    W = np.linalg.inv(S)
    C = np.linalg.inv(np.einsum("nk,nab,nl->kalb", P, W, P).reshape(2 * k, 2 * k))
    b = (C @ np.einsum("nk,nab,nb->ka", P, W, u).ravel()).reshape(k, 2)
    return Q @ b, np.einsum("mk,kalb,ml->mab", Q, C.reshape(k, 2, k, 2), Q), u - P @ b


def _diag(v):
    return np.diag(np.broadcast_to(np.asarray(v, float), 2))


def predict_star(method, train, query, query_S, hyper, query_mag=None):
    """Mean and total covariance of the measured u of stars at query: the frame plus the stars' own noise query_S."""
    mean, cov = method(train, query, dict(hyper, query_S=query_S, query_mag=query_mag))
    return mean, cov + query_S


def take(e, k):
    """The stars k of an exposure."""
    return {name: np.asarray(e[name])[k] for name in ("xy", "u", "S", "mag", "target") if name in e}


def leave_out(e, i):
    """The exposure without star i."""
    return take(e, np.arange(len(e["xy"])) != i)


def thin(exposures, n_ref, seed=0, repeats=3):
    """Cut exposures into random groups of n_ref + 1 stars, so that leaving one out is a tie on n_ref stars.
    With n_ref None, or no more stars than that, an exposure is kept whole."""
    rng, out = np.random.default_rng(seed), []
    for e in exposures:
        n, g = len(e["xy"]), None if n_ref is None else n_ref + 1
        if g is None or n <= g:
            out.append(e)
            continue
        for _ in range(repeats):
            out += [take(e, i) for i in rng.permutation(n)[: n - n % g].reshape(-1, g)]
    return out


def well_posed(xy, limit=60.0):
    """Which stars can be left out without the rest lying (nearly) on a line. The limit is the pilot's."""
    ok = np.zeros(len(xy), bool)
    for i in range(len(xy)):
        r = np.delete(xy, i, 0)
        ok[i] = len(r) > 2 and np.linalg.cond(_poly(r, 1, *_frame(r))) < limit
    return ok


def choose(method, hypers, exposures, n_ref=None, seed=0):
    """The entry of hypers under which stars of the training exposures, each predicted from n_ref others, have the
    highest mean log predictive density. This is how a careful user would pick a polynomial order or a kernel.

    Stars that the clipping of any entry would reject, judged from the whole exposure, are not scored, though they may
    still serve as references. Otherwise a few blunders would decide the matter."""
    marked = []
    for e in exposures:
        good = np.ones(len(e["xy"]), bool)
        for h in hypers:
            if h.get("clip") is not None:
                good &= np.isin(np.arange(len(good)), _reject(e, h))
        marked.append(dict(e, target=good))
    small = [(e, np.flatnonzero(well_posed(e["xy"]) & e["target"])) for e in thin(marked, n_ref, seed)]
    score = []
    for h in hypers:
        t = 0.0
        try:
            for e, stars in small:
                for i in stars:
                    j = slice(i, i + 1)
                    m, C = predict_star(method, leave_out(e, i), e["xy"][j], e["S"][j], h, e["mag"][j] if "mag" in e else None)
                    L = np.linalg.cholesky(C[0])
                    t -= 0.5 * (np.linalg.solve(L, e["u"][i] - m[0]) ** 2).sum() + np.log(np.diag(L)).sum()
        except (ValueError, np.linalg.LinAlgError):  # too few stars for this order, or numerically broken
            t = np.nan
        score.append(t)
    return hypers[int(np.nanargmax(score))]


# -------------------------------------------------------------------------------------------------- 1. weighted affine


def affine_quoted(train, query, hyper=None):
    """Weighted affine with the quoted errors only, and the covariance of its parameters propagated.
    hyper: order (default 1). Nothing to fit."""
    m, C, _ = _tie(train["xy"], train["u"], train["S"], np.atleast_2d(query), (hyper or {}).get("order", 1))
    return m, C


affine_quoted.fit_hyper = lambda exposures, order=1: dict(order=order)


def affine_scatter(train, query, hyper):
    """affine_quoted plus a fitted extra scatter per star. This is the stand-in for BP3M (affine marginalised, no
    distortion term) and is kinder than BP3M's own model, which has no extra scatter.
    hyper: scatter (2,), order (1), clip (None; see _reject)."""
    E, train = _diag(np.square(hyper["scatter"])), take(train, _reject(train, hyper))
    m, C, _ = _tie(train["xy"], train["u"], train["S"] + E, np.atleast_2d(query), hyper.get("order", 1))
    return m, C + E


# ------------------------------------------------------------------ 2. polynomial frozen first, then a Gaussian process


@functools.cache
def _von_karman_table(step=5e-5, end=4.0):
    d = np.arange(0.0, end, step)
    k = np.ones_like(d)
    k[1:] = d[1:] ** (5 / 6) * kv(5 / 6, 2 * np.pi * d[1:]) * 2 * np.pi ** (5 / 6) / gamma(5 / 6)
    return np.append(k, 0.0), step


def _von_karman(d):
    """Linear interpolation in the table: the Bessel function itself is far too slow for a hyperparameter search."""
    k, step = _von_karman_table()
    x = d / step
    i = np.minimum(x.astype(np.int64), len(k) - 2)
    return k[i] + np.minimum(x - i, 1.0) * (k[i + 1] - k[i])


def _corr(r2, shape):
    """Correlation at squared scaled separation r2. VK is treegp's von Karman kernel, with the outer scale as unit."""
    if shape == "SE":
        return np.exp(-r2 / 2)
    if shape == "exp":
        return np.exp(-np.sqrt(r2))
    if shape == "M32":
        d = np.sqrt(3 * r2)
        return (1 + d) * np.exp(-d)
    if shape == "VK":
        return _von_karman(np.sqrt(r2))
    raise ValueError(f"unknown kernel {shape!r}")


def _r2(a, b, metric):
    """Squared scaled separations; metric = (xx, xy, yy) of the inverse squared length matrix."""
    dx, dy = (a[:, None] - b[None]).transpose(2, 0, 1)
    return metric[0] * dx**2 + 2 * metric[1] * dx * dy + metric[2] * dy**2


def _metric(hyper):
    """(2,3) inverse squared length matrices, one per coordinate of u, from hyper's invlam or axis-aligned lengths ell."""
    if "invlam" in hyper:
        return np.asarray(hyper["invlam"], float)
    ell = np.asarray(hyper["ell"], float)
    return np.stack([ell[:, 0] ** -2, 0 * ell[:, 0], ell[:, 1] ** -2], axis=1)


def _reject(train, hyper, shape="M32"):
    """Indices of the reference stars that survive clipping at hyper["clip"] sigma (None: all of them).

    The star that disagrees most with the prediction from all the others is dropped, and the rest are judged again, until
    none is off by more than clip in either coordinate. Fortino+ and Gomes+ also clip on cross-validated residuals.
    Clipping on the residuals of the polynomial alone would not do: it takes the turbulence itself for outliers. Here the
    uncertainty of the polynomial is counted, because with few stars the recipe's own errors would condemn good ones."""
    keep, clip, order = np.arange(len(train["xy"])), hyper.get("clip"), hyper.get("order", 1)
    if clip is None:
        return keep
    s2 = np.einsum("naa->na", train["S"]) + np.square(hyper["scatter"])
    K = np.zeros((2, len(keep), len(keep)))
    if "amp" in hyper:
        K = [hyper["amp"][a] ** 2 * _corr(_r2(train["xy"], train["xy"], _metric(hyper)[a]), hyper.get("shape", shape)) for a in (0, 1)]
    while len(keep) >= _n_terms(order) + 3:  # with fewer, nothing tells which star is wrong
        xy, z = train["xy"][keep], 0.0
        P = _poly(xy, order, *_frame(xy))
        for a in (0, 1):
            Vi = np.linalg.inv(K[a][np.ix_(keep, keep)] + np.diag(s2[keep, a]))
            Q = Vi - Vi @ P @ np.linalg.solve(P.T @ Vi @ P, P.T @ Vi)
            z = np.maximum(z, np.abs(Q @ train["u"][keep, a]) / np.sqrt(np.diag(Q)))  # leave-one-out error over its sigma
        if z.max() <= clip:
            break
        keep = np.delete(keep, z.argmax()) if len(keep) <= 100 else keep[z < max(clip, 0.7 * z.max())]
    return keep


def _freeze_polynomial(train, q, hyper, shape):
    """First half of the recipe: a weighted polynomial, which is then treated as known exactly. Weights are
    1 / (quoted variance + scatter^2 + poly_floor^2). Returns the prediction at q, the residuals, and the stars kept."""
    keep = _reject(train, hyper, shape)
    V = train["S"][keep] + _diag(np.square(hyper["scatter"]) + np.square(hyper.get("poly_floor", 0.0)))
    m, _, r = _tie(train["xy"][keep], train["u"][keep], V, q, hyper.get("order", 1))
    return m, r, keep


def fit_then_gp(train, query, hyper):
    """Polynomial fitted first and frozen, then a Gaussian process on its residuals. The variance is the GP's alone:
    nothing is added for the uncertainty of the polynomial, which is the recipe's defining approximation.

    hyper: amp (2,), ell (2,2) or invlam (2,3), scatter (2,), one entry per coordinate of u; order (1), shape ("M32"),
    poly_floor (0), clip (None; see _reject)."""
    q = np.atleast_2d(query)
    amp, met, jit, shape = hyper["amp"], _metric(hyper), hyper["scatter"], hyper.get("shape", "M32")
    mean, r, keep = _freeze_polynomial(train, q, hyper, shape)
    xy, V, n, m = train["xy"][keep], train["S"][keep] + _diag(np.square(jit)), len(keep), len(q)
    cov = np.tile(_diag(np.square(jit)), (m, 1, 1))
    # the two coordinates only know of each other through correlated measurement errors
    for comps in ([0, 1],) if V[:, 0, 1].any() else ([0], [1]):
        p, i = len(comps), np.arange(n)
        K, Kq = np.zeros((p, n, p, n)), np.zeros((p, n, p, m))
        for j, a in enumerate(comps):
            K[j, :, j] = amp[a] ** 2 * _corr(_r2(xy, xy, met[a]), shape)
            Kq[j, :, j] = amp[a] ** 2 * _corr(_r2(xy, q, met[a]), shape)
            for k, b in enumerate(comps):
                K[j, i, k, i] += V[:, a, b]
        L = np.linalg.cholesky(K.reshape(p * n, p * n))
        A = solve_triangular(L, np.c_[r[:, comps].T.ravel(), Kq.reshape(p * n, p * m)], lower=True)
        z, B = A[:, 0], A[:, 1:].reshape(p * n, p, m)
        mean[:, comps] += np.einsum("i,iam->ma", z, B)
        C = np.diag([amp[a] ** 2 for a in comps]) - np.einsum("iam,ibm->mab", B, B)
        cov[:, comps[0] : comps[-1] + 1, comps[0] : comps[-1] + 1] += C
    return mean, cov


# ------------------------------------------------------------- hyperparameters shared by exposures, for methods 1 to 3

# A von Karman kernel with this outer scale falls to 1/e at the same separation as a Matern-3/2 kernel of unit length.
_UNIT = {"VK": 5.4}


def _unpack(p, shape, lmin):
    """Search vector (log amp, log(l - lmin) along x and y, log scatter, tilt) to amplitude, metric and scatter.
    The tilt is the off-diagonal element of the logarithm of the metric, so any value is allowed."""
    a, b = -2 * np.log(_UNIT.get(shape, 1.0) * (lmin + np.exp(p[1:3])))
    m, d, c = (a + b) / 2, (a - b) / 2, p[4]
    r = np.hypot(d, c)
    s = np.sinh(r) / r if r > 0 else 1.0
    return np.exp(p[0]), np.exp(m) * np.array([np.cosh(r) + s * d, s * c, np.cosh(r) - s * d]), np.exp(p[3])


def _stack(exposures, a, order):
    """Exposures with equal numbers of stars as arrays: products of separations, polynomial terms, u, quoted variance,
    and which stars may be left out. Exposures too small for the polynomial say nothing and are dropped."""
    by_n, out = {}, []
    for e in exposures:
        if len(e["xy"]) > _n_terms(order):
            by_n.setdefault(len(e["xy"]), []).append(e)
    for es in by_n.values():
        xy = np.array([e["xy"] for e in es])
        dx, dy = np.moveaxis(xy[:, :, None] - xy[:, None], -1, 0)
        P = np.array([_poly(x, order, *_frame(x)) for x in xy])
        ok = np.array([well_posed(x) for x in xy])
        out.append((np.stack([dx**2, 2 * dx * dy, dy**2]), P, np.array([e["u"][:, a] for e in es]), np.array([e["S"][:, a, a] for e in es]), ok))
    return out


def _weighted_poly(P, y, W):
    """Stacked weighted fits: residuals and (P'WP)^-1."""
    A = np.linalg.inv(np.einsum("eni,en,enj->eij", P, W, P))
    return y - np.einsum("eni,eij,emj,em,em->en", P, A, P, W, y, optimize=True), A


def _loo(V, P, y, W):
    """Leave-one-out errors and variances of the frozen-polynomial recipe for every star, in closed form: the polynomial
    (weights W) is refitted without the star and taken as exact, V is the covariance of the rest, own noise included."""
    r, A = _weighted_poly(P, y, W)
    PA, Vi = P @ A, np.linalg.inv(V)
    lever = W * np.einsum("eni,eni->en", PA, P)
    d = np.einsum("enn->en", Vi)
    e = (Vi @ r[..., None])[..., 0] + np.einsum("eni,eni->en", Vi @ P, PA) * W * r / (1 - lever)
    return e / d, 1 / d


def _neg_log(p, stacks, shape, lmin, objective, floor):
    """Minus the log of the objective, up to a constant, summed over stacked exposures for one coordinate."""
    amp, met, s = _unpack(p, shape, lmin)
    t = 0.0
    for D, P, y, s2, ok in stacks:
        i = np.arange(y.shape[1])
        V = amp**2 * _corr(np.tensordot(met, D, 1), shape)
        V[:, i, i] += s2 + s**2
        W = 1 / (s2 + s**2 + floor**2)
        if objective == "loo":
            e, v = _loo(V, P, y, W)
            t += 0.5 * (e**2 / v + np.log(v))[ok].sum()
            continue
        if objective == "residual":
            y = _weighted_poly(P, y, W)[0]
        L = np.linalg.cholesky(V)
        Z = np.linalg.solve(L, np.concatenate([P, y[..., None]], axis=2))
        A, z = Z[..., :-1], Z[..., -1:]
        t += np.log(np.einsum("enn->en", L)).sum() + 0.5 * (z**2).sum()
        if objective == "reml":
            M, b = A.transpose(0, 2, 1) @ A, A.transpose(0, 2, 1) @ z
            t += 0.5 * np.linalg.slogdet(M)[1].sum() - 0.5 * (b * np.linalg.solve(M, b)).sum()
    return t


def _fit_shared(exposures, shape, order=1, objective="reml", n_ref=None, tilt=False, distortion=True, poly_floor=0.0, clip=None, lmin=30.0, max_stars=300, seed=0):
    """Hyperparameters common to a list of exposures, one coordinate of u at a time.

    objective  "reml"      marginal likelihood with the polynomial integrated out (what the pilot used)
               "residual"  likelihood of the residuals as if they were the field itself (what the papers do)
               "loo"       the recipe's own leave-one-out predictive density, with n_ref reference stars
    clip       fit, reject training stars beyond this many sigma (see _reject), and fit again until that changes nothing.
               Real data need it: without it a few blunders end up in the scatter. It is passed on to the predictions.
    max_stars  a larger exposure is represented by this many of its stars, picked at random, to save time and memory
    """
    if objective not in ("reml", "residual", "loo"):
        raise ValueError(f"unknown objective {objective!r}")
    rng = np.random.default_rng(seed)
    exposures = [take(e, rng.choice(len(e["xy"]), max_stars, replace=False)) if len(e["xy"]) > max_stars else e for e in exposures]
    if distortion:
        free = [0, 1, 2, 3, 4] if tilt else [0, 1, 2, 3]
        starts = [np.r_[np.log([a, l, m, 0.008]), 0.0] for a, l, m in ((0.02, 60.0, 200.0), (0.03, 300.0, 300.0), (0.03, 300.0, 60.0))]
    else:
        free, starts = [3], [np.array([-50.0, np.log(300), np.log(300), np.log(0.02), 0.0])]
    last, used, before = [[], []], exposures, None
    for _ in range(6):
        par = []
        for a in (0, 1):
            data = _stack(thin(used, n_ref, seed) if objective == "loo" else used, a, order)

            def full(v):
                p = starts[0].copy()
                p[free] = v
                return p

            def f(v, data=data):
                p = full(v)
                prior = 0.5 * (((p[1:3] - np.log(300)) / 1.5) ** 2).sum() + 0.5 * (p[4] / 2) ** 2
                if objective == "loo":  # nothing else stops the amplitude running away
                    prior += 0.5 * ((p[0] - np.log(0.03)) / 3) ** 2
                try:
                    return prior + _neg_log(p, data, shape, lmin, objective, poly_floor)
                except np.linalg.LinAlgError:
                    return 1e12

            opt = dict(maxiter=1500 if tilt else 800, xatol=1e-2, fatol=1e-2)
            best = min((minimize(f, s[free], method="Nelder-Mead", options=opt) for s in starts + last[a]), key=lambda r: r.fun)
            par.append(full(best.x))
        amp, met, s = (np.array(x) for x in zip(*(_unpack(p, shape, lmin) for p in par), strict=True))
        out = dict(order=order, scatter=s, clip=clip)
        if distortion:
            out.update(shape=shape, amp=amp, invlam=met, poly_floor=poly_floor)
        used = [take(e, _reject(e, out)) for e in exposures]
        left = sum(len(e["xy"]) for e in used)
        if clip is None or left == before:
            break
        last, before = [[p] for p in par], left  # an extra start only: blunders may have sent the last fit to a dead end
    return out


def _fit_affine_scatter(exposures, order=1, clip=None):
    """Extra scatter by marginal likelihood."""
    return _fit_shared(exposures, "M32", order, distortion=False, clip=clip)


def _fit_fit_then_gp(exposures, shape="M32", **kw):
    """See _fit_shared. For a dense exposure, call this with that exposure's own reference stars alone."""
    return _fit_shared(exposures, shape, **kw)


affine_scatter.fit_hyper = _fit_affine_scatter
fit_then_gp.fit_hyper = _fit_fit_then_gp


# -------------------------------------------------------------------------------------- 3. the same recipe through treegp


_LENGTH = 1000.0  # arcsec: the unit handed to treegp, whose optimisers need lengths of order one


@functools.lru_cache(maxsize=64)
def _treegp(amp, metric, white, optimizer="none", **kw):
    """A treegp interpolator with an anisotropic von Karman kernel. Its mean subtraction is off: the polynomial has
    already gone, and treegp would subtract an unweighted mean without counting its uncertainty."""
    import treegp

    xx, xy, yy = metric
    k = f"{amp!r}**2 * AnisotropicVonKarman(invLam=array([[{xx!r}, {xy!r}], [{xy!r}, {yy!r}]]))"
    return treegp.GPInterpolation(kernel=k, optimizer=optimizer, normalize=False, white_noise=white, **kw)


def _treegp_own_fit(start, xy, r, err, hyper):
    """(amp, metric, white) after one of treegp's own fits to a single exposure, or start if the fit fails.

    own_fit = "likelihood" is treegp's maximum likelihood, from the pooled kernel, on at most own_fit_max stars.
    own_fit = "two-point" is Leget et al.'s fit to the two-dimensional two-point function, in bins x bins cells out to
    max_sep arcsec, restarted from several lengths because its minimiser often runs into a singular matrix."""
    o = np.lexsort(xy.round(9).T)  # a fixed order of the stars: subsets and treegp's bootstrap depend on it
    amp, met, white = start
    extent = np.ptp(xy, axis=0).max()
    size = np.linalg.eigvalsh([[met[0], met[1]], [met[1], met[2]]])[0] ** -0.5
    tries = [dict(optimizer="log-likelihood")]
    if hyper.get("own_fit", "likelihood") == "two-point":
        sep = hyper.get("max_sep", 0.17 * extent * _LENGTH) / _LENGTH
        tries = [dict(optimizer="anisotropic", nbins=hyper.get("bins", 10), max_sep=sep, p0=(f * size, 0.0, 0.0)) for f in (1.0, 0.5, 2.0, 4.0)]
    elif len(o) > hyper.get("own_fit_max", 500):
        o = np.sort(np.random.default_rng(0).choice(o, hyper.get("own_fit_max", 500), replace=False))
    best = (np.inf, start)
    for kw in tries:
        gp = _treegp(*start, **kw)
        gp.initialize(xy[o], r[o], y_err=err[o])
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):  # treegp prints every restart
                warnings.simplefilter("ignore")
                gp.solve()
            two = gp._optimizer
            if kw["optimizer"] == "anisotropic":
                d = (two._2pcf - two._2pcf_fit)[two._2pcf_mask]
                score = d @ two._2pcf_weight @ d
            else:
                score = -two._logL
            a, m = float(np.sqrt(gp.kernel.k1.constant_value)), gp.kernel.k2.invLam
        except (np.linalg.LinAlgError, ValueError, AttributeError):
            continue
        if np.isfinite([score, a, *m.ravel()]).all() and 0 < a < 20 * r.std() and score < best[0]:
            # a field that varies along one direction only sends the other length to infinity, and the matrix to singular
            w, v = np.linalg.eigh(m)
            m = (v * np.clip(w, (100 * extent) ** -2, (1e-3 * extent) ** -2)) @ v.T
            best = (score, (a, (float(m[0, 0]), float(m[0, 1]), float(m[1, 1])), white))
    return best[1]


def treegp_method(train, query, hyper):
    """The fit-then-GP recipe through treegp 1.5.0 with its anisotropic von Karman kernel, one coordinate at a time.

    treegp takes 1-sigma errors, adds white_noise in quadrature, and returns the variance of the smooth field alone, so
    the scatter is added here. It has no place for correlated errors, so S's off-diagonal terms are ignored.
    hyper: as fit_then_gp. With at least own_fit_stars (100) stars, treegp refits the kernel to the exposure itself,
    starting from the pooled one and keeping the pooled scatter: see _treegp_own_fit."""
    q = np.atleast_2d(query)
    mean, r, keep = _freeze_polynomial(train, q, hyper, "VK")
    c = train["xy"][keep].mean(0)
    xy, S, met = (train["xy"][keep] - c) / _LENGTH, train["S"][keep], _metric(hyper) * _LENGTH**2
    cov = np.zeros((len(q), 2, 2))
    for a in (0, 1):
        kernel = float(hyper["amp"][a]), tuple(map(float, met[a])), float(hyper["scatter"][a])
        err = np.sqrt(S[:, a, a])
        if len(xy) >= hyper.get("own_fit_stars", 100):
            kernel = _treegp_own_fit(kernel, xy, r[:, a], err, hyper)
        gp = _treegp(*kernel)
        gp.initialize(xy, r[:, a], y_err=err)
        gp.solve()
        for j in range(0, len(q), 256):  # treegp returns the covariance of all the points it is given
            m, C = gp.predict((q[j : j + 256] - c) / _LENGTH, return_cov=True)
            mean[j : j + 256, a] += m
            cov[j : j + 256, a, a] = np.diag(C) + kernel[2] ** 2
    return mean, cov


def _fit_treegp(exposures, **kw):
    """Pooled hyperparameters for treegp's kernel. See _fit_shared; the tilt of the kernel is free."""
    return _fit_shared(exposures, "VK", tilt=True, **kw)


treegp_method.fit_hyper = _fit_treegp


# --------------------------------------------------------------------- 4. locally weighted linear fit with control stars


def _local_fit(xy, u, s2, q, L, skip=None):
    """Linear fit around each q with weights exp(-d^2/2L^2) / s2, per coordinate; skip[i] is left out of fit i.
    Returns the prediction and its variance if the errors are s2 (the sandwich form, right for any weights)."""
    m, v = np.empty((len(q), 2)), np.empty((len(q), 2))
    step = max(1, 2_000_000 // len(xy))
    for j in range(0, len(q), step):
        D = xy[None] - q[j : j + step, None]
        e = -(D**2).sum(-1) / (2 * L**2)
        if skip is not None:
            e[np.arange(len(D)), skip[j : j + step]] = -np.inf
        w = np.exp((e - e.max(1, keepdims=True)) / 2)
        X = np.concatenate([np.ones((*w.shape, 1)), D / L], axis=2)  # centred on q: the prediction is the intercept
        for a in (0, 1):
            h = w / np.sqrt(s2[:, a])
            Q, R = np.linalg.qr(X * h[..., None])
            g = np.linalg.solve(R.transpose(0, 2, 1), np.tile(np.eye(3)[:, :1], (len(D), 1, 1)))
            c = (Q @ g)[..., 0] * h
            m[j : j + step, a], v[j : j + step, a] = c @ u[:, a], c**2 @ s2[:, a]
    return m, v


def _floored(own, floor=0.005, floor_how="added"):
    """Variances with an error floor, either added in quadrature or taken as a minimum."""
    return own + floor**2 if floor_how == "added" else np.maximum(own, floor**2)


def _clipped_rms(z, clip, about="rms"):
    """rms after dropping values beyond clip times the rms, repeated until nothing more goes; or, about="mad", beyond clip
    times the scatter estimated from the median, once."""
    z = np.abs(z)
    keep = np.ones(len(z), bool)
    if about == "mad":
        return np.sqrt(np.mean(z[z <= clip * 1.4826 * np.median(z)] ** 2))
    for _ in range(50):
        s = np.sqrt(np.mean(z[keep] ** 2))
        new = z <= clip * s
        if (new == keep).all():
            break
        keep = new
    return s


def _controls(train, q, mag, hyper):
    """Control stars for one target: within 1.5 mag of it, or 2 mag if that gives fewer than 20, and at most the
    nearest 300. If fewer than min_controls are that close in magnitude, the min_controls closest in magnitude."""
    c = np.arange(len(train["xy"]))
    if mag is not None and "mag" in train and hyper.get("match_mag", True):
        dm = np.abs(np.asarray(train["mag"]) - mag)
        c = np.flatnonzero(dm < 1.5)
        if len(c) < 20:
            c = np.flatnonzero(dm < 2.0)
        if len(c) < hyper.get("min_controls", 5):
            c = np.argsort(dm, kind="stable")[: hyper.get("min_controls", 5)]
    if len(c) > 300:
        c = c[np.argsort(((train["xy"][c] - q) ** 2).sum(1), kind="stable")[:300]]
    return c


def local_linear(train, query, hyper):
    """Locally weighted linear tie whose errors are rescaled to match control stars in the same exposure.

    Around each query point a linear fit is made with weights exp(-d^2/2L^2) over the variance, which has an error floor.
    Every reference star is then predicted from the others in the same way, and f is the clipped rms of its residual over
    its statistical error, over both coordinates of the control stars. The recipe multiplies the whole error of a target
    by f, its own centroid noise included: total = f^2 (fit + own). So cov is f^2 fit + (f^2 - 1) own when hyper has
    query_S (predict_star puts it there), and f^2 fit when it does not.

    train holds only reference stars, so the query star plays no part in the fits behind f either.
    hyper: L, floor (0.005), clip (4), min_controls (5); per query star: query_S, query_mag. Other readings of the paper:
    floor_how ("added" in quadrature, or "minimum"), clip_about ("rms" or "mad"), per_coordinate (False; True gives each
    coordinate its own f), match_mag (True)."""
    q, S, L = np.atleast_2d(query), train["S"], hyper["L"]
    own = np.einsum("naa->na", S)
    s2 = _floored(own, hyper.get("floor", 0.005), hyper.get("floor_how", "added"))
    m, v = _local_fit(train["xy"], train["u"], s2, q, L)
    f = np.ones((len(q), 2))
    if len(S) > 3:
        mc, vc = _local_fit(train["xy"], train["u"], s2, train["xy"], L, skip=np.arange(len(S)))
        z = (train["u"] - mc) / np.sqrt(vc + own)
        mag = hyper.get("query_mag")
        for i in range(len(q)):
            c = _controls(train, q[i], None if mag is None else mag[i], hyper)
            for zc, a in ((z[c, 0], 0), (z[c, 1], 1)) if hyper.get("per_coordinate") else ((z[c].ravel(), [0, 1]),):
                f[i, a] = _clipped_rms(zc, hyper.get("clip", 4.0), hyper.get("clip_about", "rms"))
    cov = (f**2 * v)[:, :, None] * np.eye(2)
    if hyper.get("query_S") is not None:
        cov = cov + (f[:, :, None] * f[:, None, :] - 1) * hyper["query_S"]
    return m, cov


def _fit_local_linear(exposures, grid=(60.0, 90.0, 150.0), n_ref=None, floor=0.005, floor_how="added", seed=0, **kw):
    """L from the grid with the smallest rms leave-one-out residual of the better measured half of the stars, for ties
    on n_ref stars (all of them if None)."""
    small = thin(exposures, n_ref, seed)
    ok = np.concatenate([well_posed(e["xy"]) for e in small])
    own = [np.einsum("naa->na", e["S"]) for e in small]
    good = ok[:, None] & (np.concatenate(own) <= np.median(np.concatenate(own)[ok]))
    rms = []
    for L in grid:
        r = [e["u"] - _local_fit(e["xy"], e["u"], _floored(o, floor, floor_how), e["xy"], L, np.arange(len(o)))[0] for e, o in zip(small, own, strict=True)]
        rms.append(np.sqrt(np.mean(np.concatenate(r)[good] ** 2)))
    return dict(L=float(grid[int(np.nanargmin(rms))]), floor=floor, floor_how=floor_how, **kw)


local_linear.fit_hyper = _fit_local_linear

METHODS = dict(affine_quoted=affine_quoted, affine_scatter=affine_scatter, fit_then_gp=fit_then_gp, treegp=treegp_method, local_linear=local_linear)
