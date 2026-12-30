"""A prior for the motion of every object in a field, and the population of the stars that have none of their own.

Reference objects move between two images, and most of those in a deep image are too faint for Gaia. What is known of each before the images are tied
is a prior, or a reason not to use it (:func:`object_priors`):

  galaxies, stars whose Gaia solution is poor    not used
  quasars                                        at rest, nearly
  stars with a Gaia motion                       that motion, with its covariance
  every other star                               one draw from the stars of the field

The last line is a hierarchical model. The parameters of the population (its mean motion, dispersion, tails, and how they change with brightness and
color) are unknowns of the same fit as the images' transformations and distortions and the motions of all objects (:func:`fit_population`). They are
learned from the stars with a Gaia motion, in the images or around them, and from how the other stars are seen to move.

A wide prior centered on zero is no substitute. Being independent from star to star, it says that the average motion of many stars is close to
zero, which it is not, and so it drags the frame along with the field.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaln

from .geometry import _names, gaia_covariance

AT_REST = np.array([0.01, 0.05, 0.05])  # mas, mas/yr: a quasar's parallax and motion; its centroid can wander when it varies
POSITION = 300.0  # mas: a position that is not known
PIVOT = 20.0, 2.0  # magnitude and color at which the scale of the population is one
# prior widths (parallax; motion east; north) of the mean at the pivot, which is free, and of its change per magnitude and per unit of color
_MEAN_SD = np.array([[3.0, 30.0, 30.0], [0.3, 3.0, 3.0], [0.5, 5.0, 5.0]])
_COV0, _NU0 = np.diag(np.square([0.3, 3.0, 3.0])), 5.0  # a weak prior on the covariance


@dataclass
class Population:
    """Parallax and proper motion (mas, mas/yr) of a star, given its magnitude and color.

    With g = (1, mag - pivot, color - pivot) and k = exp(slope . g[1:]), a Student t distribution with ``dof`` degrees of freedom, mean k g . mean, and
    scale matrix k^2 cov. Fainter stars are farther away and move less; redder ones are nearer and move more; and some of every kind move fast.
    """

    mean: np.ndarray  # (3, 3)
    cov: np.ndarray  # (3, 3)
    slope: np.ndarray  # (2,)
    dof: float
    pivot: tuple = PIVOT

    def _g(self, mag, color):
        mag, color = np.broadcast_arrays(np.atleast_1d(np.asarray(mag, float)), np.asarray(color, float))
        return np.stack([np.ones(mag.shape), mag - self.pivot[0], color - self.pivot[1]], -1)

    def scale(self, mag, color):
        return np.exp(self._g(mag, color)[..., 1:] @ self.slope)

    def moments(self, mag, color):
        """Mean (N, 3) and scale matrix (N, 3, 3) for stars of these magnitudes and colors."""
        k = self.scale(mag, color)
        return k[:, None] * (self._g(mag, color) @ self.mean), (k**2)[:, None, None] * self.cov

    def draw(self, mag, color, rng):
        m, C = self.moments(mag, color)
        w = np.sqrt(rng.gamma(self.dof / 2, 2 / self.dof, len(m)))
        return m + np.einsum("nij,nj->ni", np.linalg.cholesky(C), rng.normal(size=m.shape)) / w[:, None]


@dataclass
class PopulationFit:
    """par (S, 5), cov (S, 5, 5): every object, with the uncertainty of the population included. population: its posterior mean. samples: a dict of
    chains (mean, cov, slope, dof, and motions of the drawn objects). accepted: rates of the two kinds of Metropolis step."""

    par: np.ndarray
    cov: np.ndarray
    population: Population
    samples: dict
    accepted: np.ndarray


def object_priors(ref, galaxy=None, quasar=None, max_ruwe=1.4, at_rest=AT_REST, position_sd=POSITION):
    """What is known of the motion of each object before the images are tied.

    ref              one row per object, with Gaia's columns; NaN where Gaia has nothing
    galaxy, quasar   flags; by default from Gaia's own classification, where ref has it

    Returns ``used``, ``drawn`` (flags) and the mean (S, 5) and covariance (S, 5, 5) of each object's position, parallax and proper motion about its
    nominal position. Objects that are not used are to be left out of the images; those that are drawn need a population, see fit_population.
    """
    names = _names(ref)
    get = lambda c: np.asarray(ref[c], float) if c in names else np.full(len(ref["ra"]), np.nan)
    galaxy = get("classprob_dsc_combmod_galaxy") > 0.5 if galaxy is None else np.asarray(galaxy, bool)
    quasar = (get("classprob_dsc_combmod_quasar") > 0.5 if quasar is None else np.asarray(quasar, bool)) & ~galaxy
    value = np.stack([get(c) for c in ("parallax", "pmra", "pmdec")], -1)
    measured = np.isfinite(value).all(1) & ~quasar
    used, drawn = ~(galaxy | (measured & (get("ruwe") > max_ruwe))), ~(measured | quasar | galaxy)
    mean, cov = np.zeros((len(value), 5)), np.zeros((len(value), 5, 5))
    placed = np.isfinite(get("ra_error")) & np.isfinite(get("dec_error"))
    sd = np.where(placed[:, None], np.stack([get("ra_error"), get("dec_error")], -1), position_sd)
    cov[:, [0, 1], [0, 1]] = sd**2
    cov[:, [2, 3, 4], [2, 3, 4]] = np.square(at_rest)
    if measured.any():
        mean[measured, 2:] = value[measured]
        cov[measured] = gaia_covariance({c: np.asarray(ref[c], float)[measured] for c in names if c.endswith(("_error", "_corr")) or c == "ra"})
    return used, drawn & used, mean, cov


def _eliminate(eq, mean, cov, drawn):
    """All unknowns but the parallaxes and motions of the drawn objects integrated out: their information matrix and vector, and what is needed to get the
    others back. For equations of the objects alone; terms that all exposures have in common are to be integrated out before."""
    L, h, q = eq.info.copy(), eq.rhs.copy(), eq.q
    P = np.zeros((eq.n, 5, 5))
    P[~drawn] = np.linalg.inv(cov[~drawn])
    P[np.ix_(drawn, [0, 1], [0, 1])] = np.linalg.inv(cov[drawn][:, :2, :2])
    i = np.arange(eq.n)[:, None] * q + np.arange(5)
    L[i[:, :, None], i[:, None, :]] += P
    h[i] += np.einsum("sij,sj->si", P, mean)
    keep = np.zeros((eq.n, q), bool)
    keep[drawn, 2:5] = True
    k, d = np.flatnonzero(keep), np.flatnonzero(~keep)
    C = np.linalg.cholesky(L[np.ix_(d, d)])
    W = solve_triangular(C, L[np.ix_(d, k)], lower=True, check_finite=False)
    w = solve_triangular(C, h[d], lower=True, check_finite=False)
    return L[np.ix_(k, k)] - W.T @ W, h[k] - W.T @ w, (C, W, w, k, d)


def _wishart(dof, inverse_scale, rng):
    n = len(inverse_scale)
    A = np.tril(rng.normal(size=(n, n)), -1)
    A[range(n), range(n)] = np.sqrt(rng.chisquare(dof - np.arange(n)))
    A = np.linalg.cholesky(np.linalg.inv(inverse_scale)) @ A
    return A @ A.T


def fit_population(equations, mean, cov, drawn, mag, color, measured=None, steps=800, burn=400, seed=0, pivot=PIVOT):
    """The motions of all objects of a field together with the population that the ``drawn`` ones come from, by Gibbs sampling.

    equations      from pybast.joint.normal_equations
    mean, cov      the prior of each object, as from object_priors. Of the drawn ones only the position counts.
    mag, color     of every object
    measured       (values (K, 3), covariances (K, 3, 3), mag, color) of stars of the same population with a parallax and motion from elsewhere. They can be
                   objects of these images, whose values are then also in ``mean`` and ``cov``, or stars around them.

    Each step draws the population's mean and the motions of all drawn objects at once, given everything else, from the exact Gaussian; then the slopes and
    the tails; then the scale of each star and the covariance. A last move stretches the motions along with the population. It lets the chain travel
    where the images say little about single stars.
    """
    rng = np.random.default_rng(seed)
    if equations.p:
        equations = equations.reduced()
    S, s, (C, W, w, ik, idx) = _eliminate(equations, np.asarray(mean, float), np.asarray(cov, float), drawn)
    n = int(drawn.sum())
    obs, Cobs, mk, ck = measured if measured is not None else (np.zeros((0, 3)), np.zeros((0, 3, 3)), np.zeros(0), np.zeros(0))
    nk = len(obs)
    g = np.c_[np.ones(n + nk), np.r_[np.asarray(mag, float)[drawn], mk] - pivot[0], np.r_[np.asarray(color, float)[drawn], ck] - pivot[1]]
    X, Wobs, P0 = g[:, 1:], np.linalg.inv(Cobs) if nk else np.zeros((0, 3, 3)), np.diag(_MEAN_SD.ravel() ** -2.0)
    slope, dof, V, lam, xk = np.array([-0.1, 0.3]), 6.0, np.diag(np.square([1.0, 8.0, 8.0])), np.ones(n + nk), np.array(obs, float)
    ii = np.arange(n)[:, None] * 3 + np.arange(3)
    step, stretch, factor = np.diag(np.square([0.05, 0.05, 0.2])), np.diag(np.square([0.05, 0.03, 0.03])), 0.3
    seen, seen2, accepted, chain = [], [], np.zeros(2), dict(mean=[], cov=[], slope=[], dof=[], motion=[])

    def log_t(x, m, Vi, logdet, slope, dof):  # all stars, their individual scales integrated out; flat in 1 / dof
        r = x / np.exp(X @ slope)[:, None] - g @ m
        d2 = np.einsum("ni,ij,nj->n", r, Vi, r)
        return (gammaln((dof + 3) / 2) - gammaln(dof / 2) - 1.5 * np.log(dof) - 0.5 * logdet - 3 * (X @ slope) - 0.5 * (dof + 3) * np.log1p(d2 / dof)).sum() - np.log(dof)

    def log_rest(V, Vi, slope, m):  # the measured stars and the prior on the covariance
        r, logdet = xk * np.exp(-X[n:] @ slope)[:, None] - g[n:] @ m, np.linalg.slogdet(V)[1]
        return -0.5 * (lam[n:] * np.einsum("ni,ij,nj->n", r, Vi, r)).sum() - 3 * (X[n:] @ slope).sum() - 0.5 * (nk + _NU0 + 4) * logdet - 0.5 * _NU0 * np.trace(_COV0 @ Vi)

    images = lambda x: s @ x.ravel() - 0.5 * x.ravel() @ (S @ x.ravel())
    for it in range(burn + steps):
        Vi, k = np.linalg.inv(V), np.exp(X @ slope)
        B = (lam / k**2)[:, None, None] * Vi
        # the mean of the population and the motions of all drawn objects
        A = np.zeros((3 * n + 9, 3 * n + 9))
        A[:-9, :-9] = S
        A[ii[:, :, None], ii[:, None, :]] += B[:n]
        A[-9:, :-9] = -np.einsum("n,nij,nl->ljni", k[:n], B[:n], g[:n]).reshape(9, 3 * n)
        A[-9:, -9:] = P0 + np.einsum("n,nl,nm,nij->limj", k**2, g, g, B).reshape(9, 9)
        b = np.r_[s, np.einsum("n,nl,nij,nj->li", k[n:], g[n:], B[n:], xk).ravel()]
        L = np.linalg.cholesky(A)  # of the lower triangle
        x = solve_triangular(L, solve_triangular(L, b, lower=True, check_finite=False) + rng.normal(size=len(b)), lower=True, trans=1, check_finite=False)
        xd, m = x[:-9].reshape(n, 3), x[-9:].reshape(3, 3)
        if nk:  # catalog values are not exact either
            Q = np.linalg.inv(Wobs + B[n:])
            mu = np.einsum("nij,nj->ni", Q, np.einsum("nij,nj->ni", Wobs, obs) + np.einsum("nij,nj->ni", B[n:], k[n:, None] * (g[n:] @ m)))
            xk = mu + np.einsum("nij,nj->ni", np.linalg.cholesky(Q), rng.normal(size=(nk, 3)))
        xa, logdet = np.r_[xd, xk], np.linalg.slogdet(V)[1]
        p = log_t(xa, m, Vi, logdet, slope, dof)
        for _ in range(4):
            u = rng.multivariate_normal(np.zeros(3), step)
            slope2, dof2 = slope + u[:2], dof * np.exp(u[2])
            if 2 < dof2 < 60:
                p2 = log_t(xa, m, Vi, logdet, slope2, dof2)
                if np.log(rng.random()) < p2 - p + u[2]:
                    slope, dof, p = slope2, dof2, p2
                    accepted[0] += 1
        k = np.exp(X @ slope)
        r = xa / k[:, None] - g @ m
        lam = rng.gamma((dof + 3) / 2, 2 / (dof + np.einsum("ni,ij,nj->n", r, Vi, r)))
        Vi = _wishart(_NU0 + n + nk, _NU0 * _COV0 + (lam[:, None] * r).T @ r, rng)
        V = np.linalg.inv(Vi)
        # stretch the motions together with the population
        p = images(xd) + log_rest(V, Vi, slope, m)
        for _ in range(3):
            u = factor * rng.multivariate_normal(np.zeros(3), stretch)
            f, slope2 = np.exp(u[0]), slope + u[1:]
            x2 = np.exp(X[:n] @ slope2)[:, None] * (g[:n] @ m + f * (xd / np.exp(X[:n] @ slope)[:, None] - g[:n] @ m))
            p2 = images(x2) + log_rest(f**2 * V, Vi / f**2, slope2, m)
            take = np.log(rng.random()) < p2 - p + 12 * u[0]
            if take:
                xd, V, Vi, slope, p = x2, f**2 * V, Vi / f**2, slope2, p2
                accepted[1] += 1
            if it < burn:
                factor *= 1.05 if take else 0.985  # settles where a quarter of the moves are taken
        seen.append(np.r_[slope, np.log(dof)]), seen2.append(np.r_[0.5 * np.log(np.trace(V[1:, 1:]) / 2), slope])
        if 50 <= it < burn and it % 50 == 0:
            step, stretch = (c * np.cov(np.array(v[it // 2 :]).T) + 1e-6 * np.eye(3) for c, v in ((1.5, seen), (1.0, seen2)))
        if it >= burn:
            for a, v in (("mean", m), ("cov", V), ("slope", slope), ("dof", dof), ("motion", xd)):
                chain[a].append(np.copy(v))
    chain = {a: np.array(v) for a, v in chain.items()}
    # every parameter of every object: the motions from the samples, the rest given them
    Ci = solve_triangular(C, np.eye(len(idx)), lower=True, check_finite=False)
    X_ = np.empty((steps, equations.q * equations.n))
    X_[:, ik] = chain["motion"].reshape(steps, -1)
    X_[:, idx] = Ci.T @ w - X_[:, ik] @ (W.T @ Ci)
    X_ = X_.reshape(steps, equations.n, equations.q)[:, :, :5]
    fixed = np.zeros((len(equations.rhs),) * 2)
    fixed[np.ix_(idx, idx)] = Ci.T @ Ci
    j = np.arange(equations.n)[:, None] * equations.q + np.arange(5)
    par = X_.mean(0)
    out = fixed[j[:, :, None], j[:, None, :]] + np.einsum("tsi,tsj->sij", X_ - par, X_ - par) / steps
    middle = Population(chain["mean"].mean(0), chain["cov"].mean(0), chain["slope"].mean(0), float(np.exp(np.log(chain["dof"]).mean())), pivot)
    return PopulationFit(par, out, middle, chain, accepted / (burn + steps) / [4, 3])
