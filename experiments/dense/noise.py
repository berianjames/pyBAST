"""What limits a stack: noise that does not average down as if every exposure were independent.

A star's tied position in one exposure is off by the sum of
  - a part that is new in every exposure,
  - a part shared by the exposures of a block taken one after another, which scales with the star's own error and differs from star to star,
  - a slow wander from season to season,
  - a constant offset from its Gaia place (blends, asymmetric images, color), which only matters when Gaia supplies the reference.
All of it is learned from the residuals of stars whose place is known, each tied by the others. For every star the first two parts are then
estimated from its own scatter, with the known stars as the prior.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

NU = 10.0  # weight, in degrees of freedom, of "this star's scatter is as predicted"
GRID = np.exp(np.linspace(np.log(0.02), np.log(8.0), 90))


@dataclass
class Noise:
    frac: float  # shared noise within a block, as a fraction of the star's error in one exposure: typical value ...
    spread: float  # ... and its natural-log scatter from star to star
    floor: float  # seasonal wander, mas: this ...
    slope: float  # ... or this fraction of the star's block noise, if larger
    offset: float = 0.0  # constant offset from Gaia, mas ...
    offset_frac: float = 0.0  # ... added in quadrature to this fraction of the star's error in one exposure
    wide: float = 30.0  # the same for a small share of stars, such as blends, mas
    bad: float = 0.0

    def season(self, c):
        return np.maximum(self.floor, self.slope * np.asarray(c))


@dataclass
class Star:
    """One star's noise, and its data averaged within blocks."""

    scale: float  # variance of the independent part relative to the prediction
    block_sd: float  # mas
    one: float  # typical independent error in one exposure, mas
    keep: np.ndarray  # detections that are not blunders
    mean: np.ndarray  # (B, 2) block means, mas
    var: np.ndarray  # (B,) their variance from the independent part alone, mas^2
    t: np.ndarray
    season: np.ndarray
    loglike: np.ndarray  # of the block noise on GRID * one, with free season means


def _grid_loglike(m, vb, ig, one):
    out = []
    for c in GRID * one:
        q = 1 / (vb + c * c)
        s = np.bincount(ig, q)
        mg = np.stack([np.bincount(ig, q * m[:, a]) for a in (0, 1)], 1) / s[:, None]
        out.append(-0.5 * ((m - mg[ig]) ** 2 * q[:, None]).sum() + np.log(q).sum() - np.log(s).sum())
    return np.array(out)


def star_noise(r, v, block, season, t, frac=0.4, spread=0.6, clip=5.0, rounds=4):
    """r (n, 2) residuals about the star's own track, mas; v (n,) predicted independent variance per axis, mas^2."""
    keep = np.ones(len(r), bool)
    for _ in range(rounds):
        used = keep
        rr, vv = r[used], v[used]
        _, ib = np.unique(block[used], return_inverse=True)
        w, nb = 1 / vv, ib.max() + 1
        sw = np.bincount(ib, w)
        m = np.stack([np.bincount(ib, w * rr[:, a]) for a in (0, 1)], 1) / sw[:, None]
        chi, dof = (((rr - m[ib]) ** 2).sum(1) / vv).sum() / 2, len(rr) - nb
        a2 = (NU + chi) / (NU + dof)
        one, vb = float(np.sqrt(a2 * np.median(vv))), a2 / sw
        gb = np.zeros(nb, int)
        gb[ib] = season[used]
        ig = np.unique(gb, return_inverse=True)[1]
        L = _grid_loglike(m, vb, ig, one)
        c = GRID[int(np.argmax(L - 0.5 * (np.log(GRID / frac) / spread) ** 2))] * one
        keep = np.hypot(*(r - np.median(m, 0)).T) < clip * np.sqrt(2 * (a2 * v + c * c + 16.0))  # 4 mas: the star may wander over the seasons
        if (keep == used).all():
            break
    return Star(a2, float(c), one, used, m, vb, np.bincount(ib, w * t[used]) / sw, gb, L)


def learn_noise(residuals, least=60):
    """residuals: {star: (r, v, block, season, t)} of stars whose place is known, r measured from that place."""
    data = {s: x for s, x in residuals.items() if len(x[0]) >= least}
    S = [star_noise(*x) for x in data.values()]
    dl = np.log(GRID[1] / GRID[0])

    def block_nll(p, S):
        prior = -0.5 * ((np.log(GRID) - p[0]) / np.exp(p[1])) ** 2 - p[1] + np.log(dl)
        return -sum(np.logaddexp.reduce(s.loglike + prior) for s in S)

    for _ in range(2):  # which detections are blunders depends a little on the answer
        p = minimize(block_nll, [np.log(0.4), np.log(0.6)], args=(S,), method="Nelder-Mead").x
        frac, spread = float(np.exp(p[0])), float(np.exp(p[1]))
        S = [star_noise(*x, frac=frac, spread=spread) for x in data.values()]
    # season means of every star, about a free mean
    M = []
    for s in S:
        q, ig = 1 / (s.var + s.block_sd**2), np.unique(s.season, return_inverse=True)[1]
        w = np.bincount(ig, q)
        if len(w) >= 3:
            M.append((np.stack([np.bincount(ig, q * s.mean[:, a]) for a in (0, 1)], 1) / w[:, None], 1 / w, s.block_sd))

    def season_nll(p):
        out = 0.0
        for m, w, c in M:
            q = 1 / (w + max(np.exp(p[0]), np.exp(p[1]) * c) ** 2)
            d = m - (q[:, None] * m).sum(0) / q.sum()
            out += 0.5 * (q[:, None] * d**2).sum() - np.log(q).sum() + np.log(q.sum())
        return out

    p = min((minimize(season_nll, x, method="Nelder-Mead") for x in ([0.0, -1.5], [0.7, -2.5], [-1.0, -1.0])), key=lambda r: r.fun).x
    out = Noise(frac, spread, float(np.exp(p[0])), float(np.exp(p[1])))
    # constant offsets
    b, V, one = [], [], []
    for (m, w, c), s in zip(M, [s for s in S if len(np.unique(s.season)) >= 3], strict=True):
        q = 1 / (w + out.season(c) ** 2)
        b.append((q[:, None] * m).sum(0) / q.sum()), V.append(1 / q.sum()), one.append(s.one)
    b, V, one = np.array(b), np.array(V), np.array(one)

    def terms(p):
        f = 1 / (1 + np.exp(-p[3]))
        z = [V + np.exp(2 * p[0]) + (np.exp(p[1]) * one) ** 2, V + np.exp(2 * p[2])]
        return [np.log(g) - 0.5 * (b**2).sum(1) / x - np.log(x) for g, x in zip((1 - f, f), z, strict=True)]

    p = minimize(lambda p: -np.logaddexp(*terms(p)).sum() + 0.5 * ((p[1] + 2.5) / 1.5) ** 2, [1.3, -2.5, 3.4, -3.0], method="Nelder-Mead", options=dict(maxiter=4000)).x
    out.offset, out.offset_frac, out.wide, out.bad = (float(x) for x in (np.exp(p[0]), np.exp(p[1]), np.exp(p[2]), 1 / (1 + np.exp(-p[3]))))
    return out, len(S)
