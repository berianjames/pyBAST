"""Hyperparameters of a tie, and how to learn them from many exposures of the same kind."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import numpy as np

from .kernels import gradient_amp

INF = float("inf")


@dataclass(frozen=True)
class Hyper:
    """Everything the tie assumes about an instrument and its atmosphere. Lengths are arcsec.

    amp, scale, angle, rho, family   the correlated distortion (see kernels.cov; the amplitudes of a curlfree one depend on its scales)
    amp_spread                       natural-log scatter of the amplitude from exposure to exposure
    jitter                           extra scatter per star and axis, added to the quoted errors
    err_scale                        factor on the quoted centroid errors
    plate_sd                         prior standard deviation of the polynomial terms of degree 0, 1, 2, ...,
                                     as displacements in arcsec at plate_scale from the centre; inf means no prior
    plate_cov                        optional 4 x 4 prior covariance of the linear terms (x to east, x to north, y to east, y to north),
                                     arcsec^2 at plate_scale; it takes the place of plate_sd[1]. Rotation, scale and shear rarely vary alike
    extra_sd                         prior standard deviation (arcsec per unit) of the terms in per-star covariates such as color or
                                     magnitude, when a tie is given any; one number for all covariates or one for each; inf means no prior
    p_out, sig_out                   fraction of bad reference stars, and the extra scatter they carry
    """

    amp: tuple = (0.02, 0.02)
    scale: tuple = (300.0, 300.0)
    jitter: tuple = (0.005, 0.005)
    err_scale: float = 1.0
    amp_spread: float = 0.0
    angle: float = 0.0
    rho: float = 0.0
    family: str = "matern32"
    plate_sd: tuple = (INF, INF)
    plate_scale: float = 300.0
    plate_cov: tuple | None = None
    extra_sd: float = INF
    p_out: float = 0.0
    sig_out: float = 0.3

    @property
    def order(self) -> int:
        return len(self.plate_sd) - 1

    def flat(self):
        """The same model with no prior on the plate terms. A prior on covariate terms, which few stars could never constrain, is kept."""
        return replace(self, plate_sd=(INF,) * len(self.plate_sd), plate_cov=None)

    def without_distortion(self):
        """Affine plus extra scatter: the distortion's mean variance is moved into the jitter so the total is unchanged."""
        g = np.exp(self.amp_spread**2)  # rms over the log-normal spread of amplitudes
        j = tuple(float(np.hypot(a * g, s)) for a, s in zip(self.amp, self.jitter, strict=True))
        none = (1e-9, 1e-9)
        return replace(self, amp=gradient_amp(none, self.scale) if self.family == "curlfree" else none, amp_spread=0.0, jitter=j)


# --- packing to an unconstrained vector -------------------------------------------------------------------------------

_LOG = {"amp": 2, "scale": 2, "jitter": 2, "err_scale": 1, "amp_spread": 1}
_PARTIAL = ("plate_sd", "extra_sd")  # may hold several values, of which the infinite ones stay as they are
_BOUNDS = {"amp": (1e-5, 1.0), "scale": (5.0, 2e4), "jitter": (1e-5, 1.0), "err_scale": (0.3, 3.0), "amp_spread": (0.02, 1.2), "plate_sd": (1e-5, 1e3), "extra_sd": (1e-5, 1e2)}
_PRIOR = {"amp": (np.log(0.02), 2.0), "scale": (np.log(300.0), 1.5), "jitter": (np.log(0.005), 2.0), "err_scale": (0.0, 0.3),
          "amp_spread": (np.log(0.4), 0.8)}


def _finite(h, name):
    v = np.atleast_1d(getattr(h, name))
    return v[np.isfinite(v)]


def _count(h, name):
    if name == "amp" and h.family == "curlfree":
        return 1  # the geometric mean of the two, which follow from it and the scales
    return len(_finite(h, name)) if name in _PARTIAL else _LOG.get(name, 1)


def _pack(h, free):
    v = []
    for name in free:
        if name in _PARTIAL:  # terms with no prior stay without one
            v += list(np.log(_finite(h, name)))
        elif name in ("angle", "rho"):
            v.append(np.arctanh(h.rho) if name == "rho" else h.angle)
        elif name == "amp" and h.family == "curlfree":
            v.append(0.5 * np.log(h.amp[0] * h.amp[1]))
        else:
            v += list(np.log(np.maximum(np.atleast_1d(getattr(h, name)), 1e-6)))
    return np.array(v, float)


def _unpack(v, h, free):
    kw, i = {}, 0
    for name in free:
        n = _count(h, name)
        if name in _PARTIAL:
            old, new = getattr(h, name), iter(np.exp(v[i : i + n]))
            kw[name] = tuple(float(next(new)) if np.isfinite(s) else INF for s in old) if np.ndim(old) else float(next(new))
        elif name in ("angle", "rho"):
            kw[name] = float(np.tanh(v[i])) if name == "rho" else float(v[i])
        else:
            x = np.exp(v[i:i + n])
            kw[name] = float(x[0]) if n == 1 else tuple(float(q) for q in x)
        i += n
    if h.family == "curlfree":  # one amplitude, given the scales
        kw["amp"] = gradient_amp(np.broadcast_to(kw.get("amp", h.amp), 2), kw.get("scale", h.scale))
    return replace(h, **kw)


def _bounds(h, free):
    b = []
    for name in free:
        if name in ("angle", "rho"):
            b.append((-1.6, 1.6))
        else:
            b += [tuple(np.log(_BOUNDS[name]))] * _count(h, name)
    return b


def _logprior(v, h, free):
    lp, i = 0.0, 0
    for name in free:
        n = _count(h, name)
        if name in _PRIOR:
            m, s = _PRIOR[name]
            lp -= 0.5 * float(np.sum(((v[i:i + n] - m) / s) ** 2))
        elif name == "rho":
            lp -= 0.5 * float(v[i] ** 2)
        i += n
    return lp


# --- objective, evaluated in parallel over exposures --------------------------------------------------------------------

_STATE = {}


def _init(exposures):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    _STATE["exposures"] = exposures


def _tie(i, h, **kw):
    from .tie import Tie

    e = _STATE["exposures"][i]
    return Tie(e[0], e[1], e[2], h, center=e[3] if len(e) > 3 else None, extra=e[4] if len(e) > 4 else None, **kw)


def _chunk_loglike(args):
    h, idx, bad = args
    return sum(_tie(i, h, robust=False, bad=bad[i]).logz for i in idx)


def _chunk_plate(args):
    """Second moments of the linear terms of some exposures, about zero: posterior mean squared plus posterior covariance."""
    h, idx = args
    M = np.zeros((4, 4))
    for i in idx:
        t = _tie(i, h)
        s = t.states[int(np.argmax(t.weights))]
        M += np.outer(s.b[2:6], s.b[2:6]) + np.linalg.inv(s.R @ s.R.T)[2:6, 2:6]
    return M


def _chunk_flags(args):
    h, idx = args
    return [(i, _tie(i, h).p_bad) for i in idx]


@dataclass
class HyperFit:
    hyper: Hyper
    logz: float
    n_exposures: int
    n_stars: int
    history: list = field(default_factory=list)


def _second_moments(h, run, chunks, n, weight, rounds, tol):
    """The 4 x 4 covariance of the linear plate terms by expectation maximization, drawn toward plate_sd[1]^2 for each with the weight of so many exposures."""
    s = h.plate_sd[1]
    for _ in range(rounds):
        old = np.eye(4) * s**2 if h.plate_cov is None else np.array(h.plate_cov)
        new = (sum(run(_chunk_plate, [(h, c) for c in chunks])) + weight * s**2 * np.eye(4)) / (n + weight)
        h = replace(h, plate_cov=tuple(tuple(float(v) for v in row) for row in 0.5 * (new + new.T)))
        if np.abs(new - old).max() < tol * np.trace(new) / 4:
            break
    return h


def plate_covariance(exposures, hyper, workers=1, rounds=60, tol=0.002):
    """What the exposures alone say about the covariance (4 x 4, arcsec^2) of their linear plate terms, given all other hyperparameters.

    The one that fit_hyper learns is a prior for other exposures, and is therefore drawn a little toward equal and uncorrelated terms. This one is
    not: it describes these exposures.
    """
    from concurrent.futures import ProcessPoolExecutor

    exposures, n = [tuple(e) for e in exposures], len(exposures)
    chunks = [c for c in (list(range(n))[i :: max(1, workers)] for i in range(max(1, workers))) if c]
    if workers <= 1:
        _init(exposures)
        return np.array(_second_moments(hyper, map, chunks, n, 0, rounds, tol).plate_cov)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(exposures,)) as pool:
        return np.array(_second_moments(hyper, pool.map, chunks, n, 0, rounds, tol).plate_cov)


def fit_hyper(exposures, start=None, free=("amp", "scale", "jitter", "amp_spread", "plate_sd", "plate_cov"), workers=1, rounds=2, robust=True, maxiter=60):
    """Learn hyperparameters by maximising the summed marginal likelihood of many exposures.

    ``exposures`` is a list of (xy, u, S), (xy, u, S, center) or (xy, u, S, center, extra) tuples as taken by :class:`pybast.Tie`. Each exposure's plate terms, and
    its own distortion amplitude if ``amp_spread`` is free, are marginalised. A degree whose starting ``plate_sd`` is infinite keeps no
    prior, which is right for the shift when the pointing is unknown. With ``robust``, stars judged bad under the
    current hyperparameters are down-weighted and ``p_out`` is re-estimated between rounds.

    With "plate_cov" in ``free`` the full covariance of the linear terms is learned as well, by expectation maximization once the other
    hyperparameters are known. It is drawn toward equal and uncorrelated terms with the weight of four exposures.

    A ``curlfree`` distortion has a single amplitude, of which the two along its axes follow from the scales (see kernels.gradient_amp).
    """
    from concurrent.futures import ProcessPoolExecutor

    from scipy.optimize import minimize

    exposures = [tuple(e) for e in exposures]
    if "extra_sd" in free and not (start and len(_finite(start, "extra_sd"))):
        raise ValueError("extra_sd is free but has no finite starting value")
    h = start or Hyper(plate_sd=(0.1, 0.03), amp_spread=0.4, p_out=0.02 if robust else 0.0)
    if h.family == "curlfree":
        h = replace(h, amp=gradient_amp(h.amp, h.scale))
    full, free = "plate_cov" in free and h.order > 0, tuple(k for k in free if k != "plate_cov")
    if full:
        h = replace(h, plate_cov=None)  # the others are learned with equal and uncorrelated terms
        if not np.isfinite(h.plate_sd[1]):
            raise ValueError("plate_cov is free but plate_sd has no finite starting value for the linear terms")
    if "plate_sd" in free and not len(_finite(h, "plate_sd")):
        raise ValueError("plate_sd is free but has no finite starting value; give one for each degree that should get a prior")
    n, hist = len(exposures), []
    chunks = [list(range(n))[i::max(1, workers)] for i in range(max(1, workers))]
    chunks = [c for c in chunks if c]
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(workers, initializer=_init, initargs=(exposures,))
        run = pool.map
    else:
        _init(exposures)
        run = map
    try:
        bad = [np.zeros(len(e[0]), bool) for e in exposures]
        for r in range(rounds if robust else 1):
            if robust:
                flags = dict(kv for c in run(_chunk_flags, [(h, c) for c in chunks]) for kv in c)
                bad = [flags[i] > 0.5 for i in range(n)]
                pm = float(np.mean(np.concatenate([flags[i] for i in range(n)])))
                h = replace(h, p_out=float(np.clip(pm, 1e-3, 0.2)))

            def f(v, h=h, bad=bad):
                t = _unpack(v, h, free)
                try:
                    return -(sum(run(_chunk_loglike, [(t, c, {i: bad[i] for i in c}) for c in chunks])) + _logprior(v, h, free))
                except np.linalg.LinAlgError:
                    return 1e12

            res = minimize(f, _pack(h, free), method="L-BFGS-B", options=dict(maxiter=maxiter, eps=1e-3, ftol=1e-7), bounds=_bounds(h, free))
            h = _unpack(res.x, h, free)
            hist.append((r, float(-res.fun), h))
        if full:
            h = _second_moments(h, run, chunks, n, 4, 25, 0.01)
            h = replace(h, plate_sd=(h.plate_sd[0], float(np.sqrt(np.trace(np.array(h.plate_cov)) / 4)), *h.plate_sd[2:]))
    finally:
        if pool:
            pool.shutdown()
    return HyperFit(h, hist[-1][1], n, int(sum(len(e[0]) for e in exposures)), hist)
