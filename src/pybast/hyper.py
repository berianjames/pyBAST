"""Hyperparameters of a tie, and how to learn them from many exposures of the same kind."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import numpy as np

INF = float("inf")


@dataclass(frozen=True)
class Hyper:
    """Everything the tie assumes about an instrument and its atmosphere. Lengths are arcsec.

    amp, scale, angle, rho, family   the correlated distortion (see kernels.cov)
    amp_spread                       natural-log scatter of the amplitude from exposure to exposure
    jitter                           extra scatter per star and axis, added to the quoted errors
    err_scale                        factor on the quoted centroid errors
    plate_sd                         prior standard deviation of the polynomial terms of degree 0, 1, 2, ...,
                                     as displacements in arcsec at plate_scale from the centre; inf means no prior
    extra_sd                         prior standard deviation (arcsec per unit) of the terms in per-star covariates such as color or
                                     magnitude, when a tie is given any; inf means no prior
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
    extra_sd: float = INF
    p_out: float = 0.0
    sig_out: float = 0.3

    @property
    def order(self) -> int:
        return len(self.plate_sd) - 1

    def flat(self):
        """The same model with no prior on the plate terms. A prior on covariate terms, which few stars could never constrain, is kept."""
        return replace(self, plate_sd=(INF,) * len(self.plate_sd))

    def without_distortion(self):
        """Affine plus extra scatter: the distortion's mean variance is moved into the jitter so the total is unchanged."""
        g = np.exp(self.amp_spread**2)  # rms over the log-normal spread of amplitudes
        j = tuple(float(np.hypot(a * g, s)) for a, s in zip(self.amp, self.jitter, strict=True))
        return replace(self, amp=(1e-9, 1e-9), amp_spread=0.0, jitter=j)


# --- packing to an unconstrained vector -------------------------------------------------------------------------------

_LOG = {"amp": 2, "scale": 2, "jitter": 2, "err_scale": 1, "amp_spread": 1, "extra_sd": 1}
_BOUNDS = {"amp": (1e-5, 1.0), "scale": (5.0, 2e4), "jitter": (1e-5, 1.0), "err_scale": (0.3, 3.0), "amp_spread": (0.02, 1.2), "plate_sd": (1e-5, 1e3), "extra_sd": (1e-5, 1e2)}
_PRIOR = {"amp": (np.log(0.02), 2.0), "scale": (np.log(300.0), 1.5), "jitter": (np.log(0.005), 2.0), "err_scale": (0.0, 0.3),
          "amp_spread": (np.log(0.4), 0.8)}


def _n_plate(h):
    return int(np.isfinite(h.plate_sd).sum())


def _pack(h, free):
    v = []
    for name in free:
        if name == "plate_sd":  # degrees with no prior stay without one
            v += [np.log(s) for s in h.plate_sd if np.isfinite(s)]
        elif name in ("angle", "rho"):
            v.append(np.arctanh(h.rho) if name == "rho" else h.angle)
        else:
            v += list(np.log(np.maximum(np.atleast_1d(getattr(h, name)), 1e-6)))
    return np.array(v, float)


def _unpack(v, h, free):
    kw, i = {}, 0
    for name in free:
        if name == "plate_sd":
            new = iter(np.exp(v[i:]))
            kw[name] = tuple(float(next(new)) if np.isfinite(s) else INF for s in h.plate_sd)
            n = _n_plate(h)
        elif name in ("angle", "rho"):
            n = 1
            kw[name] = float(np.tanh(v[i])) if name == "rho" else float(v[i])
        else:
            n = _LOG[name]
            x = np.exp(v[i:i + n])
            kw[name] = float(x[0]) if n == 1 else tuple(float(q) for q in x)
        i += n
    return replace(h, **kw)


def _bounds(h, free):
    b = []
    for name in free:
        if name in ("angle", "rho"):
            b.append((-1.6, 1.6))
        else:
            b += [tuple(np.log(_BOUNDS[name]))] * (_n_plate(h) if name == "plate_sd" else _LOG[name])
    return b


def _logprior(v, h, free):
    lp, i = 0.0, 0
    for name in free:
        n = _n_plate(h) if name == "plate_sd" else _LOG.get(name, 1)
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


def fit_hyper(exposures, start=None, free=("amp", "scale", "jitter", "amp_spread", "plate_sd"), workers=1, rounds=2, robust=True, maxiter=60):
    """Learn hyperparameters by maximising the summed marginal likelihood of many exposures.

    ``exposures`` is a list of (xy, u, S), (xy, u, S, center) or (xy, u, S, center, extra) tuples as taken by :class:`pybast.Tie`. Each exposure's plate terms, and
    its own distortion amplitude if ``amp_spread`` is free, are marginalised. A degree whose starting ``plate_sd`` is infinite keeps no
    prior, which is right for the shift when the pointing is unknown. With ``robust``, stars judged bad under the
    current hyperparameters are down-weighted and ``p_out`` is re-estimated between rounds.
    """
    from concurrent.futures import ProcessPoolExecutor

    from scipy.optimize import minimize

    exposures = [tuple(e) for e in exposures]
    if "extra_sd" in free and not (start and np.isfinite(start.extra_sd)):
        raise ValueError("extra_sd is free but has no finite starting value")
    h = start or Hyper(plate_sd=(0.1, 0.03), amp_spread=0.4, p_out=0.02 if robust else 0.0)
    if "plate_sd" in free and not _n_plate(h):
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
    finally:
        if pool:
            pool.shutdown()
    return HyperFit(h, hist[-1][1], n, int(sum(len(e[0]) for e in exposures)), hist)
