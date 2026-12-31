"""Tie one exposure to a reference frame.

Given stars at measured positions p (approximately on the reference tangent plane) and their offsets u = reference - measured,

    u_i = H(p_i) beta + g(p_i) + e_i,   beta ~ N(0, B),   g ~ GP(0, K),   e_i ~ N(0, S_i + jitter^2)

the plate terms beta and the distortion g are integrated out exactly (universal kriging). On top of that the tie averages over
the exposure's own distortion amplitude and over which reference stars are bad, so every prediction is a small mixture of
Gaussians, reported by its mean and covariance.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import expit, logsumexp

from . import geometry, kernels
from .hyper import Hyper

LOG2PI = np.log(2 * np.pi)
_I2 = np.eye(2)


def _as_cov(S, n):
    S = np.asarray(S, float)
    if S.shape == (n, 2, 2):
        return S
    if S.shape == (n, 2):
        return S[:, :, None] * _I2
    if S.shape in ((n,), ()):
        return np.broadcast_to(S, (n,))[:, None, None] * _I2
    raise ValueError(f"covariances must have shape ({n}, 2, 2), ({n}, 2) or ({n},); got {S.shape}")


def _basis(p, center, hyper, extra=None):
    """Polynomial terms (N, P) in coordinates scaled by plate_scale, then any per-star covariates, and the prior sd of each."""
    q = (p - center) / hyper.plate_scale
    cols, sd = [], []
    for deg in range(hyper.order + 1):
        for k in range(deg + 1):
            cols.append(q[:, 0] ** (deg - k) * q[:, 1] ** k)
            sd.append(hyper.plate_sd[deg])
    if extra is not None:
        extra = np.asarray(extra, float).reshape(len(p), -1)
        if not np.isfinite(extra).all():
            raise ValueError("covariates must be finite; give stars with no measured value the typical one")
        cols += list(extra.T)
        sd += list(np.broadcast_to(np.asarray(hyper.extra_sd, float), extra.shape[1:]))
    return np.stack(cols, 1), np.array(sd, float)


def _prior(sd, hyper):
    """Prior precision of the coefficients (two per term, east and north) and half its log determinant, leaving out terms with no prior."""
    sd = np.repeat(sd, 2)
    flat = np.isinf(sd)
    P = np.diag(np.where(flat, 0.0, 1.0 / np.where(flat, 1.0, sd) ** 2))
    half = -np.log(sd[~flat]).sum()
    if hyper.plate_cov is not None and hyper.order > 0:  # the linear terms vary together: columns 2 to 5 are x to east, x to north, y to east, y to north
        P[2:6, 2:6] = np.linalg.inv(np.asarray(hyper.plate_cov, float))
        half += (0.0 if flat[2] else np.log(sd[2:6]).sum()) + 0.5 * np.linalg.slogdet(P[2:6, 2:6])[1]
        flat[2:6] = False
    return P, half, flat


def _gauss_logpdf(e, C):
    """log N(e; 0, C) for stacks of 2-vectors."""
    det = C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2
    q = (C[:, 1, 1] * e[:, 0] ** 2 - 2 * C[:, 0, 1] * e[:, 0] * e[:, 1] + C[:, 0, 0] * e[:, 1] ** 2) / det
    return -0.5 * (q + np.log(det)) - LOG2PI


class _State:
    """The exact Gaussian solution for one distortion amplitude and one assignment of bad stars."""

    def __init__(self, tie, f, bad):
        n = tie.n
        self.f, self.bad = f, bad
        self.N = tie.N + (tie.hyper.sig_out**2 * bad)[:, None, None] * _I2
        V = tie.K1 * f * f
        i = np.arange(n)
        for a in (0, 1):
            for b in (0, 1):
                V[2 * i + a, 2 * i + b] += self.N[:, a, b]
        self.L = np.linalg.cholesky(V)
        self.Hw = solve_triangular(self.L, tie.H, lower=True, check_finite=False)
        yw = solve_triangular(self.L, tie.y, lower=True, check_finite=False)
        M = self.Hw.T @ self.Hw + tie.prec0
        self.R = np.linalg.cholesky(M)
        self.b = cho_solve((self.R, True), self.Hw.T @ yw, check_finite=False)
        r = yw - self.Hw @ self.b
        self.alpha = solve_triangular(self.L.T, r, lower=False, check_finite=False)
        quad = r @ r + self.b @ tie.prec0 @ self.b
        self.logz = -0.5 * quad - np.log(np.diag(self.L)).sum() - np.log(np.diag(self.R)).sum() + tie.logprior0 - 0.5 * (2 * n - tie.n_flat) * LOG2PI

    def respond(self, Y):
        """What b and alpha would be for other offsets of the same stars, the columns of Y (2N, k)."""
        Yw = solve_triangular(self.L, Y, lower=True, check_finite=False)
        b = cho_solve((self.R, True), self.Hw.T @ Yw, check_finite=False)
        return b, solve_triangular(self.L.T, Yw - self.Hw @ b, lower=False, check_finite=False)

    def loo(self):
        """Residual of each star from the prediction of all others, and that residual's covariance (own noise included)."""
        n = len(self.bad)
        Li = solve_triangular(self.L, np.eye(2 * n), lower=True, check_finite=False)
        Vi = Li.T @ Li
        W = solve_triangular(self.R, (Vi @ self._H).T, lower=True, check_finite=False)
        Q = Vi - W.T @ W
        B = np.stack([Q[2 * np.arange(n) + a, 2 * np.arange(n) + b] for a in (0, 1) for b in (0, 1)], -1).reshape(n, 2, 2)
        C = np.linalg.inv(B)
        C = 0.5 * (C + C.transpose(0, 2, 1))
        return np.einsum("nij,nj->ni", C, self.alpha.reshape(n, 2)), C


class Tie:
    """Tie an exposure to the reference frame.

    Parameters
    ----------
    xy : (N, 2) measured star positions, arcsec, roughly on the reference tangent plane
    u : (N, 2) reference minus measured position, arcsec
    S : (N, 2, 2), (N, 2) or (N,) total measurement covariance of u, arcsec^2 (centroid plus reference error)
    hyper : Hyper
    center : origin of the plate terms; use a fixed point of the detector when hyper.plate_sd is finite
    extra : (N, k) covariates per star, such as color or magnitude, each given its own marginalised linear term per axis. This is how
        differential refraction and brightness-dependent centroids are handled. Centre them on typical values.
    robust : treat reference stars as possible outliers (default: whenever hyper.p_out > 0)
    bad : fix which stars are bad instead of inferring it
    """

    max_ambiguous = 8
    enumerate_below = 100

    def __init__(self, xy, u, S, hyper: Hyper, center=None, robust=None, bad=None, extra=None):
        self.xy = np.asarray(xy, float).reshape(-1, 2)
        self.n = n = len(self.xy)
        self.u = np.asarray(u, float).reshape(n, 2)
        self.hyper = hyper
        self._raw_S = _as_cov(S, n).copy()
        self.S = self._raw_S * hyper.err_scale**2
        self._extra = None if extra is None else np.array(extra, float).reshape(n, -1)
        self.N = self.S + np.diag(np.square(hyper.jitter))
        self.center = self.xy.mean(0) if center is None else np.asarray(center, float)
        B, sd = _basis(self.xy, self.center, hyper, extra)
        self.n_extra = 0 if extra is None else B.shape[1] - (hyper.order + 1) * (hyper.order + 2) // 2
        self.H = np.kron(B, _I2)
        self.prec0, self.logprior0, flat = _prior(sd, hyper)
        self.n_flat = int(flat.sum())
        if self.n_flat and np.linalg.matrix_rank(self.H[:, flat]) < self.n_flat:
            raise ValueError(f"{n} reference stars cannot constrain {self.n_flat // 2} plate terms per axis without a prior; "
                             "add stars, lower the order, or give finite plate_sd (and extra_sd)")
        self.y = self.u.ravel()
        self.K1 = kernels.cov(self.xy, self.xy, hyper)
        if hyper.amp_spread > 0:
            x, w = np.polynomial.hermite.hermgauss(7)
            self._nodes = np.exp(np.sqrt(2) * hyper.amp_spread * x), np.log(w / np.sqrt(np.pi))
        else:
            self._nodes = np.ones(1), np.zeros(1)
        self.robust = (hyper.p_out > 0) if robust is None else robust
        self._fixed_bad = None if bad is None else np.array(bad, bool)
        self._fit(self._fixed_bad)

    # --- fitting ------------------------------------------------------------------------------------------------------

    def _state(self, f, bad):
        s = _State(self, f, bad)
        s._H = self.H
        return s

    def _log_flags(self, bad):
        p = self.hyper.p_out
        return bad.sum() * np.log(p) + (~bad).sum() * np.log1p(-p) if p > 0 else 0.0

    def _p_bad(self, s):
        e, C = s.loo()
        F = C - s.N  # frame variance at each star, without its own noise
        p = self.hyper.p_out
        good = _gauss_logpdf(e, F + self.N) + np.log1p(-p)
        out = _gauss_logpdf(e, F + self.N + self.hyper.sig_out**2 * _I2) + np.log(p)
        return expit(out - good)

    def _fit(self, bad):
        f, lw = self._nodes
        none = np.zeros(self.n, bool)
        fixed = bad if bad is not None else none
        states = [self._state(a, fixed) for a in f]
        lz = np.array([s.logz for s in states]) + lw
        can_leave_one_out = 2 * (self.n - 1) >= self.n_flat + 2
        if self.robust and bad is None and can_leave_one_out:
            cur, q = none, int(np.argmax(lz))
            pb = self._p_bad(states[q])
            few = self.n <= self.enumerate_below
            for _ in range(self.n):
                wrong = np.where(cur, 0.5 - pb, pb - 0.5)
                if wrong.max() <= 0:
                    break
                cur = cur.copy()
                # one star at a time when stars are few, so that an outlier cannot make good stars look bad; in bulk when they are many
                k = np.argmax(wrong) if few else wrong > min(0.49, wrong.max() - 1e-9)
                cur[k] = ~cur[k]
                if cur.sum() > max(1, self.n // 3):
                    break
                # an outlier inflates the apparent distortion, so the amplitude is chosen again after each change
                near = range(max(0, q - 1), min(len(f), q + 2)) if len(f) > 1 else range(1)
                trial = {i: self._state(f[i], cur) for i in near}
                q = max(trial, key=lambda i: trial[i].logz + lw[i])
                pb = self._p_bad(trial[q])
            # stars that could be either are summed over both ways; with many stars none matters enough for that
            unsure = np.flatnonzero((pb > 2e-3) & (pb < 1 - 2e-3)) if few else np.zeros(0, int)
            unsure = unsure[np.argsort(-np.minimum(pb, 1 - pb)[unsure])][: self.max_ambiguous]
            base = cur.copy()
            states, prior = [], []
            keep = np.flatnonzero(lz > lz.max() - 12.0) if not cur.any() else np.arange(len(f))
            for m in range(len(unsure) + 1):
                if m > 3 and len(unsure) > 5:
                    break
                for sub in combinations(unsure, m):
                    c = base.copy()
                    c[list(sub)] = ~c[list(sub)]
                    for q in keep:
                        states.append(self._state(f[q], c))
                        prior.append(lw[q] + self._log_flags(c))
            lz = np.array([s.logz for s in states]) + np.array(prior)
            self.p_bad = pb.copy()
        else:
            self.p_bad = fixed.astype(float)
        self.logz = float(logsumexp(lz))
        w = np.exp(lz - self.logz)
        ok = w > 1e-4 * w.max()
        self.states = [s for s, k in zip(states, ok, strict=True) if k]
        self._lz = lz[ok]
        self.weights = w[ok] / w[ok].sum()
        if self.robust and bad is None and can_leave_one_out:
            pb = sum(a * s.bad for a, s in zip(self.weights, self.states, strict=True))
            amb = np.zeros(self.n, bool)
            amb[unsure] = True
            self.p_bad = np.where(amb, pb, self.p_bad)

    # --- predictions ----------------------------------------------------------------------------------------------------

    @staticmethod
    def _mix(w, mu, C):
        """Mean and covariance of a mixture; w (C, M), mu (C, M, 2), C (C, M, 2, 2)."""
        m = np.einsum("cm,cmi->mi", w, mu)
        d = mu - m
        return m, np.einsum("cm,cmij->mij", w, C + d[..., :, None] * d[..., None, :])

    def _at(self, xy, extra):
        """New positions, their plate terms (2M, P), and their covariance with the reference stars (2M, 2N) at the typical amplitude."""
        p = np.asarray(xy, float).reshape(-1, 2)
        if (0 if extra is None else np.asarray(extra).reshape(len(p), -1).shape[1]) != self.n_extra:
            raise ValueError(f"this tie was made with {self.n_extra} covariates per star; give the same ones for the new sources")
        return p, np.kron(_basis(p, self.center, self.hyper, extra)[0], _I2), kernels.cov(p, self.xy, self.hyper)

    def response(self, xy, Y, extra=None):
        """How predictions depend on the offsets of the reference stars: what would be predicted at new positions if those were Y (N, 2, k), as
        (C, M, 2, k) for the C solutions that the tie averages over, which count by their ``weights``."""
        p, Hs, K1 = self._at(xy, extra)
        Y = np.asarray(Y, float).reshape(2 * self.n, -1)
        return np.stack([(Hs @ b + s.f**2 * (K1 @ a)).reshape(len(p), 2, -1) for s in self.states for b, a in [s.respond(Y)]])

    def predict(self, xy, S=None, full=False, extra=None):
        """Offset u (reference minus measured) at new positions, with its covariance.

        Without ``S`` this is the uncertainty of the frame itself. With ``S``, the measurement covariance of the new sources,
        their own noise and the extra scatter are added, giving the uncertainty of each source's reference position.
        ``full=True`` returns the joint (2M, 2M) covariance of all of them, of which each source's own noise is part of its block on the
        diagonal only. ``extra`` holds the new sources' covariates, and is required if the tie was given any.
        """
        p, Hs, K1 = self._at(xy, extra)
        m, h = len(p), self.hyper
        noise = None if S is None else _as_cov(S, m) * h.err_scale**2 + np.diag(np.square(h.jitter))
        mus, covs = [], []
        for s in self.states:
            K = K1 * s.f**2
            mus.append((Hs @ s.b + K @ s.alpha).reshape(m, 2))
            A = solve_triangular(s.L, K.T, lower=True, check_finite=False)
            T = solve_triangular(s.R, (Hs - A.T @ s.Hw).T, lower=True, check_finite=False)
            if full:
                covs.append(kernels.cov(p, p, h, s.f) - A.T @ A + T.T @ T)
            else:
                A, T = A.reshape(-1, m, 2), T.reshape(-1, m, 2)
                covs.append(kernels.variance(h, s.f) - np.einsum("kmi,kmj->mij", A, A) + np.einsum("kmi,kmj->mij", T, T))
        mus = np.array(mus)
        if full:
            w = self.weights
            mean = np.einsum("c,cmi->mi", w, mus)
            d = (mus - mean).reshape(len(w), -1)
            C = np.einsum("c,cij->ij", w, np.array(covs)) + (d * w[:, None]).T @ d
            if noise is not None:
                i = 2 * np.arange(m)[:, None] + np.arange(2)
                C[i[:, :, None], i[:, None, :]] += noise
            return mean, C
        mean, C = self._mix(np.repeat(self.weights[:, None], m, 1), mus, np.array(covs))
        return mean, C if noise is None else C + noise

    def leave_one_out(self, *, approximate=False):
        """Predict every reference star from the others.

        Returns (residual, frame covariance, total covariance): residual = u minus its prediction; the total adds the star's own
        noise as a good star. The plate origin and supplied hyperparameters stay fixed.

        A fixed Gaussian uses the analytic identity. Adaptive mixtures require one refit per star because the full fit
        prunes states using all offsets. For fast diagnostics, approximate=True reweights only the surviving states,
        so the omitted offset may influence its own prediction.
        """
        if 2 * (self.n - 1) < self.n_flat:
            raise ValueError("too few reference stars to leave one out")
        adaptive = self.hyper.amp_spread > 0 or (self.robust and self._fixed_bad is None)
        if adaptive and not approximate:
            residual, frame = np.empty_like(self.u), np.empty_like(self.N)
            for i in range(self.n):
                keep = np.arange(self.n) != i
                extra = None if self._extra is None else self._extra[keep]
                bad = None if self._fixed_bad is None else self._fixed_bad[keep]
                fit = Tie(self.xy[keep], self.u[keep], self._raw_S[keep], self.hyper,
                          center=self.center, robust=self.robust, bad=bad, extra=extra)
                target = None if self._extra is None else self._extra[i:i + 1]
                mean, cov = fit.predict(self.xy[i:i + 1], extra=target)
                residual[i], frame[i] = self.u[i] - mean[0], cov[0]
            return residual, frame, frame + self.N

        lw, mu, F = [], [], []
        for lz, s in zip(self._lz, self.states, strict=True):
            e, C = s.loo()
            lw.append(lz - _gauss_logpdf(e, C))
            mu.append(self.u - e)
            F.append(C - s.N)
        lw = np.array(lw)
        w = np.exp(lw - logsumexp(lw, axis=0))
        m, C = self._mix(w, np.array(mu), np.array(F))
        return self.u - m, C, C + self.N


class FrameTie:
    """A tie between a pixel catalogue and the sky, made by :func:`tie_catalogs`."""

    def __init__(self, tie, J, t, ra0, dec0):
        self.tie, self.J, self.t, self.ra0, self.dec0 = tie, J, t, ra0, dec0

    def to_plane(self, x, y, sx=0.0, sy=0.0, rho=0.0, own_noise=True):
        """Tangent-plane position (arcsec) and covariance of sources at pixel (x, y)."""
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        p = np.c_[x, y] @ self.J.T + self.t
        S = geometry.pixel_covariance(np.broadcast_to(sx, x.shape), np.broadcast_to(sy, x.shape), np.broadcast_to(rho, x.shape))
        S = np.einsum("ij,njk,lk->nil", self.J, S, self.J)
        u, C = self.tie.predict(p, S if own_noise else None)
        return p + u, C

    def to_sky(self, x, y, sx=0.0, sy=0.0, rho=0.0, own_noise=True):
        """(ra, dec) in degrees and the (east, north) covariance in arcsec^2."""
        xy, C = self.to_plane(x, y, sx, sy, rho, own_noise)
        ra, dec = geometry.deproject(xy, self.ra0, self.dec0)
        return ra, dec, C


def tie_catalogs(x, y, sx, sy, ref, mjd, hyper, rho=0.0, ra0=None, dec0=None, center=None, linear=None):
    """Tie pixel positions to a reference catalogue whose rows are already matched to them.

    ``ref`` is a mapping of Gaia-style columns (ra, dec, parallax, pmra, pmdec, their _error and _corr columns); it is moved to
    ``mjd`` with its full covariance. The tangent plane touches the sky at (ra0, dec0), by default in the middle of the reference stars.
    ``linear`` = (J, t) is an approximate pixel-to-tangent-plane map; by default it is fitted.
    With a finite ``hyper.plate_sd`` give the instrument's nominal map, since the prior describes departures from it.
    """
    middle = geometry.middle(ref["ra"], ref["dec"])
    ra0, dec0 = middle[0] if ra0 is None else ra0, middle[1] if dec0 is None else dec0
    a, Sa = geometry.at_epoch(ref, mjd, ra0, dec0)
    if linear is None:
        if np.any(np.isfinite(hyper.plate_sd[1:])) or hyper.plate_cov is not None:
            raise ValueError("a finite plate_sd or a plate_cov describes departures from the instrument's nominal map: pass linear=(J, t)")
        J, t = geometry.linear_map(x, y, a)
        # the shift was fitted to these stars, so a prior on it would be circular
        hyper = replace(hyper, plate_sd=(float("inf"),) + tuple(hyper.plate_sd[1:]))
    else:
        J, t = np.asarray(linear[0], float), np.asarray(linear[1], float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    p = np.c_[x, y] @ J.T + t
    Sb = geometry.pixel_covariance(np.broadcast_to(sx, x.shape), np.broadcast_to(sy, x.shape), np.broadcast_to(rho, x.shape))
    Sb = np.einsum("ij,njk,lk->nil", J, Sb, J)
    c = None if center is None else np.asarray(center, float) @ J.T + t
    return FrameTie(Tie(p, a - p, Sa + Sb, hyper, center=c), J, t, ra0, dec0)
