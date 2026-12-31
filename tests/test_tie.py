"""Closed forms against brute force, and one test for each fault found in the 2012 code."""

from dataclasses import replace

import numpy as np
import pytest

from pybast import Hyper, Tie, geometry, kernels, metrics, simulate, tie_catalogs
from pybast.tie import _basis

INF = float("inf")
QUIET = Hyper(amp=(1e-9, 1e-9), jitter=(1e-9, 1e-9))
H = Hyper(amp=(0.02, 0.03), scale=(250.0, 400.0), jitter=(0.004, 0.006), rho=0.3, plate_sd=(0.1, 0.05))


def stars(n=12, seed=0, h=H):
    return simulate.exposure(n, h, np.random.default_rng(seed))[:3]


# --- brute force ------------------------------------------------------------------------------------------------------


def dense(xy, u, S, h, p, center):
    """Direct Gaussian conditioning on the full covariance, plate terms included."""
    B, sd = _basis(xy, center, h)
    Bs, _ = _basis(p, center, h)
    sd = np.where(np.isinf(sd), 5.0, sd)  # wide against the 0.02 arcsec signal, yet well conditioned
    A, As = np.kron(B * sd, np.eye(2)), np.kron(Bs * sd, np.eye(2))
    N = np.zeros((2 * len(xy),) * 2)
    for i in range(len(xy)):
        N[2 * i:2 * i + 2, 2 * i:2 * i + 2] = S[i] + np.diag(np.square(h.jitter))
    V = kernels.cov(xy, xy, h) + A @ A.T + N
    C = kernels.cov(p, xy, h) + As @ A.T
    W = np.linalg.inv(V)
    y = u.ravel()
    logz = -0.5 * (y @ W @ y + np.linalg.slogdet(V)[1] + len(y) * np.log(2 * np.pi))
    return (C @ W @ y).reshape(-1, 2), kernels.cov(p, p, h) + As @ As.T - C @ W @ C.T, logz


@pytest.mark.parametrize("family", ["matern32", "curlfree"])
def test_matches_dense_conditioning(family):
    h = replace(H, family=family)
    if family == "curlfree":
        h = replace(h, amp=kernels.gradient_amp(h.amp, h.scale))
    xy, u, S = stars()
    p = np.random.default_rng(5).uniform(-300, 300, (4, 2))
    T = Tie(xy, u, S, h, center=(0, 0))
    m, C = T.predict(p, full=True)
    md, Cd, lz = dense(xy, u, S, h, p, np.zeros(2))
    assert np.allclose(m, md, atol=1e-10) and np.allclose(C, Cd, atol=1e-10) and np.isclose(T.logz, lz)
    _, Cb = T.predict(p)
    assert np.allclose(Cb[2], Cd[4:6, 4:6], atol=1e-10)


def test_the_joint_covariance_counts_the_noise_of_new_sources():
    """With their measurement errors given, the blocks on its diagonal are the covariances of the single sources; the rest is that of the frame."""
    h = replace(H, amp_spread=0.4, p_out=0.05, err_scale=1.3)
    xy, u, S = stars()
    p, Sp = np.random.default_rng(5).uniform(-300, 300, (4, 2)), np.array([1.0, 4.0, 9.0, 16.0]) * 1e-6
    T = Tie(xy, u, S, h, center=(0, 0))
    (m, C), (mj, J), frame = T.predict(p, Sp), T.predict(p, Sp, full=True), T.predict(p, full=True)[1]
    assert np.allclose(m, mj) and all(np.allclose(J[2 * i : 2 * i + 2, 2 * i : 2 * i + 2], C[i]) for i in range(4))
    noise = np.repeat(Sp * 1.3**2, 2) + np.tile(np.square(h.jitter), 4)
    assert np.allclose(J - frame, np.diag(noise), atol=1e-15)


def test_flat_prior_is_the_wide_limit():
    xy, u, S = stars()
    p = np.array([[100.0, 50.0]])
    m, C = Tie(xy, u, S, H.flat(), center=(0, 0)).predict(p)
    md, Cd, _ = dense(xy, u, S, H.flat(), p, np.zeros(2))
    assert np.allclose(m, md, atol=1e-5) and np.allclose(C[0], Cd, rtol=1e-3, atol=1e-8)


def test_leave_one_out_equals_refitting():
    xy, u, S = stars(9)
    for h in (H, H.flat()):
        r, F, T = Tie(xy, u, S, h, center=(0, 0)).leave_one_out()
        for i in range(9):
            k = np.arange(9) != i
            m, C = Tie(xy[k], u[k], S[k], h, center=(0, 0)).predict(xy[i:i + 1])
            assert np.allclose(u[i] - m[0], r[i], atol=1e-9) and np.allclose(C[0], F[i], atol=1e-9)
        assert np.allclose(T - F, S + np.diag(np.square(h.jitter)))


@pytest.mark.parametrize("spread, robust, fixed", [(0.5, False, False), (0, True, False), (0.5, True, False), (0.5, True, True)])
def test_mixture_loo_excludes_the_target_before_selecting_states(spread, robust, fixed):
    h = replace(H, amp_spread=spread, p_out=0.02, err_scale=1.3, extra_sd=0.01)
    xy, u, S = stars(8, seed=42)
    extra = np.linspace(-1, 1, len(u))
    bad = np.arange(len(u)) == 3 if fixed else None
    fit = Tie(xy[1:], u[1:], S[1:], h, center=(0, 0), robust=robust,
              bad=None if bad is None else bad[1:], extra=extra[1:])
    mean, cov = fit.predict(xy[:1], extra=extra[:1])
    for shift in (0.0, 0.1, 0.25, 0.5):
        y = u.copy()
        y[0, 0] += shift
        tie = Tie(xy, y, S, h, center=(0, 0), robust=robust, bad=bad, extra=extra)
        r, F, T = tie.leave_one_out()
        np.testing.assert_allclose(y[0] - r[0], mean[0], atol=1e-10)
        np.testing.assert_allclose(F[0], cov[0], atol=1e-12)
        np.testing.assert_allclose(T - F, tie.N, atol=1e-12)


def test_invariant_to_order_and_origin():
    xy, u, S = stars(15)
    p = np.array([[30.0, -80.0]])
    h = replace(H.flat(), amp_spread=0.4, p_out=0.02)
    m, C = Tie(xy, u, S, h).predict(p)
    k = np.random.default_rng(1).permutation(15)
    for a, b, c, q in ((xy[k], u[k], S[k], p), (xy + 5000.0, u, S, p + 5000.0)):
        m2, C2 = Tie(a, b, c, h).predict(q)
        assert np.allclose(m, m2, atol=1e-8) and np.allclose(C, C2, atol=1e-8)


# --- the 2012 faults ----------------------------------------------------------------------------------------------------


def test_errors_are_those_of_a_gaussian_likelihood():
    """2012: the Bhattacharyya pseudo-likelihood made every error twice too large."""
    rng = np.random.default_rng(3)
    xy, S = rng.uniform(-300, 300, (40, 2)), np.full((40, 2), 0.01**2)
    X = np.c_[np.ones(40), xy]
    exact = np.linalg.inv(X.T @ X / 0.01**2)
    p = np.array([[200.0, -100.0]])
    q = np.array([1.0, 200.0, -100.0])
    _, C = Tie(xy, rng.normal(size=(40, 2)) * 0.01, S, QUIET).predict(p)
    assert np.allclose(C[0], np.eye(2) * (q @ exact @ q), rtol=1e-6, atol=1e-12)


def test_distortion_correction_has_the_right_sign():
    """2012: the correction was added instead of subtracted, doubling the error."""
    rng = np.random.default_rng(4)
    f = lambda x: 0.5 * np.c_[np.sin(x[:, 1] / 200), np.cos(x[:, 0] / 200)]
    xy, q = rng.uniform(-500, 500, (60, 2)), rng.uniform(-400, 400, (100, 2))
    m, _ = Tie(xy, f(xy), 1e-6, Hyper(amp=(0.5, 0.5), scale=(400, 400), jitter=(1e-4, 1e-4), family="se")).predict(q)
    assert np.sqrt(np.mean((m - f(q)) ** 2)) < 0.02 * np.sqrt(np.mean(f(q) ** 2))


def test_rotation_scale_and_parity_are_recovered():
    """2012: the fitted map and the Gaussian process's mean rotated in opposite directions."""
    rng = np.random.default_rng(5)
    c, s = np.cos(0.4), np.sin(0.4)
    J0 = 0.396 * np.array([[c, -s], [s, c]]) @ np.diag([1, -1])
    x, y = rng.uniform(0, 2000, (2, 30))
    ra, dec = geometry.deproject(np.c_[x, y] @ J0.T + [3.0, -7.0], 150.0, 2.0)
    ref = dict(ra=ra, dec=dec, parallax=np.zeros(30), pmra=np.zeros(30), pmdec=np.zeros(30), **{k + "_error": np.full(30, 1e-3) for k in ("ra", "dec", "parallax", "pmra", "pmdec")})
    T = tie_catalogs(x, y, 0.01, 0.01, ref, geometry.MJD_J2016, QUIET, ra0=150.0, dec0=2.0)
    r, d, _ = T.to_sky([512.0], [1800.0])
    r0, d0 = geometry.deproject(np.array([[512.0, 1800.0]]) @ J0.T + [3.0, -7.0], 150.0, 2.0)
    assert np.allclose(T.J, J0, atol=1e-6) and abs(r[0] - r0[0]) < 1e-8 and abs(d[0] - d0[0]) < 1e-8


@pytest.mark.parametrize("ra0, dec0", [(0.0, -1.0), (180.0, 30.0), (37.0, 89.99)])
def test_a_field_may_lie_anywhere_on_the_sky(ra0, dec0):
    """Across right ascension 0 the mean of the right ascensions points to the far side of the sky, and at a pole it means nothing."""
    rng = np.random.default_rng(8)
    x, y = rng.uniform(-500, 500, (2, 30))
    sky = lambda x, y: geometry.deproject(np.c_[0.4 * x, 0.4 * y], ra0, dec0)
    ra, dec = sky(x, y)
    ref = dict(ra=ra, dec=dec, parallax=np.zeros(30), pmra=np.zeros(30), pmdec=np.zeros(30), **{k + "_error": np.full(30, 1e-3) for k in ("ra", "dec", "parallax", "pmra", "pmdec")})
    T = tie_catalogs(x, y, 0.001, 0.001, ref, geometry.MJD_J2016, QUIET)
    r, d, _ = T.to_sky([100.0, -400.0], [-200.0, 350.0])
    r0, d0 = sky(np.array([100.0, -400.0]), np.array([-200.0, 350.0]))
    assert np.allclose(geometry.project(r, d, r0, d0), 0, atol=2e-3)
    a, b = geometry.middle(ra, dec)
    assert np.hypot(*geometry.project(a, b, ra0, dec0)) < 60


def test_centroid_errors_scale_as_the_square():
    """2012: variances were multiplied by the scale (code) or its square root (paper), not its square."""
    rng = np.random.default_rng(6)
    x, y = rng.uniform(0, 1000, (2, 200))
    ra, dec = geometry.deproject(np.c_[0.4 * x, 0.2 * y], 10.0, 0.0)
    ref = dict(ra=ra, dec=dec, parallax=np.zeros(200), pmra=np.zeros(200), pmdec=np.zeros(200), **{k + "_error": np.full(200, 1e-6) for k in ("ra", "dec", "parallax", "pmra", "pmdec")})
    T = tie_catalogs(x, y, 0.001, 0.001, ref, geometry.MJD_J2016, QUIET, ra0=10.0, dec0=0.0)
    _, _, C = T.to_sky([500.0], [500.0], 0.1, 0.1)
    assert np.allclose(np.sqrt(np.diag(C[0])), [0.04, 0.02], rtol=1e-2)


def test_a_prior_attracts():
    """2012: the prior entered with the wrong sign and repelled the fit."""
    xy, S = np.random.default_rng(7).uniform(-300, 300, (5, 2)), 0.03**2
    u = np.full((5, 2), 0.05)
    free = Tie(xy, u, S, QUIET, center=(0, 0)).predict(np.zeros((1, 2)))[0]
    tight = Tie(xy, u, S, replace(QUIET, plate_sd=(0.01, 0.01)), center=(0, 0)).predict(np.zeros((1, 2)))[0]
    assert np.all(np.abs(tight) < 0.6 * np.abs(free))


def test_shift_and_scale_are_anticorrelated_off_centre():
    """2012: the covariances between plate terms came back with scrambled signs."""
    xy = np.random.default_rng(8).uniform(0, 100, (80, 2))
    T = Tie(xy, np.zeros((80, 2)), 0.1**2, replace(QUIET, plate_scale=1.0), center=(0, 0))
    s = T.states[0]
    M = np.linalg.inv(s.R @ s.R.T)[::2, ::2]
    X = np.c_[np.ones(80), xy]
    exact = np.linalg.inv(X.T @ X) * 0.1**2
    assert np.allclose(M, exact, rtol=1e-6) and M[0, 1] < 0


def test_freezing_the_plate_terms_is_overconfident_with_few_stars():
    """Why the plate terms are marginalised: dropping their uncertainty understates the error."""
    z0, z1 = [], []
    for seed in range(300):
        xy, u, S, truth, _ = simulate.exposure(6, H.flat(), np.random.default_rng(seed))
        T = Tie(xy[1:], u[1:], S[1:], H.flat())
        m, C = T.predict(xy[:1])
        s = T.states[0]
        K = kernels.cov(xy[:1], xy[1:], H)
        A = np.linalg.solve(s.L, K.T)
        z1.append(metrics.whiten(truth[:1] - m, C))
        z0.append(metrics.whiten(truth[:1] - m, (kernels.variance(H) - A.T @ A)[None]))
    assert 0.9 < metrics.error_ratio(np.concatenate(z1)) < 1.1 < 1.3 < metrics.error_ratio(np.concatenate(z0))


# --- outliers and limits --------------------------------------------------------------------------------------------------


def test_an_outlier_is_found_and_ignored():
    h = replace(H.flat(), p_out=0.02, sig_out=0.5, amp_spread=0.3)
    xy, u, S = stars(20, seed=9)
    p = np.array([[0.0, 0.0]])
    clean, C = Tie(np.delete(xy, 3, 0), np.delete(u, 3, 0), np.delete(S, 3, 0), h).predict(p)
    u[3] += [0.8, -0.6]
    T = Tie(xy, u, S, h)
    m, _ = T.predict(p)
    assert T.p_bad[3] > 0.99 and np.delete(T.p_bad, 3).max() < 0.5
    assert np.all(np.abs(m - clean) < 0.2 * np.sqrt(np.diag(C[0])))


def test_too_few_stars():
    xy, u, S = stars(12)
    with pytest.raises(ValueError, match="cannot constrain"):
        Tie(xy[:2], u[:2], S[:2], H.flat())
    m, C = Tie(xy[:1], u[:1], S[:1], H).predict(xy[1:2])  # one star is enough with a learned prior
    assert np.isfinite(m).all() and np.linalg.eigvalsh(C[0]).min() > 0


def test_a_finite_plate_prior_needs_the_nominal_map():
    with pytest.raises(ValueError, match="nominal map"):
        tie_catalogs(np.arange(4.0), np.arange(4.0) ** 2, 0.1, 0.1, dict(ra=np.zeros(4), dec=np.zeros(4), parallax=np.zeros(4), pmra=np.zeros(4), pmdec=np.zeros(4), **{k + "_error": np.ones(4) for k in ("ra", "dec", "parallax", "pmra", "pmdec")}), 57000.0, H)


def test_many_stars_with_outliers_is_fast_and_right():
    import time

    h = replace(H.flat(), p_out=0.03, sig_out=0.5, amp_spread=0.3)
    xy, u, S, truth, bad = simulate.exposure(600, h, np.random.default_rng(11))
    t0 = time.time()
    T = Tie(xy, u, S, h)
    assert time.time() - t0 < 10
    clear = bad & (np.abs(u - truth).max(1) > 0.25)
    assert T.p_bad[clear].min() > 0.9 and np.mean(T.p_bad[~bad] > 0.5) < 0.01
    r, _, C = T.leave_one_out(approximate=True)
    assert abs(metrics.error_ratio(metrics.whiten(r[~bad], C[~bad])) - 1) < 0.1


def test_covariates_remove_refraction_without_overconfidence():
    """A colour term that changes from exposure to exposure: ignored it biases the tie, marginalised it does not."""
    z, z0 = [], []
    for k in range(200):
        rng = np.random.default_rng([8, k])
        xy, u, S, truth, _ = simulate.exposure(25, H, rng)
        c = rng.normal(size=(25, 1))
        slope = rng.normal(size=2) * 0.05
        u, truth = u + c * slope, truth + c * slope
        for out, e in ((z, c), (z0, None)):
            T = Tie(xy[5:], u[5:], S[5:], H, center=(0, 0), extra=None if e is None else e[5:])
            m, C = T.predict(xy[:5], extra=None if e is None else e[:5])
            out.append(metrics.whiten(truth[:5] - m, C))
    assert abs(metrics.error_ratio(np.concatenate(z)) - 1) < 0.1 and metrics.error_ratio(np.concatenate(z0)) > 1.5
    with pytest.raises(ValueError, match="covariates per star"):
        T = Tie(xy, u, S, H, center=(0, 0), extra=c)
        T.predict(xy)


def test_reproduces_eichhorn_and_williams_1963():
    """For an affine plate solution with n evenly spread stars, the plate terms add 3/n of one star's variance on average, 7/n in the corners."""
    m = 30
    g = (np.arange(m) + 0.5) / m * 2 - 1
    xy = 300 * np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    T = Tie(xy, np.zeros_like(xy), 1e-4, QUIET)
    v = T.predict(xy)[1][:, 0, 0] / 1e-4 * m**2
    corner = T.predict([[300.0, 300.0]])[1][0, 0, 0] / 1e-4 * m**2
    assert np.isclose(v.mean(), 3, rtol=1e-3) and np.isclose(corner, 7, rtol=5e-3)


def test_full_prior_covariance_of_the_linear_terms():
    """Equal and uncorrelated terms give the same tie as plate_sd, and any covariance the same as adding it to the kernel by brute force."""
    from dataclasses import replace

    from pybast import Hyper, Tie, kernels

    rng = np.random.default_rng(3)
    h = Hyper(amp=(0.02, 0.015), scale=(200.0, 300.0), jitter=(0.004, 0.004), plate_sd=(0.3, 0.04))
    p, q, S = rng.uniform(-300, 300, (7, 2)), rng.uniform(-300, 300, (4, 2)), np.full(7, 0.005**2)
    u = rng.normal(0, 0.05, (7, 2))
    a = Tie(p, u, S, h, center=(0, 0))
    b = Tie(p, u, S, replace(h, plate_cov=tuple(map(tuple, np.eye(4) * 0.04**2))), center=(0, 0))
    assert np.isclose(a.logz, b.logz) and all(np.allclose(x, y) for x, y in zip(a.predict(q), b.predict(q), strict=True))
    A = rng.normal(size=(4, 4))
    C = (A @ A.T + np.eye(4)) * 0.02**2
    t = Tie(p, u, S, replace(h, plate_cov=tuple(map(tuple, C))), center=(0, 0))
    B = np.zeros((6, 6))
    B[:2, :2], B[2:, 2:] = np.eye(2) * 0.3**2, C
    H = lambda x: np.kron(np.c_[np.ones(len(x)), x / h.plate_scale], np.eye(2))
    K = lambda x, y: kernels.cov(x, y, h) + H(x) @ B @ H(y).T
    V = K(p, p) + np.eye(14) * (0.005**2 + 0.004**2)
    mu = (K(q, p) @ np.linalg.solve(V, u.ravel())).reshape(4, 2)
    cov = K(q, q) - K(q, p) @ np.linalg.solve(V, K(p, q))
    m, F = t.predict(q)
    assert np.allclose(m, mu) and np.allclose(F, np.stack([cov[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] for i in range(4)]))
    assert np.isclose(t.logz, -0.5 * u.ravel() @ np.linalg.solve(V, u.ravel()) - 0.5 * np.linalg.slogdet(V)[1] - 7 * np.log(2 * np.pi))


def test_simulated_exposures_have_the_covariance_of_the_linear_terms():
    """Otherwise a tie with that prior is tested on images from another camera."""
    A = np.array([[40.0, 0, 0, 0], [0, 60, 0, 0], [0, -50, 15, 0], [35, 0, 0, 10]]) * 1e-3  # mostly a rotation, and a change of scale
    C, h = A @ A.T, Hyper(amp=(1e-9, 1e-9), jitter=(1e-9, 1e-9), plate_sd=(0.1, 0.05))
    full, rng, seen = replace(h, plate_cov=tuple(map(tuple, C))), np.random.default_rng(2), []
    for _ in range(3000):
        xy, _, _, truth, _ = simulate.exposure(6, full, rng)
        seen.append(np.linalg.lstsq(np.c_[np.ones(6), xy / h.plate_scale], truth, rcond=None)[0][1:].ravel())
    s = np.sqrt(np.diag(C))
    assert np.allclose(np.cov(np.array(seen).T) / np.outer(s, s), C / np.outer(s, s), atol=0.08)
    a, b = (simulate.exposure(6, k, np.random.default_rng(4))[3] for k in (h, replace(h, plate_cov=tuple(map(tuple, 0.05**2 * np.eye(4))))))
    assert np.allclose(a, b)  # the same as plate_sd when the terms are equal and independent


def test_a_covariance_of_linear_terms_needs_linear_terms():
    """In a tie by a shift alone it is ignored, also when there are covariates, and without a nominal map it is refused."""
    from dataclasses import replace

    from pybast import tie_catalogs

    rng, C = np.random.default_rng(6), tuple(map(tuple, np.eye(4) * 1e-8))
    h = Hyper(amp=(0.02, 0.02), jitter=(0.004, 0.004), plate_sd=(0.3,), extra_sd=0.1)
    p, u, Z = rng.uniform(-300, 300, (6, 2)), rng.normal(0, 0.05, (6, 2)), rng.normal(size=(6, 2))
    a, b = (Tie(p, u, 1e-5, k, center=(0, 0), extra=Z) for k in (h, replace(h, plate_cov=C)))
    assert np.isclose(a.logz, b.logz) and np.allclose(a.predict(p, extra=Z)[0], b.predict(p, extra=Z)[0])
    ref = {k: np.zeros(4) for k in ("ra", "dec", "parallax", "pmra", "pmdec")} | {f"{k}_error": np.ones(4) for k in ("ra", "dec", "parallax", "pmra", "pmdec")}
    with pytest.raises(ValueError, match="nominal map"):
        tie_catalogs(np.arange(4.0), np.arange(4.0) ** 2, 0.1, 0.1, ref, 57000.0, Hyper(plate_cov=C))
