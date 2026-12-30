import numpy as np
import pytest

from pybast import Hyper, geometry, kernels, metrics
from pybast.joint import DIFFUSE, Exposure, Joint, normal_equations
from pybast.population import Population, fit_population, object_priors

T0 = geometry.MJD_J2017_5
TRUE = Population(np.array([[0.6, 6.0, -5.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]), np.diag([0.4, 7.0, 6.0]) ** 2, np.array([-0.12, 0.45]), 5.0)


def _field(seed, n=70, known=4, dates=(56400.0, 58200.0)):
    """Two images of a small field, five years apart. The first ``known`` stars have a catalog motion."""
    rng = np.random.default_rng(seed)
    mag, color, pos = np.r_[rng.uniform(17, 20, known), rng.uniform(19, 23.5, n - known)], rng.uniform(0.3, 3.0, n), rng.uniform(-300, 300, (n, 2))
    ra, dec = geometry.deproject(pos, 8.0, -43.0)
    h = Hyper(amp=(0.006, 0.006), scale=(300.0, 300.0), jitter=(0.003, 0.003))
    phi, ex = np.c_[np.zeros((n, 2)), TRUE.draw(mag, color, rng)], []
    sd = 0.004 * np.hypot(1, 10 ** (0.4 * (mag - 21.5)))
    root = np.linalg.cholesky(kernels.cov(pos, pos, h) + 1e-14 * np.eye(2 * n))
    for t in dates:
        A = geometry.motion_design(ra, dec, np.full(n, t), T0)
        y = np.einsum("nij,nj->ni", A, phi) / 1e3 - (root @ rng.normal(size=2 * n)).reshape(n, 2) - np.c_[np.ones(n), pos / 300] @ rng.normal(0, 0.03, (3, 2))
        ex.append(Exposure(np.arange(n), pos, y + rng.normal(size=(n, 2)) * np.hypot(sd, 0.003)[:, None], sd**2, t, h))
    drawn = np.arange(n) >= known
    mean, cov = np.where(drawn[:, None], 0.0, phi), np.where(drawn[:, None, None], np.diag(np.square([300.0, 300.0, 5.0, 30.0, 30.0])), 0.05**2 * np.eye(5))
    measured = phi[:known, 2:], cov[:known, 2:, 2:], mag[:known], color[:known]
    return normal_equations(ra, dec, ex, T0), mean, cov, drawn, mag, color, measured, phi


def test_the_population_is_learned_and_all_errors_are_honest():
    z, zp, better = [], [], []
    for seed in range(16):
        eq, mean, cov, drawn, mag, color, measured, phi = _field(seed)
        f = fit_population(eq, mean, cov, drawn, mag, color, measured, steps=300, burn=200, seed=seed)
        z.append(metrics.whiten((f.par - phi)[drawn][:, 2:], f.cov[drawn][:, 2:, 2:]))
        sd = np.sqrt(f.samples["cov"][:, [1, 2], [1, 2]])
        zp.append(np.r_[(f.samples["mean"][:, 0, 1:].mean(0) - TRUE.mean[0, 1:]) / f.samples["mean"][:, 0, 1:].std(0), (sd.mean(0) - [7, 6]) / sd.std(0), (f.samples["slope"].mean(0) - TRUE.slope) / f.samples["slope"].std(0)])
        wide = Joint.from_equations(eq, mean, cov)
        better.append([np.square((p - phi)[drawn][:, 3:]).mean() for p in (f.par, wide.par)])
    assert 0.9 < metrics.error_ratio(np.concatenate(z)) < 1.12
    assert 0.7 < np.sqrt(np.mean(np.square(zp))) < 1.35
    a, b = np.sqrt(np.mean(better, 0))
    assert a < 0.8 * b


def test_a_wide_prior_drags_the_frame_and_the_population_does_not():
    """Stars that all drift alike, with one Gaia star to tell. Where does a target at rest seem to go?"""
    eq, mean, cov, drawn, mag, color, measured, phi = _field(3, known=1)
    f, wide = fit_population(eq, mean, cov, drawn, mag, color, measured, steps=300, burn=200), Joint.from_equations(eq, mean, cov)
    drift = lambda par, C: ((par - phi)[drawn][:, 3:].mean(0), np.sqrt(C[drawn][:, [3, 4], [3, 4]].mean(0)))
    (a, _), (b, _) = drift(f.par, f.cov), drift(wide.par, wide.covariance())
    assert np.hypot(*a) < 2.5 and np.hypot(*b) > 1.5 * np.hypot(*a)


def test_moments_and_draws_agree():
    rng = np.random.default_rng(0)
    m, C = TRUE.moments(22.0, 1.0)
    x = TRUE.draw(np.full(200000, 22.0), 1.0, rng)
    assert np.allclose(x.mean(0), m[0], atol=0.05) and np.allclose(np.cov(x.T), C[0] * 5 / 3, rtol=0.1, atol=0.3)
    assert np.isclose(TRUE.scale(22.0, 1.0)[0], np.exp(-0.24 - 0.45))


def test_the_same_equations_with_another_prior():
    rng = np.random.default_rng(1)
    n, h = 12, Hyper(amp=(0.01, 0.01), scale=(200.0, 200.0), jitter=(0.003, 0.003))
    pos = rng.uniform(-200, 200, (n, 2))
    ra, dec = geometry.deproject(pos, 8.0, -43.0)
    ex = [Exposure(np.arange(n), pos, rng.normal(0, 0.02, (n, 2)), 0.005**2, t, h, group=i) for i, t in enumerate((56000.0, 57000.0, 58000.0))]
    cov = np.tile(np.diag(np.square(DIFFUSE)), (n, 1, 1))
    eq = normal_equations(ra, dec, ex, T0, group_sd=2.0)
    before = eq.info.copy()
    for c in (cov, 0.01 * cov):
        a, b = Joint(ra, dec, ex, np.ones((n, 5)), c, T0, group_sd=2.0), Joint.from_equations(eq, np.ones((n, 5)), c)
        assert np.allclose(a.par, b.par) and np.allclose(a.covariance(), b.covariance())
    assert (eq.info == before).all()
    small = eq.reduced()  # the offsets in each group are integrated out
    a, b = Joint.from_equations(eq, np.ones((n, 5)), cov), Joint.from_equations(small, np.ones((n, 5)), cov)
    assert small.info.shape == (5 * n, 5 * n) and np.allclose(a.par, b.par) and np.allclose(a.covariance(), b.covariance())
    assert small.reduced() is small


def test_terms_that_all_exposures_share_are_learned_from_all_stars():
    """A shift with brightness that follows the hour angle, which follows the season: without it, parallaxes are wrong."""
    rng = np.random.default_rng(2)
    n, h, c = 40, Hyper(amp=(1e-9, 1e-9), jitter=(0.003, 0.003)), np.array([4.0, -2.0])
    pos, m = rng.uniform(-300, 300, (n, 2)), rng.uniform(-1, 1, n)
    ra, dec = geometry.deproject(pos, 8.0, -43.0)
    phi = rng.normal(size=(n, 5)) * [30, 30, 1, 8, 8]
    ex, bare = [], []
    for _ in range(300):
        day = rng.uniform(0, 160)
        t, tilt = 56900.0 + 365.25 * rng.integers(0, 5) + day, (day - 80) / 80 + rng.normal(0, 0.4)
        A, T = geometry.motion_design(ra, dec, np.full(n, t), T0), np.zeros((n, 2, 2))
        T[:, 0] = tilt * np.c_[m, m**2]
        y = (np.einsum("nij,nj->ni", A, phi) + T @ c) / 1e3 + np.c_[np.ones(n), pos / 300] @ rng.normal(0, 0.03, (3, 2)) + rng.normal(0, 0.006, (n, 2))
        ex.append(Exposure(np.arange(n), pos, y, 0.005**2, t, h, common=T)), bare.append(Exposure(np.arange(n), pos, y, 0.005**2, t, h))
    known = np.arange(n) < 12
    mean, cov = np.where(known[:, None], phi, 0.0), np.where(known[:, None, None], 0.05**2 * np.eye(5), np.diag(np.square([300.0, 300.0, 5.0, 30.0, 30.0])))
    eq = normal_equations(ra, dec, ex, T0)
    v, V = eq.common_terms(mean, cov)
    assert (np.abs(v - c) < 4 * np.sqrt(np.diag(V))).all() and np.sqrt(np.diag(V)).max() < 0.5
    # what an exposure leaves over, once its stars have moved and the common terms are taken out
    J, e = Joint(ra, dec, ex, mean, cov, T0), ex[7]
    left = e.y - (np.einsum("nij,nj->ni", geometry.motion_design(ra, dec, np.full(n, e.mjd), T0), J.par) + e.common @ v) / 1e3
    assert np.allclose(J.common, v) and np.allclose(J.residuals(7), left, atol=1e-9)
    r = np.concatenate([(lambda x: x - np.c_[np.ones(n), pos] @ np.linalg.lstsq(np.c_[np.ones(n), pos], x, rcond=None)[0])(J.residuals(k)) for k in range(300)])
    assert np.isclose(r.std(), 0.006 * np.sqrt(1 - 3 / n), rtol=0.05)  # noise and nothing else
    with pytest.raises(ValueError, match="exposures"):
        Joint.from_equations(eq, mean, cov).residuals(7)
    # the population learns from the same equations, with the common terms integrated out and not set to zero
    drawn, mag, color = ~known, rng.uniform(18, 23, n), rng.uniform(0.3, 3.0, n)
    a, b = (fit_population(q, mean, cov, drawn, mag, color, steps=60, burn=60) for q in (eq, eq.reduced()))
    assert np.allclose(a.par, b.par) and np.allclose(a.cov, b.cov)
    z = [np.sqrt(np.mean((J.par - phi)[~known][:, 2] ** 2 / J.covariance()[~known][:, 2, 2])) for J in (Joint(ra, dec, ex, mean, cov, T0), Joint.from_equations(normal_equations(ra, dec, bare, T0), mean, cov))]
    assert 0.7 < z[0] < 1.35 and z[1] > 2


def test_every_object_gets_its_prior_or_a_reason_not_to_be_used():
    nan = np.nan
    ref = {c: np.array(v, float) for c, v in dict(
        ra=[8] * 6, dec=[-43] * 6, ra_error=[0.1, 0.1, 0.2, 0.1, 0.3, nan], dec_error=[0.1, 0.1, 0.2, 0.1, 0.3, nan], parallax=[2, 2, 0.1, 1, nan, nan], parallax_error=[0.1, 0.1, 0.2, 0.1, nan, nan],
        pmra=[10, 10, 0.1, 5, nan, nan], pmra_error=[0.1, 0.1, 0.2, 0.1, nan, nan], pmdec=[-5, -5, 0.1, 5, nan, nan], pmdec_error=[0.1, 0.1, 0.2, 0.1, nan, nan], ruwe=[1.0, 2.0, 1.0, 1.0, nan, nan],
        classprob_dsc_combmod_quasar=[0, 0, 1, 0, 0, nan], classprob_dsc_combmod_galaxy=[0, 0, 0, 1, 0, nan]).items()}
    used, drawn, mean, cov = object_priors(ref)  # a star, a binary, a quasar, a galaxy, a star without a motion, an object unknown to Gaia
    assert used.tolist() == [True, False, True, False, True, True] and drawn.tolist() == [False, False, False, False, True, True]
    assert mean[0].tolist() == [0, 0, 2, 10, -5] and (mean[2] == 0).all()
    assert np.sqrt(cov[2, 3, 3]) == pytest.approx(0.05) and np.sqrt(cov[4, 0, 0]) == pytest.approx(0.3) and np.sqrt(cov[5, 0, 0]) == pytest.approx(300)
