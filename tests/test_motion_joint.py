import numpy as np
import pytest

from pybast import Hyper, geometry, kernels, metrics
from pybast.joint import DIFFUSE, Exposure, Joint
from pybast.motion import fit_motion
from pybast.tie import _basis

RA0, DEC0 = 52.0, -28.0


def test_fit_motion_recovers_and_is_honest():
    mjd = np.linspace(51000, 54500, 30)
    A = geometry.motion_design(RA0, DEC0, mjd)
    z = []
    for k in range(200):
        rng = np.random.default_rng(k)
        par = rng.normal(size=5) * [100, 100, 20, 150, 150]
        C = np.tile(np.diag([0.03**2, 0.02**2]), (30, 1, 1))
        xy = (A @ par) / 1e3 + rng.normal(size=(30, 2)) * [0.03, 0.02]
        m = fit_motion(xy, C, mjd, RA0, DEC0)
        z.append(np.linalg.solve(np.linalg.cholesky(m.cov), m.par - par))
    assert abs(np.sqrt(np.mean(np.square(z))) - 1) < 0.08


def _patch(rng, n_star=25, n_exp=8, n_ref=12):
    h = Hyper(amp=(0.015, 0.015), scale=(200.0, 200.0), jitter=(0.003, 0.003))
    pos = rng.uniform(-300, 300, (n_star, 2))
    ra, dec = geometry.deproject(pos, RA0, DEC0)
    prior_sd = np.where(np.arange(n_star)[:, None] < n_ref, [0.2, 0.2, 0.2, 0.3, 0.3], DIFFUSE)
    true = rng.normal(size=(n_star, 5)) * np.minimum(prior_sd, [50, 50, 2, 10, 10])
    ex = []
    for t in np.linspace(56500, 58500, n_exp):
        k = np.sort(rng.choice(n_star, n_star - 5, replace=False))
        p = pos[k]
        s = 0.004 + 0.01 * rng.random(len(k))
        K = kernels.cov(p, p, h)
        g = (np.linalg.cholesky(K + 1e-14 * np.eye(len(K))) @ rng.normal(size=2 * len(k))).reshape(-1, 2)
        B, _ = _basis(p, p.mean(0), h)
        A = geometry.motion_design(ra[k], dec[k], np.full(len(k), t))
        y = np.einsum("nij,nj->ni", A, true[k]) / 1e3 - g - B @ rng.normal(0, 0.05, (3, 2)) + rng.normal(size=(len(k), 2)) * np.hypot(s, 0.003)[:, None]
        ex.append(Exposure(k, p, y, s**2, t, h))
    return h, ra, dec, prior_sd, true, ex


def test_joint_equals_brute_force():
    rng = np.random.default_rng(0)
    h, ra, dec, sd, true, ex = _patch(rng, 14, 3, 8)
    cov = np.einsum("si,ij->sij", sd**2, np.eye(5))
    J = Joint(ra, dec, ex, np.zeros((14, 5)), cov)
    # brute force: one big least squares with plate terms and distortion values as explicit unknowns' covariance
    W, r = np.diag(1 / (sd**2).ravel()), np.zeros(70)
    for e in ex:
        n = len(e.star)
        A = np.zeros((2 * n, 70))
        D = geometry.motion_design(ra[e.star], dec[e.star], np.full(n, e.mjd))
        for i, s in enumerate(e.star):
            A[2 * i:2 * i + 2, 5 * s:5 * s + 5] = D[i]
        B, _ = _basis(e.p, e.p.mean(0), h)
        G = np.kron(B, np.eye(2))
        V = (kernels.cov(e.p, e.p, h) + np.diag(np.repeat(e.S + 0.003**2, 2)) + 1e4 * G @ G.T) * 1e6  # a 100 arcsec plate prior stands in for none
        Vi = np.linalg.inv(V)
        W += A.T @ Vi @ A
        r += A.T @ Vi @ (e.y.ravel() * 1e3)
    par = np.linalg.solve(W, r)
    sig = np.sqrt(np.diag(np.linalg.inv(W)))
    assert np.max(np.abs(J.par.ravel() - par) / sig) < 0.01
    C = np.linalg.inv(W)
    assert np.allclose(J.covariance()[13], C[65:, 65:], rtol=2e-3, atol=2e-2)


def test_joint_errors_are_honest_for_stars_without_a_prior():
    z = []
    for k in range(40):
        _, ra, dec, sd, true, ex = _patch(np.random.default_rng(k))
        J = Joint(ra, dec, ex, np.zeros((25, 5)), np.einsum("si,ij->sij", sd**2, np.eye(5)))
        C = J.covariance()
        for s in range(12, 25):
            z.append(np.linalg.solve(np.linalg.cholesky(C[s]), J.par[s] - true[s])[3:])
    assert abs(metrics.error_ratio(np.array(z)) - 1) < 0.12


def test_a_star_listed_twice_is_an_error():
    _, ra, dec, sd, _, ex = _patch(np.random.default_rng(1))
    ex[0].star[1] = ex[0].star[0]
    with pytest.raises(ValueError, match="more than once"):
        Joint(ra, dec, ex, np.zeros((25, 5)), np.einsum("si,ij->sij", sd**2, np.eye(5)))


def test_a_system_of_the_size_that_breaks_scipys_cho_factor():
    _, ra, dec, sd, true, ex = _patch(np.random.default_rng(2), n_star=440, n_exp=6, n_ref=200)
    J = Joint(ra, dec, ex, np.zeros((440, 5)), np.einsum("si,ij->sij", sd**2, np.eye(5)))
    z = (J.par - true)[200:, 3:] / np.sqrt(J.covariance()[200:][:, [3, 4], [3, 4]])
    assert 0.7 < metrics.error_ratio(z) < 1.3  # one realisation, and the stars' errors are correlated


def test_seasonal_offsets_are_accounted_for():
    """Errors that do not average down within a season: ignored they make motions overconfident, modelled they do not."""
    good, naive, single = [], [], []
    for k in range(25):
        rng = np.random.default_rng([4, k])
        _, ra, dec, sd, true, ex = _patch(rng, n_exp=16)
        off = rng.normal(size=(25, 4, 2)) * 0.006
        for i, e in enumerate(ex):
            e.group = i // 4
            e.y = e.y + off[e.star, e.group]
        P = np.einsum("si,ij->sij", sd**2, np.eye(5))
        for out, g in ((good, 6.0), (naive, 0.0)):
            J = Joint(ra, dec, ex, np.zeros((25, 5)), P, group_sd=g)
            C = J.covariance()
            out += [np.linalg.solve(np.linalg.cholesky(C[s][3:, 3:]), (J.par[s] - true[s])[3:]) for s in range(12, 25)]
    assert abs(metrics.error_ratio(np.array(good)) - 1) < 0.12 < 0.3 < metrics.error_ratio(np.array(naive)) - 1
    mjd, g = np.linspace(56500, 58500, 40), np.arange(40) // 10
    A = geometry.motion_design(RA0, DEC0, mjd)
    for k in range(300):
        rng = np.random.default_rng([5, k])
        par = rng.normal(size=5) * [20, 20, 1, 5, 5]
        xy = (A @ par + rng.normal(size=(4, 2))[g] * 6) / 1e3 + rng.normal(size=(40, 2)) * 0.005
        m = fit_motion(xy, np.tile(np.eye(2) * 0.005**2, (40, 1, 1)), mjd, RA0, DEC0, prior=(np.zeros(5), np.diag(np.square(DIFFUSE))), groups=g, group_sd=6.0)
        single.append(np.linalg.solve(np.linalg.cholesky(m.cov), m.par - par)[3:])
    assert abs(metrics.error_ratio(np.array(single)) - 1) < 0.08


def test_joint_marginalises_covariates():
    """Adding a colour term to every exposure must not change the solution once each exposure has its own term for it."""
    rng = np.random.default_rng(6)
    _, ra, dec, sd, true, ex = _patch(rng, n_exp=6)
    P = np.einsum("si,ij->sij", sd**2, np.eye(5))
    color = rng.normal(size=25)
    for e in ex:
        e.extra = color[e.star][:, None]
    a = Joint(ra, dec, ex, np.zeros((25, 5)), P).par
    for e in ex:
        e.y = e.y + np.outer(color[e.star], rng.normal(size=2) * 0.5)
    b = Joint(ra, dec, ex, np.zeros((25, 5)), P).par
    assert np.allclose(a, b, atol=1e-3 * np.abs(a).max())


def test_group_offsets_are_returned_and_calibrated():
    """An offset shared by all of a survey's epochs is recovered when another solution (Gaia) pins the star, and it widens the motion's error."""
    rng = np.random.default_rng(5)
    t = np.sort(rng.uniform(51000, 54500, 40))
    P, sd, C = np.diag([0.1, 0.1, 0.1, 0.3, 0.3]) ** 2, 2.0, np.tile(np.eye(2) * 0.01**2, (40, 1, 1))
    A = geometry.motion_design(340.0, 0.1, t, geometry.MJD_J2016)
    z, zo = [], []
    for _ in range(400):
        par, b = rng.normal(size=5) * np.sqrt(np.diag(P)), rng.normal(size=2) * sd
        y = (A @ par + b) / 1e3 + rng.normal(size=(40, 2)) * 0.01
        m = fit_motion(y, C, t, 340.0, 0.1, prior=(np.zeros(5), P), groups=np.zeros(40), group_sd=sd)
        z.append((m.par - par)[3:] / m.err[3:]), zo.append((m.offsets[0] - b) / np.sqrt(np.diag(m.offsets_cov)))
    assert abs(np.sqrt(np.mean(np.square(z))) - 1) < 0.1 and abs(np.sqrt(np.mean(np.square(zo))) - 1) < 0.1
    assert m.err[3] > 1.02 * fit_motion(y, C, t, 340.0, 0.1, prior=(np.zeros(5), P)).err[3]


def test_joint_takes_one_group_offset_per_star():
    rng = np.random.default_rng(8)
    s, h = 25, Hyper(amp=(0.004, 0.004), scale=(200.0, 200.0), jitter=(0.003, 0.003))
    xy = rng.uniform(-300, 300, (s, 2))
    ra, dec = RA0 + xy[:, 0] / 3600, DEC0 + xy[:, 1] / 3600
    mean, cov = np.zeros((s, 5)), np.tile(np.diag([10.0, 10.0, 0.3, 10.0, 10.0]) ** 2, (s, 1, 1))
    ex = [Exposure(np.arange(s), xy, rng.normal(size=(s, 2)) * 0.005, np.tile(np.eye(2) * 0.004**2, (s, 1, 1)), 57000.0 + 100 * i, h, group=i // 3) for i in range(9)]
    sd = np.full(s, 2.0)
    one, same = Joint(ra, dec, ex, mean, cov, group_sd=2.0), Joint(ra, dec, ex, mean, cov, group_sd=sd.copy())
    assert np.allclose(one.par, same.par) and np.allclose(one.covariance(), same.covariance())
    sd[4] = 40.0
    e0, e1 = (np.sqrt(np.einsum("sii->si", J.covariance())) for J in (one, Joint(ra, dec, ex, mean, cov, group_sd=sd)))
    assert e1[4, 3] > 1.1 * e0[4, 3] and np.all(np.abs(np.delete(e1 / e0, 4, 0) - 1) < 0.1)


def test_results_come_in_order_and_few_at_a_time():
    """A stack has more exposures than fit in memory at once."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from pybast.joint import _in_turn

    lock, held, most = threading.Lock(), [0], [0]

    def work(i):
        with lock:
            held[0] += 1
            most[0] = max(most[0], held[0])
        return i

    out = []
    with ThreadPoolExecutor(3) as pool:
        for i in _in_turn(pool, work, ((k,) for k in range(40)), 5):
            with lock:
                held[0] -= 1
            out.append(i)
    assert out == list(range(40)) and most[0] <= 6
