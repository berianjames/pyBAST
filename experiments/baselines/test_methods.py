"""Checks of the rival methods. Run with: OMP_NUM_THREADS=1 python -m pytest experiments/baselines"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import methods as M  # noqa: E402

NAMES = list(M.METHODS)
# settings that exercise every term; lengths in arcsec, errors in arcsec
HYPER = dict(
    affine_quoted={},
    affine_scatter=dict(scatter=[0.010, 0.015]),
    fit_then_gp=dict(amp=[0.020, 0.030], ell=[[60.0, 200.0], [90.0, 300.0]], scatter=[0.008, 0.012]),
    treegp=dict(amp=[0.020, 0.030], invlam=[[1 / 300**2, 0.2 / (300 * 900), 1 / 900**2], [1 / 500**2, 0, 1 / 1500**2]], scatter=[0.008, 0.012],
                own_fit_stars=np.inf),  # keep the kernel given here, however many stars there are
    local_linear=dict(L=90.0),
)


def covariances(n, rng, low=0.002, high=0.030, correlated=True):
    """Random 2x2 measurement covariances with errors between low and high."""
    s = np.exp(rng.uniform(np.log(low), np.log(high), (n, 2)))
    r = rng.uniform(-0.7, 0.7, n) if correlated else np.zeros(n)
    S = np.empty((n, 2, 2))
    S[:, 0, 0], S[:, 1, 1], S[:, 0, 1] = s[:, 0] ** 2, s[:, 1] ** 2, r * s[:, 0] * s[:, 1]
    S[:, 1, 0] = S[:, 0, 1]
    return S


def draw(S, rng):
    return np.einsum("nij,nj->ni", np.linalg.cholesky(S), rng.normal(size=(len(S), 2)))


def exposure(n, rng, size=(400.0, 220.0), **kw):
    """A realistic star field: a random affine, smooth ripples, noise, and magnitudes that follow the errors."""
    xy = rng.uniform(0, 1, (n, 2)) * size
    S = covariances(n, rng, **kw)
    u = rng.normal(0, 0.1, 2) + xy @ rng.normal(0, 1e-4, (2, 2)) + 0.02 * np.sin(xy / 70 + rng.uniform(0, 6, 2)) + draw(S, rng)
    return dict(xy=xy, u=u, S=S, mag=16 + 2.5 * np.log10(np.sqrt(S[:, 0, 0]) / 0.002))


def whitened(e, C):
    return np.linalg.solve(np.linalg.cholesky(C), e[..., None])[..., 0]


# ----------------------------------------------------------------------------------------------- what every method must do


@pytest.mark.parametrize("n", [6, 40])
@pytest.mark.parametrize("name", NAMES)
def test_recovers_a_known_affine_from_noiseless_data(name, n):
    rng = np.random.default_rng(1)
    xy, q = rng.uniform(-200, 200, (n, 2)), rng.uniform(-250, 250, (9, 2))
    shift, A = np.array([0.31, -0.12]), np.array([[2e-4, -3e-4], [1e-4, 5e-4]])
    mean, cov = M.METHODS[name](dict(xy=xy, u=shift + xy @ A.T, S=covariances(n, rng)), q, HYPER[name])
    np.testing.assert_allclose(mean, shift + q @ A.T, atol=1e-10)
    assert cov.shape == (9, 2, 2)
    np.testing.assert_allclose(cov, cov.transpose(0, 2, 1), atol=1e-18)
    assert np.linalg.eigvalsh(cov).min() > -1e-15


@pytest.mark.parametrize("name", NAMES)
def test_an_affine_added_to_the_data_is_added_to_the_prediction(name):
    """With noise and ripples too: the prediction moves by exactly that affine, and its error does not change."""
    rng = np.random.default_rng(17)
    e, q, A = exposure(25, rng), rng.uniform(0, 200, (6, 2)), rng.normal(0, 5e-3, (2, 2))
    m, C = M.METHODS[name](e, q, HYPER[name])
    m2, C2 = M.METHODS[name](dict(e, u=e["u"] + e["xy"] @ A + 0.7), q, HYPER[name])
    np.testing.assert_allclose(m2 - m, q @ A + 0.7, atol=1e-10)
    np.testing.assert_allclose(C2, C, rtol=1e-6)


@pytest.mark.parametrize("name", NAMES)
def test_order_of_stars_and_origin_do_not_matter(name):
    rng = np.random.default_rng(2)
    e, q, h = exposure(25, rng), rng.uniform(0, 200, (6, 2)), dict(HYPER[name], query_S=covariances(6, rng), query_mag=rng.uniform(16, 19, 6))
    m, C = M.METHODS[name](e, q, h)
    p, far = rng.permutation(25), np.array([54321.0, -98765.0])
    for other in (M.METHODS[name]({k: v[p] for k, v in e.items()}, q, h), M.METHODS[name](dict(e, xy=e["xy"] + far), q + far, h)):
        np.testing.assert_allclose(other[0], m, atol=1e-9)
        np.testing.assert_allclose(other[1], C, atol=1e-11)


@pytest.mark.parametrize("name", NAMES)
def test_one_query_at_a_time_or_all_together(name):
    rng = np.random.default_rng(3)
    e, q, S, mag = exposure(22, rng), rng.uniform(0, 200, (5, 2)), covariances(5, rng), rng.uniform(16, 19, 5)
    m, C = M.predict_star(M.METHODS[name], e, q, S, HYPER[name], mag)
    for i in range(5):
        mi, Ci = M.predict_star(M.METHODS[name], e, q[i : i + 1], S[i : i + 1], HYPER[name], mag[i : i + 1])
        np.testing.assert_allclose(mi[0], m[i], atol=1e-12)
        np.testing.assert_allclose(Ci[0], C[i], atol=1e-15)


@pytest.mark.parametrize("name", NAMES)
def test_query_star_never_touches_its_own_prediction(name):
    """Its measured offset may be anything at all: neither its predicted value nor its predicted error may move."""
    rng = np.random.default_rng(4)
    e = exposure(20, rng)
    for i in (0, 7, 19):
        j, seen = slice(i, i + 1), []
        for bump in (0.0, 1.0, -37.0):
            f = dict(e, u=e["u"].copy())
            f["u"][i] += bump
            seen.append(M.predict_star(M.METHODS[name], M.leave_out(f, i), f["xy"][j], f["S"][j], HYPER[name], f["mag"][j]))
        for m, C in seen[1:]:
            np.testing.assert_array_equal(m, seen[0][0])
            np.testing.assert_array_equal(C, seen[0][1])


# ---------------------------------------------------- predicted errors against simulations from each method's own model


def _smooth_field(xy, amp, metric, shape, rng):
    """A function that draws a Gaussian field with the method's own kernel at fixed points, one coordinate at a time."""
    L = [np.linalg.cholesky(amp[a] ** 2 * M._corr(M._r2(xy, xy, metric[a]), shape) + 1e-12 * np.eye(len(xy))) for a in (0, 1)]
    return lambda: np.stack([L[a] @ rng.normal(size=len(xy)) for a in (0, 1)], axis=1)


@pytest.mark.parametrize("name", NAMES)
def test_variance_matches_simulations_of_the_methods_own_model(name):
    """Many reference stars, so that nothing the recipe leaves out matters. The whitened error of new stars must have unit
    variance in each coordinate and no correlation, for the frame alone and with the stars' own noise."""
    rng = np.random.default_rng(5)
    n, m, size = (250, 60, 3000.0) if name in ("fit_then_gp", "treegp") else (200, 40, 1000.0)
    draws = dict(fit_then_gp=300, treegp=150, local_linear=1000).get(name, 6000)  # an affine has 6 independent errors a draw
    xy, h = rng.uniform(0, size, (n + m, 2)), dict(HYPER[name])
    S = covariances(n + m, rng, low=0.006, correlated=name != "treegp")  # treegp has no place for correlated errors
    scatter = np.asarray(h.get("scatter", [0.0, 0.0]))
    field, too_small = lambda: 0.0, 1.0
    if name in ("fit_then_gp", "treegp"):
        field = _smooth_field(xy, h["amp"], M._metric(h), "VK" if name == "treegp" else "M32", rng)
    if name == "local_linear":  # its model: the quoted errors are wrong by one factor for the whole exposure
        too_small, h["L"], h["floor"] = 1.7, 150.0, 0.0
    shift, A, frame, star = rng.normal(0, 0.1, 2), rng.normal(0, 1e-4, (2, 2)), [], []
    for _ in range(draws):
        truth = shift + xy @ A.T + field() + scatter * rng.normal(size=(n + m, 2))
        u = truth + too_small * draw(S, rng)
        train = dict(xy=xy[:n], u=u[:n], S=S[:n])
        mean, cov = M.METHODS[name](train, xy[n:], h)
        frame.append(whitened(mean - truth[n:], cov))
        mean, cov = M.predict_star(M.METHODS[name], train, xy[n:], S[n:], h)
        star.append(whitened(mean - u[n:], cov))
    for z in np.array(frame), np.array(star):
        for a, b, expected in ((0, 0, 1.0), (1, 1, 1.0), (0, 1, 0.0)):
            per_draw = (z[..., a] * z[..., b]).mean(1)
            error = per_draw.std() / np.sqrt(draws)
            assert error < 0.02
            assert abs(per_draw.mean() - expected) < 4 * error + 0.015  # 0.015: the polynomial's share with 250 stars


def _exact_error_covariance(method, h, xy, S, q, shape):
    """Covariance of (mean - truth) at q under a GP + scatter + noise model, without simulation: the mean is linear in u."""
    n, zero = len(xy), np.zeros((len(xy), 2))
    base = method(dict(xy=xy, u=zero, S=S), q, h)[0]
    A = np.zeros((2, n, 2))
    for i in range(n):
        for a in (0, 1):
            u = zero.copy()
            u[i, a] = 1.0
            A[:, i, a] = (method(dict(xy=xy, u=u, S=S), q, h)[0] - base)[0]
    p, C = np.r_[xy, q], np.zeros((2, 2))
    for a in (0, 1):
        K = h["amp"][a] ** 2 * M._corr(M._r2(p, p, M._metric(h)[a]), shape) + h["scatter"][a] ** 2 * np.eye(n + 1)
        w = np.concatenate([A[:, :, a], -np.eye(2)[:, a : a + 1]], axis=1)
        C += w @ K @ w.T
    return C + np.einsum("aib,ibc,dic->ad", A, S, A)


def test_frozen_polynomial_hides_its_own_uncertainty_when_stars_are_few():
    """The recipe's defining flaw, computed exactly: far too confident with 5 stars, right with 400."""
    rng, h, ratio = np.random.default_rng(6), HYPER["fit_then_gp"], {}
    for n in (5, 400):
        size = 300.0 if n == 5 else 3000.0
        xy, S, q = rng.uniform(0, size, (n, 2)), covariances(n, rng), np.full((1, 2), 0.6 * size)
        true = _exact_error_covariance(M.fit_then_gp, h, xy, S, q, "M32")
        ratio[n] = np.sqrt(np.diag(true) / np.diag(M.fit_then_gp(dict(xy=xy, u=0 * xy, S=S), q, h)[1][0]))
    assert (ratio[5] > 1.2).all()
    np.testing.assert_allclose(ratio[400], 1.0, atol=0.02)


# --------------------------------------------------------------------------------------- independent routes to one answer


def test_treegp_agrees_with_our_own_gaussian_process():
    """The same kernel and data through treegp and through fit_then_gp."""
    rng = np.random.default_rng(7)
    e, q, h = exposure(22, rng, correlated=False), rng.uniform(0, 300, (8, 2)), HYPER["treegp"]
    a, b = M.treegp_method(e, q, h), M.fit_then_gp(e, q, dict(h, shape="VK"))
    np.testing.assert_allclose(a[0], b[0], atol=1e-7)
    np.testing.assert_allclose(a[1], b[1], atol=1e-9)


def test_treegp_fits_a_dense_exposure_by_itself():
    """Pooled hyperparameters that are badly wrong for this exposure must be repaired by treegp's own fit, which must not
    depend on the order of the stars or the origin either."""
    rng, true = np.random.default_rng(14), dict(amp=[0.030, 0.030], ell=[[900.0, 900.0]] * 2)
    pooled, z = dict(amp=[0.010, 0.010], ell=[[2500.0, 2500.0]] * 2, scatter=[0.002, 0.002]), {np.inf: [], 100: []}
    for _ in range(3):
        xy, S = rng.uniform(0, 2400, (290, 2)), np.tile(0.005**2 * np.eye(2), (290, 1, 1))
        u = _smooth_field(xy, true["amp"], M._metric(true), "VK", rng)() + rng.normal(0, np.hypot(0.005, 0.002), (290, 2))
        train = dict(xy=xy[:140], u=u[:140], S=S[:140])
        for own in z:
            m, C = M.predict_star(M.treegp_method, train, xy[140:], S[140:], dict(pooled, own_fit_stars=own))
            z[own].append(whitened(u[140:] - m, C))
    assert np.std(z[np.inf]) > 1.5
    assert np.std(z[100]) == pytest.approx(1.0, abs=0.12)
    o, far = rng.permutation(140), np.array([2e4, -3e4])
    a, b = (M.treegp_method(d, xy[140:150] + s, pooled) for d, s in ((train, 0), (dict(M.take(train, o), xy=xy[:140][o] + far), far)))
    np.testing.assert_allclose(a[0], b[0], atol=1e-6)
    np.testing.assert_allclose(a[1], b[1], rtol=1e-3)


def test_treegp_own_fit_survives_a_singular_metric(monkeypatch):
    """Seen in a simulated exposure: treegp's fitted length in one direction ran to infinity, and the kernel rebuilt from
    its own answer was not positive definite."""
    build, rng = M._treegp, np.random.default_rng(16)
    xy, r = rng.uniform(0, 2, (120, 2)), rng.normal(0, 0.01, 120)
    for angle in np.linspace(0.1, 3.0, 15):  # rounding hides the problem in some directions, so try many
        c = 10 * np.array([np.cos(angle), np.sin(angle)])
        fitted = SimpleNamespace(k1=SimpleNamespace(constant_value=1e-4), k2=SimpleNamespace(invLam=np.outer(c, c)))
        fake = SimpleNamespace(initialize=lambda *a, **k: None, solve=lambda: None, _optimizer=SimpleNamespace(_logL=0.0), kernel=fitted)
        monkeypatch.setattr(M, "_treegp", lambda *a, fake=fake, **k: fake)
        amp, metric, white = M._treegp_own_fit((0.02, (1.0, 0.0, 1.0), 0.001), xy, r, np.full(120, 0.002), {})
        assert amp == pytest.approx(0.01)
        np.testing.assert_allclose(metric, [c[0] ** 2, c[0] * c[1], c[1] ** 2], atol=1e-3)
        build(amp, metric, white)


def test_treegp_two_point_fit_runs_or_falls_back():
    """With 30 stars Leget et al.'s two-point fit is hopeless; the pooled kernel must then be used, silently."""
    rng = np.random.default_rng(15)
    e, q = exposure(30, rng, correlated=False), rng.uniform(0, 200, (4, 2))
    kept = M.treegp_method(e, q, HYPER["treegp"])
    tried = M.treegp_method(e, q, dict(HYPER["treegp"], own_fit_stars=10, own_fit="two-point", bins=20))
    np.testing.assert_allclose(tried[0], kept[0], atol=1e-9)
    np.testing.assert_allclose(tried[1], kept[1], atol=1e-12)


def test_von_karman_table_is_treegps_kernel():
    import treegp

    rng = np.random.default_rng(8)
    a, b, m = rng.uniform(0, 400, (30, 2)), rng.uniform(0, 400, (40, 2)), HYPER["treegp"]["invlam"][0]
    k = treegp.AnisotropicVonKarman(invLam=np.array([[m[0], m[1]], [m[1], m[2]]]))
    np.testing.assert_allclose(M._corr(M._r2(a, b, m), "VK"), k(a, b), atol=2e-6)


def test_closed_form_leave_one_out_is_the_recipe_itself():
    """The tuning objective uses a formula; it must equal running fit_then_gp once per star."""
    rng, h = np.random.default_rng(9), HYPER["fit_then_gp"]
    e = exposure(12, rng, correlated=False)
    for a in (0, 1):
        ((D, P, y, s2, _),) = M._stack([e], a, 1)
        V = h["amp"][a] ** 2 * M._corr(np.tensordot(M._metric(h)[a], D, 1), "M32") + np.diag(s2[0] + h["scatter"][a] ** 2)
        err, var = M._loo(V, P, y, 1 / (s2 + h["scatter"][a] ** 2))
        for i in range(12):
            m, C = M.predict_star(M.fit_then_gp, M.leave_out(e, i), e["xy"][i : i + 1], e["S"][i : i + 1], h)
            assert err[0, i] == pytest.approx(e["u"][i, a] - m[0, a], abs=1e-12)
            assert var[0, i] == pytest.approx(C[0, a, a], rel=1e-9)


def test_correlated_errors_are_used():
    """With one precise direction along the diagonal, the precise combination of the coordinates must be tied better."""
    rng = np.random.default_rng(10)
    xy = rng.uniform(0, 300, (15, 2))
    S = np.tile(0.02**2 * np.array([[1, 0.99], [0.99, 1]]), (15, 1, 1))
    for name in ("affine_quoted", "fit_then_gp"):
        h = dict(HYPER[name], amp=[0.002, 0.002], scatter=[1e-4, 1e-4]) if name == "fit_then_gp" else {}
        C = M.METHODS[name](dict(xy=xy, u=0 * xy, S=S), np.full((1, 2), 150.0), h)[1][0]
        along, across = np.array([1, 1]) @ C @ [1, 1], np.array([1, -1]) @ C @ [1, -1]
        assert across < 0.5 * along


# ------------------------------------------------------------------------------------------------------ hyperparameters


def test_hyperparameters_are_recovered_from_simulated_exposures():
    rng, S0 = np.random.default_rng(11), 0.004**2 * np.eye(2)
    amp, ell, s = [0.020, 0.030], np.array([[120.0, 120.0], [200.0, 200.0]]), np.array([0.006, 0.010])
    sims = []
    for _ in range(60):
        xy = rng.uniform(0, 600, (25, 2))
        u = _smooth_field(xy, amp, M._metric(dict(ell=ell)), "M32", rng)() + s * rng.normal(size=(25, 2)) + rng.normal(0, 0.004, (25, 2)) + rng.normal(0, 0.1, 2) + xy @ rng.normal(0, 1e-4, (2, 2))
        sims.append(dict(xy=xy, u=u, S=np.tile(S0, (25, 1, 1))))
    h = M.fit_then_gp.fit_hyper(sims)
    np.testing.assert_allclose(h["amp"], amp, rtol=0.25)
    np.testing.assert_allclose(h["scatter"], s, rtol=0.25)
    np.testing.assert_allclose(np.asarray(h["invlam"])[:, [0, 2]] ** -0.5, ell, rtol=0.4)
    # treating the residuals as the field itself, as the papers do, loses the variance the polynomial absorbed
    assert (M.fit_then_gp.fit_hyper(sims, objective="residual")["amp"] < h["amp"]).all()
    flat = [dict(e, u=rng.normal(0, 1, (25, 2)) * np.hypot(s, 0.004)) for e in sims]
    np.testing.assert_allclose(M.affine_scatter.fit_hyper(flat)["scatter"], s, rtol=0.15)


def test_choose_picks_the_polynomial_the_data_need():
    rng, hypers = np.random.default_rng(12), [dict(order=o, scatter=[0.005, 0.005]) for o in (0, 1)]
    for tilt, order in ((0.0, 0), (1e-3, 1)):
        sims = []
        for _ in range(15):
            xy, S = rng.uniform(0, 300, (8, 2)), covariances(8, rng)
            sims.append(dict(xy=xy, S=S, u=rng.normal(0, 0.1, 2) + xy @ rng.normal(0, tilt, (2, 2)) + rng.normal(0, 0.005, (8, 2)) + draw(S, rng)))
        assert M.choose(M.affine_scatter, hypers, sims, n_ref=5)["order"] == order


def _with_blunders(rng, n_exposures, share, amp=0.05, n=30):
    """Exposures with strong smooth distortion, precise stars, and a share of them wrong by about 0.3 arcsec."""
    out, metric = [], M._metric(dict(ell=[[900.0, 900.0]] * 2))
    for _ in range(n_exposures):
        xy, S, bad = rng.uniform(0, 600, (n, 2)), covariances(n, rng, 0.002, 0.005, correlated=False), rng.random(n) < share
        u = _smooth_field(xy, [amp, amp], metric, "M32", rng)() + rng.normal(0, 0.1, 2) + draw(S, rng) + 0.002 * rng.normal(size=(n, 2))
        out.append(dict(xy=xy, S=S, u=u + bad[:, None] * 0.3 * rng.choice([-1, 1], (n, 2)), bad=bad))
    return out


@pytest.mark.parametrize("order", [0, 1])
def test_clipping_finds_blunders_and_spares_the_turbulence(order):
    """The distortion here is ten times the errors. Clipping on the residuals of a shift would throw most good stars away."""
    rng, h = np.random.default_rng(18), dict(order=order, amp=[0.05, 0.05], ell=[[900.0, 900.0]] * 2, scatter=[0.002, 0.002], clip=5.0)
    sims = _with_blunders(rng, 30, 0.1)
    kept = [np.isin(np.arange(30), M._reject(e, h)) for e in sims]
    bad = np.concatenate([e["bad"] for e in sims])
    kept = np.concatenate(kept)
    assert kept[~bad].mean() > 0.99
    assert kept[bad].mean() < 0.02
    e, o = sims[0], rng.permutation(30)
    assert set(o[M._reject(M.take(e, o), h)]) == set(M._reject(e, h))
    for name in ("fit_then_gp", "affine_scatter"):  # and the predictions gain from it
        error = {}
        for clip in (None, 5.0):
            r = [np.abs(M.METHODS[name](M.take(s, slice(0, 20)), s["xy"][20:], dict(h, clip=clip))[0] - s["u"][20:])[~s["bad"][20:]] for s in sims]
            error[clip] = np.median(np.concatenate(r))
        assert error[5.0] < 0.6 * error[None] if name == "fit_then_gp" else error[5.0] < error[None]


def test_training_with_blunders():
    """A few blunders must not end up in the scatter, nor decide the polynomial order."""
    sims = _with_blunders(np.random.default_rng(19), 25, 0.03, amp=0.02)
    plain, robust = (M.fit_then_gp.fit_hyper(sims, clip=c) for c in (None, 5.0))
    assert (plain["scatter"] > 0.02).all()
    np.testing.assert_allclose(robust["scatter"], 0.002, atol=0.0015)
    assert robust["clip"] == 5.0
    good = [M.take(e, ~e["bad"]) for e in sims]
    hypers = [M.fit_then_gp.fit_hyper(sims, order=o, clip=5.0) for o in (0, 1)]
    for n in (5, 20):
        assert M.choose(M.fit_then_gp, hypers, sims, n)["order"] == M.choose(M.fit_then_gp, hypers, good, n)["order"]
    # a wildly inflated scatter explains the blunders best, and must not win because of them
    rng = np.random.default_rng(20)
    flat = [dict(xy=e["xy"], S=e["S"], u=draw(e["S"], rng) + 0.005 * rng.normal(size=(30, 2)) + 0.3 * e["bad"][:, None]) for e in sims]
    honest, inflated = (dict(order=1, scatter=[s, s], clip=5.0) for s in (0.005, 0.05))
    assert M.choose(M.affine_scatter, [inflated, honest], flat, 10) is honest


def test_local_linear_rescales_the_whole_error_with_controls_of_similar_brightness():
    rng = np.random.default_rng(13)
    n, wrong = 120, 3.0
    xy, bright = rng.uniform(0, 600, (n, 2)), np.arange(n) < 60
    S = np.where(bright, 0.006, 0.030)[:, None, None] ** 2 * np.eye(2)
    u = np.where(bright, wrong, 1.0)[:, None] * draw(S, rng)  # only the bright stars have wrong errors
    train = dict(xy=xy, u=u, S=S, mag=np.where(bright, 16.0, 20.0))
    q, own = np.full((2, 2), 300.0), np.array([0.006**2 * np.eye(2), 0.030**2 * np.eye(2)])
    _, total = M.predict_star(M.local_linear, train, q, own, dict(L=150.0), np.array([16.0, 20.0]))
    _, plain = M.local_linear(dict(train, S=S), q, dict(L=150.0, clip=1e9, match_mag=False))
    f = np.sqrt(total[:, 0, 0] / own[:, 0, 0])
    assert f[0] == pytest.approx(wrong, rel=0.25)
    assert f[1] == pytest.approx(1.0, rel=0.25)
    assert plain.shape == (2, 2, 2)


# ------------------------------------------------------------------------------------------------------------ the pilot

PILOT = Path(os.environ.get("PYBAST_PILOT", Path.home() / "MyPapers/astrometry-paper/pilot"))
needs_pilot = pytest.mark.skipif(not (PILOT / "common.py").exists(), reason="the pilot is not on this machine")


@needs_pilot
def test_reproduces_the_pilot():
    import compare_pilot as C

    row = [r for r in C.ROWS if r[0] == "affine frozen, then GP"]
    out, _ = C.run(row, (5, 8, 15, None), procs=4)
    ratio = [C.metrics(out[0, n])[0]["ratio"][0] for n in (5, 8, 15, None)]
    np.testing.assert_allclose(ratio, [1.87, 1.30, 1.13, 1.10], atol=0.006)
    steps = [C.metrics(p)[0]["ratio"][0] for _, p in C.local_linear_steps()]
    np.testing.assert_allclose(steps, [1.21, 1.26, 1.19, 1.11, 1.06, 1.06], atol=0.006)


@needs_pilot
def test_pilot_comparison_does_not_leak():
    """Changing a star's own offset moves its residual by exactly that much and nothing else about its prediction; and
    the two halves share no epoch."""
    import compare_pilot as C

    C._DATA = C.load()
    train, test = C._DATA
    assert not {e["mjd"] for e in train} & {e["mjd"] for e in test}
    C._DATA = (train, test[:1])
    for name in NAMES:
        before = C._predict((name, 0, None, HYPER[name]))
        for i in (0, 11):
            u = test[0]["u"].copy()
            u[i] += [0.5, -0.25]
            C._DATA = (train, [dict(test[0], u=u)])
            after = C._predict((name, 0, None, HYPER[name]))
            np.testing.assert_allclose(after[i, 1:3] - before[i, 1:3], [0.5, -0.25], atol=1e-12)
            # whitening is a division by the predicted error, so an unchanged error means a proportional change
            Li = np.linalg.lstsq(np.stack([before[i, 1:3], after[i, 1:3]]), np.stack([before[i, 3:5], after[i, 3:5]]), rcond=None)[0].T
            np.testing.assert_allclose(Li @ (after[i, 1:3] - before[i, 1:3]), after[i, 3:5] - before[i, 3:5], rtol=1e-9)
            assert np.abs(np.delete(after - before, i, 0)[:, 1:3]).max() > 0  # the other stars do use it
            C._DATA = (train, test[:1])
