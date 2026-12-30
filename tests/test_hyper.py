from dataclasses import replace

import numpy as np

from pybast import Hyper, fit_hyper


def test_each_covariate_can_have_its_own_prior():
    """Color and brightness terms differ in size. Their widths are learned separately, and one without a prior stays without."""
    rng, ex = np.random.default_rng(4), []
    for _ in range(60):
        p, Z = rng.uniform(-200, 200, (30, 2)), rng.normal(size=(30, 3))
        c = rng.normal(size=(3, 2)) * np.array([0.04, 0.008, 0.3])[:, None]
        ex.append((p, Z @ c + rng.normal(0, 0.003, (30, 2)), np.full(30, 0.003**2), None, Z))
    start = Hyper(amp=(1e-6, 1e-6), jitter=(1e-4, 1e-4), plate_sd=(float("inf"), 1e-4), extra_sd=(0.02, 0.02, float("inf")))
    h = fit_hyper(ex, start, free=("extra_sd",), robust=False).hyper
    assert np.allclose(h.extra_sd[:2], [0.04, 0.008], rtol=0.25) and np.isinf(h.extra_sd[2])
    one = fit_hyper(ex, replace(start, extra_sd=0.02), free=("extra_sd",), robust=False).hyper
    assert isinstance(one.extra_sd, float) and 0.008 < one.extra_sd < 0.3


ANISO = np.array([[40.0**2, 0, 0, 900.0], [0, 60.0**2, -0.9 * 60 * 55, 0], [0, -0.9 * 60 * 55, 55.0**2, 0], [900.0, 0, 0, 25.0**2]]) * 1e-6


def _plates(rng, n, stars=25):
    """Exposures whose linear terms are mostly a rotation, as in a real camera."""
    L, ex = np.linalg.cholesky(ANISO), []
    for _ in range(n):
        p = rng.uniform(-300, 300, (stars, 2))
        b = np.r_[rng.normal(0, 0.2, 2), L @ rng.normal(size=4)].reshape(3, 2)
        ex.append((p, np.c_[np.ones(stars), p / 300] @ b + rng.normal(0, 0.006, (stars, 2)), np.full(stars, 0.006**2), np.zeros(2)))
    return ex


def test_the_covariance_of_the_linear_terms_is_learned():
    start = Hyper(amp=(1e-6, 1e-6), jitter=(1e-5, 1e-5), plate_sd=(float("inf"), 0.05))
    h = fit_hyper(_plates(np.random.default_rng(8), 250), start, free=("plate_sd", "plate_cov"), robust=False).hyper
    C = np.array(h.plate_cov)
    s, t = np.sqrt(np.diag(C)), np.sqrt(np.diag(ANISO))
    assert np.allclose(s, t, rtol=0.15) and np.allclose(C / np.outer(s, s), ANISO / np.outer(t, t), atol=0.15)
    assert np.isclose(h.plate_sd[1], np.sqrt(np.trace(C) / 4)) and h.flat().plate_cov is None


def test_knowing_that_covariance_helps_ties_of_three_stars():
    from pybast import Tie, metrics

    known = Hyper(amp=(1e-6, 1e-6), jitter=(1e-5, 1e-5), plate_sd=(float("inf"), float(np.sqrt(np.trace(ANISO) / 4))), plate_cov=tuple(map(tuple, ANISO)))
    e = {True: [], False: []}
    z = []
    for p, u, S, c in _plates(np.random.default_rng(9), 300):
        for full in e:
            mu, C = Tie(p[:3], u[:3], S[:3], known if full else replace(known, plate_cov=None), center=c).predict(p[3:], S[3:])
            e[full].append(u[3:] - mu)
            if full:
                z.append(metrics.whiten(u[3:] - mu, C))
    rms = {k: np.sqrt(np.mean(np.concatenate(v) ** 2)) for k, v in e.items()}
    assert rms[True] < 0.9 * rms[False] and 0.93 < np.sqrt(np.mean(np.concatenate(z) ** 2)) < 1.07


def test_a_description_of_the_linear_terms_is_not_drawn_toward_equal_ones():
    """With 40 exposures the prior for new exposures is pulled toward equal terms; what is reported about these exposures is not."""
    from pybast import plate_covariance

    A = np.array([[1, 0, 0, 1], [0, 1, -1, 0], [1, 0, 0, -1], [0, 1, 1, 0]]) / 2  # scale, rotation, two shears
    true = np.array([0.020, 0.060, 0.003, 0.003])
    rng, ex = np.random.default_rng(5), []
    for _ in range(40):
        p = rng.uniform(-300, 300, (25, 2))
        b = np.r_[rng.normal(0, 0.2, 2), np.linalg.solve(A, true * rng.normal(size=4))].reshape(3, 2)
        ex.append((p, np.c_[np.ones(25), p / 300] @ b + rng.normal(0, 0.003, (25, 2)), np.full(25, 0.003**2), np.zeros(2)))
    start = Hyper(amp=(1e-6, 1e-6), jitter=(1e-5, 1e-5), plate_sd=(float("inf"), 0.05))
    h = fit_hyper(ex, start, free=("plate_sd", "plate_cov"), robust=False).hyper
    prior, own = (np.sqrt(np.diag(A @ np.array(C) @ A.T)) for C in (h.plate_cov, plate_covariance(ex, h)))
    assert np.allclose(own, true, rtol=0.4) and (prior[2:] > 1.8 * own[2:]).all()


def test_a_curlfree_field_stays_one_while_it_is_learned():
    """The gradient of a potential has one amplitude, given its two scales. Learned as two, they need not belong to a gradient."""
    from pybast import Tie, kernels

    true = Hyper(amp=kernels.gradient_amp((0.02, 0.02), (320.0, 160.0)), scale=(320.0, 160.0), jitter=(0.002, 0.002), family="curlfree")
    rng, ex = np.random.default_rng(12), []
    for _ in range(40):
        p = rng.uniform(-300, 300, (30, 2))
        V = kernels.cov(p, p, true) + np.eye(60) * (0.002**2 + 0.003**2)
        ex.append((p, (np.linalg.cholesky(V) @ rng.normal(size=60)).reshape(30, 2) + rng.normal(0, 0.1, 2), np.full(30, 0.003**2)))
    start = replace(true, amp=(0.01, 0.03), scale=(200.0, 200.0), jitter=(0.004, 0.004))  # a guess that is no gradient is made one
    h = fit_hyper(ex, start, free=("amp", "scale", "jitter"), robust=False).hyper
    assert np.isclose(h.amp[0] * h.scale[0], h.amp[1] * h.scale[1], rtol=1e-9)
    assert np.allclose(h.scale, true.scale, rtol=0.25) and np.allclose(h.amp, true.amp, rtol=0.25)
    only = fit_hyper(ex[:10], replace(true, scale=(250.0, 250.0)), free=("scale",), robust=False).hyper
    assert np.isclose(only.amp[0] * only.scale[0], only.amp[1] * only.scale[1], rtol=1e-9)
    plain = h.without_distortion()  # and what is left without a distortion can still be used
    assert np.isfinite(Tie(*ex[0], plain).logz) and np.allclose(np.square(plain.jitter), np.square(h.amp) + np.square(h.jitter))
