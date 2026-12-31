"""Are the errors honest? Simulated exposures, from very few to many reference stars."""

from dataclasses import replace

import numpy as np
import pytest

from pybast import Hyper, Tie, fit_hyper, metrics, simulate

H = Hyper(amp=(0.02, 0.02), scale=(250.0, 250.0), jitter=(0.004, 0.004), amp_spread=0.5, plate_sd=(0.1, 0.04))


def held_out(n, h, htrue=None, reps=150, seed=0, distortion=None):
    """Errors at 10 points per exposure tied with n stars, and their predicted covariances."""
    e, C = [], []
    for k in range(reps):
        rng = np.random.default_rng([seed, n, k])
        d = distortion(rng) if distortion else None
        xy, u, S, truth, _ = simulate.exposure(n + 10, htrue or h, rng, plate=(0.1, 0.04), distortion=d)
        m, c = Tie(xy[10:], u[10:], S[10:], h, center=(0, 0)).predict(xy[:10])
        e.append(truth[:10] - m)
        C.append(c)
    return np.concatenate(e), np.concatenate(C)


@pytest.mark.parametrize("n", [4, 6, 10, 40])
@pytest.mark.parametrize("prior", [True, False])
def test_honest_when_the_model_is_right(n, prior):
    h = H if prior else H.flat()
    # Four stars leave only one residual per axis for a free affine plate.
    # Increase the number of independent exposures, keeping the original tolerance.
    e, C = held_out(n, h, H, reps=1200 if n == 4 else 150)
    assert abs(metrics.error_ratio(metrics.whiten(e, C)) - 1) < 0.12


def test_learned_prior_helps_most_with_few_stars():
    rms = lambda n, h: np.sqrt(np.mean(held_out(n, h, H, reps=100)[0] ** 2))
    assert rms(4, H) < 0.7 * rms(4, H.flat())
    assert rms(40, H) < 1.05 * rms(40, H.flat())


def test_outliers_do_not_spoil_the_errors():
    h = replace(H, p_out=0.05, sig_out=0.4)
    e, C = held_out(12, h, h)
    assert metrics.error_ratio(metrics.whiten(e, C)) < 1.15


def test_honest_with_learned_hyperparameters_and_the_wrong_kernel():
    """Distortion from a curl-free random phase screen, which is not one of our kernels; everything is learned from the data."""
    screen = lambda rng: simulate.turbulence(0.02, rng)
    train = []
    for k in range(40):
        rng = np.random.default_rng([99, k])
        xy, u, S, _, _ = simulate.exposure(30, H, rng, distortion=screen(rng))
        train.append((xy, u, S, np.zeros(2)))
    fit = fit_hyper(train, replace(H, p_out=0.0), robust=False, maxiter=25)
    for n in (5, 25):
        e, C = held_out(n, fit.hyper, H, seed=7, distortion=screen)
        assert 0.8 < metrics.error_ratio(metrics.whiten(e, C)) < 1.2


def test_hyperparameters_are_recovered():
    train = [simulate.exposure(25, H, np.random.default_rng([5, k]))[:3] + (np.zeros(2),) for k in range(60)]
    h = fit_hyper(train, Hyper(amp=(0.01, 0.01), scale=(500, 500), jitter=(0.01, 0.01), amp_spread=0.3, plate_sd=(0.3, 0.1)), robust=False, maxiter=40).hyper
    assert 0.6 < np.mean(h.amp) / 0.02 < 1.6
    assert 0.5 < np.mean(h.scale) / 250 < 2.0
    assert 0.6 < h.plate_sd[0] / 0.1 < 1.6 and 0.6 < h.plate_sd[1] / 0.04 < 1.6


def test_the_shift_can_stay_free_while_the_linear_terms_get_a_prior():
    train = [simulate.exposure(20, H, np.random.default_rng([6, k]))[:3] + (np.zeros(2),) for k in range(40)]
    train = [(x, u + 5.0 * np.random.default_rng(k).normal(size=2), S, c) for k, (x, u, S, c) in enumerate(train)]  # unknown pointing
    inf = float("inf")
    h = fit_hyper(train, replace(H, plate_sd=(inf, 0.2)), free=("plate_sd",), robust=False).hyper
    assert h.plate_sd[0] == inf and 0.6 < h.plate_sd[1] / 0.04 < 1.6
    with pytest.raises(ValueError, match="no finite starting value"):
        fit_hyper(train, H.flat(), robust=False)


def test_effective_error_is_the_honest_error_with_the_same_score():
    rng = np.random.default_rng(0)
    C = np.array([[4.0, 1.0], [1.0, 9.0]]) * rng.uniform(0.5, 2, (100000, 1, 1))
    e = np.einsum("nij,nj->ni", np.linalg.cholesky(C), rng.normal(size=(100000, 2)))
    honest = metrics.effective_error(e, C)
    assert np.isclose(honest["effective"], honest["size"], rtol=0.01) and honest["bias"] < 0.01 and np.isclose(honest["spread"], 1, atol=0.01)
    for f in (0.5, 2.0):  # claimed errors half and twice the true ones: both worse, too small much more so
        x = metrics.effective_error(e, f**2 * C)
        assert np.isclose(np.log(x["effective"] / x["size"]), (x["spread"] ** 2 + x["bias"] ** 2 - 1) / 2) and np.isclose(x["effective"] / honest["effective"], f * np.exp((f**-2 - 1) / 2), rtol=0.03)
    shifted = metrics.effective_error(e + [2.0, 0.0], C)
    assert shifted["bias"] > 0.5 and shifted["effective"] > 1.1 * honest["effective"] and np.isclose(shifted["spread"], 1, atol=0.05)
    logp = metrics.log_density(e / 1e3, C / 1e6) + np.log(2 * np.pi) + 1  # the same information as the mean log density
    assert np.isclose(np.exp(-logp / 2), honest["effective"])
