import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal

sys.path.insert(0, str(Path(__file__).resolve().parent / "sdss"))
import posterior

from pybast import geometry


def _epochs(rng, bad=0, n=60, err=20.0, true=(0.0, 0.0, 15.0, 100.0, -50.0)):
    """A star observed from August to December for ten years, some of its epochs bad."""
    t = 51544.5 + 365.25 * (rng.integers(0, 10, n) + rng.uniform(0.6, 0.95, n))
    A = geometry.motion_design(340.0, 0.5, t, t.mean())
    y = A @ np.array(true) + rng.normal(0, err, (n, 2))
    y[:bad] += rng.normal(0, 300, (bad, 2))
    return y, np.tile(np.eye(2) * err**2, (n, 1, 1)), A


def test_the_posterior_is_the_one_written_down():
    rng = np.random.default_rng(0)
    y, C, A = _epochs(rng, n=5)
    C = C + np.array([[0, 40.0], [40.0, 90.0]])
    z = rng.normal(0, 3, (5, 2))
    x = np.c_[rng.normal(0, 30, (4, 5)), rng.normal(size=4), rng.uniform(0, 30, 4), rng.uniform(0, 0.2, 4)]
    for v, got in zip(x, posterior.log_posterior(x, y, C, A, z) - posterior.log_posterior(x[:1], y, C, A, z), strict=True):
        def log_p(v):
            m = A @ v[:5] + v[5] * z
            I = np.eye(2)
            like = sum(np.log((1 - v[7]) * multivariate_normal.pdf(y[i], m[i], C[i] + v[6] ** 2 * I) + v[7] * multivariate_normal.pdf(y[i], m[i], C[i] + (v[6] ** 2 + posterior.BAD**2) * I)) for i in range(5))
            return like - v[5] ** 2 / 2 - (v[6] / posterior.EXTRA) ** 2 / 2

        assert np.isclose(got, log_p(v) - log_p(x[0]))
    x[0, 6], x[1, 7], x[2, 7] = -1, -0.01, posterior.MOST_BAD + 0.01
    assert np.isneginf(posterior.log_posterior(x, y, C, A, z)[:3]).all()


def test_the_sampler_finds_a_known_distribution():
    rng = np.random.default_rng(1)
    B = rng.normal(size=(5, 5))
    V, m = B @ B.T + 0.1 * np.eye(5), rng.normal(size=5)
    W = np.linalg.inv(V)
    chain, accepted = posterior.ensemble(lambda x: -0.5 * np.einsum("ni,ij,nj->n", x - m, W, x - m), rng.normal(size=(64, 5)), 6000, rng)
    X = chain[1000:].reshape(-1, 5)
    s = np.sqrt(np.diag(V))
    assert 0.2 < accepted < 0.7 and np.allclose((X.mean(0) - m) / s, 0, atol=0.06) and np.allclose(np.cov(X.T) / np.outer(s, s), V / np.outer(s, s), atol=0.08)
    assert 5 < posterior.autocorrelation_time(chain[1000:]).max() < 200


def test_without_surprises_it_agrees_with_least_squares_and_bad_epochs_do_not_move_it():
    rng, zero = np.random.default_rng(2), np.zeros((60, 2))
    y, C, A = _epochs(rng)
    chain, _, (m, cov) = posterior.sample(y, C, A, zero, steps=4000, burn=1000)
    X = chain.reshape(-1, 8)
    assert abs(X[:, 2].mean() - m[2]) < 0.2 * cov[2, 2] ** 0.5 and 0.97 < X[:, 2].std() / cov[2, 2] ** 0.5 < 1.15
    pull, naive = [], []
    for s in range(8):
        y, C, A = _epochs(np.random.default_rng(10 + s), bad=4)
        chain, _, (m, cov) = posterior.sample(y, C, A, zero, seed=s, steps=3000, burn=1000)
        v = chain[:, :, 2].ravel()
        pull.append((v.mean() - 15) / v.std()), naive.append((m[2] - 15) / cov[2, 2] ** 0.5)
    assert np.sqrt(np.mean(np.square(pull))) < 1.7 and np.sqrt(np.mean(np.square(naive))) > 2.5
