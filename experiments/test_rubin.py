"""The ingredients of the simulated Rubin stack: turbulence with the measured correlation, photon noise, and a schedule that is kept as a table."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import j0

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "rubin"))


@pytest.fixture(scope="module")
def sim():
    pytest.importorskip("pyarrow")
    try:
        import simulate
    except SystemExit:
        pytest.skip("the module of another test of this name is loaded")
    return simulate


def test_turbulence_has_the_measured_correlation(sim):
    k, a = sim.measured_turbulence()
    sep, e, _ = np.loadtxt(sim.TURBULENCE).T
    assert np.allclose(1e6 * (a**2 / 2) @ j0(np.outer(k, sep * 3600)), e, atol=2.0)
    # and single visits have it on average, with a strength that varies
    rng, x = np.random.default_rng(1), np.array([[0.0, 0.0], [0.0, 0.0759 * 3600]])
    v = 1e3 * np.array([sim.screen(rng, (k, a))(x) for _ in range(6000)])
    assert np.isclose((v[:, 0] ** 2).sum(1).mean(), 338, rtol=0.1)
    assert np.isclose((v[:, 0] * v[:, 1]).sum(1).mean(), np.interp(0.0759, sep, e), rtol=0.15)


def test_field_is_curl_free(sim):
    f, h, x = sim.screen(np.random.default_rng(2), sim.measured_turbulence()), 0.5, np.random.default_rng(3).uniform(-500, 500, (50, 2))
    d = lambda i, j: (f(x + h * np.eye(2)[j])[:, i] - f(x - h * np.eye(2)[j])[:, i]) / (2 * h)
    assert np.abs(d(1, 0) - d(0, 1)).max() < 1e-3 * np.abs(d(0, 0)).max()


def test_photon_noise(sim):
    v = type("V", (), dict(m5=24.0, fwhm=1.0))
    sd, sn = sim.centroid(np.array([24.0, 21.5]), v)
    assert np.allclose(sn, [5, (0.001 * 0.1 + 0.039 * 0.01) ** -0.5]) and np.allclose(sd, 0.6 / sn)


def test_schedule():
    s = json.loads((HERE / "results" / "rubin" / "schedule.json").read_text())
    assert s["deep"] == 0 and 600 < s["visits"] < 850 and 9.5 < s["years"] < 10.5 and sum(s["by_band"].values()) == s["visits"]
