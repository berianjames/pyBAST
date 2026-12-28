"""The noise model of the dense stacks, on simulated stars whose noise is known.   python -m pytest experiments/test_noise.py"""

import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent / d) for d in ("dense", ".")]
from common import fit_star
from noise import learn_noise

from pybast import geometry

TRUE = dict(frac=0.3, spread=0.4, floor=1.5, slope=0.2, offset=3.0)
RA, DEC = 7.8, -43.0


def _star(rng, sd, blocks=120, seasons=6, bad=0.0):
    """One star's residuals (mas): independent noise, noise shared within blocks, a wander from season to season, and a constant offset."""
    season = np.sort(rng.integers(0, seasons, blocks))
    n = rng.integers(1, 9, blocks)
    b = np.repeat(np.arange(blocks), n)
    c = TRUE["frac"] * sd * np.exp(TRUE["spread"] * rng.normal())
    wander = max(TRUE["floor"], TRUE["slope"] * c)
    v = (sd * np.exp(0.2 * rng.normal(size=len(b)))) ** 2
    r = rng.normal(size=(len(b), 2)) * np.sqrt(v)[:, None] + (rng.normal(size=(blocks, 2)) * c)[b] + (rng.normal(size=(seasons, 2)) * wander)[season][b] + rng.normal(size=2) * TRUE["offset"]
    r[rng.random(len(b)) < bad] += 40 * sd
    t = 56200.0 + 365.25 * season + rng.uniform(0, 150, blocks)
    return r, v, b, season[b], t[b]


def test_the_parts_of_the_noise_are_recovered():
    rng = np.random.default_rng(1)
    N, n = learn_noise({i: _star(rng, rng.uniform(8, 25), bad=0.003) for i in range(90)})
    assert n == 90
    assert abs(N.frac / TRUE["frac"] - 1) < 0.15 and abs(N.spread / TRUE["spread"] - 1) < 0.35
    assert abs(N.season(3.0) / TRUE["floor"] - 1) < 0.35
    assert abs(np.hypot(N.offset, N.offset_frac * 16) / TRUE["offset"] - 1) < 0.3 and N.bad < 0.15


def test_motions_are_honest_with_the_noise_model_and_not_without():
    rng = np.random.default_rng(2)
    noise, _ = learn_noise({i: _star(rng, rng.uniform(8, 25)) for i in range(60)})
    z, naive = [], []
    for _ in range(150):
        r, v, b, g, t = _star(rng, rng.uniform(8, 25))
        true = rng.normal(size=5) * [50, 50, 0.5, 8, 8]
        d = (r + geometry.motion_design(RA, DEC, t, geometry.MJD_J2016) @ true) / 1e3
        C = (v / 1e6)[:, None, None] * np.eye(2)
        par, cov, _ = fit_star(d, C, t, RA, DEC, b, g, noise)
        z.append((par - true)[3:] / np.sqrt(np.diag(cov))[3:])
        par, cov, _ = fit_star(d, C, t, RA, DEC)
        naive.append((par - true)[3:] / np.sqrt(np.diag(cov))[3:])
    assert abs(np.sqrt(np.mean(np.square(z))) - 1) < 0.13
    assert np.sqrt(np.mean(np.square(naive))) > 1.4
