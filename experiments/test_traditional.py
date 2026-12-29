import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "sdss"))
import traditional


def _image(rng, n=60, noise=0.015):
    """An image whose coordinates are off by an affine map (arcsec). Star 0 is the target, 7 mas east and 4 mas south of its track."""
    p = rng.uniform(-300, 300, (n, 2))
    S = np.tile(np.diag([4e-6, 9e-6]), (n, 1, 1))
    true = np.array([0.05, -0.02]) + p @ np.array([[2e-4, 1e-4], [-1e-4, 3e-4]])
    off = true + rng.normal(0, noise, (n, 2))
    off[0] = true[0] - np.array([0.007, -0.004])
    return dict(star=np.arange(n), G=np.r_[18.0, rng.uniform(16, 20, n - 1)], p=p, a=off, survey=np.zeros((n, 2)), u=off, Sb=S, Sk=0 * S)


def test_one_number_is_the_scatter_and_the_target_has_no_part_in_it():
    f = _image(np.random.default_rng(0))
    y, C, s, n = traditional.one_number(f, 0)
    assert np.abs(y - [7, -4]).max() < 8 and 12 < s < 18 and n > 50 and np.allclose(C, np.diag([4.0, 9.0]))
    f["a"] = f["a"].copy()
    f["a"][0] -= [0.5, 0.0]
    moved = traditional.one_number(f, 0)
    assert np.allclose(moved[0] - y, [500, 0]) and moved[2:] == (s, n)


def test_a_star_far_off_is_left_out_and_the_choice_of_stars_is_respected():
    f = _image(np.random.default_rng(1))
    y, _, s, n = traditional.one_number(f, 0)
    f["a"] = f["a"].copy()
    f["a"][5] += 0.4
    y5, _, s5, n5 = traditional.one_number(f, 0)
    assert abs(s5 - s) < 1 and n5 >= n - 1 and np.abs(y5 - y).max() < 3
    assert traditional.one_number(f, 0, refs=[1, 2, 3, 4, 6])[3] == 5
    a, b = (traditional.ties([f, f], 0, e)[1][0] for e in traditional.ERRORS)
    assert np.allclose((a[0, 0] - 4) / (b[0, 0] - 4), n5)
