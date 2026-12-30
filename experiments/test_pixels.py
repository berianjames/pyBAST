"""Stars and galaxies measured in images: are the errors of the centroids right for objects wider than a star, and is a hidden motion found?"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "decam"))
import pixels


@pytest.mark.parametrize("width", [1.0, 1.3, 1.7])
def test_errors_of_centroids(width):
    """An object of this width against the window, in noise of one: the scatter of its centroid is what is quoted for it."""
    rng, sigma, n = np.random.default_rng(3), 1.9, 41
    y, x = np.mgrid[:n, :n].astype(float)
    got = []
    for _ in range(500):
        a = 20 + rng.uniform(-0.5, 0.5, 2)
        s = width * sigma
        im = 900 * np.exp(-((x - a[0]) ** 2 + (y - a[1]) ** 2) / (2 * s**2)) / (2 * np.pi * s**2) + rng.normal(size=x.shape)
        c = pixels.centroid(im, 20.0, 20.0, sigma)
        got.append((c[0] - a[0], c[1] - a[1], pixels.uncertainty(c, sigma)))
    d = np.array(got)
    ratio = np.sqrt((d[:, :2] ** 2).mean()) / np.sqrt((d[:, 2] ** 2).mean())
    assert 0.93 < ratio < 1.07


def test_hidden_motion(tmp_path, monkeypatch):
    """Differences from DR4 that scatter by more than their errors, in fields whose frames are off by different amounts."""
    monkeypatch.setattr(pixels, "DATA", tmp_path)
    rng = np.random.default_rng(4)
    for f in range(8):
        V = rng.uniform(0.15, 0.5, (45, 2)) ** 2
        np.savez(tmp_path / f"F{f}_known.npz", r=rng.normal(0, np.sqrt(V + 0.2**2)) + rng.normal(0, 0.2, 2), V=V)
    s, e, fields, stars = pixels.imitated()
    assert (fields, stars) == (8, 360)
    assert abs(s - 0.2) < 3 * e < 0.09
