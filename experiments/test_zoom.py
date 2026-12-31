"""The fit of a moving point source to many images: on made-up images, does it find the motion, and are its errors right?"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "decam"))
import zoom
from scipy.ndimage import gaussian_filter


def fake(rng, flux=26.0, motion=(300.0, -80.0), n=36, size=101):
    """Images of a star that is hardly seen in one of them, each with its own seeing, noise and date. All together show it at 19 times the noise; the
    curvature of the likelihood gives useful errors only when that is well above ten."""
    mjd = np.sort(rng.uniform(56500, 60900, n))
    par, x = np.array([40.0, -25.0, 15.0, *motion]), (np.arange(size) - (size - 1) / 2) * zoom.SCALE
    A = zoom.geometry.motion_design(np.full(n, zoom.RA), np.full(n, zoom.DEC), mjd, zoom.EPOCH) / 1e3
    R, each, air = [], rng.uniform(1.8, 2.6, n), rng.normal(0, 0.05, (n, 2))
    for a, s, w in zip(A, each, air, strict=True):
        c = a @ par - w
        noise = rng.uniform(0.7, 1.4)
        psf = np.exp(-((x[None, :] - c[0]) ** 2 + (x[:, None] - c[1]) ** 2) / (2 * (s * zoom.SCALE) ** 2)) / (2 * np.pi * s**2)
        R.append(({("star", "ours"): (flux * psf + rng.normal(0, noise, psf.shape), np.ones(psf.shape, bool))}, 1 / (noise * s) ** 2))
    return R, [dict(mjd=m, air=w[None]) for m, w in zip(mjd, air, strict=True)], each, par


def test_motion_from_all_images_at_once(monkeypatch):
    # Synthetic observations must be independent of any downloaded Gaia catalogue.
    monkeypatch.setattr(zoom, "RA", 7.5)
    monkeypatch.setattr(zoom, "DEC", -43.0)
    monkeypatch.setattr(zoom, "EPOCH", zoom.geometry.MJD_J2017_5)
    rng = np.random.default_rng(5)
    z, ratio = [], []
    for _ in range(24):
        R, ties, each, par = fake(rng)
        m = zoom.Moving(R, ties, each)
        best, P = m.fit(par + rng.normal(0, 1, 5) * [40, 40, 30, 10, 10])
        z.append((best - par) / np.sqrt(np.diag(P)))
        ratio.append(m.snr(best) / max(gaussian_filter(R[k][0]["star", "ours"][0], each[k]).max() / gaussian_filter(R[k][0]["star", "ours"][0], each[k]).std() for k in range(3)))
        assert m.snr(best) > m.snr(np.array([*best[:2], 0, 0, 0])) + 3
    z = np.array(z)
    assert 0.7 < np.sqrt(np.mean(z**2)) < 1.3  # the errors are right to within what 24 trials can tell
    assert np.all(np.abs(z.mean(0)) < 4 / np.sqrt(len(z)))
    assert np.median(ratio) > 2
