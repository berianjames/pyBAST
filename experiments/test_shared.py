"""The shared terms of DECam: the shift with brightness, on its own and when it is known beforehand."""

import importlib.util
from pathlib import Path

import numpy as np

from pybast import refraction

# by its path, because the scripts for SDSS and DECam are both called run.py
spec = importlib.util.spec_from_file_location("decam_run", Path(__file__).resolve().parent / "decam" / "run.py")
decam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decam)


def image(n=30, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.uniform(-3, 3, n)
    return dict(k=rng.normal(0, 20, n), red=np.clip(rng.normal(-1, 1, n), 0, None), bright=np.c_[m, m**2], own=np.exp(rng.uniform(np.log(0.5), np.log(200), n)), pix=rng.uniform([0, 0], [2048, 4096], (n, 2)), tanz=0.7, q=-0.9, band="g", ccd=35)


def test_the_shift_is_linear_in_the_logarithm_of_the_centroid_error():
    nodes, values = np.array(decam.TILT, float), np.array([2.0, -2, -6, -12, -21, -44])
    full = np.insert(values, decam.TILT_ZERO, 0.0)
    own = np.array([0.5, 1, 2, 3, 9, 25, 70, 100, 400])
    assert np.allclose(decam.brightness(own) @ values, np.interp(np.log(np.clip(own, 1, 100)), np.log(nodes), full))


def test_a_known_shift_can_be_taken_out_first():
    im, t = image(), np.arange(1.0, 7.0)
    a, b = decam.Shared("bands"), decam.Shared("bands", tilt=False)
    (ia, A), (ib, B) = a(im), b(im)
    assert a.n - b.n == a.n_tilt == 6 and b.n_tilt == 0 and len(a.prior()[1]) == a.n and len(b.prior()[1]) == b.n
    s = 2  # in g: the refraction and its correction for red stars come first
    assert np.allclose(np.delete(A, np.s_[s : s + 6], 2), B)
    assert np.allclose(A[:, :, s : s + 6] @ t, refraction.shift(decam.brightness(im["own"]) @ t, im["tanz"], im["q"]))
    theta = np.arange(a.n, dtype=float)
    assert np.allclose(np.delete(ia, np.s_[s : s + 6]) - np.r_[0, 0, np.full(B.shape[2] - 2, 6)], ib) and len(set(theta[ia])) == A.shape[2]


def test_a_positive_shift_moves_the_measured_position_toward_the_zenith():
    im = image()
    a = decam.Shared("bands")
    index, D = a(im)
    theta = np.zeros(a.n)
    theta[a.tilt : a.tilt + 6] = 1.0
    toward = -np.einsum("nij,j->ni", D, theta[index])  # the design gives reference minus measured
    faint = np.abs(np.log(im["own"] / 3)) > 1
    assert (toward[faint] @ refraction.toward_zenith(im["tanz"], im["q"]) > 0).all()
