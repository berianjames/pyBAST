"""Fixed distortion, color effects of the optics and refraction by the air, told apart from many images and applied to a new one."""

from dataclasses import replace

import numpy as np
import pytest

from pybast import Hyper, Tie, kernels, metrics, refraction
from pybast.instrument import Instrument, learn, shared_terms

TRUE = Hyper(amp=(0.015, 0.015), scale=(300.0, 300.0), jitter=(0.004, 0.004), plate_sd=(float("inf"), 0.03), p_out=0.0)
THETA = np.array([1.0, 0.25, -0.10, -0.30, 0.20, 0.02, -0.015, 0.01, 0.03])  # air; color shift of two detectors (east, north); quadratic of each


def design(im):
    n, j = len(im["k"]), im["chip"]
    x = im["xy"][:, 0] / 300
    D = np.zeros((n, 2, 5))
    D[:, :, 0] = refraction.shift(im["k"], im["tanz"], im["q"])
    D[:, 0, 1] = D[:, 1, 2] = im["k"] * 1e-3  # the optics move colors by the same amount in every image
    D[:, 0, 3] = D[:, 1, 4] = x**2
    return np.r_[0, 1 + 2 * j, 2 + 2 * j, 5 + 2 * j, 6 + 2 * j], D


def image(rng, i, n=40):
    im = dict(chip=i % 2, xy=rng.uniform(-300, 300, (n, 2)), k=rng.normal(0, 12, n), tanz=0.0, q=0.0, center=np.zeros(2), group=i // 2)
    h = rng.uniform(-0.6, 1.0)
    im["tanz"], im["q"] = np.hypot(np.tan(h), 0.65 / np.cos(h)), np.arctan2(np.tan(h), 0.65 / np.cos(h))
    c, D = design(im)
    V = kernels.cov(im["xy"], im["xy"], TRUE) + np.eye(2 * n) * TRUE.jitter[0] ** 2
    g = np.linalg.cholesky(V + 1e-14 * np.eye(2 * n)) @ rng.normal(size=2 * n)
    plate = rng.normal(0, 0.2, 2) + im["xy"] / TRUE.plate_scale @ rng.normal(0, 0.03, (2, 2))
    im["S"] = np.full((n, 1, 1), 0.003**2) * np.eye(2)
    im["u"] = D @ THETA[c] + plate + g.reshape(n, 2) + rng.normal(0, 0.003, (n, 2))
    return im


@pytest.fixture(scope="module")
def learned():
    rng = np.random.default_rng(5)
    images = [image(rng, i) for i in range(80)]
    start = replace(TRUE, amp=(0.03, 0.03), scale=(200.0, 200.0), jitter=(0.01, 0.01))
    return learn(images, design, 9, start, free=("amp", "scale", "jitter", "plate_sd"), n_hyper=40, rounds=2, robust=False), [image(rng, i) for i in range(60)]


def test_terms_are_recovered_within_their_errors(learned):
    inst = learned[0]
    err = np.sqrt(np.diag(inst.cov))
    assert np.sqrt(np.mean(((inst.theta - THETA) / err) ** 2)) < 1.8
    assert err[0] < 0.08 and abs(inst.theta[0] - 1) < 4 * err[0]  # the air is told apart from the optics
    assert np.allclose(inst.hyper.amp, TRUE.amp, rtol=0.35)


def test_new_images_are_tied_better_and_with_honest_errors(learned):
    inst, new = learned
    z, e, e0, rng = [], [], [], np.random.default_rng(1)
    for im in new:
        i = rng.permutation(len(im["k"]))
        a, b = i[:5], i[5:]
        take = lambda s, im=im: {k: (v[s] if k in ("xy", "k", "S", "u") else v) for k, v in im.items()}
        ref, target = take(a), take(b)
        mu, C = inst.predict(inst.tie(ref), target, target["S"])
        z.append(metrics.whiten(target["u"] - mu, C)), e.append(target["u"] - mu)
        e0.append(target["u"] - Tie(ref["xy"], ref["u"], ref["S"], inst.hyper, center=ref["center"]).predict(target["xy"])[0])
    z, e, e0 = (np.concatenate(x) for x in (z, e, e0))
    assert 0.9 < np.sqrt(np.mean(z**2)) < 1.1
    assert np.sqrt(np.mean(e**2)) < 0.75 * np.sqrt(np.mean(e0**2))
    assert inst.error(new[0]).max() < 0.004


def test_refraction_and_optics_are_degenerate_at_a_single_hour_angle():
    """Known limit: without a range of hour angles nothing can tell them apart, and the error says so."""
    rng, images = np.random.default_rng(2), []
    for i in range(20):
        im = image(rng, i)
        im["tanz"], im["q"] = 0.65, 0.0
        images.append(im)
    prior = (np.zeros(9), np.r_[1.0, np.full(8, np.inf)])
    theta, cov = shared_terms(images, design, TRUE, 9, prior=prior, resample=0)
    assert np.sqrt(cov[0, 0]) > 0.9
    again = Instrument(design, TRUE, theta, cov)
    assert again.mean(images[0]).shape == (40, 2)


def _part(im, s):
    return {k: (v[s] if k in ("xy", "k", "S", "u") else v) for k, v in im.items()}


def test_the_error_of_the_shared_terms_is_part_of_a_prediction():
    """An error of theta moves the reference stars and the new ones. What the tie does not absorb of it belongs in the covariance."""
    rng, h = np.random.default_rng(8), replace(TRUE, amp_spread=0.4)
    im, A = image(rng, 0), rng.normal(size=(9, 9))
    ref, target, cov = _part(im, slice(0, 6)), _part(im, slice(6, 14)), A @ A.T * 0.02**2
    inst = Instrument(design, h, THETA, cov)
    exact = Instrument(design, h, THETA)
    T = inst.tie(ref)
    (m, C), (m0, C0) = inst.predict(T, target), exact.predict(exact.tie(ref), target)
    assert np.allclose(m, m0) and (np.einsum("nii->n", C - C0) > 0).all()
    # by hand, for each amplitude of the distortion: how the prediction moves when theta does
    by_hand, step = np.zeros_like(C), 1e-4
    for w, s in zip(T.weights, T.states, strict=True):
        one = replace(h, amp=tuple(a * s.f for a in h.amp), amp_spread=0.0)
        at = lambda th, one=one: (lambda i: i.predict(i.tie(ref), target)[0])(Instrument(design, one, th))
        G = np.stack([(at(THETA + step * e) - at(THETA - step * e)) / (2 * step) for e in np.eye(9)], -1)
        by_hand += w * np.einsum("nap,pq,nbq->nab", G, cov, G)
    assert np.allclose(C - C0, by_hand, rtol=1e-5, atol=1e-12)
    with pytest.raises(ValueError, match="Instrument.tie"):
        inst.predict(Tie(ref["xy"], ref["u"], ref["S"], h), target)


def test_predictions_are_honest_when_few_images_taught_the_shared_terms():
    z, z0 = [], []
    for seed in range(80):
        rng = np.random.default_rng([3, seed])
        theta, cov = shared_terms([image(rng, i, 8) for i in range(4)], design, TRUE, 9, resample=0)
        for i in range(2):
            im = image(rng, i, 25)
            ref, target = _part(im, slice(0, 5)), _part(im, slice(5, None))
            for inst, out in ((Instrument(design, TRUE, theta, cov), z), (Instrument(design, TRUE, theta), z0)):
                mu, C = inst.predict(inst.tie(ref), target, target["S"])
                out.append(metrics.whiten(target["u"] - mu, C))
    ratio, ignored = (np.sqrt(np.mean(np.concatenate(x) ** 2)) for x in (z, z0))
    assert 0.92 < ratio < 1.08 and ignored > 1.2


def test_images_of_a_single_night_do_not_teach_without_error():
    """With one group every resampling is the same, which says nothing about the error. The formal one stays."""
    rng = np.random.default_rng(6)
    images = [dict(image(rng, i), group="a night") for i in range(12)]
    theta, cov = shared_terms(images, design, TRUE, 9)
    same, formal = shared_terms(images, design, TRUE, 9, resample=0)
    assert np.allclose(theta, same) and np.allclose(cov, formal) and (np.diag(cov) > 0).all()


def test_a_term_that_only_its_prior_knows_keeps_the_width_of_the_prior():
    """A shift that all images share cannot be told from the free shift of each. No resampling moves it, and yet it is not known."""
    def shifted(im):
        c, D = design(im)
        return np.r_[c, 9], np.concatenate([D, np.full((len(D), 2, 1), 1.0)], -1)

    rng = np.random.default_rng(7)
    images = [image(rng, i) for i in range(24)]
    prior = np.zeros(10), np.r_[np.full(9, np.inf), 0.05]
    _, cov = shared_terms(images, shifted, TRUE, 10, prior=prior)
    assert np.isclose(np.sqrt(cov[9, 9]), 0.05, rtol=0.05)
    # the terms that the images determine are not affected, and a prior is worth what it says also next to some information
    free = shared_terms(images, design, TRUE, 9)[1]
    assert np.allclose(np.diag(cov)[:9], np.diag(free), rtol=1e-3)
    _, tight = shared_terms(images, design, TRUE, 9, prior=(THETA, np.full(9, 1e-4)))
    assert np.allclose(np.sqrt(np.diag(tight)), 1e-4, rtol=0.05)
