"""What an instrument and the air do to every image alike, learned from many images at once, and then a prior for the next one.

The offsets of image t are

    u_t = D_t theta + H beta_t + g_t + noise

theta is common to all images: the fixed distortion of each detector, the shift of blue against red stars by the optics, the refraction by
the atmosphere. D_t is known for every star, from its place on the detector, its spectrum and the direction of the zenith. The plate terms
beta_t and the distortion g_t are the image's own; only their statistics are common, and those are the hyperparameters. Both are learned
here together. Given the hyperparameters, theta is the generalised least-squares solution with every image's beta_t and g_t integrated
out; given theta, the hyperparameters maximise the marginal likelihood of what is left.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
from scipy.linalg import solve_triangular

from .hyper import fit_hyper
from .tie import Tie

FREE = ("amp", "scale", "jitter", "amp_spread", "err_scale", "plate_sd", "plate_cov")


class Instrument:
    """A prior for the images of one instrument.

    design   function that takes an image and returns (which of the shared terms it involves, their values (N, 2, p) for its stars)
    hyper    Hyper, the statistics of what differs from image to image
    theta    the shared terms; cov their covariance, None if they are to be taken as exact

    An image is a dict with xy (N, 2), u (N, 2), S (N, 2, 2), optionally center and extra as for Tie, group (images that share their errors, a
    night say), and whatever ``design`` needs.
    """

    def __init__(self, design, hyper, theta, cov=None):
        self.design, self.hyper, self.theta, self.cov = design, hyper, np.asarray(theta, float), cov

    def mean(self, image):
        """Offsets (N, 2) expected from the shared terms alone."""
        c, D = self.design(image)
        return D @ self.theta[c]

    def error(self, image):
        """Standard deviation (N, 2) that the uncertainty of the shared terms adds."""
        c, D = self.design(image)
        return np.sqrt(np.einsum("nap,pq,naq->na", D, self.cov[np.ix_(c, c)], D))

    def tie(self, image, **kw):
        """A tie of what the shared terms leave over. By itself it knows nothing of their error, which :meth:`predict` adds."""
        t = Tie(image["xy"], image["u"] - self.mean(image), image["S"], self.hyper, center=image.get("center"), extra=image.get("extra"), **kw)
        t.shared = self.design(image)
        return t

    def predict(self, tie, image, S=None):
        """Offsets of the stars of ``image`` (whose u is not needed) and their covariance, given a tie of the same exposure made by :meth:`tie`.

        If the shared terms are off, so are the reference stars and the new ones. What the tie does not take up of that is part of the covariance."""
        mu, C = tie.predict(image["xy"], S, extra=image.get("extra"))
        if self.cov is not None:
            if not hasattr(tie, "shared"):
                raise ValueError("the error of the shared terms depends on the reference stars too: make the tie with Instrument.tie")
            every = lambda c, D: D @ np.eye(len(self.theta))[c]
            G = every(*self.design(image)) - tie.response(image["xy"], every(*tie.shared), extra=image.get("extra"))
            C = C + np.einsum("s,snap,pq,snbq->nab", tie.weights, G, self.cov, G, optimize=True)
        return mu + self.mean(image), C


def _normal(args):
    """What one image says about the shared terms once its own plate terms and distortion are integrated out."""
    im, design, h, theta = args
    c, D = design(im)
    tie = Tie(im["xy"], im["u"] - D @ theta[c], im["S"], h, center=im.get("center"), extra=im.get("extra"))
    s = tie.states[int(np.argmax(tie.weights))]
    X = solve_triangular(s.L, np.c_[D.reshape(2 * tie.n, -1), np.ravel(im["u"])], lower=True, check_finite=False)
    T = solve_triangular(s.R, s.Hw.T @ X, lower=True, check_finite=False)
    A = X.T @ X - T.T @ T
    return c, A[:-1, :-1], A[:-1, -1]


def shared_terms(images, design, hyper, n_terms, theta=None, prior=None, pool=map, resample=400, seed=0):
    """theta and its covariance, given the hyperparameters.

    Which stars are bad is judged after taking out the terms ``theta``. Without them a first solution serves for that, since a large distortion
    would make good stars look bad. prior = (mean, sd) of the terms, sd = inf where there is none. The covariance comes from resampling the
    images' groups, which also counts errors that are common to a group, and from the width of the prior, as far as the images do not replace it.
    Without groups, or with all images in one, it is the formal one.
    """
    if theta is None:
        theta = shared_terms(images, design, hyper, n_terms, np.zeros(n_terms), prior, pool, resample=0)[0]
    mean, sd = (np.broadcast_to(np.asarray(x, float), (n_terms,)) for x in (prior or (0.0, np.inf)))
    P0 = np.where(np.isinf(sd), 0.0, 1 / np.where(np.isinf(sd), 1.0, sd) ** 2)
    names = [im.get("group", i) for i, im in enumerate(images)]
    g = {k: i for i, k in enumerate(dict.fromkeys(names))}
    M, v = np.zeros((len(g), n_terms, n_terms)), np.zeros((len(g), n_terms))
    for k, (c, A, b) in zip(names, pool(_normal, [(im, design, hyper, theta) for im in images]), strict=True):
        M[g[k]][np.ix_(c, c)] += A
        v[g[k]][c] += b
    A = M.sum(0) + np.diag(P0)
    out, cov = np.linalg.solve(A, v.sum(0) + P0 * mean), np.linalg.inv(A)
    if resample and 1 < len(g) < len(images):
        rng, draws = np.random.default_rng(seed), []
        for _ in range(resample):
            w = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g)).astype(float)
            draws.append(np.linalg.lstsq(np.tensordot(w, M, 1) + np.diag(P0), w @ v + P0 * mean, rcond=None)[0])
        # the draws differ by what the images say. What the prior says is the same in all of them; its error is the second part, and the formal covariance
        # is the sum of the two if the images scatter as they should
        cov = np.cov(np.array(draws).T).reshape(n_terms, n_terms) + (cov * P0) @ cov
    return out, cov


def learn(images, design, n_terms, start, free=FREE, prior=None, n_hyper=160, rounds=3, workers=1, seed=0, **kw):
    """Learn an Instrument. The shared terms use every image; the hyperparameters, which take longer, a random ``n_hyper`` of them.

    The first rounds only need to bring the two into agreement and use a quarter of that. ``kw`` goes to fit_hyper.
    """
    from multiprocessing import Pool

    order = np.random.default_rng(seed).permutation(len(images))
    h, theta = start, np.zeros(n_terms)
    with Pool(workers) if workers > 1 else nullcontext() as p:
        run = (lambda f, x: p.map(f, x, chunksize=max(1, len(x) // (8 * workers)))) if workers > 1 else map
        for r in range(rounds):
            theta, _ = shared_terms(images, design, h, n_terms, theta, prior, run, resample=0)
            some = [images[i] for i in np.sort(order[: n_hyper if r == rounds - 1 else max(n_hyper // 4, min(20, len(images)))])]
            inst = Instrument(design, h, theta)
            h = fit_hyper([(im["xy"], im["u"] - inst.mean(im), im["S"], im.get("center"), im.get("extra")) for im in some], h, free, workers=workers, **kw).hyper
        theta, cov = shared_terms(images, design, h, n_terms, theta, prior, run, seed=seed)
    return Instrument(design, h, theta, cov)
