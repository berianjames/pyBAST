"""Galaxies in a stack: integrating out their places is the same as solving for them."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "decam"))
import galaxies as G
from stacks import EPOCH, effective

from pybast import Hyper, geometry
from pybast.joint import Exposure, normal_equations


def small_stack(rng, stars=9, objects=12, visits=14):
    """A few stars that move and objects that do not, in exposures with an affine error and a distortion of their own."""
    n = stars + objects
    ra, dec = 10 + rng.uniform(-0.05, 0.05, n), rng.uniform(-0.05, 0.05, n)
    truth = np.zeros((n, 5))
    truth[:, :2] = rng.normal(0, 30, (n, 2))
    truth[:stars, 3:] = rng.normal(0, 15, (stars, 2))
    h = Hyper(amp=(0.01, 0.01), scale=(150.0, 150.0), jitter=(0.003, 0.003), extra_sd=(0.01,))
    p0, ex = geometry.project(ra, dec, 10.0, 0.0), []
    for i in range(visits):
        mjd = EPOCH + 365.25 * rng.uniform(-3, 3)
        A = geometry.motion_design(ra, dec, np.full(n, mjd), EPOCH)
        y = np.einsum("nij,nj->ni", A, truth) / 1e3 + rng.normal(0, 0.05, 2) + p0 @ rng.normal(0, 1e-4, (2, 2)) + rng.normal(0, 0.01, (n, 2))
        k = rng.random(n) < 0.9
        ex.append(dict(star=np.flatnonzero(k), p=p0[k], y=y[k], S=np.tile(np.eye(2) * 0.01**2, (k.sum(), 1, 1)), extra=np.zeros((k.sum(), 1)), mjd=mjd, block=i, group=i % 3, drop=np.zeros(k.sum(), bool)))
    return ra, dec, truth, h, ex


def test_places_of_galaxies_are_integrated_out_exactly():
    rng = np.random.default_rng(1)
    ra, dec, truth, h, ex = small_stack(rng)
    n, stars = len(ra), 9
    N, scale, block_sd, amps = SimpleNamespace(season=lambda b: 0.5 * b), rng.uniform(0.8, 1.5, n), np.full(n, 2.0), np.ones(len(ex))
    eq = G.equations(dict(r=np.zeros(stars), h=h), ex, amps, N, scale, block_sd, ra, dec, threads=2)
    # the same with every object in the equations: those that do not move have no offset between seasons, no parallax and no motion
    used, hh = effective(ex, h, scale, block_sd)
    sd = np.where(np.arange(n) < stars, N.season(block_sd), 1e-4)
    full = normal_equations(ra, dec, [Exposure(e["star"], e["p"], e["y"], e["S"], e["mjd"], hh, group=e["group"], extra=e["extra"]) for e in used], EPOCH, threads=2, group_sd=sd).reduced()
    P = np.array([1 / G.PLACE**2, 1 / G.PLACE**2, 1e10, 1e10, 1e10])
    rest = np.arange(5 * stars, 5 * n)
    L = full.info.copy()
    L[rest, rest] += np.tile(P, n - stars)
    a, C = np.arange(5 * stars), np.linalg.inv(L[np.ix_(rest, rest)])
    info, rhs = L[np.ix_(a, a)] - L[np.ix_(a, rest)] @ C @ L[np.ix_(rest, a)], full.rhs[a] - L[np.ix_(a, rest)] @ C @ full.rhs[rest]
    assert np.allclose(eq.info, info, atol=1e-5 * np.abs(info).max(), rtol=1e-4) and np.allclose(eq.rhs, rhs, atol=1e-5 * np.abs(rhs).max(), rtol=1e-4)


def test_galaxies_hold_the_frame():
    rng = np.random.default_rng(2)
    ra, dec, truth, h, ex = small_stack(rng, visits=25)
    n, stars = len(ra), 9
    N, one = SimpleNamespace(season=lambda b: 0.0 * b), np.ones(n)
    prior = np.eye(5 * stars) / np.tile([300.0, 300, 10, 100, 100], stars) ** 2  # nothing is known about the stars

    def motions(exposures):
        eq = G.equations(dict(r=np.zeros(stars), h=h), exposures, np.ones(len(exposures)), N, one, 0.0 * one, ra, dec, threads=2)
        C = np.linalg.inv(eq.info + prior)
        return (C @ eq.rhs).reshape(stars, 5)[:, 3:], np.sqrt(np.diag(C)).reshape(stars, 5)[:, 3:]

    par, sd = motions(ex)
    assert np.sqrt(np.mean(((par - truth[:stars, 3:]) / sd) ** 2)) < 1.6
    only = [dict(e, **{c: e[c][e["star"] < stars] for c in ("star", "p", "y", "S", "extra", "drop")}) for e in ex]
    assert np.median(motions(only)[1]) > 10 * np.median(sd)  # without them the motions are relative: the mean motion of the stars is anybody's guess
