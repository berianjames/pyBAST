"""The statistics of the few-star test, on residuals whose answers are known.   python -m pytest experiments/test_fewstar.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fewstar


def _results(rng, scale=1.0, per_star=0.0, fields=40, stars=12, reps=4, sd=0.01, same_stars=True):
    """Fake output of _score_frame at N = 5: errors are ``scale`` times larger than predicted, plus an offset that belongs to the star."""
    offset = rng.normal(size=(stars, 2)) * per_star * sd
    out = []
    for f in range(fields):
        if not same_stars:
            offset = rng.normal(size=(stars, 2)) * per_star * sd
        star = np.tile(np.arange(stars), reps) + (0 if same_stars else 1000 * f)
        n = len(star)
        e = scale * sd * rng.normal(size=(n, 2)) + np.tile(offset, (reps, 1))
        C = np.tile(np.eye(2) * sd**2, (n, 1, 1))
        out.append((f, 5, {"m": (e, C, C / 25, star, np.repeat(np.arange(reps), stars))}))
    return out


def test_ratio_and_rms_are_recovered():
    r = fewstar.summarise(_results(np.random.default_rng(1), scale=1.5), ["m"])["m"][5]
    assert abs(r["ratio"] - 1.5) < 4 * r["ratio_se"] and abs(r["rms"] - 15.0) < 4 * r["rms_se"]
    assert abs(r["ratio_median"] - 1.5) < 0.06 and abs(r["rms_median"] - 15.0) < 0.5
    assert abs(r["cov68"] - 0.495) < 0.03  # a unit interval holds this much of a normal of width 1.5
    assert 0.02 < r["worst_z"] < 0.07  # for normal errors the worst 1% of pairs carry about 5% of the sum of squares


def test_standard_errors_match_the_scatter_of_repeated_experiments():
    runs = [fewstar.summarise(_results(np.random.default_rng(s), same_stars=False), ["m"])["m"][5] for s in range(60)]
    assert 0.7 < np.mean([r["ratio_se"] for r in runs]) / np.std([r["ratio"] for r in runs]) < 1.4


def test_resampling_stars_is_needed_when_they_repeat():
    """With offsets that belong to the stars, the number of nights says little; the scatter between sets of stars is what matters."""
    runs = [fewstar.summarise(_results(np.random.default_rng(s), per_star=1.0), ["m"], stars_too=True)["m"][5] for s in range(60)]
    nights = [fewstar.summarise(_results(np.random.default_rng(s), per_star=1.0), ["m"])["m"][5] for s in range(10)]
    truth = np.std([r["ratio"] for r in runs])
    assert 0.6 < np.mean([r["ratio_se"] for r in runs]) / truth < 1.4
    assert np.mean([r["ratio_se"] for r in nights]) < 0.4 * truth


def test_pooling_two_halves_equals_scoring_them_together():
    a, b = _results(np.random.default_rng(3), fields=20), _results(np.random.default_rng(4), scale=1.3, fields=20)
    b = [(f + 100, n, o) for f, n, o in b]
    both = fewstar.summarise(a + b, ["m"])["m"][5]
    info = dict(frames=1, stars=1, detections=1, fields=1, blunders=0.0)
    halves = [{"info": info, "m": {"5": fewstar.summarise(x, ["m"])["m"][5]}} for x in (a, b)]
    p = fewstar.pool(halves)["m"]["5"]
    assert np.isclose(p["ratio"], both["ratio"]) and np.isclose(p["rms"], both["rms"]) and np.isclose(p["cov68"], both["cov68"]) and p["n"] == both["n"]
