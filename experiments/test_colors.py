import colors
import numpy as np

from pybast import Hyper


def _frames(rng, frames=30, stars=20, own=0.010, noise=0.002):
    """The same few stars in every frame, each with an offset of its own that never changes."""
    p, off, color = rng.uniform(-200, 200, (stars, 2)), rng.normal(0, own, (stars, 2)), rng.uniform(0.8, 1.9, stars)
    S = np.tile(np.eye(2) * (own**2 + noise**2), (stars, 1, 1)) * 0.5
    return [dict(p=p, u=off + rng.normal(0, noise, (stars, 2)) + rng.normal(0, 0.1, 2), S=S, extra=np.zeros((stars, 0)), color=color, star=np.arange(stars), field=i, center=np.zeros(2), q=0.3, tanz=0.7) for i in range(frames)]


def test_errors_that_belong_to_the_stars_are_seen_only_when_stars_are_resampled():
    h = Hyper(amp=(1e-6, 1e-6), jitter=(0.007, 0.007), plate_sd=(float("inf"),))
    out = [[colors.score({"a": _frames(np.random.default_rng(s))}, {"a": h}, 2, reps=1, ns=(8,), stars_too=t)["table"]["a"]["middle"][8] for s in range(8)] for t in (False, True)]
    truth = np.std([r["rms"] for r in out[0]], ddof=1)
    frames_only, both = (np.mean([r["rms_se"] for r in v]) for v in out)
    assert frames_only < 0.5 * truth and 0.6 * truth < both < 1.7 * truth
