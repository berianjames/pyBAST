"""The rings of the DECam detectors: known ones are found again, and taking them out moves a star the right way."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "decam"))
import rings


def made_up(rng, truth, stars=160, visits=80):
    rows = []
    for s in range(stars):
        ccd, place, home = (28, 35)[s % 2], rng.uniform([60, 60], [1980, 4030]), rng.normal(0, 20, 2)
        for _ in range(visits):
            xy, band, sd = place + rng.normal(0, 45, 2), "griz"[rng.integers(4)], 5.0
            u, v = home + rings.shift(xy[None], ccd, band, truth)[0] + rng.normal(0, sd, 2)
            rows.append(dict(star=f"s{s}", x=xy[0], y=xy[1], ccd=ccd, band=band, var=sd**2, u=u, v=v))
    return pd.DataFrame(rows)


def test_known_rings_are_found_again():
    rng = np.random.default_rng(3)
    wave = 6 * np.sin(rings.NODES / 25) * np.exp(-rings.NODES / 6000)
    truth = dict(centers=np.array([[-1000.0, 3100.0], [3100.0, 1000.0]]), radial=np.array([wave, -wave]), strength=np.array([1.2, 1.1, 1.0, 0.7]))
    T = made_up(rng, truth)
    found, _ = rings.fit(T, rounds=2)
    assert np.abs(found["centers"] - truth["centers"]).max() < 80
    assert np.allclose(found["strength"], truth["strength"], atol=0.12)
    new = made_up(rng, truth)
    # stars that had no part in the fit scatter less once the rings are taken out
    before, after = [], []
    for _, g in new.groupby("star"):
        r = g[["u", "v"]].to_numpy()
        s = np.concatenate([rings.shift(g[["x", "y"]].to_numpy()[[i]], c, b, found) for i, (c, b) in enumerate(zip(g.ccd, g.band, strict=True))])
        before.append(r.var(0).mean()), after.append((r - s).var(0).mean())
    noise = 25 * (1 - 1 / 80)
    assert np.mean(after) - noise < 0.4 * (np.mean(before) - noise)
    assert rings.gain(new, found) > 0


def test_shift_is_along_the_radius():
    r = dict(centers=np.array([[0.0, 0.0], [0.0, 0.0]]), radial=np.full((2, len(rings.NODES)), 5.0), strength=np.array([1.0, 1.0, 1.0, 0.5]))
    assert np.allclose(rings.shift([[300.0, 400.0]], 28, "g", r), [[3.0, 4.0]])
    assert np.allclose(rings.shift([[300.0, 400.0]], 35, "z", r), [[1.5, 2.0]])


def test_a_drift_of_the_pointing_is_measured_by_season():
    import check

    rng = np.random.default_rng(5)
    place = {(ccd, s): rng.uniform([300, 300], [1700, 3700]) for ccd in (28, 35) for s in range(40)}
    images, seen = [], []
    for year, dx, dy in ((2014, 0.0, 0.0), (2015, 40.0, -10.0), (2016, -20.0, 5.0)):
        for k in range(12):
            for ccd in (28, 35):
                e = f"{year}-{k}-{ccd}"
                images.append(dict(exposure=e, ccd=ccd, mjd=51544.5 + 365.25 * (year + 0.45 + 0.05 * k - 2000)))  # the season runs into the next year
                seen += [dict(exposure=e, star=s, x=place[ccd, s][0] + dx + rng.normal(0, 0.1), y=place[ccd, s][1] + dy + rng.normal(0, 0.1)) for s in rng.permutation(40)[:30]]
    found = check.pointing(pd.DataFrame(seen), pd.DataFrame(images))
    assert list(found) == ["2014", "2015", "2016"] and all(v["images"] == 24 for v in found.values())
    assert abs(found["2015"]["x"] - found["2016"]["x"] - 60) < 2 and abs(found["2015"]["y"] - found["2016"]["y"] + 15) < 2
