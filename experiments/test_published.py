"""What quoting the scatter of the reference stars does to the error of a tie: the formula of published/ties.py against simulated fits."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "published"))
import ties


@pytest.mark.parametrize("terms, stars", [(1, 36), (3, 10), (3, 25)])
def test_the_error_of_a_fit_from_its_scatter(terms, stars):
    rng = np.random.default_rng(0)
    scatter, actual = [], []
    for _ in range(4000):
        H = np.c_[np.ones(stars), rng.uniform(-1, 1, (stars, 2))][:, :terms]
        e = rng.normal(0, 20.0, stars)
        fit = H @ np.linalg.lstsq(H, e, rcond=None)[0]
        scatter.append(np.mean((e - fit) ** 2)), actual.append(np.mean(fit**2))
    r = dict(error_mas=np.sqrt(np.mean(scatter)), terms_per_axis=terms, stars=stars)
    assert ties.of_the_fit(r) == pytest.approx(np.sqrt(np.mean(actual)), rel=0.03)


def test_the_table_is_complete():
    rows = ties.read()
    assert len(rows) > 10
    for r in rows:
        assert r["arxiv"] and r["place"] and r["called"] and r["stars"] > (r["terms_per_axis"] or 3) and r["candidate"] in ("accepted", "not accepted", "none")
        assert r["years"] is None or 0 < r["years"] < 30
    assert ties.year("2012-03-31") == pytest.approx(2012.25, abs=0.01) and ties.year("2000") == 2000.5
