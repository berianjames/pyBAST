import numpy as np
from astropy.table import Table

from pybast import geometry
from pybast.cli import main


def test_command_line(tmp_path):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 2000, (2, 15))
    ra, dec = geometry.deproject(np.c_[-0.3 * x, 0.3 * y], 200.0, 10.0)
    t = Table(dict(x=x, y=y, sx=np.full(15, 0.02), sy=np.full(15, 0.02), ra=ra, dec=dec))
    for k in ("parallax", "pmra", "pmdec"):
        t[k] = 0.0
    for k in ("ra", "dec", "parallax", "pmra", "pmdec"):
        t[k + "_error"] = 0.05
    t.write(tmp_path / "stars.csv")
    Table(dict(x=[1000.0], y=[1000.0])).write(tmp_path / "targets.csv")
    assert main([str(tmp_path / "stars.csv"), str(tmp_path / "targets.csv"), "--mjd", "57388.5", "--out", str(tmp_path / "out.csv")]) == 0
    o = Table.read(tmp_path / "out.csv")
    r, d = geometry.deproject(np.array([[-300.0, 300.0]]), 200.0, 10.0)
    assert abs(o["ra"][0] - r[0]) * 3600 < 0.05 and abs(o["dec"][0] - d[0]) * 3600 < 0.05 and 0 < o["err_east_mas"][0] < 60


def test_hyperparameters_survive_a_json_file(tmp_path):
    import json
    from dataclasses import asdict

    from pybast import Hyper
    from pybast.cli import _hyper

    h = Hyper(plate_sd=(float("inf"), 0.03), plate_cov=tuple(tuple(1e-3 * (i == j) for j in range(4)) for i in range(4)), extra_sd=(0.1, 0.2))
    (tmp_path / "h.json").write_text(json.dumps(asdict(h)))
    assert _hyper(tmp_path / "h.json") == h and hash(_hyper(tmp_path / "h.json"))
