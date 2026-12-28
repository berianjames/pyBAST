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
