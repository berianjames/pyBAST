import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time

from pybast import geometry as g


def test_project_round_trip():
    rng = np.random.default_rng(0)
    ra, dec = 359.9 + rng.uniform(-0.5, 0.5, 50), -45 + rng.uniform(-0.5, 0.5, 50)
    r, d = g.deproject(g.project(ra, dec, 359.95, -45.1), 359.95, -45.1)
    assert np.allclose((r - ra + 180) % 360 - 180, 0, atol=1e-11) and np.allclose(d, dec, atol=1e-11)


def test_project_axes_and_units():
    xy = g.project([10.0 + 1 / 3600 / np.cos(np.radians(60)), 10.0], [60.0, 60.0 + 1 / 3600], 10.0, 60.0)
    assert np.allclose(xy, [[1, 0], [0, 1]], atol=1e-4)


def test_parallax_factors_match_a_star_at_finite_distance():
    ra, dec, mjd = 123.4, -34.5, 58000.0
    s = SkyCoord(ra * u.deg, dec * u.deg).cartesian.xyz.value
    e = get_body_barycentric("earth", Time(mjd, format="mjd", scale="tdb"), ephemeris="builtin").xyz.to_value("au")
    plx = 0.1 / g.ARCSEC  # 100 mas in radians = 1/distance in au
    v = s - e * plx
    v /= np.linalg.norm(v)
    ra1, dec1 = np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))
    shift = np.array([(ra1 - ra) * np.cos(np.radians(dec)), dec1 - dec]) * 3600
    assert np.allclose(g.parallax_factors(ra, dec, mjd) * 0.1, shift, atol=2e-6)


def _ref(n, rng):
    sd = dict(ra=0.3, dec=0.2, parallax=0.4, pmra=0.5, pmdec=0.3)
    ref = dict(ra=100 + rng.uniform(-0.2, 0.2, n), dec=-30 + rng.uniform(-0.2, 0.2, n), parallax=rng.uniform(0, 20, n), pmra=rng.normal(0, 200, n), pmdec=rng.normal(0, 200, n))
    ref.update({k + "_error": np.full(n, v) for k, v in sd.items()})
    ref.update(ra_pmra_corr=np.full(n, 0.5), pmra_pmdec_corr=np.full(n, -0.4))
    return ref


def test_at_epoch_matches_astropy_space_motion():
    rng = np.random.default_rng(1)
    ref = _ref(20, rng)
    ref["parallax"] = np.zeros(20)
    mjd = g.MJD_J2016 - 12 * 365.25
    xy, _ = g.at_epoch(ref, mjd, 100, -30)
    c = SkyCoord(ref["ra"] * u.deg, ref["dec"] * u.deg, pm_ra_cosdec=ref["pmra"] * u.mas / u.yr, pm_dec=ref["pmdec"] * u.mas / u.yr, obstime=Time(g.MJD_J2016, format="mjd"), distance=1 * u.kpc)
    c = c.apply_space_motion(new_obstime=Time(mjd, format="mjd"))
    assert np.allclose(xy, g.project(c.ra.deg, c.dec.deg, 100, -30), atol=2e-4)  # arcsec; second-order terms only


def test_at_epoch_covariance_matches_monte_carlo():
    rng = np.random.default_rng(2)
    ref = _ref(1, rng)
    mjd = g.MJD_J2016 - 10 * 365.25
    _, S = g.at_epoch(ref, mjd, 100, -30)
    d = rng.multivariate_normal(np.zeros(5), g.gaia_covariance(ref)[0], 40000)
    many = {k: np.full(40000, v[0]) for k, v in ref.items()}
    many["ra"] = many["ra"] + d[:, 0] / 3.6e6 / np.cos(np.radians(ref["dec"][0]))
    many["dec"] = many["dec"] + d[:, 1] / 3.6e6
    for i, k in enumerate(("parallax", "pmra", "pmdec")):
        many[k] = many[k] + d[:, 2 + i]
    xy, _ = g.at_epoch({k: v for k, v in many.items()}, mjd, 100, -30)
    assert np.allclose(np.cov(xy.T), S[0], rtol=0.05, atol=2e-7)


def test_missing_motions_get_a_wide_prior():
    ref = _ref(2, np.random.default_rng(3))
    ref["pmra"][1] = ref["pmra_error"][1] = np.nan
    _, S = g.at_epoch(ref, g.MJD_J2016 - 3652.5, 100, -30)
    assert np.isfinite(S).all() and S[1, 0, 0] > 100 * S[0, 0, 0]


def test_the_catalogue_says_at_which_epoch_its_positions_hold():
    """Gaia DR3 gives positions at J2016.0 and DR4 at J2017.5. Taking one for the other moves a star by 1.5 years of proper motion."""
    ref = dict(ra=np.array([10.0]), dec=np.array([0.0]), parallax=np.zeros(1), pmra=np.array([100.0]), pmdec=np.zeros(1), **{f"{k}_error": np.full(1, 0.1) for k in ("ra", "dec", "parallax", "pmra", "pmdec")})
    at = lambda r, year: 1e3 * g.at_epoch(r, 51544.5 + (year - 2000) * 365.25, 10.0, 0.0)[0][0, 0]
    assert np.isclose(at(ref, 2016.0), 0.0, atol=1e-6) and np.isclose(at(ref, 2006.0), -1000.0, atol=1e-3)
    dr4 = dict(ref, ref_epoch=np.array([2017.5]))
    assert np.isclose(at(dr4, 2017.5), 0.0, atol=1e-6) and np.isclose(at(dr4, 2006.0), -1150.0, atol=1e-3)
    assert np.isclose(g.reference_mjd(dr4)[0], g.MJD_J2017_5)


@pytest.mark.parametrize("ra0, dec0", [(0, -1), (200, 60), (37, 89.99), (200, -89.95), (0, 90)])
def test_the_projection_can_be_undone_anywhere(ra0, dec0):
    """Also for stars on the far side of a pole that lies in the field, whose right ascension differs by 180 degrees."""
    xy = np.random.default_rng(1).uniform(-900, 900, (500, 2))
    ra, dec = g.deproject(xy, ra0, dec0)
    assert np.allclose(g.project(ra, dec, ra0, dec0), xy, atol=1e-8) and np.abs(dec).max() <= 90
