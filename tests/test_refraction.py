import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.time import Time

from pybast import refraction as R

APO = (32.7803, -105.8203)


def test_refractivity_agrees_with_an_independent_formula():
    """Ciddor (1996), dry air at 15 C and 1013.25 hPa, 450 ppm of CO2."""
    w = np.linspace(350, 1000, 40)
    s = (1e3 / w) ** 2
    ciddor = 1e-8 * (5792105 / (238.0185 - s) + 167917 / (57.362 - s))
    ours = R.refractivity(w, pressure=1013.25, temperature=15.0, vapor=0.0)
    assert np.allclose(ours, ciddor, rtol=3e-4)
    # what matters is the difference between wavelengths: the two agree to 0.3% of it, or 0.4 mas
    assert np.allclose(ours - ours[-1], ciddor - ciddor[-1], rtol=3e-3, atol=2e-9)


def test_density_scaling():
    a, b = R.refractivity(600.0, pressure=720.0, temperature=5.0, vapor=0.0), R.refractivity(600.0, pressure=1013.25, temperature=15.0, vapor=0.0)
    assert np.isclose(a / b, (720.0 / 278.15) / (1013.25 / 288.15), rtol=1e-3)


def test_zenith_agrees_with_astropy():
    here = EarthLocation(lat=APO[0] * u.deg, lon=APO[1] * u.deg, height=2788 * u.m)
    rng = np.random.default_rng(0)
    ra, dec = rng.uniform(0, 360, 60), rng.uniform(-20, 60, 60)
    mjd = 52000 + rng.uniform(0, 3000, 60)
    t = Time(mjd, format="mjd")
    frame = AltAz(obstime=t, location=here)
    c = SkyCoord(ra * u.deg, dec * u.deg)
    aa = c.transform_to(frame)
    k = aa.alt.deg > 25
    tanz, q = R.zenith(ra, dec, mjd, *APO)
    assert np.allclose(tanz[k], np.tan(np.radians(90 - aa.alt.deg[k])), rtol=2e-3)
    zen = SkyCoord(alt=np.full(60, 90.0) * u.deg, az=np.zeros(60) * u.deg, frame=frame).icrs
    want = c.position_angle(zen).rad
    assert np.all(np.abs(np.angle(np.exp(1j * (q - want))))[k] < 0.01)


def test_blue_stars_are_lifted_more():
    w = np.arange(400.0, 900.0, 2.0)
    band = ((w > 550) & (w < 700)).astype(float)
    blue, red = (w / 600) ** -4.0, (w / 600) ** 3.0
    k = R.chromatic_coordinate(w, np.array([blue, red]), band, pressure=725.0)
    assert 10 < k[0] - k[1] < 60
    two = R.chromatic_coordinate(w, np.array([blue, red]), np.array([band, np.roll(band, -50)]), pressure=725.0)
    assert two.shape == (2, 2) and np.allclose(two[:, 0], k) and np.all(two[:, 1] > two[:, 0])  # a bluer band is refracted more
    assert np.allclose(R.toward_zenith(1.0, 0.0), [0, 1]) and np.allclose(R.toward_zenith(2.0, np.pi / 2), [2, 0])
