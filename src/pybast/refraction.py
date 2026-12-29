"""Differential chromatic refraction: where the atmosphere puts a star of a given spectrum.

The atmosphere lifts every star toward the zenith by (n - 1) tan z, and n is larger in the blue. Stars of different color in one image are
therefore displaced against each other along the direction to the zenith. Given the spectrum, the passband and the pointing this is known:

    shift = k_star * tan z * (sin q, cos q)        k_star = <n - 1> over the photons detected, q the parallactic angle

k is called the chromatic coordinate here, in mas at tan z = 1. Only its differences between stars matter.
"""

from __future__ import annotations

import numpy as np

RAD = 180 / np.pi * 3600e3  # mas per radian


def refractivity(wave, pressure=780.0, temperature=10.0, vapor=5.0):
    """n - 1 of air. ``wave`` in nm (vacuum), pressure and water-vapor pressure in hPa, temperature in Celsius. Filippenko (1982)."""
    s = (1e3 / np.asarray(wave, float)) ** 2
    n = 64.328 + 29498.1 / (146 - s) + 255.4 / (41 - s)
    p, f = pressure * 0.750062, vapor * 0.750062  # mm Hg
    n = n * p * (1 + (1.049 - 0.0157 * temperature) * 1e-6 * p) / (720.883 * (1 + 0.003661 * temperature))
    return 1e-6 * (n - f * (0.0624 - 0.000680 * s) / (1 + 0.003661 * temperature))


def chromatic_coordinate(wave, flux, throughput, **air):
    """Photon-weighted mean refraction, mas at tan z = 1.

    wave (W,) nm on an even grid; flux (..., W) per unit wavelength in energy units; throughput (W,) or (B, W) for several bands, in photons.
    The atmosphere belongs in the throughput. Returns (...,) or (..., B).
    """
    w = np.asarray(wave, float)
    t = np.asarray(throughput, float) * w  # energy to photons
    f = np.asarray(flux, float)
    return RAD * np.einsum("...w,...w->...", f[..., None, :] * t, np.broadcast_to(refractivity(w, **air), t.shape))[()] / np.einsum("...w,...w->...", f[..., None, :], t) if t.ndim == 2 else RAD * (f * t) @ refractivity(w, **air) / (f @ t)


def sidereal_time(mjd, longitude):
    """Local mean sidereal time in degrees; mjd in UTC, longitude in degrees east. Good to a few seconds of time."""
    d = np.asarray(mjd, float) - 51544.5
    return (280.46061837 + 360.98564736629 * d + longitude) % 360


def zenith(ra, dec, mjd, latitude, longitude):
    """Tangent of the zenith distance, and parallactic angle (radians, from north through east) of the direction to the zenith.

    ra, dec in degrees of J2000 are moved to the equinox of date with the rates of precession, which is enough for this purpose.
    """
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    yr = (np.asarray(mjd, float) - 51544.5) / 365.25
    a, d = np.radians(ra), np.radians(dec)
    ra = ra + yr * (3.0750 + 1.33621 * np.sin(a) * np.tan(d)) * 15 / 3600
    dec = dec + yr * 20.0431 * np.cos(a) / 3600
    h, d, p = np.radians(sidereal_time(mjd, longitude) - ra), np.radians(dec), np.radians(latitude)
    cz = np.sin(p) * np.sin(d) + np.cos(p) * np.cos(d) * np.cos(h)
    q = np.arctan2(np.sin(h) * np.cos(p), np.sin(p) * np.cos(d) - np.cos(p) * np.sin(d) * np.cos(h))
    # q is positive when the star is west of the meridian; the zenith then lies to its north-east, as seen on the sky with east positive
    return np.sqrt(1 - cz**2) / cz, q


def toward_zenith(tanz, q):
    """The vector (east, north) by which one unit of chromatic coordinate displaces a star."""
    return np.stack([np.asarray(tanz) * np.sin(q), np.asarray(tanz) * np.cos(q)], -1)


def shift(k, tanz, q):
    """Offsets reference minus measured (N, 2), in arcsec, that refraction causes for stars of chromatic coordinate k (mas)."""
    return -1e-3 * np.asarray(k, float)[:, None] * toward_zenith(tanz, q)
