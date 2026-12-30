"""Sky geometry: tangent plane, parallax factors, and moving a reference catalogue to an epoch with its covariance."""

from __future__ import annotations

import numpy as np

ARCSEC = 206264.80624709636
JYEAR = 365.25
MJD_J2016 = 57388.5  # Gaia DR3 reference epoch (TCB vs UTC is far below what matters here)
MJD_J2017_5 = 57936.375  # Gaia DR4 reference epoch


def project(ra, dec, ra0, dec0):
    """Gnomonic projection. Degrees in, arcsec out: columns are xi (east) and eta (north)."""
    a, d, a0, d0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c
    return np.stack([xi, eta], -1) * ARCSEC


def deproject(xy, ra0, dec0):
    """Inverse of :func:`project`; returns (ra, dec) in degrees."""
    xi, eta = np.moveaxis(np.asarray(xy, float), -1, 0) / ARCSEC
    a0, d0 = np.radians(ra0), np.radians(dec0)
    den = np.cos(d0) - eta * np.sin(d0)
    ra = a0 + np.arctan2(xi, den)
    dec = np.arctan2(np.sin(d0) + eta * np.cos(d0), np.hypot(xi, den))  # den is negative beyond a pole
    return np.degrees(ra) % 360.0, np.degrees(dec)


def middle(ra, dec):
    """(ra, dec) in degrees of the mean direction of these stars, also where right ascension begins again at 0 and at a pole."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    x, y, z = np.mean(np.cos(d) * np.cos(a)), np.mean(np.cos(d) * np.sin(a)), np.mean(np.sin(d))
    return float(np.degrees(np.arctan2(y, x)) % 360.0), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def parallax_factors(ra, dec, mjd):
    """Displacement (east, north) per unit parallax. Broadcasts ``mjd[:, None]`` against star arrays."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time

    t = np.asarray(mjd, float)
    # TDB instead of UTC: a minute's difference moves the Earth by 1e-5 au, and no leap-second table is needed for future dates
    b = get_body_barycentric("earth", Time(t.ravel(), format="mjd", scale="tdb"), ephemeris="builtin").xyz.to_value("au")
    x, y, z = b.reshape((3,) + t.shape)
    a, d = np.radians(ra), np.radians(dec)
    east = x * np.sin(a) - y * np.cos(a)
    north = (x * np.cos(a) + y * np.sin(a)) * np.sin(d) - z * np.cos(d)
    return np.stack(np.broadcast_arrays(east, north), -1)


def motion_design(ra, dec, mjd, mjd0=MJD_J2016):
    """(..., 2, 5) design matrix for (d_east, d_north, parallax, pm_east, pm_north) in mas and mas/yr."""
    f = parallax_factors(ra, dec, mjd)
    dt = np.broadcast_to((np.asarray(mjd, float) - mjd0) / JYEAR, f.shape[:-1])
    A = np.zeros(f.shape[:-1] + (2, 5))
    A[..., 0, 0] = A[..., 1, 1] = 1.0
    A[..., :, 2] = f
    A[..., 0, 3] = A[..., 1, 4] = dt
    return A


_CORR = [("ra", "dec"), ("ra", "parallax"), ("ra", "pmra"), ("ra", "pmdec"), ("dec", "parallax"), ("dec", "pmra"),
         ("dec", "pmdec"), ("parallax", "pmra"), ("parallax", "pmdec"), ("pmra", "pmdec")]
_PAR = ["ra", "dec", "parallax", "pmra", "pmdec"]


def _names(ref):
    """Column names of a mapping, pandas or astropy table, or structured array."""
    for a in ("colnames", "columns"):
        if hasattr(ref, a):
            return set(getattr(ref, a))
    return set(ref.dtype.names) if getattr(getattr(ref, "dtype", None), "names", None) else set(ref.keys())


def gaia_covariance(ref):
    """(N, 5, 5) covariance in mas and mas/yr from Gaia columns. Missing motions get a wide prior (1 mas, 10 mas/yr)."""
    n, names = len(ref["ra"]), _names(ref)
    sd = np.stack([np.asarray(ref[p + "_error"], float) for p in _PAR], -1)
    wide = np.array([np.nan, np.nan, 1.0, 10.0, 10.0])
    missing = ~np.isfinite(sd)
    sd = np.where(missing, wide, sd)
    C = np.zeros((n, 5, 5))
    C[:, range(5), range(5)] = 1.0
    for p, q in _CORR:
        i, j = _PAR.index(p), _PAR.index(q)
        r = np.nan_to_num(np.asarray(ref[f"{p}_{q}_corr"], float)) if f"{p}_{q}_corr" in names else np.zeros(n)
        C[:, i, j] = C[:, j, i] = np.where(missing[:, i] | missing[:, j], 0.0, r)
    return C * sd[:, :, None] * sd[:, None, :]


def reference_mjd(ref):
    """MJD at which the catalogue's positions hold: its ref_epoch (Julian years) if it has that column, otherwise the epoch of Gaia DR3."""
    return MJD_J2016 if "ref_epoch" not in _names(ref) else 51544.5 + (np.asarray(ref["ref_epoch"], float) - 2000.0) * JYEAR


def at_epoch(ref, mjd, ra0, dec0, mjd0=None):
    """Reference positions (arcsec, tangent plane) and (N, 2, 2) covariances at one epoch.

    ``mjd0`` is the epoch of the catalogue; by default it is taken from the catalogue itself, see :func:`reference_mjd`.
    """
    mjd0 = reference_mjd(ref) if mjd0 is None else mjd0
    ra, dec = np.asarray(ref["ra"], float), np.asarray(ref["dec"], float)
    par = np.stack([np.nan_to_num(np.asarray(ref[k], float)) for k in ("parallax", "pmra", "pmdec")], -1)
    A = motion_design(ra, dec, mjd, mjd0)
    off = np.einsum("nij,nj->ni", A[:, :, 2:], par) / 3.6e6  # degrees
    xy = project(ra + off[:, 0] / np.cos(np.radians(dec)), dec + off[:, 1], ra0, dec0)
    S = np.einsum("nij,njk,nlk->nil", A, gaia_covariance(ref), A) / 1e6  # arcsec^2
    # the tangent-plane axes are rotated and stretched slightly away from the field centre
    h = 1e-4
    J = np.stack([(project(ra + h / np.cos(np.radians(dec)), dec, ra0, dec0) - project(ra - h / np.cos(np.radians(dec)), dec, ra0, dec0)),
                  (project(ra, dec + h, ra0, dec0) - project(ra, dec - h, ra0, dec0))], -1) / (2 * h * 3600.0)
    return xy, np.einsum("nij,njk,nlk->nil", J, S, J)


def linear_map(x, y, xy, weights=None):
    """Least-squares linear map from pixels to the tangent plane: returns (J, t) with p = J @ (x, y) + t."""
    X = np.c_[np.ones(len(x)), x, y]
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    c = np.linalg.lstsq(X * w[:, None], np.asarray(xy) * w[:, None], rcond=None)[0]
    return c[1:].T, c[0]


def pixel_covariance(sx, sy, rho=0.0):
    sx, sy, rho = np.broadcast_arrays(np.asarray(sx, float), np.asarray(sy, float), np.asarray(rho, float))
    S = np.zeros(sx.shape + (2, 2))
    S[..., 0, 0], S[..., 1, 1] = sx**2, sy**2
    S[..., 0, 1] = S[..., 1, 0] = rho * sx * sy
    return S
