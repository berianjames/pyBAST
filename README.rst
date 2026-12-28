pybast: calibrated astrometric ties
===================================

Where does a point in one image lie in another reference frame, and how well do you know that?

``pybast`` ties an image or catalogue to a reference frame and returns positions with 2x2 covariances that are meant to be *honest*:
errors scatter as predicted whether you have 4 reference stars or thousands. It marginalises the plate terms (shift, rotation,
scale, shear) and a correlated distortion field together, allows for bad reference stars, and can learn what is normal for your
instrument from other exposures, which matters most when reference stars are few.

Install
-------

::

    pip install git+https://github.com/berianjames/pyBAST

It needs Python 3.11 or later, NumPy, SciPy and Astropy.

Use
---

.. code-block:: python

    from pybast import Hyper, tie_catalogs

    # stars: pixel positions and errors, already matched row by row to Gaia-style columns
    tie = tie_catalogs(stars["x"], stars["y"], stars["sx"], stars["sy"], stars, mjd=57023.1,
                       hyper=Hyper(amp=(0.02, 0.02), scale=(300, 300), jitter=(0.005, 0.005), amp_spread=0.5, p_out=0.02))
    ra, dec, cov = tie.to_sky(x=512.3, y=1100.8, sx=0.05, sy=0.05)   # degrees; (east, north) covariance in arcsec^2

Or from the command line::

    pybast stars.csv targets.csv --mjd 57023.1 --out tied.csv

``pybast.fit_hyper`` learns the hyperparameters from many exposures, ``pybast.motion.fit_motion`` turns ties at several epochs into
a position, parallax and proper motion, and ``pybast.joint.Joint`` solves for every star and exposure of a dense stack at once.
The model and conventions are in ``docs/design.md``.

History
-------

This is a rewrite of the 2012 prototype by Berian James and Joshua Bloom, which is kept in ``legacy/``. That work was funded by NSF
grant 0941742.
