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

How well it works
-----------------

``experiments/`` tests the predicted errors against the number of reference stars, in simulations, on SDSS Stripe 82 and on DECam, and
compares them with other ways of making a tie. On stars that a tie has not used, the ratio of actual to predicted error is 0.98 to 1.01
for 3 to 40 reference stars in SDSS images, and 0.95 to 1.11 for 3 to 20 in DECam images. That is on average: with five stars, single
exposures range from about 0.8 to 1.3, since a few stars cannot tell how turbulent their exposure was.

Fitting an affine first and running a Gaussian process on the residuals gives a ratio of 1.7 with five stars. Tuned separately for each
number of stars, with a suitable kernel, that recipe is as honest and as accurate as this one.

The scripts there reproduce every number and figure of the paper, and ``experiments/results/`` keeps the values. ``pytest`` runs the
tests of the package; ``pytest experiments`` runs those of the experiments.

History
-------

This is a rewrite of the 2012 prototype by Berian James and Joshua Bloom, which is kept in ``legacy/``; ``examples/`` holds its data and
scripts, which do not run with this version. The prototype's error bars were about twice too large and its distortion correction had the
wrong sign, so results made with it should be recomputed. That work was funded by NSF
grant 0941742.
