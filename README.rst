pybast: calibrated astrometric ties
===================================

Where does a point in one image lie in another reference frame, and how well do you know that?

``pybast`` ties an image or catalogue to a reference frame and returns positions with 2x2 covariances that are meant to be *honest*:
errors scatter as predicted whether you have 4 reference stars or thousands. It marginalises the plate terms (shift, rotation,
scale, shear) and a correlated distortion field together, allows for bad reference stars, and can learn what is normal for your
instrument from other exposures, which matters most when reference stars are few. Refraction and color terms can be part of that.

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
a position, parallax and proper motion, and ``pybast.joint.Joint`` solves for every star, galaxy and exposure of a dense stack at once.

What all images of an instrument share can be learned too, and is then a prior for the next image: the fixed distortion, the color terms of the
optics, and the refraction by the air, which ``pybast.refraction`` predicts from the spectrum of a star:

.. code-block:: python

    from pybast import instrument, refraction

    k = refraction.chromatic_coordinate(wave, flux, throughput, pressure=725, temperature=10)   # mas at tan z = 1, e.g. from Gaia spectra
    tanz, q = refraction.zenith(ra, dec, mjd, latitude, longitude)
    shift = refraction.shift(k, tanz, q)                                    # (east, north) in arcsec: true minus measured position

    inst = instrument.learn(images, design, n_terms, start)                 # design(image) gives the shared terms of its stars
    tie = inst.tie(new_image)                                               # a few reference stars are enough
    offset, cov = inst.predict(tie, targets)

``experiments/sdss/run.py`` is a complete example. The model and conventions are in ``docs/design.md``.

How well it works
-----------------

``experiments/`` tests the predicted errors against the number of reference stars, in simulations, on SDSS Stripe 82 and on DECam, with Gaia
DR4 as the reference, and compares them with other ways of making a tie.

- On stars that a tie has not used, the ratio of actual to predicted error is 0.99 to 1.02 for 3 to 40 reference stars in SDSS images, and
  0.99 to 1.09 in DECam images. That is on average: with five stars, 90% of the SDSS images lie between 0.79 and 1.31, since a few stars cannot
  tell how turbulent their exposure was.
- Fitting an affine first and running a Gaussian process on the residuals gives a ratio of 2.0 with five stars. Tuned separately for each number
  of stars, with a suitable kernel, that recipe is honest too.
- In SDSS, refraction has 0.996 ± 0.007 of the strength predicted from Gaia DR4 spectra, if the color terms of the optics are learned at the
  same time.
- Parallaxes of 24,923 stars from SDSS alone have a ratio of 1.01 against DR4. With color terms that do not follow the hour angle, those of red
  stars are wrong by +7.6 mas on average.
- Reference stars without a Gaia motion are worth using if they are drawn from a population that is learned in the same fit
  (``pybast.population``). Between two dates 4.3 years apart, DECam then measures the displacement of a star to 9.8 mas with five Gaia stars in
  the field, against 24.9 mas if the others are left out. If they are assumed to be at rest, the frame follows them by 9 mas/yr.
- A stack of 1715 DECam images of one field, solved as one problem, gives the proper motions of bright stars to 0.34 mas/yr. With only five Gaia
  stars it is 0.81 mas/yr if the others are drawn from the learned population, and 5.5 if they are left out.
- Galaxies can hold the frame of a stack in place of Gaia stars. In 362 DECam images of eight fields, with 3092 galaxies at rest, withheld stars
  agree with DR4 to 0.48 mas/yr without a single Gaia star in the solution, to 0.44 with all of them, and to 0.77 with five Gaia stars alone.
- For the 19 brown dwarfs and candidates that Lang et al. (2009) measured in SDSS Stripe 82, motions from the same survey with this registration
  are off by 6.2 mas/yr against later DECam images, and the original ones by 13.2. Part of that is due to additional images of the survey.
- The proper motions of ten fast white dwarfs agree with DR4 to 1.3 mas/yr, against 4.3 for the coordinates that SDSS gives. Their
  parallaxes, with errors of 3 to 15 mas from SDSS alone, agree as well.

``experiments/reproduce.sh`` makes every number and figure of the two papers, ``experiments/results/`` keeps them with the command and the commit
they came from, and ``experiments/results/index.tsv`` says where each number in the papers comes from. ``pytest`` runs the tests of the package;
``pytest experiments`` runs those of the experiments.

History
-------

This is a rewrite of the 2012 prototype by Berian James and Joshua Bloom, which is kept in ``legacy/``; ``examples/`` holds its data and
scripts, which do not run with this version. The prototype's error bars were about twice too large and its distortion correction had the
wrong sign, so results made with it should be recomputed. That work was funded by NSF
grant 0941742.
