# Design: calibrated astrometric ties

The shared reference for the code, the experiments and the paper. If something here is wrong, change it here first.

## Goal

Given stars measured in a new image and the same stars in a reference frame, predict where any point of the new image lies in the reference frame, with a 2×2 covariance that is **honest**: the scatter of (error ÷ predicted error) is 1.00 whether there are 5 reference stars or 5,000.

The work is reported in two papers. Paper I (`ms.tex`): ties of images, with what is known beforehand of the camera, the air and the objects as the prior. Paper II (`stacks.tex`): deep stacks (DES/DECam, Rubin-like), where all images and all objects are solved for together.

## Model

For star *i* in exposure *e*:

```
u_i = a_i(t_e) − p_i = D_e,i ϑ + H(p_i) β_e + g_e(p_i) + ε_i
g_e ~ GP(0, k_θ)                      correlated distortion (turbulence, optics, detector)
ε_i ~ N(0, Σ_A,i + J Σ_B,i Jᵀ + s² I)  reference error + centroid error + extra scatter
```

- `p` is the measured position pushed through an *approximate linear* map to the tangent plane (arcsec, ξ east, η north). It only has to be good to about 1 part in 10⁴; `J` is that map's 2×2 matrix.
- `a(t)` is the reference position moved to the epoch of the exposure with proper motion and parallax, and its full covariance.
- `ϑ` holds what every exposure of the instrument shares, and `D` is known for every star: the fixed distortion of the detector, the shift of stars by color that the optics cause, refraction, and for DECam a shift with brightness. See "What all exposures share" below.
- `β_e` holds the affine terms (6) or a higher-order polynomial. It is **always marginalised**, never frozen (universal kriging). Its prior is learned from other exposures: none for the shift, and a full 4×4 covariance for the linear terms (`Hyper.plate_cov`), because rotation, scale and shear rarely vary alike. In DECam one common width makes ties with three stars 25% worse (`experiments/decam/run.py width`). As a prior it is drawn a little toward equal terms; `plate_covariance` describes a set of exposures without that pull.
- `k_θ` is a Matérn-3/2 kernel. The evidence does not favor an exponential one consistently, and the results are the same.
- θ is the GP amplitude and length scales; `s` is the extra scatter. Both are learned from many exposures of the same kind when a single exposure has too few stars, and the exposure-to-exposure spread in amplitude is marginalised too.
- Reference stars may be outliers (wrong match, blend, bad motion): a two-component mixture with a wide second component.

### What all exposures share

`pybast.instrument` learns `ϑ` from many exposures by generalised least squares, with each exposure's `β` and `g` integrated out, and alternates that with the hyperparameters. For a new image, `D ϑ` is then the mean of a prior, and `β`, `g` and the noise are its covariance.

Refraction (`pybast.refraction`) moves star *i* toward the zenith by `A (k_i − k_0) tan z`. `k_i` is the mean of (n − 1) over the photons detected, in mas at tan z = 1, and comes from the star's Gaia DR4 spectrum and the passband (`experiments/gaia/chromatic.py`). `A` is 1 if the prediction is right. Lessons:

- Learn the color terms of the optics at the same time. Without them `A` comes out 20% too small in SDSS. They are fixed on the detector; refraction turns with the hour angle, which is what tells them apart.
- Judge the strength from the change with hour angle only. Give each color a fixed shift of its own first.
- Use G−RP as well as BP−RP. Faint red stars have almost no BP flux, and BP−RP then scatters ordinary stars into the reddest bins.
- When the same few stars are in every exposure, resample stars, not nights: errors of their spectra do not average out.
- The error of a star's `k` is the same at every epoch. Give it to `fit_motion` as `shared_cov`; as noise of single epochs it would average down.
- Compare prediction and measurement through the same estimator: pass the predicted offsets through the fit, with the same weights.
- Most of the red "white dwarfs" in a field are blends with a red star. Give white dwarfs the refraction of a blackbody of their color.
- Look for shifts with brightness that follow the hour angle. Isophotal centroids of DECam move along the direction of the zenith by an amount that depends on the star's signal-to-noise, the same in all bands. Since the hour angle follows the season, a stack without this term gives faint stars false parallaxes of several mas, and every single exposure looks fine. The term is a function of the centroid error, not of magnitude, and most of it is learned from stars that are fainter than Gaia's (`experiments/decam/whole.py`).
- Check the reference epoch. DR4 positions are at J2017.5 and DR3 at J2016.0; `at_epoch` reads `ref_epoch` from the catalogue. A wrong epoch looks like a color term, because red and blue stars have different mean motions.

### What is known of each object

`pybast.population.object_priors` gives every object a prior on its parallax and motion, or a reason not to use it:

| object | prior |
|---|---|
| star with a Gaia motion | that motion, with its covariance |
| quasar | at rest, within 0.01 mas and 0.05 mas/yr |
| star without a Gaia motion | one draw from the population of the field |
| galaxy; star with RUWE above 1.4 | not used |

The population is a Student t distribution of parallax and motion, with a mean and a scale that depend on magnitude and color. `fit_population` learns it in the same fit as the transformations, by Gibbs sampling. Lessons (`experiments/decam/hidden.py`):

- Never assume that stars are at rest. The frame then follows them, by about 8 mas/yr in the DECam field, and no number of exposures repairs that.
- An independent wide prior around zero for each star has the same fault in a weaker form: together, many such priors say that the mean motion of the field is zero. A wide prior around the mean of the stars, as in BP3M, is safe but gains little.
- With the learned population, two occasions can be tied with no Gaia star at all, if a few quasars are in the field.
- Of the hidden motions, 64% lie within the central 68% of the population as learned from two dates and 44% within its central half: it is a little too narrow. As learned from the complete stack it is right (67% and 49% of the withheld motions).
- When few objects hold the frame, its error is one draw that all stars share. The error ratio of a single stack then says little about the errors on average; simulate the stack to see how far it can be from 1.

Joint solution: every star has five astrometric parameters with one of these priors, and every exposure has its own `β_e` and `g_e`. All of it is linear and Gaussian given θ, `s` and the population. Terms of `ϑ` can be unknowns of the stack as well (`Exposure.common`): they are then learned from all stars, not only from those with a Gaia motion, and integrated out like the rest.

## Data format

Parquet files, one set per data set, under `data/<name>/` (never committed).

`detections.parquet`, one row per star per exposure:

| column | meaning |
|---|---|
| `exposure` (str) | exposure id, unique in the data set |
| `star` (int64) | Gaia DR4 `source_id` (DR3 in `data/stripe82` and `data/decam`); negative local id for stars not in Gaia |
| `x`, `y` | measured pixel position (SDSS: x = colc, y = rowc) |
| `sx`, `sy`, `rho` | 1σ centroid errors in pixels and their correlation (0 if unknown) |
| `ra`, `dec` | the survey's own calibrated position, deg; for comparison only |
| `mag`, `mag_err`, `color` | color = Gaia BP−RP, or a survey color; NaN if missing |

`exposures.parquet`: `exposure`, `field`, `mjd` (mid-exposure, UTC), `band`, `exptime` (s), `ra0`, `dec0` (deg, rough centre), plus anything else useful (`airmass`, `ccd`, `seeing`).

`reference.parquet`: Gaia rows: `source_id, ra, dec, ref_epoch, parallax, pmra, pmdec`, their five `_error` columns, the ten correlation columns, `phot_g_mean_mag, bp_rp, ruwe`.

A `README.md` beside the fetch script records the exact queries, the date, the row counts and any cuts.

## Metrics

Each held-out star is predicted from other stars only. Hyperparameters never see the exposures they are tested on.

- **error ratio**: standard deviation of the whitened residual (residual divided by the predicted error, using the full 2×2 covariance and the star's own noise). 1.00 is honest, larger is overconfident.
- **coverage** of the nominal 68.3% and 95.4% intervals.
- **rms** per coordinate for bright stars, in mas.
- **mean log predictive density**, which rewards both accuracy and honesty, given as an **effective error**: the size of an honest Gaussian error with the same score (`metrics.effective_error`). It splits into the size of the claimed errors, their bias and their spread. The square of the ratio of two effective errors says how many times more epochs the worse method needs.

Report each against the number of reference stars N. Give uncertainties from a bootstrap over exposures or fields, not over stars.

## Rules for the experiments

1. **Gaia DR4 is the reference everywhere.** DR3 appears only in the blind test of `experiments/stripe82/`, which predicted DR4 before it was read. That folder and its results are frozen; they can be verified at commit `1b74732`.
2. Fit hyperparameters and shared terms on training fields, report on test fields.
3. Disk is short: at most 2 GB per data set. Keep only the columns above.
4. Be polite to archives: at most 4 requests at a time, back off on errors, cache what you fetch, and use a generic User-Agent.
5. A script should finish in about a minute on 16 cores; longer jobs are split into parallel or resumable pieces.
6. No personal details, credentials or tokens in code, queries, headers or data files.
7. **Every number in the papers is traced.** Results are written with `experiments/record.py`, which adds the command, commit, settings and checksums. `experiments/paper.py` turns them into macros, and refuses a value that cannot say where it came from. Commit the code before a final run, so that the result files say `"clean": true`.

## Layout

```
src/pybast/            the package
tests/                 unit and calibration tests
experiments/gaia/      Gaia DR4 sources and spectra, refraction of each star
experiments/sdss/      SDSS Stripe 82 against DR4
experiments/decam/     dense DECam stacks against DR4, two fields
experiments/dense/     stack solutions
experiments/rubin/     ten years of Rubin visits, simulated
experiments/simulations/  few-star simulations
experiments/stripe82/  the blind test from DR3 to DR4 (frozen)
experiments/baselines/ rival methods on the same data
experiments/published/ ties from the literature, as read from the papers
experiments/results/   every result the papers use, with where it came from
experiments/reproduce.sh  all of it, in order
```

The manuscripts live in the separate `astrometry-paper` repository.

## Noise that epochs share

Found the hard way; see the history in `experiments/stripe82/unseal.py`.

- **Constant offset.** A star's positions in one survey can all be off by the same amount: a faint neighbour, an asymmetric image, a colour effect. The scatter between epochs cannot show it. It does not affect a motion measured within the survey, but it does affect one measured between the survey and Gaia. `fit_motion(..., groups=<one label for the survey>, group_sd=<mas>)` allows for it, and returns the offset it finds. Learn `group_sd` by comparing mean positions with Gaia for other stars. SDSS: 1.5 mas plus 13% of the single-epoch error, in quadrature, and about 34 mas for 3% of stars.
- **Blocks and seasons.** Exposures taken one after another share part of a star's error (DECam: about a quarter of it), and a star wanders from season to season (DECam: 1.4 mas). `experiments/dense/noise.py` learns these from Gaia stars tied by the others, and then sets each star's own noise from its own scatter.
- **Rings.** The two detectors have rings of 7 mas (rms) in the silicon. They displace a star by a constant while the field returns to the same pixels. When the pointing drifts over the years they look like proper motion, and small dithers turn them into noise that exposures share. Both DECam fields fall on the same detectors, so each helps to map the rings for the other (`experiments/decam/rings.py`).
- **Static maps.** Never fit a flexible static map to a few reference stars that always fall on the same pixels. It passes through them and swings between them. Use the average of many exposures' own maps, or many stars.
