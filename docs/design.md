# Design: calibrated astrometric ties

The shared reference for the code, the experiments and the paper. If something here is wrong, change it here first.

## Goal

Given stars measured in a new image and the same stars in a reference frame, predict where any point of the new image lies in the reference frame, with a 2×2 covariance that is **honest**: the scatter of (error ÷ predicted error) is 1.00 whether there are 5 reference stars or 5,000.

Scope: few-star ties, an open-source package, and a joint solution for dense stacks (DES/DECam, Rubin-like).

## Model

For star *i* in exposure *e*:

```
u_i = a_i(t_e) − p_i = H(p_i) β_e + g_e(p_i) + ε_i
g_e ~ GP(0, k_θ)                      correlated distortion (turbulence, optics, detector)
ε_i ~ N(0, Σ_A,i + J Σ_B,i Jᵀ + s² I)  reference error + centroid error + extra scatter
```

- `p` is the measured position pushed through an *approximate linear* map to the tangent plane (arcsec, ξ east, η north). It only has to be good to about 1 part in 10⁴; `J` is that map's 2×2 matrix.
- `a(t)` is the reference position moved to the epoch of the exposure with proper motion and parallax, and its full covariance.
- `β_e` holds the affine terms (6) or a higher-order polynomial. It is **always marginalised**, never frozen (universal kriging).
- θ is the GP amplitude and length scales; `s` is the extra scatter. Both are learned from many exposures of the same kind when a single exposure has too few stars, and the exposure-to-exposure spread in amplitude is marginalised too.
- Reference stars may be outliers (wrong match, blend, bad motion): a two-component mixture with a wide second component.

Joint solution: every star has five astrometric parameters with a Gaia prior or a diffuse one, and every exposure has its own `β_e` and `g_e`. All of it is linear and Gaussian given θ and `s`.

## Data format

Parquet files, one set per data set, under `data/<name>/` (never committed).

`detections.parquet`, one row per star per exposure:

| column | meaning |
|---|---|
| `exposure` (str) | exposure id, unique in the data set |
| `star` (int64) | Gaia DR3 `source_id`; negative local id for stars not in Gaia |
| `x`, `y` | measured pixel position (SDSS: x = colc, y = rowc) |
| `sx`, `sy`, `rho` | 1σ centroid errors in pixels and their correlation (0 if unknown) |
| `ra`, `dec` | the survey's own calibrated position, deg; for comparison only |
| `mag`, `mag_err`, `color` | color = Gaia BP−RP, or a survey color; NaN if missing |

`exposures.parquet`: `exposure`, `field`, `mjd` (mid-exposure, UTC), `band`, `exptime` (s), `ra0`, `dec0` (deg, rough centre), plus anything else useful (`airmass`, `ccd`, `seeing`).

`reference.parquet`: Gaia **DR3** rows: `source_id, ra, dec, ref_epoch, parallax, pmra, pmdec`, their five `_error` columns, the ten correlation columns, `phot_g_mean_mag, bp_rp, ruwe, astrometric_params_solved`.

A `README.md` beside the fetch script records the exact queries, the date, the row counts and any cuts.

## Metrics

Each held-out star is predicted from other stars only. Hyperparameters never see the exposures they are tested on.

- **error ratio**: standard deviation of the whitened residual (residual divided by the predicted error, using the full 2×2 covariance and the star's own noise). 1.00 is honest, larger is overconfident.
- **coverage** of the nominal 68.3% and 95.4% intervals.
- **rms** per coordinate for bright stars, in mas.
- **mean log predictive density**, which rewards both accuracy and honesty.

Report each against the number of reference stars N. Give uncertainties from a bootstrap over exposures or fields, not over stars.

## Rules for the experiments

1. **Gaia DR4 is sealed.** No script reads any DR4 table until the method is frozen in a commit. DR3 only.
2. Fit hyperparameters on training fields, report on test fields.
3. Disk is short: at most 2 GB per data set. Keep only the columns above.
4. Be polite to archives: at most 4 requests at a time, back off on errors, cache what you fetch, and use a generic User-Agent.
5. A script should finish in about a minute on 16 cores; longer jobs are split into parallel or resumable pieces.
6. No personal details, credentials or tokens in code, queries, headers or data files.

## Layout

```
src/pybast/            the package
tests/                 unit and calibration tests
experiments/stripe82/  SDSS Stripe 82 at scale
experiments/decam/     dense DECam stack
experiments/demo/      the moving radio-tied object
experiments/baselines/ rival methods on the same data
```

The manuscript lives in the separate `astrometry-paper` repository.

## Noise that epochs share

Found the hard way; see the history in `experiments/stripe82/unseal.py`.

- **Constant offset.** A star's positions in one survey can all be off by the same amount: a faint neighbour, an asymmetric image, a colour effect. The scatter between epochs cannot show it. It does not affect a motion measured within the survey, but it does affect one measured between the survey and Gaia. `fit_motion(..., groups=<one label for the survey>, group_sd=<mas>)` allows for it, and returns the offset it finds. Learn `group_sd` by comparing mean positions with Gaia for other stars. SDSS: 1.5 mas plus 13% of the single-epoch error, in quadrature, and about 34 mas for 3% of stars.
- **Blocks and seasons.** Exposures taken one after another share part of a star's error (DECam: about a quarter of it), and a star wanders from season to season (DECam: 1.4 mas). `experiments/dense/noise.py` learns these from Gaia stars tied by the others, and then sets each star's own noise from its own scatter.
- **Static maps.** Never fit a flexible static map to a few reference stars that always fall on the same pixels. It passes through them and swings between them. Use the average of many exposures' own maps, or many stars.
