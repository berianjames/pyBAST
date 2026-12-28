# Rival methods on identical data

`methods.py` holds the methods we compare against, all called the same way. `compare_pilot.py` runs them on the pilot's 68 SDSS epochs. `test_methods.py` checks them.

```
export OMP_NUM_THREADS=1
python compare_pilot.py --procs 6      # the tables below, about 15 s
python compare_pilot.py --local-linear # why the full local-linear recipe differs from the pilot's version
python -m pytest experiments/baselines # about 45 s
```

The pilot is looked for in `~/MyPapers/astrometry-paper/pilot`, or wherever `PYBAST_PILOT` points.

## Results on the pilot data

Every star is predicted from N others of its own epoch. Hyperparameters come from the half of the epochs that is not being tested. Errors on the ratios, from a bootstrap over epochs, are about 0.04 to 0.06 except where given.

| method | error ratio, N = 5 | 8 | 15 | ~22 | bright rms (mas), N = 5 | 8 | 15 | ~22 |
|---|---|---|---|---|---|---|---|---|
| `affine_quoted` | 2.71 ± 0.17 | 3.40 ± 0.31 | 3.93 ± 0.33 | 4.49 ± 0.59 | 40.3 | 26.4 | 21.9 | 22.2 |
| `affine_scatter` (BP3M stand-in) | 1.03 | 1.04 | 1.03 | 1.05 | 38.4 | 24.2 | 20.1 | 19.4 |
| `fit_then_gp` | 1.87 ± 0.19 | 1.30 ± 0.08 | 1.13 | 1.10 | 38.0 | 23.5 | 18.5 | 16.5 |
| `treegp` | 1.87 ± 0.20 | 1.29 ± 0.08 | 1.13 | 1.10 | 38.1 | 23.5 | 18.5 | 16.4 |
| `local_linear` | 2.78 ± 0.84 | 1.31 | 1.11 | 1.06 | 40.1 | 25.2 | 20.1 | 18.4 |
| *kindest settings:* | | | | | | | | |
| `fit_then_gp`, hyperparameters tuned at each N | 1.06 | 1.06 | 1.06 | 1.07 | 38.2 | 24.2 | 18.8 | 16.1 |
| `affine_scatter`, shift or affine | 1.02 | 1.04 | 1.03 | 1.05 | 24.7 | 24.2 | 20.1 | 19.4 |
| `fit_then_gp`, shift or affine | 1.07 | 1.06 | 1.05 | 1.05 | 21.6 | 19.5 | 17.2 | 15.7 |
| `treegp`, shift or affine | 1.06 | 1.05 | 1.04 | 1.04 | 21.7 | 19.5 | 17.2 | 15.7 |
| *ours, as in the pilot:* | | | | | | | | |
| joint, affine | 1.06 | 1.06 | 1.05 | 1.05 | 38.0 | 23.3 | 18.4 | 16.0 |
| joint, shift or affine | 1.04 | 1.04 | 1.04 | 1.04 | 21.7 | 19.4 | 17.2 | 15.7 |

`fit_then_gp` reproduces the pilot exactly. The script also prints coverage and mean log predictive density.

**What this means for the paper.** Fit-then-GP is badly overconfident with few stars only when an affine has to be fitted. These SDSS positions are already calibrated. A rival allowed to choose between a shift and an affine by cross-validation on the training epochs picks the shift at every N, and is then honest. Our joint tie gains the same way.

- With both forced to an affine at N = 5, marginalising instead of freezing gains 1.72 ± 0.64 in log density per star.
- With both free to choose, it gains 0.009 ± 0.006.
- With the affine forced but the rival's hyperparameters tuned by cross-validation at N = 5, it gains 0.008 ± 0.022. The tuned Gaussian process becomes huge and very smooth, and so stands in for the missing uncertainty of the affine. It has to be tuned again for every N.

So a comparison that claims an advantage for the joint tie needs data where the affine really is unknown, such as raw pixel positions, and should let the rivals choose their polynomial order.

## Using these elsewhere

```python
from methods import METHODS, choose, predict_star
fit = METHODS["fit_then_gp"].fit_hyper
hyper = choose(METHODS["fit_then_gp"], [fit(training, order=o) for o in (0, 1, 2)], training, n_ref=N)
mean, total = predict_star(METHODS["fit_then_gp"], train, xy, S, hyper, mag)   # of the star's measured u
```

- `method(train, query, hyper)` gives the covariance of the frame. Score measured stars with `predict_star`, because `local_linear` also rescales the star's own noise.
- Let the rivals choose their order with `choose` at each N, as above.
- Give `local_linear` magnitudes (`train["mag"]`, `query_mag`) and fit its L at the N being tested (`fit_hyper(training, n_ref=N)`).
- For a dense exposure, give `fit_then_gp` its own hyperparameters with `fit_hyper([train])`. `treegp` does this by itself from 100 stars on.
- If the data have outliers, set `clip=4` or so in the hyper of `fit_then_gp` and `treegp`. On the pilot data clipping makes them slightly worse, so it is off by default.
- To add a method, give it the same call and a `fit_hyper`, and add it to `FUNCTIONS` and `ROWS` in `compare_pilot.py`.

## Each recipe, and what had to be decided

Costs are error ratios at N = 5, 8, 15 and ~22, with an affine.

### `fit_then_gp`: Fortino+ 2021, Leget+ 2021, Gomes+ 2025

The papers fit cubic polynomials to thousands of stars per exposure, and none adds the polynomial's uncertainty to the prediction. With 5 to 22 stars some of their steps are impossible, so:

| choice | what we do | alternative, and its ratios |
|---|---|---|
| hyperparameters | pooled over training exposures by marginal likelihood with the polynomial integrated out, as in the pilot | fitted to the residuals as if they were the field, as in the papers: 2.30, 1.53, 1.28, 1.25 |
| extra scatter | fitted, and added to the prediction; none of the papers fits one (Fortino+ replace the quoted errors by measured ones) | none: 3.15, 2.33, 2.14, 2.22 |
| weights of the polynomial | quoted errors plus the scatter; Fortino+ and Leget+ do not say | with a floor at the turbulence amplitude, as Gomes+ do (`poly_floor`): 1.92, 1.31, 1.15, 1.11 |
| kernel | Matern-3/2, as in the pilot | squared exponential 1.91, 1.32, 1.14, 1.11; exponential 1.94, 1.30, 1.14, 1.10 |

Not included: Fortino+'s curl-free coupling of the two coordinates, and Gomes+'s tabulated kernel, which needs far more pairs of stars than this field has.

### `treegp`: the same recipe through treegp 1.5.0

- **Kernel:** `AnisotropicVonKarman`, one Gaussian process per coordinate, with the tilt free.
- **Errors:** treegp wants 1σ errors. The fitted scatter goes in as `white_noise`, which treegp does not fit itself. `predict(return_cov=True)` returns the variance of the smooth field without it, so we add it. Leaving the scatter out gives 2.96, 2.17, 1.98, 2.05. Correlations between a star's two coordinates cannot be passed.
- **Mean:** `normalize=False`. By default treegp subtracts an unweighted mean and does not count its uncertainty. After the polynomial there is no mean left to remove. The default gives 1.88, 1.29, 1.13, 1.10.
- **Hyperparameters:** pooled over the training exposures, as for `fit_then_gp`, up to 99 stars. From 100 stars on, treegp's own maximum-likelihood fit to the exposure, started from the pooled kernel.
- **Why not its two-point fit?** Leget+'s fit to the two-dimensional two-point function (`own_fit="two-point"`) cannot work here. With 23 stars its bootstrap covariance is singular. Pooling the epochs does not help, because the same stars recur and give only about 250 distinct separations. In 12 simulated exposures per case it was still unreliable at 800 stars, with an error ratio of 1.7, against 1.01 for the likelihood fit and 1.8 for pooled hyperparameters. At 200 stars the three gave 3.2, 1.01 and 1.6.

### `local_linear`: El-Badry+ 2026, Appendix A.3 and A.4

| the paper leaves open | what we do | alternative, and its ratios |
|---|---|---|
| "beyond 4σ" in the rms that sets the factor | 4 times the rms, repeated until stable | 4 times the scatter estimated from the median: 3.01, 1.40, 1.20, 1.15 |
| one factor per exposure, or one per coordinate | one, over both coordinates | one each: 7.62, 1.59, 1.23, 1.10 |
| too few control stars within 2 mag | the 5 closest in magnitude | all stars as controls: 2.78, 1.32, 1.13, 1.11 |
| which scatter L minimises | rms of the better measured half of the stars, at the N being tested | L = 150″ always: 2.78, 1.31, 1.14, 1.11 |
| the 5 mas floor: a minimum, or added in quadrature | a minimum, per coordinate, in the weights and in the error of the fit but not in the star's own error | not tested |
| the error of the fit | exact for the weights used, not (XᵀWX)⁻¹ | not tested with the final code |

Longer L (300″, 600″) do not help. Two differences are forced on us. The paper measures the factor from each star's scatter about its own median over many epochs; a single tie has no median, so we use the reference position, which also counts constant offsets. The paper also fits a term in colour (and in magnitude for ZTF) first; our interface carries no colour, so any such correction should be applied to `u` beforehand, for every method alike.

The recipe was written for fields with dozens of control stars. Below about 10 it is outside its intended range.

**Why not the pilot's 1.21?** The pilot's version was simplified. One change at a time, at ~22 stars:

| | error ratio |
|---|---|
| the pilot's code | 1.21 |
| the target star no longer helps to predict its own control stars | 1.26 |
| one factor over both coordinates | 1.19 |
| 4σ means 4 times the rms | 1.11 |
| control stars of similar brightness: the full recipe | 1.06 |

### BP3M (McKinnon+ 2024): not run

- **Inputs:** a [GaiaHub](https://github.com/AndresdPM/GaiaHub) output directory. The README names nothing else. The code reads, for each HST image, GaiaHub's 6-parameter transformation file, its matched star list (`.LNK`), the FITS header, and GaiaHub's tables of Gaia and HST measurements.
- **Model:** six linear terms per image, sampled by MCMC, with Gaia astrometry as the prior for each star. There is no distortion term and no extra scatter.
- **Other telescopes:** the statistics apply to any images, as the authors say. The code does not, without rewriting its input stage and error model. It takes each centroid error as 0.8 pixel times the fit-quality number `q` written by the HST tool hst1pass, and its priors on scale and skew (5×10⁻⁴) were set for ACS/WFC.
- **Stand-in:** for one exposure whose stars have Gaia priors, BP3M's model is `affine_quoted` apart from those narrow priors. `affine_scatter` adds a fitted scatter and is the kinder choice, so we use that.

## Tests

The suite checks that every method recovers a known affine exactly; that its errors match simulations from its own model with many stars, to about 2%; that the order of the stars and the origin do not matter; and that a star's own offset never affects its prediction. It also checks treegp against `fit_then_gp` with the same kernel, and reproduces the pilot's ratios. We planted 19 bugs in copies of the code, one at a time, and the suite caught CAUGHT_COUNT.
