# Rival methods on identical data

`methods.py` holds the methods we compare against, all called the same way. `compare_pilot.py` runs them on the pilot's 68 SDSS epochs. `test_methods.py` checks them.

```
export OMP_NUM_THREADS=1               # run from the top of the repository
python experiments/baselines/compare_pilot.py --procs 6              # the first table below, about 15 s
python experiments/baselines/compare_pilot.py --unknown-affine 5e-3  # the second table
python experiments/baselines/compare_pilot.py --local-linear         # why the full local-linear recipe gives 1.06, not 1.21
python -m pytest experiments/baselines                               # about 45 s
```

The pilot is looked for in `~/MyPapers/astrometry-paper/pilot`, or wherever `PYBAST_PILOT` points.

## Results on the pilot data

Every star is predicted from N others of its own epoch. Hyperparameters come from the half of the epochs that is not being tested. Errors on the ratios come from a bootstrap over epochs; where none is given it is 0.06 or less.

| method | error ratio, N = 5 | 8 | 15 | ~22 | bright rms (mas), N = 5 | 8 | 15 | ~22 |
|---|---|---|---|---|---|---|---|---|
| `affine_quoted` | 2.71 ± 0.17 | 3.40 ± 0.31 | 3.93 ± 0.33 | 4.49 ± 0.59 | 40.3 | 26.4 | 21.9 | 22.2 |
| `affine_scatter` (BP3M stand-in) | 1.03 | 1.04 | 1.03 | 1.05 | 38.4 | 24.2 | 20.1 | 19.4 |
| `fit_then_gp` | 1.87 ± 0.19 | 1.30 ± 0.08 | 1.13 | 1.10 | 38.0 | 23.5 | 18.5 | 16.5 |
| `treegp` | 1.87 ± 0.20 | 1.29 ± 0.08 | 1.13 | 1.10 | 38.1 | 23.5 | 18.5 | 16.4 |
| `local_linear` | 2.65 ± 0.78 | 1.29 | 1.11 | 1.06 | 39.6 | 24.9 | 20.0 | 18.4 |
| *kindest settings:* | | | | | | | | |
| `fit_then_gp`, hyperparameters tuned at each N | 1.06 | 1.06 | 1.06 | 1.07 | 38.2 | 24.2 | 18.8 | 16.1 |
| `affine_scatter`, shift or affine | 1.02 | 1.04 | 1.03 | 1.05 | 24.7 | 24.2 | 20.1 | 19.4 |
| `fit_then_gp`, shift or affine | 1.07 | 1.06 | 1.05 | 1.05 | 21.6 | 19.5 | 17.2 | 15.7 |
| `treegp`, shift or affine | 1.06 | 1.05 | 1.04 | 1.04 | 21.7 | 19.5 | 17.2 | 15.7 |
| `local_linear`, L up to 600″ | 2.70 ± 0.81 | 1.30 | 1.11 | 1.06 | 38.9 | 24.9 | 20.0 | 18.4 |
| *ours, as in the pilot:* | | | | | | | | |
| joint, affine | 1.06 | 1.06 | 1.05 | 1.05 | 38.0 | 23.3 | 18.4 | 16.0 |
| joint, shift or affine | 1.04 | 1.04 | 1.04 | 1.04 | 21.7 | 19.4 | 17.2 | 15.7 |

`fit_then_gp` reproduces the pilot exactly. The script also prints coverage and mean log predictive density.

## What this means for the paper

Fit-then-GP is not overconfident by nature. It is overconfident with few stars when it freezes an affine and its hyperparameters are fitted in the usual way.

SDSS has already calibrated these positions. A rival that may choose between a shift and an affine, by cross-validation on the training epochs, therefore picks the shift. It is then nearly as honest as our joint tie, with the same rms, and our gain in log density per star is only 0.009 ± 0.006 at N = 5. Our tie improves just as much from the same choice.

If the plate of each epoch is unknown as well, the answer depends on the kernel. We added a random affine to every epoch and ran everything again (error ratio at N = 5 / 8 / 15 / ~22):

| | as calibrated by SDSS | affine of 50 mas at 100″ | affine of 500 mas at 100″ |
|---|---|---|---|
| affine frozen, either kernel | 1.87 / 1.30 / 1.13 / 1.10 | the same | the same |
| shift or affine, Matern-3/2 kernel | 1.07 / 1.06 / 1.05 / 1.05 | 1.05 / 1.05 / 1.09 / 1.10 | 1.03 / 1.04 / 1.08 / 1.10 |
| shift or affine, von Karman kernel (treegp) | 1.06 / 1.05 / 1.04 / 1.04 | 1.05 / 0.99 / 1.13 / 1.10 | 1.87 / 1.29 / 1.13 / 1.10 |
| joint, shift or affine | 1.04 / 1.04 / 1.04 / 1.04 | 1.05 / 1.06 / 1.05 / 1.05 | 1.06 / 1.06 / 1.05 / 1.05 |

- **A smooth kernel can imitate a plane.** With the Matern-3/2 kernel the shift-only version learns the affine from the training epochs and stays honest. Our joint tie is then ahead by 0.004 ± 0.018, 0.038 ± 0.012, 0.041 ± 0.020 and 0.038 ± 0.020 in log density.
- **The papers' von Karman kernel cannot.** It is too rough: with only a shift removed, its rms at N = 5 is 159 mas instead of 38. It needs the affine, and is overconfident again.
- **Tuning also repairs it.** Hyperparameters chosen by cross-validation at each N make the affine version honest (1.06 at N = 5, or 1.10 with the von Karman kernel). The Gaussian process becomes large and smooth and stands in for the missing uncertainty. It must be tuned again for every N. With the Matern kernel we are then ahead by 0.008 ± 0.022 at N = 5, and with the von Karman kernel by 0.23 ± 0.07.

What the joint tie can claim is honesty without having to choose the order, the kernel or the tuning for each N, and a small gain in log density. It cannot claim that every version of the rival recipe is overconfident.

## Using these elsewhere

```python
from methods import METHODS, choose, predict_star
fit = METHODS["fit_then_gp"].fit_hyper
hyper = choose(METHODS["fit_then_gp"], [fit(training, order=o, clip=5.0) for o in (0, 1, 2)], training, n_ref=N)
mean, total = predict_star(METHODS["fit_then_gp"], train, xy, S, hyper, mag)   # of the star's measured u
```

`method(train, query, hyper)` gives the covariance of the frame. Score measured stars with `predict_star`, because `local_linear` also rescales the star's own noise.

The defaults follow the papers and the pilot. On other data they can undersell a rival, so:

- **Order:** let `fit_then_gp`, `treegp` and `affine_scatter` choose theirs with `choose` at each N, as above.
- **Blunders:** pass `clip=5.0` to `fit_hyper`, not only to the prediction. Stars are judged on cross-validated residuals, as Fortino+ and Gomes+ do, both in training and in prediction. Without it, a few wrong stars end up in the fitted scatter.
- **L:** pass `grid=(60, 90, 150, 300, 600)` and `n_ref=N` to `local_linear`'s `fit_hyper` when stars are few or the field is large. Give it magnitudes too (`train["mag"]` and `query_mag`).
- **Dense exposures:** `fit_then_gp.fit_hyper([train])` learns from the exposure's own stars. `treegp` does this by itself from 100 stars on.

These choices matter on real frames. We tried them on 160 Stripe 82 training frames, half to fit and half to score:

| | before | after |
|---|---|---|
| `fit_then_gp`, affine, `clip=5.0` in training: error ratio, N = 40 | 0.88 | 1.03 |
| the same: bright rms, N = 40 | 12.3 mas | 11.9 mas |
| `fit_then_gp`, order chosen as well: error ratio, N = 5 | 1.94 | 0.98 |
| the same: bright rms, N = 5 | 54 mas | 32 mas |
| `local_linear`, L up to 600″: bright rms, N = 8 | 36.5 mas | 23.6 mas |

On the pilot data clipping makes the rivals slightly worse, because there every star is scored, wrong or not. It is therefore off by default.

To add a method, give it the same call and a `fit_hyper`, and add it to `FUNCTIONS` and `ROWS` in `compare_pilot.py`.

## Each recipe, and what had to be decided

Costs are error ratios at N = 5, 8, 15 and ~22, with an affine.

### `fit_then_gp`: Fortino+ 2021, Leget+ 2021, Gomes+ 2025

The papers fit cubic polynomials to thousands of stars per exposure, where the polynomial's own uncertainty hardly matters, and none mentions adding it to the prediction. With 5 to 22 stars some of their steps are impossible, so:

| choice | what we do | alternative, and its ratios |
|---|---|---|
| hyperparameters | pooled over training exposures by marginal likelihood with the polynomial integrated out, as in the pilot | fitted to the residuals as if they were the field, as in the papers: 2.30, 1.53, 1.28, 1.25 |
| extra scatter | fitted, and added to the prediction; none of the papers describes one (Fortino+ replace the quoted errors by measured ones) | none: 3.15, 2.33, 2.14, 2.22 |
| weights of the polynomial | quoted errors plus the scatter; Fortino+ and Leget+ do not say | with a floor at the turbulence amplitude, as Gomes+ do (`poly_floor`): 1.92, 1.31, 1.15, 1.11 |
| kernel | Matern-3/2, as in the pilot | squared exponential 1.91, 1.32, 1.14, 1.11; exponential 1.94, 1.30, 1.14, 1.10 |

Not included: Fortino+'s curl-free coupling of the two coordinates, and Gomes+'s tabulated kernel, which needs far more pairs of stars than this field has.

### `treegp`: the same recipe through treegp 1.5.0

- **Kernel:** `AnisotropicVonKarman`, one Gaussian process per coordinate, with the tilt free.
- **Errors:** treegp wants 1σ errors. The fitted scatter goes in as `white_noise`, which treegp does not fit itself. `predict(return_cov=True)` returns the variance of the smooth field without it, so we add it. Leaving the scatter out gives 2.96, 2.17, 1.98, 2.05. Correlations between a star's two coordinates cannot be passed.
- **Mean:** `normalize=False`. By default treegp subtracts an unweighted mean and does not count its uncertainty. The polynomial already includes a constant. The default gives 1.88, 1.29, 1.13, 1.10.
- **Hyperparameters:** pooled over the training exposures, as for `fit_then_gp`, up to 99 stars. From 100 stars on, treegp's own maximum-likelihood fit to the exposure, started from the pooled kernel.
- **Why not its two-point fit?** Leget+'s fit to the two-dimensional two-point function (`own_fit="two-point"`) cannot work here. With 23 stars its bootstrap covariance is singular. Pooling the epochs does not help, because the same stars recur and give only about 250 distinct separations. On simulated exposures whose turbulence varied from one to the next (12 per case, 10×10 bins, several starting points) it was still unreliable at 800 stars: an error ratio of 1.7, against 1.01 for the likelihood fit and 1.8 for pooled hyperparameters. At 200 stars the three gave 3.2, 1.01 and 1.6.

### `local_linear`: El-Badry+ 2026, Appendix A.3 and A.4

| the paper leaves open | what we do | alternative, and its ratios |
|---|---|---|
| "beyond 4σ" in the rms that sets the factor | 4 times the rms, repeated until stable | 4 times the scatter estimated from the median: 2.83, 1.39, 1.19, 1.14 |
| one factor per exposure, or one per coordinate | one, over both coordinates | one each: 7.37, 1.56, 1.23, 1.09 |
| too few control stars within 2 mag | the 5 closest in magnitude | all stars as controls: 2.65, 1.30, 1.12, 1.09 |
| which scatter L minimises | rms of the better measured half of the stars, at the N being tested | L = 150″ always: 2.65, 1.29, 1.13, 1.09 |
| whether the 5 mas floor is a minimum or added in quadrature | added in quadrature | a minimum, as in the pilot: 2.78, 1.31, 1.11, 1.06 |
| whether a star's own error is floored too | no | yes: 2.72, 1.45, 1.35, 1.31 |
| the error of the local fit | exact for the weights used | (XᵀWX)⁻¹: 2.20, 1.30, 1.11, 1.06, but a lower log density from 15 stars on |

On this small field a longer L (300″, 600″) hardly helps. Two differences are forced on us. The paper measures the factor from each star's scatter about its own median over many epochs; a single tie has no median, so we use the reference position, which also counts constant offsets. The paper also fits a term in colour (and in magnitude for ZTF) first; our interface carries no colour, so any such correction should be applied to `u` beforehand, for every method alike.

The paper widens its magnitude window when fewer than 20 control stars qualify, so it expects more stars than this field has. Below about 10 the recipe is outside its intended range.

**Why not the pilot's 1.21?** The pilot's version was simplified. One change at a time, at ~22 stars:

| | error ratio |
|---|---|
| the pilot's code | 1.21 |
| the target star no longer helps to predict its own control stars | 1.26 |
| one factor over both coordinates | 1.19 |
| 4σ means 4 times the rms | 1.11 |
| control stars of similar brightness | 1.06 |
| 5 mas floor added in quadrature: the full recipe | 1.06 |

### BP3M (McKinnon+ 2024): not run

- **Inputs:** a [GaiaHub](https://github.com/AndresdPM/GaiaHub) output directory. Its own README names nothing else. The code reads, for each HST image, GaiaHub's 6-parameter transformation file, its matched star list (`.LNK`), the FITS header, and GaiaHub's tables of Gaia and HST measurements.
- **Model:** six linear terms per image, sampled by MCMC, with Gaia astrometry as the prior for each star. There is no distortion term and no extra scatter.
- **Other telescopes:** the statistics apply to any images, as the authors say. The code does not, without rewriting its input stage and error model; for simulated Roman images the same author wrote [separate code](https://github.com/KevinMcK95/gaia_roman_astrometry) (arXiv:2602.00310). BP3M takes each centroid error as 0.8 pixel times the fit-quality number `q` written by the HST tool hst1pass, and its priors on scale and skew (5×10⁻⁴) were set for ACS/WFC.
- **Stand-in:** for one exposure whose stars have Gaia priors, BP3M's model is `affine_quoted` apart from those narrow priors. `affine_scatter` adds a fitted scatter and is the kinder choice, so we use that.

## Tests

The suite checks that every method recovers a known affine exactly, with and without noise; that its errors match simulations from its own model with many stars, to about 2%; that the order of the stars and the origin do not matter; and that a star's own offset never affects its prediction. It also checks treegp against `fit_then_gp` with the same kernel, that blunders are rejected and good stars are not, and that the pilot's ratios come out.

To test the tests, 23 bugs were planted in copies of the code, one at a time. The suite catches 22. The other, a different origin for the polynomial, changes nothing but rounding.
