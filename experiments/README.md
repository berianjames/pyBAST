# Experiments

Everything the two papers report is made here, from public data. Paper I (`ms.tex`) is about ties with priors on the camera, the air and the
objects, Paper II (`stacks.tex`) about deep stacks. The chain is

```
public archives → */fetch.py → data/ (not in git) → */run.py → results/*.json → paper.py → macros in the manuscripts
                                                                              → figures.py → figures
```

Run all of it, or one part, with `experiments/reproduce.sh data sdss decam images simulations rubin paper`.

## Tracing a number

Each file in `results/` starts with a block `made`: the command, the commit, whether the code was exactly that commit (`clean`), the versions of
Python, NumPy and SciPy, the settings, and the SHA-256 of every file that was read. `results/index.tsv` lists every number in the papers: the
macro, what is printed, the full value, the paper that uses it, the result file with the place in it, and the command that made that file. In the
manuscripts, each line of `results.tex` and `results_stacks.tex` ends with the same source. To follow one number:

```bash
rg AirOne experiments/results/index.tsv
```

`python experiments/paper.py check` fails if a manuscript and the results disagree, if a macro is not defined, or if a number of our own is typed
into the text. `paper.py` refuses a value that does not come from a result file.

## Scripts

| script | what it does | results |
|---|---|---|
| `gaia/dr4.py` | Gaia DR4 sources and BP/RP spectra of the two fields, from ESA's public bulk files | |
| `gaia/chromatic.py` | how strongly the air refracts each star in each filter, from its spectrum and colors; `published`: against Bernstein et al. 2017 | `gaia/` |
| `sdss/fetch.py`, `check.py` | single-epoch pixel positions in Stripe 82, matched to DR4; every frame of the fast white dwarfs | `sdss/facts` |
| `sdss/run.py` | images; the shared terms (distortion, optics, air) and hyperparameters; the few-star test; four treatments of color; parallaxes and motions against DR4 | `sdss/images`, `refraction`, `refraction_color`, `score*`, `pooled`, `color*`, `motions*` |
| `sdss/sensitivity.py` | the few-star test with less training, other kernels, outside the reference stars, and with no other images | `sdss/sensitivity*` |
| `sdss/dwarfs.py` | the ten fast white dwarfs, with eight kinds of tie, and with five reference stars per image | `sdss/dwarfs*` |
| `sdss/posterior.py` | parallax, position and motion of the ten white dwarfs by Markov chain Monte Carlo, against DR4 | `sdss/dwarfs_posterior`, `dwarf_corner.pdf`, `dwarfs_corners.pdf` |
| `sdss/traditional.py` | the same posteriors with an ordinary affine fit in place of our tie, and one Gaussian error per image | `sdss/dwarfs_traditional`, `dwarfs_corners_traditional.pdf` |
| `sdss/example.py` | two single images in detail, for figures | `sdss/example_*` |
| `decam/fields.py` | the two DECam fields: E1, and one with exposures as short as Rubin's. `FIELD=short` before any script of this folder picks the second | |
| `decam/fetch.py`, `isolate.py`, `check.py` | a DECam field: pixel positions, clean stars | `decam/facts`, `short/facts` |
| `decam/rings.py` | the rings of the two detectors, learned from both fields | `decam/rings` |
| `decam/run.py` | refraction star by star in four bands, and the shift with brightness; the stack solution; single exposures; the few-star and color tests; two kernels for the short exposures | `decam/`, `short/` |
| `decam/whole.py` | the complete stack as one fit: objects, their population, the shift with brightness and the noise of every star in turns; the same with few Gaia stars, and with simulated positions. For Paper II | `decam/whole*`, `short/whole*` |
| `decam/hidden.py` | a field with few Gaia stars, or none: the other stars left out, at rest, with a wide prior around zero or around their mean, or drawn from a population learned in the same fit. `pairs` and `population` are for Paper I, `epochs` for Paper II | `decam/hidden*` |
| `decam/zoom_fetch.py` | single detectors of public DECam images, from NOIRLab's archive | |
| `decam/zoom.py` | real images from 2013 to 2025 registered in three ways and stacked: a faint star that moves and a quasar that does not. For Paper II | `zoom/` |
| `decam/pixels.py` | stars, galaxies and quasars measured in the images of eight deep fields, and what holds the frame: Gaia stars, all stars, or galaxies at rest. For Paper II | `pixels/` |
| `benchmark/` | the brown dwarfs of Lang et al. (2009) with our registration of the same survey, and in later DECam images; see its README. For Paper II | `benchmark/` |
| `published/ties.py` | published ties of supernovae to images from before the explosion (`published/supernovae.tsv`), and what quoting the scatter does to their errors | `published/` |
| `dense/` | solutions of a stack (`stacks.py`), noise that epochs share (`noise.py`) | |
| `rubin/schedule.py`, `simulate.py` | the visits that Rubin's official schedule makes to the second DECam field in ten years, and stacks of them, simulated with the turbulence that Rubin has measured. A forecast that is in neither paper | `rubin/` |
| `rubin/dp2.py` | queries for the real visits of Data Preview 2, for someone with an account on the Rubin Science Platform. Not run yet | |
| `simulations/run.py` | few-star ties in three simulated worlds | `simulations/` |
| `stripe82/` | **the blind test from DR3 to DR4. Frozen: do not edit.** Its README says how to verify it at commit `1b74732` | `stripe82/` |
| `blind.py` | summarizes the blind test for the paper | `stripe82/summary` |
| `baselines/` | the rival methods, with tests and the choices made where a paper is ambiguous | |
| `timing.py` | how long a tie takes | `timing` |
| `fewstar.py`, `colors.py`, `record.py` | shared: the few-star test, its version by color of the target, and tracing | |
| `figures.py`, `paper.py` | figures and macros, from `results/` only | `index.tsv` |

Tests: `pytest experiments`. Rules for the experiments are in `docs/design.md`.
