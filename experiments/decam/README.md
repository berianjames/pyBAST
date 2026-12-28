# DECam: a dense stack on DES supernova field E1

Single-exposure pixel positions of 685 stars in a 0.32° × 0.33° patch (RA 7.655 to 8.095, Dec −43.175 to −42.840), seen by the Dark Energy Camera in r, i and z between November 2012 and November 2018. Half of the stars are too faint for Gaia.

| | |
|---|---|
| detections | 340,993 |
| stars | 685: 340 in Gaia DR3, 345 not (r = 21.5 to 23.8, 5 to 95%) |
| exposures | 760 (r 203, i 205, z 352) on 189 nights over 6.1 yr; 60 to 300 s, median 200 s |
| CCD exposures | 1,576; both main CCDs (28 and 35) in 700 exposures, 176 from other pointings |
| stars per main CCD exposure | median 250 (122 Gaia) on CCD 28, 213 (111 Gaia) on CCD 35 |
| detections per star | median 650 |
| size | 24 MB |

Exposures per year:

| | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 |
|---|---|---|---|---|---|---|---|
| r | 32 | 28 | 40 | 31 | 40 | 26 | 6 |
| i | 23 | 30 | 40 | 35 | 44 | 26 | 7 |
| z | 34 | 54 | 67 | 73 | 68 | 51 | 5 |

E1 was chosen from the DES supernova fields and COSMOS because, of the DES fields, it has the most Gaia stars with G < 20, and hundreds of 150 to 200 s exposures that return to the same pointing within about 30″. COSMOS has more stars, but only 72 r exposures and uneven coverage.

The stars are then cut to those that catalogue flags call clean (`isolate.py`): 440 of 685, of which 369 have enough detections and 151 are in Gaia.

## Running it

```bash
.venv/bin/python experiments/decam/fetch.py all      # about 2 min when the service is quiet; safe to re-run
.venv/bin/python experiments/decam/check.py          # 10 to 20 s; prints the numbers below
.venv/bin/python experiments/decam/isolate.py        # which stars are clean, from DES and Gaia flags, never from residuals
.venv/bin/python experiments/decam/run.py            # prepare, learn, solve, single, few: about 6 min on 16 cores
.venv/bin/python experiments/decam/fetch.py clean    # verify, then delete data/decam/raw/
```

`run.py` takes the optics from the average of the archive's own pixel maps. An earlier version fitted a static map to the known stars, which put withheld stars up to 0.3" off; see "Static maps" in `docs/design.md`.

## What a joint model of these data must include

1. **Colour and magnitude terms in every CCD exposure**: g−i, magnitude and magnitude². Without them, parallaxes are wrong by several mas (see "End-to-end check").
2. **Centroid errors scaled by about 1.33.** `sx` and `sy` are the published values, and they are too small.
3. **At least a cubic, or a shared static map, per CCD.** Optical distortion is 8 to 11 mas beyond an affine.
4. **Some shared error between exposures.** There is a fixed pixel pattern of 3 to 5 mas, and exposures minutes apart share another 9 to 16 mas².

## Columns that need explaining

- `x`, `y`: SExtractor `X_IMAGE`, `Y_IMAGE` on the unresampled CCD image. On both main CCDs x runs along −Dec and y along +RA.
- `sx`, `sy`, `rho`: SExtractor's centroid error ellipse, rotated to pixels. NSC publishes it as `asemierr`, `bsemierr`, `thetaerr`, although its column descriptions call these uncertainties of the shape. The pipeline source shows they are `ERRA_WORLD`, `ERRB_WORLD`, `ERRTHETA_WORLD`, and the data confirm the orientation: residual correlations follow `rho` in sign and size. NSC's `raerr`, `decerr` are not used, because they include the rms of the CCD's fit.
- `star`: Gaia DR3 `source_id`, matched within 0.5″ at each exposure's epoch. Otherwise −(pix × 10¹⁰ + n) for NSC object `pix_n`, so −1651190000037542 is `165119_37542`.
- `color`: DES DR2 g−i for all stars, Gaia or not. PSF magnitudes where available, else coadd `MAG_AUTO`, else converted from BP−RP for stars that saturate in DES. Two stars have none.
- `mag`, `mag_err`: NSC `mag_auto` in the exposure's own band.
- `mjd`: middle of the exposure. NSC's `mjd` is the start: successive exposures are separated by the first one's exposure time plus 28.5 s.
- `exposures.parquet` also has `parent` (exposure name), `ccd`, `airmass`, `seeing` (″), `ha` and `parang` (hour angle and parallactic angle, deg), `n_star`, `n_gaia`, and NSC's own `nsc_rarms`, `nsc_decrms` (″) and `depth95`.

## Where the positions come from

NOIRLab Source Catalog DR2 (NSC; Nidever et al. 2021), which ran SExtractor on the observatory's calibrated single exposures.

- **`x`, `y` have had no astrometric correction.** Turbulence is fully present. They are isophotal centroids, which are noisier than windowed or PSF-fitted ones and shift with brightness when the image is asymmetric.
- **`ra`, `dec` are for comparison only.** On each CCD they are exactly a cubic polynomial of `x`, `y` (to 0.013 mas, 41 CCD exposures tested): the image header's map, plus NSC's own 4-term fit (offset, two gradients, cross term) to Gaia DR2 with proper motion but no parallax. That fit has already absorbed distortion on scales larger than a CCD.

## Queries

Run on 2026-12-28, 20:07 UTC, anonymously. Everything came from Astro Data Lab (`datalab.noirlab.edu/query/query`). ESA's Gaia archive answered 503 on every try, so Gaia DR3 is Data Lab's copy. Checked against VizieR (I/355/gaiadr3): the same 391 stars in the patch, with every column equal to rounding.

| table | rows | query |
|---|---|---|
| Gaia DR3 | 433 | `SELECT <the 26 columns of reference.parquet> FROM gaia_dr3.gaia_source WHERE ra between 7.64129 and 8.10871 and dec between -43.18500 and -42.83000` |
| DES DR2 | 16,175 | `select coadd_object_id, alphawin_j2000, deltawin_j2000, extended_class_coadd, extended_class_wavg, wavg_mag_psf_[griz], mag_auto_[griz], flags_[griz] from des_dr2.main where <same box>` |
| NSC objects | 75,954 | `select id, ra, dec, mjd, ndet, ndetr, ndeti, ndetz, class_star from nsc_dr2.object where <same box>` |
| NSC CCDs | 8,755 | `select exposure, expnum, ccdnum, mjd, filter, exptime, airmass, ra, dec, nmeas, fwhm, rarms, decrms, ngaiamatch, depth95 from nsc_dr2.chip where instrument='c4d' and filter in ('r','i','z') and exptime between 59 and 301 and ra between 7.42189 and 8.32811 and dec between -43.34500 and -42.67000` |
| NSC measurements | 426,333 | 24 queries of up to 40 objects: `select measid, objectid, exposure, ccdnum, x, y, ra, dec, raerr, decerr, mag_auto, magerr_auto, asemierr, bsemierr, thetaerr, fwhm, flags from nsc_dr2.meas where objectid in (...) and filter in ('r','i','z')` |

`data/decam/queries.jsonl` has the exact text of all 28.

## Cuts

| step | detections left |
|---|---|
| measurements fetched | 426,333 |
| in a 60 to 300 s exposure | 393,629 |
| not saturated (SExtractor flag 4) | 393,617 |
| inside the patch | 362,109 |
| at least 30 px from a CCD edge | 358,466 |
| matched to a star | 342,504 |
| in Gaia, or seen at least 10 times | 342,494 |
| CCD exposure has ≥ 15 Gaia stars, ≥ 40 stars and a valid NSC fit | 340,993 |

- **Stars** are all Gaia sources, except those DES resolves as galaxies (class 3, G > 17), plus DES DR2 high-confidence stars to r = 23.75. These are point sources, so quasars are included.
- **Edges:** within 20 px of an edge, positions are pulled by up to 0.2″.
- **NSC's own cuts** come first: it drops masked pixels, truncated objects and S/N < 5, and rejects whole exposures for cloud, seeing above 2″ or a failed fit. That removed 135 of the 837 exposures listed for CCD 28.

## Checks

From `check.py`, main CCDs only. Units are mas per coordinate, ξ east and η north. "Bright" is Gaia G = 15.5 to 19.

**Fit to Gaia.** Rms of bright stars, 16 / 50 / 84% of CCD exposures (each one is in `data/decam/check_fits.parquet`):

| | ξ | η |
|---|---|---|
| affine | 13.5 / 16.9 / 21.3 | 11.4 / 14.5 / 18.9 |
| cubic | 6.9 / 9.9 / 14.5 | 8.0 / 10.2 / 13.3 |

The part that repeats in every exposure is 11.4 and 8.2 mas for the affine, 3.7 and 4.1 mas for the cubic.

**Two-point correlation** of bright-star residuals in mas², after removing the repeating part. Fitting makes even white noise look anti-correlated, and "corrected" has that taken out.

| separation (′) | one affine per CCD | corrected | one affine for both CCDs | corrected |
|---|---|---|---|---|
| 0–1 | 12.1 ± 1.0 | 19.4 | 34.5 ± 1.9 | 38.6 |
| 1–2 | 14.1 ± 0.8 | 20.5 | 30.8 ± 1.4 | 34.4 |
| 2–3 | 5.5 ± 0.4 | 11.8 | 21.0 ± 1.1 | 24.7 |
| 3–4 | 0.9 ± 0.4 | 6.4 | 9.5 ± 0.7 | 12.9 |
| 4–5 | −2.9 ± 0.3 | 1.5 | −0.8 ± 0.4 | 2.1 |
| 5–6 | −3.3 ± 0.3 | 0.0 | −4.0 ± 0.4 | −1.3 |
| 6–8 | −5.5 ± 0.3 | −3.6 | −10.3 ± 0.5 | −8.0 |
| 8–10 | −4.8 ± 0.4 | −3.8 | −9.6 ± 0.5 | −8.1 |

- Coherent distortion is there, at about 6 mas (√36), and reaches zero at 4 to 6′. The true coherence is longer, because the affine removes the largest scales.
- It varies a lot: 3.1 / 4.8 / 8.1 mas for 16 / 50 / 84% of exposures.
- **It is the smaller part of the scatter.** Of 115 mas² in total, 84 mas² (9 mas) is uncorrelated between neighbouring stars.
- A cubic per CCD removes nearly all the coherent part.

**Fixed pixel pattern and shared error.** Half the squared difference of a star's cubic residual between two exposures, in mas²:

| pixel offset | 0–5 | 5–10 | 10–20 | 20–40 | 40–80 |
|---|---|---|---|---|---|
| different nights, ξ | 62 | 64 | 66 | 70 | 71 |
| different nights, η | 45 | 48 | 53 | 64 | 70 |
| within 15 min, ξ | 46 | 45 | 47 | 59 | 66 |
| within 15 min, η | 36 | 39 | 44 | 61 | 72 |

**Quoted centroid errors.** Scatter about each star's own five-parameter motion follows observed² = (1.33 × quoted)² + 9.1² mas². The factor stays between 1.27 and 1.42 from S/N 320 to 10 and reaches 1.65 at S/N 7. The 9.1 mas includes the error of a frame fitted to only half of the Gaia stars.

**End-to-end check.** DECam minus Gaia for stars left out of the frame fit, as median ± error (robust scatter):

| | | G < 19 | G 19–20 | G 20–21 |
|---|---|---|---|---|
| cubic only | parallax (mas) | −1.66 ± 0.51 (4.0) | +0.51 ± 0.57 (3.6) | +3.80 ± 0.40 (2.8) |
| | pm RA (mas/yr) | +0.05 ± 0.07 (0.5) | +0.05 ± 0.09 (0.6) | +0.03 ± 0.11 (0.8) |
| | pm Dec (mas/yr) | −0.08 ± 0.07 (0.6) | 0.00 ± 0.12 (0.8) | +0.40 ± 0.14 (1.0) |
| + colour, magnitude | parallax (mas) | −0.09 ± 0.18 (1.4) | −0.39 ± 0.26 (1.6) | +0.28 ± 0.31 (2.2) |
| | pm RA (mas/yr) | +0.01 ± 0.08 (0.6) | +0.02 ± 0.08 (0.5) | +0.05 ± 0.15 (1.0) |
| | pm Dec (mas/yr) | −0.07 ± 0.10 (0.8) | −0.04 ± 0.13 (0.8) | +0.10 ± 0.13 (0.9) |

The field rises in August and sets in January, so anything that grows with hour angle looks like parallax. Two things do: refraction, which depends on colour (strong in r, weaker in i, negligible in z), and a brightness-dependent shift in all three bands. The second is probably the isophotal centroids, but that is an inference. In a separate exploratory fit to an earlier build (not in `check.py`), the shift towards the zenith for bright stars was −10.5, −5.0 and −0.5 mas per magnitude of BP−RP per tan(zenith distance) in r, i and z.

**Suspect stars.** Ten stars scatter more than twice as much as expected and are probably blends. `check.json` lists them. They are kept, because cutting on scatter would flatter any test of the errors.

## Not verified

- How the observatory pipeline made the map in the image headers. Using `x`, `y` avoids the question.
- What causes all of the 9 mas that is uncorrelated between bright stars. Centroid error (1.33 × quoted, 32 mas²) and the fixed pattern (17 mas²) make up about 60% of the 84 mas². Colour terms in r and i are part of the rest.

## If better centroids are needed

The images would allow windowed or PSF-fitted centroids, which should lower the uncorrelated scatter and remove the brightness-dependent shift. Not started. At about 10 MB per CCD (an assumed figure, not checked), both CCDs of all 700 exposures come to about 14 GB; 100 exposures come to about 2 GB, the limit for a data set. Weight and mask images would add to that.
