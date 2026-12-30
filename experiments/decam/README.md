# DECam: a dense stack on DES supernova field E1

Single-exposure pixel positions of 690 stars in a 0.322° × 0.335° patch (RA 7.655 to 8.095, Dec −43.175 to −42.840), seen by the Dark Energy Camera in g, r, i and z between November 2012 and July 2019, and matched to Gaia DR4. Half of the stars are too faint for Gaia.

| | |
|---|---|
| detections | 399,941 (g 58,966, r 88,774, i 95,020, z 157,181) |
| stars | 690: 353 in Gaia DR4, 337 not (DES r = 21.5 to 23.7, 5 to 95%) |
| exposures | 936 (g 176, r 203, i 205, z 352) on 191 nights over 6.7 yr; 60 to 300 s, median 200 s |
| airmass | g 1.02 to 2.13, r 1.02 to 2.17, i 1.03 to 1.97, z 1.03 to 2.31; above 1.5 in 15, 17, 25 and 39 exposures |
| CCD exposures | 1,941 (365 in g); both main CCDs (28 and 35) in 857 exposures, 226 on other CCDs |
| stars per main CCD exposure | median 245 (127 Gaia) on CCD 28, 210 (114 Gaia) on CCD 35; 176 in g and 221 to 229 in r, i, z |
| detections per star | median 702 |
| size | 28 MB, and 39 MB in `raw/` |

These and more are in `data/decam4/facts.json`, which `check.py` writes for the paper.

Exposures per year:

| | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|---|
| g | 19 | 27 | 37 | 27 | 35 | 24 | 6 | 1 |
| r | 32 | 28 | 40 | 31 | 40 | 26 | 6 | 0 |
| i | 23 | 30 | 40 | 35 | 44 | 26 | 7 | 0 |
| z | 34 | 54 | 67 | 73 | 68 | 51 | 5 | 0 |

E1 was chosen from the DES supernova fields and COSMOS because, of the DES fields, it has the most Gaia stars with G < 20, and hundreds of 150 to 200 s exposures that return to the same pointing within about 30″. COSMOS has more stars, but only 72 r exposures and uneven coverage.

The stars are then cut to those that catalogue flags call clean (`isolate.py`): 440 of 690, of which 201 are in Gaia.

## Running it

```bash
.venv/bin/python experiments/gaia/dr4.py sources decam   # the Gaia DR4 rows, once; nothing below asks Gaia
.venv/bin/python experiments/decam/fetch.py all          # 2 to 15 min, depending on how busy the service is; safe to re-run
.venv/bin/python experiments/decam/isolate.py            # which stars are clean, from DES and Gaia flags, never from residuals
.venv/bin/python experiments/decam/check.py              # 30 s; facts.json, check.json and the numbers below
.venv/bin/python experiments/decam/run.py prepare refraction learn solve single few loose color   # see its docstring
.venv/bin/python experiments/decam/fetch.py clean        # verify, then delete data/decam4/raw/
```

The first version of the data (Gaia DR3; r, i, z) is in `data/decam/`, and its scripts are at commit c2f48d7.

`run.py` takes the optics from the average of the archive's own pixel maps. An earlier version fitted a static map to the known stars, which put withheld stars up to 0.3" off; see "Static maps" in `docs/design.md`.

## What a joint model of these data must include

1. **Refraction that depends on the spectrum, above all in g.** At tan z = 1 a star shifts in g by −36 mas per magnitude of g−i, plus 3.7 mas per magnitude squared. That is not all: with g−i alone, adding g makes the parallaxes of bright stars worse, not better (scatter 1.59 mas instead of 1.24; see "End-to-end check"). See "Refraction" for what is left.
2. **Colour and magnitude terms in every CCD exposure**: g−i, magnitude and magnitude². Without them, parallaxes are wrong by several mas.
3. **Centroid errors scaled by about 1.33.** `sx` and `sy` are the published values, and they are too small.
4. **At least a cubic, or a shared static map, per CCD.** Optical distortion is 9 to 13 mas beyond an affine.
5. **Some shared error between exposures.** There is a fixed pixel pattern of 4 to 5 mas (the rings; see "Rings" below), and exposures minutes apart share another 12 mas².
6. **Blends of two colours.** A few clean stars have another place in g than in r, i and z: 4992508502137839360 by 164 mas. The median distance is 10 mas, the 95th percentile 45 mas.

## Gaia DR4 in this field

`data/gaia/decam_sources.parquet` has the rows. What differs from DR3, and matters here:

- Positions are at J2017.5, so use the `ref_epoch` column.
- **22 of the detected Gaia stars have no proper motion.** Fourteen are faint two-parameter solutions (`astrometric_params` = 3). Eight are bright (G = 13.5 to 16.6, `astrometric_params` = 2015), and had ordinary proper motions in DR3.
- **`ruwe` exists only for `astrometric_params` = 95.** A cut on RUWE therefore also removes stars with good motions but another solution (codes 31 and 2079).
- **`ipd_frac_multi_peak` = 0 can mean "not measured"**, when `visibility_periods_used` is 0 too. That is so for at least one member of all six pairs closer than 1″ in this patch, where DR3 often reported a second peak. `isolate.py` treats it as missing, and applies its 5 mas rule to neighbours in Gaia as well as in DES.
- G is 0.02 mag fainter than in DR3, and BP−RP is 0.2 to 0.4 mag redder for G > 20.

## Columns that need explaining

- `x`, `y`: SExtractor `X_IMAGE`, `Y_IMAGE` on the unresampled CCD image. On both main CCDs x runs along −Dec and y along +RA.
- `sx`, `sy`, `rho`: SExtractor's centroid error ellipse, rotated to pixels. NSC publishes it as `asemierr`, `bsemierr`, `thetaerr`, although its column descriptions call these uncertainties of the shape. The pipeline source shows they are `ERRA_WORLD`, `ERRB_WORLD`, `ERRTHETA_WORLD`, and the data confirm the orientation: residual correlations follow `rho` in sign and size. NSC's `raerr`, `decerr` are not used, because they include the rms of the CCD's fit.
- `star`: Gaia DR4 `source_id`, matched within 0.5″ at each exposure's epoch. Otherwise −(pix × 10¹⁰ + n) for NSC object `pix_n`, so −1651190000037542 is `165119_37542`.
- `color`: DES DR2 g−i for all stars, Gaia or not. PSF magnitudes where available, else coadd `MAG_AUTO` for stars too faint in g for one exposure, else converted from BP−RP for stars that saturate in DES. Two stars have none. For six of the `MAG_AUTO` stars g is fainter than 26, and the colour (3.1 to 6.4) is mostly noise.
- `mag`, `mag_err`: NSC `mag_auto` in the exposure's own band.
- `mjd`: middle of the exposure. NSC's `mjd` is the start: successive exposures are separated by the first one's exposure time plus 28.5 s, in all four bands.
- `exposures.parquet` also has `parent` (exposure name), `ccd`, `airmass`, `seeing` (″), `ha` and `parang` (hour angle and parallactic angle at the CCD's centre, deg), `tanz`, `n_star`, `n_gaia`, and NSC's own `nsc_rarms`, `nsc_decrms` (″) and `depth95`.
- `tanz`: tangent of the true zenith distance at the middle of the exposure and the centre of the patch (RA 7.875, Dec −43.0075), from astropy. At the CCD's own centre it differs by at most 0.009. `airmass` is the archive's, and belongs to the start of the exposure.
- `stars.parquet`, one row per star: `ra`, `dec` (Gaia DR4 at J2017.5, or DES DR2), DES `g`, `r`, `i`, `z` (PSF magnitude, else `MAG_AUTO`, else missing), `color`, `color_from` (`psf`, `auto`, `bp_rp` or empty) and `in_gaia`. For the 60 `auto` stars `color` is `MAG_AUTO` in both bands, so it is not exactly g − i of this table.
- `reference.parquet`: all 405 Gaia DR4 sources in the patch, with every column of the source file. 52 of them are never detected.

## Where the positions come from

NOIRLab Source Catalog DR2 (NSC; Nidever et al. 2021), which ran SExtractor on the observatory's calibrated single exposures.

- **`x`, `y` have had no astrometric correction.** Turbulence is fully present. They are isophotal centroids, which are noisier than windowed or PSF-fitted ones and shift with brightness when the image is asymmetric.
- **`ra`, `dec` are for comparison only.** On each CCD they are a cubic polynomial of `x`, `y`, to 0.07 mas in all 1,941 CCD exposures: the image header's map, plus NSC's own 4-term fit (offset, two gradients, cross term) to Gaia DR2 with proper motion but no parallax. That fit has already absorbed distortion on scales larger than a CCD.

## Queries

Run on 2026-12-28, 23:05 to 23:19 UTC, anonymously, at Astro Data Lab (`datalab.noirlab.edu/query/query`).

| table | rows | query |
|---|---|---|
| Gaia DR4 | 449 | none: the rows of `data/gaia/decam_sources.parquet` with ra between 7.64129 and 8.10871 and dec between −43.18500 and −42.83000 |
| DES DR2 | 16,175 | `select coadd_object_id, alphawin_j2000, deltawin_j2000, extended_class_coadd, extended_class_wavg, wavg_mag_psf_[griz], mag_auto_[griz], flags_[griz] from des_dr2.main where <same box>` |
| NSC objects | 75,954 | `select id, ra, dec, mjd, ndet, ndetg, ndetr, ndeti, ndetz, class_star from nsc_dr2.object where <same box>` |
| NSC CCDs | 10,907 | `select exposure, expnum, ccdnum, mjd, filter, exptime, airmass, ra, dec, nmeas, fwhm, rarms, decrms, ngaiamatch, depth95 from nsc_dr2.chip where instrument='c4d' and filter in ('g','r','i','z') and exptime between 59 and 301 and ra between 7.42189 and 8.32811 and dec between -43.34500 and -42.67000` |
| NSC measurements | 532,375 | 24 queries of up to 40 objects: `select measid, objectid, exposure, ccdnum, x, y, ra, dec, raerr, decerr, mag_auto, magerr_auto, asemierr, bsemierr, thetaerr, fwhm, flags from nsc_dr2.meas where objectid in (...) and filter in ('g','r','i','z')` |

`data/decam4/queries.jsonl` has the exact text of all 27.

## Cuts

| step | detections left | removed |
|---|---|---|
| measurements fetched | 532,375 | |
| in a 60 to 300 s exposure | 466,121 | 66,254 |
| not saturated (SExtractor flag 4) | 466,105 | 16 |
| inside the patch | 428,345 | 37,760 |
| at least 30 px from a CCD edge | 424,016 | 4,329 |
| matched to a star | 401,938 | 22,078 |
| in Gaia, or seen at least 10 times | 401,924 | 14 |
| CCD exposure has ≥ 15 Gaia stars, ≥ 40 stars and a valid NSC fit | 399,941 | 1,983 |

- **Stars** are all Gaia sources, except those DES resolves as galaxies (class 3, G > 17), plus DES DR2 high-confidence stars to r = 23.75. These are point sources, so quasars are included.
- **Edges:** within 20 px of an edge, positions are pulled by up to 0.2″.
- **CCD exposures:** the last cut removes 77 of 2,018.
- **NSC's own cuts** come first: it drops masked pixels, truncated objects and S/N < 5, and rejects whole exposures for cloud, seeing above 2″ or a failed fit. That removed 181 of the 1,040 exposures listed for CCD 28, and 46 of the 203 in g.

Clean stars, from `isolate.py`:

| a star is not clean if | stars | for this reason alone |
|---|---|---|
| a DES neighbour within 4″ pulls its centroid by more than 5 mas | 131 | 58 |
| DES flags it in g, r, i or z | 167 | 80 |
| it does not look like a star in DES | 42 | 23 |
| Gaia saw a second peak in more than 2% of its transits | 1 | 0 |
| a Gaia neighbour within 4″ pulls its centroid by more than 5 mas | 7 | 1 |
| it is not in the DES coadd | 1 | 0 |

## The second field: exposures as short as Rubin's

`FIELD=short` before any script of this folder switches to the DES calibration field SDSS J2300+0000 (`fields.py`): RA 344.841 to 345.163, Dec −0.1665 to 0.1685, on the same two CCDs, 28 and 35. DES observed it at the beginning and the end of most nights.

| | |
|---|---|
| detections | 273,119 (g 44,017, r 68,588, i 82,659, z 77,855) |
| stars | 695: 454 in Gaia DR4, 241 not (DES r up to 22.75); 414 are clean, 248 of them in Gaia |
| exposures | 729 (g 176, r 182, i 190, z 181) on 203 nights from 2012-10-03 to 2019-11-15; 15 to 30 s, median 15 s |
| airmass | 1.16 to 2.68, median 1.43 |

The data come from the same three tables as those of E1, with the same cuts, fetched on 2026-12-30 (UTC); `data/short/queries.jsonl` has the exact queries. Gaia is not queried: the field lies in the part of Stripe 82 whose DR4 rows are on disk already, and `experiments/gaia/chromatic.py short` cuts them out. Detections left after each cut:

| step | detections left |
|---|---|
| measurements fetched | 380,621 |
| in a 15-30 s exposure | 334,292 |
| not saturated | 334,279 |
| inside the patch | 315,861 |
| at least 30 px from the CCD edges | 312,455 |
| matched to a star | 273,766 |
| in Gaia or seen >= 10 times | 273,667 |
| in a CCD exposure that is kept | 273,119 |

What is different here:

- **Turbulence dominates.** The kernel is curl-free; the known stars prefer it to the Matérn-3/2 kernel of E1 by 2132 ± 143 in log density (`run.py kernels`, `short/kernels.json`).
- **The pointing drifted.** The field moved by 73 pixels across the detectors in declination between the seasons of 2015 and 2018 (`pointing_by_season_pixels` in facts.json). That is how the rings were found (below).
- **Refraction is as strong as predicted in g** (1.00 ± 0.02 of the prediction) **and somewhat weaker in r** (0.92 ± 0.02) **and i** (0.91 ± 0.04), for which we have no explanation. Many exposures were taken at an airmass near 2. The strength in each band is learned, as in E1, so that no result depends on the prediction here.

## Rings

The silicon of the two CCDs has circular growth rings that displace stars along the radius, by 7 mas (rms) and up to about 20 mas (`rings.py`; Plazas et al. 2014, Bernstein et al. 2017). The two fields agree on where the centers are to about 10 pixels, and rings learned in one field alone lower chi2 in the other by about two thirds of what its own do. They are weaker in z than in g, r and i, as they should be. With the rings taken out, the error that the exposures of a block share in E1 falls from about 20% to 11% of a star's error in one exposure.

What is left after them as a function of the column or the row alone does not carry over from one field to the other, except perhaps along x on CCD 35, and is not corrected.

## Compared with the first version

- **New:** 58,966 detections in 176 g exposures.
- **The r, i and z detections are the same**, except for 18 of 340,993. Sixteen are of 4992509537225080832, which has no proper motion in DR4: it moves by 0.12″/yr (DR3), and so leaves the 0.5″ match circle before mid-2013. The other two are stray detections.
- **All 685 stars are still there, and five are new:** four bright stars that saturate in every r, i and z exposure, and a companion that DR4 lists 0.42″ from its primary.
- **353 stars are in Gaia instead of 340:** the five new ones, and nine with G = 21.1 to 21.4 that DR3 lacks. One DR3 source is not in DR4 (4992509124908430976, G = 21.3) and is kept as a DES star. Four stars have new source_ids, so compare the versions by position.
- **The same 440 stars are clean.** Eight more of them are in Gaia.
- **Colours are fixed for nine bright stars.** The DES coadd masks the cores of saturated stars, so their `MAG_AUTO` comes out magnitudes too faint, and the first version took g−i from it: up to 3 mag wrong. `MAG_AUTO` is now used only for i = 19 to 25. None of the nine is clean.
- **Nights are counted from noon to noon.** The first version has 188 of them on that count, not 189.

## Checks

From `check.py`, main CCDs only. Units are mas per coordinate, ξ east and η north. "Bright" is Gaia G = 15.52 to 19.02, which is 15.5 to 19 on the scale of DR3.

**Refraction**, seen directly: shift of a bright star towards the zenith at tan z = 1, from the residuals of cubic fits. The shift across that direction should be zero.

| | per mag of g−i, at g−i = 1.5 | per mag² | across, per mag |
|---|---|---|---|
| g | −35.7 ± 0.4 | +3.7 ± 0.4 | 0.0 ± 0.4 |
| r | −9.4 ± 0.3 | −2.5 ± 0.3 | −0.5 ± 0.2 |
| i | −4.1 ± 0.2 | −1.4 ± 0.3 | +0.1 ± 0.2 |
| z | −0.6 ± 0.2 | −0.5 ± 0.2 | −0.2 ± 0.2 |

A curve in g−i does not describe every star. In a separate exploratory fit (not in `check.py`), the clean stars with G < 20 differ from it by 4.3 mas in g and by about 1 mas in r, i and z, after subtracting the errors. The largest departures are of quasars (4992698511490557952 +24 mas, 4992673050924382336 +22 mas) and of a white dwarf candidate (4992504275889972992, −17 mas). Taking the curve out before the end-to-end check does not improve the parallaxes. That is why the refraction of a star should come from its own spectrum where Gaia has one, as in `run.py`.

**Zenith distance.** For exposures pointed at the field, sec z at the start of the exposure agrees with the archive's airmass: median difference −0.0002, rms 0.004 (of which 0.003 is rounding), largest 0.023 at airmass 2.31. In the middle of the exposure the rms is 0.009.

**Fit to Gaia.** Rms of bright stars, median over CCD exposures, as measured and with that refraction removed (each one is in `data/decam4/check_fits.parquet`):

| | affine ξ | affine η | cubic ξ | cubic η |
|---|---|---|---|---|
| g | 27.8, 17.8 | 18.0, 17.5 | 24.0, 11.8 | 14.3, 13.1 |
| r | 17.5, 16.2 | 15.3, 15.2 | 11.2, 9.7 | 11.5, 11.2 |
| i | 16.9, 16.4 | 14.1, 14.1 | 9.7, 8.9 | 10.2, 10.1 |
| z | 16.5, 16.4 | 14.1, 14.1 | 9.0, 9.0 | 9.2, 9.2 |

With the refraction removed, the part that repeats in every exposure is 12.7 and 8.8 mas for the affine, 3.9 and 5.0 mas for the cubic. The cubic hangs on few stars near the corners: without one of them (4992484072363820160), the 5.0 mas becomes 6.4.

**Two-point correlation** of bright-star residuals in mas², after removing the refraction and the repeating part. Fitting makes even white noise look anti-correlated, and "corrected" has that taken out.

| separation (′) | one affine per CCD | corrected | one affine for both CCDs | corrected |
|---|---|---|---|---|
| 0–1 | 11.7 ± 0.8 | 19.1 | 33.5 ± 1.8 | 38.2 |
| 1–2 | 12.7 ± 0.6 | 19.5 | 30.0 ± 1.3 | 33.9 |
| 2–3 | 4.6 ± 0.4 | 11.1 | 20.1 ± 0.9 | 23.9 |
| 3–4 | −0.1 ± 0.3 | 5.6 | 8.1 ± 0.6 | 11.8 |
| 4–5 | −2.4 ± 0.3 | 2.1 | −1.0 ± 0.4 | 2.0 |
| 5–6 | −3.6 ± 0.3 | −0.2 | −4.2 ± 0.4 | −1.3 |
| 6–8 | −5.0 ± 0.3 | −3.0 | −10.1 ± 0.6 | −7.7 |
| 8–10 | −4.2 ± 0.3 | −3.3 | −8.9 ± 0.4 | −7.2 |

- Coherent distortion is there, at about 6 mas (√36), and reaches zero at 4 to 6′. The true coherence is longer, because the affine removes the largest scales.
- It varies a lot: 3.0 / 4.9 / 8.1 mas for 16 / 50 / 84% of exposures.
- **It is the smaller part of the scatter.** Of 120 mas² in total, 89 mas² (9 mas) is uncorrelated between neighbouring stars.
- A cubic per CCD removes nearly all the coherent part.
- The refraction has to come out first. In g it is larger than the coherent part, and different for neighbours of different colour.

**Fixed pixel pattern and shared error.** Half the squared difference of a star's cubic residual between two exposures, in mas²:

| pixel offset | 0–5 | 5–10 | 10–20 | 20–40 | 40–80 |
|---|---|---|---|---|---|
| different nights, ξ | 59 | 62 | 64 | 69 | 72 |
| different nights, η | 55 | 58 | 64 | 75 | 81 |
| within 15 min, ξ | 47 | 48 | 52 | 61 | 73 |
| within 15 min, η | 42 | 46 | 55 | 68 | 83 |

**Quoted centroid errors.** Scatter about each star's own five-parameter motion follows observed² = (1.33 × quoted)² + 9.4² mas². The factor stays between 1.24 and 1.41 from S/N 250 to 10 and reaches 1.66 at S/N 7. The 9.4 mas includes the error of a frame fitted to only half of the Gaia stars.

**End-to-end check.** DECam minus Gaia DR4 for stars left out of the frame fit, as median ± error (robust scatter):

| | | G < 19 | G 19–20 | G 20–21 |
|---|---|---|---|---|
| cubic only, g r i z | parallax (mas) | −2.04 ± 0.70 (5.5) | +1.33 ± 0.68 (4.3) | +3.59 ± 0.62 (4.7) |
| | pm RA (mas/yr) | +0.04 ± 0.06 (0.44) | −0.01 ± 0.07 (0.41) | +0.16 ± 0.10 (0.74) |
| | pm Dec (mas/yr) | −0.14 ± 0.07 (0.57) | +0.16 ± 0.09 (0.59) | +0.24 ± 0.12 (0.86) |
| + colour, magnitude, r i z | parallax (mas) | −0.19 ± 0.16 (1.24) | −0.26 ± 0.18 (1.11) | −0.08 ± 0.26 (1.91) |
| | pm RA (mas/yr) | −0.15 ± 0.06 (0.48) | +0.03 ± 0.06 (0.37) | +0.12 ± 0.09 (0.70) |
| | pm Dec (mas/yr) | +0.01 ± 0.10 (0.77) | +0.07 ± 0.13 (0.79) | +0.18 ± 0.16 (1.21) |
| + colour, magnitude, g r i z | parallax (mas) | −0.34 ± 0.20 (1.59) | −0.28 ± 0.19 (1.18) | −0.10 ± 0.22 (1.67) |
| | pm RA (mas/yr) | +0.03 ± 0.06 (0.43) | +0.04 ± 0.06 (0.37) | +0.10 ± 0.10 (0.74) |
| | pm Dec (mas/yr) | −0.08 ± 0.08 (0.65) | +0.07 ± 0.10 (0.60) | −0.01 ± 0.12 (0.87) |

The field rises in August and sets in January, so anything that grows with hour angle looks like parallax. Two things do: refraction, and a brightness-dependent shift that the first version of the data showed in r, i and z. The second is probably the isophotal centroids, but that is an inference.

**Suspect stars.** Fourteen stars scatter more than twice as much as expected (median over five random halves of the stars; `check.json` lists them). Nine of them are not clean anyway. Of the five clean ones, two have another place in g than in r, i and z, by 164 and 89 mas, so they are probably blends (4992508502137839360, 4992672024427510528). The other three lie within 50 px of a CCD edge, where the check's own cubic is weak; one of them is the white dwarf candidate, the bluest star of the set. All are kept, because cutting on scatter would flatter any test of the errors.

## Not verified

- How the observatory pipeline made the map in the image headers. Using `x`, `y` avoids the question.
- What causes all of the 9 mas that is uncorrelated between bright stars. Centroid error (1.33 × quoted, 46 mas²) and the fixed pattern (20 mas²) make up about 75% of the 89 mas².
- What DR4's `astrometric_params` codes 2015 and 2079 stand for. Here only their consequences count.

## If better centroids are needed

The images would allow windowed or PSF-fitted centroids, which should lower the uncorrelated scatter and remove the brightness-dependent shift. Not started. At about 10 MB per CCD (an assumed figure, not checked), both CCDs of all 857 exposures come to about 17 GB; 100 exposures come to about 2 GB, the limit for a data set. Weight and mask images would add to that.

## From the images

Three scripts start from public DECam images in NOIRLab's archive instead of a catalog. `zoom_fetch.py` downloads one detector of many exposures. No login is needed.

`zoom.py` shows what registration changes in a stack. On detector 11 of field E1, in g, there is a red dwarf that moves by 0.32 arcsec per year and a quasar that does not. The 65 exposures from 2013 to 2025 are registered with stars taken to be at rest, with affine ties to DR4, and with our model. The star is followed with a fit to all images at once.

`pixels.py` measures every isolated object on detector 28 of the eight shallow supernova fields, in i, on up to four nights a year: Gaia stars, fainter stars, quasars, and 300 to 460 galaxies in each field. Stars and galaxies are told apart by their size in the stack, where stars scatter by about 1%. It then compares what holds the frame: Gaia stars, all stars and quasars, or galaxies at rest.

- `measure` finds the objects in the stack and measures them in each image, in a Gaussian window.
- `learn` finds the statistics of the distortion and the noise of each object, and saves the equations of the images.
- `solve` gives the motions of the withheld Gaia stars for each choice. Run `learn` for all fields first: errors of the detector imitate small motions while the pointing drifts over the years, and their size is learned from the Gaia stars of all fields together that are not withheld.
- `pool` puts the fields together.

The windowed centroids do not shift with brightness as those of the catalog do: galaxies and faint stars have no spurious parallax.
