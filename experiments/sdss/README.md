# SDSS Stripe 82: many epochs of single-frame positions for Gaia DR4 stars

One sky area (RA 340 to 346 deg, |Dec| < 1.29) imaged by SDSS about 70 times between 1998 and 2007. An exposure is one
r-band frame, `run-camcol-field`, 2048 × 1489 pixels of 0.396" (13.5' × 9.8'), with `x` = colc and `y` = rowc.

Fetched on 2026-12-28. Files are in `data/sdss/`, in the format of `docs/design.md`:

| file | rows | |
|---|---|---|
| `detections.parquet` | 1,345,667 | one star in one frame |
| `exposures.parquet` | 11,105 | frames, from 155 runs on 153 nights, in 72 patches |
| `reference.parquet` | 31,493 | Gaia DR4 stars; 17,780 of them have 40 epochs or more |
| `dwarf_*.parquet` | 101,609 / 855 / 3,120 | the same three tables for the frames that hold a fast white dwarf |
| `cuts.json`, `dwarf_cuts.json` | | what every cut removed, written by `fetch.py` |
| `facts.json` | | the numbers for the paper, written by `check.py` |

```
.venv/bin/python experiments/gaia/dr4.py sources sdss                      # first: data/gaia/sdss_sources.parquet
.venv/bin/python experiments/sdss/fetch.py frames objects build dwarfs     # about 10 minutes, resumable
.venv/bin/python experiments/sdss/check.py                                 # 15 seconds
.venv/bin/python experiments/sdss/fetch.py clean                           # deletes data/sdss/raw (127 MB)
```

`experiments/stripe82/` is the earlier version, matched to Gaia DR3. It holds a finished blind test and stays as it is. What changed
is [below](#what-differs-from-the-dr3-version).

## Patches

`exposures.field` names a patch, such as `N3_341.0`: strip, camera column, and the start of a 0.5 deg block in RA. N-strip
runs are used in the blocks that start on a whole degree and S-strip runs in the others. Between two columns of one strip there
are 12' of sky, which the other strip covers, and a frame is used only if it lies wholly inside its block, so **no star is in two
patches** (`check.py` tests this). Each patch has 137 to 171 frames from 64 to 76 runs, and 382 to 495 stars. Stars within
0.16 deg of the RA ends of a patch have fewer epochs, because the frames that straddle the boundary are left out.

## Where the data come from

**SDSS.** The DR7-era Stripe 82 database, `https://skyserver.sdss.org/stripe82/en/tools/search/x_sql.asp`, anonymous, at most
four requests at a time and one new request a second. DR18 will not do: at the two positions tried, its `PhotoObjAll` has 18
and 25 runs, all from 1998-2004. In this area it holds none of the supernova-survey runs of 2005-2007, which are 80% of the
frames used here. Limits: 100,000 rows and about 4 MB per reply. The server does not compress its replies, so the 127 MB on
disk are about 340 MB on the way.

```sql
select run, rerun, camCol as camcol, strip, node, incl from Segment order by run, camCol      -- strip 0 = S, 1 = N

select f.run, f.rerun, f.camcol, f.field, str(f.mjd_r, 18, 9) as mjd_r, f.a_r, f.b_r, f.c_r, f.d_r, f.e_r, f.f_r,
       f.dRow0_r, f.dRow1_r, f.dRow2_r, f.dRow3_r, f.dCol0_r, f.dCol1_r, f.dCol2_r, f.dCol3_r, f.csRow_r, f.csCol_r,
       f.ccRow_r, f.ccCol_r, f.riCut_r, f.airmass_r, f.psfWidth_r, f.quality
from Field f where f.camcol = <1..6> and f.a_r between 339.8 and 346.0 order by f.run, f.field

-- two queries per run: camcol 1-3 and 4-6; <fields> are the frames that lie inside a patch
select p.camcol, p.field, p.obj, p.rowc_r, p.colc_r, p.rowcErr_r, p.colcErr_r, p.ra, p.dec, p.psfMag_r, p.psfMagErr_r,
       p.psfMag_g, p.psfMagErr_g, p.psfMag_i, p.psfMagErr_i, str(p.psfMag_u, 7, 3) as psfMag_u,
       str(p.psfMagErr_u, 7, 3) as psfMagErr_u, str(p.psfMag_z, 7, 3) as psfMag_z, str(p.psfMagErr_z, 7, 3) as psfMagErr_z,
       count(*) over() as ntot
from PhotoObjAll p where p.run = <run> and p.camcol in (1,2,3) and p.field in (<fields>)
  and p.type = 6 and p.nChild = 0 and p.psfMag_r < 22.0
  and (p.flags_r & 0x10000000) != 0 and (p.flags_r & 0x8100000c00a4) = 0
  and ((p.flags_r & 0x400000000000) = 0 or p.psfMagErr_r <= 0.2)
  and ((p.flags_r & 0x100000000000) = 0 or (p.flags_r & 0x1000) = 0)
```

The flag values were checked against the database's own `PhotoFlags` table: BINNED1 is required; EDGE, PEAKCENTER,
NOPROFILE, SATURATED, NOTCHECKED, PSF_FLUX_INTERP and BAD_COUNTS_ERROR are rejected; so are DEBLEND_NOPEAK with a large
magnitude error, and INTERP_CENTER together with COSMIC_RAY. `nChild = 0` drops deblended parents and BRIGHT duplicates.
`ntot` guards against a truncated reply.

**Gaia DR4.** `data/gaia/sdss_sources.parquet`, made by `experiments/gaia/dr4.py` from ESA's public bulk files: all 73,859
sources of `GaiaSource` with 339.98 ≤ RA < 346.02 and |Dec| < 1.32, at the reference epoch J2017.5. All of them are kept until
matching, whatever their quality. `star` is the DR4 `source_id`.

## Matching and cuts

1. Runs 106 and 206 (coadds) are left out: 34,668 of 35,171 frames in the area remain. Of these, 11,230 lie inside a patch.
   Clean SDSS point sources in them: 1,888,954.
2. Gaia stars are moved from J2017.5 to the date of the run with DR4 proper motions and parallaxes. The largest shift is 10.9".
3. The error of the survey's own calibration of each frame is measured (`survey_dra`, `survey_ddec`, arcsec) and taken out.
   This is needed because run 5759 is wrong by up to 6.4".
4. Matches within 1.0", one to one. 414,868 detections have no Gaia source there. Another 24,045 are dropped as ambiguous: a
   detection with two Gaia sources, or a Gaia source with two detections in the same frame. Matched: 1,450,041.
5. Gaia cuts, each counted after those above it:

   | cut | detections removed | stars removed |
   |---|---|---|
   | no proper motion in DR4 | 61,169 | 1,812 |
   | a proper motion but no RUWE | 7,774 | 231 |
   | RUWE of 1.4 or more | 14,768 | 506 |
   | G of 21 or more | 20,369 | 608 |

6. Frames with fewer than 10 stars are dropped: 125, with 294 detections. 119 of them are in runs 7124 and 7164, in seeing of
   about 3" and probably through cloud. Four have no clean objects at all.

The limit r < 22 costs 0.09% of the matches with G < 21 (28 of 29,503 in parts of five runs fetched without it). They are faint
red stars.

**Fast stars survive.** The frames should hold 91 usable Gaia stars above 100 mas/yr with a predicted r of 15 to 21.5. They are matched
in 94.5% of those cases, and stars of the same r below 20 mas/yr in 90.7%. One of the 91 is never matched; it is 17" from a
star of G 9.8. The data set has 103 stars above 100 mas/yr.

## Frames with fast white dwarfs

The main set leaves out half of the sky and the frames that straddle two blocks, so it misses most epochs of some interesting
stars. `fetch.py dwarfs` takes every frame, of any run and strip, that holds one of the 11 white dwarfs of `DWARFS`, moved to the
date of the run with its DR4 motion and parallax. The query, cuts and matching are those of the main set. Only the 474 frames that
were not on disk are downloaded, with one query per run.

- 861 frames hold a white dwarf; 855 have 10 stars or more. 385 of them are in the main set too, with identical detections.
- `dwarf_exposures.dwarf` is the `source_id` of the white dwarf that the frame is for. A frame that held two would be listed
  twice; at present none does.
- `field` follows the same naming, from the block that holds the centre of the frame. It is not always one of the 72 patches.
- A white dwarf in the overlap of two frames of a run has two detections of the same photons. Both are kept.
- `dwarf_reference.parquet` is complete: every star of `dwarf_detections`, whether or not it is in `reference.parquet`.

**Ten of the eleven are seen**, at 62 to 74 epochs (table in the output below). 722 of 725 detections are within 0.3" of the DR4
track. The other three are 0.36 to 0.46" from it, in seeing of 2.9 to 3.5", where that is 3 sigma or less.

**2653645788647249408 is never seen.** It is 2.5" from a star of G 11.2 with the same parallax and proper motion, which saturates
in SDSS. Its BP − RP (1.06) is close to that of the bright star (0.96) and may be contaminated by it, so it may not be a white
dwarf. Its RUWE of 1.59 would fail the cut anyway.

## Columns that need a word

- `mjd` is the middle of the exposure of the central row (y = 744.5), in UTC. SDSS gives the TAI time at which row 0 was read,
  which is the *end* of its exposure, so `mjd` = `mjd_r` − 7.36 s, then TAI to UTC (−31 to −33 s). A star at `y` was exposed
  (y − 744.5) × 3.0465e-7 days later. Checked: the airmass that SDSS tabulates is reproduced at our times to 0.2 s.
- `ha`, `parang`, `tanz` are for the centre of the frame at `mjd`, seen from Apache Point (32.7803, −105.8203 deg). `ha` is the
  hour angle, positive west of the meridian. `parang` is the direction to the zenith, from north through east, so refraction moves
  a star in proportion to `tanz` × (sin `parang`, cos `parang`) in (ξ, η). Both are in degrees. `tanz` is the tangent of the geometric zenith
  distance, without refraction. The telescope stood still during a run, so all three are constant along the scan. Across a frame
  they change by at most 0.0054 (`tanz`) and 0.08 deg (`parang`) from the centre to the edge.
- `sx, sy` are `colcErr_r, rowcErr_r`; `rho` is 0 because SDSS gives none. Pixel centres are at half-integers.
- `ra, dec` are the survey's own calibration, not corrected for the offset of step 3.
- `mag`, `mag_err` are the r-band PSF magnitude, and `mag_u`, `mag_err_u` and so on for g, i and z those of the other bands, from the
  same pass of the camera. They are SDSS's asinh magnitudes, not corrected for extinction or cloud, and NaN where SDSS has none. **Only
  the r-band flags were checked**, so the other bands can be saturated or blended. `color` is g − i, NaN if its error exceeds
  0.5 mag. The Gaia BP − RP in `reference.parquet` is the better colour.
- `exposures` also has `airmass`, `seeing` (psfWidth, arcsec), `ccd` (= camcol), `run`, `strip`, `field_number`, `quality` (SDSS:
  1 bad, 2 acceptable, 3 good), `n_stars`, and the survey's astrometric solution, which turns `x, y` into its `ra, dec`:

  ```
  row = y + drow0 + drow1 x + drow2 x² + drow3 x³ + csrow (r−i)        ra  = a + b row + c col
  col = x + dcol0 + dcol1 x + dcol2 x² + dcol3 x³ + cscol (r−i)        dec = d + e row + f col      (all with sdss_ in front)
  ```

  (Run 94 followed a great circle tilted by 0.008 deg, so for it a, b, c and d, e, f give scan coordinates, not RA and Dec.)

## What to know before using them

- **Colour shifts stars in two ways, and both matter.** Per mag of BP − RP, Gaia minus frame is
  - *refraction*: 9.6 ± 0.1 mas × `tanz`, toward the zenith. It changes from run to run with the hour angle.
  - *the camera*: a constant of each CCD, −3.4 to −4.5 mas along the scan and from +6.6 (CCD 1) to −6.1 (CCD 6) across it. This is
    what lateral colour in the optics would give: 0.108 mas per arcmin from the middle of the camera, with the r-band CCDs 36' from
    it along the scan. (The rows of CCDs are 18' apart, and r is two rows from the middle.)

  A model with refraction alone, or with one static colour term, is not enough.
- **Bright stars are missing more often in DR4.** `gaia_source` holds a single-star solution only if no other was adopted, and other
  solutions have no RUWE and often no proper motion. Of the stars that the DR3 version had, 7.0% are gone at G < 17 (373 of 5,353, 87%
  of them for this reason) and 0.8% of the fainter ones. Their single-star solutions are in DR4's `all_source_astrometry`, which was
  not used.
- **Same photons twice.** The last 128 rows of a frame are the first 128 of the next one of its run, so 3.1% of the detections
  repeat a measurement. Frames are fine one by one, but to follow a star in time keep one detection per star and run.
- **The static distortion does not average out.** Across the scan it is a curve in `x` with a size of 16 to 36 mas rms and up to
  100 mas at the edges, different for each CCD, and stable to 1 mas over nine years. The column of a star varies by only
  about 22 pixels (rms) from run to run.
- **A drift scan is flat in RA and Dec, not in the tangent plane.** In the tangent plane this leaves a term
  −sin(Dec) ΔRA ΔDec in ξ: up to 12 mas at the corners for CCDs 1 and 6. It is seen in the data at the expected size.
- **Smooth errors are not all atmosphere.** Bright stars measured twice from the same photons differ by about 10 mas, by 18 mas
  in seeing above 1.8". The difference is smooth: a straight line in `x` per pair of frames leaves 3 mas. The likely cause is the
  PSF model, which SDSS fits frame by frame and uses to correct the centroids; this was not tested directly.
- **Quoted centroid errors are right**, once each frame gets a floor for its bright stars: 11 mas along and 14 mas across in the
  median, but from 6 to 23 and from 8 to 27 mas between frames. With it, scatter over expected scatter is 1.01 to 1.03 at all magnitudes.
- **Pick bright stars by Gaia G, not by `mag`.** In 381 frames (3.4%) the zero point is off by more than 0.2 mag, by up to 6 mag
  through thick cloud. The positions of those frames are good.
- **Run 5759**: `ra, dec` are wrong by 0.6 to 6.4" in its 84 frames. The pixel positions are normal (12 mas).
- The largest residuals are in a few frames of run 5853 (fields 325 to 327): 66 to 84 mas along the scan, in CCDs 2, 4 and 5 at once.

## What differs from the DR3 version

The SDSS side is the same: for the frames and detections that both versions have, every column that comes from SDSS is identical. The
survey's offsets from Gaia (`survey_dra`, `survey_ddec`) change by less than 3.2 mas in 95% of the frames. New are the u and z
magnitudes in the query, the magnitudes of the single bands in `detections`, and `ha`, `parang` and `tanz` in `exposures`.

| | DR3 version | this one | in both | only DR3 | only DR4 |
|---|---|---|---|---|---|
| detections | 1,242,582 | 1,345,667 | 1,220,107 | 22,475 | 125,560 |
| stars | 28,849 | 31,493 | 28,279 | 570 | 3,214 |
| frames | 11,097 | 11,105 | 11,096 | 1 | 9 |

A star counts as the same if any of its detections is. 131 stars of both have another `source_id` in DR4.

**Stars gained** are faint: 3,101 of the 3,214 have G > 20.5. For the 519 of them at RA 342 to 343, where a complete list of DR3 sources
was at hand, 82% had no proper motion in DR3, 15% had no DR3 source within 0.5", and 2% had a RUWE of 1.4 or more.

**Stars lost**, by what DR4 has at their place:

| in DR4 | stars | |
|---|---|---|
| no proper motion or parallax | 234 | 218 are solutions with acceleration and jerk (`astrometric_params` 2015) |
| a motion but no RUWE | 229 | 131 have `astrometric_params` 31, 97 have 2079 and one 2463 |
| a second source within 1.3" | 61 | close pairs that DR3 did not separate, so the match is ambiguous |
| RUWE of 1.4 or more | 42 | |
| other | 4 | |

The first two rows follow from how DR4 fills `gaia_source`: non-single-star solutions come first, then those from the analysis of
crowded surroundings, and the single-star solution last (Gaia DR4 content paper, arXiv:2612.06191, section 12.2). We did not find the
codes of the second row documented; 2079 and 2463 are probably orbits, and 31 the second kind of solution. RUWE was also rescaled in DR4
(arXiv:2612.03167), so 1.4 is not quite the same cut as before.

DR4 also separates far more close pairs: 187 within 1" in one degree of the scan, where DR3 had 37. This is why 24,045 detections are
ambiguous now and 4,358 were before. Most of the pairs are 0.2 to 0.9" apart, and 83% move together (4% of random pairs would).
SDSS sees such a pair as one image, so its centroid belongs to neither star.

`data/sdss/dr3_slice.parquet` is the complete list of DR3 sources mentioned above: all 11,531 with 341.98 ≤ RA < 343.02 and
|Dec| < 1.32, from the query in `../stripe82/README.md`. `check.py` uses it only for those percentages, and does without it if it is
missing.

## facts.json

One flat list of numbers, with names in words so that they can become LaTeX macros. Units are part of the name. `..._along` is
along the scan (east) and `..._across` across it (north). `removed_...` are the cuts of `cuts.json`; `dwarf_set_...` and
`white_dwarf...` belong to the second data set. `white_dwarf_table` is a list with one entry per white dwarf.

## Output of check.py

Residuals are Gaia minus frame. "Along" is along the scan (ξ, east, `y`), "across" is across it (η, north, `x`).

```
1,345,667 detections of 31,493 Gaia DR4 stars in 11,105 frames: 155 runs on 153 nights, 72 patches
format: as in docs/design.md, and no star is shared between patches

                          min    5%   50%   95%   max
Gaia stars per frame        10    98   122   145   163
detections per star          1     2    47    75    84
epochs (runs) per star       1     2    47    70    76
frames per patch           137   137   156   169   171
epochs (runs) per patch     64    64    70    75    76
stars per patch            382   397   440   479   495
seeing (arcsec)           0.86  1.04  1.46  2.41  3.45
airmass                   1.17  1.18  1.26  1.66  2.07
17,780 stars have 40 epochs or more; dates 1998-09-19 to 2007-11-29
g-i missing for 2.8% of the detections, BP-RP for 283 stars; no magnitude for u 0.57%, g 0.84%, i 0.26%, z 0.54% of the detections

dates: SDSS's tabulated airmass is matched +0.2 s from our mid-exposure times (median of 600 frames; TAI taken for UTC would give about 33 s)

pointing               min     5%    50%    95%    max
  hour angle (deg)   -23.36  -9.92  19.14  44.86  54.22
  parallactic angle  -32.26 -14.95  27.20  47.35  51.97
  tan z                0.62   0.63   0.77   1.33   1.83
  tanz against SDSS's airmass: largest difference 0.00012, at tanz 1.60 (0.00010 in airmass);
  if the airmass is taken for sec z, and refraction left out, 0.0089; against tan z computed another way, 1e-09
  parang: within 0.017 deg of the position angle of the zenith, and within 0.061 deg of the direction of SDSS's own colour term
  the telescope stands still during a run: the hour angle changes by 0.0046 deg at most from frame to frame

same photons, two frames: 41,656 detections (3.1%) repeat a star of the previous frame of the run (its last 128 rows)
  bright stars differ by 9.5 9.9 mas rms in x, y (and 35 of 16,223 by over 100 mas);
  5.6 5.6 in seeing below 1.3 arcsec, 17.7 18.6 above 1.8;
  3.4 3.6 after a straight line in x for each pair of frames, so the difference is smooth

one affine per frame, (x, y) -> (xi east, eta north); 0.05% of detections clipped
  matrix (arcsec/px), median: [[5e-05, 0.395958], [0.396032, -1e-06]]
  parity: det < 0 in 11,105 of 11,105 frames (x points north, y points east)
  scale: 0.396001 arcsec/px (5-95% of frames: 0.395927 to 0.396071)
  rms residual of stars with sx, sy < 0.02 px, 5/50/95% of frames: along 7.6/12.8/24.4, across 17.3/25.6/42.1, per coordinate 14.2/21.0/32.9 mas

static distortion: mean residual of bright stars against colc, straight line removed, mas
  along   colc     32   288   544   800  1056  1312  1568  1824  2016     rms
          ccd 1   -14    -6    -0     8    13     8    -1   -10   -14     8.7
          ccd 2     5     2    -1    -3    -3    -1    -0     2     3     2.6
          ccd 3    -2    -1    -0     0     2     3     2    -2    -7     2.5
          ccd 4     6     0    -3    -2    -0     1     1    -0     0     1.8
          ccd 5     9     4    -1    -7    -7    -3     2     4     7     5.1
          ccd 6   -11    -4     2     6     8     5     1    -6   -11     6.1
  across  colc     32   288   544   800  1056  1312  1568  1824  2016     rms
          ccd 1   -87    -8    28    34    27    13   -11   -26   -17    30.0
          ccd 2   -47     3    21    18     4    -9   -17    -4    16    16.6
          ccd 3   -34     3    19    16     2   -14   -18    -1    27    15.5
          ccd 4   -37     5    22    16    -2   -18   -19     2    37    18.0
          ccd 5   -18    14    21     6   -18   -30   -21    15    57    22.0
          ccd 6    26    28     7   -20   -37   -41   -24    29   101    35.7
  from the 1998-2004 runs to the 2005-2007 runs it changes by 0.7 along, 0.9 across (rms over columns)
  with it removed, the rms residual is, 5/50/95% of frames: along 7.1/11.7/23.7, across 9.3/15.0/27.6, per coordinate 9.1/13.9/24.8 mas

projection: x*y term along the scan, mas at a frame corner, measured (and expected at that Dec):
  N1 +9 (+10), N2 +5 (+5), N3 +1 (+1), N4 -3 (-3), N5 -7 (-7), N6 -10 (-12), S1 +11 (+12), S2 +7 (+7), S3 +3 (+3), S4 -1 (-1), S5 -5 (-5), S6 -8 (-10)

colour: mean residual of bright stars, static part removed, mas
  BP-RP   0.4-0.8  0.8-1.0  1.0-1.4  1.4-1.8  1.8-2.2  2.2-2.6  2.6-3.2
  along       0.6      0.3      0.2      0.1     -0.3     -0.7     -0.7
  across     -6.5     -5.0     -3.2     -0.2      2.6      5.5      8.5
  slope at airmass below 1.25: -3.0 along, 6.3 across (mas per mag of BP-RP)
  slope at airmass above 1.40: 3.7 along, 8.9 across (mas per mag of BP-RP)
  slope run by run, 5/50/95% of runs: along -6.2/-0.3/5.5, across 5.7/7.1/9.6
  split in two: refraction of 9.64 +- 0.13 mas per mag at tan z = 1, toward the zenith (from the along-scan residuals alone 9.58 +- 0.13, across 10.91 +- 0.67),
    and the camera's own colour term, mas per mag for CCDs 1 to 6: along -3.5 -4.5 -3.5 -4.4 -3.7 -3.4; across 6.6 5.0 2.0 -1.7 -4.3 -6.1 (each +- 0.1).
    That is -0.108 mas per mag and arcmin from the middle of the camera, if the r-band CCDs are 36 arcmin from it along the scan

share of the predicted shift left in the residuals, G < 18 (0 is right; errors from a bootstrap over stars)
  proper motion  +0.0003 +- 0.0002   (357,734 detections of 8,490 stars)
  parallax       +0.0334 +- 0.0843   (357,734 detections of 8,490 stars)

repeats: 6,181 bright stars with 40 measurements or more scatter by 13.0 15.4 mas (along, across) from epoch to epoch;
  the part of the residual that is the same at every epoch is 2.3 3.8 mas (static and colour terms removed)

quoted errors: scatter of bright stars (r < 18) beyond them, one floor per frame, 5/50/95% of frames: along 5.6/10.8/23.5, across 8.3/14.3/27.2 mas
  with that floor added, scatter / expected scatter (robust), static part removed
    r mag   detections   along across   beyond 5 sigma    median errors (mas): centroid, Gaia at epoch
  14.0-16.0     85,771    1.028 1.034         0.05%                        1.0      0.1
  16.0-17.0    102,832    1.017 1.025         0.03%                        1.8      0.3
  17.0-18.0    142,917    1.021 1.033         0.06%                        3.1      0.4
  18.0-19.0    205,194    1.014 1.020         0.21%                        5.9      0.7
  19.0-20.0    286,525    1.017 1.026         0.21%                       12.4      1.4
  20.0-20.5    179,031    1.013 1.029         0.15%                       21.9      2.4
  20.5-21.0    193,761    1.017 1.026         0.09%                       32.6      4.0
  21.0-22.0    129,681    1.010 1.026         0.04%                       52.5      5.9

magnitudes: the r-band zero point is off by more than 0.2 mag in 381 of 11,059 frames (cloud, or run 5759), by up to 6.0 mag
  after a zero point per frame, r disagrees with Gaia by over 0.75 mag for 0.03% of the detections at G 13-19 and 0.09% at G 19-20: few wrong matches

the survey's own ra, dec
  rebuilt from x, y with the sdss_* columns, no colour term: median offset -1.9 -4.8 mas, 95% within 14.6
  minus Gaia at epoch, median of each frame: -31.7 34.0 mas (RA, Dec) with a frame-to-frame scatter of 44.1 40.6,
  except for 87 frames that are off by 0.5 to 6.4 arcsec: {5759: 84, 6615: 1, 7188: 2} (run: frames)
  bright stars in the other frames: 61.9 61.0 mas rms from Gaia (RA, Dec), or 13.1/23.9/47.8 per coordinate with the offset of each frame taken out (5/50/95% of frames)
  separation of the matches after that offset: 99.9% within 0.47 arcsec, largest 1.00

fast stars: how often is a star matched in the frames that should hold it? predicted r of 15 to 21.5
  mas/yr       stars   never matched   star-frames   matched   others of that r   ratio
  0-20        25,295             836     1,193,140     89.3%              89.3%   1.000 +- 0.001
  20-50        4,201             179       196,455     89.5%              89.2%   1.003 +- 0.003
  50-100         504              21        24,130     89.0%              90.0%   0.989 +- 0.011
  100-200         80               1         4,113     94.5%              90.7%   1.042 +- 0.010
  over 200        11               0           551     94.9%              90.4%   1.049 +- 0.010
  over 100        91               1         4,664     94.5%              90.7%   1.043 +- 0.008
  never matched: 2653631563715528704 (r 15.8, 161 mas/yr, 5 frames)
  in the data set: 658 stars above 50 mas/yr, 103 above 100, the fastest at 617; they move by up to 10.9 arcsec from the frame to J2017.5

against the version made with Gaia DR3 (1,242,582 detections of 28,849 stars)
  in both: 1,220,107 detections, 28,279 stars, 131 of them under another source_id
  only with DR4: 125,560 detections, 125,480 of them of 3,214 new stars
  only with DR3: 22,475 detections, 22,141 of them of 570 lost stars
  the lost stars, by what DR4 has at their place:
    ambiguous: another source within 1.3 arcsec                     61 stars    2,248 detections
    high ruwe: RUWE of 1.4 or more                                  42 stars    1,341 detections
    no motion: neither proper motion nor parallax                  234 stars    8,798 detections
    no ruwe: a motion, but not from the single-star solution       229 stars    9,643 detections
    no source: none within 0.5 arcsec                                2 stars       69 detections
    other: it passes the cuts                                        1 stars        1 detections
    too faint: G of 21 or more, or none                              1 stars       41 detections
  the new stars at RA 342 to 343 (519), by what DR3 has at their place:
    high ruwe: RUWE of 1.4 or more                                  12 stars     2.3%
    no motion: neither proper motion nor parallax                  427 stars    82.3%
    no source: none within 0.5 arcsec                               80 stars    15.4%

fast white dwarfs: 101,609 detections of 3,120 stars in the 855 frames that hold one of 11 white dwarfs
  (of 861; the others have fewer than 10 stars); 385 of the frames are in the main data set too, with the same detections
  own detections against the DR4 track, in frames tied by the other stars; epochs are runs with a detection
  source_id                 G  mas/yr  RUWE  frames  matched  epochs    first       last      moved   rms (mas)     largest (arcsec, sigma)
  2651505207011569152  19.53   235.9  0.96      79       75      72  1998-09-19 2007-11-29   2.17   23.7  23.7        0.149  1.6
  2650215312368206976  20.62   195.5  0.95      80       72      66  1998-09-19 2007-11-29   1.80   49.0  42.6        0.174  1.4
  2654423998066862464  18.71   161.3  0.99      74       71      68  1998-09-19 2007-11-29   1.48   14.0  16.9        0.073  2.3
  2653414337154467200  18.60   137.4  1.02      73       68      64  1998-09-19 2007-11-29   1.26   13.2  17.0        0.067  2.5
  2650863985573885568  19.16   135.6  0.99      77       73      68  1999-10-16 2007-11-20   1.10   20.8  24.2        0.115  2.4
  2650889617938853504  17.85   121.0  1.00      84       80      74  1998-09-19 2007-11-29   1.11   14.2  24.0        0.074  4.8
  2653645788647249408  17.84   118.7  1.59      71        0       0  never: 2.5 arcsec from a star of G 11.2
  2651755105388951552  20.38   115.3  1.05      83       72      68  2001-10-15 2007-11-27   0.70   54.7  44.2        0.461  3.0
  2653083216651266688  20.84   111.0  0.96      80       68      62  1999-10-16 2007-11-20   0.90   63.2  70.1        0.391  2.5
  2654447362688530432  18.76   107.8  0.95      76       71      68  1998-09-19 2007-11-29   0.99   15.4  17.6        0.063  1.8
  2650240532416751104  19.70   104.8  1.05      78       75      72  1998-09-19 2007-11-29   0.96   22.6  37.8        0.241  2.3
  10 of 11 are seen, at 62 to 74 epochs; 722 of 725 detections are within 0.3 arcsec of the track, and the others within 4 sigma of it, in poor seeing

230 facts written to data/sdss/facts.json
```
