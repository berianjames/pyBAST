# SDSS Stripe 82: many epochs of single-frame positions for Gaia DR3 stars

One sky area (RA 340 to 346 deg, |Dec| < 1.29) imaged by SDSS about 70 times between 1998 and 2007. An exposure is one
r-band frame, `run-camcol-field`, 2048 × 1489 pixels of 0.396" (13.5' × 9.8'), with `x` = colc and `y` = rowc.

Fetched on 2026-12-28. Files are in `data/stripe82/`, in the format of `docs/design.md`:

| file | rows | |
|---|---|---|
| `detections.parquet` | 1,242,582 | one star in one frame |
| `exposures.parquet` | 11,097 | frames, from 155 runs on 153 nights, in 72 patches |
| `reference.parquet` | 28,849 | Gaia DR3 stars; 16,372 of them have 40 epochs or more |

```
.venv/bin/python experiments/stripe82/fetch.py frames gaia objects build   # about 10 minutes, resumable
.venv/bin/python experiments/stripe82/check.py                             # 10 seconds
.venv/bin/python experiments/stripe82/fetch.py clean                       # deletes data/stripe82/raw (117 MB)
```

## Patches

`exposures.field` names a patch, such as `N3_341.0`: strip, camera column, and the start of a 0.5 deg block in RA. N-strip
runs are used in the blocks that start on a whole degree and S-strip runs in the others. Columns of one strip are 12' apart,
and a frame is used only if it lies wholly inside its block, so **no star is in two patches** (`check.py` tests this). Each
patch has 137 to 171 frames from 64 to 76 runs, and 340 to 460 stars. Stars within 0.16 deg of the RA ends of a patch have
fewer epochs, because the frames that straddle the boundary are left out.

## Where the data come from

**SDSS.** The DR7-era Stripe 82 database, `https://skyserver.sdss.org/stripe82/en/tools/search/x_sql.asp`, anonymous.
DR18 will not do: at the two positions tried, its `PhotoObjAll` has 18 and 25 runs, all from 1998-2004. In this area it holds none of
the supernova-survey runs of 2005-2007, which are 80% of the frames used here. Limits: 100,000 rows and about 4 MB per reply.

```sql
select run, rerun, camCol as camcol, strip, node, incl from Segment order by run, camCol      -- strip 0 = S, 1 = N

select f.run, f.rerun, f.camcol, f.field, str(f.mjd_r, 18, 9) as mjd_r, f.a_r, f.b_r, f.c_r, f.d_r, f.e_r, f.f_r,
       f.dRow0_r, f.dRow1_r, f.dRow2_r, f.dRow3_r, f.dCol0_r, f.dCol1_r, f.dCol2_r, f.dCol3_r, f.csRow_r, f.csCol_r,
       f.ccRow_r, f.ccCol_r, f.riCut_r, f.airmass_r, f.psfWidth_r, f.quality
from Field f where f.camcol = <1..6> and f.a_r between 339.8 and 346.0 order by f.run, f.field

-- two queries per run: camcol 1-3 and 4-6; <fields> are the frames that lie inside a patch
select p.camcol, p.field, p.obj, p.rowc_r, p.colc_r, p.rowcErr_r, p.colcErr_r, p.ra, p.dec, p.psfMag_r, p.psfMagErr_r,
       p.psfMag_g, p.psfMagErr_g, p.psfMag_i, p.psfMagErr_i, count(*) over() as ntot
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

**Gaia DR3.** The ESA archive, `https://gea.esac.esa.int/tap-server/tap/sync`, anonymous, in 13 slices of RA:

```sql
SELECT <the 26 columns of reference.parquet> FROM gaiadr3.gaia_source
WHERE ra >= 339.9800 AND ra < 340.4800 AND dec BETWEEN -1.32 AND 1.32
```

67,909 sources, the same as the archive's own `COUNT(*)`. All of them are kept until matching, whatever their quality.

## Gaia DR4

`unseal.py fetch` read 13 columns of `GaiaSource` for the stars with predictions, from ESA's public bulk files (`https://cdn.gea.esac.esa.int/Gaia/gdr4`), without a login. It used `dr4kit`, a separate reader that fetches only the needed pages; it is not part of this repository. The archive gives the same rows:

```sql
SELECT source_id, ra, ra_error, dec, dec_error, ref_epoch, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, pmra_pmdec_corr,
       phot_g_mean_mag, ruwe
FROM gaiadr4.gaia_source WHERE source_id IN (<ids in predictions.parquet, or predictions_b.parquet>)
```

(The table name is our assumption: the archive was overloaded when we tried it on 2026-12-28.) Save the result as `data/stripe82/dr4.parquet` or `dr4_b.parquet` and run `unseal.py compare`.

| | first half | second half |
|---|---|---|
| test stars | 14,342 | 14,496 |
| with 15 epochs or more, so predicted | 11,345 | 11,526 |
| not in DR4 under the same `source_id` | 121 | 74 |
| no proper motion in DR4 | 85 | 82 |
| RUWE of 1.4 or more in DR4 | 66 | 69 |
| compared | 11,073 | 11,301 |

`dr4_cuts.py` repeats the comparison without the 5 sigma cut and with the stars of high RUWE.

## Matching and cuts

1. Runs 106 and 206 (coadds) are left out. Frames inside patches: 11,230. Clean SDSS point sources in them: 1,888,954.
2. Gaia stars are moved to the date of the run with proper motion and parallax.
3. The error of the survey's own calibration of each frame is measured (`survey_dra`, `survey_ddec`, arcsec) and taken out.
   This is needed because run 5759 is wrong by up to 6.4".
4. Matches within 1.0", one to one: a detection with two Gaia sources, or a Gaia source with two detections in the same frame,
   is dropped (4,358). Matched: 1,392,290.
5. Gaia cuts: 5- or 6-parameter solution, `ruwe` < 1.4, G < 21. Left: 1,242,856.
6. Frames with fewer than 10 stars are dropped: 133. Four have no objects at all (SDSS "holes"); the others have only a
   handful, mostly in seeing of about 3" and probably through cloud (127 in runs 7124 and 7164, one each in 5590 and 5619).

The limit r < 22 costs nothing: in a test on five runs at most 0.05% of the matches with G < 21 were fainter.

## Columns that need a word

- `mjd` is the middle of the exposure of the central row (y = 744.5), in UTC. SDSS gives the TAI time at which row 0 was read,
  which is the *end* of its exposure, so `mjd` = `mjd_r` − 7.36 s, then TAI to UTC (−31 to −33 s). A star at `y` was exposed
  (y − 744.5) × 3.0465e-7 days later. Checked: the airmass that SDSS tabulates is reproduced at our times to 0.2 s.
- `sx, sy` are `colcErr_r, rowcErr_r`; `rho` is 0 because SDSS gives none. Pixel centres are at half-integers.
- `ra, dec` are the survey's own calibration, not corrected for the offset of step 3.
- `mag` is the r-band PSF magnitude and `color` is g − i from the same run, NaN if its error exceeds 0.5 mag. Neither is
  corrected for extinction, or for cloud. The Gaia BP − RP in `reference.parquet` is the better colour.
- `exposures` also has `airmass`, `seeing` (psfWidth, arcsec), `ccd` (= camcol), `run`, `strip`, `field_number`, `quality` (SDSS:
  1 bad, 2 acceptable, 3 good), `n_stars`, and the survey's astrometric solution, which turns `x, y` into its `ra, dec`:

  ```
  row = y + drow0 + drow1 x + drow2 x² + drow3 x³ + csrow (r−i)        ra  = a + b row + c col
  col = x + dcol0 + dcol1 x + dcol2 x² + dcol3 x³ + cscol (r−i)        dec = d + e row + f col      (all with sdss_ in front)
  ```

  (Run 94 followed a great circle tilted by 0.008 deg, so for it a, b, c and d, e, f give scan coordinates, not RA and Dec.)

## What to know before using them

- **Same photons twice.** The last 128 rows of a frame are the first 128 of the next one of its run, so 3.1% of the detections
  repeat a measurement. Frames are fine one by one, but to follow a star in time keep one detection per star and run.
- **The static distortion does not average out.** Across the scan it is a curve in `x` with a size of 15 to 36 mas rms and up to
  100 mas at the edges, different for each CCD, and stable to 1 mas over nine years. The column of a star varies by only
  about 22 pixels (rms) from run to run.
- **A drift scan is flat in RA and Dec, not in the tangent plane.** In the tangent plane this leaves a term
  −sin(Dec) ΔRA ΔDec in ξ: up to 12 mas at the corners for CCDs 1 and 6. It is seen in the data at the expected size.
- **The colour term changes from run to run.** Red stars are shifted against blue ones by 5.8 to 9.4 mas per mag of BP − RP
  across the scan and by −6 to +6 along it, with the airmass (hour angle) of the run. A single static term is not enough.
- **Smooth errors are not all atmosphere.** Bright stars measured twice from the same photons differ by about 10 mas, by 18 mas
  in seeing above 1.8". The difference is smooth: a straight line in `x` per pair of frames leaves 3 mas. The likely cause is the
  PSF model, which SDSS fits frame by frame and uses to correct the centroids; this was not tested directly.
- **Quoted centroid errors are right**, once each frame gets a floor for its bright stars: 11 mas along and 14 mas across in the
  median, but from 6 to 24 and from 8 to 27 mas between frames. With it, scatter over expected scatter is 1.00 to 1.03 at all magnitudes.
- **Pick bright stars by Gaia G, not by `mag`.** In 384 frames (3.5%) the zero point is off by more than 0.2 mag, by up to 6 mag
  through thick cloud. The positions of those frames are good.
- **Run 5759**: `ra, dec` are wrong by 0.6 to 6.4" in its 84 frames. The pixel positions are normal (12 mas).
- The largest residuals are in a few frames of run 5853 (fields 325 to 327): 70 to 83 mas along the scan, in CCDs 2, 4 and 5 at once.

## Output of check.py

Residuals are Gaia minus frame. "Along" is along the scan (ξ, east, `y`), "across" is across it (η, north, `x`).

```
1,242,582 detections of 28,849 Gaia DR3 stars in 11,097 frames: 155 runs, 72 patches
format: as in docs/design.md, and no star is shared between patches

                          min    5%   50%   95%   max
Gaia stars per frame        10    91   113   135   153
epochs (runs) per star       1     2    48    70    76
frames per patch           137   137   155   169   171
epochs (runs) per patch     64    64    70    75    76
seeing (arcsec)           0.86  1.04  1.46  2.40  3.45
airmass                   1.17  1.18  1.26  1.66  2.07
16,372 stars have 40 epochs or more; dates 1998-09-19 to 2007-11-29; g-i missing for 2.3% of the detections, BP-RP for 81 stars

dates: SDSS's tabulated airmass is matched +0.2 s from our mid-exposure times (median of 600 frames; TAI taken for UTC would give about 33 s)

same photons, two frames: 38,536 detections (3.1%) repeat a star of the previous frame of the run (its last 128 rows)
  bright stars differ by 9.5 10.0 mas rms in x, y (and 36 of 16,829 by over 100 mas);
  5.7 5.6 in seeing below 1.3 arcsec, 17.6 18.6 above 1.8;
  3.3 3.6 after a straight line in x for each pair of frames, so the difference is smooth

one affine per frame, (x, y) -> (xi east, eta north); 0.06% of detections clipped
  matrix (arcsec/px), median: [[5e-05, 0.395959], [0.396032, -1e-06]]
  parity: det < 0 in 11,097 of 11,097 frames (x points north, y points east)
  scale: 0.396001 arcsec/px (5-95% of frames: 0.395927 to 0.396071)
  rms residual of stars with sx, sy < 0.02 px, 5/50/95% of frames: along 7.8/13.0/24.7, across 17.5/25.8/42.3, per coordinate 14.4/21.2/33.0 mas

static distortion: mean residual of bright stars against colc, straight line removed, mas
  along   colc     32   288   544   800  1056  1312  1568  1824  2016     rms
          ccd 1   -14    -6    -0     8    13     8    -0   -10   -14     8.6
          ccd 2     5     2    -2    -2    -3    -0    -0     2     3     2.6
          ccd 3    -1    -1    -0     0     2     3     2    -2    -7     2.6
          ccd 4     6     1    -3    -2    -0     1     1    -0     0     1.8
          ccd 5    11     4    -1    -7    -7    -4     1     5     7     5.2
          ccd 6   -11    -4     2     6     9     5     0    -6   -11     6.1
  across  colc     32   288   544   800  1056  1312  1568  1824  2016     rms
          ccd 1   -86    -8    28    34    26    14   -10   -26   -17    29.9
          ccd 2   -47     2    21    19     4    -9   -16    -4    16    16.7
          ccd 3   -34     2    19    17     2   -14   -17    -1    27    15.5
          ccd 4   -37     6    22    16    -2   -18   -19     2    37    18.0
          ccd 5   -22    14    21     6   -19   -28   -20    15    57    22.0
          ccd 6    27    27     7   -20   -37   -41   -24    29   100    35.6
  from the 1998-2004 runs to the 2005-2007 runs it changes by 0.7 along, 0.9 across (rms over columns)
  with it removed, the rms residual is, 5/50/95% of frames: along 7.4/12.0/24.1, across 9.6/15.3/27.5, per coordinate 9.4/14.2/25.0 mas

projection: x*y term along the scan, mas at a frame corner, measured (and expected at that Dec):
  N1 +9 (+10), N2 +5 (+5), N3 +1 (+1), N4 -3 (-3), N5 -7 (-7), N6 -10 (-12), S1 +11 (+12), S2 +7 (+7), S3 +3 (+3), S4 -1 (-1), S5 -5 (-5), S6 -8 (-10)

colour: mean residual of bright stars, static part removed, mas
  BP-RP   0.4-0.8  0.8-1.0  1.0-1.4  1.4-1.8  1.8-2.2  2.2-2.6  2.6-3.2
  along       0.5      0.1      0.1     -0.1     -0.5     -0.8     -1.0
  across     -6.3     -5.0     -3.1     -0.1      2.5      6.0      8.6
  slope at airmass below 1.25: -3.0 along, 6.3 across (mas per mag of BP-RP)
  slope at airmass above 1.40: 3.6 along, 8.8 across (mas per mag of BP-RP)
  slope run by run, 5/50/95% of runs: along -6.1/-0.3/5.5, across 5.8/7.1/9.4

share of the predicted shift left in the residuals, G < 18 (0 is right; errors from a bootstrap over stars)
  proper motion  +0.0002 +- 0.0003   (377,409 detections of 8,984 stars)
  parallax       +0.0456 +- 0.1094   (377,409 detections of 8,984 stars)

repeats: 6,400 bright stars with 40 measurements or more scatter by 12.9 15.3 mas (along, across) from epoch to epoch;
  the part of the residual that is the same at every epoch is 3.6 4.8 mas (static and colour terms removed)

quoted errors: scatter of bright stars (r < 18) beyond them, one floor per frame, 5/50/95% of frames: along 5.7/11.0/24.3, across 8.4/14.4/27.2 mas
  with that floor added, scatter / expected scatter (robust), static part removed
    r mag   detections   along across   beyond 5 sigma    median errors (mas): centroid, Gaia at epoch
  14.0-16.0     93,271    1.016 1.026         0.10%                        1.0      0.4
  16.0-17.0    107,175    1.004 1.022         0.03%                        1.8      0.6
  17.0-18.0    146,030    1.011 1.031         0.11%                        3.1      1.1
  18.0-19.0    207,803    1.004 1.022         0.31%                        5.9      1.9
  19.0-20.0    288,944    1.012 1.030         0.40%                       12.4      3.7
  20.0-20.5    178,035    1.012 1.030         0.13%                       21.8      6.5
  20.5-21.0    141,314    1.016 1.027         0.07%                       32.0      9.5
  21.0-22.0     61,815    1.009 1.033         0.05%                       50.7     11.6

magnitudes: the r-band zero point is off by more than 0.2 mag in 384 of 11,061 frames (cloud, or run 5759), by up to 6.0 mag
  after a zero point per frame, r disagrees with Gaia by over 0.75 mag for 0.03% of the detections at G 13-19 and 0.27% at G 19-20: few wrong matches

the survey's own ra, dec
  rebuilt from x, y with the sdss_* columns, no colour term: median offset -1.8 -4.6 mas, 95% within 14.4
  minus Gaia at epoch, median of each frame: -31.8 33.9 mas (RA, Dec) with a frame-to-frame scatter of 43.5 40.6,
  except for 87 frames that are off by 0.5 to 6.4 arcsec: {5759: 84, 6615: 1, 7188: 2} (run: frames)
  separation of the matches after that offset: 99.9% within 0.42 arcsec, largest 1.00
```
