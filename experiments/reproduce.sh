#!/bin/bash
# Reproduce every number and figure of the two papers from the public data.
#
#   experiments/reproduce.sh data           fetch and check the data (about 1 GB of traffic; everything is public, no login)
#   experiments/reproduce.sh sdss           SDSS Stripe 82 against Gaia DR4         about 60 min on 16 cores
#   experiments/reproduce.sh decam          DECam, two fields                       about 60 min
#   experiments/reproduce.sh images         stacks and stars from DECam images      about 20 min, and an hour for 4 GB of public images; after decam
#   experiments/reproduce.sh simulations    few-star simulations                    about 10 min
#   experiments/reproduce.sh rubin          ten years of Rubin visits, simulated    about 40 min; after decam. SCHEDULE is the path of Rubin's schedule. In neither paper
#   experiments/reproduce.sh paper          figures, macros and tables of the manuscripts, and the check that they agree with the results
#
# Results go to experiments/results/, each with the command and the commit that made it. WORKERS sets the number of processes. The blind test
# from DR3 to DR4 cannot be repeated blind; experiments/stripe82/README.md says how to verify it. blind.py only summarizes it.
set -e
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
W=${WORKERS:-14}
half=$(( W / 2 > 0 ? W / 2 : 1 ))

both() {  # the same steps for the two halves of the sky, side by side
  FOLD=0 WORKERS=$half $py experiments/sdss/run.py "$@" & a=$!
  FOLD=1 WORKERS=$half $py experiments/sdss/run.py "$@" & b=$!
  wait $a && wait $b
}

for part in "$@"; do
  case $part in
    data)
      $py experiments/gaia/dr4.py sources && $py experiments/gaia/dr4.py spectra
      $py experiments/sdss/fetch.py frames objects build dwarfs && $py experiments/sdss/check.py
      $py experiments/decam/fetch.py all && $py experiments/decam/isolate.py && $py experiments/decam/check.py
      $py experiments/gaia/chromatic.py short
      FIELD=short $py experiments/decam/fetch.py all && FIELD=short $py experiments/decam/isolate.py && FIELD=short $py experiments/decam/check.py facts ;;
    sdss)
      $py experiments/gaia/chromatic.py && $py experiments/gaia/chromatic.py published && $py experiments/facts.py
      $py experiments/sdss/run.py prepare
      both learn conventional fixed rivals
      both score color motions
      WORKERS=$W $py experiments/sdss/run.py pool refraction by_color
      WORKERS=$W $py experiments/sdss/dwarfs.py fit few && WORKERS=$W $py experiments/sdss/posterior.py && WORKERS=$W $py experiments/sdss/traditional.py
      WORKERS=$W $py experiments/sdss/example.py distortion five
      WORKERS=$W $py experiments/sdss/sensitivity.py && $py experiments/sdss/sensitivity.py join ;;
    decam)
      for f in E1 short; do FIELD=$f WORKERS=$W $py experiments/decam/run.py first; done
      $py experiments/decam/rings.py
      $py experiments/decam/run.py prepare
      WORKERS=$W $py experiments/decam/run.py refraction learn solve single few loose width color
      WORKERS=$W $py experiments/decam/whole.py turns known simulated quasars
      WORKERS=$W $py experiments/decam/hidden.py pairs epochs population
      FIELD=short WORKERS=$W $py experiments/decam/run.py prepare refraction learn solve single kernels
      FIELD=short WORKERS=$W $py experiments/decam/whole.py turns known simulated quasars ;;
    images)
      # the public images: about 3 GB. First the figure with a star and a quasar, then the eight fields, then the brown dwarfs
      $py experiments/decam/zoom_fetch.py E1 11 g 5 && $py experiments/decam/zoom.py measure tie stack
      # (E1 has the refraction of its stars from the part sdss)
      for f in E1 X2 S1 C1 E2 X1 S2 C2; do
        $py experiments/decam/zoom_fetch.py $f 28 i 4
        [ $f = E1 ] || $py experiments/gaia/chromatic.py $f
        FIELD=$f WORKERS=$W $py experiments/decam/pixels.py measure learn
      done
      for f in E1 X2 S1 C1 E2 X1 S2 C2; do FIELD=$f WORKERS=$W $py experiments/decam/pixels.py solve; done
      $py experiments/decam/pixels.py pool
      $py experiments/benchmark/fetch.py && WORKERS=$W $py experiments/benchmark/decam.py fetch solve && WORKERS=$W $py experiments/benchmark/run.py prepare solve score ;;
    simulations)
      $py experiments/simulations/run.py reach
      WORKERS=$W $py experiments/simulations/run.py
      ;;
    rubin)
      [ -n "$SCHEDULE" ] && $py experiments/rubin/schedule.py "$SCHEDULE"  # the file is named in experiments/results/rubin/schedule.json
      $py experiments/gaia/chromatic.py rubin
      for seed in 1 2 3 4 5 6 7 8; do WORKERS=$W $py experiments/rubin/simulate.py $seed; WORKERS=$W $py experiments/rubin/simulate.py $seed shared; done
      $py experiments/rubin/simulate.py pool && $py experiments/rubin/simulate.py pool shared ;;
    paper)
      $py experiments/blind.py && $py experiments/published/ties.py
      $py experiments/timing.py && $py experiments/manifest.py write
      $py experiments/figures.py && $py experiments/paper.py write && $py experiments/paper.py check ;;
    *) echo "unknown part: $part"; exit 1 ;;
  esac
done
