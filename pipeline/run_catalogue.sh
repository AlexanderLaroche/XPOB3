#!/bin/bash
# The catalogue chain of a release, from its data products and calibrated MS grid (xpob/io.py):
#
#   holdout calibration   step 11 (held-out null), 14 (GOF reference), 12 (injections), 13 (thresholds)
#   fits                  xpob.fit on the fit sample in NCHUNK chunks, then xpob.stack and xpob.diagnostics
#   selection             xpob.select (model posteriors, flags, calibrated MS+MS detections); for a release with
#                         a hot_grid, the hot second pass (xpob.hotpass) merged into fit_merged.fits / select.fits
#   parameters            step 15a (colour-Teff relation and sigma_E from IACOB / Q25 on this selection),
#                         step 15 (colour Teff, log L)
#
#   bash pipeline/run_catalogue.sh RELEASE
#   env PYTHON (default python), NCHUNK (default 16), GPU_LOCK (a lock file shared by GPU jobs on the
#   machine, optional), FIT_ARGS (overrides of the release's fit defaults; normally empty),
#   GPUS (comma-separated device ids, e.g. 0,1,2,3: the fit chunks run in parallel, JOBS_PER_GPU at a time
#   on each device, with CUDA_VISIBLE_DEVICES set per job and logs in runs/RELEASE/chunks/worker_*.log;
#   unset: one chunk after another, as before; GPU_LOCK is not used for the parallel chunks),
#   JOBS_PER_GPU (default 1; 2-3 can fill a GPU the fitter leaves idle between kernel launches, best with
#   the CUDA MPS daemon running)
#
# Outputs in runs/RELEASE/. Every step skips when its output exists, so a rerun resumes. Run it from a
# clean checkout: the commit is recorded in every fit table, and xpob.stack refuses parts fitted with
# different code.
set -e -o pipefail
cd "$(dirname "$0")/.."
REL=${1:?usage: run_catalogue.sh RELEASE}
P="${PYTHON:-python} -u -W ignore"
NCHUNK=${NCHUNK:-16}
LK=${GPU_LOCK:+flock $GPU_LOCK}
D=runs/$REL
H=$D/holdout_s0
C=$D/chunks
FIT=$($P -c "from xpob import io; print(io.product('fit_sample', '$REL'))")
mkdir -p $D $H $C

run() { local done=$1; shift
  if [ -e "$done" ]; then echo "--- skip (exists: $done)"; return 0; fi
  echo "=== $* ($(date))"; "$@"; echo "=== done ($(date))"; }

dirty=$(git status --porcelain --untracked-files=no -- xpob pipeline || true)
[ -z "$dirty" ] || { echo "ABORT: uncommitted changes in xpob/ or pipeline/:"; echo "$dirty"; exit 1; }
echo "$PWD at $(git rev-parse --short HEAD)"

# --- holdout calibration, fitted like the real stars ------------------------------------------------
run $H/null.fits        $LK $P pipeline/11_holdout_null.py --release $REL --run-dir $H --fit-args "$FIT_ARGS"
run $H/gof_ref.npz      $P pipeline/14_gof_reference.py --release $REL --run-dir $H
run $H/inject.fits      $LK $P pipeline/12_inject_real.py --release $REL --run-dir $H --fit-args "$FIT_ARGS"
run $H/thresholds.json  $P pipeline/13_thresholds.py --release $REL --run-dir $H

# --- fits ---------------------------------------------------------------------------------------------
last=$(printf "%02d" $((NCHUNK - 1)))
[ -e $C/ids_$last.npy ] || $P -c "
import numpy as np
s = np.load('$FIT')
for i, p in enumerate(np.array_split(s, $NCHUNK)):
    np.save(f'$C/ids_{i:02d}.npy', p)
print(f'{len(s):,} fit stars in $NCHUNK chunks')"
if [ -z "$GPUS" ]; then
  for i in $(seq -w 0 $last); do
    out=$C/fit_part$i.fits
    run "${out%.fits}.json" $LK $P -m xpob.fit --release $REL --source-ids $C/ids_$i.npy $FIT_ARGS --out $out
  done
else
  # one worker per (device, slot); worker w fits the chunks i with i mod (number of workers) == w in turn,
  # so no device ever runs more than JOBS_PER_GPU fits
  IFS=, read -ra GPU_IDS <<< "$GPUS"
  JPG=${JOBS_PER_GPU:-1}
  [ ${#GPU_IDS[@]} -ge 1 ] && [[ "$JPG" =~ ^[1-9][0-9]*$ ]] || {
    echo "ABORT: GPUS=$GPUS JOBS_PER_GPU=$JPG: need at least one device and JOBS_PER_GPU >= 1"; exit 1; }
  NW=$(( ${#GPU_IDS[@]} * JPG ))
  worker() { local gpu=$1 w=$2 i out
    for i in $(seq -w 0 $last); do
      [ $(( 10#$i % NW )) -eq "$w" ] || continue
      out=$C/fit_part$i.fits
      run "${out%.fits}.json" env CUDA_VISIBLE_DEVICES=$gpu $P -m xpob.fit --release $REL \
          --source-ids $C/ids_$i.npy $FIT_ARGS --out $out
    done; }
  w=0
  for gpu in "${GPU_IDS[@]}"; do
    for _ in $(seq 1 $JPG); do
      echo "=== worker $w on GPU $gpu: log $C/worker_$w.log"
      worker "$gpu" "$w" >> $C/worker_$w.log 2>&1 &
      w=$((w + 1))
    done
  done
  fail=0
  for pid in $(jobs -p); do wait "$pid" || fail=1; done
  [ "$fail" -eq 0 ] || { echo "ABORT: a fit worker failed (logs: $C/worker_*.log)"; exit 1; }
  for i in $(seq -w 0 $last); do
    [ -e $C/fit_part$i.json ] || { echo "ABORT: chunk $i was not fitted (logs: $C/worker_*.log)"; exit 1; }
  done
fi

# --- stack, diagnostics, selection, parameters (CPU) --------------------------------------------------
run $D/fit.fits $P -m xpob.stack $(ls $C/fit_part??.fits) --expect $FIT --out $D/fit.fits
[ -s $D/diagnostics.txt ] || $P -m xpob.diagnostics $D/fit.fits > $D/diagnostics.txt 2>&1
SEL="--gof-ref $H/gof_ref.npz --thresholds $H/thresholds.json"
HOT=$($P -c "from xpob import io; print(io.RELEASES['$REL'].get('hot_grid') or '')")
if [ -z "$HOT" ]; then
  run $D/select.fits $P -m xpob.select $D/fit.fits --out $D/select.fits $SEL
else   # hot second pass (xpob.hotpass): gate on the first pass, refit with the hot grid, merge row by row
  run $D/select_p1.fits $P -m xpob.select $D/fit.fits --out $D/select_p1.fits $SEL
  run $D/ids_hot.npy $P -m xpob.hotpass gate $D/select_p1.fits --release $REL --out $D/ids_hot.npy
  run $D/fit_hot.json $LK $P -m xpob.fit --release $REL --ms-grid $PWD/$HOT --source-ids $D/ids_hot.npy \
      $FIT_ARGS --out $D/fit_hot.fits
  run $D/select_hot.fits $P -m xpob.select $D/fit_hot.fits --out $D/select_hot.fits $SEL
  run $D/fit_merged.fits $P -m xpob.hotpass merge $D/fit.fits $D/fit_hot.fits --out $D/fit_merged.fits
  run $D/select.fits $P -m xpob.hotpass merge $D/select_p1.fits $D/select_hot.fits \
      --hot-fit $D/fit_hot.fits --out $D/select.fits
fi
FITM=$D/fit.fits; [ -z "$HOT" ] || FITM=$D/fit_merged.fits
run $D/teff_relation.json $P pipeline/15a_teff_calibration.py $D/select.fits --fit $FITM \
    --out $D/teff_relation.json
run $D/catalogue.fits $P pipeline/15_parameters.py $D/select.fits --fit $FITM --release $REL \
    --relation $D/teff_relation.json --out $D/catalogue.fits
echo "catalogue chain done ($(date)): $D/catalogue.fits"
