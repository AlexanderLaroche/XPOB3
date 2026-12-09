#!/bin/bash
# MS template grid chain: the step 8 <-> 9 iteration with SED-weighted member band extinctions, the 2D
# merge of step 9, the step-9b kappa calibration on the grid's own members (GPU) and the step-9c
# template labels.
#
#   bash pipeline/run_grid.sh RELEASE PREFIX [SEED_GRID]
#     RELEASE    release whose inputs and grid recipe are used (xpob/io.py)
#     PREFIX     output path prefix, e.g. grids/main_sequence_stars/ms   (files below)
#     SEED_GRID  grid whose SEDs give the first member band extinctions; default "none": the
#                step-7 blackbody band extinctions
#   env PYTHON (default python), FIT_ARGS (overrides of the release's fit defaults for the 9b member
#   fits; normally empty), NO_KAPPA=1 (skip 9b and 9c),
#   MISSING_XP_MAX (default 100): after each step-8 mask, step 8c lists the capped members without XP
#     spectra (${PREFIX}_itN.noxp.npy). If more than this many are missing the chain stops (exit 3) so
#     the list can go to an XP add-on (steps 2b --targets, 4b); rerun afterwards. -1 never stops.
#
# Writes (each step refuses to overwrite, so a rerun resumes):
#   ${PREFIX}_it0.h5           mask, band extinctions from SEED_GRID (+ .noxp.npy, step 8c)
#   ${PREFIX}_grid_it1.h5      grid from mask it0
#   ${PREFIX}_it1.h5           mask, SEDs of grid it1               -> registry ms_mask
#   ${PREFIX}_grid.h5          grid from mask it1 (+ .members.npy)  -> registry ms_grid
#   ${PREFIX}_it2.h5           mask, SEDs of the final grid (convergence check, step 8b)
#   ${PREFIX}_grid_cal.h5      step 9b, kappa on grid members       -> registry ms_grid_cal
#   ${PREFIX}_grid_cal.template_mass.npz   step 9c: MIST mass, frac_age, Teff per template
# Steps 8 and 9 are CPU (step 9 reads the whole XP file); 9b needs the GPU.
set -eo pipefail
cd "$(dirname "$0")/.."
REL=$1; PRE=$2; SEED=${3:-none}
[ -n "$REL" ] && [ -n "$PRE" ] || { sed -n 2,24p "$0"; exit 2; }
P="${PYTHON:-python} -u -W ignore"
mkdir -p "$(dirname "$PRE")"
LOG=${PRE}_chain.log
run() { echo "=== $* ($(date))" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }
skip() { [ -f "$1" ] && echo "=== exists: $1" | tee -a "$LOG"; }

xpcheck() {   # xpcheck MASK: step 8c; stop when too many members have no spectrum
  local nox=${1%.h5}.noxp.npy max=${MISSING_XP_MAX:-100}
  run $P pipeline/08c_members_without_xp.py "$1" --release $REL --out "$nox"
  local n=$($P -c "import numpy as np; print(len(np.load('$nox')))")
  if [ "$max" -ge 0 ] && [ "$n" -gt "$max" ]; then
    echo "=== STOP: $n members of $1 have no XP spectrum (> $max): send $nox to an XP add-on, then rerun" | tee -a "$LOG"
    exit 3
  fi
}

skip ${PRE}_it0.h5      || run $P pipeline/08_ms_mask.py --release $REL --sed-grid "$SEED" --out ${PRE}_it0.h5
skip ${PRE}_grid_it1.h5 || xpcheck ${PRE}_it0.h5
skip ${PRE}_grid_it1.h5 || run $P pipeline/09_ms_grid.py --release $REL --mask ${PRE}_it0.h5 --out ${PRE}_grid_it1.h5
skip ${PRE}_it1.h5      || run $P pipeline/08_ms_mask.py --release $REL --sed-grid ${PRE}_grid_it1.h5 --out ${PRE}_it1.h5
skip ${PRE}_grid.h5     || xpcheck ${PRE}_it1.h5
skip ${PRE}_grid.h5     || run $P pipeline/09_ms_grid.py --release $REL --mask ${PRE}_it1.h5 --out ${PRE}_grid.h5
skip ${PRE}_it2.h5      || run $P pipeline/08_ms_mask.py --release $REL --sed-grid ${PRE}_grid.h5 --out ${PRE}_it2.h5
run $P pipeline/08b_mask_convergence.py ${PRE}_it1.h5 ${PRE}_it2.h5 ${PRE}_grid.h5 --release $REL \
  || echo "=== WARNING: labels not converged at it2; consider another 8 <-> 9 round" | tee -a "$LOG"
if [ -z "$NO_KAPPA" ]; then
  skip ${PRE}_grid_cal.h5 || run $P pipeline/09b_kappa_calibration.py --release $REL --grid ${PRE}_grid.h5 \
      --kappas 0.02,0.05,0.1,0.2,0.5 --fit-args="$FIT_ARGS" --out ${PRE}_grid_cal.h5
  skip ${PRE}_grid_cal.template_mass.npz || run $P pipeline/09c_template_labels.py ${PRE}_grid_cal.h5
fi
echo "=== run_grid done ($(date))" | tee -a "$LOG"
