#!/bin/bash
# r3.3/r3.4 template grid chain (replaces run_grid.sh's final step-9 build and step 9b): member cache (9p), member
# chi2 against the reference grid (9q), the rejection grid of all members and of step 11's half A (9r), and
# the template labels of both (9c). The step-8 members are the reference grid's (run_grid.sh of that release).
#
#   bash pipeline/run_grid_reject.sh RELEASE
#     RELEASE   a release with ms_member_cache, ms_reject_ref, ms_reject_chi2_ref and ms_grid_reject (xpob/io.py);
#               member inputs from its ms_member_inputs
#   env PYTHON (default python), THREADS (default 16), NO_HALF_A=1 (skip the half-A grid),
#       TCOV=old|d8 (step 9r's --tcov; default: the release's ms_grid_tcov, e.g. d8 for r34),
#       MEMBER_DIR=DIR (use DIR/members.h5 and DIR/chi2_ref.npz instead of the release's ms_member_cache and
#       ms_reject_chi2_ref; 9p/9q are then skipped: a cache built once, 12 GB, can be reused this way. A fresh
#       clone leaves it unset and 9p/9q rebuild the cache.)
#
# Writes (each step refuses to overwrite, so a rerun resumes):
#   ms_member_cache                                  step 9p (one pass over the XP file, ~12 GB)
#   ms_reject_chi2_ref                               step 9q
#   ms_grid, ms_grid_cal (+ .members/.rejected.npy, .reject.npz/.json)   step 9r --build all
#   <ms_grid_cal>.template_mass.npz                  step 9c
#   runs/RELEASE/holdout_s0/ms_grid_holdA{,_cal}.h5 (+ template_mass)    step 9r --build A: step 11 uses them
# CPU only (torch on the CPU); about 2 h in all.
set -eo pipefail
cd "$(dirname "$0")/.."
REL=$1
[ -n "$REL" ] || { sed -n 2,18p "$0"; exit 2; }
P="${PYTHON:-python} -u -W ignore"
T=${THREADS:-16}
path() { $P -c "from xpob import io; p = io.RELEASES['$REL'].get('$1'); print(p if p else '')"; }
CACHE=$(path ms_member_cache); CHI2=$(path ms_reject_chi2_ref); CAL=$(path ms_grid_cal)
if [ -n "$MEMBER_DIR" ]; then
  CACHE=$MEMBER_DIR/members.h5; CHI2=$MEMBER_DIR/chi2_ref.npz
  for f in "$CACHE" "$CHI2"; do [ -f "$f" ] || { echo "MEMBER_DIR: $f missing"; exit 2; }; done
fi
for v in CACHE CHI2 CAL; do [ -n "${!v}" ] || { echo "release $REL has no ${v,,} path"; exit 2; }; done
HOLD=runs/$REL/holdout_s0
TC=${TCOV:+--tcov $TCOV}
MC="--cache $CACHE --chi2-ref $CHI2"
[ -n "$MEMBER_DIR" ] || mkdir -p "$(dirname "$CACHE")" "$(dirname "$CHI2")"
LOG=${CAL%.h5}_chain.log
run() { echo "=== $* ($(date))" | tee -a "$LOG"; CUDA_VISIBLE_DEVICES= "$@" 2>&1 | tee -a "$LOG"; }

[ -f "$CACHE" ] || run $P pipeline/09p_member_cache.py --release $REL
[ -f "$CHI2" ]  || run $P pipeline/09q_member_chi2_ref.py --release $REL --threads $T
[ -f "$CAL" ]   || run $P pipeline/09r_reject_grid.py --release $REL --build all --threads $T $TC $MC
[ -f "${CAL%.h5}.template_mass.npz" ] || run $P pipeline/09c_template_labels.py "$CAL"
if [ -z "$NO_HALF_A" ]; then
  [ -f $HOLD/ms_grid_holdA_cal.h5 ] || run $P pipeline/09r_reject_grid.py --release $REL --build A --threads $T $TC $MC
  [ -f $HOLD/ms_grid_holdA_cal.template_mass.npz ] || run $P pipeline/09c_template_labels.py $HOLD/ms_grid_holdA_cal.h5
fi
echo "=== run_grid_reject done ($(date))" | tee -a "$LOG"
