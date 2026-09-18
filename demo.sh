#!/usr/bin/env bash
# A small end-to-end collect -> aggregate -> analyse run on one machine.
#
# WHAT THIS DEMONSTRATES, AND WHAT IT DOES NOT
# It demonstrates that the pipeline runs: many collector processes sign
# disjoint bands in parallel, each streams into an accumulator that reduces
# signatures to sufficient statistics, the statistics are summed with their
# invariants re-checked, and the analysis reports the paper's quantities.
#
# It does NOT recover a key, and it is not meant to.  The correlation grows as
# rho^2 = cnt/(cnt + T_0) with T_0 on the order of 1e11, so at the default
# scale here rho is essentially zero.  The four recoveries in the paper each
# consumed on the order of 1e12 signatures.  Scale up with SIGS and JOBS if you want to
# watch rho move, but the gap is many orders of magnitude and no artifact
# evaluation closes it.
#
#   HPA_MODE=2|3|5   parameter set (default 5)
#   JOBS=<n>         parallel collector|accumulator pipelines (default: nproc)
#   SIGS=<n>         signatures per pipeline (default 20000)
#
# One pipeline occupies about one core: the collector dominates and the
# accumulator costs roughly a tenth of it.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
MODE="${HPA_MODE:-5}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
SIGS="${SIGS:-20000}"
WORK="$HERE/demo_work"
COLL="$HERE/collector/bin/collector"
PY="${PY:-python3}"

if [ ! -x "$COLL" ]; then
  echo "collector not built; run: make build" >&2
  exit 1
fi

rm -rf "$WORK"; mkdir -p "$WORK/parts"

echo "======================================================================"
echo " DEMO  parameter set HPA_MODE=$MODE, $JOBS pipelines x $SIGS signatures"
echo "======================================================================"

# One key, generated fresh.  No key is shipped with this artifact: the campaign
# keys embed real secrets, and a reader is better served by generating their own.
KEY="$WORK/demo.key"
"$COLL" keygen "$KEY" 2>/dev/null
echo "[demo] fresh key generated ($(basename "$KEY"))"

# Extract the bare public key into its own file.  Nothing about the attack
# needs more than this: the estimator, the endgame and the success criterion
# all read the verification key and nothing else.  Handing the merge a file
# that contains only the public key makes that concrete rather than a promise.
PKFILE="$WORK/demo.pk"
$PY - "$KEY.meta" "$PKFILE" <<'EOF'
import struct, sys
with open(sys.argv[1], "rb") as f:
    N, K, L, M, pkb = struct.unpack("<5I", f.read(20))
    open(sys.argv[2], "wb").write(f.read(pkb))
EOF
echo "[demo] public key extracted ($(stat -c %s "$PKFILE") bytes)"

# Each worker gets its own half-open band from the allocator and signs exactly
# that band before exiting, so bands cannot overlap however the run is
# interrupted or restarted.  Disjointness is structural, not a convention.
echo "[demo] collecting on $JOBS pipelines"
pids=()
for w in $(seq 0 $((JOBS - 1))); do
  OFF=$($PY "$HERE/analysis/alloc.py" offset 1 "$w" 0)
  (
    "$COLL" run "$SIGS" "$OFF" "$KEY" - 2>/dev/null \
      | $PY "$HERE/analysis/accumulator.py" \
            --mode "$MODE" --key "$KEY" \
            --group 1 --worker "$w" --slot 0 \
            --label "demo" --quiet \
            --out "$WORK/parts/part_w${w}.npz" 2>"$WORK/parts/acc_w${w}.err"
  ) &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [ "$fail" != 0 ]; then
  echo "[demo] at least one pipeline failed" >&2
  exit 1
fi
echo "[demo] $(ls "$WORK"/parts/*.npz 2>/dev/null | wc -l) part files written"

# Summing re-checks every invariant: one key, one parameter set, disjoint
# bands.  Any violation aborts rather than being skipped.
echo "[demo] aggregating"
$PY "$HERE/analysis/aggregate.py" --out "$WORK/aggregate.npz" \
    --manifest "$WORK/manifest.json" "$WORK/parts"

# --pk is the only key input the attack needs.  --truth supplies ground truth
# for the monitoring readouts (the correlation and the true error count); it is
# never consulted by the endgame or by the success criterion.  Drop it and the
# run still works, reporting the public quantities only.
echo "[demo] analysing"
$PY "$HERE/analysis/merge.py" --pk "$PKFILE" --truth "$KEY.meta" \
    --curve "$WORK/curve.log" "$WORK/aggregate.npz"

echo
echo "[demo] done.  Working files are under $WORK"
echo "[demo] rho is expected to be near zero at this scale; see the note at the"
echo "[demo] top of this script and the README before reading anything into it."
