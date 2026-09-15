#!/usr/bin/env bash
# Prove the pipeline is wired correctly.
#
# This is not a benchmark and not a demonstration of the attack.  It checks the
# properties the pipeline's correctness rests on, each of which has failed
# silently at some point in this project's history and none of which announces
# itself when it breaks:
#
#   * the compiled binary is the parameter set you think it is;
#   * the one optimisation applied to the reference signing loop changes no
#     output byte;
#   * message counters above 2^32 really are distinct (a 32-bit counter caps
#     the number of distinct messages and makes workers re-sign one range);
#   * sufficient statistics are additive over disjoint bands, and the same
#     statistics presented twice are refused rather than summed;
#   * the success criterion rejects a forged certificate.
#
# Runs in a few minutes on one machine.  Needs no cluster and no GPU.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ART="$(cd "$HERE/.." && pwd)"
MODE="${HPA_MODE:-5}"
WORK="$ART/selftest_work"

rm -rf "$WORK"; mkdir -p "$WORK"

echo "======================================================================"
echo " SELF-TEST  (parameter set HPA_MODE=$MODE)"
echo "======================================================================"

# A build failure here is, in a tree that has never fetched the reference
# implementation, ALWAYS the same failure -- and the line that says so is inside
# the log.  Answering a reviewer's first command with a file path is how a
# five-second fix becomes a dead end, so print the build's own diagnosis inline
# and keep the log as the place the rest of it lives.  `make drill` from the
# same bare tree already does this (analysis/drill.py names the fix on the
# spot); this matches it.
build_failed() {                       # $1 = which build, $2 = its log
  echo >&2
  echo "FAIL: $1 build failed.  What the build itself said:" >&2
  sed -n "1,12p" "$2" | sed "s/^/    /" >&2
  if grep -q "reference tree not found" "$2"; then
    echo >&2
    echo "  This tree has never fetched the reference implementation, which the" >&2
    echo "  collector is compiled against.  Fetch it and re-run:" >&2
    echo >&2
    echo "      make reference      # one pinned clone, no compiler needed" >&2
    echo "      make selftest" >&2
  fi
  echo >&2
  echo "  full log: $2" >&2
  exit 1
}

# Build both variants of the collector: the hoisted one that is actually used,
# and the non-hoisted one that reproduces the reference signing loop.
echo "[build] hoisted collector"
HPA_MODE="$MODE" bash "$ART/collector/build.sh" > "$WORK/build_hoist.log" 2>&1 \
  || build_failed "hoisted" "$WORK/build_hoist.log"
cp "$ART/collector/bin/collector" "$WORK/collector_hoisted"

echo "[build] non-hoisted collector (reference signing loop)"
HPA_MODE="$MODE" CC="${CC:-gcc} -DHPA_NO_HOIST" bash "$ART/collector/build.sh" \
  > "$WORK/build_nohoist.log" 2>&1 \
  || build_failed "non-hoisted" "$WORK/build_nohoist.log"
cp "$ART/collector/bin/collector" "$WORK/collector_plain"

echo "[build] portable collector (no AVX2)"
# "UNAVAILABLE" AND "BROKEN" MUST NOT PRINT THE SAME SENTENCE.  This used to be
# `|| echo "portable build unavailable; that check will be skipped"`, which
# downgraded a GENUINE COMPILE ERROR to a skipped check and still exited 0 --
# while its two siblings above call build_failed on exactly the same event.  A
# host that cannot build portable and a portable build that is broken are
# different facts and now say so differently.  The skip is kept, because some
# hosts really cannot, but it must now NAME the reason it found in the log; an
# unexplained failure is a failure.
if HPA_MODE="$MODE" HPA_FORCE_PORTABLE=1 bash "$ART/collector/build.sh" \
     > "$WORK/build_portable.log" 2>&1; then
  cp "$ART/collector/bin/collector" "$WORK/collector_portable"
else
  why=$(grep -m1 -iE 'reference tree not found|unsupported|no such file|not available' \
        "$WORK/build_portable.log" || true)
  if [ -n "$why" ]; then
    echo "[build] portable build SKIPPED, and here is the reason it gave:"
    echo "        $why"
  else
    build_failed "portable" "$WORK/build_portable.log"
  fi
fi

# Leave the hoisted AVX2 binary in place as the usable one.
HPA_MODE="$MODE" bash "$ART/collector/build.sh" > /dev/null 2>&1
cp "$WORK/collector_hoisted" "$ART/collector/bin/collector"

HPA_MODE="$MODE" python3 "$HERE/selftest.py" --work "$WORK"
rc=$?
echo
if [ $rc -eq 0 ]; then
  echo "SELF-TEST PASSED"
else
  echo "SELF-TEST FAILED (exit $rc)" >&2
fi
exit $rc
