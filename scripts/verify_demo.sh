#!/usr/bin/env bash
# Run the recovery-certificate verifier on BOTH public-key formats.
#
# WHY BOTH, AND WHY IT IS NOT ONE RUN WITH A FLAG
# d is the commitment-rounding parameter, and it changes two things the
# certificate depends on: the public-key relation the syndrome is computed from,
# and the legal alphabet the second predicate tests.  At d=0 both secret vectors
# are ternary; at d=1 key generation folds the commitment rounding residue back
# into s2 and widens it to {-2,...,2}.  A verifier that got that wrong would
# either reject a correct key or accept an illegal one, and it would do so on
# only one of the two formats -- so running one of them proves half of what is
# needed.  `analysis/pk.py` carries a separate checker class per format and
# `make_checker` picks between them; this script exercises both, on real keys.
#
# The two keys here are DEMONSTRATION keys, generated fresh for this purpose by
# scripts/make_demo_key.sh.  They are not the keys the paper recovers, and the
# the campaign keys, their statistics and their recovered vectors are under
# data/campaign/ and are exercised by `make campaign`.  See data/README.md.
#
# Exit code: 0 only if BOTH pairs PASS with their negative control firing.  The
# verifier's own codes are preserved -- 1 FAIL, 2 CANNOT READ, 3 driver diverged
# -- and the worst one seen is what this script returns, so a missing file never
# comes back looking like a failed check.
set -uo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"

PAIRS="data/demo/haetae120_d1:d=1, HAETAE-120: s1 ternary, s2 widened to {-2,...,2}
data/demo/haetae260_d0:d=0, HAETAE-260: both vectors ternary"

worst=0
while IFS=: read -r base note; do
  [ -z "$base" ] && continue
  echo "======================================================================"
  echo " $base   ($note)"
  echo "======================================================================"
  "$PY" "$HERE/analysis/verify.py" --pk "$HERE/$base.pk" \
        --candidate "$HERE/$base.cert.npz"
  rc=$?
  [ "$rc" -gt "$worst" ] && worst=$rc
  echo
done <<< "$PAIRS"

# Third stage: inputs that are NOT secret keys must be refused, and a correct
# key in an unusual representation must still be accepted.  The two stages above
# only ever show the verifier integer candidates, so on their own they cannot
# distinguish a sound checker from one that converts its input before checking
# it -- which is what this one used to do.  Kept here rather than in a separate
# target because a check nothing runs is the failure mode it exists to catch.
echo "======================================================================"
echo " malformed candidates   (each names the input that turns a guard red)"
echo "======================================================================"
"$PY" "$HERE/scripts/reject_malformed.py"
rc=$?
[ "$rc" -gt "$worst" ] && worst=$rc
echo

if [ "$worst" -eq 0 ]; then
  echo "BOTH FORMATS PASS -- each with its negative control firing, and"
  echo "malformed candidates are refused while a re-typed correct key is not."
else
  echo "NOT ALL FORMATS PASSED (worst exit code $worst: 1 = FAIL, 2 = CANNOT READ," \
       "3 = the driver and pk.is_certificate disagreed)." >&2
fi
exit "$worst"
