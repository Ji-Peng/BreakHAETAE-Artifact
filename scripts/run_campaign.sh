#!/usr/bin/env bash
# Recover each of the paper's four campaign keys from the sufficient statistics
# shipped under data/campaign/stats/, with the public pipeline and nothing else.
#
# For each key this runs, in order:
#   analysis/merge.py   -- sums the shipped aggregate, re-checks the aggregation
#                          invariants, runs the estimator and FORCES the endgame
#   analysis/verify.py  -- re-decides the success criterion on the candidate the
#                          endgame wrote, from the PUBLIC KEY alone
#
# WHY BOTH.  merge.py reaches the certificate and prints it; verify.py is a
# different program that reads only the public key and the candidate, has no
# --truth input of any kind, and withholds PASS unless a corrupted candidate is
# rejected on the same key.  One says "the pipeline got there"; the other says
# "a third party, holding no secret, agrees it is there".  Running only the
# first would leave the criterion decided by the program that has the answer in
# memory.
#
# GROUND TRUTH IS PASSED TO merge.py AND IS NOT ON THE RECOVERY PATH.  --truth
# feeds the MONITORING lines -- the correlation, the true error count, and the
# final coefficient agreement, which is printed after the certificate and not
# used to reach it.  verify.py is not given it at all.
#
# WHAT THIS DOES NOT DO, FOR THREE OF THE FOUR KEYS: it does not reproduce the
# paper's recovery table.  The table pins, for each key, the FIRST pass on which
# the criterion held.  For keys A, B and C those intermediate products were
# overwritten by later merges, so what ships is a later merged state and the
# readings below are the readings AT THE SHIPPED COUNT, not the table's cells.
# Key D is the exception: its first-certifying pass was frozen read-only as it
# was written, so the state that ships for it IS the state the table pins.
# data/README.md says which state each file is, one key at a time.
#
# Usage: run_campaign.sh [A|B|C|D ...]      (default: all four)
# Exit 0 every key recovered and verified, 1 one did not, 2 an input was
# missing or unreadable -- which is not a failed recovery.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
WORK="${HPA_CAMPAIGN_WORK:-$HERE/campaign_work}"
BUDGET="${HPA_ENDGAME_BUDGET:-7200}"

EX_OK=0; EX_FAIL=1; EX_NOREAD=2
rc=$EX_OK
note_fail() { rc=$EX_FAIL; }
note_noread() { [ "$rc" -eq "$EX_FAIL" ] || rc=$EX_NOREAD; }

mkdir -p "$WORK" || { echo "[campaign] CANNOT create $WORK" >&2; exit $EX_NOREAD; }

keys=("$@")
[ "${#keys[@]}" -eq 0 ] && keys=(A B C D)

# Check the shipped files BEFORE recovering anything.  The one that matters is
# that the key-A aggregate is refused by the loader without the flag; a run that
# recovered four keys and never established that would have shown that the
# statistics are good and nothing at all about the guard around them.
echo "[campaign] checking the shipped statistics before using them"
# CAPTURE THE STATUS BEFORE ANY TEST TOUCHES IT.  `if ! cmd; then trc=$?` reads
# the status of the NEGATED pipeline, which is 0 whenever the branch is taken --
# so this gate used to announce "did not pass their own checks (exit 0)" and
# then return success, and `make campaign` exited 0 on a tree whose statistics
# had just failed. A refusal that prints itself and returns 0 is the failure
# this whole file is arranged against. Run, capture, then test the captured
# value; never read $? inside a condition that has already consumed it.
"$PY" "$HERE/scripts/test_campaign_stats.py"
trc=$?
if [ "$trc" -ne 0 ]; then
  echo "[campaign] the shipped statistics did not pass their own checks (exit $trc);" >&2
  echo "[campaign] not attempting any recovery on them." >&2
  exit "$trc"
fi

# Per key: public key, shipped aggregate, truth, extra merge flags.
# Key A's aggregate was written before the file format carried a message band,
# so it declares the gap and the loader refuses it without the flag below.  That
# refusal is the point and the flag is deliberately not hidden in a variable
# somewhere: it is on the command line every time.
pk_of()    { case "$1" in A) echo keyA_haetae120.pk;; B) echo keyB_haetae120.pk;; C) echo keyC_haetae260.pk;; D) echo keyD_haetae120.pk;; esac; }
agg_of()   { case "$1" in A) echo keyA_haetae120.npz;; B) echo keyB_haetae120.npz;; C) echo keyC_haetae260.npz;; D) echo keyD_haetae120.npz;; esac; }
flags_of() { case "$1" in A) echo --allow-legacy-bands;; *) echo "";; esac; }

SUMMARY="$WORK/summary.txt"
: > "$SUMMARY"

for k in "${keys[@]}"; do
  PK="$HERE/data/campaign/$(pk_of "$k")"
  AGG="$HERE/data/campaign/stats/$(agg_of "$k")"
  TRUTH="$HERE/data/campaign/truth/key$k.npz"
  CAND="$WORK/key$k.candidate.npz"
  MLOG="$WORK/key$k.merge.log"
  VLOG="$WORK/key$k.verify.log"

  echo
  echo "=============================================================="
  echo "KEY $k  -- merge, force the endgame, then verify from the public key"
  echo "=============================================================="
  for f in "$PK" "$AGG" "$TRUTH"; do
    if [ ! -r "$f" ]; then
      echo "[campaign] CANNOT READ $f -- no recovery was attempted for key $k." >&2
      echo "key $k  CANNOT READ (missing $(basename "$f"))" >> "$SUMMARY"
      note_noread; continue 2
    fi
  done

  rm -f "$CAND"
  # shellcheck disable=SC2046
  "$PY" "$HERE/analysis/merge.py" --pk "$PK" --truth "$TRUTH" \
        --endgame force --endgame-budget "$BUDGET" --recovered "$CAND" \
        $(flags_of "$k") "$AGG" 2>&1 | tee "$MLOG"
  mrc=${PIPESTATUS[0]}
  if [ "$mrc" -ne 0 ]; then
    echo "[campaign] merge.py exited $mrc for key $k" >&2
    echo "key $k  MERGE FAILED (exit $mrc)" >> "$SUMMARY"
    note_fail; continue
  fi
  if [ ! -s "$CAND" ]; then
    # merge.py exits 0 when the endgame returns nothing; that is a real
    # outcome and must not be read as a crash, nor as a success.
    echo "[campaign] no certificate for key $k: the endgame returned nothing." >&2
    echo "key $k  NO CERTIFICATE from the shipped statistics" >> "$SUMMARY"
    note_fail; continue
  fi

  echo
  "$PY" "$HERE/analysis/verify.py" --pk "$PK" --candidate "$CAND" 2>&1 | tee "$VLOG"
  vrc=${PIPESTATUS[0]}

  # EVERY NUMBER BELOW IS READ BACK OUT OF THE LOGS THE TWO PROGRAMS JUST
  # WROTE.  Nothing here recomputes a quantity, and nothing here carries a
  # literal: a summary that restated a value would be a second place for it to
  # be wrong, and the failure mode is a summary that is right about a run that
  # did not happen.
  cnt=$(sed -n 's/.*\bcnt=\([0-9][0-9]*\).*/\1/p' "$MLOG" | head -1)
  rho=$(sed -n 's/.*MONITORING rho=\([0-9.]*\).*/\1/p' "$MLOG" | head -1)
  nerr=$(sed -n 's/.*nerr=\([0-9]*\/[0-9]*\).*/\1/p' "$MLOG" | head -1)
  sup=$(sed -n 's/.*pk_zero = [0-9.]* at support=\([0-9]*\).*/\1/p' "$MLOG" | head -1)
  match=$(sed -n 's/.*agreement with ground truth: \([0-9]*\/[0-9]*\).*/\1/p' "$MLOG" | head -1)
  pz=$(sed -n 's/.*PREDICATE 1 .*pk_zero = \([0-9.]*\),.*/\1/p' "$VLOG" | head -1)
  alpha=$(sed -n 's/.*PREDICATE 2  legal alphabet : *\([A-Z]*\).*/\1/p' "$VLOG" | head -1)
  res=$(sed -n 's/.*RESULT: \([A-Z ]*\).*/\1/p' "$VLOG" | head -1)

  case "$vrc" in
    0) verdict="verified" ;;
    2) verdict="COULD NOT VERIFY (exit 2: run make reference first)"; note_noread ;;
    *) verdict="VERIFY FAILED (exit $vrc)"; note_fail ;;
  esac
  printf 'key %s  cnt=%s rho=%s n_err=%s support=%s pk_zero=%s alphabet=%s matched=%s  verify: %s (%s)\n' \
    "$k" "${cnt:-?}" "${rho:-?}" "${nerr:-?}" "${sup:-?}" "${pz:-?}" \
    "${alpha:-?}" "${match:-?}" "${res:-?}" "$verdict" >> "$SUMMARY"
done

echo
echo "=============================================================="
echo "CAMPAIGN SUMMARY -- read back from the logs under $WORK"
echo "=============================================================="
cat "$SUMMARY"
cat <<'TAIL'

n_err and the matched-coefficient column are MONITORING readouts: they need the
ground truth shipped beside the statistics and no adversary has them.  pk_zero
and the alphabet come from analysis/verify.py, which was given the public key
and the candidate and nothing else.

For keys A, B and C these are the readings AT THE SHIPPED COUNT, and they are
not the paper's recovery table: its cells pin the first pass on which the
criterion held, and for those three keys that pass was overwritten by later
merges and does not survive.  For key D it does survive -- its first-certifying
pass was frozen as it was written -- so key D's row is the one place where these
readings and the table are the same reading.
TAIL

case "$rc" in
  0) echo; echo "CAMPAIGN: PASS -- every key requested recovered and verified." ;;
  1) echo; echo "CAMPAIGN: FAIL -- see the lines above." ;;
  *) echo; echo "CAMPAIGN: INCOMPLETE -- something could not be read, so this is NOT a pass." ;;
esac
exit "$rc"
