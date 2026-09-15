#!/usr/bin/env bash
# Negative controls ON THE GPU. A KAT that passes is evidence only if it would
# have failed on a wrong implementation, so each control here reintroduces one
# specific trap the port had to avoid and must make the GPU checker FAIL.
#
# Run build_hyperball_kat.sh first: these reuse its vectors in kat/out.
#
# THE BASELINE IS PART OF THE SUITE, NOT A COURTESY.
# A negative-control suite needs a positive control of its own. Without one,
# "all four deliberately wrong builds were rejected" and "this checker rejects
# everything, the real sampler included" produce the same four lines and the
# same exit 0 -- so on a genuinely broken sampler the script would report
# success in exactly the voice it uses for a healthy one. That is what this
# script did when run on its own, which is how it is documented and how anyone
# debugging one control runs it. `make gpu-mutation` checked a baseline before
# calling it (run_mutation_suite.sh, hyperball_negctl), so the suite was sound
# and this entry point was not, and nothing here said so. A check is only as
# good as its weakest entry point, so the baseline now lives here.
set -u
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_nvcc || { echo "FATAL no nvcc found; set NVCC" >&2; exit 2; }
hpa_gencode || exit 2
OUT="$HPA_HERE/kat/out"
[ -d "$OUT" ] || { echo "FATAL no vectors in $OUT; run build_hyperball_kat.sh" >&2; exit 2; }
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

# ------------------------------------------------------------- baseline ----
# Compile and run the UNMUTATED checker against the same vectors the controls
# will use. It must PASS. Everything below is conditional on this line, and it
# is deliberately first: a reader who stops after one screen sees whether the
# thing being controlled works at all.
echo "### BASELINE (no mutation) -- the real sampler must PASS"
BASE="$T/negctl_baseline"
if ! $NVCC -O3 $GENCODE -x cu "$HPA_HERE/kat_hyperball.cu" -I"$HPA_HERE" \
      -o "$BASE" 2>"$T/cc.log"; then
  echo "      -> COMPILE FAILED -- the baseline was NOT exercised"
  sed -n '1,4p' "$T/cc.log" | sed 's/^/      /'
  echo
  echo "GPU NEGATIVE CONTROLS: NO BASELINE -- the unmutated checker does not" >&2
  echo "                       build here, so nothing the controls could say" >&2
  echo "                       would be evidence. Not run, not a pass." >&2
  exit 1
fi
( cd "$OUT" && "$BASE" . ) > "$T/base.txt" 2>&1 || true
grep -E 'mismatched|VERDICT' "$T/base.txt" | tr -s ' '
if ! grep -q 'VERDICT: ALL COMPONENTS BIT-EXACT' "$T/base.txt"; then
  echo "      -> *** the UNMUTATED sampler FAILS its own KAT ***"
  echo
  echo "GPU NEGATIVE CONTROLS: NO BASELINE -- the real implementation does not" >&2
  echo "                       pass. Every \"rejected, as a negative control" >&2
  echo "                       must be\" line this script would print below is" >&2
  echo "                       then produced by a checker that rejects" >&2
  echo "                       everything, and says nothing about the four" >&2
  echo "                       traps it is supposed to be watching for." >&2
  exit 1
fi
echo "      -> baseline passes: the checker accepts the real sampler, so a"
echo "         rejection below is about the mutation and not about the checker"
echo

# ------------------------------------------------------- the four controls ----
# A control that prints its output and then exits 0 whatever happened is not a
# control: the one outcome it must be able to report -- "the checker did NOT
# notice this defect" -- would leave no trace an automated caller could see, and
# so would a control that failed to compile and was therefore never exercised.
# Both are counted below and both make this script exit non-zero, because the
# suite that runs it can only be as honest as its exit code.
fails=0; n=0
for D in HB_NEGCTL_QUIRK_OWN_LANE HB_NEGCTL_SMULH_FULLWIDTH \
         HB_NEGCTL_SCALAR_SQUARE HB_NEGCTL_ROUND_NOFIX; do
  n=$((n + 1))
  BIN="$T/negctl_$D"
  if ! $NVCC -O3 $GENCODE -x cu "$HPA_HERE/kat_hyperball.cu" -I"$HPA_HERE" \
        -D"$D" -o "$BIN" 2>"$T/cc.log"; then
    echo "### $D : COMPILE FAILED -- this control was NOT exercised"
    sed -n '1,4p' "$T/cc.log" | sed 's/^/      /'
    fails=$((fails + 1))
    continue
  fi
  echo "### $D"
  ( cd "$OUT" && "$BIN" . ) > "$T/out.txt" 2>&1 || true
  grep -E 'mismatched|VERDICT' "$T/out.txt" | tr -s ' '
  if grep -q 'VERDICT: FAIL' "$T/out.txt"; then
    echo "      -> rejected, as a negative control must be"
  else
    echo "      -> *** SURVIVED: the checker accepted a deliberately wrong"
    echo "         implementation, so its PASS on the real one means nothing ***"
    fails=$((fails + 1))
  fi
done

echo
if [ "$fails" = 0 ]; then
  echo "GPU NEGATIVE CONTROLS: baseline passed, all $n controls were rejected"
else
  echo "GPU NEGATIVE CONTROLS: $fails of $n were NOT rejected, or were never" >&2
  echo "                       exercised because they did not compile" >&2
  exit 1
fi
