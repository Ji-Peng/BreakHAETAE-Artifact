#!/usr/bin/env bash
# A KAT that cannot fail proves nothing.  Build the hint-chain checker with a
# deliberately wrong constant / wrong branch and confirm it reports FAIL on the
# same KAT the correct build passes.
#
#   ./mutation_hintchain.sh <file.kat>
#
# Every mutant below is a mistake that was actually available to make:
#   DQ2A_503        the engineering plan's (DQ-2)/ALPHA = 503 (it is 504)
#   ALPHA_512       MODE 2/3's ALPHA_HINT = 512 / LOG = 9 / HALF = 256
#   NO_FOLD         drop the hb == 504 -> 0 reflection fold
#   CRT_INVERTED    the plan's (1 - ((u^v)&1))*Q instead of Q & -((u^v)&1)
#   LOGICAL_DIV2    >> as a logical rather than arithmetic shift
#   ARITH_SHIFT     arithmetic >>32 on the Barrett product (the AVX2 code uses
#                   _mm256_srli_epi64, a LOGICAL shift)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
KAT="${1:-}"
if [ -z "$KAT" ] || [ ! -f "$KAT" ]; then
  echo "usage: $0 <file.kat>" >&2
  exit 1
fi
HPA_HERE="$HERE"
HPA_ART="$(cd "$HERE/.." && pwd)"
. "$HERE/kat_common.sh"
hpa_ref
OBJ="$HERE/bin/ref-obj-hintchain"
CC="${CC:-gcc}"
MARCH="${HPA_MARCH:-x86-64-v3}"
CFLAGS="-O3 -std=gnu99 -march=$MARCH -mavx2 -mbmi2 -mpopcnt -maes $REF_INC -I$HERE"
if [ ! -d "$OBJ" ]; then
  echo "run build_hintchain.sh first (need $OBJ)" >&2
  exit 1
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# run_mutant <label> <expect: catch|equivalent> <cflags...>
run_mutant() {
  local name="$1" expect="$2"; shift 2
  $CC $CFLAGS "$@" "$HERE/hintchain_hostcheck.c" "$OBJ/zzz_hintchain_ref.o" \
      "$OBJ"/0*.o -o "$TMP/m" 2>"$TMP/cc.log" || {
    echo "  $name  BUILD FAILED"; sed -n 1,5p "$TMP/cc.log"; FAILED=1; return; }
  if "$TMP/m" kat "$KAT" > "$TMP/out.log" 2>&1; then
    if [ "$expect" = equivalent ]; then
      echo "  $name  survived, AS EXPECTED (proven-equivalent mutant)"
    else
      echo "  $name  *** MUTANT PASSED -- the KAT does not cover this ***"
      FAILED=1
    fi
    return
  fi
  if grep -q 'FATAL parameter mismatch' "$TMP/out.log"; then
    echo "  $name  caught by the KAT header guard (refused to run)"
  else
    local n
    n=$(grep -c 'FAIL' "$TMP/out.log")
    echo "  $name  caught by data: FAIL in $n section(s); $(grep -m1 FAIL "$TMP/out.log" | sed 's/^ *//')"
  fi
  if [ "$expect" = equivalent ]; then
    echo "      (expected this one to survive -- re-check the equivalence claim)"
    FAILED=1
  fi
}

echo "[mutation] KAT under test: $KAT"
echo "[mutation] baseline (unmutated) must PASS:"
run_baseline() {
  $CC $CFLAGS "$HERE/hintchain_hostcheck.c" "$OBJ/zzz_hintchain_ref.o" \
      "$OBJ"/0*.o -o "$TMP/b" || exit 1
  if "$TMP/b" kat "$KAT" > "$TMP/b.log" 2>&1; then
    echo "  baseline        PASS"
  else
    echo "  baseline        *** FAIL -- fix the implementation first ***"
    grep FAIL "$TMP/b.log" | head -5
    exit 1
  fi
}
FAILED=0
run_baseline
echo "[mutation] each mutant must be CAUGHT:"
run_mutant "DQ2A_503     " catch -DHC_DQ2A=503
run_mutant "ALPHA_512    " catch -DHC_ALPHA_HINT=512 -DHC_LOG_ALPHA_HINT=9 \
                                 -DHC_HALF_ALPHA_HINT=256
# The two above are stopped by the header guard before a single coefficient is
# compared.  Re-run them with the guard bypassed so the DATA is shown to catch
# them too -- otherwise a KAT whose payload happened not to cover the fold
# would look protected when it is not.
run_mutant "DQ2A_503/data" catch -DHC_MUT_SKIP_HDR_GUARD -DHC_DQ2A=503
run_mutant "ALPHA_512/dat" catch -DHC_MUT_SKIP_HDR_GUARD -DHC_ALPHA_HINT=512 \
                                 -DHC_LOG_ALPHA_HINT=9 -DHC_HALF_ALPHA_HINT=256
run_mutant "HALF_127     " catch -DHC_HALF_ALPHA_HINT=127
run_mutant "NO_FOLD      " catch -DHC_MUT_NO_FOLD
run_mutant "CRT_INVERTED " catch -DHC_MUT_CRT_INVERTED
run_mutant "LOGICAL_DIV2 " catch -DHC_MUT_LOGICAL_DIV2
run_mutant "FREEZE_EXTRAQ" catch -DHC_MUT_FREEZE_EXTRA_Q
run_mutant "CSUB_STRICT  " catch -DHC_MUT_CSUB_STRICT
# Proven equivalent, kept as documentation of the analysis: the Barrett
# quotient is immediately truncated to its low 32 bits by _mm256_mul_epi32, so
# whether the >>32 is arithmetic or logical cannot change any output bit.  It
# is listed here so that the claim is tested rather than asserted.
run_mutant "ARITH_SHIFT  " equivalent -DHC_MUT_ARITH_SHIFT
echo
if [ "$FAILED" = 0 ]; then
  echo "=== MUTATION VERDICT: every mutant caught ==="
else
  echo "=== MUTATION VERDICT: A MUTANT SURVIVED -- KAT coverage is insufficient ==="
  exit 1
fi
