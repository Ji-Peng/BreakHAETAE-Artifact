#!/usr/bin/env bash
# Same idea as mutation_hintchain.sh, but the mutants are compiled INTO THE CUDA
# KERNELS and run on the GPU. Proves the GPU-side checker can fail, so its PASS
# means something. Needs an AVX2 host CPU and a GPU.
#
#   mutation_hintchain_gpu.sh <workdir> <nsig> <unit_items>
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_HERE="$HERE"
HPA_ART="$(cd "$HERE/.." && pwd)"
. "$HERE/kat_common.sh"
hpa_ref || exit 1
hpa_require_avx2 || exit 1
hpa_nvcc || { echo "FATAL no nvcc found; set NVCC" >&2; exit 1; }
WORK="${1:-${TMPDIR:-/tmp}/hpa_hcmut.$$}"
NSIG="${2:-256}"
UNIT="${3:-1048576}"
OBJ="$HERE/bin/ref-obj-hintchain"

HPA_MARCH=native "$HERE/build_hintchain.sh" >/dev/null || exit 1
mkdir -p "$WORK"
hpa_key || exit 1
"$HERE/bin/hintchain_kat_gen" "$WORK/m.kat" "$NSIG" "$KEY" \
    "$UNIT" 2>/dev/null || exit 1

# Build each mutant for THIS GPU only: a mismatched -arch still runs via PTX
# JIT but wastes minutes across a dozen rebuilds.
hpa_gencode "${NVCC_ARCH:-sm_80 sm_86 sm_89 sm_90}" || exit 1
ARCH="$GENCODE"
FAILED=0
build_and_run() {
  local name="$1" expect="$2"; shift 2
  "$NVCC" -O3 -std=c++14 $ARCH -DHC_HAVE_REF -I"$HERE" "$@" \
       -Xcompiler "-O3 -fno-strict-aliasing" \
       "$HERE/hintchain_kat_check.cu" "$OBJ/zzz_hintchain_ref.o" "$OBJ"/0*.o \
       -o "$WORK/m" 2>"$WORK/cc.log" || {
    echo "  $name  BUILD FAILED"; sed -n 1,4p "$WORK/cc.log"; FAILED=1; return; }
  if "$WORK/m" check "$WORK/m.kat" > "$WORK/out.log" 2>&1; then
    if [ "$expect" = equivalent ]; then
      echo "  $name  survived, AS EXPECTED (proven-equivalent mutant)"
    else
      echo "  $name  *** MUTANT PASSED ON THE GPU -- coverage gap ***"; FAILED=1
    fi
  else
    if grep -q 'FATAL parameter mismatch' "$WORK/out.log"; then
      echo "  $name  caught by the KAT header guard"
    else
      echo "  $name  caught on GPU: $(grep -m1 FAIL "$WORK/out.log" | sed 's/^ *//')"
    fi
    [ "$expect" = equivalent ] && { echo "      (expected survival)"; FAILED=1; }
  fi
}

echo "[gpu-mutation] baseline must PASS:"
"$NVCC" -O3 -std=c++14 $ARCH -DHC_HAVE_REF -I"$HERE" \
     -Xcompiler "-O3 -fno-strict-aliasing" "$HERE/hintchain_kat_check.cu" \
     "$OBJ/zzz_hintchain_ref.o" "$OBJ"/0*.o -o "$WORK/b" || exit 1
if "$WORK/b" check "$WORK/m.kat" >"$WORK/b.log" 2>&1; then
  echo "  baseline      PASS"
else
  echo "  baseline      *** FAIL ***"; grep FAIL "$WORK/b.log" | head -3; exit 1
fi

echo "[gpu-mutation] mutants:"
build_and_run "DQ2A_503     " catch -DHC_DQ2A=503
build_and_run "HALF_127     " catch -DHC_HALF_ALPHA_HINT=127
build_and_run "NO_FOLD      " catch -DHC_MUT_NO_FOLD
build_and_run "CRT_INVERTED " catch -DHC_MUT_CRT_INVERTED
build_and_run "LOGICAL_DIV2 " catch -DHC_MUT_LOGICAL_DIV2
build_and_run "FREEZE_EXTRAQ" catch -DHC_MUT_FREEZE_EXTRA_Q
build_and_run "CSUB_STRICT  " catch -DHC_MUT_CSUB_STRICT
build_and_run "ARITH_SHIFT  " equivalent -DHC_MUT_ARITH_SHIFT

rm -rf "$WORK"
echo
[ "$FAILED" = 0 ] && echo "=== GPU MUTATION VERDICT: every mutant caught ===" \
                  || echo "=== GPU MUTATION VERDICT: A MUTANT SURVIVED ==="
exit $FAILED
