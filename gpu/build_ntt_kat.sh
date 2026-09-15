#!/usr/bin/env bash
# Build the HAETAE-260 NTT KAT generator (CPU, links the pristine reference)
# and the CUDA checker. Artifacts land in gpu/bin/.
#
#   HPA_MARCH=native|portable   The KAT GENERATOR runs ntt_avx and therefore
#                               needs real AVX2, both to build and to run.
#   NVCC_ARCH="sm_80 sm_89"     gencode list for the checker.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_ref
hpa_march native

OUT="$HPA_HERE/bin"
mkdir -p "$OUT"
CC="${CC:-gcc}"

echo "[build] generator: -march=$MARCH"
$CC -O3 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
    -fomit-frame-pointer $REF_INC -I"$HPA_HERE" \
    $REF_C $REF_S "$HPA_HERE/kat_ntt_gen.c" -lm -o "$OUT/kat_ntt_gen"

echo "[build] consts generator"
$CC -O2 -std=gnu99 $REF_INC "$HPA_HERE/hpa_gen_ntt_consts.c" "$REF/consts.c" \
    -o "$OUT/gen_ntt_consts"

# The generated header must still match the reference blob. Regenerate into a
# temp file and diff rather than overwrite: a silent overwrite would hide a
# reference change instead of reporting it.
"$OUT/gen_ntt_consts" > "$OUT/hpa_ntt_consts.h.new"
if ! diff -q "$HPA_HERE/hpa_ntt_consts.h" "$OUT/hpa_ntt_consts.h.new" >/dev/null; then
  echo "[build] FATAL hpa_ntt_consts.h is stale w.r.t. $REF/consts.c" >&2
  echo "[build]       regenerate with: $OUT/gen_ntt_consts > $HPA_HERE/hpa_ntt_consts.h" >&2
  exit 1
fi
rm -f "$OUT/hpa_ntt_consts.h.new"
echo "[build] hpa_ntt_consts.h is current"

if hpa_nvcc; then
  hpa_gencode
  echo "[build] checker: nvcc$GENCODE"
  # -O3 on the host side, default device opts; no fast-math anywhere (this is
  # integer code, but keep the flag surface minimal so nothing can reassociate).
  $NVCC -O3 -std=c++14 -Xptxas -v $GENCODE -I"$HPA_HERE" \
        "$HPA_HERE/kat_ntt_check.cu" -o "$OUT/kat_ntt_check"
else
  echo "[build] nvcc not found: skipping the CUDA checker" >&2
fi
echo "[build] done -> $OUT"
