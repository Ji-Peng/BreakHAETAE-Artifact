#!/usr/bin/env bash
# Build the reference KAT generator for the hyperball sampler + the CUDA
# checker, and run both. Needs an AVX2 host CPU (the generator IS the AVX2
# reference) and, for the GPU half, a GPU.
#
# The hyperball sampler is where most of the signing time goes and where a
# subtle port defect is easiest to miss, so the vectors here are deliberately
# numerous and include seeds chosen to force the rare paths.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_ref
hpa_require_avx2
hpa_march native

OUT="$HPA_HERE/kat/out"
mkdir -p "$OUT"
CC="${CC:-gcc}"
hpa_nvcc || { echo "FATAL no nvcc found; set NVCC" >&2; exit 2; }
hpa_gencode

# Only the subset the sampler actually reaches, so a link error here means a
# real dependency appeared rather than a list going stale.
HB_C="$REF/samplerx4.c $REF/fixpoint.c $REF/polyfix.c $REF/symmetric-shake.c \
$REF/keccakx4_vec.c $REF/consts.c $REF/reduce.c $REF/decompose.c $REF/poly.c \
$REF/polyvec.c $REF/fft.c \
$REF_ROOT/common/keccak4x/KeccakP-1600-times4-SIMD256.c \
$REF_ROOT/common/keccak4x/fips202x4.c \
$REF_ROOT/common/Keccak_avx2/fips202.c"
HB_S="$REF/ntt.S $REF/invntt.S $REF/pointwise.S $REF/shuffle.S $REF/f1600x4.S \
$REF_ROOT/common/Keccak_avx2/KeccakP-1600-AVX2.s"

echo "[1/4] reference KAT generator (AVX2)"
$CC -O2 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
    $REF_INC -I"$HPA_HERE" "$HPA_HERE/hb_kat_gen.c" $HB_C $HB_S -lm \
    -o "$OUT/katgen"

echo "[2/4] refill-forcing seeds"
$CC -O3 -std=gnu99 -march="$MARCH" -I"$HPA_HERE" "$HPA_HERE/hb_find_refill.c" \
    -o "$OUT/find_refill"
if [ ! -s "$OUT/refill_seeds.txt" ]; then
  cp "$HPA_HERE/hb_refill_seeds.txt" "$OUT/refill_seeds.txt"
fi

echo "[3/4] generate vectors"
( cd "$OUT" && ./katgen "${NCAND:-1048576}" "${N4X:-512}" "${NHB:-4096}" "${NRND:-1024}" )

echo "[4/4] host model + CUDA checker"
# The same source compiled two ways: as C on the host it is an independent
# model of the sampler, as CUDA it is the code that ships. Both are compared
# against the reference vectors, so "the model and the kernel agree with each
# other but not with the reference" cannot pass unnoticed.
$CC -O2 -std=gnu99 -x c "$HPA_HERE/kat_hyperball.cu" -I"$HPA_HERE" -o "$OUT/model_check"
$NVCC -O3 $GENCODE -x cu "$HPA_HERE/kat_hyperball.cu" -I"$HPA_HERE" -o "$OUT/gpu_check"
$NVCC -O3 $GENCODE -x cu "$HPA_HERE/bench_hyperball.cu" -I"$HPA_HERE" -o "$OUT/gpu_bench" 2>/dev/null || true

echo "=== HOST MODEL ==="
( cd "$OUT" && ./model_check . )
echo "=== GPU ==="
( cd "$OUT" && ./gpu_check . )
if [ -x "$OUT/gpu_bench" ]; then echo "=== THROUGHPUT ==="; ( cd "$OUT" && ./gpu_bench ); fi
