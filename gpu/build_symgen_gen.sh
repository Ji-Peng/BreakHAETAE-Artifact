#!/usr/bin/env bash
# Build the CPU-side KAT generator for the HAETAE-260 symmetric components
# (Keccak sponge, seed schedule, packers, challenge sampling, streamed ExpandA).
#
# It is compiled AGAINST the pristine reference and links the reference objects
# directly, so every expected byte it emits is a real return value of the
# reference implementation rather than a re-derivation. The reference tree is
# never modified.
#
# -march FIRST, then -mavx2: putting -march after -mavx2 lets a narrow -march
# switch AVX2 back off again. The resulting binary does not fail, it just
# generates vectors for a code path nobody runs.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_ref
hpa_march native

OUT="$HPA_HERE/bin"
mkdir -p "$OUT"
CC="${CC:-gcc}"

$CC -O2 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
    -fomit-frame-pointer $REF_INC -I"$HPA_HERE" \
    $REF_C $REF_S "$HPA_HERE/kat_symgen_gen.c" -o "$OUT/kat_symgen_gen"
echo "[build] $OUT/kat_symgen_gen  (-march=$MARCH)"
