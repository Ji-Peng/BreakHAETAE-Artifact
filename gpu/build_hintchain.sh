#!/usr/bin/env bash
# Build the HAETAE-260 mod-2q hint-chain KAT generator (CPU, AVX2), the host
# emulation checker, and the CUDA checker. The reference tree is compiled
# against, never modified.
#
#   ./build_hintchain.sh          # all three, if nvcc is present
#   ./build_hintchain.sh gen      # generator only (no CUDA needed)
#
# HPA_MARCH defaults to `portable` here rather than `native`: the generator's
# expected values come out of the AVX2 reference, and if the build host is not
# the run host a narrower -march does not fail, it quietly pins a different
# code path than the one under test.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_ref
hpa_march portable

OUT="$HPA_HERE/bin"
mkdir -p "$OUT"
CC="${CC:-gcc}"

# -march FIRST: it resets the ISA set, so a -mavx2 written before it can be
# switched back off by a later, narrower -march.
CFLAGS="-O3 -std=gnu99 -march=$MARCH -mavx2 -mbmi2 -mpopcnt -maes \
        -fomit-frame-pointer $REF_INC"

echo "[build] cc    : $($CC --version 2>/dev/null | head -1)"
echo "[build] arch  : -march=$MARCH"
echo "[build] ref   : $REF"

# ---- reference objects (built once, reused by all three binaries) ---------
# Numbered so the link order is stable and so the two later additions
# (zzz_hintchain_ref.o and the checker) can be globbed apart from them.
OBJDIR="$OUT/ref-obj-hintchain"
rm -rf "$OBJDIR"; mkdir -p "$OBJDIR"
i=0
for s in $REF_C $REF_S; do
  o="$OBJDIR/$(printf '%03d_%s.o' $i "$(basename "$s")")"
  $CC $CFLAGS -c "$s" -o "$o"
  i=$((i+1))
done
echo "[build] reference objects: $(ls "$OBJDIR" | wc -l)"

# ---- KAT generator -------------------------------------------------------
$CC $CFLAGS -I"$HPA_HERE" "$HPA_HERE/hintchain_kat_gen.c" "$OBJDIR"/*.o \
    -o "$OUT/hintchain_kat_gen"
echo "[build] $OUT/hintchain_kat_gen"

# ---- reference shim + host emulation checker -----------------------------
$CC $CFLAGS -I"$HPA_HERE" -c "$HPA_HERE/hintchain_ref.c" \
    -o "$OBJDIR/zzz_hintchain_ref.o"
$CC $CFLAGS -I"$HPA_HERE" "$HPA_HERE/hintchain_hostcheck.c" \
    "$OBJDIR/zzz_hintchain_ref.o" "$OBJDIR"/0*.o -o "$OUT/hintchain_hostcheck"
echo "[build] $OUT/hintchain_hostcheck"

# ---- CUDA checker --------------------------------------------------------
if [ "${1:-both}" = gen ]; then exit 0; fi
if ! hpa_nvcc; then
  echo "[build] nvcc not found -- CUDA checker NOT built (generator is ready)"
  exit 0
fi
hpa_gencode
echo "[build] nvcc  : $($NVCC --version | tail -2 | head -1)"
$NVCC -O3 -std=c++14 $GENCODE -DHC_HAVE_REF -I"$HPA_HERE" \
     -Xcompiler "-O3 -fno-strict-aliasing" \
     "$HPA_HERE/hintchain_kat_check.cu" \
     "$OBJDIR/zzz_hintchain_ref.o" \
     "$OBJDIR"/0*.o \
     -o "$OUT/hintchain_kat_check"
echo "[build] $OUT/hintchain_kat_check"
