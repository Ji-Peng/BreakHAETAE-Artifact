#!/usr/bin/env bash
# Build and run the reject/pack KAT: polyfix arithmetic, sqnorm2, reject1 and
# reject2, highbits/lowbits/compose, the rANS encoded sizes and the pack_sig
# gate. Needs an AVX2 host CPU and a GPU.
#
#   ./kat_rejpack_run.sh [n_encode] [n_norm] [n_decomp]
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_ref
hpa_require_avx2
hpa_march native
hpa_gencode

# The mutation harness points SRCDIR at a scratch copy of the sources so it can
# break them without touching the tree; the reference and the key are still
# read from their real locations.
SRCDIR="${HPA_KAT_SRCDIR:-$HPA_HERE}"
OBJ="$SRCDIR/bin/obj"
CC="${CC:-gcc}"
NENC="${1:-65536}"
NNORM="${2:-65536}"
NDEC="${3:-4096}"

mkdir -p "$OBJ"
hpa_key

# The generator links the pristine reference, so every expected value is a real
# return value of encode_h / encode_hb_z1 / pack_sig / polyfixveclk_sqnorm2 /
# poly_highbits / poly_lowbits / poly_compose rather than a re-derivation.
$CC -O2 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
    $REF_INC -I"$SRCDIR" \
    "$SRCDIR/kat_rejpack_gen.c" $REF_C $REF_S -lm -o "$OBJ/kat_rejpack_gen"

# The tables the checker uploads must be the ones the collector uses, so make
# sure they exist and are current before compiling against them.
$CC -O1 -std=gnu99 $REF_INC -o "$OBJ/gen_rans_tables" "$SRCDIR/hpa_gen_rans_tables.c"
"$OBJ/gen_rans_tables" > "$OBJ/tbl.new"
cmp -s "$OBJ/tbl.new" "$SRCDIR/hpa_rans_tables.h" || cp "$OBJ/tbl.new" "$SRCDIR/hpa_rans_tables.h"

$NVCC -O3 -std=c++14 $GENCODE -I"$SRCDIR" \
      "$SRCDIR/kat_rejpack_check.cu" -o "$OBJ/kat_rejpack_check"

echo "[kat] encode=$NENC norm=$NNORM decomp=$NDEC key=$KEY"
# This pipeline is the last command, so its status is the script's status --
# and under `set -eu` with no pipefail that status is the CHECKER's alone. The
# generator's was discarded.
#
# Truncation was not the exposure: kat_rejpack_check exits 3 on a short read,
# so a generator that died before or during the write already failed the run.
# What got through is a generator that writes a COMPLETE, well-formed stream
# and THEN exits non-zero -- a teardown failure, or a final self-check it
# reports only through its exit status. The checker read every byte, printed
# "0 mismatching -> PASS" and returned 0, and the script returned 0 with it.
#
# `set -o pipefail` is not the repair here either; see the note in
# run_acc_kat.sh about hpa_katwork's `df | awk` assignment. PIPESTATUS reads
# both statuses and leaves every other pipeline alone.
set +e
"$OBJ/kat_rejpack_gen" "$NENC" "$NNORM" "$NDEC" "$KEY" | "$OBJ/kat_rejpack_check"
ST=("${PIPESTATUS[@]}")       # must be the very next command
set -e
RC=0
if [ "${ST[0]}" -ne 0 ]; then
  echo "*** the KAT GENERATOR exited ${ST[0]} (the checker returned ${ST[1]});" >&2
  echo "*** the comparison it printed above covers only the bytes it did emit." >&2
  RC=1
fi
if [ "${ST[1]}" -ne 0 ]; then
  echo "*** the KAT CHECKER exited ${ST[1]}" >&2
  RC=1
fi
exit "$RC"
