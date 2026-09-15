#!/usr/bin/env bash
# Build the instrumented collector against the pristine reference tree.
#
#   HPA_MODE=2|3|5   parameter set: 2 = HAETAE-120, 3 = HAETAE-180,
#                    5 = HAETAE-260.  Default 5.
#   HAETAE_REF=DIR   reference tree (default <artifact>/third_party/haetae-ref);
#                    run scripts/fetch_reference.sh first.
#   HPA_MARCH        native (default) | portable | an explicit -march value.
#                    "portable" targets the AVX2 baseline x86-64-v3, which is
#                    what you want when the build host is not the run host.
#   CC               compiler, default gcc.
#
# AVX2 is the default and the portable "clean" tree is the fallback.  Both
# produce identical statistics -- that is what makes results from machines of
# different vintage summable -- but the portable build is roughly a third of the
# throughput, so falling back silently would be a large unintended loss.  Set
# HPA_REQUIRE_AVX2=1 to turn the fallback into a refusal.
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
ART="$(cd "$HERE/.." && pwd)"
REF="${HAETAE_REF:-$ART/third_party/haetae-ref}"
MODE="${HPA_MODE:-5}"
CC="${CC:-gcc}"
OUT="$HERE/bin/collector"

case "$MODE" in
  2) SET=HAETAE2; NK="N=256 K=2 L=4 M=3 d=1"; WANT=7172  ;;
  3) SET=HAETAE3; NK="N=256 K=3 L=6 M=5 d=1"; WANT=10244 ;;
  5) SET=HAETAE5; NK="N=256 K=4 L=7 M=6 d=0"; WANT=12292 ;;
  *) echo "[build] FATAL HPA_MODE must be 2, 3 or 5 (got '$MODE')" >&2; exit 1 ;;
esac

if [ ! -d "$REF/$SET/avx2" ]; then
  echo "[build] FATAL reference tree not found at $REF/$SET/avx2" >&2
  echo "[build]       run: bash scripts/fetch_reference.sh" >&2
  exit 1
fi

mkdir -p "$HERE/bin"

# -march is placed BEFORE -mavx2 deliberately: it resets the ISA set, so a
# narrow -march appearing after -mavx2 silently switches AVX2 back off.
MARCH="${HPA_MARCH:-native}"
if [ "$MARCH" = portable ]; then
  T="$(mktemp -d)"
  if echo 'int main(){return 0;}' > "$T/a.c" && $CC -march=x86-64-v3 "$T/a.c" -o "$T/a" 2>/dev/null; then
    MARCH=x86-64-v3
  else
    MARCH=haswell        # same ISA level, understood by older compilers
  fi
  rm -rf "$T"
fi

# -std=gnu99 is required, not cosmetic: older system compilers default to gnu89
# and reject C99 declarations inside for-loops, so both builds fail outright.
STD="-std=gnu99"

build_avx2() {
  cd "$REF/$SET/avx2" || return 1
  local SRCS="consts.c decompose.c encoding.c fft.c fixpoint.c packing.c poly.c polyfix.c polymat.c polyvec.c reduce.c sampler.c samplerx4.c sign.c symmetric-shake.c keccakx4_vec.c"
  local ASMS="f1600x4.S invntt.S ntt.S pointwise.S shuffle.S $REF/common/Keccak_avx2/KeccakP-1600-AVX2.s"
  local CMN="$REF/common/randombytes.c $REF/common/cpucycles.c $REF/common/aes256ctr.c $REF/common/Keccak_avx2/fips202.c $REF/common/keccak4x/KeccakP-1600-times4-SIMD256.c $REF/common/keccak4x/fips202x4.c"
  $CC -O3 $STD -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes -fomit-frame-pointer \
      -I. -I"$REF/common" \
      $SRCS $ASMS $CMN "$HERE/src/collector.c" -o "$OUT" 2>"$HERE/build_avx2.log"
}

build_clean() {
  cd "$REF/$SET/clean" || return 1
  local SRCS="decompose.c encoding.c fft.c fixpoint.c ntt.c packing.c poly.c polyfix.c polymat.c polyvec.c reduce.c sampler.c sign.c symmetric-shake.c"
  $CC -O3 $STD -march="$MARCH" -fomit-frame-pointer -I. -I"$REF/common" \
      $SRCS "$REF/common/randombytes.c" "$REF/common/fips202.c" \
      "$HERE/src/collector.c" -o "$OUT" 2>"$HERE/build_clean.log"
}

echo "[build] parameter set : $SET (HPA_MODE=$MODE, $NK)"
echo "[build] reference     : $REF"
echo "[build] compiler      : $($CC --version 2>/dev/null | head -1)"
echo "[build] arch          : -march=$MARCH"
rm -f "$OUT"

# HPA_FORCE_PORTABLE=1 skips the AVX2 build even where it would succeed.  This
# exists so the claim that the two implementations agree can be CHECKED rather
# than trusted: build both, run them over the same band, compare the streams.
# The self-test does exactly that.
if [ "${HPA_FORCE_PORTABLE:-0}" = 1 ]; then
  if build_clean; then
    echo "[build] portable build (forced by HPA_FORCE_PORTABLE=1)"
    echo clean > "$HERE/bin/.flavour"
  else
    echo "[build] FATAL forced portable build failed; see build_clean.log" >&2
    exit 1
  fi
elif build_avx2; then
  echo "[build] AVX2 build ok"
  echo avx2 > "$HERE/bin/.flavour"
elif build_clean; then
  echo "[build] WARNING portable build in use: about a third of the AVX2"
  echo "[build]         throughput.  Statistics are identical, so collected"
  echo "[build]         data is fine, but this is usually unintended."
  sed -n '1,4p' "$HERE/build_avx2.log" 2>/dev/null | sed 's/^/[build]     /'
  echo clean > "$HERE/bin/.flavour"
  if [ "${HPA_REQUIRE_AVX2:-0}" = 1 ]; then
    echo "[build] FATAL HPA_REQUIRE_AVX2=1 and the AVX2 build failed." >&2
    rm -f "$OUT"; exit 1
  fi
else
  echo "[build] FATAL both builds failed; see build_avx2.log and build_clean.log" >&2
  exit 1
fi

# Do not trust -D: MEASURE the record geometry.  Building the wrong parameter
# set is otherwise silent, because a mis-parsed stream still yields plausible
# numbers -- the record is 7172 bytes at HAETAE-120 and 12292 at HAETAE-260.
KEY="$(mktemp -u)"; PROBE="$(mktemp)"
if ( ulimit -c 0 2>/dev/null; "$OUT" keygen "$KEY" >/dev/null 2>&1 && \
     "$OUT" run 1 0 "$KEY" "$PROBE" >/dev/null 2>&1 ); then
  GOT=$(stat -c %s "$PROBE" 2>/dev/null || echo 0)
  if [ "$GOT" != "$WANT" ]; then
    echo "[build] FATAL record is $GOT bytes, expected $WANT for $SET." >&2
    rm -f "$OUT" "$KEY" "$KEY.meta" "$PROBE"; exit 1
  fi
  echo "[build] record geometry verified: $GOT bytes/signature"
else
  # Distinguish "ran, wrong size" (fatal) from "could not run here" (expected
  # when cross-building for a different microarchitecture).
  echo "[build] NOTE binary is not executable on this host, so the record"
  echo "[build]      geometry was not checked here.  Expected when cross-"
  echo "[build]      building; the self-test checks it on the run host."
fi
rm -f "$KEY" "$KEY.meta" "$PROBE"
echo "[build] -> $OUT"
