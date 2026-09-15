#!/usr/bin/env bash
# Build bin/hpa_gpu_collector.
#
# Two compilers, on purpose:
#   gcc  compiles the pristine reference implementation plus the small
#        hpa_gpu_keyexpand shim. This is the only place the reference is
#        touched, it runs once per process, and nvcc never has to parse
#        <immintrin.h> or the __m256i unions that polyvecl/polyveck are
#        declared as.
#   nvcc compiles the device transcription and the driver.
#
# The reference tree is NOT vendored here; scripts/fetch_reference.sh clones it
# at a pinned commit. Point HAETAE_REF elsewhere if you already have it.
#
# Two build-host traps this script defends against, because both fail silently:
#
#   -march=native on a build host that is not the run host. If the build host
#   lacks AVX2 the reference silently drops to a slower (or illegal) code path.
#   Use HPA_MARCH=portable to target the x86-64-v3 baseline instead. Note that
#   -march comes FIRST on every command line: it resets the ISA set, so a
#   -mavx2 written before it can be switched back off again.
#
#   a cubin built for the wrong GPU. -arch=sm_80 alone fails at launch on a
#   newer card with "no kernel image is available". The default therefore
#   fat-binaries real cubins (not just PTX) for several architectures, so a
#   first launch neither JITs nor fails. NVCC_ARCH overrides the list.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
ART="$(cd "$HERE/.." && pwd)"
REF_ROOT="${HAETAE_REF:-$ART/third_party/haetae-ref}"
REF="$REF_ROOT/HAETAE5/avx2"   # HAETAE-260; see the #error in hpa_gpu_keyexpand.c
OUT="$HERE/bin/hpa_gpu_collector"
OBJ="$HERE/bin/obj"
CC="${CC:-gcc}"
NVCC="${NVCC:-nvcc}"

if [ ! -f "$REF/params.h" ]; then
  echo "[gpu-build] FATAL no reference tree at $REF" >&2
  echo "[gpu-build]       run scripts/fetch_reference.sh, or set HAETAE_REF" >&2
  exit 1
fi

mkdir -p "$HERE/bin" "$OBJ"

MARCH="${HPA_MARCH:-native}"
if [ "$MARCH" = portable ]; then
  T="$(mktemp -d)"
  if echo 'int main(){return 0;}' > "$T/a.c" && $CC -march=x86-64-v3 "$T/a.c" -o "$T/a" 2>/dev/null; then
    MARCH=x86-64-v3
  else
    MARCH=haswell
  fi
  rm -rf "$T"
fi

# Probe each gencode instead of assuming it: nvcc drops old architectures
# between major releases, and one rejected -gencode fails the whole build.
probe_gencode() {
  T="$(mktemp -d)"
  echo 'int main(){return 0;}' > "$T/p.cu"
  GENCODE=""
  DROPPED=""
  for a in $1; do
    n="${a#sm_}"
    if $NVCC -gencode "arch=compute_${n},code=sm_${n}" "$T/p.cu" -o "$T/p" >/dev/null 2>&1; then
      GENCODE="$GENCODE -gencode arch=compute_${n},code=sm_${n}"
    else
      DROPPED="$DROPPED sm_${n}"
    fi
  done
  rm -rf "$T"
  if [ -n "$DROPPED" ]; then
    echo "[gpu-build] NOTE this nvcc rejects:$DROPPED (dropped)" >&2
  fi
  if [ -z "$GENCODE" ]; then
    echo "[gpu-build] FATAL nvcc accepted none of: $1" >&2
    exit 1
  fi
}
probe_gencode "${NVCC_ARCH:-sm_80 sm_86 sm_89 sm_90}"

echo "[gpu-build] cc    : $($CC --version | head -1)"
echo "[gpu-build] nvcc  : $($NVCC --version | tail -2 | head -1)"
echo "[gpu-build] ref   : $REF"
echo "[gpu-build] arch  : -march=$MARCH ;$GENCODE"

# ---- 1. the rANS symbol tables, checked against the reference every time ----
# They are static inside encoding.c, so the generator #includes the .c file.
# Regenerate into a temp file and COMPARE; a difference is fatal.
#
# This used to `cp` the regenerated header over the tracked one and carry on
# with a note. Functionally that was safe -- the binary always got tables
# derived from the reference -- but it silently HEALED the one condition worth
# reporting. gpu/hpa_rans_tables.h is a tracked file that reproduces upstream
# numeric tables; if it no longer matches what the pinned reference produces,
# then either the pin moved or the committed table was edited, and both are
# findings, not chores. Repairing them in place meant a tampered committed
# table left no trace anywhere: the build printed one line, produced a correct
# binary, and the next `git status` was the only witness -- in a tree where
# gpu/bin is ignored and nobody looks.
#
# build_ntt_kat.sh has always treated the same condition on hpa_ntt_consts.h as
# fatal, with the reason spelled out there in one line: "a silent overwrite
# would hide a reference change instead of reporting it". Two generated headers
# in the same directory, one guarded and one self-repairing, is not a policy.
# This is now the same policy, in the same words.
#
# The binary also re-checks the three scalars it can see (HAETAE_CRYPTO_BYTES,
# BASE_ENC_H, BASE_ENC_HB_Z1) at startup; that check is narrower than this one
# and does not replace it.
$CC -O1 -std=gnu99 -I"$REF" -I"$REF_ROOT/common" \
    -o "$OBJ/gen_rans_tables" "$HERE/hpa_gen_rans_tables.c"
"$OBJ/gen_rans_tables" > "$OBJ/hpa_rans_tables.h.new"
if ! cmp -s "$OBJ/hpa_rans_tables.h.new" "$HERE/hpa_rans_tables.h"; then
  echo "[gpu-build] FATAL hpa_rans_tables.h is stale w.r.t. $REF/encoding.c" >&2
  echo "[gpu-build]       regenerate with: $OBJ/gen_rans_tables > $HERE/hpa_rans_tables.h" >&2
  echo "[gpu-build]       and find out WHY it drifted before committing that:" >&2
  echo "[gpu-build]       the reference is pinned, so it should not have." >&2
  exit 1
fi
echo "[gpu-build] hpa_rans_tables.h is current"

# ---- 2. the reference + the key-expansion shim, with gcc ----
# Upstream ships the AVX2 Keccak permutation as a lowercase .s (no
# preprocessing), and each parameter set is its own directory whose config.h
# hard-sets HAETAE_MODE -- so nothing here passes -DHAETAE_MODE, and picking a
# parameter set means picking a directory.
REF_SRCS="consts.c decompose.c encoding.c fft.c fixpoint.c packing.c poly.c polyfix.c polymat.c polyvec.c reduce.c sampler.c samplerx4.c sign.c symmetric-shake.c keccakx4_vec.c"
REF_ASMS="f1600x4.S invntt.S ntt.S pointwise.S shuffle.S"
COMMON_SRCS="randombytes.c cpucycles.c aes256ctr.c Keccak_avx2/fips202.c keccak4x/KeccakP-1600-times4-SIMD256.c keccak4x/fips202x4.c"
COMMON_ASMS="Keccak_avx2/KeccakP-1600-AVX2.s"

rm -f "$OBJ"/ref_*.o
for f in $REF_SRCS $REF_ASMS; do
  o="$OBJ/ref_$(echo "$f" | tr '/' '_' | sed 's/\.[cS]$/.o/')"
  ( cd "$REF" && $CC -O3 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
      -fomit-frame-pointer -I. -I"$REF_ROOT/common" -c "$f" -o "$o" )
done
for f in $COMMON_SRCS $COMMON_ASMS; do
  o="$OBJ/ref_common_$(echo "$f" | tr '/' '_' | sed 's/\.[cSs]$/.o/')"
  ( cd "$REF_ROOT/common" && $CC -O3 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
      -fomit-frame-pointer -I. -I"$REF" -c "$f" -o "$o" )
done
$CC -O2 -std=gnu99 -march="$MARCH" -mavx2 -I"$REF" -I"$REF_ROOT/common" \
    -c "$HERE/hpa_gpu_keyexpand.c" -o "$OBJ/keyexpand.o"

# ---- 3. the device code + driver, with nvcc ----
$NVCC -O3 -std=c++14 $GENCODE -lineinfo -I"$HERE" \
      -c "$HERE/hpa_gpu_collector.cu" -o "$OBJ/gpu_collector.o"

$NVCC $GENCODE -o "$OUT" "$OBJ/gpu_collector.o" "$OBJ/keyexpand.o" "$OBJ"/ref_*.o -lcufft

echo "[gpu-build] built $OUT"

# ---- 4. record geometry, MEASURED, not trusted from the build flags ----
# A HAETAE-120 binary emits 7172-byte records where HAETAE-260 emits 12292, and
# a mis-parsed stream still produces plausible numbers downstream. So sign one
# message and count the bytes.
#
# THREE OUTCOMES, THREE DIFFERENT THINGS TO SAY. This probe cannot always run:
# a cross-build, or a build host with no usable GPU, is a legitimate way to
# produce this binary, and requiring a GPU to compile would be worse than the
# problem. So it has to be able to answer "I could not look" -- and that answer
# must not be spelled the same way as "I looked and it is right". It used to
# leave both spelled the same way where it counts: a NOTE some thousands of
# lines up a build log, exit 0 either way, and no durable record, so a binary
# whose geometry was never checked was indistinguishable afterwards from one
# that had been. That is this project's oldest failure shape -- "could not
# read it" and "it is empty" rendered as one sentence -- sitting in the last
# step of the build.
#
#   verified    ran, and the record is exactly WANT bytes.
#   MISMATCH    ran, and it is not: fatal, the wrong parameter set, and the
#               binary is deleted rather than left to be picked up later.
#   UNVERIFIED  could not run here. Exit 0 -- a GPU is not a build dependency
#               -- but say so as the LAST word of the build, in the same shape
#               as the verified line so the two cannot be skimmed as one, and
#               leave a stamp beside the binary so that later readers, and any
#               script that wants to, can tell which of the two they have.
#
# HPA_REQUIRE_GEOMETRY=1 turns UNVERIFIED into a failure, for the one place it
# should be one: a build on the machine that is about to run the KATs.
WANT=$(( (7 + 4 + 1) * 256 * 4 + 4 ))
STAMP="$HERE/bin/hpa_gpu_collector.geometry"
rm -f "$STAMP"
# Do NOT gate this on nvidia-smi.  That tool is packaged separately from the
# driver and is absent on perfectly good setups -- notably WSL2, where CUDA
# reaches the GPU through /dev/dxg and nvidia-smi may not be installed at all.
# Gating on it there reports "no GPU" on a machine that runs the binary fine.
# The authoritative test is simply to run the binary and read its exit status,
# which is what the CPU build does too.
W="$(mktemp -d)"
GEOM=unverified
GEOM_WHY=""
GOT=""
RC=0
( ulimit -c 0 2>/dev/null; exec "$OUT" keygen "$W/probe.key" ) >/dev/null 2>&1 || RC=$?
if [ "$RC" -ne 0 ]; then
  GEOM_WHY="keygen did not run here (exit $RC)"
else
  RC=0
  ( ulimit -c 0 2>/dev/null; exec "$OUT" run 1 0 "$W/probe.key" "$W/probe.bin" ) >/dev/null 2>&1 || RC=$?
  if [ "$RC" -ne 0 ]; then
    GEOM_WHY="signing did not run here (exit $RC)"
  else
    GOT=$(stat -c %s "$W/probe.bin" 2>/dev/null || echo 0)
    if [ "$GOT" != "$WANT" ]; then
      echo "[gpu-build] FATAL record is $GOT bytes, expected $WANT: this binary" >&2
      echo "[gpu-build]       ran but is NOT HAETAE-260." >&2
      rm -rf "$OUT" "$W"
      exit 1
    fi
    GEOM=verified
  fi
fi
rm -rf "$W"

if [ "$GEOM" = verified ]; then
  printf 'verified %s bytes/signature (HAETAE-260) %s\n' \
    "$GOT" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STAMP"
  echo "[gpu-build] GEOMETRY VERIFIED: signed one message here and the record"
  echo "[gpu-build]                    is $GOT bytes -- HAETAE-260, as built."
else
  printf 'UNVERIFIED %s\n' "$GEOM_WHY" > "$STAMP"
  echo "[gpu-build] GEOMETRY NOT VERIFIED: $GEOM_WHY." >&2
  echo "[gpu-build]                    This is a cross-build, or a host with no" >&2
  echo "[gpu-build]                    usable GPU. The binary was NOT run, so" >&2
  echo "[gpu-build]                    nothing here has confirmed it emits" >&2
  echo "[gpu-build]                    HAETAE-260 records ($WANT bytes) rather" >&2
  echo "[gpu-build]                    than some other parameter set's, which" >&2
  echo "[gpu-build]                    downstream would read as plausible" >&2
  echo "[gpu-build]                    numbers rather than as an error." >&2
  echo "[gpu-build]                    Recorded in $STAMP." >&2
  echo "[gpu-build]                    Run the KATs on a GPU host before" >&2
  echo "[gpu-build]                    trusting this binary; or build there with" >&2
  echo "[gpu-build]                    HPA_REQUIRE_GEOMETRY=1 to make this an" >&2
  echo "[gpu-build]                    error instead of a warning." >&2
  if [ "${HPA_REQUIRE_GEOMETRY:-0}" = 1 ]; then
    echo "[gpu-build] FATAL HPA_REQUIRE_GEOMETRY=1 and the geometry is unverified." >&2
    exit 1
  fi
fi
