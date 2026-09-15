#!/usr/bin/env bash
# Verify GPU-produced signatures with the REFERENCE implementation's verifier.
#
#   ./run_sig_verify.sh [nsigs] [offset] [workdir]        (default 4 signatures)
#   make gpu-sigverify
#
# WHAT THIS ADDS THAT NOTHING ELSE HERE HAD
# run_e2e_kat.sh proves the GPU's record stream is byte-identical to our CPU
# collector's, and the component KATs pin each stage against return values of
# the reference's own C functions. Both are agreement checks. Neither answers
# the question a reader actually asks first -- are these VALID HAETAE
# signatures? -- because two implementations that share a mistake agree
# perfectly, and because `crypto_sign_verify` was called nowhere in this
# artifact until this script existed.
#
# So: the GPU signs a few messages in `sig` mode, which dumps the four
# arguments its accepted attempt hands to pack_sig (c, LowBits(z1),
# HighBits(z1), h) from the same code path that writes the records.
# hpa_sig_verify then packs them with the reference's own pack_sig and checks
# them with the reference's own crypto_sign_verify, given only the public key.
#
# SCOPE. The signature CONTENT is GPU-produced; the entropy-coded CONTAINER is
# built on the host by upstream code, because the device computes only the
# encoded size (it needs that for the accept/reject decision, see
# hpa_rejpack.cuh) and never serialises the bytes. The claim this supports is
# "the signatures the kernel computes verify under the public key". It is not
# "the kernel emits signature bytes". hpa_sig_verify.c says the same thing at
# more length; do not shorten either of them into the second claim.
#
# Six negative controls run inside hpa_sig_verify and must all be rejected --
# two of them damage the GPU's own output rather than the container, which are
# the ones that show this would catch a kernel that computed h or HighBits(z1)
# wrongly.
#
# EXIT CODES
#   0  every GPU signature verified and every negative control was rejected
#   1  a signature did not verify, or a control was accepted
#   2  could not run here (no GPU, no nvcc-built collector, no reference tree,
#      no AVX2, no compiler). NOT a pass -- see run_mutation_suite.sh for the
#      same convention and the same reason.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"

NSIG="${1:-4}"
# The allocator-shaped band group 1 / worker 0 / slot 0, the same one
# run_acc_kat.sh uses -- a base with high bits set, so a message number
# truncated to 32 bits would not survive it.
OFF="${2:-10000000000000000}"
GPU="$HPA_HERE/bin/hpa_gpu_collector"
CC="${CC:-gcc}"

if [ ! -x "$GPU" ]; then
  echo "CANNOT RUN: no GPU collector at $GPU" >&2
  echo "            build it first:  bash gpu/build_gpu_collector.sh" >&2
  exit 2
fi
hpa_ref || exit 2
hpa_require_avx2 || exit 2
hpa_march native
hpa_key || exit 2

# Small: a dump is 19456 bytes per signature plus a 32-byte header, so the
# default is under 100 kB. It still goes through hpa_katwork so that `make
# clean` can reach it and so that two concurrent runs serialise rather than
# overwrite each other's dump.
hpa_katwork sigverify 8 "${3:-}"

BIN="$HPA_HERE/bin/hpa_sig_verify"
echo "[sigverify] building the checker against $REF"
# The whole reference tree, exactly as build_ntt_kat.sh links it: pack_sig and
# crypto_sign_verify are the point, and they pull in the rest. Nothing here is
# patched and nothing of ours is linked in except this one file.
$CC -O2 -std=gnu99 -march="$MARCH" -mavx2 -mbmi2 -mpopcnt -maes \
    -fomit-frame-pointer $REF_INC -I"$HPA_HERE" \
    $REF_C $REF_S "$HPA_HERE/hpa_sig_verify.c" -lm -o "$BIN"

echo "[sigverify] signing $NSIG message(s) on the GPU at offset $OFF"
# Keep the exit status and the log apart, and do NOT write this as
#     "$GPU" sig ... 2>&1 | tail -2
# because under `set -eu` without pipefail that tests `tail`, which always
# succeeds -- so a GPU that could not run would sail past this check and the
# diagnosis would land on the checker. That exact shape was a live defect in
# run_acc_kat.sh (a row that printed OK on the same line as the word FAIL), so
# it does not get reintroduced here. The output is still shown: if the GPU
# cannot run, its own message is the diagnosis.
RCSIG=0
"$GPU" sig "$NSIG" "$OFF" "$KEY" "$WD/gpu.sigs" > "$WD/gpu.log" 2>&1 || RCSIG=$?
tail -2 "$WD/gpu.log"
if [ "$RCSIG" -ne 0 ]; then
  echo "CANNOT RUN: the GPU collector failed to sign here (exit $RCSIG)" >&2
  exit 2
fi
if [ ! -s "$WD/gpu.sigs" ]; then
  echo "CANNOT RUN: the GPU produced no dump at $WD/gpu.sigs" >&2
  exit 2
fi

echo
RC=0
"$BIN" "$WD/gpu.sigs" "$KEY" || RC=$?
exit "$RC"
