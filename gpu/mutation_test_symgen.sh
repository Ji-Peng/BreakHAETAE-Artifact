#!/usr/bin/env bash
# Prove the KAT is not vacuous.
#
# A KAT that passes tells you nothing until you have shown it can fail. This
# project has already shipped one CUDA kernel that passed a 4096-item KAT and
# was still 2.3% wrong, so "all green on the first run" is treated here as a
# reason for suspicion, not confidence.
#
# Each mutation below injects ONE realistic defect into the CUDA sources -- the
# kind a careless port actually produces, not a random byte flip -- rebuilds,
# reruns the checker, and REQUIRES it to fail. If any mutation survives, the
# corresponding test is blind and this script exits nonzero.
#
# Usage:  mutation_test_symgen.sh <katdir>
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
KAT="${1:?usage: mutation_test_symgen.sh <katdir>}"
NVCC="${NVCC:-}"
if [ -z "$NVCC" ]; then
  if command -v nvcc >/dev/null 2>&1; then NVCC=nvcc
  else
    for c in /usr/local/cuda/bin/nvcc /usr/local/cuda-12.9/bin/nvcc \
             /usr/local/cuda-12/bin/nvcc /usr/bin/nvcc; do
      [ -x "$c" ] && NVCC="$c" && break
    done
  fi
fi
[ -z "$NVCC" ] && { echo "FATAL no nvcc found; set NVCC" >&2; exit 1; }
ARCH="-arch=${NVCC_ARCH:-sm_89}"
ARCH="${ARCH%% *}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cp "$HERE"/hpa_keccak.cuh "$HERE"/hpa_symgen.cuh "$HERE"/kat_symgen_check.cu "$TMP/"

fails=0
# DENOMINATOR GUARD, added 2026-09-01 (tenth audit).  Until now this script
# counted only FAILURES: if run_mutation stopped being reached -- an early
# return, an edit that dropped a block, a copy of this file with lines lost --
# then fails stayed 0 and the script printed PASS while testing nothing.  That
# is the shape this project keeps getting caught by: a check able to report
# success and nothing else.  Its two siblings, mutation_test_ntt.sh and
# mutation_test_rejpack.sh, already reconcile a tallied count against a
# DECLARED one; this one was missed, and run_mutation_suite.sh asserts the
# number 14 as a label rather than checking it.  ndeclared is read back out of
# this file so the declaration cannot drift from the mutants themselves.
#
# WHAT THIS GUARD DOES NOT CATCH, stated because a guard believed to cover
# more than it does is the same disease it was added to treat.  ndeclared is
# derived from THIS file, so DELETING a run_mutation invocation lowers nran
# and ndeclared in lockstep and the guard stays silent.  It catches a run that
# stopped early -- a return, a conditional, a truncated copy -- not a mutant
# someone removed at the source.  mutation_test_ntt.sh has the same blind
# spot.  The independent declaration is run_mutation_suite.sh's label, which
# names the number 14 in prose; if that count and this file ever disagree,
# the label is the one that was written by a human and this file is the one
# that changed.  Both outcomes of this guard were demonstrated when it was
# added: a full run exits 0, a run truncated after ten mutants exits 2.
nran=0
ndeclared=$(grep -c '^run_mutation ' "$0")
if [ "${ndeclared:-0}" -lt 1 ]; then
  echo "FATAL could not read the mutant list back out of $0, so there is no" >&2
  echo "      declared count to reconcile against and a PASS below would mean" >&2
  echo "      nothing. Do not trust any verdict from this run." >&2
  exit 2
fi
run_mutation() {  # name file sedexpr expect_tags
  local name="$1" file="$2" expr="$3" tags="$4"
  nran=$((nran+1))
  cp "$HERE/$file" "$TMP/$file"
  if ! sed -i "$expr" "$TMP/$file"; then
    echo "  [$name] SED FAILED"; fails=$((fails+1)); return
  fi
  if cmp -s "$HERE/$file" "$TMP/$file"; then
    echo "  [$name] MUTATION DID NOT APPLY (pattern not found) -- test is broken"
    fails=$((fails+1)); cp "$HERE/$file" "$TMP/$file"; return
  fi
  if ! $NVCC -O1 -std=c++14 $ARCH -I"$TMP" "$TMP/kat_symgen_check.cu" \
       -o "$TMP/chk" 2>"$TMP/build.log"; then
    echo "  [$name] BUILD FAILED (mutation was not compilable):"
    sed -n '1,4p' "$TMP/build.log" | sed 's/^/      /'
    fails=$((fails+1)); cp "$HERE/$file" "$TMP/$file"; return
  fi
  local out
  out="$("$TMP/chk" "$KAT" 2>&1)"
  local caught=1
  for t in $tags; do
    if ! grep -q "^\[$t\] FAIL" <<<"$out"; then
      echo "  [$name] SURVIVED in $t  <-- that test is BLIND"
      caught=0
    fi
  done
  if grep -q "VERDICT: PASS" <<<"$out"; then
    echo "  [$name] SURVIVED the whole suite  <-- KAT IS VACUOUS"
    caught=0
  fi
  if [ $caught = 1 ]; then
    echo "  [$name] caught by $tags"
  else
    fails=$((fails+1))
  fi
  cp "$HERE/$file" "$TMP/$file"
}

echo "Fault injection (each mutation MUST be caught):"

# 1. SHAKE domain separation byte in the wrappers: the most common porting
#    slip (0x1F is SHAKE, 0x06 is SHA-3).
#    NOT expected in T1: that test drives hpa_keccak_finalize directly with an
#    explicit domain byte, because its job is the sponge, not the wrappers.
#    Every component that goes through a wrapper does catch it.
run_mutation "shake-domain 0x1F->0x06 (wrappers)" hpa_keccak.cuh \
  's/0x1F);$/0x06);/g' "T2 T3 T8a"

# 2. The incremental squeeze bookkeeping: extract at offset `pos` instead of
#    `r - pos`. Correct for a single squeeze call, wrong for the second one --
#    which is precisely why T1 uses 1..3 squeeze calls per item.
run_mutation "squeeze offset r-pos -> pos" hpa_keccak.cuh \
  's|hpa_state_extract(st->s, h, r - st->pos, (uint32_t)outlen);|hpa_state_extract(st->s, h, st->pos, (uint32_t)outlen);|' \
  "T1"

# 3. rej_uniform acceptance bound off by one (t < Q vs t <= Q). Hits exactly
#    the boundary value the explicit edge buffers were built for.
run_mutation "rej_uniform t<Q -> t<=Q" hpa_symgen.cuh \
  's/if (t < HPA_Q) a\[ctr++\]/if (t <= HPA_Q) a[ctr++]/' "T4a T4b T5a T5b"

# 4. The challenge tie-break: drop the hwt == 128 case, i.e. treat cond == 0
#    like cond != 0. ~5% of real challenges take that branch.
run_mutation "challenge drop hwt==128 tie-break" hpa_symgen.cuh \
  's|mask = (uint8_t)(w0 \^ ((-(int)((!!cond) & 1)) & (mask \^ w0)));|/*mut*/;|' \
  "T8b T8d T9a T9b"

# 5. The challenge threshold off by one: 128 - hwt -> 127 - hwt. Moves the
#    tie-break to the wrong Hamming weight; only visible if the KAT actually
#    lands on hwt 127 and 128, which the measured window [92,163] does.
run_mutation "challenge threshold 128 -> 127" hpa_symgen.cuh \
  's|cond = (128u - hwt);|cond = (127u - hwt);|' "T8b T8d T9a T9b"

# 5b. Accumulate the Hamming weight in a uint8_t. Harmless on every input a
#     real SHAKE will ever produce (the measured window tops out at 163) and
#     catastrophically wrong at hwt == 256. This mutation exists to prove that
#     T9's sweep beyond the reachable window is doing real work rather than
#     decorating the report.
run_mutation "hwt accumulated in uint8_t (wraps at 256)" hpa_symgen.cuh \
  's|unsigned int i, hwt = 0, cond = 0;|unsigned int i, cond = 0; uint8_t hwt = 0;|' \
  "T9a T9b T9c"

# 6. poly_pack_highbits: one wrong mask in the middle of the 9-byte group.
run_mutation "pack_highbits mask 0x0f -> 0x1f" hpa_symgen.cuh \
  's|((a\[8 \* i + 3\] >> 5) \& 0x0f)|((a[8 * i + 3] >> 5) \& 0x1f)|' "T7a"

# 7. poly_pack_lsb: bit order within the byte reversed.
run_mutation "pack_lsb bit order reversed" hpa_symgen.cuh \
  's@<< (i % 8));@<< (7 - (i % 8)));@' "T7c"

# 8. Seed schedule: absorb only 32 of mu's 64 bytes into the second hash.
#    (poly_challenge really does absorb only 32 -- this checks we did NOT
#     copy that quirk into the wrong place.)
run_mutation "seed schedule absorbs mu[0:32]" hpa_symgen.cuh \
  's|hpa_shake256_absorb_twice(\&st, key, HPA_SEEDBYTES, mu, HPA_CRHBYTES);|hpa_shake256_absorb_twice(\&st, key, HPA_SEEDBYTES, mu, HPA_SEEDBYTES);|' \
  "T2"

# 9. Challenge: absorb all 64 bytes of mu instead of the reference's 32. This
#    is the "surely they meant CRHBYTES" fix that must NOT be applied.
run_mutation "challenge absorbs the wrong length of mu" hpa_symgen.cuh \
  's@^ *HPA_SEEDBYTES);@                               16);@' "T8a T8d"

# 9b. poly_lsb taking two bits instead of one.
run_mutation "poly_lsb & 1 -> & 3" hpa_symgen.cuh \
  's@for (int i = 0; i < HPA_N; i++) a0\[i\] = a\[i\] \& 1;@for (int i = 0; i < HPA_N; i++) a0[i] = a[i] \& 3;@' \
  "T7b"

# 10. Branch bit: little-endian nonce written big-endian.
run_mutation "branch-bit nonce byte order" hpa_symgen.cuh \
  's|tmp\[HPA_CRHBYTES + 0\] = (uint8_t)(ni >> 0);|tmp[HPA_CRHBYTES + 0] = (uint8_t)(ni >> 8);|' \
  "T3"

# 10b. The K-vector stride: pack the 4 highbits polynomials 256 bytes apart
#      instead of 288. Every individual polynomial is still packed correctly,
#      so test 7 stays green -- only T11 sees it.
run_mutation "polyveck_pack_highbits stride 288 -> 256" hpa_symgen.cuh \
  's@buf + i \* HPA_POLY_HIGHBITS_PACKEDBYTES,@buf + i * 256,@' "T11"

# 11. The streamed ExpandA "optimisation" done wrong: carry the odd byte that
#     the reference would carry if the rate were odd. T5b must catch it while
#     T5a (the reference-shaped variant) stays clean -- that asymmetry is the
#     evidence that T5b is really testing the streamed path.
run_mutation "streamed ExpandA drops last pair of each block" hpa_symgen.cuh \
  's|ctr += hpa_rej_uniform(a + ctr, HPA_N - ctr, blk, SHAKE128_RATE);|ctr += hpa_rej_uniform(a + ctr, HPA_N - ctr, blk, SHAKE128_RATE - 2);|' \
  "T5b"

echo
if [ "$nran" -ne "$ndeclared" ]; then
  echo "FATAL $nran mutation(s) ran but this script declares $ndeclared." >&2
  echo "      Every declared mutant must be attempted, so the counts differing" >&2
  echo "      means the run was truncated. Ignore any verdict above." >&2
  exit 2
fi
if [ $fails = 0 ]; then
  echo "mutation test: PASS -- all $nran declared mutations were injected and every one was caught"
  exit 0
else
  echo "mutation test: FAIL -- $fails of $nran mutation(s) went undetected"
  exit 1
fi
