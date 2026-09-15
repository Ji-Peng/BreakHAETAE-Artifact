#!/usr/bin/env bash
# End-to-end bit-exactness gate for the HAETAE-260 CUDA NTT layer.
#
#   ./run_ntt_kat.sh [nitems] [--cpu] [--bench]
#
# Streams KAT items from the reference (kat_ntt_gen, linked against the
# pristine reference tree) straight into the CUDA checker through a pipe: no
# disk is touched, so nitems can be raised freely.
#
# Needs a host CPU with real AVX2 (the generator calls ntt_avx) and, without
# --cpu, a GPU.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
BIN="$HPA_HERE/bin"
N="${1:-262144}"
shift || true
EXTRA=""
BENCH=""
for a in "$@"; do
  case "$a" in
    --cpu) EXTRA="$EXTRA --cpu" ;;
    --bench) BENCH="--bench 1048576" ;;
    *) EXTRA="$EXTRA $a" ;;
  esac
done

[ -x "$BIN/kat_ntt_gen" ] || { echo "build first: ./build_ntt_kat.sh" >&2; exit 2; }
hpa_key

QD="$(mktemp)"
# The generator's stderr used to go to /dev/null. Keeping it means that when
# the generator is the half that failed, its own diagnosis is available to
# print instead of being inferred from the checker's silence.
GENERR="$(mktemp)"
trap 'rm -f "$QD" "$GENERR"' EXIT
"$BIN/kat_ntt_gen" consts > "$QD"

# Real-signer taps: 3000 attempts is ~21000 distinct z1rnd polynomials, more
# than the ~N/10 items the real-signer class consumes at N=262144. Random items
# exercise the arithmetic; taps exercise the value distribution the signer
# actually produces, which is where a boundary case would hide.
ATT="${HPA_KAT_ATTEMPTS:-3000}"

fail=0
for op in ntt invntt nttunpack pointwise pointwise_acc matvec; do
  echo "================ $op  ($N items)"
  seed=$(( ( $(date +%s%N) / 1000 ) % 1000000007 ))
  # BOTH halves of this pipeline have their status read. Written as
  #     if "$BIN/kat_ntt_gen" ... | "$BIN/kat_ntt_check" ...; then
  # the shell tests only the LAST stage, because this script is `set -eu` with
  # no pipefail -- so the generator's status was discarded, and with its stderr
  # going to /dev/null its diagnosis was discarded too.
  #
  # Truncation was never the exposure: kat_ntt_check returns 2 on a short or
  # absent header, so a generator that died before or during the write already
  # failed the row through the checker. What got through is a generator that
  # writes a COMPLETE, well-formed stream and THEN exits non-zero -- including
  # the case that matters most here, a header honestly declaring nitems=0,
  # which the checker consumes without complaint and reports as
  # "PASS 0 / 0 items byte-identical", exit 0. That row printed as a pass.
  #
  # `set -o pipefail` is not used, for the reason recorded in run_acc_kat.sh
  # and re-verified: kat_common.sh, sourced above, assigns `avail` from a
  # `df -Pm ... | awk` pipeline in hpa_katwork, and under pipefail a df that
  # fails on an unusual mount aborts the run through `set -e` instead of
  # falling through to the branch written for it. PIPESTATUS reads both
  # statuses without changing how any other pipeline in this tree behaves.
  set +e
  "$BIN/kat_ntt_gen" gen "$op" "$N" "$seed" "$KEY" "$ATT" 2>"$GENERR" \
     | "$BIN/kat_ntt_check" $EXTRA $BENCH --consts "$QD"
  ST=("${PIPESTATUS[@]}")     # must be the very next command
  set -e
  if [ "${ST[0]}" -ne 0 ]; then
    echo "*** $op FAILED: the GENERATOR exited ${ST[0]} (the checker returned ${ST[1]})"
    echo "    the generator said:"
    sed -n '1,8p' "$GENERR" | sed 's/^/      /'
    fail=1
  fi
  if [ "${ST[1]}" -ne 0 ]; then
    echo "*** $op FAILED: the CHECKER exited ${ST[1]}"
    fail=1
  fi
done
if [ $fail -ne 0 ]; then
  echo "NTT KAT: FAIL"
  exit 1
fi
echo "NTT KAT: all ops byte-identical to the reference"
