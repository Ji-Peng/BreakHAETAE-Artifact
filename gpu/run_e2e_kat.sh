#!/usr/bin/env bash
# THE acceptance gate for the GPU signer: its record stream must be
# byte-identical to the CPU collector's, for the same key over the same message
# band.
#
# This is the test that subsumes every component KAT, because a record is a
# function of every stage; it is also the only test that can catch a defect
# introduced by ASSEMBLING correct components wrongly -- a stale buffer, a
# reordered output, an aliasing mistake.
#
#   ./run_e2e_kat.sh [nsigs] [workdir]
#
# It ALSO runs gpu/run_sig_verify.sh at the end, which is a different question
# and the only one here that does not reduce to "the two collectors agree":
# does a GPU-produced signature satisfy the REFERENCE VERIFIER? Two
# implementations that share a mistake agree byte for byte, so the comparison
# above cannot answer that, and until 2026-08-28 nothing in this artifact
# called crypto_sign_verify at all. It is run from here rather than left as a
# script of its own so that it is reached by `make gpu-kat` -- an unreferenced
# correct check is worth nothing.
#
# And it runs gpu/run_acc_kat.sh, for exactly that reason and no other. That
# script is the accumulator's acceptance gate; it was correct, it was
# documented in the README claims table, and until 2026-08-28 NO make target
# reached it, so in practice it never ran. The sentence above used to name it
# as the cautionary example. Fixing the defect it exemplified while leaving it
# unreferenced would have been the joke version of a repair, so it is called
# from here too, and it also has a target of its own, `make gpu-acc-kat`.
#
# Those two are the only parts of this script that are not the record-stream
# comparison, and each carries its own 0/1/2 verdict rather than being folded
# into this one.
#
# Disk. The working area defaults to gpu/kat_work/e2e, inside the tree, so
# that `make clean` removes it; HPA_KAT_WORK moves it elsewhere. Nothing here
# is a cache -- every record file is re-signed from scratch on each run -- so
# the files are deleted as soon as they have been compared, and the working
# area is left empty. The peak while running is three record files at once
# (the band being compared, its GPU counterpart, and band 0 held back for the
# launch-configuration check): 3 * nsigs * 12292 bytes, so 3.4 GiB at the
# default. HPA_KAT_KEEP=1 keeps them instead, for looking at.
#
# The accumulator gate called at the end does NOT work that way: its record
# file is a deliberate cache, so it leaves about 2.3 GiB in gpu/kat_work/acc
# and a re-run then takes seconds instead of minutes. `make clean` removes it,
# and HPA_ACC_N shrinks it (`HPA_ACC_N=20000 make gpu-kat` costs about 250 MB).
#
# The CPU collector is built separately (collector/build.sh, at HPA_MODE=5:
# the CUDA path implements HAETAE-260 only). If it is absent this script still
# runs the checks that need only the GPU -- launch-configuration independence
# and run-to-run determinism, which are real and catch real bugs -- and then
# exits nonzero, because the byte comparison is the point.
#
# Offsets are not arbitrary:
#   0                        the trivial band
#   4294967296  = 2^32       a uint32 message counter truncates this to 0. That
#                            is not hypothetical: with deterministic signing,
#                            truncation silently re-signs one band forever, and
#                            the duplicates bias the estimate instead of
#                            averaging out.
#   1099511627776 = 2^40     a band with high bits set throughout
#   10000000000000000 = 1e16 an allocator-shaped base (group 1, worker 0, slot 0)
#   18446744073709451616     = 2^64 - nsigs, so the last message is 2^64-1
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
N="${1:-100000}"
CPU="${HPA_CPU_COLLECTOR:-$HPA_ART/collector/bin/collector}"
GPU="$HPA_HERE/bin/hpa_gpu_collector"
REC=12292                      # bytes per HAETAE-260 record

[ -x "$GPU" ] || { echo "missing $GPU -- run build_gpu_collector.sh" >&2; exit 2; }
hpa_key
hpa_pkhash "$KEY"

HAVE_CPU=1
if [ ! -x "$CPU" ]; then
  HAVE_CPU=0
  echo "*** The CPU collector is not built: $CPU"
  echo "*** \`make gpu\` does not build it. Build it first, at the matching"
  echo "*** parameter set, with either of:"
  echo "***     make build HPA_MODE=5"
  echo "***     HPA_MODE=5 bash $HPA_ART/collector/build.sh"
  echo "*** Running the GPU-only checks meanwhile; this run will still FAIL."
  echo
fi

# Pick, size-check and lock the working area; hpa_katwork (kat_common.sh)
# explains where it lives, why it is not under /tmp, and refuses a RAM disk.
# Three record files coexist at the peak -- the band under comparison, its GPU
# counterpart, and band 0 held back for the launch-configuration check -- and
# each band is deleted as soon as it has been compared, so the budget is three
# files rather than the ten this used to reserve.
hpa_katwork e2e "$(( 3 * N * REC / 1048576 + 8 ))" "${2:-}"
W="$WD"

# Nothing in this working area is a cache: every record file is re-signed from
# scratch on each run, so keeping them past their comparison buys nothing and
# costs gigabytes. Remove them on the way out, however the script ends, so an
# interrupted run does not leave a pile behind either.
cleanup() { [ "${HPA_KAT_KEEP:-0}" = 1 ] || rm -f "$W"/*.bin "$W/gpu_run.log"; }
trap cleanup EXIT

# A leftover from an earlier run is not just clutter, it is misleading: record
# files are named by offset only, so one signed under a different key or with
# a different signature count is indistinguishable by name from the one this
# run is about to write. Every one of them is overwritten below before it is
# read, so this is belt and braces -- but a stale file that survives a crash
# should not be sitting in a directory whose other files are all fresh.
hpa_prov "sigs=$N recbytes=$REC mode=5 pkhash=$PKHASH"
if ! hpa_prov_ok "$W/provenance"; then
  rm -f "$W"/*.bin
  hpa_prov_write "$W/provenance"
fi

# 2^64 - N, computed in python: shell arithmetic is SIGNED 64-bit, so
# $(( 18446744073709551615 - N + 1 )) evaluates to -N. That happens to work,
# because strtoull("-100000") wraps to the same value, but relying on it is how
# a band ends up somewhere nobody intended.
TOP="$("${PYTHON:-python3}" -c "print(2**64 - $N)")"
OFFSETS="0 4294967296 1099511627776 10000000000000000 $TOP"

FAIL=0

# Run the GPU collector, keep its EXIT STATUS, and only then show its last line.
#
# Deliberately NOT written as the one-liner this replaces --
#     "$GPU" run ... "$W/gpu_$OFF.bin" 2>&1 | tail -1
# -- because under `set -eu` without pipefail the status of that pipeline is
# `tail`'s, and `tail` succeeds whatever the collector did.
#
# The exposure that this closes is NARROW, and it is worth stating narrowly
# rather than borrowing the shape of the defect run_acc_kat.sh had. This
# script's verdict does not come from the pipeline: it comes from `cmp` on the
# produced files, with an explicit FAIL=1. It was never a gate that could only
# pass. A collector that crashed before writing, or wrote a partial file, was
# already caught -- by cmp, on the bytes. What was NOT caught is the single
# case cmp cannot see: a collector that writes a COMPLETE, BYTE-CORRECT file
# and THEN exits non-zero -- a teardown error, a non-zero exit on a warning, a
# failure in whatever runs after the last record is flushed. tail returned 0,
# `set -e` never fired, cmp passed on bytes that really were correct, and the
# run printed PASS while never mentioning that the GPU side had reported an
# error. That is the whole of it, and it is the whole of what changes here.
#
# `set -o pipefail` is NOT the repair, for the reason run_acc_kat.sh records
# beside its own six agreement rows: kat_common.sh, sourced above, assigns
# `avail` from a `df -Pm ... | awk` pipeline inside hpa_katwork, and under
# pipefail a df that fails on an unusual mount carries its non-zero status
# through the assignment, so `set -e` aborts the run instead of leaving $avail
# empty for the `[ -n "$avail" ]` branch written to handle exactly that.
# Checked rather than assumed: with pipefail set, that assignment terminates
# the shell before the branch is reached. Taking the status directly is also
# the shape run_sig_verify.sh already uses, for this same binary.
#
# The comparison still runs after a non-zero exit. A file that happens to be
# correct does not retract the error, and reporting both is strictly more
# informative than reporting either one.
gpu_run() {  # gpu_run <label> <command...>
  local label="$1"; shift
  local rc=0
  "$@" > "$W/gpu_run.log" 2>&1 || rc=$?
  tail -1 "$W/gpu_run.log"
  if [ "$rc" -ne 0 ]; then
    echo "  *** the GPU collector EXITED $rc ($label) ***"
    echo "      Full output: $W/gpu_run.log (removed on exit unless HPA_KAT_KEEP=1)."
    echo "      The byte comparison below still runs and is still reported, but"
    echo "      this run is a FAIL whatever it says: the collector reported an"
    echo "      error, and a correct output file does not retract it."
    FAIL=1
  fi
}
if [ "$HAVE_CPU" = 1 ]; then
  for OFF in $OFFSETS; do
    echo "=== offset $OFF ==="
    "$CPU" run "$N" "$OFF" "$KEY" "$W/cpu_$OFF.bin" 2>/dev/null
    gpu_run "offset $OFF" "$GPU" run "$N" "$OFF" "$KEY" "$W/gpu_$OFF.bin"
    if cmp "$W/cpu_$OFF.bin" "$W/gpu_$OFF.bin"; then
      echo "  IDENTICAL  ($N records, $(stat -c %s "$W/cpu_$OFF.bin") bytes)"
    else
      echo "  *** DIVERGED ***"
      FAIL=1
      # Localise: which record, which field. A partial result with an honest
      # diagnosis beats a bare "they differ".
      "${PYTHON:-python3}" "$HPA_HERE/diff_records.py" "$W/cpu_$OFF.bin" "$W/gpu_$OFF.bin" "$OFF" || true
    fi
    # Done with this band. Band 0 is held back: the launch-configuration
    # check below compares against it.
    rm -f "$W/gpu_$OFF.bin"
    [ "$OFF" = 0 ] || rm -f "$W/cpu_$OFF.bin"
  done
else
  # No CPU reference, so the GPU is its own baseline for the remaining checks.
  echo "=== GPU baseline at offset 0 ($N sigs) ==="
  gpu_run "GPU baseline, offset 0" "$GPU" run "$N" 0 "$KEY" "$W/cpu_0.bin"
  echo "  $(stat -c %s "$W/cpu_0.bin") bytes"
fi

# Every thread signs its own message independently, so a different launch
# configuration must give the same bytes. If it does not, there is cross-thread
# state -- which a single-configuration comparison would never reveal.
echo "=== launch-configuration independence (offset 0, $N sigs) ==="
for CFG in "1024 2048 32" "4096 4096 128" "8192 32768 64"; do
  set -- $CFG
  # Same helper here, for a different reason. This call is not piped, so
  # `set -e` already caught a non-zero exit -- by killing the script on the
  # spot, with no verdict line and without reaching the reference-verifier and
  # accumulator gates below. An abort is not a false pass, but it is a worse
  # report than a FAIL, so the status is taken here too.
  gpu_run "threads=$1 chunk=$2 tpb=$3" \
    env HPA_GPU_THREADS=$1 HPA_GPU_CHUNK=$2 HPA_GPU_TPB=$3 \
    "$GPU" run "$N" 0 "$KEY" "$W/gpu_cfg.bin"
  if cmp -s "$W/cpu_0.bin" "$W/gpu_cfg.bin"; then
    echo "  threads=$1 chunk=$2 tpb=$3 : IDENTICAL"
  else
    echo "  threads=$1 chunk=$2 tpb=$3 : *** DIVERGED ***"
    FAIL=1
  fi
done
rm -f "$W/gpu_cfg.bin" "$W/cpu_0.bin"

# --------------------------------------------- the reference verifier -------
# Everything above compares the GPU against OUR collector. This asks upstream.
# Its exit codes are 0 pass / 1 fail / 2 could-not-run, and 2 is carried
# through as its own outcome rather than folded into either of the others: on a
# host without the reference tree or a compiler it has said nothing, and
# "nothing was said" must not be printed in the same words as "it passed".
echo
echo "=== GPU signatures against the reference verifier ==="
SIGV=0
bash "$HPA_HERE/run_sig_verify.sh" "${HPA_SIGV_N:-4}" || SIGV=$?
case "$SIGV" in
  0) ;;
  2) echo "  (could not run here -- see above; this is not a pass)" ;;
  *) FAIL=1 ;;
esac

# --------------------------------------------- the accumulator gate ---------
# A third question again: the signer is gated on byte-identity above, but the
# accumulator cannot be -- it sums fp64 FFT outputs and cuFFT is not numpy's
# pocketfft -- so it has its own eight-check gate. It is called here because
# no make target called it until this line existed. Same 0/1/2 convention, and
# the same reason for keeping 2 separate: on a host with no CPU collector it
# has compared nothing against numpy, and that must not print as a pass.
echo
echo "=== the on-GPU accumulator against the CPU accumulator ==="
ACCK=0
bash "$HPA_HERE/run_acc_kat.sh" "${HPA_ACC_N:-200000}" || ACCK=$?
case "$ACCK" in
  0) ;;
  2) echo "  (could not run here -- see above; this is not a pass)" ;;
  *) FAIL=1 ;;
esac

echo
if [ "$HAVE_CPU" = 0 ]; then
  # The command goes HERE too, not only in the notice at the top: by the time a
  # reader reaches this verdict the notice is thousands of lines behind them,
  # and "build the CPU collector" without the line that does it is homework.
  echo "END-TO-END: INCOMPLETE -- the GPU is self-consistent, but nothing here"
  echo "            compared it against the CPU reference."
  echo
  echo "  Missing prerequisite: the CPU collector at"
  echo "      $CPU"
  echo "  built at HAETAE-260. \`make gpu\` does not build it. Build it with"
  echo "  either of:"
  echo "      make build HPA_MODE=5"
  echo "      HPA_MODE=5 bash $HPA_ART/collector/build.sh"
  echo "  and re-run:  make gpu-kat"
  exit 2
fi
if [ "$FAIL" -ne 0 ]; then
  echo "END-TO-END: FAIL"
  exit 1
fi
if [ "$SIGV" = 2 ] || [ "$ACCK" = 2 ]; then
  # Not a failure and not a pass. The byte comparison is the headline of this
  # script and it succeeded, so exit 0 -- but name every part that did not run,
  # because they answer different questions from the headline and a check that
  # did not run is not a check that passed.
  echo "END-TO-END: PASS (record streams byte-identical)"
  echo "            but not every check here ran, and each one that did not is"
  echo "            named below rather than left to be inferred from silence:"
  if [ "$SIGV" = 2 ]; then
    echo "              - the reference-verifier check could NOT RUN, so nothing"
    echo "                in this run says a GPU signature is a valid HAETAE-260"
    echo "                signature -- only that it matches ours. On a host with"
    echo "                the reference tree and a compiler:"
    echo "                    bash gpu/run_sig_verify.sh"
  fi
  if [ "$ACCK" = 2 ]; then
    echo "              - the accumulator gate could NOT RUN, so nothing in this"
    echo "                run compared the on-GPU accumulator against numpy."
    echo "                    bash gpu/run_acc_kat.sh"
  fi
  exit 0
fi
echo "END-TO-END: PASS"
exit 0
