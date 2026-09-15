#!/usr/bin/env bash
# Build the whole GPU path: the signer and the standalone accumulator.
#
#   bash gpu/build.sh              # both
#   NVCC_ARCH="sm_89" bash gpu/build.sh
#   HAETAE_REF=/path/to/tree bash gpu/build.sh
#
# The signer needs the reference implementation (scripts/fetch_reference.sh);
# the accumulator does not, because it reads records rather than producing
# them. If the reference is missing, the accumulator is still built and this
# says so, rather than failing with nothing to show.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"

bash "$HERE/build_gpu_accumulator.sh"
echo
bash "$HERE/build_gpu_collector.sh"
echo
echo "[gpu] built:"
ls -1 "$HERE/bin/hpa_gpu_collector" "$HERE/bin/hpa_gpu_accumulator" 2>/dev/null || true

# Repeat the collector's geometry verdict HERE, as the state of the tree rather
# than as one line of one sub-build's output. build_gpu_collector.sh signs one
# message and counts the bytes to prove the binary really is HAETAE-260, and it
# cannot always do that -- a cross-build or a host with no usable GPU leaves the
# binary UNVERIFIED. That is allowed; a GPU is not a build dependency. What is
# not allowed is the two outcomes reading alike by the time anyone gets here, so
# the stamp the collector build leaves is read back and printed either way.
STAMP="$HERE/bin/hpa_gpu_collector.geometry"
echo
if [ ! -f "$STAMP" ]; then
  echo "[gpu] record geometry: NO STAMP -- the collector build did not reach its"
  echo "[gpu]                  geometry step at all. Treat this binary as"
  echo "[gpu]                  unverified."
elif grep -q '^verified ' "$STAMP"; then
  echo "[gpu] record geometry: VERIFIED -- $(sed 's/^verified //' "$STAMP")"
else
  echo "[gpu] record geometry: NOT VERIFIED -- $(sed 's/^UNVERIFIED //' "$STAMP")"
  echo "[gpu]                  Nothing has confirmed this binary emits"
  echo "[gpu]                  HAETAE-260 records. Run the KATs on a GPU host."
fi
echo
echo "[gpu] next:  bash gpu/run_e2e_kat.sh    (needs the CPU collector at"
echo "[gpu]        collector/bin/collector, built with HPA_MODE=5)"
echo "[gpu]        bash gpu/run_acc_kat.sh"
