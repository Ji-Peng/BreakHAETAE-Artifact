#!/usr/bin/env bash
# Build bin/hpa_gpu_accumulator (the standalone, record-stream-in path).
#
# No reference sources are needed here: the accumulator reads records, it does
# not produce them. cuFFT is the only extra dependency.
#
# The default fat-binaries several architectures with real cubins, for the same
# reason build_gpu_collector.sh does: a cubin built -arch=sm_80 fails at launch
# on a newer card with "no kernel image is available". NVCC_ARCH overrides the
# list; each entry is probed, because nvcc drops old architectures between major
# releases and one rejected -gencode would fail the whole build.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
NVCC="${NVCC:-nvcc}"
OUT="$HERE/bin/hpa_gpu_accumulator"
mkdir -p "$HERE/bin"

T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT
echo 'int main(){return 0;}' > "$T/p.cu"
GENCODE=""
DROPPED=""
for a in ${NVCC_ARCH:-sm_80 sm_86 sm_89 sm_90}; do
  n="${a#sm_}"
  if $NVCC -gencode "arch=compute_${n},code=sm_${n}" "$T/p.cu" -o "$T/p" >/dev/null 2>&1; then
    GENCODE="$GENCODE -gencode arch=compute_${n},code=sm_${n}"
  else
    DROPPED="$DROPPED sm_${n}"
  fi
done
if [ -n "$DROPPED" ]; then
  echo "[acc-build] NOTE this nvcc rejects:$DROPPED (dropped)" >&2
fi
if [ -z "$GENCODE" ]; then
  echo "[acc-build] FATAL nvcc accepted no architecture" >&2
  exit 1
fi

echo "[acc-build] nvcc : $($NVCC --version | tail -2 | head -1)"
echo "[acc-build] arch :$GENCODE"

# -fmad=false is NOT set globally (it would slow every kernel for nothing); the
# arithmetic that has to match numpy op-for-op uses __dmul_rn/__dadd_rn/
# __dsub_rn explicitly, which nvcc cannot contract.
$NVCC -O3 -std=c++14 $GENCODE -I"$HERE" \
      -o "$OUT" "$HERE/hpa_gpu_accumulator.cu" -lcufft

echo "[acc-build] built $OUT"
