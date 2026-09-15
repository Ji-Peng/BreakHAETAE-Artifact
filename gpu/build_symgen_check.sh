#!/usr/bin/env bash
# Build the CUDA KAT checker for the symmetric components.
#
# Compiling needs only nvcc; running needs a GPU. Those are often different
# machines, which is why the default emits real cubins for several
# architectures rather than one -arch.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
hpa_gencode
mkdir -p "$HPA_HERE/bin"
$NVCC -O3 -std=c++14 $GENCODE -I"$HPA_HERE" \
      "$HPA_HERE/kat_symgen_check.cu" -o "$HPA_HERE/bin/kat_symgen_check"
echo "[build] $HPA_HERE/bin/kat_symgen_check"
