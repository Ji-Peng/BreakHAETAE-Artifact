#!/usr/bin/env bash
# The GPU accumulator's acceptance test.
#
#   run_acc_kat.sh [NREC] [WORKDIR]
#
# Disk. The working area defaults to gpu/kat_work/acc, inside the tree, so
# that `make clean` removes it; HPA_KAT_WORK moves it elsewhere. What is left
# behind after a run is the generated record file and a handful of npz files:
# NREC * 12292 bytes plus about a megabyte, so 2.3 GiB at the default NREC.
# The peak during the run is about 120 MB above that, for the slices this
# carves off the record file, and those slices are removed on the way out.
# The record file is kept on purpose -- it is the cache that makes a re-run
# take seconds rather than minutes -- and it is keyed on the key that signed
# it, which is the whole of the next paragraph.
#
# The signer is gated on byte-identity of the record stream. The accumulator
# cannot be: it sums fp64 FFT outputs, and cuFFT is not numpy's pocketfft. So
# this runs the several checks that TOGETHER pin it down, and each one exists
# because agreement alone would not have caught the failure it looks for:
#
#  1. psi bit-identical to numpy's np.exp(1j*pi*k/N). A device-computed psi
#     would still "agree", just worse, and the degradation would be blamed on
#     cuFFT forever.
#  2. the band allocation matches analysis/alloc.py exactly, INCLUDING which
#     (group, worker, slot) triples it refuses. A drifted copy hands out
#     overlapping bands, and because signing is deterministic that is a
#     systematic bias, not extra noise -- invisible in every statistic.
#  3. the npz is structurally what np.savez writes: same keys, same dtypes, and
#     byte-identical .npy members for every provenance and geometry field. A
#     float64 off_hi loads fine and rounds the band edge (offsets exceed 2^53).
#  4. numerical agreement against analysis/accumulator.py at 1e-9 relative, at
#     several sizes -- so that a disagreement GROWING with cnt would be visible
#     rather than sampled once -- and BIT-identity on the four statistics that
#     are exact integer sums.
#  5. awkward sizes: 1, 2, 3, 17, 999 records and a truncated final record.
#  6. the in-process path (`hpa_gpu_collector acc`, records never leaving VRAM)
#     is BIT-identical to the standalone path at the same batching.
#  7. run-to-run determinism: the fixed reduction tree must give the same bits
#     twice. (This is why the reduction is a tree and not atomicAdd.)
#  8. a negative control: a single flipped bit in one record must make the
#     comparison fail. Without it, every "OK" above is unfalsifiable.
#
# Checks 4 and 5 need the CPU side (collector/bin/collector and
# analysis/accumulator.py). If it is absent the rest still run and the script
# exits nonzero, saying so.
set -eu
HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"
NREC="${1:-200000}"
ACC="$HPA_HERE/bin/hpa_gpu_accumulator"
GCOL="$HPA_HERE/bin/hpa_gpu_collector"
CCOL="${HPA_CPU_COLLECTOR:-$HPA_ART/collector/bin/collector}"
PY="${PYTHON:-python3}"

# group 1, worker 0, slot 0 -- the first band analysis/alloc.py hands out.
OFF=10000000000000000
GRP=1; WRK=0; SLT=0
REC=12292                      # bytes per HAETAE-260 record

# Pick, size-check and lock the working area (hpa_katwork in kat_common.sh
# explains where it lives and why it is not under /tmp). The budget is the
# cached record file plus the two 5000-record slices carved off it.
hpa_katwork acc "$(( (NREC + 2*5000) * REC / 1048576 + 8 ))" "${2:-}"

# The slices are rebuilt from the record file on every run, so leaving them
# lying about costs disk and buys nothing. The record file itself stays: it is
# the cache. Clearing them here rather than at the end means an interrupted
# run does not leave them either.
trap 'rm -f "$WD/s.bin" "$WD/mut.bin"' EXIT

fail=0
note() { printf '\n=== %s ===\n' "$*"; }
ok()   { printf '  OK    %s\n' "$*"; }
bad()  { printf '  FAIL  %s\n' "$*"; fail=1; }

for b in "$ACC" "$GCOL"; do
  [ -x "$b" ] || { echo "missing $b -- build it first" >&2; exit 2; }
done
HAVE_CPU=1
if [ ! -x "$CCOL" ] || [ ! -f "$HPA_ART/analysis/accumulator.py" ]; then
  HAVE_CPU=0
  echo "*** The CPU side is not available:"
  [ -x "$CCOL" ] || echo "***   no CPU collector at $CCOL"
  [ -f "$HPA_ART/analysis/accumulator.py" ] || echo "***   no analysis/accumulator.py"
  echo "*** \`make gpu\` does not build it. Build it with either of:"
  echo "***     make build HPA_MODE=5"
  echo "***     HPA_MODE=5 bash $HPA_ART/collector/build.sh"
  echo "*** Running the GPU-only checks meanwhile; this run will still FAIL."
fi

hpa_key
hpa_pkhash "$KEY"
echo "pkhash $PKHASH   records $NREC   workdir $WD"

# ---------------------------------------------------------------- 1. psi ----
note "psi is bit-identical to numpy"
"$ACC" --dump-psi > "$WD/psi.txt"
"$PY" - "$WD/psi.txt" <<'EOF' && ok "all 256 entries" || bad "psi differs from np.exp(1j*pi*k/N)"
import sys, numpy as np
psi = np.exp(1j*np.pi*np.arange(256)/256)
bad = 0
for line in open(sys.argv[1]):
    k, r, i = line.split()
    k = int(k)
    if float.fromhex(r) != psi[k].real or float.fromhex(i) != psi[k].imag:
        bad += 1
        print("  k=%d %s %s vs %s %s" % (k, r, i, psi[k].real.hex(), psi[k].imag.hex()))
sys.exit(1 if bad else 0)
EOF

# ------------------------------------------------------------- 2. alloc ----
note "the band allocation matches analysis/alloc.py"
"$ACC" --dump-alloc > "$WD/alloc.txt"
"$PY" - "$WD/alloc.txt" "$HPA_ART" <<'EOF' && ok "every triple, including the rejections" || bad "the C allocation has drifted from analysis/alloc.py"
import sys
sys.path.insert(0, sys.argv[2])
from analysis import alloc as A

bad = 0
n = 0
for line in open(sys.argv[1]):
    f = line.split()
    if f[0] in ("SLOT_WIDTH", "WORKER_WINDOW", "GROUP_STRIDE"):
        want = {"SLOT_WIDTH": A.SLOT_WIDTH, "WORKER_WINDOW": A.WORKER_WINDOW,
                "GROUP_STRIDE": A.GROUP_STRIDE}[f[0]]
        if int(f[1]) != want:
            print("  %s %s != %d" % (f[0], f[1], want)); bad += 1
        continue
    g, w, s, verdict, off = int(f[0]), int(f[1]), int(f[2]), f[3], int(f[4])
    n += 1
    try:
        want = A.offset(g, w, s)
    except Exception:
        want = None
    got_ok = want is not None
    if got_ok != (verdict == "OK"):
        print("  (%d,%d,%d): C says %s, python says %s"
              % (g, w, s, verdict, "OK" if got_ok else "REJECT")); bad += 1
    elif got_ok and off != want:
        print("  (%d,%d,%d): %d != %d" % (g, w, s, off, want)); bad += 1
print("  compared %d triples" % n)
sys.exit(1 if bad else 0)
EOF

# ------------------------------------------------ 3-5. records and stats ----
# The CPU collector is the authority for the record stream, so it is the
# default even though it is much slower to generate with: it keeps this test
# independent of the signer port. ACC_KAT_GEN=gpu switches to the GPU
# collector, which run_e2e_kat.sh has already proven emits byte-identical
# records -- worth it when regenerating millions of records, not as a default.
# Generate into a dot-prefixed temporary and rename, so a record file is
# either absent or complete and never half-written. The dot matters: an
# interrupted run must not leave something that a later `*.bin` glob picks up.
gen() { # gen <n> <out>
  local tmp="$(dirname "$2")/.$(basename "$2").partial"
  if [ "${ACC_KAT_GEN:-cpu}" = gpu ] || [ "$HAVE_CPU" = 0 ]; then
    "$GCOL" run "$1" "$OFF" "$KEY" "$tmp" >/dev/null 2>&1
  else
    "$CCOL" run "$1" "$OFF" "$KEY" "$tmp" >/dev/null 2>&1
  fi
  mv -f "$tmp" "$2"
}
cpuacc() { # cpuacc <in> <out>
  "$PY" "$HPA_ART/analysis/accumulator.py" --out "$2" --in "$1" --mode 5 \
        --pkhash "$PKHASH" --group $GRP --worker $WRK --slot $SLT \
        --off-lo "$OFF" --quiet
}
gpuacc() { # gpuacc <in> <out> [blk]
  "$ACC" --out "$2" --in "$1" --pkhash "$PKHASH" --group $GRP --worker $WRK \
         --slot $SLT --off-lo "$OFF" --blk "${3:-4096}" 2>/dev/null
}

note "record stream"
BIG=$NREC
# This file is the one thing here that is CACHED across runs, because
# generating it costs minutes of signing. What it is cached ON is the point.
# Its contents are a function of the signing key, and the key is not part of
# the artifact: it is minted on first use and stored beside the binaries, so
# removing the build directory -- which `make clean` does -- silently replaces
# it. A record file signed under the previous key then has exactly the right
# length and entirely the wrong contents, and a length check waves it through.
# It would not be caught downstream either: the checks that compare the CPU
# and GPU accumulators read the same cached bytes and agree whoever signed
# them, so the mismatch would surface only where this script re-signs with the
# key in hand, and would read as an accumulator bug rather than a stale file.
# Hence a provenance stamp, and regeneration when it does not match.
hpa_prov "records=$BIG recbytes=$REC mode=5 pkhash=$PKHASH"
# Which collector generated it is deliberately NOT part of the provenance:
# run_e2e_kat.sh is the gate that proves the two emit byte-identical records,
# so flipping ACC_KAT_GEN must not cost a regeneration. If they ever diverge,
# saying so is that test's job, not this one's.
if [ ! -f "$WD/big.bin" ] || ! hpa_prov_ok "$WD/big.provenance" \
   || [ "$(stat -c %s "$WD/big.bin")" != "$((BIG*REC))" ]; then
  if [ -f "$WD/big.bin" ]; then
    echo "  the cached record file was made for a different key or size; discarding it"
  fi
  rm -f "$WD/big.provenance" "$WD/big.bin"
  echo "  generating $BIG records"
  gen "$BIG" "$WD/big.bin"
  hpa_prov_write "$WD/big.provenance"
else
  echo "  reusing the cached record file (same key, same size)"
fi
ok "$BIG records, $(stat -c %s "$WD/big.bin") bytes ($(( $(stat -c %s "$WD/big.bin") / BIG )) per signature)"

if [ "$HAVE_CPU" = 1 ]; then
  note "npz structure and agreement at several sizes"
  for n in 1 2 3 17 999 5000; do
    head -c $((n*12292)) "$WD/big.bin" > "$WD/s.bin"
    cpuacc "$WD/s.bin" "$WD/cpu.npz"
    gpuacc "$WD/s.bin" "$WD/gpu.npz"
    "$PY" "$HPA_HERE/hpa_npz_check.py" "$WD/gpu.npz" "$WD/cpu.npz" >/dev/null \
      || bad "n=$n npz structure"
    # The comparison's EXIT STATUS and its display line are taken separately,
    # and that separation is the whole check. Written as one pipeline --
    #     R=$(... acc_relerr.py ... | tail -2 | head -1) && ok || bad
    # -- the status the shell tests belongs to `head`, which succeeds whatever
    # acc_relerr.py decided, so under `set -eu` with no pipefail these six rows
    # could report nothing but OK. Fed two npz files that disagreed grossly on
    # S_a, this printed
    #     OK    n=999  FAIL S_a: relerr 9.960e-01 > 1.0e-09
    # -- the word OK on the same line as the word FAIL.
    #
    # `set -o pipefail` is NOT the fix. kat_common.sh, sourced above, assigns
    # from `df -Pm ... | awk` inside hpa_katwork; under pipefail a df that
    # fails on an unusual mount takes its non-zero status through the
    # assignment and `set -e` aborts the run, instead of leaving $avail empty
    # for the branch written to handle exactly that. So: run the comparison,
    # keep its status, and only then trim the output for display -- the same
    # shape as the truncated-tail check fifteen lines below.
    if REL=$("$PY" "$HPA_HERE/acc_relerr.py" "$WD/gpu.npz" "$WD/cpu.npz" 2>&1)
    then rc=0; else rc=$?; fi
    R=$(printf '%s\n' "$REL" | tail -2 | head -1)
    if [ "$rc" = 0 ]; then ok "n=$n  $R"; else bad "n=$n  $R"; fi
  done

  note "a truncated trailing record is dropped, not misread"
  head -c $((17*12292 + 700)) "$WD/big.bin" > "$WD/s.bin"
  cpuacc "$WD/s.bin" "$WD/cpu.npz"
  gpuacc "$WD/s.bin" "$WD/gpu.npz"
  "$PY" "$HPA_HERE/acc_relerr.py" "$WD/gpu.npz" "$WD/cpu.npz" >/dev/null \
    && ok "17 whole records + 700 stray bytes" || bad "truncated tail"

  note "full-size agreement ($BIG records)"
  cpuacc "$WD/big.bin" "$WD/cpu_big.npz"
  gpuacc "$WD/big.bin" "$WD/gpu_big.npz"
  "$PY" "$HPA_HERE/hpa_npz_check.py" "$WD/gpu_big.npz" "$WD/cpu_big.npz" || bad "npz structure at $BIG"
  "$PY" "$HPA_HERE/acc_relerr.py" "$WD/gpu_big.npz" "$WD/cpu_big.npz" \
    && ok "agreement at $BIG" || bad "agreement at $BIG"
else
  note "GPU-only baseline ($BIG records)"
  gpuacc "$WD/big.bin" "$WD/gpu_big.npz"
  ok "wrote $WD/gpu_big.npz"
fi

# ------------------------------------------- 6. in-VRAM path == standalone ---
note "in-process acc mode equals the standalone path, bit for bit"
HPA_GPU_THREADS=8192 HPA_GPU_CHUNK=16384 HPA_ACC_BLK=4096 \
  "$GCOL" acc "$BIG" "$OFF" "$KEY" "$WD/inproc.npz" --pkhash "$PKHASH" \
  --group $GRP --worker $WRK --slot $SLT >/dev/null 2>&1
"$PY" - "$WD/inproc.npz" "$WD/gpu_big.npz" <<'EOF' && ok "all keys identical" || bad "in-process differs from standalone"
import sys, numpy as np
a = np.load(sys.argv[1]); b = np.load(sys.argv[2])
d = [k for k in a.files if not np.array_equal(np.asarray(a[k]), np.asarray(b[k]))]
if d: print("  differ:", d)
sys.exit(1 if d else 0)
EOF

# --------------------------------------------------------- 7. determinism ---
# The reduction over records is a fixed two-level tree, summed in index order,
# rather than atomicAdd on doubles -- precisely so that this holds. atomicAdd
# would be order-nondeterministic, and every future regression test would then
# need a tolerance for no gain.
note "run-to-run determinism (the fixed reduction tree)"
gpuacc "$WD/big.bin" "$WD/det.npz"
cmp -s "$WD/det.npz" "$WD/gpu_big.npz" \
  && ok "two runs produced byte-identical files" \
  || bad "two runs of the same input differ -- the reduction is not deterministic"

# ------------------------------------------------- 8. the negative control ---
# If this passes, every OK above means nothing: it would mean the comparison
# cannot tell the right answer from a corrupted one.
note "negative control: one flipped bit in one record must FAIL the comparison"
head -c $((5000*12292)) "$WD/big.bin" > "$WD/mut.bin"
"$PY" - "$WD/mut.bin" <<'EOF'
import sys
with open(sys.argv[1], "r+b") as f:
    f.seek(4 * 3)          # z1[0][3] of the first record
    b = bytearray(f.read(1))
    b[0] ^= 1
    f.seek(4 * 3)
    f.write(bytes(b))
EOF
head -c $((5000*12292)) "$WD/big.bin" > "$WD/s.bin"
if [ "$HAVE_CPU" = 1 ]; then
  cpuacc "$WD/s.bin" "$WD/ref.npz"
else
  gpuacc "$WD/s.bin" "$WD/ref.npz"
fi
gpuacc "$WD/mut.bin" "$WD/gpu.npz"
if "$PY" "$HPA_HERE/acc_relerr.py" "$WD/gpu.npz" "$WD/ref.npz" >/dev/null 2>&1; then
  bad "a flipped bit went UNDETECTED -- the comparison is vacuous"
else
  ok "detected"
fi

# Report what is actually left behind, after the slices go: the record file
# and the npz outputs. The EXIT trap would remove the slices anyway, but doing
# it here means the figure printed is the figure a reader will find.
rm -f "$WD/s.bin" "$WD/mut.bin"
if [ "$WD_MANAGED" = 1 ]; then
  printf '\nworking area %s holds %s; make clean removes it\n' \
    "$WD" "$(du -sh "$WD" 2>/dev/null | cut -f1)"
else
  printf '\nworking area %s holds %s; it is outside the tree, so make clean\n' \
    "$WD" "$(du -sh "$WD" 2>/dev/null | cut -f1)"
  printf 'will not remove it\n'
fi

printf '\n'
if [ "$HAVE_CPU" = 0 ]; then
  # Name the prerequisite HERE as well as at the top of the run. The top notice
  # scrolls off behind several thousand lines of check output, and the verdict
  # block is the part a reader actually reads; "build the CPU side" without the
  # command is homework, and `make gpu` does NOT build it -- that is the whole
  # reason this branch is reachable after a clean.
  echo "ACCUMULATOR KAT: INCOMPLETE -- the GPU is self-consistent, but nothing"
  echo "                 here compared it against numpy."
  echo
  echo "  Missing prerequisite: the CPU collector at"
  echo "      $CCOL"
  echo "  built at HAETAE-260. \`make gpu\` does not build it. Build it with"
  echo "  either of:"
  echo "      make build HPA_MODE=5"
  echo "      HPA_MODE=5 bash $HPA_ART/collector/build.sh"
  echo "  and re-run:  bash gpu/run_acc_kat.sh"
  exit 2
fi
if [ "$fail" = 0 ]; then echo "ACCUMULATOR KAT: PASS"; else echo "ACCUMULATOR KAT: FAIL"; exit 1; fi
