# Shared helpers for the GPU build and KAT scripts. Sourced, never executed.
#
# Everything here exists because the same four things go wrong in the same four
# ways on every machine this has been built on:
#
#   1. the reference tree is somewhere else, or is not there at all;
#   2. the build host is not the run host, so -march=native bakes in the wrong
#      ISA -- and when the wrong ISA is NARROWER than AVX2 the reference does
#      not fail, it silently takes a different code path than the one the KATs
#      pin down;
#   3. nvcc drops old architectures between major releases, so a fixed -gencode
#      list eventually stops compiling;
#   4. the KATs need a key, and there is no key in the artifact (there cannot
#      be: the whole point is that the reader generates their own).
#
# Every function here is prefixed hpa_ and sets shell variables rather than
# printing, so a caller can use them under `set -eu` without command
# substitution swallowing a failure.

# ---------------------------------------------------------------------------
# hpa_ref: locate the reference implementation.
# Sets REF_ROOT (the tree) and REF (the HAETAE-260 AVX2 directory).
#
# HAETAE-260 lives in its own directory whose config.h hard-sets HAETAE_MODE,
# so choosing a parameter set here means choosing a directory -- nothing passes
# -DHAETAE_MODE. That is a change from trees where one merged source directory
# was selected by a macro.
# ---------------------------------------------------------------------------
hpa_ref() {
  REF_ROOT="${HAETAE_REF:-$HPA_ART/third_party/haetae-ref}"
  REF="$REF_ROOT/HAETAE5/avx2"
  if [ ! -f "$REF/params.h" ]; then
    echo "FATAL no reference tree at $REF" >&2
    echo "      run scripts/fetch_reference.sh, or set HAETAE_REF" >&2
    return 1
  fi
  # Absolute paths, because common/ is a SIBLING of the parameter-set
  # directories in this layout rather than living inside one. Compiling by
  # absolute path also means the caller's cwd is irrelevant.
  REF_C="$REF/consts.c $REF/decompose.c $REF/encoding.c $REF/fft.c \
$REF/fixpoint.c $REF/packing.c $REF/poly.c $REF/polyfix.c $REF/polymat.c \
$REF/polyvec.c $REF/reduce.c $REF/sampler.c $REF/samplerx4.c $REF/sign.c \
$REF/symmetric-shake.c $REF/keccakx4_vec.c \
$REF_ROOT/common/randombytes.c $REF_ROOT/common/cpucycles.c \
$REF_ROOT/common/aes256ctr.c $REF_ROOT/common/Keccak_avx2/fips202.c \
$REF_ROOT/common/keccak4x/KeccakP-1600-times4-SIMD256.c \
$REF_ROOT/common/keccak4x/fips202x4.c"
  # Upstream ships the AVX2 Keccak permutation as a lowercase .s: assembler
  # input that is NOT run through the preprocessor. Spelling it .S here would
  # still assemble, but the distinction is worth keeping straight.
  REF_S="$REF/f1600x4.S $REF/invntt.S $REF/ntt.S $REF/pointwise.S \
$REF/shuffle.S $REF_ROOT/common/Keccak_avx2/KeccakP-1600-AVX2.s"
  REF_INC="-I$REF -I$REF_ROOT/common"
}

# ---------------------------------------------------------------------------
# hpa_march [default]: resolve HPA_MARCH into a concrete -march value.
# Sets MARCH. `portable` means the x86-64-v3 baseline (AVX2 + BMI2 + FMA),
# which is what to use whenever the build host is not the run host.
# ---------------------------------------------------------------------------
hpa_march() {
  MARCH="${HPA_MARCH:-${1:-native}}"
  if [ "$MARCH" = portable ]; then
    T="$(mktemp -d)"
    if echo 'int main(){return 0;}' > "$T/a.c" \
       && ${CC:-gcc} -march=x86-64-v3 "$T/a.c" -o "$T/a" 2>/dev/null; then
      MARCH=x86-64-v3
    else
      MARCH=haswell
    fi
    rm -rf "$T"
  fi
}

# ---------------------------------------------------------------------------
# hpa_require_avx2: the reference IS the AVX2 tree, and every KAT generator
# calls into it. A host without AVX2 does not produce a wrong answer here, it
# produces SIGILL -- but only after a build that looked fine, so say so early.
# ---------------------------------------------------------------------------
hpa_require_avx2() {
  case "$(uname -m)" in
    x86_64) ;;
    *) echo "FATAL the HAETAE AVX2 reference needs x86_64; this host is $(uname -m)" >&2
       return 1 ;;
  esac
  if ! grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
    echo "FATAL this host reports no AVX2; the reference generator would SIGILL" >&2
    return 1
  fi
}

# ---------------------------------------------------------------------------
# hpa_nvcc: find nvcc. Sets NVCC. CUDA is often installed but not on PATH.
# ---------------------------------------------------------------------------
hpa_nvcc() {
  if [ -n "${NVCC:-}" ]; then return 0; fi
  if command -v nvcc >/dev/null 2>&1; then NVCC=nvcc; return 0; fi
  for c in /usr/local/cuda/bin/nvcc /usr/local/cuda-13/bin/nvcc \
           /usr/local/cuda-12/bin/nvcc /usr/bin/nvcc; do
    if [ -x "$c" ]; then NVCC="$c"; return 0; fi
  done
  return 1
}

# ---------------------------------------------------------------------------
# hpa_gencode [arch list]: probe each architecture and keep the ones this nvcc
# still accepts. Sets GENCODE. Real cubins, not just PTX, so a first launch
# neither pays a JIT stall nor fails on a driver too old to JIT.
#
# The default spans Ampere through Hopper. NVCC_ARCH overrides it, comma- or
# space-separated.
# ---------------------------------------------------------------------------
hpa_gencode() {
  hpa_nvcc || { echo "FATAL no nvcc found; set NVCC" >&2; return 1; }
  local list="${NVCC_ARCH:-${1:-sm_80 sm_86 sm_89 sm_90}}"
  list="$(echo "$list" | tr ',' ' ')"
  local T; T="$(mktemp -d)"
  echo 'int main(){return 0;}' > "$T/p.cu"
  GENCODE=""
  local dropped="" a n
  for a in $list; do
    n="${a#sm_}"
    if "$NVCC" -gencode "arch=compute_${n},code=sm_${n}" "$T/p.cu" -o "$T/p" >/dev/null 2>&1; then
      GENCODE="$GENCODE -gencode arch=compute_${n},code=sm_${n}"
    else
      dropped="$dropped sm_${n}"
    fi
  done
  rm -rf "$T"
  if [ -n "$dropped" ]; then
    echo "[build] NOTE this nvcc rejects:$dropped (dropped)" >&2
  fi
  if [ -z "$GENCODE" ]; then
    echo "FATAL nvcc accepted none of: $list" >&2
    return 1
  fi
}

# ---------------------------------------------------------------------------
# hpa_key [path]: make sure a key exists, generating one if not. Sets KEY.
#
# No key ships with the artifact, deliberately: a KAT is only meaningful on a
# key the reader generated, and a shipped key invites the suspicion that the
# vectors were fitted to it. Any key works -- the properties under test hold
# for all of them.
# ---------------------------------------------------------------------------
hpa_key() {
  KEY="${HPA_KEY:-${1:-$HPA_HERE/bin/hpa.key}}"
  if [ -f "$KEY" ]; then return 0; fi
  local gen="$HPA_HERE/bin/hpa_gpu_collector"
  if [ ! -x "$gen" ]; then
    echo "FATAL no key at $KEY and no way to make one." >&2
    echo "      Build the GPU collector (build_gpu_collector.sh) or the CPU" >&2
    echo "      collector, then run: <collector> keygen $KEY" >&2
    return 1
  fi
  mkdir -p "$(dirname "$KEY")"
  echo "[key] generating a fresh key pair at $KEY"
  "$gen" keygen "$KEY" || return 1
}

# ---------------------------------------------------------------------------
# hpa_pkhash: sha256 of the public key, which is the first HAETAE-260
# HAETAE_CRYPTO_PUBLICKEYBYTES = 2080 bytes of the key file. Sets PKHASH.
# Every statistics file carries it so that pooling two keys' statistics is a
# mechanical error rather than a silent one.
# ---------------------------------------------------------------------------
hpa_pkhash() {
  PKHASH="$("${PYTHON:-python3}" -c \
    "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read(2080)).hexdigest())" \
    "$1")"
}

# ---------------------------------------------------------------------------
# hpa_katwork <name> <need_mb> [explicit-path]: choose, create, size-check and
# lock a KAT working area. Sets WD, and WD_MANAGED (1 when `make clean` can
# reach it, 0 when the caller has pointed it somewhere else).
#
# WHERE the working area lives is a decision, not a detail:
#
#   1. `make clean` can only remove what it can name. A working area under
#      /tmp survives every clean and every fresh checkout, so the KATs pile up
#      gigabytes that nothing in the tree removes and nothing in the tree even
#      mentions. Under gpu/kat_work it is one `make clean` away, and it is
#      visible to whoever is wondering where the disk went.
#   2. /tmp is a RAM disk (tmpfs) on many current distributions and inside
#      most containers. These tests write gigabytes. On such a host that is
#      gigabytes of MEMORY, and the symptom is not a tidy disk-full error but
#      the OOM killer picking off some unrelated process. So the filesystem is
#      probed and a RAM disk is refused up front rather than filled.
#
# HPA_KAT_WORK=<dir> moves the working area elsewhere -- use it when the
# checkout is on a small or slow filesystem. `make clean` cannot reach it
# then; removing it becomes the caller's business. A path passed as the
# script's last argument overrides both and is likewise not cleaned.
# ---------------------------------------------------------------------------
hpa_katwork() {
  local name="$1" need_mb="$2" explicit="${3:-}"
  # WD_MANAGED records whether `make clean` can actually reach what we are
  # about to fill, so that the line printed at the end of a run tells the
  # truth rather than the usual case.
  WD_MANAGED=1
  if [ -n "$explicit" ]; then
    WD="$explicit"; WD_MANAGED=0
  elif [ -n "${HPA_KAT_WORK:-}" ]; then
    WD="$HPA_KAT_WORK/$name"; WD_MANAGED=0
  else
    WD="$HPA_ART/gpu/kat_work/$name"
  fi
  mkdir -p "$WD" || return 1
  case "$(df -PT "$WD" 2>/dev/null | awk 'NR==2{print $2}')" in
    tmpfs|ramfs)
      echo "FATAL $WD is on a RAM disk (tmpfs/ramfs)." >&2
      echo "      This test writes about ${need_mb} MB, which on a RAM disk is" >&2
      echo "      ${need_mb} MB of memory, not of disk. Point HPA_KAT_WORK at a" >&2
      echo "      real filesystem and re-run." >&2
      return 1 ;;
  esac
  local avail
  avail="$(df -Pm "$WD" 2>/dev/null | awk 'NR==2{print $4}')"
  if [ -n "$avail" ] && [ "$avail" -lt "$(( need_mb + 512 ))" ]; then
    echo "FATAL $WD needs about ${need_mb} MB free, and has ${avail} MB." >&2
    echo "      Set HPA_KAT_WORK to a filesystem with room, or ask for fewer" >&2
    echo "      records (first argument)." >&2
    return 1
  fi
  # Two runs sharing a working area would overwrite each other's record files
  # and npz outputs mid-comparison. That does not look like a collision; it
  # looks like the GPU disagreeing with itself or with numpy, which is exactly
  # the kind of "failure" that gets a real result thrown away. The default
  # path is stable on purpose -- it caches an expensive file -- so the answer
  # is to serialise rather than to randomise: hold an exclusive lock on the
  # directory and say so while waiting.
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$WD/.katlock"
    if ! flock -n 9; then
      echo "  another run is using $WD; waiting for it to finish"
      flock 9
    fi
  fi
}

# ---------------------------------------------------------------------------
# hpa_prov <text...>            describe what the data in the working area is
#                               a function of; sets PROV
# hpa_prov_ok <stampfile>       true if the stamp on disk says the same thing
# hpa_prov_write <stampfile>    record it, once the data is complete
#
# Why a stamp rather than a size check. Generated record files are cached in
# the working area because building them costs minutes of signing. Their
# contents are a function of the signing KEY -- and no key ships with the
# artifact, deliberately, so the first run mints one and stores it beside the
# binaries. Removing the build directory therefore throws the key away, and
# the next run mints a different one. A record file signed under the previous
# key is then sitting in the working area at exactly the right size and with
# entirely the wrong contents.
#
# Length cannot tell those apart, and neither can most of the checks: any
# check that compares two accumulators over the SAME cached bytes agrees no
# matter who signed them. The disagreement surfaces only in the one check that
# re-signs with the key in hand, and it surfaces as "the in-process path
# differs from the standalone path" -- a sentence that indicts the accumulator
# when the accumulator is fine, on a test that otherwise passed a week ago.
#
# So cached data is keyed on its provenance. A stamp that does not match the
# run in hand means the data is regenerated, with a line saying why; it is
# never read as though it matched.
# ---------------------------------------------------------------------------
hpa_prov()       { PROV="$*"; }
hpa_prov_ok()    { [ -f "$1" ] && [ "$(cat "$1")" = "$PROV" ]; }
hpa_prov_write() { printf '%s\n' "$PROV" > "$1"; }
