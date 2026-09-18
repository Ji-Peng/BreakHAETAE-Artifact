#!/usr/bin/env bash
# Generate a FRESH demonstration key pair with the reference implementation and
# split it into the two files `analysis/verify.py` takes.
#
# WHY THIS SCRIPT EXISTS, AND WHAT IT IS NOT FOR
# The artifact ships two demonstration key pairs -- one per public-key format --
# so that the certificate verifier has something to point at.  Those two were
# produced by running exactly this script; it is here so that a reader can
# generate their own instead of taking ours on trust, and confirm that the
# verifier behaves the same way on a key we never saw.
#
# The keys this produces are THROWAWAY.  Their secret half is published on
# purpose, because a key whose only job is to exercise a checker has nothing to
# protect.  They are NOT the keys the paper recovers, and no file this script
# writes has anything to do with the campaigns: `data/campaign/` carries the
# four campaign public keys, their sufficient statistics and their secret
# vectors, which is a separate directory with its own README.  See
# data/README.md.
#
# Usage:  scripts/make_demo_key.sh <2|3|5> <output directory> [basename]
#
#   2 = HAETAE-120 (d=1)   3 = HAETAE-180 (d=1)   5 = HAETAE-260 (d=0)
#
# Writes <basename>.pk  -- the raw packed public key, exactly the bytes the
#                          reference implementation packs, no header
#        <basename>.cert.npz -- the secret vectors s1 and s2 in the layout
#                          `merge.py --recovered` writes a certificate in
# and then runs the verifier over the pair, so the script fails loudly if what
# it just produced does not certify.
set -euo pipefail

MODE="${1:-}"
OUTDIR="${2:-}"
if [ -z "$MODE" ] || [ -z "$OUTDIR" ]; then
  sed -n '25,29p' "$0" >&2
  exit 2
fi
case "$MODE" in
  2) DEFBASE=haetae120_d1 ;;
  3) DEFBASE=haetae180_d1 ;;
  5) DEFBASE=haetae260_d0 ;;
  *) echo "[demokey] FATAL mode must be 2, 3 or 5 (got '$MODE')" >&2; exit 2 ;;
esac
BASE="${3:-$DEFBASE}"

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
COLL="$HERE/collector/bin/collector"

mkdir -p "$OUTDIR"

# The collector binary is parameter-set specific, so rebuild for this mode.
# `collector keygen` is the reference implementation's own crypto_sign_keypair,
# called on a pristine, unpatched reference tree; the key material is whatever
# the reference's randombytes produced on this run.
echo "[demokey] building the collector for mode $MODE"
HPA_MODE="$MODE" bash "$HERE/collector/build.sh" >/dev/null
test -x "$COLL" || { echo "[demokey] FATAL collector was not built" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
echo "[demokey] generating a fresh key pair"
"$COLL" keygen "$WORK/k" >/dev/null

# Split the key container into exactly the two files the verifier reads.  The
# container's header is dropped: `--pk` is meant to accept the bare packed key a
# third party would actually be handed, and dropping the header is what proves
# the verifier identifies the parameter set from the key's own length.
$PY - "$WORK/k.meta" "$OUTDIR/$BASE.pk" "$OUTDIR/$BASE.cert.npz" <<'EOF'
import hashlib, struct, sys
import numpy as np

meta, pkout, certout = sys.argv[1:4]
with open(meta, "rb") as f:
    N, K, L, M, pkb = struct.unpack("<5I", f.read(20))
    pk = f.read(pkb)
    s1 = np.frombuffer(f.read(M * N * 4), dtype=np.int32).reshape(M, N)
    s2 = np.frombuffer(f.read(K * N * 4), dtype=np.int32).reshape(K, N)
assert len(pk) == pkb, "short public key in %s" % meta
with open(pkout, "wb") as f:
    f.write(pk)
# int8 is exact for both alphabets ({-1,0,1} and {-2,...,2}) and keeps the file
# small; verify.py widens whatever it finds to int64 before using it.
np.savez_compressed(certout, s1=s1.astype(np.int8), s2=s2.astype(np.int8))
print("[demokey] public key  %s  %d bytes  SHA-256 %s"
      % (pkout, pkb, hashlib.sha256(pk).hexdigest()[:16]))
print("[demokey] certificate %s  s1%s s2%s" % (certout, s1.shape, s2.shape))
EOF

echo "[demokey] verifying the pair that was just written"
$PY "$HERE/analysis/verify.py" --pk "$OUTDIR/$BASE.pk" --candidate "$OUTDIR/$BASE.cert.npz"
