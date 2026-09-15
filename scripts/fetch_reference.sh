#!/usr/bin/env bash
# Fetch the HAETAE reference implementation this artifact builds against.
#
# WHAT IS FETCHED, AND WHY FROM HERE
# The reference implementation is NOT redistributed inside this artifact: it is
# third-party code with its own provenance, and vendoring it would make "we ran
# the unmodified reference" unverifiable.  Instead we clone the public upstream
# at a PINNED commit and apply zero patches.  Everything the artifact adds lives
# outside that tree, in collector/ and gpu/, and is compiled AGAINST it.
#
# The pin matters: the AVX2 trees for HAETAE were present at this commit and
# were removed from upstream later, so a floating HEAD would silently drop the
# default build to the portable implementation.
#
# THE PIN IS CHECKED, NOT MERELY RECORDED
# The claim this whole artifact leans on is "the measurements ran on unmodified
# upstream code at a pinned commit", and until 2026-08-27 that claim rested on a
# script that wrote the commit id to a file nothing ever read back, that pinned
# HAETAE with an abbreviated seven-character sha, and that skipped the fetch
# whenever the destination directory happened to exist.  A tree someone had
# patched, or a tree from a different commit, was therefore accepted with no
# statement either way.  Now:
#
#   * the pin is the full 40-character sha, so it cannot become ambiguous as
#     upstream grows;
#   * every file extracted is hashed and compared against the blob the pinned
#     commit records for it, before anything is built against the tree;
#   * the commit and a sha-256 manifest are recorded in the tree, and are read
#     back on every later run, so "already present" becomes a verified statement
#     instead of an assumption;
#   * a tree this script did not place there -- one supplied through HAETAE_REF,
#     or left over from an older checkout -- is reported as UNVERIFIED in so many
#     words rather than passing silently.
#
# Result layout (REF_DIR, default third_party/haetae-ref):
#   <REF_DIR>/HAETAE2/avx2   HAETAE-120  (HAETAE_MODE=2, d=1)
#   <REF_DIR>/HAETAE3/avx2   HAETAE-180  (HAETAE_MODE=3, d=1)
#   <REF_DIR>/HAETAE5/avx2   HAETAE-260  (HAETAE_MODE=5, d=0)
#   <REF_DIR>/common         shared Keccak/AES/randombytes
# each also with the portable clean/ tree used by the fallback build.
#
# If you already have this tree, skip the download:
#   HAETAE_REF=/path/to/tree make build
# and read the UNVERIFIED notice this prints for it: nothing here can vouch for
# a tree it did not fetch.
set -euo pipefail

UPSTREAM="${HAETAE_UPSTREAM:-https://github.com/kpqc-cryptocraft/KpqClean_ver2.git}"
# Full 40 characters.  An abbreviated sha resolves today and is a coin flip in
# five years' time; it also cannot be compared against a recorded stamp by
# string equality, which is what the re-verification below does.
PIN="${HAETAE_PIN:-0896ebec2441804f13ce2fca9c942f32fc62805c}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REF_DIR="${HAETAE_REF:-$HERE/third_party/haetae-ref}"
SUBTREES="crypto_sign/HAETAE2 crypto_sign/HAETAE3 crypto_sign/HAETAE5 common"

STAMP="$REF_DIR/.pinned-commit"
MANIFEST="$REF_DIR/.pinned-manifest"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# ---------------------------------------------------------------------------
# write_manifest: sha-256 of every file in the tree, so a later run can say
# whether the tree still is what was fetched WITHOUT needing the network or the
# git objects.  The provenance files themselves are excluded, and so are the
# prebuilt *.o that upstream ships and that we delete on the way in -- both are
# stated in the manifest header rather than left to be inferred.
# ---------------------------------------------------------------------------
write_manifest() {
  {
    echo "# sha-256 manifest of the HAETAE reference tree as fetched."
    echo "# commit: $1"
    echo "# upstream: $UPSTREAM"
    echo "# subtrees: $SUBTREES  (crypto_sign/ flattened away)"
    echo "# note: upstream's prebuilt *.o were deleted after extraction, so they"
    echo "#       are absent here by design; nothing links them."
    ( cd "$REF_DIR" && find . -type f \
        ! -name '.pinned-commit' ! -name '.pinned-manifest' \
        -print0 | LC_ALL=C sort -z | xargs -0 sha256sum )
  } > "$MANIFEST"
}

# ---------------------------------------------------------------------------
# check_manifest: re-hash the tree and compare.  Sets MOD/MISSING/EXTRA/TOTAL.
# ---------------------------------------------------------------------------
check_manifest() {
  MOD=0; MISSING=0; EXTRA=0; TOTAL=0; DIFFLIST=""
  local cur="$TMP/cur.sha" want="$TMP/want.sha"
  grep -v '^#' "$MANIFEST" > "$want"
  ( cd "$REF_DIR" && find . -type f \
      ! -name '.pinned-commit' ! -name '.pinned-manifest' \
      -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$cur"
  TOTAL="$(wc -l < "$want")"
  # Compare as "hash  path" lines: a path in one and not the other is a
  # missing or an extra file, and a path in both with a different hash is a
  # modification.  Reported separately because they mean different things.
  awk 'NR==FNR{w[$2]=$1;next}{c[$2]=$1}
       END{for(p in w){ if(!(p in c)) printf "MISSING %s\n", p;
                        else if (c[p]!=w[p]) printf "MODIFIED %s\n", p }
           for(p in c) if(!(p in w)) printf "EXTRA %s\n", p }' \
      "$want" "$cur" > "$TMP/diff.txt"
  MOD="$(grep -c '^MODIFIED ' "$TMP/diff.txt" || true)"
  MISSING="$(grep -c '^MISSING ' "$TMP/diff.txt" || true)"
  EXTRA="$(grep -c '^EXTRA ' "$TMP/diff.txt" || true)"
  DIFFLIST="$TMP/diff.txt"
}

# ---------------------------------------------------------------------------
# The existing-tree branch.  Every path through it says, out loud, what was and
# was not checked.  Silence here is the failure being fixed.
# ---------------------------------------------------------------------------
report_existing() {
  echo "[fetch] HAETAE reference already present at $REF_DIR"
  echo "[fetch] NOT re-fetched.  Delete the directory to force a fresh, verified fetch."
  if [ ! -f "$STAMP" ]; then
    echo "[fetch] *** UNVERIFIED: this tree carries no .pinned-commit stamp, so it"
    echo "[fetch] *** was not put here by this script.  NOTHING has checked that it"
    echo "[fetch] *** is upstream $PIN, unpatched."
    echo "[fetch] *** The paper's claim that the measurements ran on unmodified"
    echo "[fetch] *** upstream code at a pinned commit is not supported by this tree."
    return 0
  fi
  local have; have="$(tr -d ' \t\n\r' < "$STAMP")"
  if [ "$have" != "$PIN" ]; then
    echo "[fetch] FATAL this tree is stamped $have" >&2
    echo "[fetch]       but the pin is         $PIN" >&2
    echo "[fetch]       Delete $REF_DIR and re-run, or set HAETAE_PIN to the" >&2
    echo "[fetch]       commit you mean to build against." >&2
    exit 1
  fi
  if [ ! -f "$MANIFEST" ]; then
    echo "[fetch] *** UNVERIFIED: stamped $PIN but no .pinned-manifest, so the"
    echo "[fetch] *** CONTENTS were not re-checked.  Delete the tree and re-run"
    echo "[fetch] *** to get a tree whose contents can be re-verified offline."
    return 0
  fi
  check_manifest
  if [ "$MOD" = 0 ] && [ "$MISSING" = 0 ] && [ "$EXTRA" = 0 ]; then
    echo "[fetch] verified: $TOTAL files, all byte-identical to upstream $PIN"
    return 0
  fi
  echo "[fetch] FATAL this tree has DRIFTED from upstream $PIN:" >&2
  echo "[fetch]       $MOD modified, $MISSING missing, $EXTRA extra (of $TOTAL)" >&2
  head -20 "$DIFFLIST" | sed 's/^/[fetch]         /' >&2
  [ "$(wc -l < "$DIFFLIST")" -gt 20 ] && echo "[fetch]         ..." >&2
  echo "[fetch]       The artifact must be built against an UNPATCHED reference." >&2
  echo "[fetch]       Delete $REF_DIR and re-run to fetch a clean copy." >&2
  exit 1
}

# ---------------------------------------------------------------------------
# verify_against_pin: every extracted file must hash to the blob the pinned
# commit records.  This is the check that turns "we fetched a pin" from a
# statement about the command we ran into a statement about the bytes on disk.
# Run BEFORE the tree is flattened or the prebuilt objects are deleted, so the
# paths compared are exactly the paths upstream has.
# ---------------------------------------------------------------------------
verify_against_pin() {
  local repo="$1" commit="$2" dest="$3"
  git -C "$repo" ls-tree -r "$commit" -- $SUBTREES \
    | awk -F'\t' '{split($1,a," ");
                   if (a[1]=="100644" || a[1]=="100755") print a[3]"\t"$2}' \
    > "$TMP/blobs.txt"
  local n; n="$(wc -l < "$TMP/blobs.txt")"
  [ "$n" -gt 0 ] || { echo "[fetch] FATAL the pinned commit lists no files under: $SUBTREES" >&2; exit 1; }
  cut -f2 "$TMP/blobs.txt" | sed "s|^|$dest/|" > "$TMP/paths.txt"
  local absent=0 p
  while IFS= read -r p; do [ -f "$p" ] || absent=$((absent+1)); done < "$TMP/paths.txt"
  if [ "$absent" != 0 ]; then
    echo "[fetch] FATAL $absent of $n files the pinned commit lists were not extracted" >&2
    exit 1
  fi
  # One process for the whole tree: git hash-object needs no repository to hash
  # a file, and its output is in input order.
  git hash-object --stdin-paths < "$TMP/paths.txt" > "$TMP/ondisk.txt"
  cut -f1 "$TMP/blobs.txt" > "$TMP/want.txt"
  if ! cmp -s "$TMP/want.txt" "$TMP/ondisk.txt"; then
    echo "[fetch] FATAL the extracted tree does not match commit $commit:" >&2
    paste "$TMP/want.txt" "$TMP/ondisk.txt" "$TMP/blobs.txt" \
      | awk -F'\t' '$1!=$2{print "  " $4 "  want " $1 "  got " $2}' \
      | head -20 | sed 's/^/[fetch]  /' >&2
    exit 1
  fi
  echo "[fetch] verified: $n extracted files hash to the blobs commit $commit records"
}

# ---------------------------------------------------------------------------
if [ -d "$REF_DIR/HAETAE5/avx2" ]; then
  report_existing
else
  echo "[fetch] upstream : $UPSTREAM"
  echo "[fetch] pinned at: $PIN"
  git init -q "$TMP/repo"
  git -C "$TMP/repo" remote add origin "$UPSTREAM"
  # The pinned commit is history, not a branch tip, so a shallow fetch of the ref
  # name will not reach it; deepen until the object is present.
  if ! git -C "$TMP/repo" fetch -q --depth 1 origin "$PIN" 2>/dev/null; then
    echo "[fetch] server refused a by-sha fetch; deepening from the default branch"
    git -C "$TMP/repo" fetch -q --depth 200 origin
  fi
  git -C "$TMP/repo" cat-file -e "$PIN^{commit}" 2>/dev/null || {
    echo "[fetch] FATAL cannot resolve pinned commit $PIN at $UPSTREAM" >&2
    exit 1
  }
  FULL="$(git -C "$TMP/repo" rev-parse "$PIN^{commit}")"
  if [ "$FULL" != "$PIN" ]; then
    # Only reachable when HAETAE_PIN was overridden with something abbreviated
    # or with a tag; say which commit is actually being used.
    echo "[fetch] NOTE  '$PIN' resolves to $FULL; that is the commit used"
  fi

  # Extract into a staging directory, verify it there, and only then move it
  # into place.  An interrupted or failed fetch must not leave a half-tree at
  # $REF_DIR that the next run would report as "already present".
  STAGE="$TMP/stage"
  mkdir -p "$STAGE"
  git -C "$TMP/repo" archive "$FULL" $SUBTREES | tar x -C "$STAGE"
  verify_against_pin "$TMP/repo" "$FULL" "$STAGE"

  # Flatten crypto_sign/ away so the build's include paths stay short and stable.
  mv "$STAGE"/crypto_sign/HAETAE2 "$STAGE"/crypto_sign/HAETAE3 \
     "$STAGE"/crypto_sign/HAETAE5 "$STAGE"/
  rmdir "$STAGE/crypto_sign" 2>/dev/null || true
  # Upstream ships prebuilt .o files in the tarball; drop them so nothing stale is
  # ever linked in place of a freshly compiled object.  They were included in the
  # verification above, so this happens after it, not before.
  NOBJ="$(find "$STAGE" -name '*.o' | wc -l)"
  find "$STAGE" -name '*.o' -delete
  echo "[fetch] removed $NOBJ prebuilt *.o shipped in the upstream tree"

  mkdir -p "$(dirname "$REF_DIR")"
  rm -rf "$REF_DIR"
  mv "$STAGE" "$REF_DIR"
  printf '%s\n' "$FULL" > "$STAMP"
  write_manifest "$FULL"
  echo "[fetch] recorded $(grep -vc '^#' "$MANIFEST") files in $(basename "$MANIFEST")"
  echo "[fetch] reference ready at $REF_DIR"
fi

# ---------------------------------------------------------------------------
# ML-DSA reference, used only by the fold enumeration's compiled cross-check
# arm (analysis/fold.py).  That arm compiles the reference rounding routine and
# compares it against our transcription over every residue.
#
# ABSENT AND DRIFTED ARE TWO STATES AND DO NOT SHARE AN EXIT CODE
# This tree is OPTIONAL.  Without it the enumeration still runs and reports the
# compiled arm as SKIPPED rather than as verified -- which is the honest
# reading -- so a failure to FETCH is allowed and keeps exit 0.  Until
# 2026-09-06 the same branch also swallowed a tree that was present and
# MODIFIED: it printed UNVERIFIED, named the path, and still exited 0, so "we
# could not get it" and "we got it and someone has patched it" arrived as one
# outcome.  They are not one outcome.  ML-DSA is this work's negative control,
# and this arm is what turns "our transcription reads 0 on ML-DSA" into a
# statement about reference C rather than about our own numpy; a patched tree
# feeding it has to go red where the drift is found, not one target later.
#
#   absent, or unfetchable ...  exit 0, and the arm reports SKIPPED downstream
#   present and drifted .....  FATAL, exit 1, naming what drifted
#
# Drift is either of the two ways this tree can fail to be the pinned upstream:
# a different commit, or the pinned commit with local edits.  Both are fatal,
# for the reason the HAETAE side's stamp mismatch and manifest mismatch are:
# the arm would compile something that is not the reference this work names.
# To build against a different commit deliberately, set DILITHIUM_PIN to it.
#
# This one IS a git working tree, so it needs no manifest of its own: git can be
# asked directly what commit it is at and whether anything has been edited.  It
# is asked, on every run, for the same reason the HAETAE tree is.
DIL_DIR="${DILITHIUM_REF_ROOT:-$HERE/third_party/dilithium}"
DIL_UPSTREAM="${DILITHIUM_UPSTREAM:-https://github.com/pq-crystals/dilithium.git}"
DIL_PIN="${DILITHIUM_PIN:-d35ba3fe5449bee3e6d43e1f296c3ca818bd36be}"

# Printed by both fatal branches: the way out, and the fact that deleting the
# tree is not a workaround but the other legitimate state.
dil_drift_tail() {
  echo "[fetch]       ML-DSA is this work's negative control, and the fold" >&2
  echo "[fetch]       cross-check arm compiles ref/rounding.c out of this tree." >&2
  echo "[fetch]       Delete $DIL_DIR and re-run to fetch a clean copy, or set" >&2
  echo "[fetch]       DILITHIUM_PIN to the commit you mean to build against." >&2
  echo "[fetch]       Deleting it is also how to reach the ALLOWED state: with" >&2
  echo "[fetch]       no tree at all the enumeration reports the arm as SKIPPED" >&2
  echo "[fetch]       and this script exits 0.  That is absence, and absence is" >&2
  echo "[fetch]       honest; a drifted tree is not." >&2
}

if [ -d "$DIL_DIR/ref" ]; then
  echo "[fetch] ML-DSA reference already present at $DIL_DIR; NOT re-fetched"
  if [ ! -d "$DIL_DIR/.git" ]; then
    # A third state, and it is neither of the two above: a tree is present and
    # nothing here can say whether it drifted.  Reported loudly and NOT made
    # fatal, which is the same contract the HAETAE side gives a tree supplied
    # through HAETAE_REF -- this script does not vouch for a tree it did not
    # fetch.  The absence of evidence is printed as the absence of evidence,
    # and in particular not as either verdict.
    echo "[fetch] *** UNVERIFIED: $DIL_DIR is not a git working tree, so nothing"
    echo "[fetch] *** here can check it is $DIL_PIN unpatched.  This is NOT a"
    echo "[fetch] *** finding that it is unmodified; it is the absence of one,"
    echo "[fetch] *** and it is neither the ABSENT nor the DRIFTED state below."
    echo "[fetch] *** Delete it and re-run to get a tree whose state IS checkable."
  else
    DIL_HEAD="$(git -C "$DIL_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    # Our own .pinned-commit stamp lives inside this working tree, so it is
    # excluded from git's view of it (below, at fetch time, and here for a tree
    # fetched by an older version of this script).  Counting our own file as a
    # local modification would make this notice cry wolf on every clean tree --
    # a check that always fires is a check nobody reads.
    grep -qxF '.pinned-commit' "$DIL_DIR/.git/info/exclude" 2>/dev/null \
      || printf '%s\n' '.pinned-commit' >> "$DIL_DIR/.git/info/exclude" 2>/dev/null || true
    # Split the porcelain rather than counting lines, so the message can name
    # WHAT it caught: an edited or deleted tracked file is not the same evidence
    # as a stray untracked one, though both mean this is no longer the upstream
    # tree (the HAETAE side likewise counts EXTRA files as drift).
    DIL_PORC="$TMP/dil_status.txt"
    git -C "$DIL_DIR" status --porcelain > "$DIL_PORC" 2>/dev/null || true
    DIL_EDIT="$(grep -cv '^??' "$DIL_PORC" || true)"
    DIL_XTRA="$(grep -c '^??' "$DIL_PORC" || true)"
    DIL_DIRTY=$((DIL_EDIT + DIL_XTRA))
    if [ "$DIL_HEAD" != "$DIL_PIN" ]; then
      echo "[fetch] FATAL the ML-DSA reference has DRIFTED: wrong commit." >&2
      echo "[fetch]       $DIL_DIR is at $DIL_HEAD" >&2
      echo "[fetch]       but the pin is    $DIL_PIN" >&2
      echo "[fetch]       This is DRIFT, not absence: the tree is present and" >&2
      echo "[fetch]       would be compiled against." >&2
      dil_drift_tail
      exit 1
    fi
    if [ "$DIL_DIRTY" != 0 ]; then
      echo "[fetch] FATAL the ML-DSA reference has DRIFTED: local modifications." >&2
      echo "[fetch]       $DIL_DIR is at the pin $DIL_PIN, but carries" >&2
      echo "[fetch]       $DIL_EDIT modified or deleted tracked path(s) and" >&2
      echo "[fetch]       $DIL_XTRA untracked path(s):" >&2
      head -10 "$DIL_PORC" | sed 's/^/[fetch]         /' >&2
      if [ "$DIL_DIRTY" -gt 10 ]; then echo "[fetch]         ..." >&2; fi
      echo "[fetch]       This is DRIFT, not absence: the tree is present and" >&2
      echo "[fetch]       would be compiled against." >&2
      dil_drift_tail
      exit 1
    fi
    echo "[fetch] verified: at $DIL_PIN with no local modifications"
  fi
else
  echo "[fetch] ML-DSA reference (for the fold cross-check arm)"
  if git clone -q --filter=blob:none --no-checkout "$DIL_UPSTREAM" "$DIL_DIR" 2>/dev/null \
     && git -C "$DIL_DIR" fetch -q --depth 1 origin "$DIL_PIN" 2>/dev/null \
     && git -C "$DIL_DIR" checkout -q "$DIL_PIN" 2>/dev/null; then
    printf '%s\n' '.pinned-commit' >> "$DIL_DIR/.git/info/exclude"
    printf '%s\n' "$DIL_PIN" > "$DIL_DIR/.pinned-commit"
    DIL_HEAD="$(git -C "$DIL_DIR" rev-parse HEAD)"
    if [ "$DIL_HEAD" != "$DIL_PIN" ]; then
      echo "[fetch] FATAL ML-DSA checkout is at $DIL_HEAD, not $DIL_PIN" >&2
      exit 1
    fi
    echo "[fetch] ML-DSA reference ready at $DIL_DIR (verified at $DIL_PIN)"
  else
    rm -rf "$DIL_DIR"
    echo "[fetch] NOTE ABSENT: could not fetch the ML-DSA reference; the fold"
    echo "[fetch]      enumeration will report its compiled arm as SKIPPED."
    echo "[fetch]      This is the allowed state for this OPTIONAL tree, and it"
    echo "[fetch]      is why this script still exits 0.  It is NOT the same as"
    echo "[fetch]      a tree that is present and drifted, which is fatal above."
  fi
fi
echo "[fetch] NOTE this tree is third-party and is never patched by this artifact."
