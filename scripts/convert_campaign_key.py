"""Convert one campaign's aggregate and key container into the shipped form.

WHY THIS EXISTS
---------------
The campaigns wrote their aggregates in their own collector's format, and their
ground truth inside a key container that also holds the packed public key.  The
files under `data/campaign/` are neither of those things: they are a reduced,
de-identified form carrying only what this pipeline reads.  This script is that
reduction, and it ships for the same reason `convert_legacy_parts.py` does --
so that a reader can see exactly what was dropped, what was added, and what was
merely copied, instead of taking a converted file on trust.

WHAT IS DROPPED, AND WHY IT HAS TO BE
-------------------------------------
A campaign aggregate carries per-collector provenance: the names of the machines
that produced each part, their counts, their band totals and the build stamp of
the binary that wrote them.  Those name our collection sites, including one
operated by a third party, so they do not ship.  The output therefore carries a
single neutral provenance label over the whole aggregate, which is the shape the
other shipped aggregates already have.

Nothing checkable is lost with them.  The label is forensic: `analysis/stats.py`
reads it only to sum a per-label ledger and to refuse self-test data, and no
recovery reads it at all.  The bands themselves -- which ARE the input to the
disjointness invariant -- ship in full, one interval per collected range, so
invariant 3 is checkable on the output exactly as it was on the input.

WHAT IS ADDED, AND WHAT IS ONLY COPIED
--------------------------------------
Added: the parameter set's own `mode`, and a one-entry provenance ledger built
from the label below.  Both are derived from what is already here, and neither
can carry anything the input had.  The public-key hash is RECOMPUTED from the key
handed in on the command line, with this artifact's own `pk.pkhash_of`, and the
conversion REFUSES if the recomputed hash disagrees with the one the input
declares.  That is a check, not a repair: a disagreement means the aggregate and
the key are not the same key, and a converter that silently overwrote the field
would have manufactured agreement.

Copied: the sufficient statistics, the count, the dimensions, the bands and the
number of files the input says it summed.  The output is built field by field
from those, never by copying an input header wholesale, so a field this script
does not name cannot travel.

The output is then LOADED BACK with `analysis/stats.py` before this script
reports success, so a file the shipped pipeline would refuse is never left
behind as though it had converted.

THE TRUTH HALF
--------------
The key container holds the packed public key AND the secret vectors.  Only the
secret vectors leave it, into their own file beside the statistics, with the
public-key hash so that a reader can tell which key they belong to.  The
container holds no key-generation seed -- the campaign's own key generation
writes that elsewhere and this script never reads it -- so the shipped truth is
the answer to this one recovery and not the means to regenerate the key.

The container's own copy of the packed public key is compared byte for byte with
the key file handed in, which is a stronger check than the hash agreement above:
it establishes that the vectors written out belong to the key whose statistics
ship beside them.  The coefficients are then range-checked against the parameter
set's legal alphabets before anything is written, because a truth file outside
the alphabet would make every monitoring readout downstream meaningless.

    python3 scripts/convert_campaign_key.py --pk KEY.pk --agg IN.npz \
        --meta KEY.meta --out-stats OUT.npz --out-truth TRUTH.npz

Exit 0 converted, 1 an input was rejected or disagreed, 2 nothing could be read.
"""

import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "analysis"))

import params as params_mod          # noqa: E402  (path set above)
import pk as pk_mod                  # noqa: E402
import stats as stats_mod            # noqa: E402

TAG = "[convert]"
EXIT_OK, EXIT_REJECTED, EXIT_CANNOT_READ = 0, 1, 2

# The format string the shipped aggregates carry, taken from the module that
# reads them rather than written out again here.
AGG_FMT = stats_mod.AGG_FMT

# Every field the output carries.  A field not in one of these lists has no path
# into the result, which is the property the docstring claims.
SUM_KEYS = tuple(stats_mod.SUM_KEYS)


class ConvertError(Exception):
    """An input was read and disagrees with another input.  A verdict."""


class CannotRead(Exception):
    """An input could not be read at all.  NOT a verdict about the data."""


def read_bytes(path, what):
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
    except OSError as e:
        raise CannotRead("%s (%s): %s" % (path, what, e))
    if not blob:
        raise CannotRead("%s (%s): present but EMPTY, which is not the same as "
                         "absent" % (path, what))
    return blob


def read_key_meta(path, ps, pk_bytes):
    """(s1, s2) from a key container, checked against the packed key beside it.

    The container's layout is five little-endian uint32 -- N, K, L, M and the
    packed public-key length -- then the packed key, then s1 as M*N int32, then
    s2 as K*N int32.  It is read here with the length it declares rather than
    with a length derived a second time from the parameter set, so a container
    that disagrees with its own header is caught by the read itself.
    """
    blob = read_bytes(path, "key container")
    if len(blob) < 20:
        raise ConvertError("%s: %d bytes, too short to hold even the header"
                           % (path, len(blob)))
    N, K, L, M, pkb = (int(x) for x in np.frombuffer(blob[:20], dtype=np.uint32))
    if (N, K, L, M) != ps.dims:
        raise ConvertError(
            "%s: container is N=%d K=%d L=%d M=%d, but the statistics are %s "
            "(N=%d K=%d L=%d M=%d). These are not the same parameter set."
            % (path, N, K, L, M, ps.name, ps.N, ps.K, ps.L, ps.M))
    want = 20 + pkb + 4 * M * N + 4 * K * N
    if len(blob) != want:
        raise ConvertError(
            "%s: header declares a %d-byte key and %s dimensions, so the "
            "container should be %d bytes; it is %d."
            % (path, pkb, ps.name, want, len(blob)))
    held = blob[20:20 + pkb]
    if held != pk_bytes:
        raise ConvertError(
            "%s: the public key INSIDE the container is not the key file handed "
            "in (%s vs %s). The secret vectors in this container belong to a "
            "different key and must not be shipped beside these statistics."
            % (path, pk_mod.pkhash_of(held)[:16], pk_mod.pkhash_of(pk_bytes)[:16]))
    off = 20 + pkb
    s1 = np.frombuffer(blob[off:off + 4 * M * N],
                       dtype=np.int32).reshape(M, N).astype(np.int64)
    off += 4 * M * N
    s2 = np.frombuffer(blob[off:off + 4 * K * N],
                       dtype=np.int32).reshape(K, N).astype(np.int64)
    return s1, s2


def check_alphabets(ps, s1, s2):
    """Refuse truth vectors that fall outside the parameter set's alphabets."""
    for name, vec, clip in (("s1", s1, ps.s1_clip), ("s2", s2, ps.s2_clip)):
        worst = int(np.abs(vec).max()) if vec.size else 0
        if worst > clip:
            raise ConvertError(
                "%s truth has a coefficient of magnitude %d, but %s allows at "
                "most %d at d=%d. Either the container is not this parameter "
                "set's, or it is not ground truth."
                % (name, worst, ps.name, clip, ps.d))


# A provenance label is the ONE free-text field that reaches a shipped file, so
# it is the one place an identifier could walk in behind the conversion that
# exists to keep identifiers out.  The shape is deliberately narrower than
# anything a machine, an account or a path can be spelled as.
LABEL_RE = re.compile(r"^[a-z][a-z0-9_]{0,15}$")


def check_label(label):
    """Refuse a provenance label that could name something, or mark self-test."""
    if not LABEL_RE.match(label):
        raise ConvertError(
            "provenance label %r is not of the form %s. That form is narrower "
            "than any site, host, account or path can be written as, which is "
            "the point: this is the only free text that reaches a shipped file."
            % (label, LABEL_RE.pattern))
    if label == stats_mod.SELFTEST_LABEL:
        raise ConvertError(
            "provenance label %r marks SELF-TEST data, which the loader refuses "
            "to sum into any result. A file written under it could never be "
            "used." % label)


def check_shapes(ps, d, path):
    """Refuse statistics whose arrays are not this parameter set's shapes.

    Without this the conversion is happy to write a file that `stats.load_part`
    then refuses -- which reports the defect one step too late, in the shipped
    tree rather than in the conversion.
    """
    for k in stats_mod.SUM_KEYS_C:
        got = np.asarray(d[k]).shape
        if got != (ps.nch, ps.N):
            raise ConvertError("%s: %s has shape %s, expected %s for %s"
                               % (path, k, got, (ps.nch, ps.N), ps.name))
    for k in stats_mod.SUM_KEYS_F:
        got = np.asarray(d[k]).shape
        if got != (ps.N,):
            raise ConvertError("%s: %s has shape %s, expected (%d,) for %s"
                               % (path, k, got, ps.N, ps.name))
    for k in stats_mod.SUM_KEYS_S:
        if np.asarray(d[k]).size != 1:
            raise ConvertError("%s: %s is not a scalar" % (path, k))


def remove(paths):
    """Undo a partial write, so the refusal message stays true."""
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            sys.stderr.write("%s could not remove the partial output %s; it is "
                             "NOT this run's result.\n" % (TAG, p))


def refuse_existing(path, what):
    """Never write over a file that is already there.

    A rejection prints "Nothing was written", and that sentence is only honest
    if a stale file of the same name cannot be sitting beside it reading as this
    run's output.
    """
    if os.path.exists(path):
        raise ConvertError(
            "%s already exists (%s). This script never overwrites: a refusal "
            "that leaves an older file in place would be read as its output."
            % (path, what))


def convert_aggregate(path, pk_bytes, label):
    """The shipped aggregate, built field by field from a campaign aggregate."""
    try:
        d = np.load(path, allow_pickle=False)
    except Exception as e:
        raise CannotRead("%s (aggregate): cannot load (%s)" % (path, e))

    for k in tuple(SUM_KEYS) + ("cnt", "N", "K", "L", "M", "pkhash",
                                "bands_lo", "bands_hi"):
        if k not in d.files:
            raise ConvertError("%s: aggregate carries no %r" % (path, k))

    ps = params_mod.by_dims(int(d["N"]), int(d["K"]), int(d["L"]), int(d["M"]))
    check_shapes(ps, d, path)
    cnt = int(d["cnt"])
    if cnt <= 0:
        raise ConvertError("%s: count is %d" % (path, cnt))

    # The hash is RECOMPUTED from the key file and CHECKED against the input's,
    # never taken from the input.  See the docstring.
    declared = str(np.asarray(d["pkhash"]).item())
    computed = pk_mod.pkhash_of(pk_bytes)
    if declared != computed:
        raise ConvertError(
            "%s: the aggregate declares key %s... but the key file hashes to "
            "%s.... These statistics were not collected under that key."
            % (path, declared[:16], computed[:16]))

    lo = np.asarray(d["bands_lo"]).astype(np.uint64).ravel()
    hi = np.asarray(d["bands_hi"]).astype(np.uint64).ravel()
    if lo.shape != hi.shape:
        raise ConvertError("%s: %d band lower edges and %d upper edges"
                           % (path, lo.size, hi.size))
    width = sum(int(b) - int(a) for a, b in zip(lo, hi))
    if width != cnt:
        raise ConvertError(
            "%s: band widths sum to %d but the count is %d. The band list and "
            "the statistics disagree, so neither can be trusted."
            % (path, width, cnt))
    # Disjointness is decided here with the same routine the loader uses, so a
    # file that would be refused downstream is refused before it is written.
    stats_mod.check_disjoint([int(x) for x in lo], [int(x) for x in hi],
                             what=path)

    out = {}
    for k in SUM_KEYS:
        out[k] = np.asarray(d[k])
    out.update(
        N=np.int64(ps.N), K=np.int64(ps.K), L=np.int64(ps.L), M=np.int64(ps.M),
        mode=np.int64(ps.mode), cnt=np.int64(cnt), fmt=AGG_FMT,
        pkhash=computed, bands_lo=lo, bands_hi=hi,
        by_label_names=np.array([label]),
        by_label_cnts=np.array([cnt], dtype=np.int64),
        by_label_nbands=np.array([lo.size], dtype=np.int64),
        nfiles=np.int64(int(d["nfiles"]) if "nfiles" in d.files else 1),
    )
    return ps, out, lo.size


def main():
    ap = argparse.ArgumentParser(
        description="Reduce one campaign's aggregate and key container to the "
                    "shipped, de-identified form.")
    ap.add_argument("--pk", required=True, help="packed public key")
    ap.add_argument("--agg", required=True, help="campaign aggregate .npz")
    ap.add_argument("--meta", required=True, help="key container holding truth")
    ap.add_argument("--out-stats", required=True)
    ap.add_argument("--out-truth", required=True)
    ap.add_argument("--label", default="unknown",
                    help="the single provenance label the output carries "
                         "(default: unknown, as the other shipped aggregates)")
    args = ap.parse_args()

    # EVERYTHING IS DECIDED BEFORE ANYTHING IS WRITTEN, and the two files are
    # written together or not at all.  A run that wrote the statistics and then
    # failed on the truth would leave a shipped-looking aggregate with no truth
    # beside it, and the message on the way out would say nothing was written.
    written = []
    try:
        check_label(args.label)
        refuse_existing(args.out_stats, "statistics")
        refuse_existing(args.out_truth, "truth")
        pk_bytes = read_bytes(args.pk, "public key")
        ps_key = params_mod.by_pk_bytes(len(pk_bytes))
        ps, out, nbands = convert_aggregate(args.agg, pk_bytes, args.label)
        if ps is not ps_key:
            raise ConvertError(
                "the key file is %d bytes, which is %s, but the aggregate is %s"
                % (len(pk_bytes), ps_key.name, ps.name))
        s1, s2 = read_key_meta(args.meta, ps, pk_bytes)
        check_alphabets(ps, s1, s2)

        stats_mod.atomic_savez(args.out_stats, out)
        written.append(args.out_stats)
        stats_mod.atomic_savez(args.out_truth, dict(
            s1_true=s1.astype(np.int8), s2_true=s2.astype(np.int8),
            pkhash=pk_mod.pkhash_of(pk_bytes), level=ps.name))
        written.append(args.out_truth)

        # READ THE RESULT BACK WITH THE LOADER THAT WILL READ IT IN THE SHIPPED
        # TREE.  A conversion that reports success on a file the pipeline then
        # refuses has moved the defect downstream, into the published copy.
        back = stats_mod.load_part(args.out_stats, expect_params=ps,
                                   expect_pkhash=pk_mod.pkhash_of(pk_bytes))
        stats_mod.check_disjoint(back.bands_lo, back.bands_hi,
                                 what=args.out_stats)
        s1b, s2b, hb = pk_mod.read_truth_npz(args.out_truth)
        if hb != pk_mod.pkhash_of(pk_bytes) or not (
                np.array_equal(s1b, s1) and np.array_equal(s2b, s2)):
            raise ConvertError("%s: read back as a different key or different "
                               "vectors than were written" % args.out_truth)
    except OSError as e:
        # A write that fails half way is the one case where a partial file can
        # exist; it is removed before the message that says none does.
        remove(written)
        sys.stderr.write("%s CANNOT WRITE: %s\n" % (TAG, e))
        sys.stderr.write("%s Nothing was left behind.\n" % TAG)
        return EXIT_CANNOT_READ
    except CannotRead as e:
        remove(written)
        sys.stderr.write("%s CANNOT READ %s\n" % (TAG, e))
        sys.stderr.write("%s Nothing was written. This is NOT a verdict about "
                         "the data.\n" % TAG)
        return EXIT_CANNOT_READ
    except (ConvertError, params_mod.ParamError, stats_mod.StatsError) as e:
        remove(written)
        sys.stderr.write("%s REJECTED: %s\n" % (TAG, e))
        sys.stderr.write("%s Nothing was written.\n" % TAG)
        return EXIT_REJECTED

    print("%s %s, key %s..." % (TAG, ps.name, pk_mod.pkhash_of(pk_bytes)[:8]))
    print("%s   statistics -> %s  (cnt=%d, %d bands, label %r)"
          % (TAG, args.out_stats, int(out["cnt"]), nbands, args.label))
    print("%s   truth      -> %s  (s1 %s, s2 %s, int8)"
          % (TAG, args.out_truth, s1.shape, s2.shape))
    print("%s the per-collector provenance of the input did not travel; the "
          "bands did, in full." % TAG)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
