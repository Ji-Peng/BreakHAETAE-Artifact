"""Sum pre-format campaign part files into one aggregate this pipeline accepts.

WHY THIS EXISTS
---------------
One of the three campaign statistics sets shipped under `data/campaign/stats/`
was written by a collector older than the file format the rest of this pipeline
reads.  Those parts carry the sufficient statistics and the signature count and
nothing else: no public-key hash, and no message band.  `analysis/stats.py`
refuses them on sight, and correctly -- both refusals name an invariant it
cannot check on such a file.

This script is the one-time conversion that produced the shipped aggregate.  It
ships so that the conversion is readable rather than asserted: a reader who has
the original parts can re-run it and compare, and a reader who does not can at
least see exactly what was added to the data and what was not.

WHAT IT ADDS, AND WHAT IT CANNOT
--------------------------------
The public-key hash is ADDED, and it is not a transcription: it is computed here
from a packed public key handed in on the command line, with this artifact's own
`pk.pkhash_of`, which is the same routine `merge.py` uses to decide invariant 1.
So invariant 1 becomes checkable for the converted file, and it becomes
checkable against a key the reader holds.

The message bands are NOT added, because they were never recorded.  Invariant 3
-- that the summed parts cover pairwise disjoint sets of signatures -- therefore
cannot be re-verified for this key, at all, by anyone.  It is not weakened here;
the metadata that would decide it does not exist.  For these signatures
disjointness rests on the operating discipline of the campaign that collected
them, which is a claim about how the collection was run and not a property of
the file.  The paper says as much in its conditions ledger.

Rather than leave that gap silent, the output DECLARES it, in the header field
`bands_absent_cnt`, and `analysis/stats.py` refuses the file unless the reader
passes `--allow-legacy-bands`, which prints the gap on stderr at every load and
every merge.  An aggregate that quietly carried an empty band list would have
been accepted by a check that had nothing to look at -- the vacuous-invariant
trap this artifact's README names -- so the absence is data here, not silence.

NOTHING IDENTIFYING IS CARRIED OVER
-----------------------------------
The output is built field by field from the statistics and the parameter set,
never by copying an input's header wholesale.  Per-site names and counts, host
names, directory names and provenance labels are not read and have no path into
the result; `--label` sets the single provenance label the output carries, and
it defaults to a neutral one.

    python3 scripts/convert_legacy_parts.py --pk PUBLIC_KEY --out AGG.npz DIR...

Exit 0 converted, 1 an input was rejected or disagreed, 2 nothing could be read.
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "analysis"))

import merge as merge_mod          # noqa: E402
import params as params_mod        # noqa: E402
import pk as pk_mod                # noqa: E402
import stats as stats_mod          # noqa: E402

TAG = "[convert]"

# Exactly the fields a legacy part carries.  Anything else in one of these files
# is unexpected, and is reported rather than ignored: a field this script does
# not know about might be the site name it is this script's job not to ship.
LEGACY_FIELDS = set(stats_mod.SUM_KEYS) | {"cnt", "N", "K", "L", "M"}

EXIT_OK, EXIT_BAD, EXIT_NOREAD = 0, 1, 2


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Sum pre-format part files into one aggregate")
    p.add_argument("workdirs", nargs="+",
                   help="directories (searched recursively) of legacy *.npz")
    p.add_argument("--pk", required=True,
                   help="the packed public key, or a key container of which "
                        "ONLY the public half is read. Its hash is COMPUTED "
                        "here and written into the output.")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="campaign",
                   help="the one provenance label the output carries. No input "
                        "label is read; there are none to read.")
    p.add_argument("--expect-cnt", type=int, default=None,
                   help="refuse to write unless the summed count is exactly "
                        "this. Use it to pin the conversion to a known state.")
    args = p.parse_args(argv)

    try:
        ps, pk_bytes = merge_mod.load_public_key(args.pk)
    except (OSError, ValueError) as e:
        sys.stderr.write("%s CANNOT READ the public key %s: %s\n"
                         % (TAG, args.pk, e))
        return EXIT_NOREAD
    pkhash = pk_mod.pkhash_of(pk_bytes)
    print("%s target %s, public key %d bytes, SHA-256 %s"
          % (TAG, ps.name, len(pk_bytes), pkhash[:16]))

    files = []
    for w in args.workdirs:
        if os.path.isdir(w):
            files += sorted(glob.glob(os.path.join(w, "**", "*.npz"),
                                      recursive=True))
        else:
            files += sorted(glob.glob(w))
    files = sorted(set(os.path.realpath(f) for f in files))
    if not files:
        sys.stderr.write("%s CANNOT READ: no *.npz under %s\n"
                         % (TAG, args.workdirs))
        return EXIT_NOREAD

    out = stats_mod.Stats(ps, pkhash=pkhash)
    out.arrays = dict((k, np.zeros((ps.nch, ps.N), dtype=np.complex128))
                      for k in stats_mod.SUM_KEYS_C)
    out.arrays.update(dict((k, np.zeros(ps.N, dtype=np.float64))
                           for k in stats_mod.SUM_KEYS_F))
    out.scalars = dict((k, 0.0) for k in stats_mod.SUM_KEYS_S)

    surprises = set()
    for f in files:
        try:
            d = np.load(f, allow_pickle=False)
        except Exception as e:
            sys.stderr.write("%s FATAL %s: cannot load (%s)\n" % (TAG, f, e))
            return EXIT_BAD
        have = set(d.files)
        missing = sorted(LEGACY_FIELDS - have)
        if missing:
            sys.stderr.write("%s FATAL %s: not a legacy part (missing %s)\n"
                             % (TAG, f, ", ".join(missing)))
            return EXIT_BAD
        surprises |= (have - LEGACY_FIELDS)
        dims = (int(d["N"]), int(d["K"]), int(d["L"]), int(d["M"]))
        if dims != ps.dims:
            sys.stderr.write(
                "%s FATAL %s: (N,K,L,M) = %s, but the public key is %s = %s. "
                "Statistics from two levels must never be summed.\n"
                % (TAG, f, dims, ps.name, ps.dims))
            return EXIT_BAD
        c = int(d["cnt"])
        if c < 0:
            sys.stderr.write("%s FATAL %s: negative count %d\n" % (TAG, f, c))
            return EXIT_BAD
        for k in stats_mod.SUM_KEYS_C:
            a = np.asarray(d[k])
            if a.shape != (ps.nch, ps.N):
                sys.stderr.write("%s FATAL %s: %s has shape %s, expected %s\n"
                                 % (TAG, f, k, a.shape, (ps.nch, ps.N)))
                return EXIT_BAD
            out.arrays[k] += a
        for k in stats_mod.SUM_KEYS_F:
            a = np.asarray(d[k])
            if a.shape != (ps.N,):
                sys.stderr.write("%s FATAL %s: %s has shape %s, expected (%d,)\n"
                                 % (TAG, f, k, a.shape, ps.N))
                return EXIT_BAD
            out.arrays[k] += a
        for k in stats_mod.SUM_KEYS_S:
            out.scalars[k] += float(d[k])
        out.cnt += c
        out.nfiles += 1

    if surprises:
        # NOT ignored, because the fields this script does not know about are
        # exactly the ones that could carry a site name into the output.
        sys.stderr.write(
            "%s FATAL the inputs carry fields this converter does not know: %s. "
            "Refusing to convert: an unknown field may be identifying, and the "
            "point of this script is that nothing unexamined crosses into the "
            "published file.\n" % (TAG, ", ".join(sorted(surprises))))
        return EXIT_BAD

    # Every one of them is bandless, so all of them are declared.
    out.cnt_unbanded = out.cnt
    out.bands_lo = []
    out.bands_hi = []
    out.by_label = {args.label: [out.cnt, 0]}

    print("%s summed %d part file(s): cnt = %d" % (TAG, out.nfiles, out.cnt))
    if args.expect_cnt is not None and out.cnt != args.expect_cnt:
        sys.stderr.write("%s FATAL summed count %d is not the expected %d; the "
                         "input set is not the one this conversion was pinned "
                         "to.\n" % (TAG, out.cnt, args.expect_cnt))
        return EXIT_BAD

    stats_mod.save_aggregate(out, args.out,
                             extra=dict(agg_utc=merge_mod.utcnow()))

    # READ THE OUTPUT BACK with the production loader, both ways round.  A
    # converter that reports success on a file the pipeline then refuses has
    # reported nothing; and one whose output the pipeline accepts WITHOUT the
    # flag has silently dropped the declaration this whole script is about.
    try:
        stats_mod.load_part(args.out, expect_params=ps, expect_pkhash=pkhash)
    except stats_mod.StatsError as e:
        if stats_mod.BANDLESS_FLAG not in str(e):
            sys.stderr.write("%s FATAL the output is refused for the wrong "
                             "reason: %s\n" % (TAG, e))
            return EXIT_BAD
    else:
        sys.stderr.write(
            "%s FATAL the output was accepted WITHOUT %s, so the missing-band "
            "declaration did not survive the write.\n"
            % (TAG, stats_mod.BANDLESS_FLAG))
        return EXIT_BAD
    back = stats_mod.load_part(args.out, expect_params=ps, expect_pkhash=pkhash,
                               allow_bandless=True)
    if back.cnt != out.cnt or back.cnt_unbanded != out.cnt:
        sys.stderr.write("%s FATAL read-back disagrees: cnt %d, unbanded %d\n"
                         % (TAG, back.cnt, back.cnt_unbanded))
        return EXIT_BAD

    print("%s wrote %s (%d bytes)" % (TAG, args.out,
                                      os.path.getsize(args.out)))
    print("%s read back: %r" % (TAG, back))
    print("%s the output declares %d bandless signature(s); the pipeline "
          "refuses it without %s, and says so with it."
          % (TAG, back.cnt_unbanded, stats_mod.BANDLESS_FLAG))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
