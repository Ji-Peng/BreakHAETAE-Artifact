"""Aggregation of many part files into one, at a collection group.

A collection group produces one part file per pipeline run, and there are many
of them: each is a few hundred kilobytes and a busy group accumulates thousands
across restarts.  Summing them where they are produced, and shipping one file,
keeps the periodic transfer small and the final merge fast.  Aggregation is
arithmetic only -- the sum here is the same sum the final merge would have
computed from the parts.

PROVENANCE IS NOT COMPRESSED AWAY
---------------------------------
The aggregate carries the FULL list of the bands it was built from
(bands_lo / bands_hi), so the final merge still verifies disjointness at the
original per-run granularity rather than merely checking one aggregate against
another.  Without that, aggregation would launder a duplicated band into an
unverifiable number: two groups that had each already absorbed the same run
would look consistent with each other.

Any invariant violation is a non-zero exit, and callers must treat that as "do
not publish this file".  The one tolerated failure is a part that cannot be read
at all, which happens benignly while a checkpoint is being replaced: that pass
undercounts and the next one picks it up.  Anything structural -- a foreign key,
a foreign parameter set, an overlapping band -- is fatal.

Usage:
    aggregate.py --out group.npz [--manifest m.json] [--status s.txt]
                 [--label NAME] [--pkhash HEX] WORKDIR [WORKDIR ...]
"""

import argparse
import datetime
import json
import os
import sys

try:
    from . import stats as stats_mod
except ImportError:                      # executed as a script, not imported
    import stats as stats_mod


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write(path, text):
    d, b = os.path.split(os.path.abspath(path))
    tmp = os.path.join(d, "." + b + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description="Aggregate part files into one npz")
    p.add_argument("workdirs", nargs="+", help="directories holding part files")
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default=None, help="write a JSON band manifest")
    p.add_argument("--status", default=None, help="write a one-line status file")
    p.add_argument("--label", default=None,
                   help="expected provenance label; enforced when given")
    p.add_argument("--pkhash", default=None,
                   help="expected public-key hash; enforced when given")
    p.add_argument("--glob", default="part_*.npz")
    p.add_argument("--allow-legacy-bands", action="store_true",
                   help="accept an input that DECLARES it carries no message "
                        "band; see stats.py. Refused without this.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    pats = [os.path.join(w, args.glob) for w in args.workdirs]
    try:
        # Only a file that cannot be OPENED is tolerated here; an input that
        # violates an invariant propagates and stops the aggregation, because a
        # published aggregate that quietly omitted one is unverifiable.
        parts, bad = stats_mod.load_all(
            pats, expect_pkhash=args.pkhash,
            allow_bandless=args.allow_legacy_bands)
    except stats_mod.StatsError as e:
        sys.stderr.write("[agg] FATAL %s\n" % e)
        return 4
    if not parts:
        sys.stderr.write("[agg] no readable parts under %s%s\n"
                         % (args.workdirs, (": " + bad[0]) if bad else ""))
        return 3

    try:
        st = stats_mod.merge(parts, what="group %s" % (args.label or "?"))
    except stats_mod.StatsError as e:
        sys.stderr.write("[agg] FATAL %s\n" % e)
        return 4

    if args.label and set(st.by_label) - set([args.label]):
        sys.stderr.write("[agg] FATAL parts labelled %s found in a %s work "
                         "directory\n" % (sorted(set(st.by_label)), args.label))
        return 4

    nband = stats_mod.check_disjoint(st.bands_lo, st.bands_hi, "group aggregate")
    now = utcnow()
    stats_mod.save_aggregate(st, args.out, extra=dict(agg_utc=now))

    if args.manifest:
        rows = sorted(zip(st.bands_lo, st.bands_hi))
        _atomic_write(args.manifest, json.dumps(dict(
            utc=now, label=args.label, level=st.params.name, pkhash=st.pkhash,
            cnt=st.cnt, nfiles=len(parts), nbands=len(rows),
            bands_absent_cnt=st.cnt_unbanded,
            nonempty_bands=nband, unreadable=len(bad),
            unreadable_examples=bad[:5],
            by_label=dict((k, dict(cnt=v[0], nbands=v[1]))
                          for k, v in st.by_label.items()),
            bands=[dict(lo=lo, hi=hi) for lo, hi in rows]), indent=1))

    line = ("%s label=%s level=%s cnt=%d parts=%d bands=%d unreadable=%d "
            "pkhash=%s" % (now, args.label or "?", st.params.name, st.cnt,
                           len(parts), nband, len(bad), st.pkhash[:12]))
    if st.cnt_unbanded:
        # Reaches both --status and stdout, for the reason given at the same
        # point in merge.py: the warning is on stderr and the durable record
        # must carry the qualifier too.
        line += " unbanded=%d" % st.cnt_unbanded
    if args.status:
        _atomic_write(args.status, line + "\n")
    if not args.quiet:
        print("[agg] " + line)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
