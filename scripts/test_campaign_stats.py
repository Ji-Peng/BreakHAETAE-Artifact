"""Checks on the campaign statistics this artifact ships, before anyone runs them.

Four of them, and the first is the one that matters:

  1. THE SHIPPED KEY-A AGGREGATE IS REFUSED BY THE LOADER WITHOUT THE FLAG.
     That file was written before the collector's file format carried a message
     band, so invariant 3 -- disjoint message bands -- cannot be re-verified for
     it by anyone.  The file says so in its own header and `analysis/stats.py`
     refuses it unless `--allow-legacy-bands` is passed.  The input that makes
     this check RED is the shipped file itself: delete the declaration from its
     header, or drop the refusal from `stats.load_part`, and the same file is
     summed in silently with an invariant that had nothing to look at.

  2. The same file loads with the flag, and the count it then reports is the
     count in its header, not a repaired one.

  3. The other two aggregates carry real bands and are accepted with NO flag,
     and their bands are pairwise disjoint and account for every signature.
     This is what stops check 1 from being a property of the loader rather than
     of the file: a loader that refused everything would also pass check 1.

  4. Every shipped aggregate's public-key hash is the hash of the shipped public
     key beside it, recomputed here from the bytes, and every truth vector
     records the same hash and lies in that level's legal alphabet.

  5. No shipped aggregate or truth file carries a per-site field.  The campaign
     aggregates these were built from carried per-site names and counts; those
     are operational identifiers and were dropped in the conversion rather than
     in the export, so a copy of the file taken from anywhere is clean.

Exit 0 all checks passed, 1 a check failed, 2 an input could not be read.

    python3 scripts/test_campaign_stats.py
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, os.pardir)
sys.path.insert(0, os.path.join(ROOT, "analysis"))

import merge as merge_mod          # noqa: E402
import pk as pk_mod                # noqa: E402
import stats as stats_mod          # noqa: E402

TAG = "[campaign-stats]"

KEYS = (("A", "keyA_haetae120", True),
        ("B", "keyB_haetae120", False),
        ("C", "keyC_haetae260", False))

# Field-name fragments that identify a machine, an account or a site.  These are
# a SHAPE, not a list of the project's site names: the point is that no such
# field exists at all, so naming the real ones here would be both unnecessary
# and the kind of thing this file must not contain.
FORBIDDEN_FIELD_FRAGMENTS = ("site", "host", "node", "account", "user", "path")


def fail(msg):
    print("%s FAIL %s" % (TAG, msg))
    return 1


def main():
    d_stats = os.path.join(ROOT, "data", "campaign", "stats")
    d_truth = os.path.join(ROOT, "data", "campaign", "truth")
    d_pk = os.path.join(ROOT, "data", "campaign")
    bad = 0
    ok = []

    for tag, stem, legacy in KEYS:
        agg = os.path.join(d_stats, stem + ".npz")
        pkf = os.path.join(d_pk, stem + ".pk")
        truth = os.path.join(d_truth, "key%s.npz" % tag)
        for f in (agg, pkf, truth):
            if not os.path.exists(f):
                print("%s CANNOT READ %s" % (TAG, f))
                return 2

        ps, pk_bytes = merge_mod.load_public_key(pkf)
        pkhash = pk_mod.pkhash_of(pk_bytes)

        # ---- 1 and 2, or 3 --------------------------------------------------
        if legacy:
            try:
                stats_mod.load_part(agg, expect_params=ps, expect_pkhash=pkhash)
            except stats_mod.StatsError as e:
                if stats_mod.BANDLESS_FLAG not in str(e):
                    bad += fail("key %s: refused, but not for the missing bands: "
                                "%s" % (tag, e))
                else:
                    ok.append("key %s: the shipped aggregate is REFUSED without "
                              "%s" % (tag, stats_mod.BANDLESS_FLAG))
            else:
                bad += fail(
                    "key %s: the shipped aggregate was ACCEPTED without %s. It "
                    "declares that it carries no message band, so invariant 3 "
                    "was skipped in silence." % (tag, stats_mod.BANDLESS_FLAG))
            st = stats_mod.load_part(agg, expect_params=ps, expect_pkhash=pkhash,
                                     allow_bandless=True)
            with np.load(agg, allow_pickle=False) as blob:
                header_cnt = int(blob["cnt"])
                if stats_mod.BANDLESS_KEY not in blob.files:
                    # Reported as a check, not raised as a traceback: the file
                    # having lost its declaration is exactly the state check 1
                    # exists to catch, and a stack trace reads like a broken
                    # harness rather than like a finding.
                    bad += fail("key %s: the shipped aggregate carries no %s at "
                                "all, so nothing records that its bands are "
                                "missing" % (tag, stats_mod.BANDLESS_KEY))
                    declared = None
                else:
                    declared = int(blob[stats_mod.BANDLESS_KEY])
            if declared is None:
                pass
            elif st.cnt != header_cnt or st.cnt_unbanded != declared:
                bad += fail("key %s: loaded cnt %d / unbanded %d against header "
                            "%d / %d" % (tag, st.cnt, st.cnt_unbanded,
                                         header_cnt, declared))
            else:
                ok.append("key %s: with the flag it loads at cnt %d, all of it "
                          "declared bandless" % (tag, st.cnt))
        else:
            try:
                st = stats_mod.load_part(agg, expect_params=ps,
                                         expect_pkhash=pkhash)
            except stats_mod.StatsError as e:
                bad += fail("key %s: a banded aggregate was refused: %s" % (tag, e))
                continue
            n = stats_mod.check_disjoint(st.bands_lo, st.bands_hi,
                                         "key %s" % tag)
            widths = sum(hi - lo for lo, hi in zip(st.bands_lo, st.bands_hi))
            if widths != st.cnt:
                bad += fail("key %s: band widths %d against cnt %d"
                            % (tag, widths, st.cnt))
            else:
                ok.append("key %s: accepted with NO flag; %d band(s), %d "
                          "non-empty, pairwise disjoint, widths = cnt = %d"
                          % (tag, len(st.bands_lo), n, st.cnt))

        # ---- 4 --------------------------------------------------------------
        if st.pkhash != pkhash:
            bad += fail("key %s: the aggregate records %s..., the shipped public "
                        "key hashes to %s..." % (tag, st.pkhash[:12], pkhash[:12]))
        s1t, s2t, thash = pk_mod.read_truth_npz(truth)
        if thash != pkhash:
            bad += fail("key %s: the truth file records %s..., not %s..."
                        % (tag, thash[:12], pkhash[:12]))
        elif s1t.shape != (ps.M, ps.N) or s2t.shape != (ps.K, ps.N):
            bad += fail("key %s: truth shapes %s / %s, expected %s / %s"
                        % (tag, s1t.shape, s2t.shape, (ps.M, ps.N), (ps.K, ps.N)))
        elif not pk_mod.in_alphabet(ps, s1t, s2t):
            bad += fail("key %s: the truth vector is outside the %s alphabet"
                        % (tag, ps.name))
        else:
            ok.append("key %s: aggregate, public key and truth all carry %s..., "
                      "and the truth is in the %s alphabet"
                      % (tag, pkhash[:12], ps.name))

        # ---- 5 --------------------------------------------------------------
        for path in (agg, truth):
            with np.load(path, allow_pickle=False) as blob:
                leaks = [f for f in blob.files
                         if any(x in f.lower() for x in FORBIDDEN_FIELD_FRAGMENTS)]
            if leaks:
                bad += fail("key %s: %s carries %s"
                            % (tag, os.path.basename(path), ", ".join(leaks)))
        ok.append("key %s: no per-site or per-host field in either shipped file"
                  % tag)

    for line in ok:
        print("%s ok   %s" % (TAG, line))
    if bad:
        print("%s RESULT: %d check(s) FAILED." % (TAG, bad))
        return 1
    print("%s RESULT: PASS -- %d check(s)." % (TAG, len(ok)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
