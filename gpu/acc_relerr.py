#!/usr/bin/env python3
"""Per-key relative difference between two statistics files, with a verdict.

A single worst-key number is the right answer for a pass/fail gate and the
wrong one for deciding whether a disagreement is floating-point reassociation
or a bug: those look completely different key by key. Reassociation shows up as
a few ulp everywhere at once; a bug shows up as one statistic being wrong while
the others are exact.

The metric is  max|a-b| / max(|a|,|b|)  per key. The count of EXACTLY equal
keys is printed too, because several of these statistics are provably exact
integer sums (S_a, S_a2, S_asig, S_sig: `a` is an inner product of a 0/1
challenge with bounded integers, so |a| < 2^23 and every partial sum is an
exactly representable integer). A nonzero difference THERE is not a tolerance
question -- it means something is wrong that no tolerance should hide, so it
fails regardless of the threshold.

Usage: acc_relerr.py <a.npz> <b.npz> [rel_tol]     (default tol 1e-9)
Exit 0 if every key agrees within tol and the exact keys are exact.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir))
from analysis.stats import SUM_KEYS_C, SUM_KEYS_F, SUM_KEYS_S  # noqa: E402

# Provably exact by integer arithmetic, not merely close. See the module
# docstring and hpa_gpu_acc.cuh's "what is exact and what is only close".
MUST_BE_EXACT = ("S_a", "S_a2", "S_asig", "S_sig")


def relerr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    scale = max(float(np.max(np.abs(a))) if a.size else 0.0,
                float(np.max(np.abs(b))) if b.size else 0.0)
    if scale == 0.0:
        return 0.0, 0.0
    return float(np.max(np.abs(a - b))) / scale, scale


def main(argv):
    if len(argv) < 3:
        sys.stderr.write(__doc__)
        return 2
    tol = float(argv[3]) if len(argv) > 3 else 1e-9
    a = np.load(argv[1], allow_pickle=False)
    b = np.load(argv[2], allow_pickle=False)
    if int(a["cnt"]) != int(b["cnt"]):
        print("cnt %d != %d" % (int(a["cnt"]), int(b["cnt"])))
        return 2
    print("cnt = %d" % int(a["cnt"]))
    keys = SUM_KEYS_C + SUM_KEYS_F + SUM_KEYS_S
    worst, wk = 0.0, ""
    nexact = 0
    bad = []
    for k in keys:
        e, sc = relerr(a[k], b[k])
        exact = np.array_equal(np.asarray(a[k]), np.asarray(b[k]))
        nexact += exact
        print("  %-6s relerr %.3e   |max| %.6e   %s"
              % (k, e, sc, "BIT-IDENTICAL" if exact else ""))
        if e > worst:
            worst, wk = e, k
        if e > tol:
            bad.append("%s: relerr %.3e > %.1e" % (k, e, tol))
        if k in MUST_BE_EXACT and not exact:
            bad.append("%s must be BIT-identical (it is an exact integer sum) "
                       "but differs by %.3e" % (k, e))
    print("worst %.3e on %s ; %d/%d keys bit-identical"
          % (worst, wk, nexact, len(keys)))
    if bad:
        for m in bad:
            print("FAIL " + m)
        return 1
    print("OK  all %d keys agree within %.1e" % (len(keys), tol))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
