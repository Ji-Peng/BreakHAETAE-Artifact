#!/usr/bin/env python3
"""Is the C++-written npz indistinguishable from np.savez's, field by field?

acc_relerr.py answers a different question: do the two agree NUMERICALLY,
within tolerance. That check is blind to the container. A file whose `off_hi`
was float64 instead of uint64, or whose `N` was int32, or that was missing
`label` altogether, would sail through it and then either be refused by
analysis/stats.py at merge time (annoying) or -- worse -- be accepted with a
band edge silently rounded, because np.uint64 + int promotes to float64 and
offsets here exceed 2^53.

So this compares the two files STRUCTURALLY:

  * the key sets must be equal (no extra keys, none missing),
  * every value's dtype must be equal, and its shape,
  * the .npy member bytes must be identical for every non-float field, so that
    strings, integers and the band edges are exact, not merely close,
  * float fields are allowed to differ (that is the whole point of the GPU
    port); they are not checked here at all, acc_relerr.py checks them.

Usage: hpa_npz_check.py <mine.npz> <numpy.npz>
"""
import sys
import zipfile

import numpy as np

# Fields whose bytes must match exactly. Everything that is provenance,
# geometry or a band edge is here; only the statistics are exempt.
EXACT = ("N", "K", "L", "M", "mode", "cnt", "fmt", "pkhash", "label",
         "group", "worker", "slot", "off_lo", "off_hi")


def main(argv):
    if len(argv) < 3:
        sys.stderr.write(__doc__)
        return 2
    mine_p, ref_p = argv[1], argv[2]
    mine = np.load(mine_p, allow_pickle=False)
    ref = np.load(ref_p, allow_pickle=False)

    bad = []
    km, kr = set(mine.files), set(ref.files)
    if km != kr:
        bad.append("key sets differ: only-mine=%s only-ref=%s"
                   % (sorted(km - kr), sorted(kr - km)))

    for k in sorted(km & kr):
        a, b = mine[k], ref[k]
        if a.dtype != b.dtype:
            bad.append("%s: dtype %s != %s" % (k, a.dtype, b.dtype))
        if a.shape != b.shape:
            bad.append("%s: shape %s != %s" % (k, a.shape, b.shape))

    # Byte-level identity of the .npy members, which also pins the header
    # (descr, fortran_order, shape) and the padding numpy uses.
    with zipfile.ZipFile(mine_p) as za, zipfile.ZipFile(ref_p) as zb:
        na = dict((n.rsplit(".npy", 1)[0], n) for n in za.namelist())
        nb = dict((n.rsplit(".npy", 1)[0], n) for n in zb.namelist())
        for k in EXACT:
            if k not in na or k not in nb:
                bad.append("%s: missing from one of the archives" % k)
                continue
            ba, bb = za.read(na[k]), zb.read(nb[k])
            if ba != bb:
                bad.append("%s: .npy member bytes differ (%r vs %r)"
                           % (k, ba[:96], bb[:96]))

    if bad:
        print("[npzcheck] FAIL")
        for m in bad:
            print("   " + m)
        return 1
    print("[npzcheck] OK  %d keys, identical dtypes/shapes, and byte-identical "
          "npy members for %s" % (len(km), ", ".join(EXACT)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
