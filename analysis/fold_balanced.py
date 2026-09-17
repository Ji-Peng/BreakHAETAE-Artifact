#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fold_balanced -- an INDEPENDENT re-derivation of the balanced fold.

WHY A SECOND FILE
=================
`analysis/fold.py` already counts the violations of the equivariance identity

        Q(-g) == -Q(g)  (mod m)        for every g in Z_{Mcom}          (*)

and reports 756 / 756 / 1512 for the deployed HAETAE fold and 0 for ML-DSA.  It
does so with a general quantiser factory parameterised by representative, tie
rule and rotation, and with a compiled cross-check against the reference trees.

This file is deliberately NOT that.  It builds the two labellings from the
PAPER'S OWN DEFINITIONS -- the specification identities in the fold-enumeration
appendix and the arc widths drawn in the fold table -- with its own arithmetic,
and imports nothing from `fold.py`.  Two programs sharing a quantiser cannot
corroborate each other's counts; that is the whole point of writing this one
separately.  If the two disagree, at least one of them is wrong, and the
disagreement is the finding.

THE TWO LABELLINGS
==================
Both live on Z_{Mcom} with Mcom = 2q = 129026 and m = 2(q-1)/alpha_h labels, so
m = 252 at HAETAE-120/-180 (alpha_h = 512) and m = 504 at HAETAE-260
(alpha_h = 256).  The spare count is the specification identity

        s = Mcom - m*alpha_h = 2q - 2(q-1) = 2,

which is what forces the deployed shape and cannot be reparameterised away.

DEPLOYED (the additive coset fold).  Round the UNSIGNED representative to the
nearest multiple of alpha_h with a half-UP tie and fold the top label into
label 0:

        hb = floor((g + alpha_h/2) / alpha_h);   if hb >= m: hb -= m.

Its level sets are arcs.  Label 0 absorbs both spares, so it has width
alpha_h + 2 = 514, an EVEN width, and is centred on -3/2 -- not on the lattice
fixed point 0.  The other self-dual label, m/2 = 126, has width 512, also even,
centred on q - 3/2, not on the lattice fixed point q.  Both self-dual labels
are present, so the fixed-point clause of the binning theorem is SATISFIED;
what fails is the arc-parity clause, and every violation sits on a two-element
orbit rather than on a fixed point.

REPAIRED (the balanced fold).  Give each of the two reflection fixed points,
0 and q, its OWN self-dual bin.  Round the CENTRED representative with a tie
TOWARD ZERO:

        ctr(g) = g if g <= Mcom/2 else g - Mcom,
        Q(g)   = round_half_toward_zero(ctr(g) / alpha_h)  mod m.

Half-toward-zero is an odd function of its argument and ctr(-g) = -ctr(g) up to
the order-two endpoint, so (*) holds by construction, which the enumeration
below then confirms residue by residue rather than assuming.  The spares are
split one to each self-dual arc: at HAETAE-120 the widths are 513, then 250
arcs of width 512, then 513, and both self-dual arcs are ODD-width and centred
exactly on their lattice fixed point.

SCOPE, AND WHAT THIS DOES NOT SHOW
==================================
V is a count of violations of a symmetry condition on a labelling.  It is not a
leakage rate, not a leakage magnitude, and the step from V to a non-zero pilot
mean is NOT established anywhere.  V = 0 for the repaired labelling settles the
combinatorics of the labelling and nothing else: the repaired fold leaves the
uniform-width class, so hint encoding, decoding, packing and shift
reconstruction would all have to be re-derived, and neither the correctness nor
the unforgeability of a scheme built on it is checked here.

EXIT CODES
==========
    0   every count and every arc width matches what the paper states
    1   at least one did not
    2   could not run (numpy missing, or older than this package requires)

`--selftest` proves the FAIL path fires by naming the input that makes it red.
"""

from __future__ import annotations

import argparse
import sys

EX_PASS, EX_FAIL, EX_CANNOT_RUN = 0, 1, 2

try:
    import numpy as np

    if __package__:                     # the numpy floor; see _numpy_req.py
        from . import _numpy_req        # noqa: F401
    else:                               # run as a script: siblings are on sys.path
        import os as _os
        sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
        import _numpy_req               # noqa: F401
except Exception as exc:                        # pragma: no cover
    sys.stderr.write("CANNOT RUN: %s\n" % (exc,))
    sys.exit(EX_CANNOT_RUN)

# q is the HAETAE modulus; the commitment lives mod 2q.  Written here rather
# than imported from params.py for the same independence reason as the rest of
# this file, and cross-checked against params.Q at the end of main().
Q = 64513
MCOM = 2 * Q                                     # 129026

# (name, alpha_h, expected deployed V, expected repaired V)
LEVELS = (
    ("HAETAE-120", 512, 756, 0),
    ("HAETAE-180", 512, 756, 0),
    ("HAETAE-260", 256, 1512, 0),
)


# ---------------------------------------------------------------------------
# The two labellings.
# ---------------------------------------------------------------------------
def labels_deployed(alpha):
    """The deployed additive coset fold, as an array over all of Z_{Mcom}."""
    m = 2 * (Q - 1) // alpha
    g = np.arange(MCOM, dtype=np.int64)
    hb = (g + alpha // 2) // alpha               # g >= 0, so this is round-half-up
    hb = np.where(hb >= m, hb - m, hb)           # the top-label fold
    return m, hb


def labels_repaired(alpha):
    """The F4 balanced fold: centred representative, tie toward zero."""
    m = 2 * (Q - 1) // alpha
    g = np.arange(MCOM, dtype=np.int64)
    ctr = np.where(g <= MCOM // 2, g, g - MCOM)
    half = alpha // 2
    lab = np.floor_divide(ctr + half, alpha)     # numpy // floors towards -inf
    is_tie = ((ctr + half) % alpha) == 0         # ctr sits exactly halfway
    lab = lab - (is_tie & (lab > 0))             # ties move toward zero
    return m, lab % m


# ---------------------------------------------------------------------------
# The criterion, and the arc geometry.
# ---------------------------------------------------------------------------
def violations(lab, m):
    """Number of residues g with Q(-g) != -Q(g) (mod m), and the fixed-point split."""
    g = np.arange(MCOM, dtype=np.int64)
    neg = lab[(MCOM - g) % MCOM]
    bad = ((neg + lab) % m) != 0
    fixed = np.zeros(MCOM, dtype=bool)
    fixed[0] = True
    fixed[MCOM // 2] = True                      # Mcom is even, so q is the other one
    return dict(total=int(bad.sum()),
                on_fixed_points=int((bad & fixed).sum()),
                on_two_orbits=int((bad & ~fixed).sum()))


def _arc(lab, value):
    """Describe the level set of `value`, which must be one cyclic arc.

    Returns (width, centre as a centred representative), or None when the level
    set is empty or is not contiguous -- the caller treats that as a failure
    rather than silently reporting a width for something that is not an arc.
    """
    idx = np.nonzero(lab == value)[0]
    if idx.size == 0:
        return None
    member = np.zeros(MCOM, dtype=bool)
    member[idx] = True
    # A cyclic arc has exactly one residue whose predecessor is outside it.
    starts = np.nonzero(member & ~member[(np.arange(MCOM) - 1) % MCOM])[0]
    if starts.size != 1:
        return None
    start = int(starts[0])
    width = int(idx.size)
    # Centre on the real circle, then take its centred representative.
    centre = (start + (width - 1) / 2.0) % MCOM
    if centre > MCOM / 2.0:
        centre -= MCOM
    return width, centre


def self_dual_arcs(lab, m):
    """Arc width and centre for every self-dual label (those with 2*b == 0 mod m)."""
    out = []
    for b in range(m):
        if (2 * b) % m == 0:
            out.append((b, _arc(lab, b)))
    return out


def width_profile(lab, m):
    """Sorted (width, how many labels have it) over all m labels."""
    counts = np.bincount(lab, minlength=m)
    hist = {}
    for w in counts.tolist():
        hist[w] = hist.get(w, 0) + 1
    return sorted(hist.items())


# ---------------------------------------------------------------------------
# The check.
# ---------------------------------------------------------------------------
def check(levels=None, out=sys.stdout):
    levels = LEVELS if levels is None else levels
    failures = []

    out.write("balanced-fold re-derivation: violations of Q(-g) = -Q(g) mod m,\n"
              "enumerated over every one of the %d residues mod 2q, for both\n"
              "labellings and all three parameter sets.\n" % MCOM)
    out.write("V counts violations of a symmetry condition.  It is not a "
              "leakage rate or magnitude.\n\n")

    for name, alpha, want_dep, want_rep in levels:
        m_dep, dep = labels_deployed(alpha)
        m_rep, rep = labels_repaired(alpha)
        s = MCOM - m_dep * alpha
        out.write("=== %s: Mcom = %d, alpha_h = %d, m = 2(q-1)/alpha_h = %d, "
                  "s = Mcom - m*alpha_h = %d ===\n"
                  % (name, MCOM, alpha, m_dep, s))
        if s != 2:
            failures.append("%s: the specification identity s = 2 does not hold "
                            "(got %d)" % (name, s))

        for tag, lab, m, want in (("deployed", dep, m_dep, want_dep),
                                  ("repaired (F4)", rep, m_rep, want_rep)):
            v = violations(lab, m)
            ok = v["total"] == want
            out.write("  %-14s V = %5d  (expected %5d)  %s   "
                      "[on fixed points %d, on 2-orbits %d]\n"
                      % (tag, v["total"], want, "ok" if ok else "MISMATCH",
                         v["on_fixed_points"], v["on_two_orbits"]))
            if not ok:
                failures.append("%s %s: V = %d, paper says %d"
                                % (name, tag, v["total"], want))

            for b, arc in self_dual_arcs(lab, m):
                if arc is None:
                    out.write("      self-dual label %3d: NOT A SINGLE ARC\n" % b)
                    failures.append("%s %s: self-dual label %d is not one arc"
                                    % (name, tag, b))
                    continue
                w, c = arc
                on_fp = float(c) in (0.0, float(Q), float(-Q))
                out.write("      self-dual label %3d: width %4d (%s), centre "
                          "%10.1f  %s\n"
                          % (b, w, "odd" if w % 2 else "even", c,
                             "on a lattice fixed point"
                             if on_fp else "NOT on a lattice fixed point"))
                # The paper's fold table: deployed self-dual arcs have EVEN
                # widths alpha_h + 2 (label 0) and alpha_h (label m/2), neither
                # centred on a lattice fixed point; the repaired ones have ODD
                # width alpha_h + 1, each centred on its fixed point.
                if tag == "deployed":
                    want_w = alpha + 2 if b == 0 else alpha
                    want_fp = False
                else:
                    want_w = alpha + 1
                    want_fp = True
                if w != want_w or on_fp != want_fp:
                    failures.append("%s %s: self-dual label %d has width %d "
                                    "(expected %d) and is %s a lattice fixed "
                                    "point (expected %s)"
                                    % (name, tag, b, w, want_w,
                                       "on" if on_fp else "not on",
                                       "on" if want_fp else "not on"))
            out.write("      width profile: %s\n"
                      % ", ".join("%d x %d" % (n, w)
                                  for w, n in width_profile(lab, m)))
        out.write("\n")

    out.write("the arc-parity reading, in one line: a labelling with V = 0 must "
              "give each\nlattice fixed point an odd-width self-dual arc centred "
              "on it.  The deployed fold\ngives both fixed points a self-dual "
              "LABEL and neither an odd-width arc.\n")
    return failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true",
                    help="prove the FAIL path fires, by demanding a count the "
                         "construction does not produce")
    args = ap.parse_args(argv)

    try:
        failures = check()
    except Exception as exc:
        sys.stderr.write("CANNOT RUN: %s\n" % (exc,))
        return EX_CANNOT_RUN

    # Independence cross-check on the ONE constant this file hard-codes.
    try:
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from analysis import params as _p
        if _p.Q != Q:
            failures.append("q disagrees with analysis/params.py: %d vs %d"
                            % (Q, _p.Q))
        for name, alpha, _d, _r in LEVELS:
            ps = _p.by_name(name)
            if ps.alpha_hint != alpha:
                failures.append("%s alpha_h disagrees with params.py: %d vs %d"
                                % (name, alpha, ps.alpha_hint))
        print("q and alpha_h agree with analysis/params.py")
    except Exception as exc:
        print("note: could not cross-check constants against analysis/params.py "
              "(%s); the counts above are unaffected" % (exc,))

    if failures:
        print("\nFAIL  %d check(s) disagree:" % len(failures))
        for f in failures:
            print("      %s" % f)
        return EX_FAIL
    print("\nPASS  deployed V = 756/756/1512, repaired V = 0/0/0, and every "
          "self-dual arc\n      has the width and centre the paper draws.")

    if args.selftest:
        print("\n--- selftest: the same enumeration with one expectation wrong ---")
        bad = (("HAETAE-120", 512, 755, 0),)     # 755 instead of the true 756
        import io as _io
        sink = _io.StringIO()
        red = check(levels=bad, out=sink)
        if not red:
            print("SELFTEST FAIL  a wrong expected count did NOT make the check red.")
            return EX_FAIL
        print("the red input is `expect deployed V = 755 at HAETAE-120`:")
        for f in red:
            print("      %s" % f)
        print("SELFTEST PASS")
    return EX_PASS


if __name__ == "__main__":
    sys.exit(main())
