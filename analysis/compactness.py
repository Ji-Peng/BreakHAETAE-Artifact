#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compactness -- recompute the geometric thresholds of the compactness
obstruction, and check them against the values printed in the paper.

WHAT THIS REPRODUCES
====================
The paper's compactness table has two rows per parameter set:

    Hiding / proof threshold     Delta = B0 - B1   and   sqrt(B0^2 - B1^2)
    Proof / hiding ratio         sqrt(2*B0/Delta - 1)

and the theorem behind it adds a lower bound on that ratio,

    sqrt(2*B0/Delta - 1)  >=  sqrt(2*D/Lambda - 1),      Lambda := ln(M_rep/2),

together with the identity Lambda = D*ln(B0/B1), which is what makes M_rep a
hypothesis of the theorem rather than decoration.  This file recomputes all of
it from B0, B1, D and M_rep as carried in `analysis/params.py`, and compares
the result with the table.

WHY IT IS A TRANSCRIPTION CHECK AND NOT A VERIFICATION
======================================================
Part (3) of the theorem is an identity: given B0, B1 and D, both the ratio and
the closed form sqrt(2*D/Lambda) are forced.  So agreement between the two
columns this script prints side by side does NOT confirm the theorem; it
confirms that the numbers in the table were computed from the parameters in the
parameter table and not transcribed from somewhere else.  That is the whole
claim, and the paper says so in the same words.

Nothing here is a leakage amplitude.  The ratio is a DISTANCE from exact
conditional hiding inside an idealised continuous model -- no discretisation,
no sampler truncation, an independent uniform challenge -- and the model does
not by itself put key information in the transcript.

EXIT CODES
==========
    0   every recomputed quantity agrees with the table at the table's precision
    1   at least one did not
    2   the check could not run (missing dependency, unreadable parameters)

Run `--selftest` to see the FAIL path fire: it perturbs one expected table cell
and requires this script to report FAIL and exit 1.  A check nobody has seen go
red is not a check.
"""

from __future__ import annotations

import argparse
import math
import sys

EX_PASS, EX_FAIL, EX_CANNOT_RUN = 0, 1, 2

try:
    from . import params as _params            # package import
except Exception:                              # pragma: no cover - script mode
    try:
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from analysis import params as _params
    except Exception as exc:                   # pragma: no cover
        sys.stderr.write("CANNOT RUN: analysis.params is not importable: %s\n" % (exc,))
        sys.exit(EX_CANNOT_RUN)


# ---------------------------------------------------------------------------
# The paper's printed values.  Held here, at the precision the table prints
# them, so that a disagreement is a disagreement with the PAPER and not with a
# second copy of this computation.
#
# tab:compactness   row 1: Delta / sqrt(B0^2 - B1^2)   row 2: the ratio
# The fourth column is the closed form sqrt(2 D / Lambda) on the NOMINAL M_rep,
# which the appendix's provenance note records as 52.880 / 70.915 / 71.599 and
# the body quotes as "about 52.9" at HAETAE-120.
# ---------------------------------------------------------------------------
TABLE = {
    # name:        (Delta, proof threshold, ratio, closed form sqrt(2D/Lambda))
    "HAETAE-120": (7.04, 372.27, 52.879, 52.880),
    "HAETAE-180": (7.28, 516.35, 70.927, 70.915),
    "HAETAE-260": (8.71, 623.82, 71.621, 71.599),
}

# TWO DIFFERENT QUANTITIES THAT BOTH READ "about 52.88", AND MUST NOT BE
# COMPARED TO EACH OTHER AS IF ONE BOUNDED THE OTHER:
#
#   thm:compactness(3)  bounds the RATIO from below by sqrt(2D/Lambda - 1).
#                       That is a real inequality and this file asserts it.
#   thm:compactness(4)  bounds THETA, the mask-radius inflation, from below by
#                       sqrt(2D/Lambda).  Theta is not the ratio.
#
# sqrt(2D/Lambda) sits just ABOVE the realised ratio at HAETAE-120 (52.8796 vs
# 52.8788), which is exactly what the theorem predicts -- coth(u) > 1/u
# strictly -- and is not a failure of anything.  The paper prints the two side
# by side and calls the agreement a TRANSCRIPTION check, not a verification,
# because part (3) makes them agree by construction.  Asserting the wrong one
# of these two as a bound on the ratio is a red herring the first draft of this
# file walked into; the comment is here so the next reader does not.


def thresholds(p):
    """Every quantity the table and the theorem need, from one parameter set."""
    B0, B1, D, M_rep = float(p.B0), float(p.B1), int(p.D), float(p.M_rep)
    if not (B0 > B1 > 0.0):
        raise ValueError("%s: need B0 > B1 > 0, got %r, %r" % (p.name, B0, B1))
    if M_rep <= 2.0:
        raise ValueError("%s: Lambda = ln(M_rep/2) needs M_rep > 2, got %r"
                         % (p.name, M_rep))
    delta = B0 - B1                                  # hiding threshold
    proof = math.sqrt(B0 * B0 - B1 * B1)             # support-containment threshold
    ratio = math.sqrt(2.0 * B0 / delta - 1.0)        # thm:compactness(3)
    lam_rep = math.log(M_rep / 2.0)                  # Lambda from the repetition rate
    lam_rad = D * math.log(B0 / B1)                  # Lambda from the radii
    bound3 = math.sqrt(2.0 * D / lam_rep - 1.0)      # thm:compactness(3), on the ratio
    bound4 = math.sqrt(2.0 * D / lam_rep)            # thm:compactness(4), on theta
    return dict(B0=B0, B1=B1, D=D, M_rep=M_rep, delta=delta, proof=proof,
                ratio=ratio, lam_rep=lam_rep, lam_rad=lam_rad,
                bound3=bound3, bound4=bound4)


def _agree(got, want, decimals):
    """True iff `got` printed to `decimals` places equals `want` printed likewise."""
    return ("%.*f" % (decimals, got)) == ("%.*f" % (decimals, want))


def check(table=None, out=sys.stdout):
    """Recompute, print, compare.  Returns the number of failed comparisons."""
    table = TABLE if table is None else table
    failures = []

    out.write("thresholds of the compactness obstruction, recomputed from "
              "B0, B1, D and M_rep\n")
    out.write("(an idealised continuous model: a DISTANCE from conditional "
              "hiding, not an amplitude)\n\n")

    hdr = ("%-12s %10s %10s %6s %12s %10s %12s %12s %10s"
           % ("set", "B0", "B1", "D", "Delta", "sqrt(B0^2-B1^2)", "ratio",
              "Lambda=ln(Mrep/2)", "D ln(B0/B1)"))
    out.write(hdr + "\n")
    out.write("-" * len(hdr) + "\n")

    rows = []
    for p in _params.ALL:
        t = thresholds(p)
        rows.append((p, t))
        out.write("%-12s %10.2f %10.2f %6d %12.4f %15.6f %12.6f %17.8f %11.8f\n"
                  % (p.name, t["B0"], t["B1"], t["D"], t["delta"], t["proof"],
                     t["ratio"], t["lam_rep"], t["lam_rad"]))

    out.write("\nthm:compactness(3): the ratio is bounded below by "
              "sqrt(2 D / Lambda - 1):\n")
    for p, t in rows:
        ok = t["bound3"] <= t["ratio"] + 1e-9
        out.write("  %-12s  sqrt(2*%d/%.8f - 1) = %10.6f   <=   ratio %10.6f   %s\n"
                  % (p.name, t["D"], t["lam_rep"], t["bound3"], t["ratio"],
                     "ok" if ok else "VIOLATED"))
        if not ok:
            failures.append("%s: thm:compactness(3) bound %.6f exceeds the "
                            "realised ratio %.6f" % (p.name, t["bound3"], t["ratio"]))

    out.write("\nthm:compactness(4): sqrt(2 D / Lambda) bounds THETA, the mask-radius\n"
              "inflation -- a different quantity from the ratio.  It is printed next to\n"
              "the ratio because the paper does, as a TRANSCRIPTION check: part (3)\n"
              "makes the two agree, so agreement verifies nothing about the theorem.\n")
    for p, t in rows:
        out.write("  %-12s  sqrt(2*%d/%.8f) = %10.6f   (ratio %10.6f, "
                  "difference %+.2e)\n"
                  % (p.name, t["D"], t["lam_rep"], t["bound4"], t["ratio"],
                     t["bound4"] - t["ratio"]))

    out.write("\nchecked against the paper's table:\n")
    for p, t in rows:
        want = table.get(p.name)
        if want is None:
            failures.append("%s: no table row to check against" % p.name)
            out.write("  %-12s  NO TABLE ROW\n" % p.name)
            continue
        w_delta, w_proof, w_ratio, w_closed = want
        for label, got, wanted, dec in (
                ("Delta", t["delta"], w_delta, 2),
                ("sqrt(B0^2-B1^2)", t["proof"], w_proof, 2),
                ("ratio", t["ratio"], w_ratio, 3),
                ("sqrt(2D/Lambda)", t["bound4"], w_closed, 3)):
            ok = _agree(got, wanted, dec)
            out.write("  %-12s  %-16s computed %.*f   table %.*f   %s\n"
                      % (p.name, label, dec, got, dec, wanted,
                         "ok" if ok else "MISMATCH"))
            if not ok:
                failures.append("%s %s: computed %.*f, table %.*f"
                                % (p.name, label, dec, got, dec, wanted))

    out.write("\nLambda cross-check (ln(M_rep/2) against D ln(B0/B1); they agree "
              "only to the\nprecision the radii are printed at, so this is a "
              "consistency reading, not an assert):\n")
    for p, t in rows:
        out.write("  %-12s  %.8f  vs  %.8f   (relative %.2e)\n"
                  % (p.name, t["lam_rep"], t["lam_rad"],
                     abs(t["lam_rep"] - t["lam_rad"]) / t["lam_rep"]))

    out.write("\n%d table comparisons and %d inequality assertions over %d "
              "parameter sets\n" % (4 * len(rows), len(rows), len(rows)))
    return failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true",
                    help="prove the FAIL path fires: run once with one table "
                         "cell deliberately wrong, and require a FAIL")
    args = ap.parse_args(argv)

    try:
        failures = check()
    except Exception as exc:
        sys.stderr.write("CANNOT RUN: %s\n" % (exc,))
        return EX_CANNOT_RUN

    if failures:
        print("\nFAIL  %d comparison(s) disagree with the paper:" % len(failures))
        for f in failures:
            print("      %s" % f)
        return EX_FAIL
    print("\nPASS  every recomputed threshold matches the paper's table at the "
          "precision it prints.")

    if args.selftest:
        print("\n--- selftest: the same check with one table cell corrupted ---")
        bad = dict(TABLE)
        bad["HAETAE-180"] = (7.28, 516.35, 70.928, 70.915)   # last digit wrong
        import io as _io
        sink = _io.StringIO()
        red = check(table=bad, out=sink)
        if not red:
            print("SELFTEST FAIL  a wrong table value did NOT make the check red.")
            return EX_FAIL
        print("the corrupted cell (HAETAE-180 ratio 70.927 -> 70.928) makes it red:")
        for f in red:
            print("      %s" % f)
        print("SELFTEST PASS  the red input is named and it really turns the "
              "check red.")
    return EX_PASS


if __name__ == "__main__":
    sys.exit(main())
