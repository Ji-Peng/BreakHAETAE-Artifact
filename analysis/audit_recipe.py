#!/usr/bin/env python3
"""Structural quantizer diagnostics and the scope of a supplied pilot profile.

This program supplies deterministic diagnostics used by the paper's
certificate-checking recipe.  It is not a proof checker: it does not verify
full accepted-kernel hypotheses, public-pullback parity, or a nonzero D4
pairing.  It reads no signatures and runs no signing experiment.

S2-ABSENT means that an explicitly instantiated supplied profile declares
no bimodal branch sign, so the specified branch-correlated pilot class does
not apply to that profile.  It is not a full implementation certificate or
a general security statement.  Unknown or uninstantiated profiles and all
other rows receive UNRESOLVED: no absence or leakage certificate established.

V is the exhaustively computed violation count for one prescribed commitment
quantizer reflection.  The fixed-point labels and self-dual arc widths are
separate local diagnostics.  Neither V=0 nor V>0 decides an accepted-law
pairing.  A candidate pilot string is not evidence of its public parity or
its accepted covariance with a branch.
"""

import argparse
import sys

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

import fold


# --- Supplied structural descriptions, not mechanically checked proofs -----
# branch_sign is a specification-profile fact: True declares a bimodal branch,
# False explicitly declares its absence, and an unspecified value is not False.
# The ML-DSA profiles below declare no such branch.  This is the sole supplied
# fact used for the narrow S2-ABSENT status; it is independent of the V count.
#
# pilot is only a candidate expression.  Its presence does not prove accepted
# branch correlation or public-pullback parity.  None means that no candidate
# is registered here, not that all possible public pilots have been excluded.
#
# quantizer alpha=None denotes an identity map, whose local V is zero.  It says
# nothing about the mask law, the complete accepted kernel, or other stages.
# instantiated records the scope of the supplied profile.  Uninstantiated or
# unspecified profiles have their diagnostics reported without a certificate.
# The BLISS profile describes the uninstantiated SIS variant, not the deployed
# NTRU parameter sets.  No D4 measurement or general S1 proof is supplied here.
#
# WHICH MODULUS THIS ROW RUNS AT, recorded 2026-08-30.  It runs at 12289,
# which is q, while the paper says this variant's quantiser is the identity
# on Z_2q -- at q = 12289 that is 24578.  Both are right and the difference
# is deliberate.  DDLL13 Algorithm 1 really does hash A y mod 2q at full
# precision, so 2q is the variant's own commitment modulus and the paper's
# sentence is about the scheme.  This row is about what can be enumerated:
# an identity quantiser reads V = 0 on every Z_M -- `control_identity` is
# checked at four separate moduli -- and 12289 is the modulus the ring
# parameter sets of DDLL13 Section 4 instantiate, whereas the SIS variant
# never has been instantiated at all, which is the same fact the
# `instantiated` flag above records.  The paper states this difference in
# its own printed prose, in the fold-enumeration appendix, rather than
# leaving a reader to meet it here first.  Do not 'fix' either side into
# agreement on its own: that appendix names 12289 on the page, so moving
# this row to 24578 would only swap which side of the mismatch is stale.
SCHEMES = [
    # name,          modulus,    alpha,                      m,   branch, pilot, instantiated
    ("ML-DSA-44",    fold.Q_DIL, 2 * ((fold.Q_DIL - 1) // 88), 44, False, None, True),
    ("ML-DSA-65",    fold.Q_DIL, 2 * ((fold.Q_DIL - 1) // 32), 16, False, None, True),
    ("ML-DSA-87",    fold.Q_DIL, 2 * ((fold.Q_DIL - 1) // 32), 16, False, None, True),
    ("BLISS",        12289,      None,                        None, True, "<z1[0], c>", False),
    ("HAETAE-120",   fold.M_HAETAE, 512, 252, True, "<z1[0], c>", True),
    ("HAETAE-180",   fold.M_HAETAE, 512, 252, True, "<z1[0], c>", True),
    ("HAETAE-260",   fold.M_HAETAE, 256, 504, True, "<z1[0], c>", True),
]

# Tie rule on the unsigned representative, read off each standard rather than
# assumed: FIPS 204 Sec. 2.3 fixes mod^pm on (-alpha/2, +alpha/2], i.e. the tie
# rounds DOWN; the HAETAE hint decomposition rounds UP.  This is not a detail --
# the same modulus with the other tie gives a different count, so the rule has
# to come from the specification.
TIE = {"ML-DSA-44": "down", "ML-DSA-65": "down", "ML-DSA-87": "down",
       "HAETAE-120": "up", "HAETAE-180": "up", "HAETAE-260": "up"}

# A scheme that quantises must say which way its ties go, and a scheme that does
# not quantise must not carry a bucket count.  Checked here, at import, so that
# adding a row cannot produce a half-specified one that only fails part way
# through a run.
for _name, _M, _alpha, _m, _branch, _pilot, _inst in SCHEMES:
    if _alpha is None:
        assert _m is None, "%s: no quantiser, so no bucket count" % _name
    else:
        assert _m is not None, "%s: quantiser needs a bucket count" % _name
        assert _name in TIE, "%s: quantiser needs a tie rule" % _name


# --- Step 4: the labels at Fix(R_o), AND the widths of their arcs ----------
#
# Algorithm 1 step 4 assigns "the labels at Fix(R_o) and the widths of their
# arcs", and the two halves do different work.  The fixed-point theorem is an
# IFF: V(Q) = 0 exactly when (i) every fixed point of the commitment
# reflection receives a self-dual label AND (ii) every two-element orbit
# receives a mirror label pair.  On HAETAE clause (i) HOLDS -- both fixed
# points do receive self-dual labels -- so every violation sits on a
# two-element orbit and clause (ii) is what fails.  A step 4 that counted
# fixed points and stopped therefore returns a PASS on the scheme this paper
# breaks, which is precisely why the widths are in the step.
#
# The width parity is the theorem's "moreover, IF V(Q) = 0" consequence.  It
# is the DIAGNOSTIC that exposes the clause-(ii) failure, never the failure
# condition itself, and there is no third clause of the iff for a scheme to
# fail instead.  Both directions of that confusion have been made before; do
# not restate parity as a clause of the iff, and do not move the failure off
# clause (ii).
#
# WHY THE PREMISE IS LOAD-BEARING -- DO NOT REDUCE THIS TO "EVEN WIDTH IS BAD".
# An arc of w consecutive residues starting at t has midpoint (2t + w - 1)/2,
# which is a lattice point exactly when w is ODD, and the arc is
# reflection-invariant exactly when that midpoint is 0 or M/2.  So the parity
# a self-dual arc owes is fixed by where it sits:
#     it contains a lattice fixed point -> ODD width, centred on that point
#     it contains none                  -> EVEN width, centred on the
#                                          half-integer M/2, which needs M odd
# ML-DSA-44 is the standing counterexample to the simplified rule: its second
# self-dual label, 22, spans an arc of width 190464, which is EVEN, and its V
# is 0.  That arc contains no fixed point (M is odd, so Fix(R_o) = {0}), so
# even is exactly what the theorem asks of it.  A parity check written without
# the premise would falsely fail this local ML-DSA arc diagnostic.
#
# Nothing here is hardcoded.  The widths are counted off the same label array
# step 5 counts violations on, so perturbing a row's parameters moves them,
# and a wrong expected value cannot be smuggled in as a constant.


def fixed_points(M):
    """Fix(R_o) for R_o : g -> -g on Z_M.

    {0} when M is odd; {0, M/2} when M is even, the second point existing only
    because M/2 is then a residue.  That is the whole of the modulus-parity
    story at this layer.
    """
    return [0] + ([M // 2] if M % 2 == 0 else [])


def self_dual_labels(m_labels):
    """Labels fixed by the label involution b -> -b, i.e. 2b = 0 mod m.

    The prescribed label involution for this quantizer diagnostic is
    b -> -b.  This does not assert linearity of verifier reconstruction or
    symmetry of a public response law.
    """
    return [0] if m_labels % 2 else [0, m_labels // 2]


def _as_arc(idx, M):
    """(is_arc, width, start) for a sorted residue set, read cyclically.

    A level set is one arc iff its residues run consecutively around the
    circle, which permits exactly one gap and only where the set wraps through
    0 -- HAETAE's label-0 level set does wrap, spanning -258..255.
    """
    w = int(idx.size)
    if w == 0:
        return False, 0, -1
    if w == M:
        return True, M, 0
    gaps = np.nonzero(np.diff(idx) != 1)[0]
    if gaps.size == 0:
        return True, w, int(idx[0])
    if gaps.size == 1 and int(idx[0]) == 0 and int(idx[-1]) == M - 1:
        return True, w, int(idx[int(gaps[0]) + 1])
    return False, w, -1


def self_dual_arcs(label_of, M, m_labels):
    """Step 4's P: each self-dual label, its arc, and that arc's width parity.

    One chunked pass over every residue class of Z_M -- exhaustive, no
    sampling.  `label_of(block)` returns the labels of a residue block, the
    same contract fold.p1_count takes, so steps 4 and 5 read one quantiser and
    cannot drift apart.
    """
    fixed = fixed_points(M)
    wanted = self_dual_labels(m_labels)
    parts = dict((b, []) for b in wanted)
    for lo in range(0, M, fold.CHUNK):
        hi = min(lo + fold.CHUNK, M)
        r = np.arange(lo, hi, dtype=np.int64)
        lab = label_of(r)
        for b in wanted:
            hit = r[lab == b]
            if hit.size:
                parts[b].append(hit)

    out = []
    for b in wanted:
        idx = (np.concatenate(parts[b]) if parts[b]
               else np.empty(0, dtype=np.int64))
        is_arc, width, start = _as_arc(idx, M)
        rec = dict(label=b, width=width, start=start, is_arc=is_arc,
                   holds=[], wants=None, parity=None, ok=None, why=None)
        if not is_arc:
            # The theorem's parity clause is stated for a self-dual level set
            # THAT IS AN ARC.  Reporting a pass here would certify something
            # the theorem never said, so this reports neither pass nor fail.
            # An EMPTY level set is a different fact from a level set that is
            # not one arc, and the two must not print as one sentence: an
            # empty one means Q is not surjective, which the theorem assumes.
            rec["note"] = (
                "level set is empty -- Q is not surjective, which the theorem "
                "assumes" if width == 0 else
                "level set is not a single arc -- the parity clause does not "
                "apply")
            out.append(rec)
            continue
        rec["holds"] = [g for g in fixed if (g - start) % M < width]
        rec["wants"] = "odd" if rec["holds"] else "even"
        rec["parity"] = "odd" if width % 2 else "even"
        rec["ok"] = rec["parity"] == rec["wants"]
        if rec["holds"]:
            where = "holds fixed point %s" % ", ".join(
                str(g) for g in rec["holds"])
        else:
            where = "holds no fixed point"
        rec["note"] = ("width %d %s, %s -> wants %s  %s"
                       % (width, rec["parity"], where, rec["wants"],
                          "ok" if rec["ok"] else "FAIL"))
        if not rec["ok"]:
            rec["why"] = (
                ("an even-width arc has a half-integer centre, so it",
                 "cannot sit on the fixed point %d it contains" % rec["holds"][0])
                if rec["parity"] == "even" else
                ("an odd-width arc is centred on a lattice point, and",
                 "this one contains no fixed point to be centred on"))
        out.append(rec)
    return out


def certificate_status(branch, instantiated):
    """Scope an explicitly supplied profile; do not infer S1 or D4 from V.

    An unspecified flag is not an absence fact.  There is intentionally no
    Boolean input that can claim a general proof or witness was verified.
    """
    if instantiated is not True:
        return "UNRESOLVED", (
            "the supplied profile is uninstantiated or unspecified; "
            "certificate withheld, full-kernel/public-parity/D4 evidence "
            "not verified")
    if branch is False:
        return "S2-ABSENT", (
            "the supplied structural profile declares no bimodal branch; "
            "only its specified branch-correlated pilot route is absent, "
            "not a full implementation certificate")
    return "UNRESOLVED", (
        "full accepted-kernel and public-parity premises, an S1 proof, and "
        "a nonzero D4 pairing are not verified by this enumeration")


def audit(name, M, alpha, m, branch, pilot, instantiated=None, verbose=True):
    """Return (status, V, arc_diagnostic) for one supplied parameter profile.

    The arc diagnostic checks fixed-point labels and the necessary width
    parity of self-dual arcs; a pass alone does not establish V=0.  Both
    local diagnostics run regardless of whether the profile has a branch.
    A pilot string or a zero/nonzero V never supplies an S1 or D4 proof.
    """
    if verbose:
        print("--- %s ---" % name)
        print("  1  commitment reflection R_o(g) = -g on Z_%d" % M)
        print("     response-law and public-pullback symmetry are not verified")
        print("  2  deterministic-stage checks alone do not prove S1;")
        print("     mask, acceptance and reconstruction effects are not excluded")
        print("  3  full accepted-kernel (H) and public parity: not verified;")
        print("     hash position alone does not screen a stage")
        if pilot is None:
            print("     no candidate pilot registered; class absence is not proved")
        else:
            print("     candidate pilot expression (unverified): %s" % pilot)
        print("     next: the specified commitment quantizer only")

    # Step 4: the labels at Fix(R_o) and the widths of their arcs.  Step 5:
    # the obstruction count.  Both come from one exhaustive enumeration over
    # every residue class -- no sampling, no randomness.
    if alpha is None:
        # No quantiser: the commitment is hashed at full precision, so Q is the
        # identity on Z_M and every residue pairs with its own negation.  The
        # scheme names no bucket count, so `m` is None in the table above; the
        # label count of the identity map is the modulus itself, and that is
        # the count step 5 reports.  Formatting `m` unconditionally would abort
        # the whole run on this row -- after the ML-DSA verdicts and before any
        # HAETAE verdict had printed -- which is why the label count is resolved
        # here rather than assumed to exist.
        m_labels = M
        label_of = lambda blk: np.asarray(blk, dtype=np.int64)
        V, at_fixed = fold.control_identity(M), 0
    else:
        m_labels = m
        labels, _ = fold.quantiser(M, alpha, m, "unsigned", TIE[name])
        label_of = lambda blk: labels[blk]
        res = fold.p1_count(label_of, M, m)
        V, at_fixed = res["total"], res["at_fixed"]

    # Step 4, first half: the labels at Fix(R_o), which is clause (i).
    fixed = fixed_points(M)
    fixed_labels = [int(label_of(np.array([g], dtype=np.int64))[0])
                    for g in fixed]
    cond_i = all((2 * b) % m_labels == 0 for b in fixed_labels)
    # Clause (i) and "no violation sits at a fixed point" are the same
    # statement -- at a fixed point R_o(g) = g, so the equivariance test reads
    # 2Q(g) = 0 mod m -- and they are reached here by two different routes,
    # one from the labels and one from step 5's enumeration.  If they ever
    # disagree, one of the two is wrong and the run must not continue.
    assert cond_i == (at_fixed == 0), \
        "%s: clause (i) and the fixed-point violation count disagree" % name

    # Step 4, second half: the widths of those arcs.  This is what bites.
    arcs = self_dual_arcs(label_of, M, m_labels)
    decidable = [a for a in arcs if a["is_arc"]]
    parity_ok = all(a["ok"] for a in decidable)
    if not decidable:
        step4 = "n/a"
    elif cond_i and parity_ok:
        step4 = "pass"
    else:
        step4 = "FAIL"

    # The theorem is an iff and the parity statement is its consequence, so
    # V = 0 forces every self-dual arc to carry the determined parity; step 4
    # reads the contrapositive.  Assert that IMPLICATION and never either
    # side's value.  Asserting "the safe scheme must read zero" is the
    # circular calibration that retired the earlier fold checker -- it makes a
    # tool agree with its author by construction -- and this file has to stay
    # clear of it.
    assert V != 0 or (cond_i and parity_ok), \
        "%s: V = 0 while step 4 fails -- thm:fixedpoint forbids that" % name

    if verbose:
        print("  4  Fix(R_o) = {%s}, labels there %s -- clause (i) %s"
              % (", ".join(str(g) for g in fixed),
                 ", ".join(str(b) for b in fixed_labels),
                 "holds, all self-dual" if cond_i
                 else "FAILS, a label is not self-dual"))
        for a in arcs:
            print("     label %3d arc: %s" % (a["label"], a["note"]))
        if step4 == "pass":
            print("     P: clause (i) holds and every self-dual arc carries the")
            print("        width parity the theorem determines -- step 4 passes")
        elif step4 == "FAIL":
            for a in [x for x in decidable if not x["ok"]]:
                print("     P: label %d wants %s width and has %s width %d --"
                      % (a["label"], a["wants"], a["parity"], a["width"]))
                for line in a["why"]:
                    print("        %s" % line)
            if cond_i:
                print("     => step 4 FAILS on clause (ii).  Clause (i) holds, so")
                print("        counting fixed points and stopping would have passed.")
            else:
                print("     => step 4 FAILS on clause (i): a fixed point of R_o gets")
                print("        a label that is not self-dual.")
        print("  5  V = #{r : Q(-r) != -Q(r) mod %d} = %d  (over all %d residues)"
              % (m_labels, V, M))
        if alpha is None:
            print("     (no quantiser: Q = identity on Z_%d, so the label count"
                  " is the modulus)" % M)

    status, why = certificate_status(branch, instantiated)
    if verbose:
        print("  => %s" % status)
        print("     %s" % why)
        print()
    return status, V, step4


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true", help="print only the summary")
    args = ap.parse_args()

    print("=" * 74)
    print("STRUCTURAL QUANTIZER DIAGNOSTICS AND PILOT-ROUTE SCOPE")
    print("=" * 74)
    print("Inputs are supplied structural descriptions and quantizer parameters.")
    print("This program is not a proof checker. No signature is read.")
    print()

    rows = []
    for name, M, alpha, m, branch, pilot, inst in SCHEMES:
        status, V, arc = audit(name, M, alpha, m, branch, pilot, inst,
                               verbose=not args.quiet)
        rows.append((name, V, arc, status))

    print("=" * 74)
    print("%-14s %10s   %-8s %s" % ("parameter set", "V", "arc check", "status"))
    print("-" * 74)
    for name, V, arc, status in rows:
        print("%-14s %10d   %-8s %s" % (name, V, arc, status))
    print("=" * 74)
    for prefix in ("ML-DSA", "HAETAE"):
        values = [V for name, V, _, _ in rows if name.startswith(prefix)]
        if values:
            print("Enumerated V (%s): %s" %
                  (prefix, ", ".join(str(V) for V in values)))
    for profile, row in zip(SCHEMES, rows):
        if profile[-1] is not True:
            print("%s: supplied profile uninstantiated or unspecified; "
                  "V=%d, certificate withheld." % (row[0], row[1]))
    print()
    print("S2-ABSENT uses only an explicit no-bimodal-branch declaration in an")
    print("instantiated supplied profile. It excludes that branch-correlated")
    print("pilot route only, not all public statistics or an implementation.")
    print("UNRESOLVED means no certificate established: this program verifies")
    print("neither a full accepted-kernel/S1 proof nor public-pullback parity")
    print("nor a nonzero D4 pairing. Candidate expressions are not witnesses.")
    print()
    print("V tests one prescribed quantizer reflection. Zero or nonzero V")
    print("alone proves no accepted-law leakage or absence statement.")
    print("The arc check tests fixed-point labels and necessary width parity;")
    print("a pass is not equivalent to V=0. The local implication V=0 => arc")
    print("check passes is tested by the enumeration, not by expected counts.")
    print("Exit zero means these diagnostics completed, not that all rows")
    print("received an absence or leakage certificate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
