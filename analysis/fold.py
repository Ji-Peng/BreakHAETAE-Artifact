#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""reflection_defect -- ONE criterion for "does the commitment high-bits
quantiser respect the reflection pairing", enumerated exhaustively over every
residue class, for every deployed parameter set, with controls.

WHY THIS FILE EXISTS
====================
Three mutually inconsistent readings of "the fold defect" were in circulation:

    a first reading .......................  ML-DSA-44: 0     HAETAE-120: 756
    a second, independent enumeration .....  ML-DSA-44: 88    HAETAE-120: 756
                                             ML-DSA-65/87: 32   (half-even: 504/44)

This file settles it.  The headline result, established below by exhaustive
enumeration and by an algebraic identity that is verified on a sweep:

    *** ALL THREE USED THE SAME CRITERION.  THEY USED DIFFERENT QUANTISERS. ***

The "88" arm rounds the unsigned representative with a round-half-UP tie.
Dilithium's Decompose rounds with a round-half-DOWN tie -- FIPS 204 defines
mod^pm(alpha) on the range (-alpha/2, +alpha/2] (FIPS 204 Sec. 2.3, and
Sec. 7.4 spells the top bucket out as r_0 in [-(alpha/2)+1, alpha/2]), and
pq-crystals/dilithium ref/rounding.c implements exactly that.  Under the
half-up tie the count is 88; under the shipped half-down tie it is 0.  Both are
correct arithmetic; only one of them is Dilithium.

Everything the enumeration finds collapses into one closed form, verified over
a two-dimensional sweep in --separation:

        V  =  m * |rot|,        rot  =  s + eps(tie),        s := M - m*alpha

    m      number of on-the-wire labels
    alpha  nominal bucket width (EVEN for every scheme considered)
    s      "spare" residues the fold has to absorb (s = M mod alpha)
    eps    +1 for a half-UP tie, 0 for a symmetric tie (half-even / half-to-zero
           / half-away) applied to the UNSIGNED representative, -1 for half-DOWN

    HAETAE-120/180  s=2, eps=+1 -> rot=3 -> V=252*3 =  756   (alpha=512)
    HAETAE-260      s=2, eps=+1 -> rot=3 -> V=504*3 = 1512   (alpha=256)
    ML-DSA-44       s=1, eps=-1 -> rot=0 -> V= 44*0 =    0   (alpha=190464)
    ML-DSA-44 IF it used half-up ....... rot=2 -> V= 44*2 =   88   <- the "88"
    ML-DSA-44 IF it used half-even ..... rot=1 -> V= 44*1 =   44   <- the "44"
    ML-DSA-65/87 IF it used half-up .... rot=2 -> V= 16*2 =   32   <- the "32"

and the DENSITY is therefore, to within s/(m*alpha) < 1e-5,

        V / M  =  m*|rot| / (m*alpha + s)  ~=  |rot| / alpha .

So the reported "558x density gap = 372x bucket width * 1.5x parity" is
arithmetically right and structurally misleading: the 1.5 is rot 3/2, i.e.
(s=2,eps=+1) against (s=1,eps=+1) -- a comparison at a tie rule Dilithium does
NOT use.  At the tie rule each design actually ships, the comparison is 3 vs 0.
See --separation for the full factorisation, both ways.


PART 1 -- THE CANDIDATE CRITERIA, WRITTEN OUT
=============================================
Common setting.  Let M be the commitment modulus (Dilithium: M = Q = 8380417;
HAETAE: M = 2q = 129026, for EVERY mode -- params.h defines DQ = Q<<1 outside
the per-mode blocks, and D is the verification-key compression parameter, not
the commitment modulus).  Let Q_map : Z_M -> L be the high-bits quantiser and
L the label alphabet.  The reflection is

        R : Z_M -> Z_M,   R(r) = (-r) mod M = (M - r) mod M .

Note that "r |-> -r mod M" and "r |-> M - r" are THE SAME MAP on Z_M (they
differ only in the choice of the representative written down for r = 0), so
that is not a source of disagreement.  Likewise, whether the DOMAIN is written
as [0, M) or as the centred set is a relabelling of the same residues and
cannot change any count.  What does change the count is which representative
the QUANTISER rounds -- that is a different function, not a different criterion.

  P1  EQUIVARIANCE MOD m  ("the canonical criterion")
      L = Z_m with m = the number of labels that are actually packed and
      hashed (m = 252 / 504 for HAETAE, 44 / 16 for ML-DSA).  Residue r
      VIOLATES iff  Q_map(R(r)) != (-Q_map(r)) mod m.  Counted per residue,
      so the count lies in [0, M].
      => This is the `v_fixed` variant, and it is also exactly the
         "equivariance criterion" lab(-r) == -lab(r) mod m used by the
         enumeration that reported 88, and also exactly the pointwise check
         that sec:nonodd-general describes in words.  THEY ARE ONE CRITERION.

  P2  FIXED-POINT / ORBIT STRUCTURE  (the form thm:fixedpoint states)
      Q_map is "reflection-odd" iff (i) every lattice fixed point of R maps to
      a SELF-DUAL label (2b = 0 mod m), and (ii) every 2-orbit {g,-g} maps to a
      mirror label pair {b,-b}.
      => This is LOGICALLY EQUIVALENT to "P1 count == 0": (i) is the
         restriction of the P1 condition to Fix(R) and (ii) is its restriction
         to the 2-orbits, and Z_M is the disjoint union of the two.  P2 is a
         RESTATEMENT of P1, not an independent criterion.  Its content is not
         the equivalence but the COUNTING corollary drawn from it (lem:obstruction).
         This file asserts the equivalence on every arm it enumerates, and it
         reports the split of the violation count into "at fixed points" and
         "on 2-orbits" -- which turns out to matter (see PART 4).

  P3  SIGNED-INTEGER ODDNESS  (no reduction)
      L = Z (signed labels), r violates iff Q_map(R(r)) != -Q_map(r) OVER THE
      INTEGERS.  Strictly stronger than P1: two labels that differ by exactly m
      are a P3-violation and a P1-non-violation.
      => This is where the recorded "exactly 1 violation, at g = q" comes from.
         It is NOT the label-layer criterion (see PART 2); it is the criterion
         for the CENTRED-VALUE map, a different pipeline stage.

  P4  TWISTED EQUIVARIANCE  (exists SOME involution)
      Q_map is equivariant for SOME involution tau on L: Q_map . R = tau . Q_map.
      Weaker than P1 (P1 fixes tau = negation).  Reported as
      min over tau of #{r : Q_map(R(r)) != tau(Q_map(r))}, with tau taken as
      the best label-wise match and checked to be an involution.

  P5  SETWISE / PER-BUCKET
      Number of buckets B_h whose mirror R(B_h) is not itself a bucket.
      Bounded by m, hence on a completely different scale from P1..P4;
      reported only to show that "per residue vs per bucket" is NOT what
      separates 756 from 1.


PART 2 -- WHICH CRITERION THE THEORY NEEDS, AND WHY THE OTHERS DO NOT COUNT
===========================================================================
The theory (thm:pairing = T1, lem:equivariance = T2) needs exactly ONE thing
from a deterministic pipeline stage T: that its pushforward T_# commute with
the parity projectors P_pm = (I +- R_#)/2, so that mu_odd = 0 propagates.  For
a map T : X -> Y that means

        T . R_X  =  R_Y . T                                            (*)

where R_X and R_Y are the reflection actions on the stage's INPUT and OUTPUT.
R_X is fixed by the bimodal symmetry (y |-> -y induces g |-> -g on the
commitment residue).  R_Y is NOT free: (*) only chains to the next stage if
R_Y is the involution the next stage in turn intertwines.  Downstream of the
high-bits quantiser the labels are consumed by exactly two things, and BOTH are
Z_m-linear:

   (a) the hint, h = HighBits(w) - HighBits(w - 2*round(z2))  mod^+ m  -- a
       SUBTRACTION in Z_m;
   (b) the verifier's reconstruction, z2 ~ w*alpha - highbits
       (polyveck_mul_alpha in polyvec.c) -- multiplication by alpha, i.e. a
       Z-linear lift Z_m -> Z_{2q}, whose target carries the reflection
       g |-> -g.

A group homomorphism intertwines the residue-side negation with exactly one
involution on Z_m, namely R_Y(b) = -b.  Any other involution (a "twisted" tau,
e.g. b |-> -b - 2j, which is what allowing an arbitrary label offset amounts
to) would force the verifier's reconstruction to become AFFINE with a nonzero
shift, i.e. a different scheme.

    ==> The criterion the theory needs is P1, with tau = negation and with m
        equal to the ON-THE-WIRE label count.  P2 is the same criterion in
        structural clothing.  P4 is a strictly weaker necessary condition and
        is legitimate only for a redesigned downstream.  P3 answers a question
        about a DIFFERENT stage (the centred-value map used for low bits,
        norms and the toy accumulator) and must not be used on labels: doing so
        double-counts the cval obstruction as if it were a fold defect.

This is not a matter of taste, and no criterion may be chosen because it gives
a nicer number.


PART 3 -- THE THREE DESIGN CLASSES  (this is the part the paper was missing)
===========================================================================
"Can the defect be driven to zero?" has THREE different answers depending on
which family of quantisers you are allowed to redesign into.  Conflating them
is what made "even remainder is the defect" look alternately true and false.

  Q_unif  UNIFORM WIDTH -- what is actually deployed.  m-1 arcs of width
          exactly alpha and one arc of width alpha + s absorbing the s = M mod
          alpha spares (this is precisely the "shift + top-bucket fold" idiom,
          and it is what makes the verifier's reconstruction the LINEAR map
          b |-> b*alpha).  This is not an idealisation: the HAETAE reference tree 
          polyvec.c:417 polyveck_mul_alpha() is literally
          _mm256_slli_epi32(u, LOG_ALPHA_HINT), i.e. a left shift, and
          sign.c:384 uses it to rebuild z2 from the packed labels.  A quantiser
          with non-uniform arc widths cannot be inverted by a shift.)
          THEOREM (proved in the docstring of uniform_class_feasible(), and
          brute-forced on small cases by --classes):
              with alpha EVEN and m >= 2, a reflection-equivariant labelling
              exists in Q_unif  <==>  alpha + s is odd  <==>  s odd  <==> M odd.
          Dilithium: M = Q odd  -> feasible, AND the shipped code attains it.
          HAETAE:    M = 2q even -> IMPOSSIBLE.  Measured floor over all
          rotations: V = m (density 1/alpha), never 0.

  Q_contig  CONTIGUOUS, ARBITRARY ARC WIDTHS.  Each bucket is one arc of Z_M,
          labels in cyclic order, but widths may differ.  Costs a redesign of
          polyveck_mul_alpha / make_hint / use_hint / packing (structural F4).
              feasible <==> NOT (M even and m odd)   [m >= 2]
          i.e. omega(M, m) = 1[M even and m odd] = 0 for BOTH schemes.
          HAETAE reaches 0 here with two odd self-dual arcs (513 + 513).

  Q_any   ARBITRARY PARTITIONS (labels need not be contiguous).  Same
          criterion as Q_contig -- contiguity is not the obstruction.

  ==> "an even remainder causes the defect" is TRUE in Q_unif and FALSE in
      Q_contig.  The accompanying paper proves the Q_contig statement and then
      uses it to retract the parity narrative wholesale; that retraction goes
      one step too far.  See PART 4 and the report.


PART 4 -- WHAT THE ENUMERATION SAYS ABOUT thm:fixedpoint's DIAGNOSTIC VALUE
==========================================================================
For the SHIPPED HAETAE fold, Q_map(0) = 0 and Q_map(q) = 126, and BOTH labels
are self-dual (2*126 = 252 = 0 mod 252).  So condition (i) of thm:fixedpoint
is SATISFIED by the shipped code, and

        0 of the 756 violations sit at a fixed point;  all 756 sit on 2-orbits.

The fixed-point framing is therefore necessary-but-not-diagnostic: it is
condition (ii), i.e. the PARITY OF THE SELF-DUAL ARC WIDTHS (514 and 512, both
even, so neither arc can be centred on its lattice fixed point), that the
shipped code fails.  This file prints that split for every arm.


CONTROLS  (deliberately NOT calibrated on ML-DSA-44, which is the disputed
          reading and would beg the question)
==========================================================================
  * IDENTITY          Q_map = id on Z_M with m = M.  Odd by construction, must
                      read 0 for every M.
  * CONSTANT          Q_map = 0 with m = 1.  Trivially equivariant, must read 0.
                      (This is the documented m = 1 exception to lem:obstruction(i).)
  * ORBIT-BUILT       a partition assembled directly out of R-orbits with
                      mirror-paired labels.  Equivariant BY CONSTRUCTION,
                      must read 0, for M odd and M even alike.
  * ROTATE-BY-DELTA   take an orbit-built (V = 0) quantiser and rotate the
                      whole partition by delta residues.  Its mirror is then
                      the original rotated by -delta, so the two differ by
                      2*delta and the count must be m*2*delta (asserted).
                      This is a POSITIVE control with a closed-form answer that
                      owes nothing to any scheme.
  * PLAIN FLOOR       Q_map(r) = floor(r/alpha) with no centring.  Known-bad,
                      must read > 0.
  * OMEGA = 1         M even and m odd: lem:obstruction says NO contiguous
                      quantiser reaches 0.  Brute-forced exhaustively on small
                      (M, m) by --classes, and spot-checked on a large instance.
  * SCALAR vs VECTOR  every reference arm is computed twice: once as the
                      mathematical formula on numpy arrays, once by a pure
                      Python loop that transcribes the C bit-twiddling
                      residue by residue.  Both must agree on all M residues.
  * REFERENCE C       both transcriptions are compiled from their own reference
                      trees and compared bit for bit over all residues
                      (the ML-DSA reference rounding.c and
                      the HAETAE reference decompose.c).  the reference trees are
                      gitignored, so a fresh clone SKIPS the Dilithium arm and
                      says so loudly; do not report a skipped run as verified.

Run:
    python3 analysis/fold.py                 # main table (the paper's counts)
    python3 analysis/fold.py --all           # every control and sweep
    python3 analysis/fold.py --json out.json # machine-readable
Single-threaded, < 400 MB peak, ~1 minute with --all.
"""
from __future__ import print_function

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import combinations

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
_ART = os.path.normpath(os.path.join(HERE, ".."))
_THIRD = os.environ.get("HAETAE_REF") or os.path.join(_ART, "third_party", "haetae-ref")

# pq-crystals/dilithium reference tree, for the ML-DSA cross-check arm.
DILITHIUM_REF = os.environ.get(
    "DILITHIUM_REF", os.path.join(_ART, "third_party", "dilithium", "ref"))


def haetae_refdir(mode):
    """Reference tree for one HAETAE parameter set.

    Upstream ships HAETAE2/, HAETAE3/ and HAETAE5/ as separate trees, each with
    a config.h that fixes HAETAE_MODE.  The parameter set is therefore chosen by
    picking the directory, never by a -D flag -- passing one would be silently
    overridden by config.h.
    """
    return os.path.join(_THIRD, "HAETAE%d" % mode, "avx2")


HAETAE_REF = _THIRD

CHUNK = 1 << 20  # residues per block, keeps peak RSS small on a busy box
# Every residue / label array is int32: the largest modulus here is 8380417 and
# the largest intermediate is (M + alpha/2) < 2^24, so int32 is safe and halves
# the footprint.  Peak memory stays small enough to run on a laptop.

# ---------------------------------------------------------------------------
# Parameters.  Straight out of the HAETAE reference params.h and
# pq-crystals/dilithium ref/params.h.
#
# HAETAE: DQ is defined ONCE, outside the per-mode blocks, as (Q << 1).  It is
# 2*Q = 129026 for EVERY mode, MODE=5 (D=0) included.  D is the verification-key
# compression parameter and has nothing to do with the commitment modulus.
# ---------------------------------------------------------------------------
Q_HAETAE = 64513
M_HAETAE = 2 * Q_HAETAE  # 129026

Q_DIL = 8380417

LEVELS = [
    # (name, M, alpha, family, extra)
    ("ML-DSA-44",   Q_DIL,    2 * ((Q_DIL - 1) // 88), "dilithium", dict(mode=2)),
    ("ML-DSA-65",   Q_DIL,    2 * ((Q_DIL - 1) // 32), "dilithium", dict(mode=3)),
    ("ML-DSA-87",   Q_DIL,    2 * ((Q_DIL - 1) // 32), "dilithium", dict(mode=5)),
    ("HAETAE-120",  M_HAETAE, 512,                     "haetae",    dict(mode=2)),
    ("HAETAE-180",  M_HAETAE, 512,                     "haetae",    dict(mode=3)),
    ("HAETAE-260",  M_HAETAE, 256,                     "haetae",    dict(mode=5)),
]


# ===========================================================================
# The quantiser family.  ONE parametric function generates every arm that has
# ever been quoted, so that "which arm" is a parameter and not a rewrite.
#
#   rep  = 'unsigned'  round the representative r in [0, M)
#        = 'centred'   round g = r if r <= M//2 else r - M
#                      (for M even this set is (-M/2, M/2]: it contains +M/2
#                      but not -M/2; the asymmetry is intrinsic, see P3)
#   tie  = 'up'    ties to the larger quotient   (NOT an odd function)
#        = 'down'  ties to the smaller quotient  (NOT an odd function)
#        = 'even'  ties to the even quotient     (ODD function of its argument)
#        = 'zero'  ties toward zero              (ODD)
#        = 'away'  ties away from zero           (ODD)
#   off  = rigid rotation of the whole partition by `off` residues
#
# The label is then reduced mod m, which is exactly what the top-bucket fold
# does (hb == m  ->  0).
# ===========================================================================
def _nearest(x, alpha, tie):
    """Nearest multiple index of `alpha`, with the named tie rule.

    x is an int64 array; alpha must be EVEN (true for every scheme here:
    HAETAE alpha in {256,512} is a power of two, Dilithium alpha = 2*gamma2).
    Returns q with |x - q*alpha| <= alpha/2.
    """
    half = alpha // 2
    q = np.floor_divide(x + half, alpha)          # numpy // floors for negatives
    is_tie = ((x + half) % alpha) == 0            # x sits exactly halfway
    if tie == "up":
        pass                                       # keep q
    elif tie == "down":
        q = q - is_tie
    elif tie == "even":
        q = q - (is_tie & ((q & 1) == 1))
    elif tie == "zero":
        q = q - (is_tie & (q > 0))
    elif tie == "away":
        q = q - (is_tie & (q <= 0))
    else:
        raise ValueError("unknown tie rule %r" % (tie,))
    return q


def quantiser(M, alpha, m, rep="unsigned", tie="up", off=0, block=None):
    """Label array for residues `block` (default: all of Z_M).

    Returns (labels mod m, signed labels) as int64 arrays.
    """
    if block is None:
        r = np.arange(M, dtype=np.int32)
    else:
        r = np.asarray(block, dtype=np.int32)
    if rep == "unsigned":
        x = r
    elif rep == "centred":
        x = np.where(r <= M // 2, r, r - M)
    else:
        raise ValueError("unknown rep %r" % (rep,))
    s = _nearest(x - off, alpha, tie)
    return s % m, s


# --- the two shipped quantisers, transcribed from C (scalar, for cross-check) --
def scalar_haetae_hb(r, alpha, M):
    """decompose_hint, the HAETAE reference decompose.c, residue by residue:

        hb       = (r + HALF_ALPHA_HINT) >> LOG_ALPHA_HINT
        edgecase = ((DQ-2)/ALPHA_HINT - (hb+1)) >> 31      (arithmetic, int32)
        hb      -= (DQ-2)/ALPHA_HINT & edgecase

    The mask is all-ones iff hb >= T := (DQ-2)/ALPHA_HINT = m, and then T is
    subtracted.  Same function as the AVX2 polyveck_highbits_hint in polyvec.c
    (which compares against T-1 and subtracts the masked T).
    """
    log_alpha = alpha.bit_length() - 1
    T = (M - 2) // alpha
    hb = (r + (alpha >> 1)) >> log_alpha
    if hb >= T:
        hb -= T
    return hb


def scalar_dilithium_a1(a, gamma2):
    """decompose()'s high bits, the ML-DSA reference rounding.c, residue by
    residue:

        a1 = (a + 127) >> 7
      #if GAMMA2 == (Q-1)/32
        a1 = (a1*1025  + (1 << 21)) >> 22
        a1 &= 15                                  # a1 == 16 -> 0
      #elif GAMMA2 == (Q-1)/88
        a1 = (a1*11275 + (1 << 23)) >> 24
        a1 ^= ((43 - a1) >> 31) & a1              # a1 == 44 -> 0
    """
    a1 = (a + 127) >> 7
    if gamma2 == (Q_DIL - 1) // 32:
        a1 = (a1 * 1025 + (1 << 21)) >> 22
        return a1 & 15
    if gamma2 == (Q_DIL - 1) // 88:
        a1 = (a1 * 11275 + (1 << 23)) >> 24
        return 0 if a1 > 43 else a1
    raise ValueError("unsupported GAMMA2 %r" % (gamma2,))


def scalar_fips204_r1(a, gamma2, q=Q_DIL):
    """FIPS 204 Algorithm 36 Decompose(r), transcribed LITERALLY from the
    standard text (not from any source tree):

        1: r+  <- r mod q
        2: r0  <- r+ mod^pm (2*gamma2)
        3: if r+ - r0 = q - 1 then r1 <- 0 ; r0 <- r0 - 1
        6: else r1 <- (r+ - r0)/(2*gamma2)

    with mod^pm defined in FIPS 204 Sec. 2.3 as the representative in
    (-alpha/2, alpha/2] for even alpha -- i.e. a round-half-DOWN tie.  This is
    the single arithmetic fact that separates 0 from 88, so it is implemented
    from the standard independently of ref/rounding.c and the two are asserted
    equal over all Q residues.
    """
    alpha = 2 * gamma2
    rp = a % q
    r0 = rp % alpha
    if r0 > alpha // 2:          # bring into (-alpha/2, alpha/2]
        r0 -= alpha
    if rp - r0 == q - 1:
        return 0
    return (rp - r0) // alpha


# ===========================================================================
# The predicates.
# ===========================================================================
def _reflect(r, M):
    return (M - r) % M


def p1_count(label_fn, M, m, want_pattern=False, alpha=None):
    """P1: #{r : Q(-r) != -Q(r) mod m}, exhaustive over Z_M, chunked.

    `label_fn(block)` must return the labels of an arbitrary residue block.
    Also returns the split into "violations at lattice fixed points of R" and
    "violations on 2-orbits", which is what distinguishes thm:fixedpoint's
    condition (i) from its condition (ii).
    """
    fixed = set([0] + ([M // 2] if M % 2 == 0 else []))
    total = 0
    at_fixed = 0
    pattern = None
    if want_pattern:
        pattern = np.zeros(alpha, dtype=np.int32)
    for lo in range(0, M, CHUNK):
        hi = min(lo + CHUNK, M)
        r = np.arange(lo, hi, dtype=np.int32)
        lab = label_fn(r)
        labn = label_fn(_reflect(r, M))
        bad = labn != (m - lab) % m
        n = int(np.count_nonzero(bad))
        total += n
        if n:
            for f in fixed:
                if lo <= f < hi and bool(bad[f - lo]):
                    at_fixed += 1
            if want_pattern:
                pattern += np.bincount(r[bad] % alpha, minlength=alpha)
    return dict(total=total, at_fixed=at_fixed, on_orbits=total - at_fixed,
                pattern=pattern)


def p2_structural(label_fn, M, m):
    """P2: thm:fixedpoint's structural form, evaluated as stated.

    (i)  every lattice fixed point of R carries a SELF-DUAL label (2b = 0 mod m)
    (ii) every 2-orbit {g,-g} carries a mirror label pair {b,-b}

    Returned as two booleans plus the fixed-point labels.  This file ASSERTS
    that (i and ii) <=> (P1 total == 0) on every arm -- i.e. that P2 is a
    restatement of P1 and not a second criterion.
    """
    fixed = [0] + ([M // 2] if M % 2 == 0 else [])
    fl = [int(label_fn(np.array([f], dtype=np.int32))[0]) for f in fixed]
    cond_i = all((2 * b) % m == 0 for b in fl)
    # (ii): the 2-orbit condition is the P1 condition off Fix(R).
    bad_orbits = 0
    for lo in range(0, M, CHUNK):
        hi = min(lo + CHUNK, M)
        r = np.arange(lo, hi, dtype=np.int32)
        lab = label_fn(r)
        labn = label_fn(_reflect(r, M))
        bad = labn != (m - lab) % m
        for f in fixed:
            if lo <= f < hi:
                bad[f - lo] = False
        bad_orbits += int(np.count_nonzero(bad))
    return dict(fixed_points=fixed, fixed_labels=fl, self_dual=[(2 * b) % m == 0 for b in fl],
                cond_i=cond_i, cond_ii=(bad_orbits == 0), bad_orbits=bad_orbits)


def p3_signed(signed_fn, M):
    """P3: signed labels, oddness over Z (NO reduction mod m).

    Strictly stronger than P1.  Reported for completeness and to explain the
    recorded "exactly 1"; NOT the label-layer criterion (see PART 2).
    """
    total = 0
    where = []
    for lo in range(0, M, CHUNK):
        hi = min(lo + CHUNK, M)
        r = np.arange(lo, hi, dtype=np.int32)
        bad = signed_fn(_reflect(r, M)) != -signed_fn(r)
        n = int(np.count_nonzero(bad))
        total += n
        if n and len(where) < 8:
            where.extend(int(v) for v in r[bad][:8])
    return dict(total=total, where=where[:8])


def p4_twisted(lab, M, m):
    """P4: allow ANY involution tau on labels, not just tau = negation.

    tau is taken as the best label-wise match, argmax_h' |R(B_h) cap B_h'|.
    If this is smaller than P1 the labelling is equivariant but for a TWISTED
    reflection -- which is only legitimate if the downstream reconstruction is
    redesigned (see PART 2).  If it equals P1, the defect is not an artefact of
    picking the wrong involution.
    """
    r = np.arange(M, dtype=np.int32)
    neg = lab[_reflect(r, M)]
    C = np.bincount(lab * m + neg, minlength=m * m).reshape(m, m)
    tau = C.argmax(axis=1)
    used = C.sum(axis=1) > 0
    tau[~used] = np.flatnonzero(~used)
    viol = int(np.count_nonzero(neg != tau[lab]))
    is_inv = bool(np.array_equal(tau[tau], np.arange(m)))
    is_neg = bool(np.array_equal(tau, (m - np.arange(m)) % m))
    return dict(total=viol, tau_is_involution=is_inv, tau_is_negation=is_neg)


def p5_setwise(lab, M, m):
    """P5: per-BUCKET count -- how many buckets B_h have R(B_h) not a bucket."""
    r = np.arange(M, dtype=np.int32)
    neg = lab[_reflect(r, M)]
    C = np.bincount(lab * m + neg, minlength=m * m).reshape(m, m)
    sizes = C.sum(axis=1)
    rowmax = C.max(axis=1)
    tgt = C.argmax(axis=1)
    ok = (rowmax == sizes) & (sizes[tgt] == sizes)
    ok |= sizes == 0
    return int(m - int(ok.sum()))


# ===========================================================================
# Arms.
# ===========================================================================
def _arm_factory(rep, tie, off=0):
    def make(M, alpha, m):
        return (lambda blk: quantiser(M, alpha, m, rep, tie, off, blk)[0],
                lambda blk: quantiser(M, alpha, m, rep, tie, off, blk)[1])
    return make


def arm_f4c(M, alpha, m):
    """F4C: the "discontinuous" fix -- start from centred+half-to-zero (already
    equivariant) and force BOTH fixed-point arcs to carry label 0, wasting the
    label m/2.  Zero violations, but discontinuous: sufficient, not necessary.
    """
    def lab(blk):
        L = quantiser(M, alpha, m, "centred", "zero", 0, blk)[0]
        return np.where(L == m // 2, 0, L)
    return lab, None


def arm_plain_floor(M, alpha, m):
    """Deliberately-bad control: floor(r/alpha) on the unsigned representative,
    no centring, no fold beyond the mod-m reduction."""
    def lab(blk):
        r = np.asarray(blk, dtype=np.int32)
        return (r // alpha) % m
    return lab, None


# name -> (builder, note).  `builder(M, alpha, m) -> (label_fn, signed_fn|None)`
# (name, builder, P3_meaningful).  P3 (signed-integer oddness, no reduction)
# is only a MEANINGFUL question for arms whose raw label is a signed centred
# quotient.  For an unsigned-representative arm the raw label is >= 0 by
# construction, so P3 fails at essentially every residue and says nothing --
# it is reported as "n/a" rather than as a huge number.
ARMS = [
    ("unsigned rep, tie half-UP     <<< SHIPPED BY HAETAE (decompose_hint)",
     _arm_factory("unsigned", "up"), False),
    ("unsigned rep, tie half-DOWN   <<< SHIPPED BY ML-DSA (FIPS204 Alg.36)",
     _arm_factory("unsigned", "down"), False),
    ("unsigned rep, tie half-EVEN",
     _arm_factory("unsigned", "even"), False),
    ("centred  rep, tie half-EVEN        [alg:symhighbits / F4B]",
     _arm_factory("centred", "even"), True),
    ("centred  rep, tie half-TO-ZERO     [F4A spare-split]",
     _arm_factory("centred", "zero"), True),
    ("centred  rep, tie half-AWAY",
     _arm_factory("centred", "away"), True),
    ("F4C discontinuous (both fp arcs -> label 0)", arm_f4c, False),
    ("CONTROL plain floor(r/alpha)  (known bad)", arm_plain_floor, False),
]

# Which arm of ARMS each scheme family actually ships.  This lives HERE, beside
# ARMS, so that "which quantiser is the deployed one" is stated once.  The
# VERDICT block at the end of main() reads its numbers out of the table it just
# printed, selected through this map; it never writes a count down.
#
# WHY THAT MATTERS.  A verdict printed as a literal string agrees with the paper
# unconditionally: perturb a parameter set and the computed table moves while
# the verdict does not, so the one line a reader is pointed at becomes the one
# line that cannot fail, and a number that cannot fail is not evidence of
# anything.  Everything below is derived from `results`, and `shipped_rows`
# refuses to guess when the association is not exact.
SHIPPED_ARM = {"haetae": 0, "dilithium": 1}
assert "SHIPPED BY HAETAE" in ARMS[SHIPPED_ARM["haetae"]][0]
assert "SHIPPED BY ML-DSA" in ARMS[SHIPPED_ARM["dilithium"]][0]


def shipped_rows(results, levels):
    """Pick, per parameter set, the row of `results` for the DEPLOYED arm.

    `results` is exactly what main_table() printed.  Matching is by exact arm
    name against ARMS, and every level of `levels` must be found exactly once,
    so a parameter set added to LEVELS cannot be silently dropped from the
    verdict, and a renamed arm fails loudly instead of quietly selecting the
    wrong row.
    """
    out = []
    for name, M, alpha, family, _extra in levels:
        arm_name = ARMS[SHIPPED_ARM[family]][0]
        hits = [r for r in results
                if r["level"] == name and r["arm"] == arm_name]
        assert len(hits) == 1, (
            "verdict/table mismatch: %d rows for %s / %r (expected exactly 1)"
            % (len(hits), name, arm_name))
        row = hits[0]
        assert row["M"] == M and row["alpha"] == alpha, (
            "verdict/table mismatch: %s row carries M=%d alpha=%d, LEVELS says "
            "M=%d alpha=%d" % (name, row["M"], row["alpha"], M, alpha))
        out.append((name, family, row["P1"]))
    covered = set(n for n, _, _ in out)
    listed = set(r["level"] for r in results)
    assert covered == listed, (
        "verdict covers %s but the table printed %s" % (sorted(covered),
                                                        sorted(listed)))
    return out


# ===========================================================================
# Controls with answers that owe nothing to any scheme.
# ===========================================================================
def control_identity(M):
    """Q = id on Z_M with m = M.  Odd by construction => must read 0."""
    lab = lambda blk: np.asarray(blk, dtype=np.int32) % M
    return p1_count(lab, M, M)["total"]


def control_constant(M):
    """Q = 0 with m = 1.  The documented degenerate case: every quantiser is
    trivially equivariant when there is one bucket, so lem:obstruction(i) must
    be quoted with m >= 2."""
    lab = lambda blk: np.zeros(len(blk), dtype=np.int32)
    return p1_count(lab, M, 1)["total"]


def _orbit_built(M, m):
    """Build a partition of Z_M that is reflection-equivariant BY CONSTRUCTION.

    Walk the 2-orbits {g, -g} outward from 0 and hand orbit number k the label
    pair (k mod m, -k mod m); put every lattice fixed point in a self-dual
    label.  Requires enough self-dual labels for the fixed points, i.e.
    omega(M, m) = 0.  Returns the label array.
    """
    assert not (M % 2 == 0 and m % 2 == 1), "omega = 1: no such partition exists"
    lab = np.zeros(M, dtype=np.int32)
    half = (M - 1) // 2
    for g in range(1, half + 1):
        b = ((g - 1) % (m - 1)) + 1 if m > 1 else 0
        lab[g] = b % m
        lab[M - g] = (-b) % m
    lab[0] = 0
    if M % 2 == 0:
        lab[M // 2] = m // 2          # the second self-dual label
    return lab


def control_orbit_built(M, m):
    lab = _orbit_built(M, m)
    return p1_count(lambda blk: lab[np.asarray(blk)], M, m)["total"]


def control_rotate(M, m, delta):
    """POSITIVE control with a closed-form answer.

    Take the orbit-built (V = 0) labelling and rotate the whole assignment by
    `delta` residues: lab'(r) = lab(r - delta).  Its mirror is the original
    rotated by -delta, so the two disagree wherever lab(r-delta) != -lab(-r-delta)
    = -lab(-(r+delta)); i.e. the violation set is determined purely by the
    2*delta offset and owes nothing to any scheme's arithmetic.  We do not
    predict a closed form for a general orbit-built partition (its arcs are not
    uniform), we only ASSERT it is nonzero and symmetric -- the closed form
    m*2*delta is asserted separately on a uniform partition below.
    """
    lab = _orbit_built(M, m)
    rot = np.roll(lab, delta)
    return p1_count(lambda blk: rot[np.asarray(blk)], M, m)["total"]


def uniform_equivariant(alpha, m, s):
    """The canonical equivariant UNIFORM-width partition, for alpha even and
    s ODD (so M = m*alpha + s is odd).  Arc 0 = [-(alpha+s-1)/2, (alpha+s-1)/2]
    carries label 0; arcs 1..m-1 have width alpha and carry labels 1..m-1 in
    cyclic order.  Arc h then mirrors onto arc m-h, i.e. label h onto label -h,
    so P1 = 0 by construction -- this is the constructive half of the Q_unif
    theorem (see uniform_class_feasible)."""
    assert alpha % 2 == 0 and s % 2 == 1
    M = m * alpha + s
    w0 = alpha + s
    lab = np.empty(M, dtype=np.int32)
    lab[np.arange(-(w0 // 2), w0 // 2 + 1) % M] = 0
    pos = w0 // 2 + 1
    for h in range(1, m):
        lab[np.arange(pos, pos + alpha) % M] = h
        pos += alpha
    return M, lab


def control_uniform_rotate(m, alpha, s, delta):
    """POSITIVE control with a CLOSED FORM that owes nothing to any scheme.

    Take the uniform equivariant partition above (P1 = 0) and rotate the whole
    labelling rigidly by delta: lab'(r) = lab(r - delta).  Then
        lab'(-r) = -lab'(r)  <=>  lab(-r-delta) = -lab(r-delta)
                             <=>  lab(w - 2*delta) = lab(w)   [w := -(r-delta)]
    using the equivariance of lab.  That fails exactly for the w lying within
    2*delta of the start of an arc, i.e. for exactly m * 2 * delta residues
    whenever 2*delta <= alpha.  ASSERTED."""
    M, base = uniform_equivariant(alpha, m, s)
    assert p1_count(lambda blk: base[np.asarray(blk)], M, m)["total"] == 0, \
        "the constructed uniform partition is not equivariant"
    rot = np.roll(base, delta)
    return p1_count(lambda blk: rot[np.asarray(blk)], M, m)["total"]


# ===========================================================================
# Class feasibility.
# ===========================================================================
def uniform_class_feasible(M, alpha, m, s):
    """Is a reflection-equivariant labelling possible in Q_unif?

    PROOF (alpha even, m >= 2, 0 <= s < alpha, M = m*alpha + s).
    Q_unif's size profile is {alpha + s} u {alpha}^(m-1).  If the labelling is
    equivariant then the underlying PARTITION is R-invariant, so R permutes the
    arcs; since the absorbing arc is the unique one of its size (s != 0) it
    must be mapped to itself, i.e. be mirror-symmetric.  A mirror-symmetric arc
    of Z_M is centred either on a lattice fixed point (then its width is ODD)
    or on the half-integer M/2 (then its width is EVEN).
      * If alpha + s is EVEN, the absorbing arc must be centred on M/2 -- which
        needs M even.  Then 0 is a lattice fixed point lying in one of the
        width-alpha arcs; alpha is even, so that arc cannot be symmetric about
        the lattice point 0, and it is not centred on M/2 either.  Contradiction.
        (If M is odd there is no half-integer centre available at all.)
      * If alpha + s is ODD, put the absorbing arc at [-(alpha+s-1)/2,
        (alpha+s-1)/2], label 0.  alpha even and alpha + s odd force s odd and
        hence M = m*alpha + s odd, so 0 is the ONLY lattice fixed point.  The
        complement is a single arc of length (m-1)*alpha whose midpoint is the
        half-integer M/2; tiling it uniformly into m-1 arcs of width alpha is
        symmetric about that midpoint, and labelling them 1..m-1 in order pairs
        arc j with arc m-j, which is exactly label j with label -j.  Equivariant.
      * s = 0 is the same argument with "absorbing arc" replaced by "the arc
        containing 0": width alpha is even, cannot be centred on 0.  Infeasible.
    Hence: feasible in Q_unif  <==>  alpha + s odd  <==>  s odd  <==>  M odd.
    """
    return (alpha + s) % 2 == 1


def contig_class_feasible(M, m):
    """omega(M, m) = 1[M even and m odd]; feasible iff omega == 0 (m >= 2)."""
    return not (M % 2 == 0 and m % 2 == 1)


def brute_force_classes(verbose=False):
    """Exhaustively decide feasibility on small cases, for BOTH classes, and
    compare with the two predicted criteria.  This is the calibration of the
    predicates that does not use ML-DSA-44."""
    out = {"contig": [], "unif": []}
    print("\n=== CLASS FEASIBILITY, BRUTE-FORCED ON SMALL CASES ===")

    # ---- Q_contig: all ways to cut Z_M into m arcs, labels in cyclic order,
    #      every cyclic label offset and both orientations allowed.
    def contig_feasible(M, m):
        for cuts in combinations(range(M), m):
            aid = [0] * M
            for i, st in enumerate(cuts):
                e = cuts[(i + 1) % m]
                rr = st
                while True:
                    aid[rr % M] = i
                    rr += 1
                    if rr % M == e % M:
                        break
            for j in range(m):
                lab = [(aid[r] + j) % m for r in range(M)]
                if all(lab[(M - r) % M] == (m - lab[r]) % m for r in range(M)):
                    return True
        return False

    bad = 0
    for M in range(2, 15):
        for m in range(1, 8):
            if m > M:
                continue
            got = contig_feasible(M, m)
            pred = contig_class_feasible(M, m) or m == 1
            out["contig"].append(dict(M=M, m=m, feasible=got, predicted=pred))
            if got != pred:
                bad += 1
                print("  CONTIG MISMATCH M=%d m=%d: %s vs predicted %s" % (M, m, got, pred))
    print("  Q_contig : %d cases, %d mismatches against "
          "'feasible iff not (M even and m odd), plus the m=1 degenerate case'."
          % (len(out["contig"]), bad))
    assert bad == 0

    # ---- Q_unif: one arc of width alpha+s, m-1 arcs of width alpha, every
    #      rotation and every cyclic label offset.
    def unif_feasible(alpha, m, s):
        M = m * alpha + s
        for t in range(M):
            lab = np.empty(M, dtype=np.int32)
            pos = t
            lab[np.arange(pos, pos + alpha + s) % M] = 0
            pos += alpha + s
            for h in range(1, m):
                lab[np.arange(pos, pos + alpha) % M] = h
                pos += alpha
            r = np.arange(M, dtype=np.int32)
            neg = lab[(M - r) % M]
            for j in range(m):
                if np.array_equal((neg + j) % m, (m - (lab + j) % m) % m):
                    return True
        return False

    bad = 0
    for alpha in (2, 4, 6):
        for m in range(2, 6):
            for s in range(0, alpha):
                got = unif_feasible(alpha, m, s)
                M = m * alpha + s
                pred = uniform_class_feasible(M, alpha, m, s)
                out["unif"].append(dict(alpha=alpha, m=m, s=s, M=M,
                                        feasible=got, predicted=pred))
                if got != pred:
                    bad += 1
                    print("  UNIF MISMATCH alpha=%d m=%d s=%d (M=%d): %s vs predicted %s"
                          % (alpha, m, s, M, got, pred))
                elif verbose:
                    print("  alpha=%d m=%d s=%d M=%d  feasible=%s (M %s)"
                          % (alpha, m, s, M, got, "odd" if M % 2 else "even"))
    print("  Q_unif   : %d cases, %d mismatches against 'feasible iff M odd'."
          % (len(out["unif"]), bad))
    assert bad == 0

    print("  => The two classes have DIFFERENT criteria.  'Even modulus is the")
    print("     defect' is TRUE in Q_unif (what is deployed) and FALSE in")
    print("     Q_contig (what a structural redesign could reach).")
    return out


def uniform_floor(M, alpha, m, s, verbose=False):
    """Measured floor of P1 over the whole Q_unif family for a real parameter
    set: slide the size profile through all alpha+s rotations and, for each,
    minimise over the m cyclic label offsets.

    The label-offset minimisation is done in one pass: with lab' = lab + j the
    condition becomes lab(-r) + lab(r) = -2j, so
        V(j) = M - #{r : (lab(r) + lab(-r)) mod m == (-2j) mod m},
    i.e. one histogram of d(r) = lab(r)+lab(-r) mod m per rotation.
    NOTE: a nonzero j is a TWISTED involution tau(b) = -b-2j (see P4/PART 2) and
    is only meaningful for a redesigned verifier; both minima are reported.
    """
    r = np.arange(M, dtype=np.int32)
    refl = (M - r) % M
    best_strict = (1 << 60, None)
    best_twist = (1 << 60, None)
    period = alpha + s if s else alpha
    for t in range(period):
        lab = np.empty(M, dtype=np.int32)
        pos = (t - (alpha + s) // 2) % M
        lab[np.arange(pos, pos + alpha + s) % M] = 0
        pos += alpha + s
        for h in range(1, m):
            lab[np.arange(pos, pos + alpha) % M] = h
            pos += alpha
        d = (lab + lab[refl]) % m
        hist = np.bincount(d, minlength=m)
        v_strict = M - int(hist[0])
        if v_strict < best_strict[0]:
            best_strict = (v_strict, t)
        # tau(b) = -b - 2j reachable targets are the even multiples in Z_m
        targets = np.array(sorted({(-2 * j) % m for j in range(m)}), dtype=np.int32)
        v_twist = M - int(hist[targets].max())
        if v_twist < best_twist[0]:
            best_twist = (v_twist, t)
    return dict(strict=best_strict[0], strict_at=best_strict[1],
                twisted=best_twist[0], twisted_at=best_twist[1])


def contig_spare_split(M, alpha, m, verbose=False):
    """Q_contig: split the s spares between the two lattice fixed points so that
    both self-dual arcs get ODD width.  Reports P1 for several splits."""
    s = M - m * alpha
    rows = []
    if M % 2 or s % 2 == 0 and s == 0:
        return rows
    for k in (0, 1, 2, 10):
        s0, sq = alpha + 1 + 2 * k, alpha + 1 - 2 * k
        if sq <= 0:
            continue
        lab = np.empty(M, dtype=np.int32)
        lab[np.arange(-(s0 // 2), s0 // 2 + 1) % M] = 0
        pos, h = s0 // 2 + 1, 1
        while pos < M // 2 - sq // 2:
            lab[np.arange(pos, pos + alpha) % M] = h
            pos += alpha
            h += 1
        lab[np.arange(pos, pos + sq) % M] = h
        hq = h
        pos += sq
        h += 1
        while h < m:
            lab[np.arange(pos, pos + alpha) % M] = h
            pos += alpha
            h += 1
        v = p1_count(lambda blk: lab[np.asarray(blk)], M, m)["total"]
        rows.append(dict(k=k, widths=(s0, sq), label_of_q=hq, V=v,
                         labels_used=int(len(np.unique(lab)))))
    return rows


# ===========================================================================
# Reference-C cross-check (transcription bit-identity).
# ===========================================================================
_HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
%(include)s
int main(void) {
    static int32_t buf[1 << 16];
    size_t n = 0;
    for (int32_t r = 0; r < %(count)d; r++) {
        %(body)s
        if (n == (1 << 16)) { fwrite(buf, 4, n, stdout); n = 0; }
    }
    if (n) fwrite(buf, 4, n, stdout);
    return 0;
}
"""
_DIL_HARNESS = dict(include='#include "params.h"\n#include "rounding.h"',
                    count=Q_DIL,
                    body="int32_t a0; buf[n++] = decompose(&a0, r);")
_HAE_HARNESS = dict(include='#include "params.h"\n#include "decompose.h"',
                    count=M_HAETAE,
                    body="int32_t hb; decompose_hint(&hb, r); buf[n++] = hb;")


def _cc_labels(refdir, sources, define, harness, tag):
    if not os.path.isdir(refdir):
        return None, "reference tree not present at %s" % refdir
    missing = [s for s in sources if not os.path.isfile(os.path.join(refdir, s))]
    if missing:
        return None, "missing %s in %s" % (", ".join(missing), refdir)
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        return None, "no C compiler on PATH (set CC=... to override)"
    with tempfile.TemporaryDirectory(prefix="refdefect-") as td:
        src = os.path.join(td, "harness.c")
        with open(src, "w") as fh:
            fh.write(_HARNESS % harness)
        exe = os.path.join(td, "harness")
        cmd = ([cc, "-O2", "-D" + define, "-I", refdir, src]
               + [os.path.join(refdir, s) for s in sources] + ["-o", exe])
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode != 0:
            return None, "compile failed (%s): %s" % (
                tag, p.stderr.decode("utf-8", "replace").strip()[:300])
        out = os.path.join(td, "labels.bin")
        with open(out, "wb") as fh:
            p = subprocess.run([exe], stdout=fh, stderr=subprocess.PIPE)
        if p.returncode != 0:
            return None, "harness exited %d (%s)" % (p.returncode, tag)
        lab = np.fromfile(out, dtype=np.int32)
    if lab.size != harness["count"]:
        return None, "harness produced %d labels, expected %d" % (lab.size, harness["count"])
    return lab, None


def reference_c_check():
    print("=== REFERENCE-C CROSS-CHECK (transcription bit-identity) ===")
    status = {}
    print("  pq-crystals/dilithium  %s" % DILITHIUM_REF)
    for mode, gamma2, m in ((2, (Q_DIL - 1) // 88, 44),
                            (3, (Q_DIL - 1) // 32, 16),
                            (5, (Q_DIL - 1) // 32, 16)):
        lab, why = _cc_labels(DILITHIUM_REF, ["rounding.c"],
                              "DILITHIUM_MODE=%d" % mode, _DIL_HARNESS,
                              "dilithium mode %d" % mode)
        if lab is None:
            print("    ML-DSA mode %d: SKIPPED -- %s" % (mode, why))
            status["dilithium"] = why
            break
        alpha = 2 * gamma2
        py = quantiser(Q_DIL, alpha, m, "unsigned", "down")[0]
        assert np.array_equal(lab, py), (
            "MISMATCH: 'unsigned half-down' differs from compiled decompose() at "
            "%d of %d residues (mode %d)" % (int((lab != py).sum()), lab.size, mode))
        v = p1_count(lambda blk: lab[np.asarray(blk)], Q_DIL, m)["total"]
        print("    ML-DSA mode %d (2*gamma2=%d, m=%2d): compiled C == "
              "'unsigned + half-down' bit for bit over all %d residues; P1 = %d"
              % (mode, alpha, m, Q_DIL, v))
    else:
        status["dilithium"] = True

    print("  HAETAE reference       %s/HAETAE{2,3,5}/avx2" % _THIRD)
    for mode, alpha in ((2, 512), (3, 512), (5, 256)):
        lab, why = _cc_labels(haetae_refdir(mode), ["decompose.c"],
                              "HPA_FOLD_CHECK=1", _HAE_HARNESS,
                              "haetae mode %d" % mode)
        if lab is None:
            print("    HAETAE mode %d: SKIPPED -- %s" % (mode, why))
            status["haetae"] = why
            break
        m = (M_HAETAE - 2) // alpha
        py = quantiser(M_HAETAE, alpha, m, "unsigned", "up")[0]
        assert np.array_equal(lab, py), (
            "MISMATCH: 'unsigned half-up' differs from compiled decompose_hint at "
            "%d of %d residues (mode %d)" % (int((lab != py).sum()), lab.size, mode))
        v = p1_count(lambda blk: lab[np.asarray(blk)], M_HAETAE, m)["total"]
        print("    HAETAE mode %d (ALPHA_HINT=%3d, m=%3d): compiled C == "
              "'unsigned + half-up' bit for bit over all %d residues; P1 = %d"
              % (mode, alpha, m, M_HAETAE, v))
    else:
        status["haetae"] = True

    for k in ("dilithium", "haetae"):
        if status.get(k) is not True:
            print("  *** %s arm did NOT run (%s).  This run checks the numpy\n"
                  "      family against the PUBLISHED FORMULAS ONLY -- do not describe\n"
                  "      it as verified against reference C." % (k, status.get(k)))
    print()
    return status


def scalar_cross_check(full_dilithium=False):
    """Independent second implementation: pure-Python scalar transcription of
    the C bit-twiddling, residue by residue, against the vectorised
    mathematical family.  A transcription error would have to occur twice, in
    two different idioms, to survive this."""
    print("=== SCALAR (pure-Python C transcription) vs VECTOR (formula) ===")
    for alpha in (512, 256):
        m = (M_HAETAE - 2) // alpha
        vec = quantiser(M_HAETAE, alpha, m, "unsigned", "up")[0]
        bad = 0
        for r in range(M_HAETAE):
            if scalar_haetae_hb(r, alpha, M_HAETAE) != vec[r]:
                bad += 1
        assert bad == 0, "HAETAE alpha=%d: %d scalar/vector disagreements" % (alpha, bad)
        print("    HAETAE alpha=%3d : scalar decompose_hint == 'unsigned+half-up' "
              "on all %d residues" % (alpha, M_HAETAE))
    for gamma2, m in (((Q_DIL - 1) // 88, 44), ((Q_DIL - 1) // 32, 16)):
        alpha = 2 * gamma2
        vec = quantiser(Q_DIL, alpha, m, "unsigned", "down")[0]
        n = Q_DIL if full_dilithium else 0
        if n:
            bad = 0
            for a in range(n):
                if scalar_dilithium_a1(a, gamma2) != vec[a]:
                    bad += 1
                if scalar_fips204_r1(a, gamma2) != vec[a]:
                    bad += 1
            assert bad == 0, "ML-DSA 2*gamma2=%d: %d disagreements" % (alpha, bad)
            print("    ML-DSA 2g2=%6d: scalar ref/rounding.c AND literal FIPS 204 "
                  "Alg.36 == 'unsigned+half-down' on all %d residues" % (alpha, Q_DIL))
        else:
            probes = sorted({0, 1, gamma2 - 1, gamma2, gamma2 + 1,
                             Q_DIL - 1, Q_DIL - gamma2, Q_DIL - gamma2 - 1,
                             Q_DIL // 2, Q_DIL // 2 + 1}
                            | {h * alpha + d for h in range(m)
                               for d in (-gamma2 - 1, -gamma2, -gamma2 + 1,
                                         0, gamma2 - 1, gamma2, gamma2 + 1)})
            probes = [p % Q_DIL for p in probes]
            for a in probes:
                assert scalar_dilithium_a1(a, gamma2) == vec[a], a
                assert scalar_fips204_r1(a, gamma2) == vec[a], a
            print("    ML-DSA 2g2=%6d: scalar ref/rounding.c AND literal FIPS 204 "
                  "Alg.36 == 'unsigned+half-down' on %d boundary probes "
                  "(pass --slow for all %d)" % (alpha, len(probes), Q_DIL))
    print()


# ===========================================================================
# Reporting.
# ===========================================================================
def describe_pattern(pattern, alpha, m):
    if pattern is None:
        return ""
    nz = np.flatnonzero(pattern)
    if nz.size == 0:
        return "-"
    cols = ", ".join("%d:%d" % (int(c), int(pattern[c])) for c in nz[:6])
    if nz.size > 6:
        cols += ", ... (%d columns)" % nz.size
    full = np.all(pattern[nz] == m)
    return "r mod %d in {%s}%s" % (alpha, cols, "  [each column full: m hits]" if full else "")


def main_table(levels, want_pattern=True, json_out=None):
    results = []
    for name, M, alpha, family, extra in levels:
        m = (M - 1) // alpha if family == "dilithium" else (M - 2) // alpha
        s = M - m * alpha
        print("\n=== %s :  M=%d (%s)  alpha=%d  m=%d  s = M - m*alpha = %d  "
              "[Fix(R)=%d, self-dual labels=%d, omega=%d] ==="
              % (name, M, "odd" if M % 2 else "even", alpha, m, s,
                 1 if M % 2 else 2, 1 if m % 2 else 2,
                 0 if contig_class_feasible(M, m) else 1))
        print("  %-64s %8s %11s %7s %7s %6s %8s %6s"
              % ("arm (quantiser)", "P1", "P1/M", "P1@fix", "P1@orb", "P3", "P4", "P5"))
        for arm_name, builder, p3_ok in ARMS:
            lab_fn, sgn_fn = builder(M, alpha, m)
            if not p3_ok:
                sgn_fn = None
            c = p1_count(lab_fn, M, m, want_pattern=want_pattern, alpha=alpha)
            st = p2_structural(lab_fn, M, m)
            # ---- ASSERT that P2 is a restatement of P1, not a rival criterion
            assert (st["cond_i"] and st["cond_ii"]) == (c["total"] == 0), (
                "P1/P2 disagree on %s / %s" % (name, arm_name))
            # ---- ASSERT the violation set is R-invariant (it must be: the
            #      condition Q(-r) = -Q(r) is symmetric under r <-> -r)
            p3 = p3_signed(sgn_fn, M) if sgn_fn is not None else None
            lab = lab_fn(np.arange(M, dtype=np.int32))
            p4 = p4_twisted(lab, M, m)
            p5 = p5_setwise(lab, M, m)
            widths = sorted(set(int(x) for x in np.bincount(lab, minlength=m) if x))
            print("  %-64s %8d %11.3e %7d %7d %6s %8d %6d"
                  % (arm_name, c["total"], c["total"] / float(M),
                     c["at_fixed"], c["on_orbits"],
                     "n/a" if p3 is None else p3["total"], p4["total"], p5))
            row = dict(level=name, M=M, alpha=alpha, m=m, s=s, arm=arm_name,
                       P1=c["total"], density=c["total"] / float(M),
                       P1_at_fixed=c["at_fixed"], P1_on_orbits=c["on_orbits"],
                       P3=None if p3 is None else p3["total"],
                       P3_where=None if p3 is None else p3["where"],
                       P4=p4["total"], P4_tau_is_negation=p4["tau_is_negation"],
                       P5=p5,
                       fixed_points=st["fixed_points"], fixed_labels=st["fixed_labels"],
                       fixed_labels_self_dual=st["self_dual"],
                       bucket_widths=widths,
                       pattern=None if c["pattern"] is None else
                       {int(k): int(v) for k, v in enumerate(c["pattern"]) if v})
            if want_pattern and c["total"]:
                print("        %s" % describe_pattern(c["pattern"], alpha, m))
            results.append(row)
            del lab
        # class verdicts
        print("  class verdict: Q_unif feasible = %-5s (criterion: M odd)   |   "
              "Q_contig feasible = %-5s (criterion: not(M even and m odd))"
              % (uniform_class_feasible(M, alpha, m, s), contig_class_feasible(M, m)))
    if json_out is not None:
        json_out["main"] = results
    return results


def separation():
    """The two controlled sweeps the audit asked for, plus the factorisation of
    the reported 558x."""
    print("\n=== SEPARATION 1: fix bucket width alpha, sweep the spare count s "
          "(= parity of M) ===")
    print("    alpha = 512, m = 252, M = 252*512 + s.  V = m*|rot|, "
          "rot = s + eps(tie).")
    print("  %4s %8s %6s %10s %10s %10s %10s   %s"
          % ("s", "M", "M par", "half-up", "half-even", "half-down", "centred/odd", "Q_unif floor"))
    rows = []
    for s in range(0, 7):
        M = 252 * 512 + s
        m, alpha = 252, 512
        vals = {}
        for tie, rep in (("up", "unsigned"), ("even", "unsigned"),
                         ("down", "unsigned"), ("zero", "centred")):
            lab_fn = (lambda blk, r=rep, t=tie, MM=M: quantiser(MM, alpha, m, r, t, 0, blk)[0])
            vals[tie] = p1_count(lab_fn, M, m)["total"]
        # ASSERT the closed form V = m*|s + eps(tie)| that the whole table rests on
        for tie, eps in (("up", +1), ("even", 0), ("down", -1)):
            assert vals[tie] == m * abs(s + eps), (
                "closed form V = m*|s+eps| failed: s=%d tie=%s gave %d, "
                "expected %d" % (s, tie, vals[tie], m * abs(s + eps)))
        assert vals["zero"] == 0, "centred+odd tie must be exactly equivariant"
        fl = uniform_floor(M, alpha, m, s)
        print("  %4d %8d %6s %10d %10d %10d %10d   strict=%d twisted=%d"
              % (s, M, "odd" if M % 2 else "even", vals["up"], vals["even"],
                 vals["down"], vals["zero"], fl["strict"], fl["twisted"]))
        rows.append(dict(s=s, M=M, M_odd=bool(M % 2), half_up=vals["up"],
                         half_even=vals["even"], half_down=vals["down"],
                         centred_odd=vals["zero"], unif_floor_strict=fl["strict"],
                         unif_floor_twisted=fl["twisted"]))
    print("    => V = m*|s + eps| with eps = +1 / 0 / -1 for half-up / half-even /")
    print("       half-down; and the Q_unif floor is 0 exactly when M is ODD.")
    print("       Parity is a ZERO-vs-NONZERO effect inside the deployed class,")
    print("       not a small multiplicative one.")

    print("\n=== SEPARATION 2: fix the spare count s, sweep the bucket width alpha ===")
    print("    m = 252 fixed, M = 252*alpha + s.  Density ~ |rot|/alpha.")
    print("  %6s %4s %10s %14s %14s"
          % ("alpha", "s", "V(half-up)", "density", "|rot|/alpha"))
    rows2 = []
    for alpha in (64, 128, 256, 512, 1024, 2048):
        for s in (1, 2):
            m = 252
            M = m * alpha + s
            v = p1_count(lambda blk, MM=M, aa=alpha: quantiser(MM, aa, m, "unsigned", "up", 0, blk)[0],
                         M, m)["total"]
            rot = s + 1
            print("  %6d %4d %10d %14.6e %14.6e"
                  % (alpha, s, v, v / float(M), rot / float(alpha)))
            rows2.append(dict(alpha=alpha, s=s, M=M, V=v, density=v / float(M),
                              rot_over_alpha=rot / float(alpha)))
    print("    => density depends on alpha ONLY through 1/alpha; the parity enters")
    print("       only through rot.  The two factors are exactly separated.")

    print("\n=== SEPARATION 3: the reported '558x = 372x width * 1.5x parity' ===")
    hae = dict(M=M_HAETAE, alpha=512, m=252, s=2)
    dil = dict(M=Q_DIL, alpha=2 * ((Q_DIL - 1) // 88), m=44, s=1)
    print("  %-34s %10s %10s %14s %14s %10s"
          % ("comparison (tie rule held fixed)", "HAETAE", "ML-DSA-44",
             "dens HAETAE", "dens ML-DSA", "ratio"))
    rows3 = []
    for tie, rep, label in (("up", "unsigned", "both half-UP  (counterfactual)"),
                            ("even", "unsigned", "both half-EVEN(counterfactual)"),
                            ("down", "unsigned", "both half-DOWN(=ML-DSA's own)"),
                            ("zero", "centred", "both centred/odd tie")):
        vh = p1_count(lambda blk: quantiser(hae["M"], hae["alpha"], hae["m"], rep, tie, 0, blk)[0],
                      hae["M"], hae["m"])["total"]
        vd = p1_count(lambda blk: quantiser(dil["M"], dil["alpha"], dil["m"], rep, tie, 0, blk)[0],
                      dil["M"], dil["m"])["total"]
        dh, dd = vh / float(hae["M"]), vd / float(dil["M"])
        ratio = ("inf" if dd == 0 else "%.1f" % (dh / dd)) if dh else ("0" if dd == 0 else "0")
        print("  %-34s %10d %10d %14.6e %14.6e %10s" % (label, vh, vd, dh, dd, ratio))
        rows3.append(dict(tie=tie, rep=rep, HAETAE=vh, MLDSA44=vd,
                          dens_HAETAE=dh, dens_MLDSA44=dd, ratio=ratio))
    # Both of these lines used to be literals underneath a computed table, which
    # is the defect this file is careful about elsewhere: a summary that cannot
    # disagree with the run is not reporting the run.  Read them back instead.
    by_tie = dict((r["tie"], r) for r in rows3)
    shipped_h = by_tie["up"]["HAETAE"]        # HAETAE ships the half-UP tie
    shipped_d = by_tie["down"]["MLDSA44"]     # ML-DSA ships the half-DOWN tie
    print("  SHIPPED vs SHIPPED:  HAETAE half-up = %d (%.3e) ; "
          "ML-DSA half-down = %d (%.3e)  -> ratio %s"
          % (shipped_h, shipped_h / float(hae["M"]),
             shipped_d, shipped_d / float(dil["M"]),
             "INFINITE" if shipped_d == 0 else
             "%.1f" % ((shipped_h / float(hae["M"])) /
                       (shipped_d / float(dil["M"])))))
    up = by_tie["up"]
    fac = (up["dens_HAETAE"] / up["dens_MLDSA44"]) if up["dens_MLDSA44"] else float("nan")
    rot_ratio = 3.0 / 2.0                      # (s=2, eps=+1) over (s=1, eps=+1)
    alpha_ratio = dil["alpha"] / float(hae["alpha"])
    print("  The density ratio on the 'both half-UP' row factorises as a rotation")
    print("  ratio times a bucket-width ratio: measured %.1f = %.1f (rot 3/2) * "
          "%.0f (alpha %d/%d)" % (fac, rot_ratio, alpha_ratio,
                                  dil["alpha"], hae["alpha"]))
    print("      %d/%d vs %d/%d" % (up["HAETAE"], hae["M"], up["MLDSA44"], dil["M"]))
    assert abs(fac - rot_ratio * alpha_ratio) < 0.05 * fac, (
        "the 558 factorisation no longer holds: measured %.3f against "
        "%.3f * %.3f" % (fac, rot_ratio, alpha_ratio))
    print("  but that row compares HAETAE against a Dilithium that does not exist.")
    return dict(sweep_parity=rows, sweep_width=rows2, cross=rows3)


def controls(json_out=None):
    print("\n=== CONTROLS (none of them calibrated on ML-DSA-44) ===")
    out = {}
    for M in (13, 14, 129026, 8380417):
        v = control_identity(M)
        assert v == 0, "identity control failed at M=%d: %d" % (M, v)
    print("  NEGATIVE  identity Q=id (m=M), M in {13,14,129026,8380417} : all 0  OK")
    out["identity"] = 0

    for M in (12, 13, 14):
        v = control_constant(M)
        assert v == 0
    print("  NEGATIVE  constant Q=0 (m=1) : 0  OK   "
          "(the documented m=1 exception to lem:obstruction(i))")
    out["constant"] = 0

    for (M, m) in ((13, 4), (14, 4), (129026, 252), (129026, 504), (8380417, 44)):
        v = control_orbit_built(M, m)
        assert v == 0, "orbit-built control failed at M=%d m=%d: %d" % (M, m, v)
    print("  NEGATIVE  orbit-built partitions (M odd AND M even) : all 0  OK")
    out["orbit_built"] = 0

    pos = []
    for (mm, aa, ss) in ((8, 6, 1), (11, 10, 3), (252, 512, 1)):
        for delta in (1, 2, 3):
            v = control_uniform_rotate(m=mm, alpha=aa, s=ss, delta=delta)
            pos.append(dict(m=mm, alpha=aa, s=ss, delta=delta, V=v,
                            predicted=mm * 2 * delta))
            assert v == mm * 2 * delta, (
                "rotate control (m=%d,alpha=%d,s=%d): delta=%d gave %d, expected %d"
                % (mm, aa, ss, delta, v, mm * 2 * delta))
    print("  POSITIVE  rotate an equivariant uniform partition by delta: "
          "V = m*2*delta EXACTLY on all %d (m,alpha,s,delta) cases  OK" % len(pos))
    out["rotate"] = pos

    v = control_rotate(129026, 252, 1)
    assert v > 0
    print("  POSITIVE  rotate a (non-contiguous) orbit-built partition at the real "
          "HAETAE size\n            (M=129026, m=252, delta=1): V=%d > 0  OK "
          "(no closed form claimed: its arcs\n            are not uniform, so every "
          "residue can move)" % v)
    out["rotate_haetae"] = v

    # omega = 1 : M even and m odd -> NO contiguous quantiser reaches zero.
    M_bad, alpha_bad, m_bad = 251 * 512 + 2, 512, 251
    worst = []
    best_row = None
    for tie, rep in (("up", "unsigned"), ("even", "unsigned"), ("down", "unsigned"),
                     ("zero", "centred"), ("even", "centred")):
        c = p1_count(lambda blk: quantiser(M_bad, alpha_bad, m_bad, rep, tie, 0, blk)[0],
                     M_bad, m_bad)
        worst.append(c["total"])
        if best_row is None or c["total"] < best_row["total"]:
            best_row = dict(rep=rep, tie=tie, **c)
    assert min(worst) > 0
    print("  POSITIVE  omega=1 instance (M=%d even, m=%d odd): every arm nonzero, "
          "min=%d\n            (best arm %s/%s; %d of its %d violations sit AT A "
          "LATTICE FIXED POINT --\n            exactly the lone unpaired fixed point "
          "lem:obstruction predicts)"
          % (M_bad, m_bad, min(worst), best_row["rep"], best_row["tie"],
             best_row["at_fixed"], best_row["total"]))
    print("            (lem:obstruction says 0 is unreachable in Q_contig here; "
          "exhaustively confirmed on small cases by --classes)")
    out["omega1"] = dict(M=M_bad, m=m_bad, arms=worst)

    if json_out is not None:
        json_out["controls"] = out
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--separation", action="store_true",
                    help="controlled sweeps separating bucket width from modulus parity")
    ap.add_argument("--classes", action="store_true",
                    help="brute-force the Q_unif and Q_contig feasibility criteria")
    ap.add_argument("--floors", action="store_true",
                    help="measured Q_unif floor and Q_contig spare-split for the real levels")
    ap.add_argument("--legacy", action="store_true",
                    help="reproduce the earlier enumeration's arm names and numbers "
                         "for side-by-side comparison")
    ap.add_argument("--no-cc", action="store_true", help="skip the reference-C compile arm")
    ap.add_argument("--slow", action="store_true",
                    help="run the pure-Python scalar cross-check over ALL 8380417 "
                         "ML-DSA residues instead of boundary probes")
    ap.add_argument("--json", metavar="PATH", help="write machine-readable results")
    ap.add_argument("--all", action="store_true", help="everything")
    args = ap.parse_args()
    if args.all:
        args.separation = args.classes = args.floors = args.legacy = True

    blob = {}
    if not args.no_cc:
        blob["reference_c"] = {k: (v is True) for k, v in reference_c_check().items()}
    scalar_cross_check(full_dilithium=args.slow)
    controls(blob)
    main_rows = main_table(LEVELS, json_out=blob)

    if args.floors:
        print("\n=== MEASURED FLOORS FOR THE REAL PARAMETER SETS ===")
        rows = []
        for name, M, alpha, family, extra in LEVELS:
            m = (M - 1) // alpha if family == "dilithium" else (M - 2) // alpha
            s = M - m * alpha
            if M > 10 ** 6:
                print("  %-12s Q_unif: skipped exhaustive rotation scan "
                      "(alpha=%d too large); criterion says feasible=%s and the "
                      "shipped arm attains P1=0."
                      % (name, alpha, uniform_class_feasible(M, alpha, m, s)))
                continue
            fl = uniform_floor(M, alpha, m, s)
            sp = contig_spare_split(M, alpha, m)
            print("  %-12s Q_unif floor over all %d rotations: strict tau=-1 -> %d "
                  "(= %d per bucket), twisted tau -> %d"
                  % (name, alpha + s, fl["strict"], fl["strict"] // m, fl["twisted"]))
            for row in sp:
                print("               Q_contig spare split widths %s -> P1=%d "
                      "(labels used %d)" % (row["widths"], row["V"], row["labels_used"]))
            rows.append(dict(level=name, unif=fl, contig=sp))
        blob["floors"] = rows

    if args.separation:
        blob["separation"] = separation()
    if args.classes:
        blob["classes"] = brute_force_classes()

    if args.legacy:
        print("\n=== LEGACY: the earlier enumeration's arm names, reproduced here ===")
        leg = []
        for M, alpha in ((M_HAETAE, 512), (M_HAETAE, 256)):
            m = (M - 2) // alpha
            table = [
                ("reference decompose_hint", "unsigned", "up"),
                ("signed centred half-even", "centred", "even"),
                ("rebuild: UNSIGNED half-even", "unsigned", "even"),
                ("F4A contiguous spare-split", "centred", "zero"),
                ("F4B contiguous half-even", "centred", "even"),
            ]
            for nm, rep, tie in table:
                lab_fn = lambda blk, r=rep, t=tie: quantiser(M, alpha, m, r, t, 0, blk)[0]
                sgn_fn = lambda blk, r=rep, t=tie: quantiser(M, alpha, m, r, t, 0, blk)[1]
                v1 = p1_count(lab_fn, M, m)["total"]
                v3 = p3_signed(sgn_fn, M)
                print("  M=%d alpha=%3d  %-30s P1=%5d  P3(signed int)=%d %s"
                      % (M, alpha, nm, v1, v3["total"],
                         ("at r=%s" % v3["where"]) if v3["total"] else ""))
                leg.append(dict(M=M, alpha=alpha, arm=nm, P1=v1, P3=v3["total"],
                                P3_where=v3["where"]))
        blob["legacy"] = leg
        # "They all reproduce" is a claim, so check it instead of asserting it.
        # These are the counts that circulated for this fold before the arms were
        # separated; the point of this mode is that ONE criterion generates all
        # of them once the quantiser is named, so each must actually appear.
        seen_p1 = set(r["P1"] for r in leg)
        seen_p3 = set(r["P3"] for r in leg)
        earlier = {756: "reference decompose_hint at alpha=512",
                   1512: "reference decompose_hint at alpha=256",
                   504: "unsigned half-even rebuild",
                   0: "the centred/odd F4 arms"}
        missing = [v for v in earlier if v not in seen_p1]
        assert not missing, (
            "these previously circulating counts did NOT reproduce: %s "
            "(computed P1 values were %s)" % (sorted(missing), sorted(seen_p1)))
        assert 1 in seen_p3, (
            "the signed-integer '1' did not reproduce; computed P3 values were %s"
            % sorted(seen_p3))
        print("  reproduced, each from the arm named beside it: %s"
              % ", ".join("%d (%s)" % (v, earlier[v]) for v in sorted(earlier)))
        print("  and the signed-integer P3 = 1 at the centred arms.  See PART 1-2")
        print("  for why that '1' is a different layer, not a rival count.")

    print("\n--- VERDICT ---")
    print("  ONE criterion (P1: Q(-r) = -Q(r) mod m, per residue, m = on-wire label")
    print("  count).  P2 is its structural restatement; P3 belongs to the centred-")
    print("  value layer, not the label layer; P4/P5 are weaker/different scale.")
    print("  Under P1, exhaustively over every residue class:")
    # Read back out of the table above -- see shipped_rows().  Nothing here is
    # a transcription: change a parameter set and both move together.
    ship = shipped_rows(main_rows, LEVELS)
    label = {"dilithium": "shipped Decompose",
             "haetae": "shipped decompose_hint"}
    for family in ("dilithium", "haetae"):
        got = [(n, v) for n, f, v in ship if f == family]
        if not got:
            continue
        print("     %-40s: %s"
              % ("%s (%s)" % (" / ".join(n for n, _ in got), label[family]),
                 " / ".join(str(v) for _, v in got)))
    blob["verdict_shipped"] = [dict(level=n, family=f, P1=v)
                               for n, f, v in ship]
    print("  The '88' arises from an unsigned half-UP tie; FIPS 204 Sec. 2.3 fixes")
    print("  mod^pm on (-alpha/2, alpha/2], i.e. half-DOWN, and ref/rounding.c agrees.")
    print("  Q_unif (deployed, linear use_hint reconstruction): equivariance is")
    print("  possible iff M is ODD -- so the modulus-parity narrative IS correct,")
    print("  as a 0-vs-nonzero statement, once the design class is named.")
    print("  Q_contig (structural redesign): possible for both schemes.")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(blob, fh, indent=1, sort_keys=True, default=str)
        print("  JSON written to %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
