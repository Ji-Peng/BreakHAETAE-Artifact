"""Check ONE recovery certificate against ONE public key.  Nothing else is used.

A certificate is a candidate secret vector.  It is valid exactly when the
success criterion of `pk.py` holds, and that criterion is a CONJUNCTION:

    pk_zero == 1.0   AND   every coefficient lies in the legal alphabet

This driver evaluates it and prints the two halves SEPARATELY, on every run,
whether they pass or fail.  Printing only a verdict would hide which half is
doing the work, and that is not a hypothetical: two of the three recoveries this
package documents decided on bare pk_zero and had their alphabet half checked
only afterwards.  The second half is what makes pk_zero a certificate at all --
once the enumerated support spans the K*N syndrome columns a solution exists for
ANY residual, so a vector that is wrong in most of its coefficients can be
"repaired" into satisfying the public-key relation exactly.  The argument is in
`pk.solve_syndrome`; the forgeries are constructed in `pk.selftest`.

NOTHING IS REIMPLEMENTED HERE
-----------------------------
`pk.SUCCESS_CRITERION` is the single point of truth.  This file is a driver over
`pk.make_checker`, `pk.in_alphabet` and `pk.is_certificate`, and over
`merge.load_public_key` for the input rule.  A second copy of the criterion
would be a second thing to keep in step and a second thing that can silently
disagree, so the driver also cross-checks its own two printed predicates against
`pk.is_certificate` and refuses to report a verdict if they differ.

THE NEGATIVE CONTROL IS A GATE, AND THERE IS NO FLAG TO TURN IT OFF
-------------------------------------------------------------------
PASS is withheld unless a deliberately corrupted candidate is REJECTED on the
same public key, and the rejection is printed in full.  A checker that only ever
prints PASS agrees with whoever runs it; this package retired one such tool,
which calibrated on an assertion of the very conclusion it was measuring and so
could never have disagreed, and the fix there was to make the calibration an
output rather than an assumption.  Two corruptions run, each isolating one half:

  A  one s1 coefficient moved to a DIFFERENT LEGAL value.  For an initially
     legal candidate the alphabet half still holds, so only pk_zero can reject.
  B  one s2 coefficient pushed one step OUTSIDE the alphabet, which the alphabet
     half must catch.

The remaining direction -- pk_zero = 1.0 on a vector that is NOT a key -- cannot
be built without running the solver, so it is not attempted here; `make
selftest` builds it at both rungs that admit one and shows the alphabet half
rejecting it.  Between the two, every arrow of the conjunction is exercised.

NOT READABLE AND NOT VALID ARE DIFFERENT ANSWERS
------------------------------------------------
An input that cannot be read or decoded exits 2 and says CANNOT READ; an input
that IS read and fails the criterion exits 1 and says FAIL.  Rendering those as
one sentence is how a broken path gets mistaken for a negative result.

NO GROUND TRUTH IS ON THIS PATH
-------------------------------
Only the public half of --pk is read, and a candidate file carrying s1_true or
s2_true has those fields ignored, on a line that says so.  The objection this
answers is whether the recovery was stopped or tuned against the answer, and a
verifier that quietly read the answer would concede it.

    verify.py --pk KEY --candidate CERTIFICATE.npz

--pk is a raw packed public key (992 / 1472 / 2080 bytes, the level read off the
length) or a key container, of which only the public half is read.  --candidate
is the .npz `merge.py --recovered` writes, carrying s1 and s2.  Needs numpy and
Python 3.8, and the pinned reference tree `make reference` clones, because the
exact GF(q) transform reads its twiddle table out of the reference source rather
than transcribing it (see `ntt.py`).  No compiler, no collection data, and no
secret material beyond the candidate the reader was handed.  Runs in well under a
second.  A tree that has never fetched the reference exits 2 and says CANNOT
READ, because a missing table is an absent input and not a failed check.
"""

import argparse
import sys

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

try:
    from . import merge as merge_mod, params as params_mod, pk as pk_mod
except ImportError:                      # executed as a script, not imported
    import merge as merge_mod
    import params as params_mod
    import pk as pk_mod

TAG = "[verify]"

EXIT_PASS, EXIT_FAIL, EXIT_CANNOT_READ, EXIT_DIVERGED = 0, 1, 2, 3


class CannotRead(Exception):
    """An input could not be read or decoded.  NOT the same as a failed check."""


class Diverged(Exception):
    """This driver and `pk.is_certificate` disagree; report nothing at all."""


def read_public_key(path):
    """(params, public-key bytes), by `merge.load_public_key`'s rule exactly.

    A container's SECRET half is never touched: that function reads the public
    half and stops, and this driver has no --truth input of any kind.
    """
    try:
        return merge_mod.load_public_key(path)
    except (OSError, ValueError) as e:   # ParamError is a ValueError
        raise CannotRead("public key %s: %s" % (path, e))


def read_candidate(ps, path):
    """(s1, s2, ignored) from the .npz that `merge.py --recovered` writes.

    Any *_true field is ground truth left over from a monitored run.  It is not
    read; its name is returned so the caller can say on its own line that it was
    ignored.
    """
    try:
        with np.load(path, allow_pickle=False) as blob:
            names = sorted(blob.files)
            for want in ("s1", "s2"):
                if want not in names:
                    raise CannotRead("candidate %s has no '%s' field; it carries "
                                     "%s" % (path, want, ", ".join(names)))
            raw1, raw2 = blob["s1"], blob["s2"]
    except CannotRead:
        raise
    except Exception as e:               # OSError, BadZipFile, ValueError, ...
        raise CannotRead("candidate %s: %s" % (path, e))
    # Validate what the FILE says before converting it.  Converting first was
    # the defect: `astype(int64)` turns 0.25 into 0, so a file that is not a
    # secret key becomes one, and every check below then runs on the converted
    # value instead of on what was handed in.  See `pk.exact_integers`.
    try:
        s1, s2 = pk_mod.candidate_integers(ps, raw1, raw2)
    except (pk_mod.NotIntegral, pk_mod.CandidateShape) as e:
        raise CannotRead("candidate %s: %s -- a certificate needs correctly "
                         "shaped integer vectors representable as int64"
                         % (path, e))
    return s1, s2, [n for n in names if n.endswith("_true")]


def predicates(checker, ps, s1, s2, indent=""):
    """Print BOTH halves of the criterion, always, and return their conjunction."""
    res = checker.residual(s1, s2)
    nz = int(np.count_nonzero(res))
    z = float(np.mean(res == 0))
    outside = pk_mod.outside_alphabet(ps, s1, s2)
    legal = pk_mod.in_alphabet(ps, s1, s2)
    print("%s %sPREDICATE 1  pk_zero == 1.0  : %-5s   pk_zero = %.6f, %d of %d "
          "syndrome coefficients non-zero"
          % (TAG, indent, "HOLDS" if z == 1.0 else "FAILS", z, nz, ps.neq))
    print("%s %sPREDICATE 2  legal alphabet : %-5s   %d of %d coefficients "
          "outside |s1| <= %d, |s2| <= %d"
          % (TAG, indent, "HOLDS" if legal else "FAILS", outside, ps.ntot,
             ps.s1_clip, ps.s2_clip))
    both = bool(z == 1.0 and legal)
    if pk_mod.is_certificate(checker, ps, s1, s2) != both:
        raise Diverged("the two predicates printed above and pk.is_certificate "
                       "disagree on this candidate; pk.SUCCESS_CRITERION is the "
                       "single point of truth and this driver has drifted")
    return both


def negative_control(checker, ps, s1, s2):
    """Corrupt the candidate two ways; BOTH corruptions must be rejected."""
    a = s1.copy()
    was = int(a[0, 0])
    a[0, 0] = 0 if was != 0 else 1
    print("%s   A  s1[0][0] %+d -> %+d, a different legal coefficient"
          % (TAG, was, int(a[0, 0])))
    rejected_a = not predicates(checker, ps, a, s2, indent="      ")

    b = s2.copy()
    was = int(b[0, 0])
    b[0, 0] = ps.s2_clip + 1 if was >= 0 else -(ps.s2_clip + 1)
    print("%s   B  s2[0][0] %+d -> %+d, one step outside the alphabet"
          % (TAG, was, int(b[0, 0])))
    rejected_b = not predicates(checker, ps, s1, b, indent="      ")
    return rejected_a and rejected_b


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Verify one recovery certificate against a public key. No "
                    "ground truth, no collection data, no network.")
    p.add_argument("--pk", required=True,
                   help="the public key: a raw packed public key, or a key "
                        "container of which ONLY the public half is read")
    p.add_argument("--candidate", required=True,
                   help="the certificate: an .npz carrying s1 and s2, as written "
                        "by merge.py --recovered")
    args = p.parse_args(argv)

    try:
        ps, pk_bytes = read_public_key(args.pk)
        s1, s2, ignored = read_candidate(ps, args.candidate)
    except CannotRead as e:
        sys.stderr.write("%s CANNOT READ: %s\n" % (TAG, e))
        sys.stderr.write("%s RESULT: CANNOT READ -- no verdict was reached, and "
                         "this is NOT a failed check.\n" % TAG)
        return EXIT_CANNOT_READ

    print("%s %s" % (TAG, ps.describe()))
    print("%s public key  %d bytes, SHA-256 %s  (compare with the published hash)"
          % (TAG, len(pk_bytes), pk_mod.pkhash_of(pk_bytes)[:12]))
    print("%s criterion   %s" % (TAG, pk_mod.SUCCESS_CRITERION))
    if ignored:
        print("%s candidate   carries %s: IGNORED, never read, and on no code "
              "path below" % (TAG, ", ".join(ignored)))

    try:
        checker = pk_mod.make_checker(ps, pk_bytes)
        held = predicates(checker, ps, s1, s2)
        print("%s NEGATIVE CONTROL -- a corrupted candidate must be REJECTED on "
              "this same public key:" % TAG)
        fired = negative_control(checker, ps, s1, s2)
        print("%s NEGATIVE CONTROL %s" % (TAG, "fired: both corruptions rejected"
              if fired else "DID NOT FIRE: a corrupted candidate was accepted, "
              "so this run measured nothing"))
    except Diverged as e:
        sys.stderr.write("%s FATAL %s\n" % (TAG, e))
        return EXIT_DIVERGED
    except RuntimeError as e:
        # The exact GF(q) transform reads its twiddle table out of the reference
        # implementation rather than transcribing it (see `ntt.py`), so in a tree
        # where `make reference` has never run, the checker cannot be built at
        # all.  That is a MISSING INPUT, not a candidate that failed the
        # criterion, and an uncaught exception here would exit 1 -- the code this
        # file reserves for FAIL -- which is exactly the conflation the header
        # above refuses to make.  Say CANNOT READ, exit 2, and name the fix.
        sys.stderr.write("%s CANNOT READ: the checker could not be built, so no "
                         "candidate was ever evaluated: %s\n" % (TAG, e))
        sys.stderr.write("%s RESULT: CANNOT READ -- run `make reference` first "
                         "(one pinned clone, no compiler needed), or point "
                         "HPA_REF at an existing reference tree. This is NOT a "
                         "failed check.\n" % TAG)
        return EXIT_CANNOT_READ
    except (OSError, ValueError) as e:
        sys.stderr.write("%s CANNOT READ: the public key would not decode: %s\n"
                         % (TAG, e))
        return EXIT_CANNOT_READ

    if held and fired:
        print("%s RESULT: PASS -- both predicates hold, and the negative control "
              "fired." % TAG)
        return EXIT_PASS
    why = []
    if not held:
        why.append("the criterion does not hold on this candidate")
    if not fired:
        why.append("the negative control did not fire, so nothing here has been "
                   "shown capable of failing")
    print("%s RESULT: FAIL -- %s. The inputs were read; this is a verdict, not "
          "a read error." % (TAG, "; ".join(why)))
    return EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
