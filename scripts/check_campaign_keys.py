"""Confirm that the shipped campaign PUBLIC keys hash to what the paper prints.

WHAT THIS CHECKS, AND THE MUCH LARGER THING IT DOES NOT
-------------------------------------------------------
The paper's recovery table has eight rows.  Exactly TWO of them are decidable
from a public key alone, and those two are all this script decides:

    Parameter set             -- from the packed length, which is distinct for
                                 all three levels (992 / 1472 / 2080 bytes)
    Public-key hash prefix    -- SHA-256 over those same bytes

The other six rows -- the signature counts, the correlation, the rounding-error
counts, the endgame support, pk_zero and the coefficient agreement -- are
properties of a campaign, not of a key, and nothing in THIS script recomputes
them.  A reader who runs it has confirmed that the four keys the paper names
are real keys with the hashes it prints.  That is a small claim, and it is
deliberately the only one this script makes.

The larger one is a different command.  `make campaign` runs the pipeline on the
campaign sufficient statistics under data/campaign/stats/ and recovers all four
signing keys from them; what it establishes, and the sense in which it does NOT
reproduce that table cell for cell, is set out in data/README.md and in the
claim table of README.md.  Keep the two apart: this script needs nothing but a
public key, and it is worth having for exactly that reason.

THE EXPECTED VALUES BELOW ARE A TRANSCRIPTION, AND YOU SHOULD TREAT THEM AS ONE
------------------------------------------------------------------------------
They were copied by hand out of the paper's recovery table.  A transcription
that is checked only against itself proves nothing about the paper, so this
script prints the transcribed value NEXT TO the computed one and asks you to
compare the transcription with your own copy of the paper.  It cannot do that
half for you.

A file that cannot be read exits 2 and says CANNOT READ; a file that is read and
disagrees exits 1 and says MISMATCH.  Those are different answers and are never
printed as the same sentence.

    python3 scripts/check_campaign_keys.py
"""

import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ART, "analysis"))

import params as params_mod          # noqa: E402  (path set above)

TAG = "[campaign]"

EXIT_OK, EXIT_MISMATCH, EXIT_CANNOT_READ = 0, 1, 2

# Transcribed from the paper's recovery table.  Compare these against your copy
# of the paper by eye; this script cannot do that for you.
EXPECTED = (
    # label,   file,                             parameter set, hash prefix
    ("Key A", "data/campaign/keyA_haetae120.pk", "HAETAE-120", "019af309"),
    ("Key B", "data/campaign/keyB_haetae120.pk", "HAETAE-120", "ba56ec97"),
    ("Key C", "data/campaign/keyC_haetae260.pk", "HAETAE-260", "aa50aac0"),
    ("Key D", "data/campaign/keyD_haetae120.pk", "HAETAE-120", "4dd54038"),
)


def read_key(relpath):
    """Bytes of one packed public key.  Unreadable is an exception, not a False."""
    path = os.path.join(ART, relpath)
    try:
        with open(path, "rb") as fh:
            blob = fh.read()
    except OSError as e:
        raise IOError("%s: %s" % (relpath, e))
    if not blob:
        raise IOError("%s: the file is present but EMPTY, which is not the same "
                      "as absent" % relpath)
    return blob


def main():
    print("%s the two rows of the paper's recovery table that a public key can "
          "settle" % TAG)
    print("%s (the other six are campaign properties; nothing HERE recomputes "
          "them -- `make campaign` is the command that does, on the shipped "
          "statistics)" % TAG)
    print()
    bad = 0
    unreadable = 0
    for label, relpath, want_set, want_prefix in EXPECTED:
        try:
            blob = read_key(relpath)
        except IOError as e:
            print("%s %-6s CANNOT READ: %s" % (TAG, label, e))
            unreadable += 1
            continue
        digest = hashlib.sha256(blob).hexdigest()
        try:
            ps_name = params_mod.by_pk_bytes(len(blob)).name
        except params_mod.ParamError:
            ps_name = "unrecognised (%d bytes)" % len(blob)
        set_ok = (ps_name == want_set)
        hash_ok = digest.startswith(want_prefix)
        print("%s %-6s %s" % (TAG, label, relpath))
        print("%s        %d bytes -> %-12s   paper says %-12s  %s"
              % (TAG, len(blob), ps_name, want_set, "OK" if set_ok else "MISMATCH"))
        print("%s        SHA-256 %s"  % (TAG, digest))
        print("%s        prefix  %-8s          paper says %-8s      %s"
              % (TAG, digest[:8], want_prefix, "OK" if hash_ok else "MISMATCH"))
        if not (set_ok and hash_ok):
            bad += 1
    print()
    if unreadable:
        print("%s RESULT: CANNOT READ -- %d of %d keys could not be read, so no "
              "verdict was reached on them. This is NOT a failed check."
              % (TAG, unreadable, len(EXPECTED)))
        return EXIT_CANNOT_READ
    if bad:
        print("%s RESULT: MISMATCH -- %d of %d keys do not agree with the "
              "transcribed table. The files were read; this is a verdict."
              % (TAG, bad, len(EXPECTED)))
        return EXIT_MISMATCH
    print("%s RESULT: all %d public keys agree with the transcribed table."
          % (TAG, len(EXPECTED)))
    print("%s Now check the transcription itself: the parameter sets and hash "
          "prefixes printed above as \"paper says\" should be the ones in your "
          "copy of the paper." % TAG)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
