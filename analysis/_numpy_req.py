"""The numpy floor, enforced once, at import time.

WHY THIS FILE EXISTS
====================
`requirements.txt` at the artifact root pins `numpy>=1.19,<3`, but a pin in a
text file is a request to whoever installs, not a property of the run.  A tree
checked out next to an older numpy -- and 1.16 is still what several distribution
packages ship -- would import it happily and then go wrong somewhere downstream,
in arithmetic, with no message naming the cause.

The two behaviours this package depends on that a pre-1.19 numpy does not give:

  * `np.floor_divide` and `%` on signed integer arrays with negative operands
    are what both fold quantisers are written in terms of, and the endgame's
    GF(q) reduction relies on the same floor convention;
  * `np.savez` / `np.load` round-trips of the sufficient statistics, which
    `stats.py` re-reads and sums, and whose header handling changed.

So the floor is checked where it can actually be enforced, and the message says
what to do instead of surfacing as an arithmetic difference three modules away.

WHERE IT IS CALLED FROM
=======================
Importing this module performs the check.  Every module under `analysis/` that
imports numpy imports this one immediately afterwards.  It is NOT enough to put
the check only in `analysis/__init__.py`: the artifact's own commands run these
files as scripts (`python3 analysis/fold.py`), and a script run that way never
executes the package `__init__`.  A guard placed only there would be correct,
documented and never run -- a failure mode this tree has already had once, and
records in its Makefile.

The upper bound (`<3`) is in `requirements.txt` and deliberately NOT asserted
here.  numpy 3 does not exist yet, so an assertion against it would be a
prediction about an unreleased library, and it would turn a future environment
into a hard refusal on no evidence.  The pin expresses caution at install time;
this file refuses only what is known to be too old.
"""

MIN_NUMPY = (1, 19)


def _parse(version):
    """Leading numeric components of a version string, as a tuple of ints."""
    parts = []
    for chunk in str(version).split(".")[:2]:
        digits = ""
        for ch in chunk:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def require(numpy_module=None):
    """Raise ImportError with a clear message if numpy is older than MIN_NUMPY.

    Returns the version tuple it parsed.  A version string it cannot parse is
    ACCEPTED and reported as unparsed rather than refused: refusing an
    unrecognised version string would reject a working environment on the
    strength of a formatting difference.
    """
    if numpy_module is None:
        import numpy as numpy_module
    have = _parse(getattr(numpy_module, "__version__", ""))
    if not have:
        return have
    if have < MIN_NUMPY:
        raise ImportError(
            "this artifact needs numpy %s or newer, but numpy %s is installed.\n"
            "  Integer floor division and modulo on negative operands, which "
            "both fold\n"
            "  quantisers and the GF(q) endgame are written in terms of, are "
            "not the\n"
            "  same on older numpy, and the difference does not announce "
            "itself.\n"
            "  Install the pinned range:  python3 -m pip install -r "
            "requirements.txt"
            % (".".join(str(x) for x in MIN_NUMPY),
               getattr(numpy_module, "__version__", "?")))
    return have


require()
