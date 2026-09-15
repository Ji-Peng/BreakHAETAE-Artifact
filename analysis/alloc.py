"""Message-band allocation: the single source of truth for who signs what.

Every signature in a collection run is identified by a uint64 message number.
The global estimate is a plain SUM of per-worker sufficient statistics, and that
sum is valid only if no message number is ever consumed twice.  This module is
what makes that structural rather than a matter of discipline: the uint64 space
is carved into nested, non-overlapping windows,

    offset(group, worker, slot) = group*GROUP_STRIDE
                                + worker*WORKER_WINDOW
                                + slot*SLOT_WIDTH

    SLOT_WIDTH    = 1e10   messages per slot
    WORKER_WINDOW = 1e14   = 10 000 slots per worker  (worker = 0..99)
    GROUP_STRIDE  = 1e16   = 100 workers per group    (group  = 1..99)

A "group" is any set of workers you want to keep in its own region of the space
-- a machine, a cluster, a collaborator -- and carries no meaning beyond that.
A "worker" is one collection process family within a group, and a "slot" is one
run of one collection pipeline.  A collector is launched to sign exactly
SLOT_WIDTH messages and then exit, so a pipeline cannot run past its own slot:
band disjointness is a property of the construction and not a bet on the run
finishing before something wraps.

WHY DISJOINTNESS IS A HARD REQUIREMENT AND NOT A TIDINESS RULE
--------------------------------------------------------------
Signing is deterministic in this implementation: the same message number always
yields the same signature.  Two workers sharing a range therefore do not
contribute independent samples that average out -- they contribute the SAME
sample twice, which biases the estimate towards whatever was double counted, by
an amount that does not shrink as the run grows.  A duplicated band is not
noise, it is a systematic error, and it is invisible in every downstream
readout.  Hence the invariant is enforced in the data (`stats.py`) and made
structural here.

SLOTS ARE NEVER REUSED
----------------------
A slot number is consumed per pipeline per RESTART, taken from a persistent
counter, and never handed out again.  If a restarted pipeline were given the
slot it had before, it would re-sign the range it had already signed and quietly
overwrite its own checkpoint -- the double-counting failure above, arriving
through the back door.  10 000 slots per worker is sized so that a long run
cannot exhaust the space: a worker cycling 16 pipelines every three days burns
about 1 950 slots per year.

EVERY OFFSET IS FAR ABOVE 2^32
------------------------------
This is deliberate and is asserted in `selftest`.  A collector that truncates
the message counter to 32 bits caps the number of DISTINCT messages at 4.29e9
and makes every pipeline re-sign the same range -- and it fails silently,
because the statistics keep accumulating and only the correlation stops
improving.  Offsets here are routinely larger than 2^32 by construction, so a
truncation cannot masquerade as a valid band.

CLI:
    alloc.py offset  <group> <worker> <slot>           -> one offset
    alloc.py offsets <group> <worker> <slot0> <count>  -> one per line
    alloc.py decode  <offset>                          -> (group, worker, slot)
    alloc.py selftest                                  -> invariant checks
"""

import sys

SLOT_WIDTH = 10_000_000_000              # 1e10 messages per slot
WORKER_WINDOW = 100_000_000_000_000      # 1e14 -> 10 000 slots per worker
GROUP_STRIDE = 10_000_000_000_000_000    # 1e16 -> 100 workers per group

MAX_SLOT = WORKER_WINDOW // SLOT_WIDTH   # 10 000
MAX_WORKER = GROUP_STRIDE // WORKER_WINDOW  # 100
MAX_GROUP = 99
UINT64_MAX = (1 << 64) - 1

# Group 0 is unusable: offset 0 cannot be distinguished from "unset".
MIN_GROUP = 1

# The reserved self-test region.  Every deployment signs the SAME range here and
# compares against a shipped reference, so it must never be summed into a real
# result.
#
# NOTE, because the obvious argument is exactly backwards: giving the self-test
# its own group does NOT make a stray self-test checkpoint get caught as an
# overlap.  This group is disjoint from every real group by construction, so the
# disjointness check is structurally incapable of noticing it and it would
# simply be added.  A self-test file carries a valid key hash, a valid parameter
# set and a valid band -- everything a real file has.  It is therefore refused
# BY LABEL in `stats.load_part` (see SELFTEST_LABEL there), which is the only
# check that can see it.
SELFTEST_GROUP = 99


class AllocError(ValueError):
    pass


def offset(group, worker, slot):
    """First message number of one slot's band."""
    group, worker, slot = int(group), int(worker), int(slot)
    if not MIN_GROUP <= group <= MAX_GROUP:
        raise AllocError("group %d out of range %d..%d"
                         % (group, MIN_GROUP, MAX_GROUP))
    if not 0 <= worker < MAX_WORKER:
        raise AllocError("worker %d out of range 0..%d" % (worker, MAX_WORKER - 1))
    if not 0 <= slot < MAX_SLOT:
        raise AllocError(
            "slot %d out of range 0..%d: this worker has exhausted its window. "
            "Do NOT wrap -- allocate a new worker id, because wrapping reissues "
            "a band that has already been signed." % (slot, MAX_SLOT - 1))
    off = group * GROUP_STRIDE + worker * WORKER_WINDOW + slot * SLOT_WIDTH
    if off + SLOT_WIDTH > UINT64_MAX:
        raise AllocError("offset %d would overflow uint64" % off)
    return off


def band(group, worker, slot):
    """The half-open band [lo, hi) a slot owns."""
    lo = offset(group, worker, slot)
    return lo, lo + SLOT_WIDTH


def decode(off):
    """Inverse of offset(): (group, worker, slot), or None if unaligned."""
    off = int(off)
    if off % SLOT_WIDTH:
        return None
    group, rest = divmod(off, GROUP_STRIDE)
    worker, rest = divmod(rest, WORKER_WINDOW)
    slot = rest // SLOT_WIDTH
    if not MIN_GROUP <= group <= MAX_GROUP:
        return None
    return group, worker, slot


def selftest():
    """Assert the properties the additivity of the whole estimate rests on."""
    # 1. A slot's whole band fits inside its worker window, and a worker's whole
    #    window fits inside its group stride.  This is what makes disjointness
    #    structural rather than a runtime check.
    assert MAX_SLOT * SLOT_WIDTH == WORKER_WINDOW
    assert MAX_WORKER * WORKER_WINDOW == GROUP_STRIDE

    # 2. Distinct coordinates never produce overlapping bands, and the encoding
    #    is invertible (so a band found in a data file can always be attributed).
    seen = {}
    for group in (MIN_GROUP, 2, MAX_GROUP // 2, SELFTEST_GROUP):
        for worker in (0, 1, MAX_WORKER - 1):
            for slot in (0, 1, MAX_SLOT - 1):
                lo, hi = band(group, worker, slot)
                for (plo, phi), who in seen.items():
                    assert hi <= plo or lo >= phi, \
                        "bands overlap: %s vs %s" % ((group, worker, slot), who)
                seen[(lo, hi)] = (group, worker, slot)
                assert decode(lo) == (group, worker, slot)

    # 3. Every real offset is far above 2^32 -- the truncation trap described in
    #    the module docstring, which caps distinct messages at 4.29e9 and makes
    #    every pipeline re-sign one range without ever reporting an error.
    assert offset(MIN_GROUP, 0, 0) > (1 << 32)
    assert SLOT_WIDTH > (1 << 32)

    # 4. Out-of-range coordinates are refused rather than wrapped.
    for bad in ((0, 0, 0), (MAX_GROUP + 1, 0, 0), (1, MAX_WORKER, 0),
                (1, 0, MAX_SLOT)):
        try:
            offset(*bad)
        except AllocError:
            pass
        else:
            raise AssertionError("offset%s should have been refused" % (bad,))

    # 5. The top of the space still fits in uint64 with a whole slot to spare.
    top = offset(MAX_GROUP, MAX_WORKER - 1, MAX_SLOT - 1)
    assert top + SLOT_WIDTH <= UINT64_MAX

    print("alloc selftest OK: slot=%d worker_window=%d group_stride=%d "
          "groups=%d..%d top=%d (uint64 max %d)"
          % (SLOT_WIDTH, WORKER_WINDOW, GROUP_STRIDE, MIN_GROUP, MAX_GROUP,
             top, UINT64_MAX))
    return 0


def main(argv):
    if len(argv) >= 5 and argv[1] == "offset":
        print(offset(argv[2], argv[3], argv[4]))
        return 0
    if len(argv) >= 6 and argv[1] == "offsets":
        g, w, s0, n = int(argv[2]), int(argv[3]), int(argv[4]), int(argv[5])
        for k in range(n):
            print(offset(g, w, s0 + k))
        return 0
    if len(argv) >= 3 and argv[1] == "decode":
        print(decode(int(argv[2])))
        return 0
    if len(argv) >= 2 and argv[1] == "selftest":
        return selftest()
    sys.stderr.write(__doc__.split("CLI:")[-1].lstrip("\n"))
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
