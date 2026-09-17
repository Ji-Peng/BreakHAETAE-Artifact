"""Loading, verification and summation of sufficient statistics.

The estimator is a centred regression whose input is a fixed-size vector of
additive sufficient statistics (see `accumulator.py`).  Because they are
additive, a run of any size can be split across any number of independent
processes and summed at the end -- but only if the pieces satisfy three
conditions.  This module is where those conditions are checked, and it is used
by both the per-group aggregation step and the final merge, so that both apply
exactly the same rules.

Two file shapes are accepted and normalised into the same record:

  * a PART, written by one collection pipeline, carrying the single message band
    [off_lo, off_hi) it consumed;
  * an AGGREGATE, written by `save_aggregate`, carrying the full list of the
    bands it was built from, in bands_lo / bands_hi.

An aggregate carries its constituent bands forward, so disjointness stays
checkable after aggregation: the final merge re-verifies every ORIGINAL band
globally, rather than merely checking that one aggregate does not collide with
another.  Aggregation is a summation step, not a loss of provenance.

THE THREE INVARIANTS
--------------------
1. One key.  Every input must carry the same public-key hash.  Statistics from
   two different keys sum into a plausible-looking and meaningless estimate:
   nothing downstream can detect it, because the result has the right shape and
   the right magnitudes and simply does not converge.

2. One parameter set.  (N, K, L, M) must agree across all inputs, and must
   identify one of the known HAETAE levels.  The shapes differ between levels,
   so a mixed sum would usually fail on a shape somewhere -- but it is checked
   explicitly and by name, so the diagnostic says what actually happened rather
   than reporting a broadcast error five stack frames away.

3. Disjoint message bands.  Sufficient statistics are additive only over
   DISJOINT sets of signatures.  Signing is deterministic here, so the same
   message number always produces the same signature: a duplicated band does not
   contribute independent samples that average out, it contributes the same
   sample twice and biases the estimate by an amount that does not shrink as the
   run grows.  Overlapping bands, and bands whose widths do not sum to the
   recorded count, are therefore refused.

All three ABORT.  Nothing here skips and continues: a violated invariant raises,
because silently dropping or silently summing data is how an analysis ends up
reporting a number that cannot be defended.

THE ONE EXCEPTION, AND IT IS OPT-IN AND LOUD
--------------------------------------------
One shipped input predates the band-carrying file format: the HAETAE-120 key-A
campaign statistics were written by a collector that recorded no message band at
all.  Invariant 3 therefore cannot be re-verified for that file -- not weakly,
not partially; the metadata it would check does not exist.  Such a file declares
the gap in its own header, in `bands_absent_cnt`, and this module REFUSES it by
default with a message naming the flag that would accept it.  `allow_bandless`
is that flag; passing it prints a warning to stderr on every load and every
merge, and the aggregate that results carries `bands_absent_cnt` forward, so a
downstream reader is told the same thing rather than inheriting a clean-looking
file.  For those signatures, disjointness rests on the campaign's operating
discipline at the time and on nothing this code can check.

A bandless count is NOT laundered into the band arithmetic.  It is carried in
`cnt_unbanded`, and the width-versus-count identity becomes
`sum(widths) + cnt_unbanded == cnt`, so a file that is partly banded still has
its banded half checked exactly as before.
"""

import glob
import os
import sys

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

try:
    from . import alloc, params as params_mod
except ImportError:                      # executed as a script, not imported
    import alloc
    import params as params_mod

# The statistics themselves.  Complex arrays (nch, N), real arrays (N,), and
# plain scalars; see accumulator.py for what each one accumulates.
SUM_KEYS_C = ("S_aW", "S_W")
SUM_KEYS_F = ("S_a2k", "S_ak", "S_k")
SUM_KEYS_S = ("S_a", "S_a2", "S_asig", "S_sig")
SUM_KEYS = SUM_KEYS_C + SUM_KEYS_F + SUM_KEYS_S

PART_FMT = "hpa-part-1"
AGG_FMT = "hpa-agg-1"

# Provenance label reserved for pre-run self-tests.  Files carrying it are
# refused here, and here is the ONLY place they can be caught: a self-test band
# is disjoint from every real band by construction (see alloc.SELFTEST_GROUP),
# so the overlap check is structurally incapable of noticing one, and it is
# otherwise a perfectly well-formed file -- right key, right parameter set,
# right band -- that would simply be summed in.
SELFTEST_LABEL = "selftest"

# Header field by which a file DECLARES that some of its signatures carry no
# message band.  A file without this field is an ordinary file and is checked in
# full; a file with it is refused unless the caller opts in by name.  The field
# is a COUNT rather than a flag so that the width-versus-count identity stays an
# identity: sum(band widths) + bands_absent_cnt == cnt.
BANDLESS_KEY = "bands_absent_cnt"

BANDLESS_FLAG = "--allow-legacy-bands"


def warn_bandless(what, cnt):
    """Say, every time, that invariant 3 was not checked for these signatures."""
    sys.stderr.write(
        "[stats] WARNING %s: %d signature(s) carry NO message band, so invariant "
        "3 (disjoint bands) was NOT checked for them. Accepted only because "
        "%s was passed. For those signatures disjointness rests on the "
        "collecting campaign's own discipline and on nothing this code can "
        "verify.\n" % (what, cnt, BANDLESS_FLAG))


class StatsError(RuntimeError):
    """A violated invariant.  ALWAYS FATAL; never downgraded to a warning.

    Nothing catches this to keep going.  Skipping an input that violates an
    invariant is indistinguishable, in the result, from never having collected
    it -- and the whole point of recording provenance is that the analysis can
    say which signatures it summed.
    """


class UnreadableError(StatsError):
    """The file could not be opened or decoded at all.

    This is the ONE tolerable failure, and only because it is transient: a
    checkpoint being replaced can be momentarily unopenable, in which case this
    pass undercounts by one part and the next pass picks it up.  It is a
    SUBCLASS of StatsError so that a caller which does not opt in still aborts.

    Everything else -- a foreign key, a foreign parameter set, a missing or
    inconsistent band -- is a plain StatsError and stops the run, because none
    of those heal on their own and all of them corrupt the sum.
    """


class Stats(object):
    """Summed sufficient statistics plus the provenance needed to verify them."""

    def __init__(self, params, pkhash=""):
        self.params = params_mod.resolve(params)
        self.pkhash = pkhash
        self.cnt = 0
        self.arrays = {}
        self.scalars = {}
        self.bands_lo = []
        self.bands_hi = []
        # Signatures whose message band was never recorded.  Kept OUT of the
        # band arithmetic on purpose, so that the banded part of a mixed input
        # is still checked exactly.
        self.cnt_unbanded = 0
        # provenance for reporting: label -> [cnt, nbands]
        self.by_label = {}
        self.nfiles = 0

    # Convenience passthroughs, so call sites read `st.N` as before.
    @property
    def N(self):
        return self.params.N

    @property
    def K(self):
        return self.params.K

    @property
    def L(self):
        return self.params.L

    @property
    def M(self):
        return self.params.M

    @property
    def nch(self):
        return self.params.nch

    def __repr__(self):
        return ("<Stats %s cnt=%d files=%d bands=%d unbanded=%d key=%s>"
                % (self.params.name, self.cnt, self.nfiles, len(self.bands_lo),
                   self.cnt_unbanded, self.pkhash[:12]))


def _as_str(v):
    if isinstance(v, np.ndarray):
        v = v.item()
    if isinstance(v, bytes):
        return v.decode()
    return str(v)


def atomic_savez(path, payload):
    """Write an npz that a reader can never see half-written.

    The scratch name is DOT-PREFIXED on purpose.  numpy appends ".npz" to the
    name it is given, so a plain "<path>.tmp" lands on "<path>.tmp.npz" -- which
    still matches a "*.npz" glob while it is being written, and gets picked up
    as a second copy of a band that is already accounted for.  The leading dot
    keeps the in-flight file out of that glob.
    """
    d, b = os.path.split(os.path.abspath(path))
    tmp = os.path.join(d, "." + b + ".tmp")
    np.savez(tmp, **payload)
    os.replace(tmp + ".npz", path)


def load_part(path, expect_params=None, expect_pkhash=None, allow_bandless=False):
    """Load one npz (part or aggregate) into a Stats record, checking it.

    `allow_bandless` accepts a file that DECLARES, in BANDLESS_KEY, that some of
    its signatures carry no message band.  Without it such a file is refused by
    name; with it the acceptance is announced on stderr on every load.  It never
    relaxes anything for a file that does not carry that declaration.
    """
    try:
        d = np.load(path, allow_pickle=False)
    except Exception as e:               # corrupt, truncated, or mid-replace
        raise UnreadableError("%s: cannot load (%s)" % (path, e))

    missing = [k for k in SUM_KEYS if k not in d.files]
    if missing or "cnt" not in d.files:
        raise StatsError("%s: not a statistics file (missing %s)"
                         % (path, missing or ["cnt"]))
    if "pkhash" not in d.files:
        raise StatsError(
            "%s: carries no public-key hash, so invariant 1 (one key) cannot be "
            "checked. Refusing to merge blind." % path)
    for k in ("N", "K", "L", "M"):
        if k not in d.files:
            raise StatsError("%s: header has no %s; the parameter set cannot be "
                             "identified" % (path, k))

    try:
        ps = params_mod.by_dims(int(d["N"]), int(d["K"]), int(d["L"]), int(d["M"]))
    except params_mod.ParamError as e:
        raise StatsError("%s: %s" % (path, e))
    if expect_params is not None:
        want = params_mod.resolve(expect_params)
        if ps is not want:
            raise StatsError(
                "%s: parameter set %s (N=%d K=%d L=%d M=%d) is not %s "
                "(N=%d K=%d L=%d M=%d). Statistics from two levels must never "
                "be summed." % (path, ps.name, ps.N, ps.K, ps.L, ps.M,
                                want.name, want.N, want.K, want.L, want.M))

    st = Stats(ps)
    st.pkhash = _as_str(d["pkhash"])
    if expect_pkhash and st.pkhash != expect_pkhash:
        raise StatsError("%s: key hash %s... is not the expected %s..."
                         % (path, st.pkhash[:16], expect_pkhash[:16]))
    st.cnt = int(d["cnt"])
    if st.cnt < 0:
        raise StatsError("%s: negative count %d" % (path, st.cnt))
    st.arrays = dict((k, np.asarray(d[k])) for k in SUM_KEYS_C + SUM_KEYS_F)
    st.scalars = dict((k, float(d[k])) for k in SUM_KEYS_S)
    st.nfiles = 1

    want_shape = (ps.nch, ps.N)
    for k in SUM_KEYS_C:
        if st.arrays[k].shape != want_shape:
            raise StatsError("%s: %s has shape %s, expected %s for %s"
                             % (path, k, st.arrays[k].shape, want_shape, ps.name))
    for k in SUM_KEYS_F:
        if st.arrays[k].shape != (ps.N,):
            raise StatsError("%s: %s has shape %s, expected (%d,)"
                             % (path, k, st.arrays[k].shape, ps.N))

    declared_unbanded = int(d[BANDLESS_KEY]) if BANDLESS_KEY in d.files else 0
    if declared_unbanded < 0:
        raise StatsError("%s: negative %s" % (path, BANDLESS_KEY))
    if declared_unbanded > st.cnt:
        raise StatsError("%s: %s is %d but the recorded count is only %d"
                         % (path, BANDLESS_KEY, declared_unbanded, st.cnt))
    if declared_unbanded:
        if not allow_bandless:
            raise StatsError(
                "%s: %d of its %d signatures carry NO message band (%s=%d in "
                "the header), so invariant 3 (disjoint bands) cannot be checked "
                "for them. This file is refused unless %s is passed, which "
                "accepts it and says so on every run."
                % (path, declared_unbanded, st.cnt, BANDLESS_KEY,
                   declared_unbanded, BANDLESS_FLAG))
        st.cnt_unbanded = declared_unbanded
        warn_bandless(path, declared_unbanded)

    if "bands_lo" in d.files:                                 # aggregate
        st.bands_lo = [int(x) for x in np.asarray(d["bands_lo"]).ravel()]
        st.bands_hi = [int(x) for x in np.asarray(d["bands_hi"]).ravel()]
        if "by_label_names" in d.files:
            names = [_as_str(x) for x in np.asarray(d["by_label_names"]).ravel()]
            cnts = [int(x) for x in np.asarray(d["by_label_cnts"]).ravel()]
            nbs = [int(x) for x in np.asarray(d["by_label_nbands"]).ravel()]
            st.by_label = dict((n, [c, b]) for n, c, b in zip(names, cnts, nbs))
            if SELFTEST_LABEL in st.by_label:
                raise StatsError(
                    "%s: this aggregate contains SELF-TEST data (label %r), "
                    "which must never be summed into a result."
                    % (path, SELFTEST_LABEL))
    elif "off_lo" in d.files:                                 # part
        lo = int(d["off_lo"])
        hi = int(d["off_hi"]) if "off_hi" in d.files else lo + st.cnt
        st.bands_lo = [lo]
        st.bands_hi = [hi]
        label = _as_str(d["label"]) if "label" in d.files else "unknown"
        st.by_label = {label: [st.cnt, 1]}
        if label == SELFTEST_LABEL:
            raise StatsError(
                "%s: this is SELF-TEST data (label %r), which must never be "
                "summed into a result." % (path, SELFTEST_LABEL))
    elif declared_unbanded == st.cnt:
        # Fully bandless, and it SAID SO in its header; the refusal above
        # already gave the caller the choice.  A file that merely lacks band
        # metadata without declaring it falls through to the next branch.
        st.bands_lo = []
        st.bands_hi = []
        if "by_label_names" in d.files:
            names = [_as_str(x) for x in np.asarray(d["by_label_names"]).ravel()]
            cnts = [int(x) for x in np.asarray(d["by_label_cnts"]).ravel()]
            nbs = [int(x) for x in np.asarray(d["by_label_nbands"]).ravel()]
            st.by_label = dict((n, [c, b]) for n, c, b in zip(names, cnts, nbs))
            if SELFTEST_LABEL in st.by_label:
                raise StatsError(
                    "%s: this aggregate contains SELF-TEST data (label %r), "
                    "which must never be summed into a result."
                    % (path, SELFTEST_LABEL))
    else:
        raise StatsError("%s: records no message band, so invariant 3 (disjoint "
                         "bands) cannot be checked. Refusing to merge blind."
                         % path)

    if len(st.bands_lo) != len(st.bands_hi):
        raise StatsError("%s: band arrays disagree in length" % path)
    for lo, hi in zip(st.bands_lo, st.bands_hi):
        if hi < lo:
            raise StatsError("%s: inverted band [%d,%d)" % (path, lo, hi))
    # WHAT THIS CATCHES, AND WHERE IT IS VACUOUS.  On a PART written by a
    # collector the upper edge is off_lo + cnt (accumulator.py, and the same
    # fallback two branches above), so the widths agree with the count BY
    # CONSTRUCTION and this test has no way to fail.  It is not independent
    # evidence about such a file, and describing it as though it were
    # overstates the guard -- see the "vacuous invariant" note in README.md.
    # Where it does bite is the other two shapes: an AGGREGATE, whose band
    # list and summed count are produced by separate code paths, so a merge
    # that dropped or double-counted a band is caught here; and any file whose
    # band metadata was altered after it was written.  Both are real, so the
    # test stays.  Case 6 of selftest() exercises it via the second shape.
    total = sum(hi - lo for lo, hi in zip(st.bands_lo, st.bands_hi))
    if total + st.cnt_unbanded != st.cnt:
        raise StatsError(
            "%s: band widths sum to %d (plus %d declared bandless) but the "
            "recorded count is %d. The band list and the statistics disagree, "
            "so neither can be trusted."
            % (path, total, st.cnt_unbanded, st.cnt))
    if not st.by_label:
        st.by_label = {"unknown": [st.cnt, len(st.bands_lo)]}
    return st


def check_disjoint(bands_lo, bands_hi, what="input"):
    """Raise unless the non-empty bands are pairwise disjoint.  O(n log n)."""
    ivs = sorted((lo, hi) for lo, hi in zip(bands_lo, bands_hi) if hi > lo)
    for i in range(1, len(ivs)):
        if ivs[i][0] < ivs[i - 1][1]:
            raise StatsError(
                "%s: OVERLAPPING message bands [%d,%d) and [%d,%d). Summing "
                "these would count the same deterministic signatures twice, "
                "which biases the estimate rather than averaging out. Refusing "
                "to merge." % (what, ivs[i - 1][0], ivs[i - 1][1],
                               ivs[i][0], ivs[i][1]))
    return len(ivs)


def merge(parts, what="merge"):
    """Sum a list of Stats, enforcing every invariant."""
    parts = list(parts)
    if not parts:
        raise StatsError("%s: nothing to merge" % what)

    ref = parts[0]
    out = Stats(ref.params, pkhash=ref.pkhash)
    out.arrays = dict((k, np.zeros_like(ref.arrays[k], dtype=np.complex128))
                      for k in SUM_KEYS_C)
    out.arrays.update(dict((k, np.zeros_like(ref.arrays[k], dtype=np.float64))
                           for k in SUM_KEYS_F))
    out.scalars = dict((k, 0.0) for k in SUM_KEYS_S)

    for p in parts:
        if p.params is not ref.params:                        # invariant 2
            raise StatsError(
                "%s: parameter-set mismatch, %s versus %s"
                % (what, p.params.name, ref.params.name))
        if p.pkhash != ref.pkhash:                            # invariant 1
            raise StatsError(
                "%s: public-key hash mismatch %s... versus %s... -- statistics "
                "from two different keys must never be summed"
                % (what, p.pkhash[:16], ref.pkhash[:16]))
        for k in SUM_KEYS_C + SUM_KEYS_F:
            out.arrays[k] += p.arrays[k]
        for k in SUM_KEYS_S:
            out.scalars[k] += p.scalars[k]
        out.cnt += p.cnt
        out.cnt_unbanded += p.cnt_unbanded
        out.bands_lo += p.bands_lo
        out.bands_hi += p.bands_hi
        out.nfiles += p.nfiles
        for label, (c, b) in p.by_label.items():
            e = out.by_label.setdefault(label, [0, 0])
            e[0] += c
            e[1] += b

    check_disjoint(out.bands_lo, out.bands_hi, what)           # invariant 3
    total = sum(hi - lo for lo, hi in zip(out.bands_lo, out.bands_hi))
    if total + out.cnt_unbanded != out.cnt:
        raise StatsError("%s: band widths total %d (plus %d bandless) but the "
                         "summed count is %d" % (what, total, out.cnt_unbanded,
                                                 out.cnt))
    if out.cnt_unbanded:
        # Said again here, not only at load time: a merge is where the number a
        # reader quotes is formed, and this is the sentence that qualifies it.
        warn_bandless(what, out.cnt_unbanded)
    return out


def save_aggregate(st, path, extra=None):
    """Write a Stats record as an aggregate npz, atomically.

    The constituent band list travels with it, which is what keeps invariant 3
    checkable at the original granularity after any number of aggregation steps.
    """
    names = sorted(st.by_label)
    payload = dict(st.arrays)
    payload.update(dict((k, np.float64(v)) for k, v in st.scalars.items()))
    payload.update(
        N=st.params.N, K=st.params.K, L=st.params.L, M=st.params.M,
        mode=st.params.mode, cnt=st.cnt, fmt=AGG_FMT, pkhash=st.pkhash,
        bands_lo=np.array(st.bands_lo, dtype=np.uint64),
        bands_hi=np.array(st.bands_hi, dtype=np.uint64),
        by_label_names=np.array(names),
        by_label_cnts=np.array([st.by_label[n][0] for n in names], dtype=np.int64),
        by_label_nbands=np.array([st.by_label[n][1] for n in names], dtype=np.int64),
        nfiles=st.nfiles,
    )
    # Carry the gap forward.  Writing it only when non-zero keeps every ordinary
    # aggregate byte-for-byte what it was, and means a reader of an ordinary
    # file never has to know this field exists.
    if st.cnt_unbanded:
        payload[BANDLESS_KEY] = np.int64(st.cnt_unbanded)
    if extra:
        payload.update(extra)
    atomic_savez(path, payload)


def expand_inputs(patterns):
    """Glob a list of patterns and directories into a sorted, unique file list.

    De-duplication is by resolved path, so naming the same file twice on the
    command line is not itself an error.  Presenting the same STATISTICS twice
    under two different names is a different matter, and is caught by the band
    overlap check, which is where it belongs: what makes a duplicate fatal is
    the repeated message band, not the repeated file name.
    """
    files = []
    for p in patterns:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, "*.npz")))
        else:
            files += sorted(glob.glob(p))
    seen, out = set(), []
    for f in files:
        rp = os.path.realpath(f)
        if rp not in seen:
            seen.add(rp)
            out.append(f)
    return out


def load_all(patterns, expect_params=None, expect_pkhash=None,
             tolerate_unreadable=True, allow_bandless=False):
    """Load every input, returning (parts, transient_failure_messages).

    A part can be momentarily unopenable while its checkpoint is replaced, which
    is benign: this pass undercounts and the next one picks it up.  That, and
    only that, is tolerated, and only when `tolerate_unreadable` is set.

    An input that violates an invariant is NOT skipped -- it propagates and stops
    the run.  Downgrading it to "unreadable" would be the warn-and-continue this
    package exists to avoid: the result would be a number computed from an
    unknown subset of the inputs, reported as though it came from all of them.
    """
    parts, transient = [], []
    for f in expand_inputs(patterns):
        try:
            parts.append(load_part(f, expect_params, expect_pkhash,
                                   allow_bandless=allow_bandless))
        except UnreadableError as e:
            if not tolerate_unreadable:
                raise
            transient.append(str(e))
    return parts, transient


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def _fabricate(path, ps, pkhash, cnt, off_lo, label="w1", seed=0):
    """Write a well-formed part file with reproducible pseudo-statistics."""
    rng = np.random.RandomState(seed)
    payload = dict(
        S_aW=(rng.randn(ps.nch, ps.N) + 1j * rng.randn(ps.nch, ps.N)),
        S_W=(rng.randn(ps.nch, ps.N) + 1j * rng.randn(ps.nch, ps.N)),
        S_a2k=rng.rand(ps.N), S_ak=rng.rand(ps.N), S_k=rng.rand(ps.N),
        S_a=1.5, S_a2=2.5, S_asig=0.5, S_sig=0.25,
        cnt=cnt, N=ps.N, K=ps.K, L=ps.L, M=ps.M, mode=ps.mode,
        fmt=PART_FMT, pkhash=pkhash, label=label,
        off_lo=np.uint64(off_lo), off_hi=np.uint64(off_lo + cnt),
    )
    atomic_savez(path, payload)
    return path


def selftest(verbose=True):
    """Prove that the three invariants actually fire, on real files on disk.

    The two checks the paper names are cases 2 and 3 below: the same statistics
    presented twice are REFUSED, and moving one band clear of the others makes
    the summed count exactly double.  Together they show that the guard is
    against duplicated SIGNATURES and not against duplicated file names -- the
    identical data is accepted the moment it describes a genuinely different
    part of the message space.
    """
    import shutil
    import tempfile

    ps = params_mod.HAETAE260
    other = params_mod.HAETAE120
    pk_a = "a" * 64
    pk_b = "b" * 64
    cnt = 1000
    d = tempfile.mkdtemp(prefix="hpa-stats-selftest-")
    ok = []
    try:
        lo0 = alloc.offset(1, 0, 0)
        p0 = _fabricate(os.path.join(d, "part_0.npz"), ps, pk_a, cnt, lo0, "w1", 1)

        # 1. A single well-formed part loads, and identifies its own level.
        st0 = load_part(p0)
        assert st0.params is ps and st0.cnt == cnt
        assert st0.bands_lo == [lo0] and st0.bands_hi == [lo0 + cnt]
        ok.append("a well-formed part loads and self-identifies as %s" % ps.name)

        # 2. THE SAME STATISTICS PRESENTED TWICE ARE REFUSED.  The file is
        #    copied to a second name, so de-duplication by path cannot help: what
        #    must be caught is the repeated message band.
        p0copy = os.path.join(d, "part_0_copy.npz")
        shutil.copyfile(p0, p0copy)
        parts, bad = load_all([os.path.join(d, "part_0*.npz")])
        assert not bad and len(parts) == 2
        try:
            merge(parts, what="duplicate-band test")
        except StatsError as e:
            assert "OVERLAP" in str(e).upper()
        else:
            raise AssertionError(
                "FATAL: the same statistics were accepted twice; the "
                "double-counting guard is not working")
        ok.append("the same statistics presented twice are REFUSED (overlap)")

        # 3. MOVING ONE BAND CLEAR MAKES THE COUNT EXACTLY DOUBLE.  Same numbers,
        #    same key, same level -- only the message band differs, and that is
        #    the whole of what makes two contributions summable.
        lo1 = alloc.offset(1, 0, 1)
        assert lo1 >= lo0 + cnt
        p1 = _fabricate(os.path.join(d, "part_1.npz"), ps, pk_a, cnt, lo1, "w1", 1)
        parts = [load_part(p0), load_part(p1)]
        st = merge(parts, what="disjoint-band test")
        assert st.cnt == 2 * cnt, "expected %d, got %d" % (2 * cnt, st.cnt)
        for k in SUM_KEYS_S:
            assert abs(st.scalars[k] - 2 * st0.scalars[k]) < 1e-12
        for k in SUM_KEYS_C + SUM_KEYS_F:
            assert np.allclose(st.arrays[k], 2 * st0.arrays[k])
        ok.append("moving one band clear makes the aggregate count exactly "
                  "double (%d + %d = %d)" % (cnt, cnt, st.cnt))

        # 4. Invariant 1: two keys never sum.
        p2 = _fabricate(os.path.join(d, "part_2.npz"), ps, pk_b, cnt,
                        alloc.offset(2, 0, 0), "w2", 2)
        try:
            merge([load_part(p0), load_part(p2)], what="mixed-key test")
        except StatsError as e:
            assert "hash mismatch" in str(e)
        else:
            raise AssertionError("statistics from two keys were summed")
        ok.append("statistics carrying two different key hashes are REFUSED")

        # 5. Invariant 2: two levels never sum, and the diagnostic names them.
        p3 = _fabricate(os.path.join(d, "part_3.npz"), other, pk_a, cnt,
                        alloc.offset(3, 0, 0), "w3", 3)
        try:
            load_part(p3, expect_params=ps)
        except StatsError as e:
            assert other.name in str(e) and ps.name in str(e)
        else:
            raise AssertionError("a %s file was accepted into a %s run"
                                 % (other.name, ps.name))
        ok.append("a %s file is REFUSED by name in a %s run"
                  % (other.name, ps.name))

        # 6. A band whose width contradicts the recorded count is refused: the
        #    two would have to be reconciled by guessing, and a guess here is a
        #    silent miscount.
        badp = os.path.join(d, "part_bad.npz")
        _fabricate(badp, ps, pk_a, cnt, alloc.offset(4, 0, 0), "w4", 4)
        z = dict(np.load(badp))
        z["off_hi"] = np.uint64(int(z["off_lo"]) + cnt + 7)
        atomic_savez(badp, z)
        try:
            load_part(badp)
        except StatsError as e:
            assert "band widths sum to" in str(e)
        else:
            raise AssertionError("a band/count disagreement was accepted")
        ok.append("a band whose width contradicts the count is REFUSED")

        # 7. Self-test data is refused BY LABEL.  Its band is disjoint from every
        #    real band, so no overlap check could ever see it.
        sp = _fabricate(os.path.join(d, "part_selftest.npz"), ps, pk_a, cnt,
                        alloc.offset(alloc.SELFTEST_GROUP, 0, 0),
                        SELFTEST_LABEL, 5)
        try:
            load_part(sp)
        except StatsError as e:
            assert SELFTEST_LABEL in str(e)
        else:
            raise AssertionError("self-test data was accepted into a result")
        ok.append("self-test data is REFUSED by label, which is the only check "
                  "that can see it")

        # 8. An invariant violation is NOT downgraded to "skipped": load_all
        #    tolerates a file that cannot be OPENED (a checkpoint being
        #    replaced) and nothing else, so a foreign file stops the run instead
        #    of quietly leaving its signatures out of a number reported as
        #    though it included them.
        try:
            load_all([os.path.join(d, "part_3.npz")], expect_params=ps)
        except StatsError as e:
            assert not isinstance(e, UnreadableError)
        else:
            raise AssertionError("a foreign-parameter-set file was skipped "
                                 "instead of aborting the run")
        corrupt = os.path.join(d, "part_corrupt.npz")
        with open(corrupt, "wb") as fh:
            fh.write(b"not an npz at all")
        got, transient = load_all([corrupt])
        assert not got and len(transient) == 1, "a corrupt file should be transient"
        ok.append("an invariant violation ABORTS, while a file that cannot be "
                  "opened at all is the one tolerated (transient) failure")

        # 9. Aggregation keeps the original bands, so an overlap is still caught
        #    AFTER aggregation -- against the original band, not the aggregate.
        aggp = os.path.join(d, "agg.npz")
        save_aggregate(st, aggp)
        agg = load_part(aggp)
        assert agg.cnt == 2 * cnt and sorted(agg.bands_lo) == sorted([lo0, lo1])
        try:
            merge([agg, load_part(p1)], what="post-aggregation overlap test")
        except StatsError as e:
            assert "OVERLAP" in str(e).upper()
        else:
            raise AssertionError(
                "an aggregate was re-summed with one of its own constituents; "
                "provenance was lost in aggregation")
        ok.append("an aggregate keeps its constituent bands, so a re-added "
                  "constituent is still caught")

        # 10. A DECLARED-BANDLESS file is REFUSED by default and accepted only
        #     under the named flag.  THE INPUT THAT MAKES THIS RED is the file
        #     built two lines below: strip the default-path assertion and a
        #     campaign aggregate that cannot have invariant 3 checked would be
        #     summed in silently, which is the whole failure this guards.
        blp = os.path.join(d, "agg_bandless.npz")
        z = dict(np.load(aggp))
        del z["bands_lo"]
        del z["bands_hi"]
        z[BANDLESS_KEY] = np.int64(int(z["cnt"]))
        atomic_savez(blp, z)
        try:
            load_part(blp)
        except StatsError as e:
            assert BANDLESS_FLAG in str(e), str(e)
        else:
            raise AssertionError(
                "FATAL: a file declaring that it carries no message band was "
                "accepted without the flag; invariant 3 was skipped in silence")
        bl = load_part(blp, allow_bandless=True)
        assert bl.cnt == 2 * cnt and bl.cnt_unbanded == 2 * cnt
        assert bl.bands_lo == [] and bl.bands_hi == []
        ok.append("a file declaring bandless signatures is REFUSED by default "
                  "and accepted only under %s" % BANDLESS_FLAG)

        # 11. The declaration is ARITHMETIC, not an escape hatch.  A file whose
        #     bands ALREADY account for every signature cannot also claim five
        #     bandless ones, and the flag does not make that go through.  Red
        #     input: drop cnt_unbanded from the width identity in load_part.
        badbl = os.path.join(d, "agg_bandless_bad.npz")
        z2 = dict(np.load(aggp))          # bands intact and already closing
        z2[BANDLESS_KEY] = np.int64(5)    # ... so 5 more cannot also be there
        atomic_savez(badbl, z2)
        try:
            load_part(badbl, allow_bandless=True)
        except StatsError as e:
            assert "band widths sum to" in str(e), str(e)
        else:
            raise AssertionError("a bandless declaration that does not close "
                                 "the width identity was accepted")
        ok.append("a bandless declaration that does not close the "
                  "width-versus-count identity is still REFUSED")

        # 12. The declaration SURVIVES aggregation, so a downstream reader gets
        #     the same refusal rather than a clean-looking file.  Red input:
        #     drop the `if st.cnt_unbanded` write in save_aggregate.
        reagg = os.path.join(d, "agg_bandless_resaved.npz")
        save_aggregate(bl, reagg)
        try:
            load_part(reagg)
        except StatsError as e:
            assert BANDLESS_FLAG in str(e), str(e)
        else:
            raise AssertionError("re-saving a bandless aggregate laundered the "
                                 "declaration away")
        ok.append("re-saving a bandless aggregate carries the declaration "
                  "forward, so the refusal survives aggregation")
    finally:
        shutil.rmtree(d, ignore_errors=True)

    if verbose:
        print("stats selftest OK:")
        for i, line in enumerate(ok, 1):
            print("  %d. %s" % (i, line))
    return 0


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        raise SystemExit(selftest())
    sys.stderr.write("usage: stats.py selftest\n")
    raise SystemExit(1)
