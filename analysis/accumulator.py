"""Streaming accumulator for the pilot-weighted centred regression.

Reads the collector's minimal binary records -- one per signature,

    z1 [L,N] | z2 [K,N] | c [N] | branch bit,   (L+K+1)*N + 1 int32

-- and maintains the additive sufficient statistics of the estimator described
in `estimate.py`.  Per signature it forms

    a_t       = <z1_t[0], c_t>                 the KEYLESS PILOT weight
    W_t[j,k]  = zhat_t[j,k] * conj(chat_t[k])  over nch = L + K channels
    kappa_t   = |chat_t[k]|^2

and accumulates only the sums the estimator needs:

    S_aW, S_W          (nch, N) complex   numerator, centred at merge time
    S_a2k, S_ak, S_k   (N,)     real      denominator, likewise
    S_a, S_a2          scalars            pilot mean and variance
    S_asig, S_sig      scalars            pilot/branch covariance diagnostic

CENTRING HAPPENS AT MERGE TIME, NOT HERE.  The regression is centred -- it uses
(a_t - abar) -- but abar is a property of the WHOLE run, not of any one worker's
share of it.  Accumulating the uncentred moments and centring once, in
`estimate.candidate`, is what makes the statistics additive across arbitrary
splits of the stream: every worker's contribution is the same regardless of how
the run was partitioned, and the split cannot be recovered from the result.  An
accumulator that centred locally would produce pieces that are individually
sensible and jointly wrong.

Memory is O(nch*N) plus one processing block; the stream length is unbounded.

WHAT TRAVELS WITH THE NUMBERS
-----------------------------
Provenance is written into the file, so "no signature is counted twice" is
machine-checked all the way to the final merge rather than argued in prose:

  pkhash   sha256 of the target public key.  Summing statistics from two keys
           destroys the estimate silently; `stats.py` aborts if these disagree.
  off_lo   first message number consumed.
  off_hi   off_lo + cnt.  The collector emits exactly one record per message
           number (rejection sampling is retried internally), so a run owns
           exactly the half-open band [off_lo, off_hi).
  the allocation coordinates, re-derived here through `alloc.py` and
           cross-checked against the offset that was handed in, so a launcher
           bug dies here instead of quietly polluting the global sum.

BLOCK SIZE, AND WHY THE ARITHMETIC IS IN A FUNCTION
---------------------------------------------------
A block of `blk` records transiently holds roughly 0.2 MB * blk at the largest
parameter set: the raw int32 block, the unpacked float64 responses, the complex
per-signature product, and the transform's own temporaries, which dominate.
Measured whole-pipeline peak resident size at blk = 400 is about 145 MB, and
about 258 MB at blk = 1000, so on a many-pipeline machine this is the first
thing to lower.

The per-block arithmetic lives inside `fold()` rather than inline in the loop
for a reason that is not stylistic: as loop locals, the ten large temporaries
stayed alive until the NEXT block rebound their names, keeping two generations
resident at once.  Inside a function they are released on return, which measured
about 34 MB per pipeline.  Anything added to fold() has to stay inside fold().
Recycling those blocks is also worth telling the allocator about: raising the
allocator's trim and mmap thresholds measured about 5% of pipeline throughput,
which is otherwise spent returning the same buffer to the kernel every block.

READING AND COMPUTING AT THE SAME TIME (--qdepth)
-------------------------------------------------
The collector and this process are joined by a 64 kB pipe, which holds only a
handful of records.  If the single thread here is also the one doing the
arithmetic, nobody is draining the pipe while a block is folded in: the
collector fills the buffer, blocks, and the two processes take turns instead of
overlapping.  So a reader thread does nothing but drain the pipe into a bounded
queue, and the main thread keeps doing exactly the numpy it did before.
--qdepth is the queue length in blocks; --qdepth 0 restores the single-threaded
path, and both produce npz files that are equal field by field and bit for bit.
The default depth is 1 because one block of slack is already enough -- the
collector needs an order of magnitude longer to produce a block than this takes
to fold one in -- while every extra unit is another 0.25 MB * blk resident.

Checkpoints are atomic, so a reader may pull the npz at any moment without ever
seeing a partial file.
"""

import argparse
import hashlib
import os
import queue
import signal
import subprocess
import sys
import threading
import time

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

try:
    from . import alloc, ntt as ntt_mod, params as params_mod, stats as stats_mod
except ImportError:                      # executed as a script, not imported
    import alloc
    import ntt as ntt_mod
    import params as params_mod
    import stats as stats_mod

# How long the main loop waits for the next block before re-checking the stop
# flag.  Only matters if the collector goes quiet without closing the pipe.
POLL_SEC = 0.2
# How long to wait, after asking the reader to stop, for it to hand over the read
# it is already inside.  In a real teardown the collector is signalled too, the
# pipe closes, and the outstanding read returns at once; this deadline only
# bites if the collector is somehow alive but stalled.
HANDOVER_SEC = 2.0

DEFAULT_BLK = int(os.environ.get("HPA_BLK", "400"))
DEFAULT_QDEPTH = int(os.environ.get("HPA_QDEPTH", "1"))
DEFAULT_CKPT = 250_000


class _SyncSource(object):
    """The single-threaded path (--qdepth 0): the computing thread also reads."""

    def __init__(self, fin, chunk_bytes):
        self.fin = fin
        self.chunk_bytes = chunk_bytes
        self.err = None

    def get(self, timeout):
        return self.fin.read(self.chunk_bytes)

    def exhausted(self):
        return False

    def stop(self):
        pass

    def drain(self, deadline_sec):
        return ()


class _ThreadSource(object):
    """A reader thread draining the pipe into a bounded queue.

    The queue is bounded because memory, not processor time, is the binding
    constraint on a machine running many pipelines.
    """

    def __init__(self, fin, chunk_bytes, depth):
        self.fin = fin
        self.chunk_bytes = chunk_bytes
        self.q = queue.Queue(maxsize=max(1, depth))
        self.err = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run)
        self._th.daemon = True
        self._th.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                data = self.fin.read(self.chunk_bytes)
                # Hand over what came back even while stopping: those bytes have
                # already left the kernel's buffer, so dropping them is exactly
                # the silent per-teardown loss this design exists to prevent.
                while True:
                    try:
                        self.q.put(data, timeout=0.1)
                        break
                    except queue.Full:
                        if self._stop.is_set():
                            return
                if not data:
                    return                       # end of stream
        except Exception as exc:
            self.err = exc
        finally:
            try:
                self.q.put_nowait(b"")           # unblock a waiting main thread
            except queue.Full:
                pass

    def get(self, timeout):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def exhausted(self):
        return not self._th.is_alive() and self.q.empty()

    def stop(self):
        self._stop.set()

    def drain(self, deadline_sec):
        """Yield blocks the reader already pulled out of the pipe.

        Bounded twice over: the reader exits after at most one more hand-over
        once stop() is set, and this gives up after deadline_sec regardless.
        """
        end = time.time() + deadline_sec
        while True:
            try:
                data = self.q.get(timeout=0.05)
            except queue.Empty:
                if not self._th.is_alive() or time.time() >= end:
                    return
                continue
            if not data:
                return
            yield data


class Accumulator(object):
    """The additive sufficient statistics of one message band."""

    def __init__(self, ps, pkhash, off_lo, label="worker", coords=None):
        self.ps = ps = params_mod.resolve(ps)
        self.pkhash = pkhash
        self.off_lo = int(off_lo)
        self.label = label
        self.coords = coords                     # (group, worker, slot) or None
        self.cnt = 0
        self.buf = b""
        self.psi = ntt_mod.psi(ps.N)

        self.S_aW = np.zeros((ps.nch, ps.N), dtype=np.complex128)
        self.S_W = np.zeros((ps.nch, ps.N), dtype=np.complex128)
        self.S_a2k = np.zeros(ps.N)
        self.S_ak = np.zeros(ps.N)
        self.S_k = np.zeros(ps.N)
        self.S_a = 0.0
        self.S_a2 = 0.0
        self.S_asig = 0.0
        self.S_sig = 0.0

        self._z1sl = slice(0, ps.L * ps.N)
        self._z2sl = slice(ps.L * ps.N, (ps.L + ps.K) * ps.N)
        self._csl = slice((ps.L + ps.K) * ps.N, (ps.L + ps.K + 1) * ps.N)

    def fold(self, data):
        """Fold one raw chunk in.  Returns records consumed, or -1 on overrun."""
        ps = self.ps
        rec_i32, rec_bytes = ps.record_int32, ps.record_bytes
        self.buf = data if not self.buf else self.buf + data
        nrec = len(self.buf) // rec_bytes
        if nrec == 0:
            return 0
        take = nrec * rec_bytes
        arr = np.frombuffer(self.buf[:take], dtype=np.int32).reshape(nrec, rec_i32)
        self.buf = self.buf[take:]

        # A run owns exactly [off_lo, off_lo + SLOT_WIDTH).  This can only trip
        # if a launcher was told to sign past the slot width, in which case the
        # band recorded here would understate what was actually signed and two
        # bands would silently overlap.  Refuse rather than record a false band.
        if self.coords is not None and self.cnt + nrec > alloc.SLOT_WIDTH:
            sys.stderr.write(
                "[acc] FATAL slot overrun: %d records would exceed the slot "
                "width %d. Bands would overlap; stopping.\n"
                % (self.cnt + nrec, alloc.SLOT_WIDTH))
            return -1

        z1 = arr[:, self._z1sl].reshape(nrec, ps.L, ps.N).astype(np.float64)
        z2 = arr[:, self._z2sl].reshape(nrec, ps.K, ps.N).astype(np.float64)
        cf = arr[:, self._csl].astype(np.float64)
        bdiag = arr[:, rec_i32 - 1]

        chat = ntt_mod.fwd(cf, self.psi)
        kappa = np.real(chat * np.conj(chat))
        allz = np.concatenate([z1, z2], axis=1)
        W = ntt_mod.fwd(allz, self.psi) * np.conj(chat[:, None, :])
        # The pilot: channel 0 of the response carries no secret, so <z1[0], c>
        # is an attacker-computable weight.  Its correlation with the rest of the
        # response is the entire lever.
        a = np.sum(z1[:, 0, :] * cf, axis=1)
        # The branch bit de-symmetrises the accepted distribution; kept only as a
        # diagnostic covariance here, never used to select samples.
        sigma = np.where((bdiag.astype(np.int64) & 1) == 0, 1.0, -1.0)
        a2 = a * a

        self.S_aW += np.einsum("t,tjk->jk", a, W, optimize=True)
        self.S_W += W.sum(0)
        self.S_a2k += np.einsum("t,tk->k", a2, kappa, optimize=True)
        self.S_ak += np.einsum("t,tk->k", a, kappa, optimize=True)
        self.S_k += kappa.sum(0)
        self.S_a += a.sum()
        self.S_a2 += a2.sum()
        self.S_asig += float(np.sum(a * sigma))
        self.S_sig += float(sigma.sum())
        self.cnt += nrec
        return nrec

    def payload(self):
        ps = self.ps
        d = dict(S_aW=self.S_aW, S_W=self.S_W, S_a2k=self.S_a2k, S_ak=self.S_ak,
                 S_k=self.S_k, S_a=self.S_a, S_a2=self.S_a2,
                 S_asig=self.S_asig, S_sig=self.S_sig,
                 cnt=self.cnt, N=ps.N, K=ps.K, L=ps.L, M=ps.M, mode=ps.mode,
                 fmt=stats_mod.PART_FMT, pkhash=self.pkhash, label=self.label,
                 off_lo=np.uint64(self.off_lo),
                 # The addition is done in PYTHON ints and cast only afterwards.
                 # Offsets here exceed 2^53 and numpy promotes uint64 + int to
                 # float64, which would round the band edge.  Do not "simplify".
                 off_hi=np.uint64(self.off_lo + self.cnt))
        if self.coords is not None:
            g, w, s = self.coords
            d.update(group=g, worker=w, slot=s)
        return d

    def save(self, path):
        stats_mod.atomic_savez(path, self.payload())


def _install_stop_handlers(state, name):
    """Termination signals mean "stop cleanly", however many times they arrive.

    COUNTING SIGNALS IS THE WRONG TEST, AND IT COSTS DATA.  An earlier design
    treated the SECOND termination signal as "give up now" and exited without
    flushing.  A supervisor never sends two itself -- but a batch system tearing
    a job down broadcasts a termination signal to EVERY process in the job, and
    the supervisor's own group signal then arrives milliseconds later as number
    two.  That is not an edge case: it is every cancellation, every preemption,
    and every ordinary job end on a system whose only stop path is the broadcast.
    Measured, it discarded tens of thousands of records per pipeline.

    So repeated stop signals are idempotent.  The explicit give-up path is a
    DIFFERENT signal (SIGQUIT), which only a human or a supervisor's final
    escalation sends -- and nothing is lost by that, since a genuinely wedged
    process is still ended by SIGKILL, which discards exactly as much.

    The stop is also DEFERRED to a block boundary rather than flushed inside the
    handler: a block updates the statistics and only then the count, so flushing
    between those two writes would publish statistics that include records the
    recorded band does not cover.  Deferring costs at most one block.
    """
    def _on_signal(signum, _frame):
        if state[0] == 0:
            sys.stderr.write("[acc %s] signal %d: finishing the current block, "
                             "then flushing\n" % (name, signum))
            sys.stderr.flush()
        state[0] += 1

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):            # not the main thread
            pass
    try:
        signal.signal(signal.SIGQUIT, lambda *_a: os._exit(0))
    except (ValueError, OSError):
        pass


def run_stream(fin, acc, out_path, blk=DEFAULT_BLK, qdepth=DEFAULT_QDEPTH,
               ckpt=DEFAULT_CKPT, handle_signals=True, progress=False):
    """Consume a record stream into `acc`, checkpointing to `out_path`.

    Returns 0 on a clean end of stream, 1 on a read error (after flushing what
    was accumulated), 2 on a band overrun.
    """
    name = os.path.basename(out_path)
    stop = [0]
    if handle_signals:
        _install_stop_handlers(stop, name)

    chunk_bytes = max(1, blk) * acc.ps.record_bytes
    src = _ThreadSource(fin, chunk_bytes, qdepth) if qdepth > 0 \
        else _SyncSource(fin, chunk_bytes)

    acc.save(out_path)                # publish the band before any data arrives
    last_ckpt = 0
    t0 = time.time()
    while not stop[0]:
        data = src.get(POLL_SEC)
        if data is None:                         # nothing yet; re-check the flag
            if src.exhausted():
                break
            continue
        if not data:
            break
        if acc.fold(data) < 0:
            acc.save(out_path)
            return 2
        if stop[0]:
            break
        if acc.cnt - last_ckpt >= ckpt:
            acc.save(out_path)
            last_ckpt = acc.cnt
            if progress:
                sys.stderr.write("[acc %s] cnt=%d %.0f/s\n"
                                 % (name, acc.cnt,
                                    acc.cnt / (time.time() - t0 + 1e-9)))
                sys.stderr.flush()

    # Take the reader's outstanding work with us: those bytes have already left
    # the kernel's buffer, so nothing else will ever see them again.
    src.stop()
    for data in src.drain(HANDOVER_SEC):
        if acc.fold(data) < 0:
            acc.save(out_path)
            return 2

    acc.save(out_path)
    if progress:
        sys.stderr.write("[acc %s] FINAL cnt=%d band=[%d,%d) in %.0fs\n"
                         % (name, acc.cnt, acc.off_lo, acc.off_lo + acc.cnt,
                            time.time() - t0))
        sys.stderr.flush()
    if src.err is not None:
        # Reported AFTER flushing: a read error must not also cost the
        # statistics accumulated before it.  The band written above is short but
        # honest, which is what the aggregation step needs.
        sys.stderr.write("[acc] input error after %d records: %r\n"
                         % (acc.cnt, src.err))
        return 1
    return 0


# ---------------------------------------------------------------------------
# library entry point: run a collector and accumulate its stream in one call
# ---------------------------------------------------------------------------

def public_key_of(key_path, ps=None):
    """Read the public key for a collector key file.

    Accepts either the key container `<key>.meta` (header, public key, then the
    ground-truth secret) or the raw key file, which begins with the public key.
    """
    meta = key_path + ".meta"
    if os.path.exists(meta):
        try:
            from . import pk as pk_mod
        except ImportError:
            import pk as pk_mod
        mps, pkb, _s1, _s2 = pk_mod.read_meta(meta)
        if ps is not None and mps is not params_mod.resolve(ps):
            raise ValueError("%s holds a %s key, not %s"
                             % (meta, mps.name, params_mod.resolve(ps).name))
        return mps, pkb
    if ps is None:
        raise ValueError("no %s and no parameter set given, so the public key "
                         "length is unknown" % meta)
    ps = params_mod.resolve(ps)
    with open(key_path, "rb") as fh:
        pkb = fh.read(ps.pk_bytes)
    if len(pkb) != ps.pk_bytes:
        raise ValueError("%s is shorter than a %s public key" % (key_path, ps.name))
    return ps, pkb


def run_collector_to_npz(collector_path, key_path, nsigs, offset, out_npz,
                         ps=None, label="local", blk=DEFAULT_BLK,
                         qdepth=DEFAULT_QDEPTH, coords=None):
    """Sign `nsigs` messages from `offset`, accumulate the stream, write the npz.

    This is the production pipeline in one call: the collector's records go
    through a pipe exactly as they do in a distributed run, so anything that
    depends on the streaming path is exercised rather than bypassed.  The output
    carries the public-key hash and the half-open band [offset, offset+nsigs),
    so `stats.load_part` accepts it and the aggregation invariants apply.

    `label` is free-form provenance.  Note that `stats.SELFTEST_LABEL` is
    refused on load by design, so do not pass it for statistics that are meant
    to be summed.

    Returns the finished `Accumulator`.
    """
    ps, pkb = public_key_of(key_path, ps)
    try:
        from . import pk as pk_mod
    except ImportError:
        import pk as pk_mod
    acc = Accumulator(ps, pk_mod.pkhash_of(pkb), offset, label=label, coords=coords)
    proc = subprocess.Popen(
        [collector_path, "run", str(int(nsigs)), str(int(offset)), key_path, "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        rc = run_stream(proc.stdout, acc, out_npz, blk=blk, qdepth=qdepth,
                        handle_signals=False)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.wait()
    if rc != 0:
        raise RuntimeError("accumulation failed (code %d) for band [%d,%d)"
                           % (rc, offset, offset + int(nsigs)))
    if proc.returncode != 0:
        raise RuntimeError("collector exited %d" % proc.returncode)
    if acc.cnt != int(nsigs):
        raise RuntimeError("collector produced %d records, expected %d"
                           % (acc.cnt, int(nsigs)))
    return acc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Streaming pilot-weighted accumulator: reads collector "
                    "records on stdin, writes sufficient statistics.")
    p.add_argument("--out", required=True, help="output .npz (atomically replaced)")
    p.add_argument("--in", dest="infile", default="-", help="record stream, '-' = stdin")
    p.add_argument("--mode", required=True, help="parameter set: 2, 3 or 5")
    p.add_argument("--pkhash", default=None,
                   help="sha256 of the target public key; or use --key")
    p.add_argument("--key", default=None,
                   help="collector key file, to take the public-key hash from")
    p.add_argument("--group", type=int, default=None)
    p.add_argument("--worker", type=int, default=None)
    p.add_argument("--slot", type=int, default=None)
    p.add_argument("--off-lo", type=int, default=None,
                   help="first message number; must equal the allocation for "
                        "(group, worker, slot) when those are given")
    p.add_argument("--label", default="worker", help="free-form provenance label")
    p.add_argument("--ckpt", type=int, default=DEFAULT_CKPT,
                   help="flush the npz every this many records")
    p.add_argument("--blk", type=int, default=DEFAULT_BLK,
                   help="records per processing block (env HPA_BLK). Measured "
                        "whole-pipeline peak resident size is about 145 MB at "
                        "400 and 258 MB at 1000; lower it on small machines.")
    p.add_argument("--qdepth", type=int, default=DEFAULT_QDEPTH,
                   help="blocks the reader thread may run ahead (env HPA_QDEPTH); "
                        "0 takes the single-threaded read path, with identical "
                        "statistics. Each unit costs 0.25 MB * blk resident.")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ps = params_mod.resolve(args.mode)

    coords = None
    if args.group is not None or args.worker is not None or args.slot is not None:
        if None in (args.group, args.worker, args.slot):
            sys.stderr.write("[acc] FATAL give all three of --group/--worker/--slot, "
                             "or none of them\n")
            return 2
        coords = (args.group, args.worker, args.slot)
        expect = alloc.offset(*coords)
        if args.off_lo is None:
            args.off_lo = expect
        elif expect != args.off_lo:
            # A launcher that miscomputes a band dies here rather than quietly
            # polluting the global sum with a band that overlaps someone else's.
            sys.stderr.write(
                "[acc] FATAL band mismatch: --off-lo %d but the allocation for "
                "(group=%d, worker=%d, slot=%d) is %d\n"
                % (args.off_lo, coords[0], coords[1], coords[2], expect))
            return 2
    if args.off_lo is None:
        sys.stderr.write("[acc] FATAL no band: give --off-lo, or the allocation "
                         "coordinates to derive it from\n")
        return 2

    pkhash = args.pkhash
    if pkhash is None:
        if args.key is None:
            sys.stderr.write("[acc] FATAL give --pkhash or --key: statistics with "
                             "no key hash cannot be verified at merge time\n")
            return 2
        try:
            from . import pk as pk_mod
        except ImportError:
            import pk as pk_mod
        _ps, pkb = public_key_of(args.key, ps)
        pkhash = pk_mod.pkhash_of(pkb)

    fin = sys.stdin.buffer if args.infile == "-" else open(args.infile, "rb")
    acc = Accumulator(ps, pkhash, args.off_lo, label=args.label, coords=coords)
    return run_stream(fin, acc, args.out, blk=args.blk, qdepth=args.qdepth,
                      ckpt=args.ckpt, progress=not args.quiet)


def _exit(code):
    """Leave via os._exit rather than through interpreter finalisation.

    The reader thread may still be parked inside read() on a collector that has
    not closed the pipe -- HANDOVER_SEC is a deadline, not a guarantee.  CPython
    shutdown then tries to take that reader's lock, cannot, and turns a clean
    exit into a fatal error and a core dump.  The npz is already written and
    replaced by this point so nothing would be LOST, but a supervisor would see
    every teardown die of a signal, which is exactly the noise that hides a real
    fault.  The only thing skipped is the stream flush, so do that by hand.
    """
    try:
        sys.stderr.flush()
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(code)


if __name__ == "__main__":
    try:
        _exit(main())
    except SystemExit as _e:                     # argparse --help and friends
        _exit(_e.code if isinstance(_e.code, int) else 0)
    except BaseException:
        import traceback
        traceback.print_exc()
        _exit(1)
