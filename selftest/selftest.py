#!/usr/bin/env python3
"""The wiring proof behind `make selftest`.

Each check below corresponds to a property the pipeline's correctness rests on.
They are not hypothetical: every one of them has, at some point, failed quietly
in a way that produced plausible numbers rather than an error.
"""

import argparse
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ART, "analysis"))

import params  # noqa: E402

PASS, FAIL = [], []


def check(name):
    def deco(fn):
        def run(*a, **k):
            try:
                detail = fn(*a, **k)
            except Exception as exc:                      # noqa: BLE001
                FAIL.append((name, "%s: %s" % (type(exc).__name__, exc)))
                print("  FAIL  %-46s %s" % (name, exc))
                return False
            PASS.append((name, detail))
            print("  ok    %-46s %s" % (name, detail or ""))
            return True
        return run
    return deco


def sh(cmd, **kw):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if p.returncode != 0:
        raise RuntimeError("command failed (%d): %s\n%s"
                           % (p.returncode, " ".join(cmd),
                              p.stdout.decode("utf-8", "replace")[-800:]))
    return p.stdout


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    work = args.work
    mode = int(os.environ.get("HPA_MODE", "5"))
    ps = params.BY_MODE[mode]

    hoisted = os.path.join(work, "collector_hoisted")
    plain = os.path.join(work, "collector_plain")
    key = os.path.join(work, "selftest.key")

    print()
    print("parameter set : %s (mode %d, N=%d K=%d L=%d M=%d d=%d)"
          % (ps.name, ps.mode, ps.N, ps.K, ps.L, ps.M, ps.d))
    print("record        : %d bytes/signature" % ps.record_bytes)
    print()
    print("--- the collector ---")

    sh([hoisted, "keygen", key])

    # 1. The binary is the parameter set we think it is.  Building the wrong one
    #    is otherwise silent: a mis-parsed stream still yields plausible numbers.
    @check("record geometry matches the parameter set")
    def c_geom():
        out = os.path.join(work, "geom.bin")
        sh([hoisted, "run", "1", "0", key, out])
        got = os.path.getsize(out)
        if got != ps.record_bytes:
            raise AssertionError("record is %d bytes, expected %d"
                                 % (got, ps.record_bytes))
        return "%d bytes" % got
    c_geom()

    # 2. The one deviation from the reference signing loop -- hoisting the
    #    key-only expansions out of it -- must change no output byte.  This is
    #    what licenses the optimisation, and it also establishes what the hoist
    #    quietly assumes: that the signer's copy of A and the verifier's
    #    reconstruction of it from the public key were already equal.
    #    Run above 2^32 so the check exercises a wide message counter too.
    BAND = 1 << 32
    N_SIG = 400

    @check("hoisted == reference loop, byte for byte")
    def c_hoist():
        a = os.path.join(work, "hoist_a.bin")
        b = os.path.join(work, "hoist_b.bin")
        sh([hoisted, "run", str(N_SIG), str(BAND), key, a])
        sh([plain, "run", str(N_SIG), str(BAND), key, b])
        ha, hb = sha(a), sha(b)
        if ha != hb:
            raise AssertionError("streams differ (%s vs %s)" % (ha[:12], hb[:12]))
        return "%d signatures, sha256 %s" % (N_SIG, ha[:16])
    c_hoist()

    # 3. Message counters above 2^32 must be genuinely distinct.  A 32-bit
    #    counter silently caps the number of distinct messages at about 4.3e9
    #    and makes every worker re-sign the same range -- with no error, and
    #    with statistics that look fine but are biased.
    @check("counters above 2^32 are distinct")
    def c_wide():
        lo = os.path.join(work, "band_lo.bin")
        hi = os.path.join(work, "band_hi.bin")
        sh([hoisted, "run", "32", "0", key, lo])
        sh([hoisted, "run", "32", str(BAND), key, hi])
        if sha(lo) == sha(hi):
            raise AssertionError("band at 0 and band at 2^32 produced identical "
                                 "records -- the counter is being truncated")
        return "band 0 != band 2^32"
    c_wide()

    # 4. AVX2 and the portable implementation must agree byte for byte.  This
    #    is what makes statistics collected on machines of different vintage
    #    summable; if they disagreed, a mixed fleet would silently pool two
    #    different experiments.
    portable = os.path.join(work, "collector_portable")

    @check("AVX2 == portable implementation, byte for byte")
    def c_impl():
        if not os.path.isfile(portable):
            raise AssertionError("portable build unavailable on this host")
        a = os.path.join(work, "impl_avx2.bin")
        b = os.path.join(work, "impl_port.bin")
        sh([hoisted, "run", "120", str(BAND), key, a])
        sh([portable, "run", "120", str(BAND), key, b])
        if sha(a) != sha(b):
            raise AssertionError("AVX2 and portable streams differ")
        return "120 signatures agree"
    c_impl()

    print()
    print("--- aggregation invariants ---")

    import alloc, stats  # noqa: E402

    @check("disjoint band allocation")
    def c_alloc():
        alloc.selftest()
        return "bands never overlap and are never reissued"
    c_alloc()

    @check("statistics invariants (duplicate refused, disjoint doubles)")
    def c_stats():
        stats.selftest(verbose=False)
        return "all invariant violations abort"
    c_stats()

    print()
    print("--- the success criterion ---")

    import pk  # noqa: E402

    @check("pk_zero == 1 AND legal alphabet, forgery rejected")
    def c_pk():
        pk.selftest(verbose=False)
        return "both recovery paths; forged certificate blocked"
    c_pk()

    print()
    print("--- end-to-end statistics ---")

    @check("sufficient statistics are additive over a split band")
    def c_add():
        import accumulator, numpy as np  # noqa: E402
        whole = os.path.join(work, "whole.npz")
        half1 = os.path.join(work, "half1.npz")
        half2 = os.path.join(work, "half2.npz")
        n = 600
        accumulator.run_collector_to_npz(hoisted, key, n, BAND, whole, ps)
        accumulator.run_collector_to_npz(hoisted, key, n // 2, BAND, half1, ps)
        accumulator.run_collector_to_npz(hoisted, key, n // 2, BAND + n // 2,
                                         half2, ps)
        a = stats.load_part(whole)
        b = stats.merge([stats.load_part(half1), stats.load_part(half2)])
        if a.cnt != b.cnt:
            raise AssertionError("counts differ: %d vs %d" % (a.cnt, b.cnt))
        worst = 0.0
        for k in stats.SUM_KEYS:
            if k in a.arrays:
                x, y = np.asarray(a.arrays[k]), np.asarray(b.arrays[k])
            else:
                x, y = np.asarray(a.scalars[k]), np.asarray(b.scalars[k])
            den = max(float(np.max(np.abs(x))), 1e-300)
            worst = max(worst, float(np.max(np.abs(x - y))) / den)
        if worst > 1e-12:
            raise AssertionError("split-band sum differs by %.3e" % worst)
        return "%d = %d + %d signatures, max rel. diff %.1e" % (n, n // 2, n // 2, worst)
    c_add()

    print()
    print("======================================================================")
    print(" %d passed, %d failed" % (len(PASS), len(FAIL)))
    print("======================================================================")
    for name, why in FAIL:
        print("  FAILED: %s -- %s" % (name, why))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
