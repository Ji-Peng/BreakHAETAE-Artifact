"""Global merge and endgame driver: the top of the analysis half.

Sums every input's sufficient statistics, re-verifies the aggregation
invariants, runs the estimator, appends one line to the convergence curve, and
attempts the public-key syndrome endgame.

    merge.py --pk KEY [--truth KEY.meta] [--curve curve.log]
             [--save-global merged.npz] [--endgame auto|force|skip]
             INPUT [INPUT ...]

INPUT may be a file, a glob, or a directory of *.npz; group aggregates and raw
part files may be mixed freely.  Feeding both forms of the same data is detected
as a band collision and refused, which is the point.

INVARIANTS, RE-CHECKED HERE
---------------------------
Every input carries the hash of the public key in --pk; every input is the same
parameter set; every ORIGINAL band is globally pairwise disjoint; and the band
widths sum exactly to the count.  Any violation aborts with a non-zero exit and
NO curve line is written, so a polluted number never reaches the log.

The single exception is --allow-legacy-bands, for the one shipped input written
before the file format carried a message band at all.  It is opt-in, it is named
on the command line, and it prints on stderr at every load and every merge that
invariant 3 was not checked for those signatures.  See stats.py.

THE RECOVERY DECISION IS PUBLIC; GROUND TRUTH IS SEGREGATED
-----------------------------------------------------------
Only the PUBLIC KEY is needed to run this, and --pk is the only required key
input.  --truth is optional, is used exclusively to print the correlation and
the true error count for the convergence plot, and gates nothing: the ladder,
the calibrations, the gate and the success criterion are all evaluated without
it.  Every ground-truth readout is printed on its own line, marked MONITORING.
This is not decoration.  An attacker has none of those quantities, so any
decision that consulted them would make the demonstration circular.

There is a third line, marked DIAGNOSTIC, and it is not a shade of either.  It
carries the readouts formed against the signer's BRANCH BIT -- the accepted
mode's sign, which the signer never transmits.  Those need no secret key, so
they are not monitoring; but an adversary cannot form them either, so they are
not public.  They are on their own line for exactly that reason: printing the
pilot's branch-bit covariance under a heading that says "attacker-computable"
would misstate the one claim this pipeline exists to support.

WHY THE GATE IS STRUCTURAL AND NOT TUNED
----------------------------------------
The endgame is not free, so it is skipped while it cannot possibly work.  The
temptation is to gate on the ambiguity statistic with a hand-picked threshold,
and that is a mistake in both directions.  A hand-tuned threshold has no
principled value: a higher ambiguity means "enumerate a larger support", not
"unsolvable", and the support ladder already compensates.  Observed, a threshold
of that kind kept reporting "skip; collecting" while the key was in fact already
solvable, and recovery happened only when the endgame was forced by hand.
Ambiguity is also the wrong statistic on its own terms: at low correlation the
estimate is mostly noise and many coefficients round CONFIDENTLY to a wrong
value, so it understates the error count badly (measured: ambiguity 792 while
1638 coefficients were wrong).

So the gate here is the STRUCTURAL limit.  The syndrome system has K*N
equations, so a support of more than K*N-1 columns cannot pin the errors down no
matter how much more is collected.  The endgame is attempted on every pass whose
PUBLIC error forecast is below that, and the ladder does the rest.  In the other
direction the gate is deliberately generous -- it starts attempting long before
success is likely -- and --endgame force overrides it entirely.
"""

import argparse
import datetime
import json
import os
import re
import sys
import time

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

try:
    from . import estimate as est, params as params_mod, pk as pk_mod, stats as stats_mod
except ImportError:                      # executed as a script, not imported
    import estimate as est
    import params as params_mod
    import pk as pk_mod
    import stats as stats_mod

# Rungs are climbed in order, and every calibration is tried at each rung before
# moving up: a solution reachable with a small support is found quickly whichever
# calibration happens to be the right one, instead of spending a full expensive
# sweep on the wrong calibration first.
LADDER_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90,
                    0.98)


def support_ladder(ps):
    """Support sizes to try, ending one rung below the structural ceiling K*N."""
    top = ps.neq - 1
    rungs = sorted(set(max(1, int(round(f * ps.neq))) for f in LADDER_FRACTIONS))
    return [r for r in rungs if r < top] + [top]


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_public_key(path):
    """(params, pk bytes) from a key container, or from a raw public key file.

    A container is identified by its 20-byte header; anything else is taken to be
    a raw packed public key and identified by its length, which is distinct for
    all three levels.  Either way ONLY the public half is read here -- a
    container's secret half is loaded, separately and explicitly, by --truth.
    """
    with open(path, "rb") as fh:
        blob = fh.read()
    if len(blob) >= 20:
        try:
            N, K, L, M, pkb = (int(x) for x in np.frombuffer(blob[:20], dtype=np.uint32))
            ps = params_mod.by_dims(N, K, L, M)
            if pkb == ps.pk_bytes and len(blob) >= 20 + pkb:
                return ps, blob[20:20 + pkb]
        except (params_mod.ParamError, ValueError):
            pass
    ps = params_mod.by_pk_bytes(len(blob))
    return ps, blob


def _is_npz(path):
    """True if this file is a zip, i.e. something np.load can open as an npz.

    Decided from the FILE'S OWN BYTES rather than from its extension: a key
    container named .npz would otherwise be handed to the wrong reader, and both
    readers fail in ways that read like a corrupt secret rather than like a
    misidentified format.
    """
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"PK\x03\x04"
    except OSError:
        return False


def parse_curve(path):
    """Recover (cnt, rho) pairs from an existing curve log, for the T0 fit.

    Only lines carrying a monitoring correlation contribute: without rho there is
    no saturation law to fit, which is itself the honest answer when a run has
    been driven from the public key alone.
    """
    cnts, rhos = [], []
    if not path or not os.path.exists(path):
        return cnts, rhos
    with open(path) as fh:
        for line in fh:
            mc = re.search(r"\bcnt=(\d+)", line)
            mr = re.search(r"\brho=([0-9.]+)", line)
            if mc and mr:
                try:
                    cnts.append(float(mc.group(1)))
                    rhos.append(float(mr.group(1)))
                except ValueError:
                    pass
    return cnts, rhos


def run_endgame(ps, pk_bytes, co, cals, budget_sec=900, verbose=True):
    """Try the public-key syndrome endgame.  Uses ONLY the public key.

    Returns (s1, s2, support_size, label) or None.  Every returned candidate has
    already passed the full success criterion inside `pk.solve_syndrome`, which
    is the single point of truth for it.
    """
    checker = pk_mod.make_checker(ps, pk_bytes)
    t0 = time.time()

    # One variant per (calibration, gain sign).  The sign is not identifiable
    # from the marginals -- both alphabets are symmetric -- so it can only be
    # resolved against the public key.  Positive first: the gain sign is a
    # property of the scheme rather than of the key.
    variants = []
    for tag, sc in cals:
        for sgn, mark in ((1.0, "+"), (-1.0, "-")):
            s1r, s2r, c1, c2 = est.round_candidate(ps, co, sgn * sc)
            variants.append((tag + mark, s1r, s2r, est.support_order(ps, c1, c2)))

    # Cheapest check first: the plain rounding may already be right.
    for label, s1r, s2r, _items in variants:
        if pk_mod.is_certificate(checker, ps, s1r, s2r):
            return s1r, s2r, 0, label
    if verbose:
        print("[endgame] plain rounding does not certify; climbing the ladder "
              "to %d columns" % (ps.neq - 1))
        sys.stdout.flush()

    for ks in support_ladder(ps):
        best = 0.0
        tried = []
        for label, s1r, s2r, items in variants:
            if time.time() - t0 > budget_sec:
                if verbose:
                    print("[endgame] budget %ds spent at support=%d; resuming "
                          "next pass" % (budget_sec, ks))
                    sys.stdout.flush()
                return None
            support = [(ch, j, p) for (_c, ch, j, p) in items[:ks]]
            s1c, s2c, z = pk_mod.solve_syndrome(checker, ps, s1r, s2r, support)
            tried.append("%s=%s" % (label, "-" if z is None else "%.3f" % z))
            if z is not None:
                best = max(best, z)
                if z == 1.0:
                    return s1c, s2c, ks, label
        if verbose:
            # One line per rung rather than one per (rung, variant): a full sweep
            # is many variants times many rungs, and near-identical lines bury
            # the one that matters.
            print("[endgame] support=%4d best_pk_zero=%.3f  [%s]"
                  % (ks, best, " ".join(tried)))
            sys.stdout.flush()
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description="Global merge and endgame driver")
    p.add_argument("inputs", nargs="+", help="files, globs or directories of *.npz")
    p.add_argument("--pk", required=True,
                   help="the target public key: a key container or a raw packed "
                        "public key. This is the ONLY key input the attack needs.")
    p.add_argument("--truth", default=None,
                   help="ground truth: a key container holding the secret, or "
                        "an .npz carrying s1_true and s2_true. MONITORING ONLY: "
                        "used for the correlation and the true error count, and "
                        "never consulted by the endgame or the success criterion.")
    p.add_argument("--allow-legacy-bands", action="store_true",
                   help="accept an input that DECLARES it carries no message "
                        "band, so invariant 3 (disjoint bands) cannot be "
                        "checked for those signatures. Refused without this; "
                        "with it, every load and every merge says so on stderr.")
    p.add_argument("--curve", default=None,
                   help="append one line per run; existing points are used for "
                        "the nonlinear least-squares fit of T0")
    p.add_argument("--save-global", default=None, help="write the merged aggregate")
    p.add_argument("--save-manifest", default=None, help="write a JSON band manifest")
    p.add_argument("--json", default=None, help="write the readouts as JSON")
    p.add_argument("--endgame", choices=("auto", "force", "skip"), default="auto")
    p.add_argument("--gate", type=int, default=None,
                   help="auto mode: attempt while the public error forecast is "
                        "below this. Defaults to the STRUCTURAL limit K*N-1, "
                        "which is not a tuned threshold.")
    p.add_argument("--endgame-budget", type=int, default=900,
                   help="seconds; a sweep that overruns resumes next pass")
    p.add_argument("--recovered", default=None, help="write the certificate here")
    args = p.parse_args(argv)

    ps, pk_bytes = load_public_key(args.pk)
    pkhash = pk_mod.pkhash_of(pk_bytes)

    try:
        # An input that violates an invariant propagates out of here and stops
        # the run. Only a file that cannot be OPENED -- a checkpoint caught mid
        # replacement -- is tolerated, and it is reported in the curve line.
        parts, transient = stats_mod.load_all(
            args.inputs, expect_params=ps, expect_pkhash=pkhash,
            allow_bandless=args.allow_legacy_bands)
    except stats_mod.StatsError as e:
        sys.stderr.write("[merge] FATAL %s\n" % e)
        return 4
    if not parts:
        sys.stderr.write("[merge] FATAL no inputs could be read%s\n"
                         % ("; first: %s" % transient[:3] if transient else ""))
        return 3
    try:
        st = stats_mod.merge(parts, what="global")
    except stats_mod.StatsError as e:
        sys.stderr.write("[merge] FATAL %s\n" % e)
        return 4

    s1_true = s2_true = None
    if args.truth:
        # Two shapes of ground truth, and the key check is made in BOTH.  A
        # container carries its own public key, so the hash is recomputed from
        # it; a bare .npz carries the hash as a recorded field, and a file that
        # records none is refused rather than assumed to match -- "no evidence
        # it is the wrong key" is not "evidence it is the right one".
        if _is_npz(args.truth):
            try:
                s1_true, s2_true, thash = pk_mod.read_truth_npz(args.truth)
            except (OSError, ValueError, KeyError) as e:
                sys.stderr.write("[merge] FATAL --truth could not be read: %s\n" % e)
                return 4
            if not thash:
                sys.stderr.write(
                    "[merge] FATAL --truth records no public-key hash, so it "
                    "cannot be shown to belong to --pk; refusing to score "
                    "against a key that has not been identified\n")
                return 4
            if thash != pkhash:
                sys.stderr.write("[merge] FATAL --truth is a different key from "
                                 "--pk; refusing to score against the wrong key\n")
                return 4
            if s1_true.shape != (ps.M, ps.N) or s2_true.shape != (ps.K, ps.N):
                sys.stderr.write(
                    "[merge] FATAL --truth has shapes %s / %s, but %s needs "
                    "%s / %s\n" % (s1_true.shape, s2_true.shape, ps.name,
                                   (ps.M, ps.N), (ps.K, ps.N)))
                return 4
        else:
            # Same courtesy as the .npz branch above.  A file that is neither a
            # container nor an npz used to come back as a ParamError traceback
            # out of by_dims, which reads like a corrupt secret key rather than
            # like a misidentified file.
            try:
                tps, tpk, s1_true, s2_true = pk_mod.read_meta(args.truth)
            except (OSError, ValueError) as e:   # ParamError is a ValueError
                sys.stderr.write(
                    "[merge] FATAL --truth %s is neither a key container nor "
                    "an .npz carrying s1_true/s2_true: %s\n" % (args.truth, e))
                return 4
            if tps is not ps or pk_mod.pkhash_of(tpk) != pkhash:
                sys.stderr.write("[merge] FATAL --truth is a different key from "
                                 "--pk; refusing to score against the wrong key\n")
                return 4

    ev = est.evaluate(st, s1_true, s2_true)
    pub, mon = ev["public"], ev["monitoring"]
    now = utcnow()

    # T0: a curve fit when there is a curve, an endpoint inversion otherwise, and
    # the method is always reported, because the two are different calibres of
    # evidence and quoting one for the other misstates how settled the forecast
    # is. Both need the correlation, so both are MONITORING quantities.
    T0 = float("nan")
    t0_method = "unavailable (no ground truth, so no correlation to invert)"
    t0_rms = float("nan")
    if mon:
        cnts, rhos = parse_curve(args.curve)
        cnts.append(float(st.cnt))
        rhos.append(float(mon["rho"]))
        if len(cnts) > 1:
            T0, t0_method, t0_rms, _n = est.t0_fit(cnts, rhos)
        else:
            T0, t0_method = est.t0_endpoint(st.cnt, mon["rho"])

    groups = " ".join("%s:%d" % (k, v[0]) for k, v in sorted(st.by_label.items()))
    # The curve log keeps all three calibres on one line, each behind its own
    # tag, so a later reader can tell what a field needed in order to exist.
    line = "%s %s groups[%s] | DIAGNOSTIC %s" % (
        now, est.summary_line(ev), groups, est.diagnostic_line(ev))
    if transient:
        line += " unreadable=%d" % len(transient)
    if st.cnt_unbanded:
        # THE QUALIFIER TRAVELS WITH THE NUMBER, not only on stderr.  A curve
        # point summed from statistics whose message bands were never recorded
        # must not be byte-indistinguishable from one whose invariant 3 was
        # checked: stderr can be redirected, discarded or captured separately,
        # and the curve file is the durable product a later fit reads.  The
        # token is inert for that fit -- parse_curve keys on cnt= and rho=.
        line += " unbanded=%d" % st.cnt_unbanded
    if mon:
        line += " | MONITORING rho=%.4f nerr=%d/%d T0=%.4e (%s)" % (
            mon["rho"], mon["nerr"], ps.ntot, T0, t0_method)
    print("[merge] PUBLIC     " + est.summary_line(ev))
    print("[merge] DIAGNOSTIC " + est.diagnostic_line(ev))
    print("[merge] provenance %d files, %d bands, groups[%s]%s"
          % (st.nfiles, len(st.bands_lo), groups,
             ", %d unreadable" % len(transient) if transient else ""))
    if mon:
        print("[merge] MONITORING rho=%.4f  nerr=%d/%d  T0=%.4e  [%s%s]"
              % (mon["rho"], mon["nerr"], ps.ntot, T0, t0_method,
                 "" if not np.isfinite(t0_rms) else ", rms %.2e in rho^2" % t0_rms))
        print("[merge]            (ground truth: plotting only -- gates nothing)")
    else:
        print("[merge] MONITORING " + est.monitoring_line(ev))
    sys.stdout.flush()

    if args.curve:
        with open(args.curve, "a") as fh:
            fh.write(line + "\n")
    if args.save_global:
        stats_mod.save_aggregate(st, args.save_global, extra=dict(agg_utc=now))
    if args.save_manifest:
        rows = sorted(zip(st.bands_lo, st.bands_hi))
        with open(args.save_manifest, "w") as fh:
            json.dump(dict(utc=now, level=ps.name, pkhash=st.pkhash, cnt=st.cnt,
                           nfiles=st.nfiles, nbands=len(rows),
                           bands_absent_cnt=st.cnt_unbanded,
                           by_label=dict((k, dict(cnt=v[0], nbands=v[1]))
                                         for k, v in st.by_label.items()),
                           bands=[dict(lo=lo, hi=hi) for lo, hi in rows]),
                      fh, indent=1)
    if args.json:
        rec = dict((k, v) for k, v in pub.items()
                   if isinstance(v, (int, float, str)))
        rec["utc"] = now
        # Written unconditionally, including as 0.  A field that appears only
        # when there is something to report cannot be told apart, by a reader
        # of one file, from a field the writer did not have.
        rec["bands_absent_cnt"] = st.cnt_unbanded
        rec["monitoring"] = dict((k, float(v)) for k, v in mon.items())
        rec["monitoring_note"] = ("ground truth; for plotting only. The recovery "
                                  "decision is the public certificate.")
        if mon:
            rec["monitoring"]["T0"] = T0
            rec["monitoring"]["T0_method"] = t0_method
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=1, default=str)

    gate = args.gate if args.gate is not None else ps.neq - 1
    if args.endgame == "skip":
        return 0
    if args.endgame == "auto" and pub["pred_nerr"] > gate:
        print("[endgame] skip: the public forecast of %.0f wrong coefficients "
              "(from sigma/A=%.4f) exceeds the %d syndrome equations, so no "
              "support could pin them down yet"
              % (pub["pred_nerr"], pub["sigma_over_A"], gate))
        sys.stdout.flush()
        return 0

    try:
        rec = run_endgame(ps, pk_bytes, ev["co"], pub["calibrations"],
                          budget_sec=args.endgame_budget)
    except Exception as e:      # a broken endgame must not kill a collection loop
        print("[endgame] error: %s" % e)
        sys.stdout.flush()
        return 0
    if rec is None:
        print("[endgame] no certificate at this state; keep collecting")
        sys.stdout.flush()
        return 0

    s1c, s2c, ks, label = rec
    checker = pk_mod.make_checker(ps, pk_bytes)
    assert pk_mod.is_certificate(checker, ps, s1c, s2c)
    print("=" * 72)
    print("*** PASSIVE KEY RECOVERY (%s) ***" % ps.name)
    print("CERTIFICATE: %s" % pk_mod.SUCCESS_CRITERION)
    print("  pk_zero = %.6f at support=%d, calibration=%s"
          % (checker.pk_zero(s1c, s2c), ks, label))
    print("  all %d coefficients within |s1| <= %d, |s2| <= %d"
          % (ps.ntot, ps.s1_clip, ps.s2_clip))
    print("  cnt=%d  public key %s..." % (st.cnt, pkhash[:16]))
    if s1_true is not None:
        eq = int((s1c == s1_true).sum() + (s2c == s2_true).sum())
        exact = bool(np.array_equal(s1c, s1_true) and np.array_equal(s2c, s2_true))
        print("  MONITORING agreement with ground truth: %d/%d coefficients, "
              "exact=%s (checked AFTER the certificate, not used to reach it)"
              % (eq, ps.ntot, exact))
    sys.stdout.flush()
    if args.recovered:
        # pk_zero is RECOMPUTED here rather than written as the literal 1.0
        # it must be.  The assert above is what makes the literal true, and an
        # assert disappears under python -O -- which would leave a stored
        # status field asserting a result nothing had measured.  A field in a
        # file outlives the run that wrote it, so it has to carry a reading.
        out = dict(s1=s1c, s2=s2c, cnt=st.cnt, support=ks, calib=label,
                   level=ps.name, pkhash=st.pkhash, utc=now,
                   criterion=pk_mod.SUCCESS_CRITERION,
                   pk_zero=float(checker.pk_zero(s1c, s2c)))
        if s1_true is not None:
            out.update(s1_true=s1_true, s2_true=s2_true)
        np.savez(args.recovered, **out)
        print("  certificate written to %s" % args.recovered)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
