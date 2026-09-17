"""The centred pilot-weighted estimator, its calibration, and its forecasts.

Given the summed sufficient statistics this forms

    cand[j,k] = sum_t (a_t - abar) W_t[j,k]
                / ( LN * sum_t (a_t - abar)^2 kappa_t )

which estimates the secret in the transform domain up to a single real gain A,
then calibrates A and rounds to the level's integer alphabet.

WHY CENTRING IS DONE HERE AND NOT IN THE ACCUMULATOR
----------------------------------------------------
abar is a property of the whole run.  The accumulator therefore ships uncentred
moments and the centring is applied once, here, from (S_aW, S_W) and
(S_a2k, S_ak, S_k).  That is what makes the statistics additive over an
arbitrary split of the stream: the result does not depend on how the collection
was partitioned, and the partition leaves no trace in it.

CALIBRATION, AND WHAT IS DELIBERATELY NOT USED
----------------------------------------------
Everything in this module is attacker-computable.  The calibration never touches
the secret; ground truth enters only through `score_against_truth`, which is
MONITORING, and the recovery decision itself is the public certificate in
`pk.py`.  Three calibrations are offered and the endgame tries each:

  p67     A = the 67th percentile of |co| over the s1 channels.  Not a magic
          constant: s1 is uniform ternary, so exactly one third of its
          coefficients are zero and the 67th percentile of |co| sits at the
          median of the non-zero cluster, i.e. at |A|.

  p67all  the same statistic over s1 AND s2.  Valid only when s2 is ternary too,
          which is the d = 0 case; at d = 1 the widened s2 has a different zero
          fraction and would bias the percentile.  Where it is valid it uses
          (M+K)N coefficients instead of MN -- 2.5 times the sample for the same
          estimator -- so it is worth having as a separate candidate.

  ml      a Gaussian-mixture maximum likelihood fit under the level's SPECIFIED
          priors, initialised at p67.  Insensitive to the exact zero fraction of
          the particular key, and it also yields sigma/A, the public
          per-coefficient signal-to-noise readout that everything downstream
          forecasts from.

The gain's SIGN is not identifiable from the marginal distribution: both
alphabets are symmetric, so negating A leaves the rounding distortion, the
priors, and hence the ambiguity statistic unchanged.  It is resolved where it
actually can be -- against the public key, by trying both signs in the endgame.

CONFIDENCE ORDERING
-------------------
Confidence is the distance from the scaled estimate to the nearest LEGAL
alphabet value, not to the nearest integer.  A coefficient that scales to 1.8 in
a ternary alphabet is far from legal and must be flagged as suspect; measuring
against the nearest integer would score it a confident 0.2 and hide it from the
endgame's support set, which is the one place it needs to appear.
"""

import math

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

try:
    from . import ntt as ntt_mod, params as params_mod
except ImportError:                      # executed as a script, not imported
    import ntt as ntt_mod
    import params as params_mod


# ---------------------------------------------------------------------------
# the estimator
# ---------------------------------------------------------------------------

def candidate(st):
    """Centred pilot estimate in the transform domain, shape (nch, N).

    Returns (cand, abar).  The small additive guard on the denominator only
    protects against a division by an exactly zero coefficient; it is far below
    any real magnitude (see `scale_p67` for what happens when such a guard is
    set too loosely).
    """
    ps = st.params
    if st.cnt <= 0:
        raise ValueError("no signatures accumulated")
    abar = st.scalars["S_a"] / st.cnt
    num = st.arrays["S_aW"] - abar * st.arrays["S_W"]
    den = (st.arrays["S_a2k"] - 2 * abar * st.arrays["S_ak"]
           + abar ** 2 * st.arrays["S_k"])
    return num / (ps.LN * (den[None, :] + 1e-12)), abar


def coefficient_domain(st):
    """The estimate back in the coefficient domain, shape (1+M+K, N).

    Channel 0 is the keyless pilot, then the M channels of s1, then the K of s2.
    """
    cand, abar = candidate(st)
    return ntt_mod.inv(cand, ntt_mod.psi(st.params.N)), cand, abar


def gamma_pilot(st):
    """Pilot signal-to-noise diagnostic q^2 / Var(a).  NOT attacker-computable.

    This is a Fisher-style readout of the pilot channel, not a divergence and
    not a security estimate; it is logged so the pilot can be watched, and it
    gates nothing.

    IT NEEDS THE BRANCH BIT.  The covariance q is formed from S_asig and S_sig,
    both of which the accumulator builds against the branch sign -- a secret the
    signer never puts in the transcript.  An adversary cannot form q, so Gamma
    and q belong to the `diagnostic` sub-dict of evaluate(), never to `public`.
    Var(a) and the pilot mean are a different matter: they come from the pilot
    alone and are attacker-computable, so they stay public.

    The distinction is the whole passivity argument in miniature, which is why
    it is drawn here rather than left to a reader to infer: printing Gamma under
    a heading that says "attacker-computable" would misstate exactly the claim
    this pipeline exists to support.
    """
    cnt = st.cnt
    abar = st.scalars["S_a"] / cnt
    var_a = st.scalars["S_a2"] / cnt - abar ** 2
    q = st.scalars["S_asig"] / cnt - abar * (st.scalars["S_sig"] / cnt)
    return q * q / (var_a + 1e-30), q, var_a


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def scale_p67(c):
    """1/A from the 67th percentile of |c| over uniform-ternary channels."""
    p67 = float(np.percentile(np.abs(np.asarray(c)).ravel(), 67))
    # Guard ONLY against a genuinely zero denominator.  The centred estimate has
    # magnitudes around 1e-10, so a loose guard such as 1e-9 silently forces the
    # scale to 1.0 and rounds every coefficient to zero -- which freezes the
    # apparent error count at the number of non-zero coefficients and disables
    # the endgame entirely, while every other readout still looks plausible.
    return 1.0 / p67 if p67 > 1e-30 else 1.0


def scale_ml(ps, c1, c2, sc0, iters=200):
    """Expectation-maximisation fit of co = A*s + N(0, sigma^2) under the priors.

    Returns (1/A, sigma/A), falling back to sc0 if the fit degenerates.  The two
    channel groups are fitted jointly but with their OWN alphabets and priors,
    which is what lets the same routine serve both d = 0 (s2 ternary) and d = 1
    (s2 widened to {-2,...,2}).
    """
    groups = ((np.asarray(c1).ravel(), ps.s1_levels, ps.s1_prior),
              (np.asarray(c2).ravel(), ps.s2_levels, ps.s2_prior))
    A = 1.0 / sc0
    if not np.isfinite(A) or A == 0.0:
        return sc0, float("nan")
    sig = 0.35 * abs(A)
    for _ in range(iters):
        num = den = ss = 0.0
        n = 0
        for x, lev, pri in groups:
            ll = (-(x[:, None] - A * lev[None, :]) ** 2 / (2 * sig * sig)
                  + np.log(pri)[None, :])
            ll -= ll.max(1, keepdims=True)
            w = np.exp(ll)
            w /= w.sum(1, keepdims=True)
            num += float((w * (x[:, None] * lev[None, :])).sum())
            den += float((w * lev[None, :] ** 2).sum())
            ss += float((w * (x[:, None] - A * lev[None, :]) ** 2).sum())
            n += x.size
        if den <= 0:
            return sc0, float("nan")
        A = num / den
        sig = math.sqrt(max(ss / n, 1e-300))
        if not np.isfinite(A) or A == 0.0:
            return sc0, float("nan")
    return 1.0 / A, sig / abs(A)


def calibrations(ps, co):
    """All calibrations valid for this level, as (tag, scale) pairs.

    p67all is offered only when s2 shares s1's alphabet, i.e. when d = 0.  At
    d = 1 the widened s2 has a different zero fraction, so pooling the channels
    would move the percentile off |A| and produce a confidently mis-scaled
    estimate rather than an obviously broken one.
    """
    M, K = ps.M, ps.K
    c1 = co[1:1 + M]
    c2 = co[1 + M:1 + M + K]
    call = co[1:1 + M + K]
    out = [("p67", scale_p67(c1))]
    if ps.d == 0:
        out.append(("p67all", scale_p67(call)))
    sc_ml, sigma_over_A = scale_ml(ps, c1, c2, out[-1][1])
    out.append(("ml", sc_ml))
    return out, sigma_over_A


def round_candidate(ps, co, sc):
    """Scale, round and clip to the level's legal alphabet.

    Returns (s1r, s2r, conf1, conf2), where confidence is the distance to the
    nearest LEGAL value, so an out-of-alphabet coefficient is correctly flagged
    as low-confidence rather than confidently wrong.
    """
    M, K = ps.M, ps.K
    a1 = co[1:1 + M] * sc
    a2 = co[1 + M:1 + M + K] * sc
    s1r = np.clip(np.round(a1), -ps.s1_clip, ps.s1_clip).astype(np.int64)
    s2r = np.clip(np.round(a2), -ps.s2_clip, ps.s2_clip).astype(np.int64)
    return s1r, s2r, np.abs(a1 - s1r), np.abs(a2 - s2r)


def support_order(ps, conf1, conf2):
    """Coordinates sorted least-confident first: the endgame's support order."""
    items = ([(conf1[j, p], "s1", j, p) for j in range(ps.M) for p in range(ps.N)]
             + [(conf2[j, p], "s2", j, p) for j in range(ps.K) for p in range(ps.N)])
    items.sort(key=lambda x: -x[0])
    return items


def ambiguity(conf1, conf2, thresh=0.40):
    """Count of coefficients that did not round cleanly.  A monitoring readout.

    Note what this is NOT: an estimate of how many coefficients are wrong.  When
    the estimate is mostly noise, many coefficients round CONFIDENTLY to a wrong
    value, so ambiguity understates the error count badly -- measured at 792
    while the true count was 1638.  `predicted_nerr` is the quantity to forecast
    from; see `merge.py` for why the distinction decides when to spend an
    endgame sweep.
    """
    return int((conf1 > thresh).sum() + (conf2 > thresh).sum())


# ---------------------------------------------------------------------------
# forecasts (all public: computed from sigma/A, never from the secret)
# ---------------------------------------------------------------------------

def _phi(x):
    """Standard normal cumulative distribution.  No scipy anywhere here."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def error_prefactor(prior):
    """Expected errors per coefficient, in units of Phi(-1/(2 eps)).

    The scaled estimate is s + eps*Z with Z standard normal, and rounding goes to
    the nearest LEGAL value.  An interior alphabet value can be crossed in either
    direction; an EXTREME value can only err inwards, because the clip folds the
    outward excursion back.  So with unit spacing between levels the expected
    error rate is

        sum_i p_i * (2 if l_i interior else 1) * Phi(-1/(2 eps))
          =  (2 - p_min - p_max) * Phi(-1/(2 eps)).

    Uniform ternary gives 2 - 1/3 - 1/3 = 4/3.  The widened d = 1 alphabet gives
    2 - 1/16 - 1/16 = 30/16.  Getting this one-sided clamping wrong is a
    systematic error in every forecast that follows, and it is level-dependent,
    so it cannot be absorbed into a fitted constant.
    """
    prior = np.asarray(prior, dtype=float)
    return float(2.0 - prior[0] - prior[-1])


def predicted_nerr(ps, sigma_over_A):
    """Public forecast of how many coefficients are still wrong.

    This is the ONLY public quantity that says whether the endgame can possibly
    work yet: the syndrome system has K*N equations, so a forecast above that
    means no ordering of the support could pin the errors down and a full ladder
    sweep is guaranteed waste.  It is computed from the maximum-likelihood
    calibration's sigma/A, which never touches the secret.
    """
    if not (sigma_over_A > 0) or not math.isfinite(sigma_over_A):
        return float("inf")
    tail = _phi(-0.5 / sigma_over_A)
    return tail * (error_prefactor(ps.s1_prior) * ps.M * ps.N
                   + error_prefactor(ps.s2_prior) * ps.K * ps.N)


# ---------------------------------------------------------------------------
# the saturation law -- TWO CALIBRES, NEVER MIXED
# ---------------------------------------------------------------------------
#
# The correlation between the estimate and the secret follows
#
#     rho^2 = cnt / (cnt + T0),
#
# with T0 a noise constant of the scheme rather than of the key.  T0 can be
# obtained two ways, and they are NOT interchangeable:
#
#   * ENDPOINT INVERSION solves the law at the single latest point.  It is one
#     measurement with no residual, so it inherits that point's noise whole and
#     offers no evidence that the law holds at all.
#
#   * A CURVE FIT does nonlinear least squares over every point collected so far.
#     It averages the noise, and its residuals are the only check that the
#     saturation law is the right model.
#
# Quoting one where the other is meant overstates or understates how settled the
# forecast is, so every function here RETURNS THE METHOD ALONGSIDE THE NUMBER and
# the reporting layer prints it.  Both consume rho, which requires the secret, so
# both are monitoring quantities: they schedule a run, they never decide one.

def t0_endpoint(cnt, rho):
    """Invert the saturation law at one point.  Returns (T0, method)."""
    r2 = float(rho) ** 2
    if not (0.0 < r2 < 1.0):
        return float("nan"), "endpoint inversion (out of range)"
    return float(cnt) * (1.0 - r2) / r2, "endpoint inversion (1 point)"


def t0_fit(cnts, rhos):
    """Nonlinear least squares of rho^2 = cnt/(cnt+T0) over a whole curve.

    Minimises sum_i ( rho_i^2 - cnt_i/(cnt_i + T0) )^2 in T0 > 0.  The objective
    is smooth and unimodal in log T0, so a golden-section search on log T0 is
    both sufficient and dependency-free; it is seeded from the linearised
    solution, which is exact when the points are noiseless.

    Returns (T0, method, rms_residual_in_rho2, npoints).
    """
    cnts = np.asarray(cnts, dtype=float)
    rhos = np.asarray(rhos, dtype=float)
    ok = (cnts > 0) & (rhos > 0) & (rhos < 1)
    cnts, rhos = cnts[ok], rhos[ok]
    n = cnts.size
    if n == 0:
        return float("nan"), "no usable curve points", float("nan"), 0
    if n == 1:
        T0, _ = t0_endpoint(cnts[0], rhos[0])
        return T0, "endpoint inversion (curve had 1 usable point)", 0.0, 1

    y = rhos ** 2

    def sse(T0):
        pred = cnts / (cnts + T0)
        return float(np.sum((y - pred) ** 2))

    # Linearised seed: 1/rho^2 - 1 = T0/cnt is linear through the origin.
    x = 1.0 / cnts
    z = 1.0 / y - 1.0
    seed = float(np.dot(x, z) / np.dot(x, x)) if np.dot(x, x) > 0 else 1.0
    seed = max(seed, 1e-12)

    lo, hi = math.log(seed) - 6.0, math.log(seed) + 6.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    b, c = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fb, fc = sse(math.exp(b)), sse(math.exp(c))
    for _ in range(200):
        if fb < fc:
            hi, c, fc = c, b, fb
            b = hi - gr * (hi - lo)
            fb = sse(math.exp(b))
        else:
            lo, b, fb = b, c, fc
            c = lo + gr * (hi - lo)
            fc = sse(math.exp(c))
        if hi - lo < 1e-12:
            break
    T0 = math.exp(0.5 * (lo + hi))
    rms = math.sqrt(sse(T0) / n)
    return T0, "nonlinear least squares over %d curve points" % n, rms, n


def cnt_for_rho(T0, rho_target):
    """Signatures the saturation law says are needed to reach a given rho."""
    r2 = float(rho_target) ** 2
    if not (0.0 < r2 < 1.0) or not math.isfinite(T0):
        return float("nan")
    return T0 * r2 / (1.0 - r2)


# ---------------------------------------------------------------------------
# monitoring against ground truth -- segregated on purpose
# ---------------------------------------------------------------------------

def corr(a, b):
    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)
    d = math.sqrt(float(np.vdot(a, a).real) * float(np.vdot(b, b).real))
    return float(abs(np.vdot(a, b)) / (d + 1e-30))


def score_against_truth(ps, co, cand, cals, s1_true, s2_true):
    """MONITORING ONLY.  Requires the secret; must never gate anything.

    Returns rho (the correlation between the transform-domain estimate and the
    true secret) and the true error count for each calibration and gain sign.
    These are what a convergence plot is made of.  An attacker has none of them,
    which is exactly why the recovery decision is the public certificate.
    """
    psi = ntt_mod.psi(ps.N)
    pilot = np.zeros((1, ps.N))
    pilot[0, 0] = 1.0
    truth_hat = np.concatenate([
        ntt_mod.fwd(pilot, psi),
        ntt_mod.fwd(np.asarray(s1_true, dtype=np.float64), psi),
        ntt_mod.fwd(np.asarray(s2_true, dtype=np.float64), psi)], axis=0)
    out = {"rho": corr(cand[1:], truth_hat[1:])}
    best = None
    for tag, sc in cals:
        for sgn, mark in ((1.0, ""), (-1.0, "_neg")):
            s1r, s2r, _c1, _c2 = round_candidate(ps, co, sgn * sc)
            nerr = int((s1r != s1_true).sum() + (s2r != s2_true).sum())
            out["nerr_" + tag + mark] = nerr
            if sgn > 0:
                best = nerr if best is None else min(best, nerr)
    out["nerr"] = best
    return out


# ---------------------------------------------------------------------------
# one full pass
# ---------------------------------------------------------------------------

def evaluate(st, s1_true=None, s2_true=None):
    """Everything one merge pass computes, sorted by what it needs to exist.

    THREE sub-dicts, because there are three answers to "what does this quantity
    require", and only the first is claimed to be adversarial:

      `public`      attacker-computable: formed from the transcript and the
                    public key alone.  This is what drives the endgame.
      `diagnostic`  needs the signer's branch bit, which never reaches the
                    transcript.  Ours to watch; not an adversary's to compute.
      `monitoring`  needs the secret key.  Empty unless ground truth is
                    supplied, and it gates nothing.

    Two categories would be too few: the branch-bit readouts are neither
    attacker-computable nor ground truth, and folding them into either one
    misdescribes them.
    """
    ps = st.params
    co, cand, abar = coefficient_domain(st)
    cals, sigma_over_A = calibrations(ps, co)
    Gamma, q, var_a = gamma_pilot(st)

    # Order the calibrations by the public ambiguity statistic, so the endgame
    # tries the most promising first without consulting anything it should not.
    ranked = []
    ambig = {}
    for tag, sc in cals:
        _s1r, _s2r, c1, c2 = round_candidate(ps, co, sc)
        amb = ambiguity(c1, c2)
        ambig[tag] = amb
        ranked.append((amb, tag, sc))
    ranked.sort()

    public = dict(
        cnt=st.cnt, nfiles=st.nfiles, pkhash=st.pkhash, level=ps.name,
        abar=abar, var_a=var_a,
        sigma_over_A=sigma_over_A,
        calibrations=[(t, s) for (_a, t, s) in ranked],
        ambiguity=dict(ambig), ambig=min(ambig.values()),
        pred_nerr=predicted_nerr(ps, sigma_over_A),
        ntot=ps.ntot, neq=ps.neq,
    )
    # Branch-bit readouts, kept out of `public` on purpose: see gamma_pilot().
    diagnostic = dict(cov_a_sigma=q, Gamma=Gamma)
    out = dict(params=ps, co=co, cand=cand, public=public,
               diagnostic=diagnostic, monitoring={})
    if s1_true is not None and s2_true is not None:
        out["monitoring"] = score_against_truth(ps, co, cand, cals,
                                                s1_true, s2_true)
    return out


def summary_line(ev):
    """One line of readouts an adversary could compute unaided.

    Every field here is a function of the transcript and the public key.  The
    branch-bit diagnostics and the ground-truth readouts have their own lines.
    """
    p = ev["public"]
    return ("cnt=%d files=%d level=%s sigmaA=%.4f prednerr=%.0f ambig=%d "
            "calib=%s"
            % (p["cnt"], p["nfiles"], p["level"], p["sigma_over_A"],
               p["pred_nerr"], p["ambig"],
               ",".join(t for t, _s in p["calibrations"])))


def diagnostic_line(ev):
    """One line of branch-bit readouts.  Not attacker-computable, gates nothing.

    Kept off the public line because it is formed against the branch sign, which
    the signer never transmits.
    """
    d = ev["diagnostic"]
    return ("cov(a,sigma)=%.4f Gamma=%.3e  (needs the branch bit -- ours to "
            "watch, not an adversary's to compute; gates nothing)"
            % (d["cov_a_sigma"], d["Gamma"]))


def monitoring_line(ev):
    """One line of ground-truth readouts, or a statement that there are none."""
    m = ev["monitoring"]
    if not m:
        return "MONITORING unavailable (no ground truth supplied)"
    ps = ev["params"]
    return ("MONITORING rho=%.4f nerr=%d/%d"
            % (m["rho"], m["nerr"], ps.ntot))
