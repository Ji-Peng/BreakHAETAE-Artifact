"""The public-key syndrome endgame, and the certificate that ends a run.

The regression of `estimate.py` returns a real-valued estimate of the secret.
Rounding it to the legal alphabet leaves a residual set of wrong coefficients,
and this module removes them EXACTLY, using nothing but the public key.  Write
e = candidate - s_true for the sparse error.  The public-key relation is linear
in the secret, so the residual of the candidate is a linear image of e, and
given a SUPPORT (a set of coordinates believed to contain every error) the
system

    A_S e_S = -residual(candidate)   over GF(q)

is a small, heavily over-determined linear system whose solution corrects the
candidate.  The support comes from the public confidence ordering; the ground
truth is never consulted anywhere in this file outside `selftest`.

TWO PUBLIC-KEY RELATIONS, ONE INTERFACE
---------------------------------------
The parameter `d` changes the relation itself, so there are two checkers:

  d = 1  (HAETAE-120, HAETAE-180)
      Key generation forms b from a rounding polynomial `a`, resampled at nonce
      (K<<8)+M, and the packed key is a coefficient-domain quantity in 15-bit
      fields:
          a + A0 s1 + s2 == 2 b   (mod q)
      so residual_i = invntt(sum_j A0hat_ij . s1hat_j) + a_i + s2_i - 2 b_i.

  d = 0  (HAETAE-260)
      There is no rounding polynomial, and the packed key is stored in the
      TRANSFORM domain, already negated and doubled, in 16-bit fields.  It is
      not a polynomial to be compared against -- it IS the syndrome:
          pk_bhat_i = -2 ( sum_j A0hat_ij . s1hat_j + s2hat_i )   (mod q)
      so residual_i = pk_bhat_i + 2 ( sum_j A0hat_ij . s1hat_j + s2hat_i ),
      which stays entirely in the transform domain.

Both expose `residual(s1, s2)`, `pk_zero(s1, s2)` and `unit_column(ch, j, p)`,
and `make_checker` picks one from the parameter set, so nothing above this layer
knows which relation it is decoding.  The d=0 endgame is the cheaper of the two:
because its residual never leaves the transform domain, the effect of a unit
error is a pointwise product rather than a convolution, and building a column
needs no inverse transform.

WHAT COSTS WHAT
---------------
The secret has (M+K)N coefficients and the syndrome has KN equations -- a ratio
of 2.5 at every level.  The support handed to the solver must therefore stay
below KN columns for the system to pin the errors down, which is also the
structural ceiling on how many residual errors the endgame can ever absorb.
Past that point the columns span the whole syndrome space, and the consequences
of that are the subject of the certificate argument in `solve_syndrome`.
"""

import os
import sys

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

try:
    from . import ntt as ntt_mod
    from . import params as params_mod
except ImportError:                      # executed as a script, not imported
    import ntt as ntt_mod
    import params as params_mod

Q = ntt_mod.Q
MONT = ntt_mod.MONT
SEEDBYTES = params_mod.SEEDBYTES

centered = ntt_mod.centered
_mont = ntt_mod.montgomery_reduce_vec


# ---------------------------------------------------------------------------
# THE SUCCESS CRITERION.  Single point of truth; see solve_syndrome for why the
# conjunction is required and not merely prudent.
# ---------------------------------------------------------------------------

SUCCESS_CRITERION = (
    "recovery is declared if and only if pk_zero == 1.0 AND every recovered "
    "coefficient lies in the legal alphabet"
)


class NotIntegral(ValueError):
    """A value is not an integer representable by the supported int64 domain."""


class CandidateShape(ValueError):
    """A candidate does not have this parameter set's two polynomial shapes."""


def exact_integers(a, name):
    """Return exact int64 values, or raise NotIntegral before any lossy cast.

    Integral floats are supported, but fractions, non-finite values and values
    outside int64 are not.  Checking integrality alone is insufficient:
    uint64(2**64 - 1) casts to -1, while an out-of-range float can cast to
    int64.min.  Either rewrite would ask the certificate question about a
    different candidate.  Object, complex and bool arrays are unsupported.
    """
    try:
        arr = np.asarray(a)
    except (TypeError, ValueError, OverflowError) as exc:
        raise NotIntegral("%s cannot be represented as a numeric array: %s"
                          % (name, exc)) from exc
    limits = np.iinfo(np.int64)
    # timedelta64 is a NumPy subtype of np.integer on some versions, but it
    # represents durations, not candidate coefficients, and np.iinfo rejects
    # it.  Test the concrete integer dtype kinds before querying their bounds.
    if arr.dtype.kind in ("i", "u"):
        source = np.iinfo(arr.dtype)
        # Signed NumPy integer types through int64 already fit by their dtype.
        # An unsigned upper comparison must stay unsigned; promoting the
        # boundary to floating point would round int64.max up to 2**63.
        if source.max > limits.max:
            upper = (np.uint64(limits.max)
                     if np.issubdtype(arr.dtype, np.unsignedinteger)
                     else limits.max)
            if np.any(arr > upper):
                raise NotIntegral("%s carries values outside the int64 range" % name)
        if source.min < limits.min and np.any(arr < limits.min):
            raise NotIntegral("%s carries values outside the int64 range" % name)
        return arr.astype(np.int64, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        bad = ~np.isfinite(arr)
        if np.any(bad):
            raise NotIntegral("%s carries %d non-finite value(s)"
                              % (name, int(np.count_nonzero(bad))))
        off = arr != np.rint(arr)
        if np.any(off):
            raise NotIntegral("%s carries %d value(s) that are not integers"
                              % (name, int(np.count_nonzero(off))))
        # Both powers of two are exactly representable.  The upper boundary
        # is EXCLUSIVE: float64(int64.max) is already 2**63.  Float64 scalar
        # bounds also prevent narrow floats from rounding the thresholds to
        # infinity during comparison; wider float inputs keep their precision.
        if (np.any(arr < np.float64(-(1 << 63)))
                or np.any(arr >= np.float64(1 << 63))):
            raise NotIntegral("%s carries values outside the int64 range" % name)
        return arr.astype(np.int64)
    raise NotIntegral("%s has dtype %s, which is neither integer nor floating"
                      % (name, arr.dtype))


def candidate_integers(ps, s1, s2):
    """Validate values and exact polynomial shapes for every checker entry point.

    Conversion does not impose shapes: an empty integer array is still an
    integer array.  A secret candidate additionally needs all M and K rows,
    each of length N.  Extra rows must not be ignored by residual's loops, and
    missing dimensions must not be supplied by broadcasting.
    """
    a1 = exact_integers(s1, "s1")
    a2 = exact_integers(s2, "s2")
    if a1.shape != (ps.M, ps.N) or a2.shape != (ps.K, ps.N):
        raise CandidateShape("candidate shape s1%s s2%s does not match %s: "
                             "needs s1(%d, %d) s2(%d, %d)"
                             % (a1.shape, a2.shape, ps.name,
                                ps.M, ps.N, ps.K, ps.N))
    return a1, a2


def outside_alphabet(ps, s1, s2):
    """Count illegal coefficients after validating the integer domain and shape.

    Raises NotIntegral or CandidateShape for a malformed vector.  Signed
    comparisons avoid abs(int64.min), whose overflow otherwise makes the
    smallest int64 look like a legal small coefficient.
    """
    a1, a2 = candidate_integers(ps, s1, s2)
    bad1 = (a1 < -ps.s1_clip) | (a1 > ps.s1_clip)
    bad2 = (a2 < -ps.s2_clip) | (a2 > ps.s2_clip)
    return int(np.count_nonzero(bad1) + np.count_nonzero(bad2))


def in_alphabet(ps, s1, s2):
    """Is this candidate a legal secret key, including its shape and integrality?

    s1 is ternary at every level; s2 is ternary when d = 0 and widens to
    {-2,...,2} when d = 1.  Unsupported numeric types and malformed shapes
    return False rather than reaching public-key arithmetic.
    """
    try:
        return outside_alphabet(ps, s1, s2) == 0
    except (NotIntegral, CandidateShape):
        return False


def is_certificate(checker, ps, s1, s2):
    """Evaluate the success criterion above.  Public: no ground truth involved.

    The alphabet half runs FIRST, so a non-integral candidate is rejected here
    rather than reaching `residual`, whose arithmetic is defined on integers.
    Reordering a conjunction cannot change its value; it changes which half
    sees an input the other half has no verdict for.
    """
    return bool(in_alphabet(ps, s1, s2) and checker.pk_zero(s1, s2) == 1.0)


# ---------------------------------------------------------------------------
# public-key parsing and the matrix expansion
# ---------------------------------------------------------------------------

def shake128_stream(seed, nonce, nbytes):
    import hashlib
    return hashlib.shake_128(bytes(seed) + bytes([nonce & 0xFF, nonce >> 8])).digest(nbytes)


def poly_uniform(seed, nonce, N, q=Q):
    """The matrix expansion's rejection sampler: 16-bit little-endian, reject >= q.

    On the (astronomically unlikely) short read the whole scan restarts from a
    longer prefix of the same stream rather than appending to what was already
    collected: the stream prefix is stable, so appending would duplicate every
    sample found on the first pass.
    """
    nbytes = ((2 * N + 168 - 1) // 168) * 168
    while True:
        buf = shake128_stream(seed, nonce, nbytes)
        out = []
        for pos in range(0, len(buf) - 1, 2):
            t = buf[pos] | (buf[pos + 1] << 8)
            if t < q:
                out.append(t)
                if len(out) == N:
                    return np.asarray(out, dtype=np.int64)
        nbytes += 168


def _unpack_bits(buf, bits, n):
    """n little-endian bit-packed fields of `bits` bits each."""
    acc = int.from_bytes(bytes(buf), "little")
    mask = (1 << bits) - 1
    return np.array([(acc >> (i * bits)) & mask for i in range(n)], dtype=np.int64)


def _pack_bits(vals, bits, nbytes):
    acc = 0
    for i, v in enumerate(vals):
        acc |= (int(v) & ((1 << bits) - 1)) << (i * bits)
    return acc.to_bytes(nbytes, "little")


def _field_bits(ps):
    """Bits per packed public-key coefficient: 15 when d = 1, 16 when d = 0."""
    return 15 if ps.d == 1 else 16


def unpack_pk(ps, pk):
    """(seed, b) from a packed public key, with the level's own field width."""
    pk = bytes(pk)
    if len(pk) != ps.pk_bytes:
        raise ValueError("%s public key should be %d bytes, got %d (wrong "
                         "parameter set?)" % (ps.name, ps.pk_bytes, len(pk)))
    seed = pk[:SEEDBYTES]
    bits = _field_bits(ps)
    packed = ps.polyq_packedbytes
    rows = [_unpack_bits(pk[SEEDBYTES + i * packed:SEEDBYTES + (i + 1) * packed],
                         bits, ps.N)
            for i in range(ps.K)]
    b = np.vstack(rows)
    if b.max() >= ps.q:
        raise ValueError("public key holds a coefficient >= q; not a valid %s key"
                         % ps.name)
    return seed, b


def pack_pk(ps, seed, b):
    """Inverse of `unpack_pk`.  Used to build self-test keys."""
    bits = _field_bits(ps)
    out = bytes(seed[:SEEDBYTES])
    for i in range(ps.K):
        out += _pack_bits(np.asarray(b[i]) % ps.q, bits, ps.polyq_packedbytes)
    return out


def expand_A0hat(ps, seed):
    """A0hat[i][j], sampled directly in the transform domain by the reference."""
    A = np.zeros((ps.K, ps.M, ps.N), dtype=np.int64)
    for i in range(ps.K):
        for j in range(ps.M):
            A[i, j] = poly_uniform(seed, (i << 8) + j, ps.N, ps.q)
    return A


def expand_a(ps, seed):
    """The d=1 rounding polynomials, resampled at nonce (K<<8)+M+i."""
    off = (ps.K << 8) + ps.M
    return np.vstack([poly_uniform(seed, off + i, ps.N, ps.q)
                      for i in range(ps.K)]).astype(np.int64)


# ---------------------------------------------------------------------------
# the two checkers
# ---------------------------------------------------------------------------

class PKChecker(object):
    """Interface shared by both relations.

    residual(s1, s2)      -> (K, N) int64, centred mod q; zero iff the relation holds
    pk_zero(s1, s2)       -> fraction of residual coefficients that are zero
    unit_column(ch, j, p) -> (K*N,) mod q, the residual effect of +1 there

    residual and pk_zero require exact int64-representable numeric values and
    shapes (M, N), (K, N); they raise NotIntegral or CandidateShape otherwise.
    They also accept correctly shaped integers outside the legal alphabets,
    since a syndrome verdict and an alphabet verdict are separate predicates.
    """

    def residual(self, s1, s2):
        raise NotImplementedError

    def pk_zero(self, s1, s2):
        return float(np.mean(self.residual(s1, s2) == 0))

    def unit_column(self, ch, j, p):
        raise NotImplementedError


class PKCheckerD0(PKChecker):
    """d = 0: the packed key is the syndrome, already in the transform domain."""

    def __init__(self, ps, pk):
        self.ps = ps
        self.K, self.M, self.N = ps.K, ps.M, ps.N
        self.seed, self.pk_bhat = unpack_pk(ps, pk)
        self.A0hat = expand_A0hat(ps, self.seed)
        self.NTThat = ntt_mod.unit_vectors_hat(ps.N)     # row p = ntt(e_p) mod q

    def _acc(self, s1hat, s2hat, i):
        acc = np.zeros(self.N, dtype=np.int64)
        for j in range(self.M):
            # The reference's pointwise multiply returns a*b*R^-1; its
            # subsequent conversion out of Montgomery form multiplies the
            # accumulated sum by R.  Fold R back in ONCE, after the sum, exactly
            # as the reference does -- doing it per term is the same value here
            # but not the same code path, and this file is a transcription.
            acc = (acc + _mont(self.A0hat[i, j] * s1hat[j])) % Q
        acc = (acc * MONT) % Q
        return (acc + s2hat[i]) % Q

    def residual(self, s1, s2):
        s1, s2 = candidate_integers(self.ps, s1, s2)
        # This relation is over GF(q).  Reduction preserves the syndrome and
        # bounds NTT products even for readable, out-of-alphabet int64 values.
        # Alphabet membership is checked on the original values, never these
        # modular representatives.
        s1hat = ntt_mod.ntt_batch(s1 % Q) % Q
        s2hat = ntt_mod.ntt_batch(s2 % Q) % Q
        res = np.zeros((self.K, self.N), dtype=np.int64)
        for i in range(self.K):
            res[i] = centered(self.pk_bhat[i] + 2 * self._acc(s1hat, s2hat, i))
        return res

    def unit_column(self, ch, j, p):
        ep = self.NTThat[p]
        col = np.zeros((self.K, self.N), dtype=np.int64)
        if ch == "s1":
            for i in range(self.K):
                col[i] = (2 * _mont(self.A0hat[i, j] * ep) % Q) * MONT % Q
        else:
            col[j] = (2 * ep) % Q
        return col.reshape(-1) % Q


class PKCheckerD1(PKChecker):
    """d = 1: a rounding polynomial is present and the key is coefficient-domain."""

    def __init__(self, ps, pk):
        self.ps = ps
        self.K, self.M, self.N = ps.K, ps.M, ps.N
        self.seed, self.pk_b = unpack_pk(ps, pk)
        self.A0hat = expand_A0hat(ps, self.seed)
        self.a = expand_a(ps, self.seed)
        self.NTThat = ntt_mod.unit_vectors_hat(ps.N)

    def residual(self, s1, s2):
        s1, s2 = candidate_integers(self.ps, s1, s2)
        # Validate before reduction so range overflow cannot become a legal
        # coefficient.  Then reduce both blocks: NTT products and the direct
        # s2 addition must stay bounded even for an invalid integer candidate.
        s1hat = ntt_mod.ntt_batch(s1 % Q) % Q
        s2 = s2 % Q
        res = np.zeros((self.K, self.N), dtype=np.int64)
        for i in range(self.K):
            acc = np.zeros(self.N, dtype=np.int64)
            for j in range(self.M):
                acc = acc + _mont(self.A0hat[i, j] * s1hat[j])
            acc = ntt_mod.invntt_batch(acc[None, :])[0]
            acc = np.mod(acc + self.a[i] + s2[i], Q)
            res[i] = centered(acc - 2 * self.pk_b[i])
        return res

    def unit_column(self, ch, j, p):
        col = np.zeros((self.K, self.N), dtype=np.int64)
        if ch == "s1":
            ep = self.NTThat[p]
            for i in range(self.K):
                acc = _mont(self.A0hat[i, j] * ep)
                col[i] = np.mod(ntt_mod.invntt_batch(acc[None, :])[0], Q)
        else:
            col[j, p] = 1                        # s2 enters the relation directly
        return col.reshape(-1) % Q


def make_checker(ps, pk):
    """Pick the checker the parameter set's public-key relation calls for."""
    ps = params_mod.resolve(ps)
    return PKCheckerD0(ps, pk) if ps.d == 0 else PKCheckerD1(ps, pk)


# ---------------------------------------------------------------------------
# GF(q) linear algebra
# ---------------------------------------------------------------------------

def gf_solve(A, b, q=Q):
    """Solve A x = b over GF(q) for an over-determined system, or None.

    Vectorised Gauss-Jordan: each pivot eliminates its column from EVERY other
    row in one outer product, rather than in a loop over rows.  At these sizes
    (up to KN equations and nearly as many unknowns) the row-loop form runs for
    many minutes per attempt, and the endgame is retried on every merge pass.

    Overflow safety: entries stay in [0, q) with q < 2^16, so the outer product
    is below 2^32 and the subtraction is comfortably inside int64.
    """
    A = np.asarray(A, dtype=np.int64) % q
    b = np.asarray(b, dtype=np.int64) % q
    rows, ncol = A.shape
    Mx = np.concatenate([A, b[:, None]], axis=1) % q
    piv = []
    r = 0
    for c in range(ncol):
        nz = np.nonzero(Mx[r:, c])[0]
        if nz.size == 0:
            continue
        pr = r + int(nz[0])
        if pr != r:
            Mx[[r, pr]] = Mx[[pr, r]]
        inv = pow(int(Mx[r, c]), q - 2, q)
        Mx[r] = (Mx[r] * inv) % q
        col = Mx[:, c].copy()
        col[r] = 0
        nzr = np.nonzero(col)[0]
        if nzr.size:
            Mx[nzr] = (Mx[nzr] - np.outer(col[nzr], Mx[r])) % q
        piv.append((r, c))
        r += 1
        if r == rows:
            break
    # Inconsistent iff some row's coefficient part vanished but its target did not.
    zero_rows = ~Mx[:, :ncol].any(axis=1)
    if np.any(Mx[zero_rows, ncol]):
        return None
    x = np.zeros(ncol, dtype=np.int64)
    for (rr, cc) in piv:
        x[cc] = Mx[rr, ncol] % q
    return x


def solve_syndrome(checker, ps, s1, s2, support, verbose=False):
    """Correct the errors in `support` exactly, using only the public key.

    support: list of (channel, poly_index, coefficient) with channel in
    {'s1', 's2'}.  Returns (s1c, s2c, pk_zero), or (None, None, None) if the
    system is inconsistent on this support OR if the solution is not a legal key.

    THE ALPHABET CHECK IS NOT COSMETIC -- IT IS WHAT MAKES pk_zero A CERTIFICATE
    ----------------------------------------------------------------------------
    The syndrome system has only K*N equations.  Once the enumerated support
    reaches K*N columns those columns span the ENTIRE syndrome space, so a
    solution exists for ANY residual: the solver will happily "correct" a
    candidate containing none of the real errors, and the corrected vector then
    satisfies the public-key relation exactly.  pk_zero reads 1.0 on a key that
    is wrong in most of its coefficients.  This is not a boundary curiosity --
    it is constructible one rung BELOW the ceiling too, where the co-dimension
    is 1, from nothing more exotic than two ordinary coefficients being off by
    one.  A run that reported bare pk_zero would announce a full recovery.  Both
    of those forgeries are built and rejected in `selftest`; the lower rung has
    to be aimed at the support, and `_forged_certificates` says why.

    What rules those solutions out is that a spurious solution is essentially
    uniform over GF(q) on a large fraction of its coordinates, so it is not a
    ternary vector.  The counting argument for why the surviving certificate is
    sound: there are 3^((M+K)N) legal secrets against q^(KN) syndromes -- for
    HAETAE-260, about 2^4058 against 2^16384 -- so a second LEGAL preimage of
    the true syndrome is not expected to exist.

    Hence the criterion this package reports, and both halves are checked here:

        pk_zero == 1.0  AND  every coefficient in the legal alphabet
    """
    res = checker.residual(s1, s2).reshape(-1) % Q
    cols = [checker.unit_column(ch, j, p) for (ch, j, p) in support]
    if not cols:
        return None, None, None
    A = np.array(cols, dtype=np.int64).T % Q
    e = gf_solve(A, (-res) % Q)
    if e is None:
        if verbose:
            print("  [pk] no consistent GF(q) solution on this support")
        return None, None, None

    s1c = np.array(s1, dtype=np.int64).copy()
    s2c = np.array(s2, dtype=np.int64).copy()
    ncorr = 0
    for (ch, j, p), ev in zip(support, e):
        ev = int(centered(np.array([ev]))[0])
        if ev == 0:
            continue
        ncorr += 1
        if ch == "s1":
            s1c[j, p] += ev
        else:
            s2c[j, p] += ev

    if not in_alphabet(ps, s1c, s2c):
        # A syndrome-consistent but ILLEGAL vector: the forged certificate
        # described above.  Reject it here, where we still know it came out of
        # the solver rather than out of the collection.
        bad = outside_alphabet(ps, s1c, s2c)
        if verbose:
            print("  [pk] REJECTED: solution has %d coefficients outside the "
                  "legal alphabet (support=%d spans the syndrome space; this "
                  "would have been a false certificate)" % (bad, len(support)))
        return None, None, None

    z = checker.pk_zero(s1c, s2c)
    if verbose:
        print("  [pk] %d corrections applied, pk_zero=%.4f" % (ncorr, z))
    return s1c, s2c, z


# ---------------------------------------------------------------------------
# key.meta reader (ground truth; used only for monitoring and for selftest)
# ---------------------------------------------------------------------------

def read_meta(path):
    """Parse a key container -> (params, pk, s1_true, s2_true).

    The container is a 20-byte header (N, K, L, M, pk_bytes as uint32), the
    packed public key, then the secret vectors as int32.  The secret half is
    GROUND TRUTH: it is used to monitor convergence and to drive `selftest`, and
    never by the recovery path.
    """
    with open(path, "rb") as f:
        N, K, L, M, pkb = (int(x) for x in np.frombuffer(f.read(20), dtype=np.uint32))
        ps = params_mod.by_dims(N, K, L, M)
        pk = f.read(pkb)
        if len(pk) != pkb or pkb != ps.pk_bytes:
            raise ValueError("%s: public key is %d bytes, %s expects %d"
                             % (path, len(pk), ps.name, ps.pk_bytes))
        s1 = np.frombuffer(f.read(M * N * 4), dtype=np.int32).reshape(M, N).astype(np.int64)
        s2 = np.frombuffer(f.read(K * N * 4), dtype=np.int32).reshape(K, N).astype(np.int64)
    return ps, pk, s1, s2


def read_truth_npz(path):
    """(s1_true, s2_true, pkhash or "") from a ground-truth .npz.

    The companion to `read_meta` for ground truth that ships on its own rather
    than inside a key container.  It reads s1_true/s2_true and, when the file
    records one, the public-key hash the vectors belong to -- which is what lets
    the caller refuse to score a candidate against the wrong key.  A file that
    records no hash gets "" and the caller must decide; it is NOT treated as a
    match.

    MONITORING ONLY, exactly as `read_meta`'s secret half is: nothing on the
    recovery path may read this, and the file is named on a --truth flag whose
    help text says so.
    """
    with np.load(path, allow_pickle=False) as blob:
        names = sorted(blob.files)
        for want in ("s1_true", "s2_true"):
            if want not in names:
                raise ValueError("%s: no '%s'; it carries %s"
                                 % (path, want, ", ".join(names)))
        s1 = np.asarray(blob["s1_true"]).astype(np.int64)
        s2 = np.asarray(blob["s2_true"]).astype(np.int64)
        h = ""
        if "pkhash" in names:
            v = blob["pkhash"]
            h = v.item() if isinstance(v, np.ndarray) else v
            if isinstance(h, bytes):
                h = h.decode()
            h = str(h)
    return s1, s2, h


def pkhash_of(pk):
    import hashlib
    return hashlib.sha256(bytes(pk)).hexdigest()


# ---------------------------------------------------------------------------
# self-test
# ---------------------------------------------------------------------------

def _unpack_polyq_d1_reference(buf, offset, N):
    """The reference's explicit 15-bit unpacking, kept ONLY as a test oracle.

    Production code uses the generic little-endian bit reader; this transcribes
    the reference's eight-way unrolled version so the two can be compared.  A
    packing bug is otherwise invisible: every value still lands in [0, q).
    """
    out = np.zeros(N, dtype=np.int64)
    for i in range(N >> 3):
        b = buf[offset + 15 * i: offset + 15 * i + 15]
        d = 8 * i
        out[d + 0] = b[0] | ((b[1] & 0x7F) << 8)
        out[d + 1] = ((b[1] >> 7) & 0x1) | (b[2] << 1) | ((b[3] & 0x3F) << 9)
        out[d + 2] = ((b[3] >> 6) & 0x3) | (b[4] << 2) | ((b[5] & 0x1F) << 10)
        out[d + 3] = ((b[5] >> 5) & 0x7) | (b[6] << 3) | ((b[7] & 0x0F) << 11)
        out[d + 4] = ((b[7] >> 4) & 0x0F) | (b[8] << 4) | ((b[9] & 0x07) << 12)
        out[d + 5] = ((b[9] >> 3) & 0x1F) | (b[10] << 5) | ((b[11] & 0x03) << 13)
        out[d + 6] = ((b[11] >> 2) & 0x3F) | (b[12] << 6) | ((b[13] & 0x01) << 14)
        out[d + 7] = ((b[13] >> 1) & 0x7F) | (b[14] << 7)
    return out


def synthetic_key(ps, seed=20260101):
    """Build a self-consistent (public key, secret) pair for this parameter set.

    This is NOT a substitute for validating the relation against a key produced
    by the reference implementation -- it cannot be, since it constructs the key
    from the same relation the checker decodes.  Pass a real key container to
    `selftest` for that.  What it does buy, with no external dependency, is
    everything the relation is wrapped in: the packing round trip, the exactness
    of the transforms, the unit-column derivative, the solver, and above all the
    forged-certificate rejection, which needs a key whose secret we know.
    """
    rng = np.random.RandomState(seed)
    kseed = bytes(rng.randint(0, 256, size=SEEDBYTES).astype(np.uint8).tolist())
    # BOTH secret vectors are sampled ternary (eta = 1) at every level.  s2 is
    # widened to {-2,...,2} below, and only when d = 1, by folding the
    # commitment rounding residue into it -- which is the whole reason the two
    # levels have different s2 alphabets.
    s1 = rng.randint(-1, 2, size=(ps.M, ps.N)).astype(np.int64)
    s2 = rng.randint(-1, 2, size=(ps.K, ps.N)).astype(np.int64)

    A0hat = expand_A0hat(ps, kseed)
    s1hat = ntt_mod.ntt_batch(s1) % Q
    if ps.d == 0:
        s2hat = ntt_mod.ntt_batch(s2) % Q
        b = np.zeros((ps.K, ps.N), dtype=np.int64)
        for i in range(ps.K):
            acc = np.zeros(ps.N, dtype=np.int64)
            for j in range(ps.M):
                acc = (acc + _mont(A0hat[i, j] * s1hat[j])) % Q
            acc = (acc * MONT + s2hat[i]) % Q
            b[i] = (-2 * acc) % Q
    else:
        # d = 1 stores b in 15-bit fields, i.e. HALVED: the relation is
        # a + A0 s1 + s2 == 2b, so b ranges over [0, q/2) and needs one bit less
        # than a residue mod q would.  Key generation makes the relation exact by
        # folding the rounding residue back into s2 -- which is precisely why s2
        # widens from ternary to {-2,...,2} at this level (see params.py).  The
        # construction here mirrors that, because a synthetic key that did not
        # would simply overflow the packing.
        a = expand_a(ps, kseed)
        b = np.zeros((ps.K, ps.N), dtype=np.int64)
        for i in range(ps.K):
            acc = np.zeros(ps.N, dtype=np.int64)
            for j in range(ps.M):
                acc = acc + _mont(A0hat[i, j] * s1hat[j])
            acc = ntt_mod.invntt_batch(acc[None, :])[0]
            t = (acc + a[i] + s2[i]) % Q
            r = t % 2                                     # the rounding residue
            up = rng.randint(0, 2, size=ps.N) * r         # round odd t either way
            b[i] = (t + up) // 2                          # in [0, q/2): 15 bits
            s2[i] = s2[i] + 2 * up - r                    # fold the residue back
    return pack_pk(ps, kseed, b), s1, s2


def _inject(ps, s1, s2, nerr, rng):
    """Flip `nerr` coefficients to other legal values.  Returns (s1e, s2e, coords)."""
    e1, e2 = s1.copy(), s2.copy()
    coords = []
    while len(coords) < nerr:
        ch = "s1" if rng.rand() < ps.M / float(ps.M + ps.K) else "s2"
        j = rng.randint(ps.M if ch == "s1" else ps.K)
        p = rng.randint(ps.N)
        if (ch, j, p) in coords:
            continue
        coords.append((ch, j, p))
        tgt, clip = (e1, ps.s1_clip) if ch == "s1" else (e2, ps.s2_clip)
        new = old = tgt[j, p]
        while new == old:
            new = rng.randint(-clip, clip + 1)
        tgt[j, p] = new
    return e1, e2, coords


def _s2_column_blocks(ck, ps):
    """The K*N unit columns of the s2 coefficients, flat and as N x N blocks.

    These K*N columns are a basis of the syndrome space -- the cheapest one this
    module has.  `unit_column('s2', j, p)` is supported on syndrome row j alone
    (it is the standard basis vector itself when d = 1, and the transform of a
    single coefficient when d = 0), so the K*N x K*N matrix they form is block
    diagonal with one N x N block per row.  Every question asked of it below --
    which functional annihilates all but one of them, and what correction they
    generate for a given residual -- therefore costs an N x N solve instead of a
    (K*N)^3 elimination.  The confinement to one row is ASSERTED, not assumed:
    the whole construction rests on it, and an implementation that leaked into
    the other rows would otherwise silently produce a wrong annihilator.

    Returns (flat, blocks): flat[i] is column i of the basis, in the syndrome
    ordering (j*N + p); blocks[j][p] is that column restricted to its own row.
    """
    K, N = ps.K, ps.N
    flat = np.array([ck.unit_column("s2", j, p) for j in range(K) for p in range(N)],
                    dtype=np.int64)
    view = flat.reshape(K, N, K, N)
    off = view.copy()
    off[np.arange(K), :, np.arange(K), :] = 0
    assert not off.any(), "an s2 unit column reaches outside its own syndrome row"
    return flat, view[np.arange(K), :, np.arange(K), :]


def _forged_certificates(ck, ps, s1, s2, rng):
    """Build REAL forged certificates at the two support sizes that admit them.

    WHY THE K*N-1 RUNG HAS TO BE AIMED, AND WHAT HAPPENS IF IT IS NOT
    ----------------------------------------------------------------
    At K*N columns the support spans the entire syndrome space, so ANY candidate
    can be repaired into a vector that satisfies the public-key relation exactly;
    that case is easy to reach by accident.  One column below, the support spans
    a hyperplane, and a candidate is repairable only if its residual happens to
    lie in that hyperplane -- a 1-in-q coincidence for a candidate chosen without
    reference to the support.  So drawing a random support and a random candidate
    does NOT exercise the K*N-1 rung at all: the solver reports "no consistent
    solution", no forgery is ever built, and a test that merely asserts "nothing
    was accepted" passes without having demonstrated anything.  The residual has
    to be AIMED at the hyperplane.  That rung is not a curiosity: the level-5
    recovery this package reports sits at exactly K*N-1 columns.

    THE CONSTRUCTION
    ----------------
    Take the support to be the s2 coefficient basis minus one column c0 = (j0,p0)
    -- exactly K*N-1 columns, and none of them is one of the candidate's wrong
    coefficients, which live in s1.  Its annihilator f is the dual vector of the
    dropped column: f(col) = 0 for every column of the support and f(col_c0) = 1,
    obtained here from one N x N solve and then checked against every column of
    the basis.  A candidate differing from the true key by +1 at coefficient a
    and -1 at b has residual col_a - col_b, so it is repairable precisely when
    f(col_a) = f(col_b); two increments of the same sign need f(col_a) = -f(col_b)
    instead.  Among the M*N coefficients outside the support about |pool|^2 / q
    pairs collide that way, and any collision whose two coefficients both stay
    inside the legal alphabet yields a LEGAL candidate, wrong in two coefficients,
    that the support repairs into a syndrome-exact vector that is not a key.

    Nothing here is specific to that choice of support: every support of K*N-1
    independent columns has a one-dimensional annihilator and the same pairs.
    This one is used because its annihilator is an N x N solve rather than a
    (K*N)^3 elimination, which keeps the whole demonstration to a few seconds.

    Every failure path raises, so this rung cannot pass for want of a forgery.
    """
    K, N, M = ps.K, ps.N, ps.M
    flat, blocks = _s2_column_blocks(ck, ps)
    basis = [("s2", j, p) for j in range(K) for p in range(N)]
    pool = [("s1", j, p) for j in range(M) for p in range(N)]
    poolcols = np.array([ck.unit_column(*c) for c in pool], dtype=np.int64)

    def legal(i, delta):
        return abs(int(s1[pool[i][1], pool[i][2]]) + delta) <= ps.s1_clip

    def perturb(moves):
        c1 = np.array(s1, dtype=np.int64)
        for (i, delta) in moves:
            c1[pool[i][1], pool[i][2]] += delta
        return c1

    def basis_repair(c1, c2):
        """The correction the FULL s2 basis generates: one N x N solve per row.

        The basis is square and invertible, so this correction is unique; the
        support one column short admits a correction if and only if this one
        happens to vanish on the dropped column, and then the two coincide.
        """
        tgt = (-ck.residual(c1, c2)) % Q
        x = np.zeros((K, N), dtype=np.int64)
        for j in range(K):
            xj = gf_solve(blocks[j].T, tgt[j])
            assert xj is not None, "the s2 unit columns do not span the syndrome space"
            x[j] = xj
        return x

    # Aim.  The dropped column fixes the annihilator, so if one draw offers no
    # legal pair the next costs only an N x N solve and one matrix-vector
    # product -- cheap enough to retry rather than to fail on.
    aimed = None
    for _ in range(16):
        j0, p0 = int(rng.randint(K)), int(rng.randint(N))
        rhs = np.zeros(N, dtype=np.int64)
        rhs[p0] = 1
        frow = gf_solve(blocks[j0], rhs)
        if frow is None:
            continue
        f = np.zeros((K, N), dtype=np.int64)
        f[j0] = frow
        f = f.reshape(-1)
        vals = (poolcols @ f) % Q
        byval = {}
        for i, v in enumerate(vals):
            byval.setdefault(int(v), []).append(i)
        pairs = []
        for i, v in enumerate(vals):
            v = int(v)
            # f(col_a) - f(col_b) = 0 -> +1 at a and -1 at b (or both reversed);
            # f(col_a) + f(col_b) = 0 -> +1 at both (or -1 at both).
            for (cls, da, db) in ((v, 1, -1), ((-v) % Q, 1, 1)):
                for k in byval.get(cls, ()):
                    if k <= i:
                        continue
                    for (sa, sb) in ((da, db), (-da, -db)):
                        if legal(i, sa) and legal(k, sb):
                            pairs.append((i, k, sa, sb))
                            break
        if pairs:
            aimed = (j0, p0, f, vals, pairs)
            break
    assert aimed is not None, (
        "no aimed two-coefficient candidate could be built, so the K*N-1 rung "
        "would pass without a forgery having existed -- exactly the vacuous "
        "outcome this case exists to rule out")
    j0, p0, f, vals, pairs = aimed

    # f really is the annihilator of the K*N-1 support: zero on every column of
    # it, one on the dropped column.  Checked against the columns themselves.
    want = np.zeros(K * N, dtype=np.int64)
    want[j0 * N + p0] = 1
    assert np.array_equal((flat @ f) % Q, want), \
        "the computed functional does not annihilate the K*N-1 support"

    short = [c for c in basis if c != ("s2", j0, p0)]
    assert len(short) == ps.neq - 1, "the K*N-1 support is not K*N-1 columns"

    # ---- rung K*N-1: an aimed candidate IS repairable, and illegal ----------
    ia, ib, da, db = pairs[0]
    cand1 = perturb([(ia, da), (ib, db)])
    assert in_alphabet(ps, cand1, s2), "the aimed candidate is not itself a legal key"
    zc = ck.pk_zero(cand1, s2)
    assert zc < 1.0, "the aimed candidate already satisfies the public relation"
    x = basis_repair(cand1, s2)
    assert int(x[j0, p0]) == 0, \
        "the aimed residual missed the hyperplane; no forgery exists on this support"
    forged2 = s2 + centered(x)
    zf = ck.pk_zero(cand1, forged2)
    assert zf == 1.0, "the repair does not satisfy the public relation; nothing was forged"
    nout = int(np.sum(np.abs(cand1) > ps.s1_clip) + np.sum(np.abs(forged2) > ps.s2_clip))
    assert nout > 0, "the repair is a legal key: a second preimage, not a forgery"
    assert not is_certificate(ck, ps, cand1, forged2), \
        "the success criterion accepted the forged vector"
    agree = int(np.sum(cand1 == s1) + np.sum(forged2 == s2))
    got1, _, gotz = solve_syndrome(ck, ps, cand1, s2, short)
    assert got1 is None and gotz is None, (
        "FALSE CERTIFICATE: a %d-column support repaired a candidate into an "
        "illegal vector and solve_syndrome returned it (pk_zero=%s)"
        % (len(short), gotz))

    # ---- the control: an UNAIMED candidate is merely inconsistent there -----
    # This is what a randomly drawn candidate does at this rung, and it is why
    # "the solver returned nothing" is not evidence of anything by itself.
    iu = next((i for i in range(len(pool)) if legal(i, 1)), None)
    ku = None if iu is None else next(
        (k for k in range(len(pool))
         if k != iu and legal(k, -1) and int(vals[k]) != int(vals[iu])), None)
    assert ku is not None, "no unaimed two-coefficient candidate could be built"
    unaimed1 = perturb([(iu, 1), (ku, -1)])
    xu = basis_repair(unaimed1, s2)
    assert int(xu[j0, p0]) != 0, "the unaimed candidate was aimed after all"
    miss1, _, missz = solve_syndrome(ck, ps, unaimed1, s2, short)
    assert miss1 is None and missz is None, (
        "an unaimed candidate was repaired on a K*N-1 support (pk_zero=%s), which "
        "contradicts the dropped column carrying a nonzero component" % (missz,))

    # ---- rung K*N: the full basis repairs the unaimed candidate too ---------
    forgedu2 = s2 + centered(xu)
    zu = ck.pk_zero(unaimed1, forgedu2)
    assert zu == 1.0, "the full basis failed to repair a candidate; nothing was forged"
    nout_u = int(np.sum(np.abs(unaimed1) > ps.s1_clip)
                 + np.sum(np.abs(forgedu2) > ps.s2_clip))
    assert nout_u > 0, "the repair is a legal key: a second preimage, not a forgery"
    assert not is_certificate(ck, ps, unaimed1, forgedu2), \
        "the success criterion accepted the forged vector"
    got2, _, gotz2 = solve_syndrome(ck, ps, unaimed1, s2, basis)
    assert got2 is None and gotz2 is None, (
        "FALSE CERTIFICATE: a %d-column support repaired a candidate into an "
        "illegal vector and solve_syndrome returned it (pk_zero=%s)"
        % (len(basis), gotz2))

    return {"pairs": len(pairs), "cand_pk_zero": zc, "pk_zero": zf, "outside": nout,
            "agree": agree, "pk_zero_top": zu, "outside_top": nout_u}


def _check_level(ps, meta_path=None, nerr=12, seed=12345, forge=True, verbose=True):
    rng = np.random.RandomState(seed)
    if meta_path:
        ps, pk, s1, s2 = read_meta(meta_path)
        origin = "reference key container %s" % os.path.basename(meta_path)
    else:
        pk, s1, s2 = synthetic_key(ps, seed)
        origin = "self-consistent synthetic key"
    ck = make_checker(ps, pk)
    say = (lambda *a: print(*a)) if verbose else (lambda *a: None)
    say("  [%s] %s, d=%d, %d unknowns, %d equations"
        % (ps.name, origin, ps.d, ps.ntot, ps.neq))

    # 1. The relation holds exactly on the true key, and the packing round trip
    #    is bit-exact (a packing bug is otherwise invisible: every value still
    #    lands in [0, q)).
    seed_b, b = unpack_pk(ps, pk)
    assert pack_pk(ps, seed_b, b) == bytes(pk), "public-key packing is not a round trip"
    if ps.d == 1:
        ref = np.vstack([_unpack_polyq_d1_reference(bytes(pk),
                                                    SEEDBYTES + i * ps.polyq_packedbytes,
                                                    ps.N)
                         for i in range(ps.K)])
        assert np.array_equal(ref, b), "generic bit reader disagrees with the reference layout"
    z = ck.pk_zero(s1, s2)
    res = ck.residual(s1, s2)
    assert z == 1.0, ("the d=%d public-key relation does not hold on the true key "
                      "(pk_zero=%.6f, max|residual|=%d)" % (ps.d, z, np.abs(res).max()))
    say("      true key: pk_zero=1.000000, max|residual|=0")

    # 2. A wrong key does not satisfy it.
    bad1 = s1.copy()
    bad1[0, 0] = bad1[0, 0] + 1 if bad1[0, 0] < ps.s1_clip else -ps.s1_clip
    assert ck.pk_zero(bad1, s2) < 1.0, "the checker cannot tell a wrong key from the right one"

    # 3. The unit columns really are the derivative of the residual.  If they
    #    were not, the solver would still return something -- just the wrong
    #    correction -- so this is checked directly rather than inferred.
    base = ck.residual(s1, s2).reshape(-1) % Q
    for (ch, j, p) in (("s1", 0, 0), ("s1", ps.M - 1, ps.N - 1), ("s2", 0, 5),
                       ("s2", ps.K - 1, ps.N - 2)):
        t1, t2 = s1.copy(), s2.copy()
        (t1 if ch == "s1" else t2)[j, p] += 1
        got = (ck.residual(t1, t2).reshape(-1) - base) % Q
        assert np.array_equal(got, ck.unit_column(ch, j, p)), \
            "unit_column(%s,%d,%d) is not the residual derivative" % (ch, j, p)
    say("      unit columns match the residual derivative")

    # 4. Injected errors are corrected exactly on a covering support.
    e1, e2, coords = _inject(ps, s1, s2, nerr, rng)
    support = list(coords)
    while len(support) < nerr * 4:
        cand = ("s1", rng.randint(ps.M), rng.randint(ps.N))
        if cand not in support:
            support.append(cand)
    s1c, s2c, zz = solve_syndrome(ck, ps, e1, e2, support)
    exact = bool(np.array_equal(s1c, s1) and np.array_equal(s2c, s2))
    assert zz == 1.0 and exact, "the solver failed on a support containing every error"
    assert is_certificate(ck, ps, s1c, s2c)
    say("      %d injected errors corrected exactly on a %d-column support"
        % (nerr, len(support)))

    # 5. A support that MISSES one error must not report success.
    miss = [c for c in support if c != coords[0]]
    _, _, zm = solve_syndrome(ck, ps, e1, e2, miss)
    assert zm is None or zm < 1.0, "the solver claimed success on an incomplete support"
    say("      an incomplete support does not report success")

    # 6. THE FORGED CERTIFICATE, at both rungs that admit one.  Case 5 lives in
    #    the wildly over-determined regime, where a wrong support is simply
    #    inconsistent.  The dangerous regime is the opposite one: a support at or
    #    just below K*N columns spans the whole syndrome space, or all but one
    #    direction of it, so the solver can "correct" a candidate that contains
    #    NONE of the real errors into a vector that satisfies the public relation
    #    exactly.  Without the alphabet half of the criterion that is a full false
    #    recovery.  BOTH rungs here build a real forgery and have it rejected; see
    #    `_forged_certificates` for why the lower rung has to be aimed at the
    #    support, and why a random draw there proves nothing.
    if forge:
        rep = _forged_certificates(ck, ps, s1, s2, rng)
        say("      K*N-1=%d columns: an aimed candidate (legal, two coefficients off "
            "by one;" % (ps.neq - 1))
        say("        1 of %d usable pairs, its own pk_zero=%.4f) repairs to "
            "pk_zero=%.4f with %d coefficients"
            % (rep["pairs"], rep["cand_pk_zero"], rep["pk_zero"], rep["outside"]))
        say("        outside the legal alphabet, agreeing with the true key in "
            "%d/%d -- REJECTED" % (rep["agree"], ps.ntot))
        say("      K*N=%d columns: the same candidate unaimed -- inconsistent one rung "
            "down --" % ps.neq)
        say("        repairs to pk_zero=%.4f with %d coefficients outside the legal "
            "alphabet -- REJECTED" % (rep["pk_zero_top"], rep["outside_top"]))
    return 0


def selftest(meta_path=None, levels=None, forge=True, verbose=True):
    """Prove both recovery paths, the certificate, and the forgery it blocks.

    With no argument this runs on self-consistent synthetic keys for one d=1 and
    one d=0 parameter set.  Given a key container produced by the reference
    implementation, it additionally validates the public-key relation itself
    against that key -- the one claim a synthetic key cannot support.

    THE FORGED CERTIFICATE IS BUILT AT BOTH RUNGS THAT ADMIT ONE.
    At K*N columns the support spans the syndrome space; at K*N-1 it spans a
    hyperplane and only a candidate whose residual is aimed into that hyperplane
    can be repaired.  Both cases are constructed here, both come out with
    pk_zero exactly 1.0 on a vector that is not a key, and both are rejected on
    the alphabet.  Neither rung can pass for want of a forgery: failing to build
    one is a failure of the test.

    THE ALPHABET DISTINCTION IS DEMONSTRATED HERE, NOT ASSERTED.
    The success criterion tests membership in the legal alphabet, so the two
    parameter families have to be told apart correctly or the criterion either
    rejects a real key or accepts an illegal vector.  At d = 0 both secret
    vectors are uniform ternary.  At d = 1 the packed b is a 15-bit field
    holding a halved quantity, so key generation folds the commitment rounding
    residue back into s2 and widens it from {-1,0,1} to {-2,...,2}.

    That widening was derived here from the packing arithmetic, and it is
    corroborated independently by a recovered key from the campaign, whose 768
    coefficients of s1 all lie in {-1,0,1} and whose 512 coefficients of s2 all
    lie in {-2,...,2}.  Two derivations, one structural and one empirical,
    agreeing.  Because this self-test exercises BOTH alphabets, running it
    demonstrates the distinction rather than taking it on trust.
    """
    if verbose:
        print("pk selftest: %s" % SUCCESS_CRITERION)
    if meta_path:
        _check_level(None, meta_path=meta_path, forge=forge, verbose=verbose)
    else:
        for ps in (levels or (params_mod.HAETAE120, params_mod.HAETAE260)):
            _check_level(ps, forge=forge, verbose=verbose)
    if verbose:
        print("pk selftest OK")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "selftest":
        rest = args[1:]
        quick = "--quick" in rest
        rest = [a for a in rest if not a.startswith("--")]
        raise SystemExit(selftest(rest[0] if rest else None, forge=not quick))
    sys.stderr.write("usage: pk.py selftest [key.meta] [--quick]\n")
    raise SystemExit(1)
