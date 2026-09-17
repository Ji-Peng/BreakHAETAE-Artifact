"""The two transforms this package needs, and why they are different objects.

1. A floating-point negacyclic FFT (`psi`, `fwd`, `inv`).  The estimator works
   in the transform domain because the pilot-weighted per-signature outer
   product is diagonal there: the sufficient statistics are accumulated as
   W_t[j,k] = zhat_t[j,k] * conj(chat_t[k]), which is N independent scalar
   regressions instead of one N-by-N convolution.  Accuracy requirements are
   modest -- these are averages over 10^11 signatures -- but the accumulator and
   the merger MUST use this same implementation, because a distributed run is
   only summable if every node computed the same statistic.

2. An exact integer transform over GF(q) in Montgomery form (`ntt_batch`,
   `invntt_batch`), matching the reference implementation coefficient for
   coefficient.  The endgame is exact linear algebra over GF(q); a
   floating-point transform is useless there.  The matrix A is sampled directly
   in this domain by the reference key generation, so the checker has to speak
   it natively.

Keeping both here rather than duplicating either one is deliberate: the two
recovery paths (d=0 and d=1) used to carry private copies of the integer
transform, and a transform that is subtly wrong still "looks like it runs".

THE ZETA TABLE IS READ, NOT TRANSCRIBED
---------------------------------------
The 256 twiddle constants are in Montgomery form and in the transform's own
bit-reversed order.  Copying them by hand is exactly the sort of thing that
produces a checker which passes casual inspection and computes the wrong map, so
they are parsed out of the reference source instead, keeping one source of
truth.  The table is identical for all three parameter sets (same q, same N), so
any of the reference trees will do.

Set HPA_REF to the reference tree, or HPA_NTT_C directly to an ntt.c, if the
default search does not find it.
"""

import os
import re

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

# ---------------------------------------------------------------------------
# 1. Floating-point negacyclic FFT, used by the accumulator and the estimator.
# ---------------------------------------------------------------------------


def psi(n):
    """Half-twist factors turning a cyclic FFT into a negacyclic one."""
    return np.exp(1j * np.pi * np.arange(n) / n)


def fwd(a, tw):
    """Forward negacyclic transform along the last axis."""
    return np.fft.fft(a * tw, axis=-1)


def inv(ahat, tw):
    """Inverse negacyclic transform along the last axis (real part)."""
    return np.real(np.fft.ifft(ahat, axis=-1) / tw)


# Long-form aliases, so call sites read the same as the paper's notation.
ntt_psi = psi
ntt_fwd = fwd
ntt_inv = inv


# ---------------------------------------------------------------------------
# 2. Exact GF(q) transform in Montgomery form, used by the syndrome checker.
# ---------------------------------------------------------------------------

Q = 64513
QINV = 940508161            # -q^{-1} mod 2^32, as used by montgomery_reduce
MONT = (1 << 32) % Q        # R mod q
INVNTT_F = -29720           # the reference inverse transform's final scaling

_ZETAS = None


_ART = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _portable(path):
    """Render a search path without the machine it was searched on.

    The failure below is a transcript people paste into bug reports and
    appendices, and absolute paths from the runner's machine carry a username
    and a directory layout that have nothing to do with the failure.  Anchoring
    every path at the artifact root keeps the diagnostic (WHERE it looked,
    relative to the tree) and drops the part that is nobody's business.
    """
    try:
        rel = os.path.relpath(path, _ART)
    except ValueError:                   # different drive on Windows
        return "<elsewhere>/" + os.path.basename(path)
    return "<artifact>/" + rel.replace(os.sep, "/")


def _search_roots():
    """The reference trees to look under, in order, with where each came from."""
    roots = []
    ref = os.environ.get("HPA_REF", "")
    if ref:
        roots.append((ref, "HPA_REF"))
    here = os.path.dirname(os.path.abspath(__file__))
    for up in range(0, 4):
        roots.append((os.path.abspath(os.path.join(here, *([".."] * up),
                                                   "third_party", "haetae-ref")),
                      "default"))
    return roots


def _search_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    out = [os.environ.get("HPA_NTT_C", "")]
    for root, _origin in _search_roots():
        if not root:
            continue
        for sub in ("HAETAE5", "HAETAE3", "HAETAE2", ""):
            for impl in ("clean", "avx2", ""):
                out.append(os.path.join(root, sub, impl, "ntt.c"))
    out.append(os.path.join(here, "ntt.c"))       # a copy dropped alongside
    return [p for p in out if p]


def load_zetas(path=None):
    """Parse the reference zeta table.  Cached; safe to call repeatedly."""
    global _ZETAS
    if _ZETAS is not None and path is None:
        return _ZETAS
    for cand in ([path] if path else _search_paths()):
        if not cand or not os.path.exists(cand):
            continue
        with open(cand) as fh:
            text = fh.read()
        body = re.search(r"static const int32_t zetas\[N\] = \{(.*?)\};", text, re.S)
        if not body:
            continue
        z = [int(x) for x in re.findall(r"-?\d+", body.group(1))]
        if len(z) == 256:
            arr = np.array(z, dtype=np.int64)
            if path is None:
                _ZETAS = arr
            return arr
    # The fix comes first and the diagnostic second: this message is the one a
    # reviewer meets on a tree that has never run `make reference`, and it is
    # the one that gets pasted somewhere.  Paths are rendered relative to the
    # artifact root -- see _portable -- so pasting it does not also publish the
    # runner's home directory.  The roots are listed rather than all 49
    # candidate filenames, because the candidates are the same nine names under
    # each root and the list was long enough to bury the fix.
    roots = []
    for root, origin in _search_roots():
        tag = "" if origin == "default" else "   (from %s)" % origin
        line = "    %s%s" % (_portable(root), tag)
        if line not in roots:
            roots.append(line)
    hint = os.environ.get("HPA_NTT_C", "")
    raise RuntimeError(
        "cannot locate the reference zeta table (ntt.c in the HAETAE "
        "reference tree).\n"
        "  Fix it with:  make reference      (one pinned clone, no compiler)\n"
        "  or set HPA_REF to an existing reference tree,\n"
        "  or set HPA_NTT_C to a reference ntt.c directly.\n"
        "  Looked for {HAETAE5,HAETAE3,HAETAE2,.}/{clean,avx2,.}/ntt.c under:\n"
        + "\n".join(roots)
        + ("\n    and at HPA_NTT_C = %s" % _portable(hint) if hint else "")
        + "\n    and at <artifact>/analysis/ntt.c")


def montgomery_reduce_vec(a):
    """Vectorised montgomery_reduce on an int64 array: returns a * R^-1 mod q.

    Exact modulo q for any int64 input -- the value returned differs from
    a * R^-1 by a multiple of q, never by anything else -- which is why callers
    may reduce their inputs mod q first without changing any result.
    """
    a = np.asarray(a, dtype=np.int64)
    a_lo = a.astype(np.int32).astype(np.int64)
    t = (a_lo * QINV).astype(np.int32).astype(np.int64)
    return (a - t * Q) >> 32


def ntt_batch(A):
    """Forward reference transform on (B, N) int64, matching the reference C."""
    out = np.asarray(A, dtype=np.int64).copy()
    if out.ndim == 1:
        out = out[None, :]
    zetas = load_zetas()
    _, n = out.shape
    k = 0
    length = n >> 1
    while length > 0:
        start = 0
        while start < n:
            k += 1
            zeta = int(zetas[k])
            j = np.arange(start, start + length)
            t = montgomery_reduce_vec(zeta * out[:, j + length])
            u = out[:, j]
            out[:, j + length] = u - t
            out[:, j] = u + t
            start += 2 * length
        length >>= 1
    return out


def invntt_batch(A):
    """Inverse reference transform on (B, N) int64 (leaves Montgomery form)."""
    out = np.asarray(A, dtype=np.int64).copy()
    if out.ndim == 1:
        out = out[None, :]
    zetas = load_zetas()
    _, n = out.shape
    k = n
    length = 1
    while length < n:
        start = 0
        while start < n:
            k -= 1
            zeta = int(-zetas[k])
            j = np.arange(start, start + length)
            t = out[:, j].copy()
            u = out[:, j + length].copy()
            out[:, j] = t + u
            out[:, j + length] = montgomery_reduce_vec(zeta * (t - u))
            start += 2 * length
        length <<= 1
    return montgomery_reduce_vec(INVNTT_F * out)


def centered(x, q=Q):
    """Representatives in (-q/2, q/2], the form the endgame reports errors in."""
    y = np.mod(np.asarray(x, dtype=np.int64), q)
    return np.where(y > q // 2, y - q, y)


def negacyclic_convolve(a, b, q=Q):
    """Schoolbook negacyclic product mod q, independent of the transform above.

    Used only by the self-tests: it is the thing the transform is checked
    against, so it deliberately shares no code with it.
    """
    a = np.asarray(a, dtype=np.int64) % q
    b = np.asarray(b, dtype=np.int64) % q
    n = a.shape[-1]
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if a[i] == 0:
            continue
        j = np.arange(n)
        idx = (i + j) % n
        sign = np.where(i + j >= n, -1, 1)       # x^n = -1
        out[idx] = (out[idx] + sign * a[i] * b[j]) % q
    return out % q


def unit_vectors_hat(n):
    """Rows of ntt(e_p) mod q: the transform-domain shape of a unit error."""
    return ntt_batch(np.eye(n, dtype=np.int64)) % Q
