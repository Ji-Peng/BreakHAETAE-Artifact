"""Parameter sets for the three HAETAE security levels.

Every other module in this package is parameterised by one `ParamSet`; nothing
downstream hard-codes a dimension.  A statistics file records (N, K, L, M) in
its header, so an analysis run recovers its parameter set from the data rather
than being told what to assume -- which is also what lets the aggregation
invariant "one parameter set" (see `stats.py`) name the mismatch instead of
merely failing on a shape.

The three sets, as defined by the reference implementation's `params.h`:

    name         mode   N    K   L   M=L-1   d   alpha_hint   pk bytes   record
    HAETAE-120     2   256   2   4     3     1      512          992      7172 B
    HAETAE-180     3   256   3   6     5     1      512         1472     10244 B
    HAETAE-260     5   256   4   7     6     0      256         2080     12292 B

`d` is the commitment-rounding parameter, and it is the single structural
difference that matters to this package, in two places:

  * The public-key equation, hence the syndrome the endgame decodes.  At d=1 the
    verification relation carries a rounding polynomial and the packed key is a
    coefficient-domain quantity; at d=0 there is no rounding polynomial and the
    packed key IS the syndrome, already in the transform domain.  See `pk.py`.

  * The secret alphabet of s2.  At d=1, key generation subtracts the commitment
    rounding residue from s2, which widens it from the sampled ternary set to
    {-2,...,2} with a centred-binomial shape.  At d=0 that subtraction does not
    happen and s2 stays exactly as sampled, uniform on {-1,0,1}.  The reference
    packing sizes confirm this independently of any measurement: s2 is packed in
    3 bits per coefficient when d=1 and 2 bits when d=0.

Both consequences are load-bearing.  Rounding a d=0 estimate into the wider
alphabet would let noise manufacture values that are not merely wrong but
illegal, and the certificate in `pk.py` would then be asked to reject keys that
the calibration itself created.  s1 is uniform on {-1,0,1} at every level.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

if __package__:                         # the numpy floor; see analysis/_numpy_req.py
    from . import _numpy_req            # noqa: F401  (checks at import time)
else:                                   # run as a script: siblings are on sys.path
    import _numpy_req                   # noqa: F401

# Shared by all three levels (params.h defines these outside the mode branch).
Q = 64513
SEEDBYTES = 32
N_DEFAULT = 256

# Secret alphabets.  s1 is uniform ternary at every level (eta = 1).
TERNARY_LEVELS: Tuple[float, ...] = (-1.0, 0.0, 1.0)
TERNARY_PRIOR: Tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

# s2 when d = 1: centred binomial with eta = 2, i.e. the binomial row over 16.
# Written out rather than derived, so this file has no dependency on the Python
# version's combinatorics helpers.
BINOMIAL2_LEVELS: Tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0)
BINOMIAL2_PRIOR: Tuple[float, ...] = (1 / 16.0, 4 / 16.0, 6 / 16.0, 4 / 16.0, 1 / 16.0)


@dataclass(frozen=True, eq=False)
class ParamSet:
    """One HAETAE parameter set, plus everything this package derives from it."""

    mode: int
    name: str
    N: int
    K: int
    L: int
    d: int
    tau: int
    alpha_hint: int
    polyq_packedbytes: int
    # The two rejection radii and the nominal repetition rate, as printed in the
    # paper's parameter table.  They are not used by the recovery pipeline; they
    # exist so that `analysis/compactness.py` recomputes the geometric thresholds
    # from constants that live in ONE place, rather than transcribing them.
    B0: float
    B1: float
    M_rep: float
    q: int = Q
    seedbytes: int = SEEDBYTES

    # ---- dimensions -------------------------------------------------------
    @property
    def M(self) -> int:
        """Number of secret polynomials in s1.  The reference sets M = L - 1."""
        return self.L - 1

    @property
    def dims(self) -> Tuple[int, int, int, int]:
        """(N, K, L, M) -- the tuple carried in every statistics file header."""
        return (self.N, self.K, self.L, self.M)

    @property
    def nch(self) -> int:
        """Estimator channels: the L response polynomials plus the K hint ones."""
        return self.L + self.K

    @property
    def LN(self) -> int:
        return self.L * self.N

    @property
    def D(self) -> int:
        """Ambient real dimension of the mask/response vector, (K + l) * N.

        The response carries l = L polynomials and the hint half carries K, so
        the hyperball of the compactness model lives in R^{(K+L)N}: 1536, 2304
        and 2816 at the three levels.  Derived, not transcribed.
        """
        return (self.K + self.L) * self.N

    @property
    def ntot(self) -> int:
        """Secret coefficients to recover: (M + K) * N."""
        return (self.M + self.K) * self.N

    @property
    def neq(self) -> int:
        """Syndrome equations available to the endgame: K * N.

        This is the structural ceiling on the support the solver may enumerate.
        Once the support reaches this many columns it spans the whole syndrome
        space and a solution exists for any residual -- see the certificate
        argument in `pk.py`.
        """
        return self.K * self.N

    # ---- serialised sizes -------------------------------------------------
    @property
    def pk_bytes(self) -> int:
        """Packed public key: a 32-byte seed plus K packed polynomials."""
        return self.seedbytes + self.K * self.polyq_packedbytes

    @property
    def record_int32(self) -> int:
        """One collector record: z1 [L,N] | z2 [K,N] | c [N] | branch bit."""
        return (self.L + self.K + 1) * self.N + 1

    @property
    def record_bytes(self) -> int:
        return 4 * self.record_int32

    # ---- secret alphabets -------------------------------------------------
    @property
    def s1_levels(self) -> np.ndarray:
        return np.array(TERNARY_LEVELS)

    @property
    def s1_prior(self) -> np.ndarray:
        return np.array(TERNARY_PRIOR)

    @property
    def s2_levels(self) -> np.ndarray:
        return np.array(BINOMIAL2_LEVELS if self.d == 1 else TERNARY_LEVELS)

    @property
    def s2_prior(self) -> np.ndarray:
        return np.array(BINOMIAL2_PRIOR if self.d == 1 else TERNARY_PRIOR)

    @property
    def s1_clip(self) -> int:
        return 1

    @property
    def s2_clip(self) -> int:
        """Largest legal |s2| coefficient: 2 when d = 1, 1 when d = 0."""
        return 2 if self.d == 1 else 1

    def describe(self) -> str:
        return ("%s (mode %d): N=%d K=%d L=%d M=%d d=%d  "
                "%d secret coefficients, %d syndrome equations, "
                "pk %d B, record %d B"
                % (self.name, self.mode, self.N, self.K, self.L, self.M, self.d,
                   self.ntot, self.neq, self.pk_bytes, self.record_bytes))


HAETAE120 = ParamSet(mode=2, name="HAETAE-120", N=256, K=2, L=4, d=1,
                     tau=58, alpha_hint=512, polyq_packedbytes=480,
                     B0=9846.02, B1=9838.98, M_rep=6.0)
HAETAE180 = ParamSet(mode=3, name="HAETAE-180", N=256, K=3, L=6, d=1,
                     tau=80, alpha_hint=512, polyq_packedbytes=480,
                     B0=18314.98, B1=18307.70, M_rep=5.0)
HAETAE260 = ParamSet(mode=5, name="HAETAE-260", N=256, K=4, L=7, d=0,
                     tau=128, alpha_hint=256, polyq_packedbytes=512,
                     B0=22343.66, B1=22334.95, M_rep=6.0)

ALL: Tuple[ParamSet, ...] = (HAETAE120, HAETAE180, HAETAE260)
BY_MODE: Dict[int, ParamSet] = dict((p.mode, p) for p in ALL)
BY_NAME: Dict[str, ParamSet] = dict((p.name, p) for p in ALL)


class ParamError(ValueError):
    """Raised when a parameter set cannot be identified, or is contradicted."""


def by_mode(mode) -> ParamSet:
    try:
        return BY_MODE[int(mode)]
    except (KeyError, TypeError, ValueError):
        raise ParamError("unknown parameter mode %r; known: %s"
                         % (mode, sorted(BY_MODE)))


def by_name(name) -> ParamSet:
    if name in BY_NAME:
        return BY_NAME[name]
    raise ParamError("unknown parameter set %r; known: %s"
                     % (name, sorted(BY_NAME)))


def by_dims(N, K, L, M=None) -> ParamSet:
    """Identify the parameter set from a statistics file header.

    M is checked when supplied rather than trusted, because a header that
    carries an M inconsistent with L is a header from something other than this
    package and must not be summed into anything.
    """
    N, K, L = int(N), int(K), int(L)
    for p in ALL:
        if (p.N, p.K, p.L) == (N, K, L):
            if M is not None and int(M) != p.M:
                raise ParamError(
                    "header says N=%d K=%d L=%d M=%d, but %s has M=%d; the "
                    "header is internally inconsistent"
                    % (N, K, L, int(M), p.name, p.M))
            return p
    raise ParamError(
        "no HAETAE parameter set has N=%d K=%d L=%d; known: %s"
        % (N, K, L, ", ".join("%s(N=%d,K=%d,L=%d)" % (p.name, p.N, p.K, p.L)
                              for p in ALL)))


def by_pk_bytes(nbytes) -> ParamSet:
    """Identify the parameter set from a packed public key's length.

    The three lengths (992, 1472, 2080) are distinct, so a raw key file needs no
    other label.
    """
    nbytes = int(nbytes)
    hits = [p for p in ALL if p.pk_bytes == nbytes]
    if len(hits) == 1:
        return hits[0]
    raise ParamError(
        "no HAETAE parameter set has a %d-byte public key; known: %s"
        % (nbytes, ", ".join("%s(%d B)" % (p.name, p.pk_bytes) for p in ALL)))


def by_record_bytes(nbytes) -> ParamSet:
    """Identify the parameter set from a collector record's length."""
    nbytes = int(nbytes)
    hits = [p for p in ALL if p.record_bytes == nbytes]
    if len(hits) == 1:
        return hits[0]
    raise ParamError(
        "no HAETAE parameter set has a %d-byte record; known: %s"
        % (nbytes, ", ".join("%s(%d B)" % (p.name, p.record_bytes) for p in ALL)))


def resolve(spec) -> ParamSet:
    """Accept a ParamSet, a mode number, or a level name, and return a ParamSet."""
    if isinstance(spec, ParamSet):
        return spec
    if isinstance(spec, str):
        if spec in BY_NAME:
            return BY_NAME[spec]
        if spec.isdigit():
            return by_mode(int(spec))
        raise ParamError("cannot resolve parameter set %r" % (spec,))
    return by_mode(spec)


if __name__ == "__main__":
    for _p in ALL:
        print(_p.describe())
        print("    s1 in %s, s2 in %s"
              % (list(_p.s1_levels.astype(int)), list(_p.s2_levels.astype(int))))
