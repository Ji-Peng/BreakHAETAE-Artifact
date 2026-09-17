"""Aggregate-and-analyse half of a passive key-recovery pipeline for HAETAE.

The collector produces one minimal record per observed signature.  This package
turns an arbitrarily large, arbitrarily distributed stream of those records into
a key recovery with a publicly verifiable certificate:

    accumulator  streams records into additive SUFFICIENT STATISTICS of the
                 centred, PILOT-weighted regression, stamped with the public-key
                 hash and the half-open message band it consumed
    alloc        carves the uint64 message space into bands that cannot overlap
                 by construction, because signing is deterministic and a
                 duplicated band biases rather than averages out
    stats        loads, verifies and sums those statistics, enforcing one key,
                 one parameter set, and disjoint bands -- all as hard aborts
    aggregate    sums many parts into one without discarding their bands
    estimate     forms the centred estimate, calibrates its gain, and reports
                 the public forecasts (sigma/A, the predicted error count) and
                 the monitoring ones (correlation, T0, true error count)
    pk           decodes the residual SYNDROME against the public key and
                 decides the CERTIFICATE
    merge        the driver: sum, verify, estimate, log, attempt the ENDGAME
    verify       the certificate CHECKER: one public key and one candidate
                 secret vector, both halves of the criterion printed
                 SEPARATELY, and a negative control that must reject a
                 corrupted candidate before PASS is reported
    params       the three HAETAE parameter sets; everything else is
                 parameterised by one of them and hard-codes no dimension
    ntt          the float transform the estimator works in, and the exact
                 GF(q) transform the endgame needs

Two properties are worth stating once, because everything here is arranged
around them:

  * The recovery decision is PUBLIC.  Readouts are printed on three lines, and
    the line a quantity appears on is decided by what that quantity needs in
    order to exist: PUBLIC for the transcript and the public key alone,
    DIAGNOSTIC for anything formed against the signer's branch bit, which never
    reaches the transcript, and MONITORING for anything needing the secret key.
    Only the first is attacker-computable; the other two exist so a run can be
    watched and plotted, and nothing in the recovery path consults them.

  * Success is a conjunction.  It is declared only when pk_zero == 1.0 AND every
    recovered coefficient lies in the legal alphabet.  The second half is not
    decoration: once the enumerated support spans the K*N syndrome columns, the
    solver can produce a vector that satisfies the public-key relation exactly
    while containing none of the real errors.  See `pk.solve_syndrome`.

Dependencies: numpy (>= 1.19, < 3; see requirements.txt at the artifact
root, and analysis/_numpy_req.py, which enforces the lower bound at import
time), and Python 3.8 or newer.  Nothing else.
"""

# The numpy floor.  This line covers `import analysis...`; every module here
# that imports numpy also imports _numpy_req directly, because the artifact's
# own commands run these files as SCRIPTS and a script run never executes this
# __init__.  A guard placed only here would never fire.
from . import _numpy_req  # noqa: F401,E402

# Unchanged on purpose: the analytic checks (fold, fold_balanced, compactness)
# are entry points run as scripts, not part of the pipeline surface, and listing
# them here would make `from analysis import *` import and execute them.
__all__ = ["params", "ntt", "alloc", "accumulator", "stats", "aggregate",
           "estimate", "pk", "merge", "verify"]

__version__ = "1.0"
