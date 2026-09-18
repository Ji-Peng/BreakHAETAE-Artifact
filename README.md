# Artifact: a passive first-order leakage attack on bimodal Fiat-Shamir-with-aborts

This artifact accompanies the paper. It provides structural quantizer diagnostics, summaries of supplied pilot profiles, and a working **collect -> aggregate -> analyse** pipeline: the instrumented signature collector (AVX2 by default, with a CUDA implementation), the streaming accumulator that reduces signatures to sufficient statistics, and the analysis that turns those statistics into the paper's quantities and runs the endgame.

Nothing here needs a cluster, a scheduler, or network storage. Everything runs on one multi-core machine. The only network access is `make reference`, which clones two pinned upstream trees -- the HAETAE reference implementation, and the ML-DSA one used by a single cross-check arm -- and verifies both against their pins.

## The smallest checkable path

Four checks, each running on inputs this artifact ships. No compiler, no cluster, no account anywhere.

```bash
make fold          # exhaustive fold enumeration: 0/0/0 for ML-DSA, 756/756/1512 for HAETAE
make audit         # structural diagnostics and supplied pilot-route scope
make verify-demo   # a recovery certificate checked from the public key alone, d=0 and d=1
make hashes        # the four campaign public keys against the paper's recovery table
```

and one command that runs all four in order:

```bash
make checkable
```

Three more analytic checks sit alongside them, each a few seconds:

```bash
make compactness   # the paper's geometric thresholds, recomputed from B0, B1, D, M_rep
make fold-balanced # an independent re-derivation of the fold counts, and the repaired labelling
make fold-floor    # the uniform-class floor over all 64513 rotation classes (needs cc)
```

`make compactness` recomputes every cell of the compactness table from the radii, the dimension $D = (K+\ell)N$ and the nominal repetition rate carried in `analysis/params.py`, and fails if any of them disagrees with the paper at the precision the table prints. Because part (3) of the theorem makes the closed form and the realised ratio agree by construction, that is a **transcription** check and the script says so; it verifies that the table was computed from the parameter table, not that the theorem holds. `make fold-balanced` re-derives the deployed and the repaired (F4) labelling from the paper's definitions, sharing no code with `analysis/fold.py`, and reproduces $756/756/1512$ and $0/0/0$ together with the self-dual arc widths and centres. `make fold-floor` builds one small ANSI C program and scans **every** rotation class of the uniform-width family rather than a band of them, reaching the floor $V = m$ -- $252$ at HAETAE-120 and $504$ at HAETAE-260, never zero. Each of the three prints what it checked and a `PASS`/`FAIL`, each exits `0`, `1` or `2` on the same convention as the rest of the tree, and each takes `--selftest`, which re-runs it against a deliberately wrong expected value and requires the check to go red.

`make fold`, `make audit`, `make hashes`, `make compactness` and `make fold-balanced` need only Python 3.8 and numpy. `make verify-demo` additionally needs the HAETAE tree `make reference` clones -- a pinned clone, still no compiler -- because the exact GF($q$) transform reads its twiddle table out of the reference source rather than transcribing it (`analysis/ntt.py` says why). In a tree that has never fetched the reference it exits `2` and says `CANNOT READ`, which is deliberately not the same answer as a failed check.

The pipeline is the fifth piece. It needs a C compiler and that same pinned clone:

```bash
make reference     # clone the pinned, unmodified reference implementations
make build         # build the AVX2 collector (HAETAE-260 by default)
make selftest      # prove the pipeline is wired correctly
make demo          # a small collect -> aggregate -> estimate run, minutes
make drill         # the endgame and its certificate, on synthetic instances
make demokey HPA_MODE=2 OUT=/tmp/mykey    # your own demonstration key, not ours
```

And the campaign keys, which need neither a compiler nor collection -- only `make reference` and numpy:

```bash
make campaign      # recover all four campaign keys from the shipped statistics
make campaign-B    # one at a time: A, B, C or D
```

Measured on a 14-core workstation: $15$ s for key A, $30$ s for key B, $70$ s for key C, $1$ min $56$ s for `make campaign` end to end. Each key is recovered by `analysis/merge.py` with the endgame forced, and then re-checked by `analysis/verify.py`, which is a different program, is given the public key and the candidate and nothing else, and withholds `PASS` until a corrupted candidate is rejected on the same key.

**`HPA_MODE` is sticky, because it is baked into a binary rather than passed as a flag.** `collector/bin/collector` is whatever parameter set it was last built at, and it outlives the command that built it -- so the last line above leaves a HAETAE-120 collector behind, and a target that then used it at the default HAETAE-260 would abort with `the built collector is HAETAE-120 but --mode asked for HAETAE-260`. Every `make` target that consumes the collector (`build`, `selftest`, `demo`, `drill`, `demokey`) rebuilds it for the mode it was asked for, so the sequence above is self-healing whichever order you run it in. Invoking the scripts under `collector/`, `demo.sh` or `gpu/` **by hand** is not: pass `HPA_MODE` there yourself.

One arm of `make fold` also wants `make reference`: the comparison against the reference implementations **as compiled** needs that tree, and without it the arm prints `SKIPPED` and says so rather than passing quietly.

### Say plainly what this path does not do

Three statements, without hedging, because the paper must not promise more than the artifact delivers and the artifact must not imply more than it does.

**The two keys under `data/demo/` are demonstration keys, not the four recovered keys.** They were generated fresh for this artifact by the unmodified reference implementation, they have signed nothing, and their secret halves are published on purpose because a key that exists only to exercise a checker has nothing to protect. The four campaign keys are separate, and they ship too: their public keys, their sufficient statistics, and their secret vectors, under `data/campaign/`.

**`make demo` does not recover a key and is not built to.** It runs the real pipeline at a scale that finishes in minutes, which is far too small for the correlation to be anything but near zero. Recovery of the campaign keys is a separate target, `make campaign`, and it runs on the shipped sufficient statistics rather than on collection.

**The paper's recovery table is reproduced cell for cell for one key of the four, and `make campaign` is not an attempt to do it for the other three.** That table pins, for each key, the **first** pass on which the success criterion held. For keys A, B and C every later merge overwrote the recovered candidate and the merged aggregate in place, so those exact intermediate products no longer exist; what ships for them is a later merged state, and their $\mathrm{cnt}$, $\rho$, $n_{\mathrm{err}}$ and support cells therefore differ from the table and are meant to, being readings at the shipped count of a different pass. Key D's first-certifying pass was copied to read-only storage as it was written, so for that key the shipped statistics *are* the table's pass and `make campaign-D` reaches the table's four cells. The mapping row by row is in the claim table below.

## What you can and cannot reproduce

Be clear about this before you start, because the paper is.

**Reproducible exactly, in minutes, on a laptop.** The fold enumeration and structural diagnostics reproduce the quantizer counts $0,0,0$ for the three ML-DSA parameter sets and $756,756,1512$ for HAETAE by exhaustive enumeration, without sampling. The audit command separately reports the supplied profiles' narrow branch-pilot scope. It does not verify a complete accepted-law absence proof or a nonzero public pairing.

**Reproducible as a mechanism, not as a result.** The full pipeline runs end to end, and the self-test proves it is wired correctly. What it cannot do in an artifact evaluation is reach a key. The four recoveries in the paper consumed on the order of $10^{12}$ signatures each, which is hundreds of thousands of core-hours; the correlation grows as $\rho^2 = \mathrm{cnt}/(\mathrm{cnt} + T_0)$ with $T_0$ around $10^{11}$, so a short run sits at $\rho$ near zero by construction. The demo therefore demonstrates that statistics accumulate, that they are summable across processes, and that the estimator is pointed the right way -- not that a key falls out. What does reach a key is `make campaign`, and it starts from the campaign sufficient statistics rather than from collection: the statistics are what the signature streams were reduced to, they ship under `data/campaign/stats/`, and the reduction is the expensive half that an artifact evaluation cannot repeat.

**Checkable on shipped inputs: the certificate logic.** `analysis/verify.py` takes a public key and a candidate secret vector and decides the success criterion from the public key alone -- both halves printed separately, in under a second, with no ground truth on the path and nothing to configure. `make verify-demo` points it at the two demonstration key pairs under `data/demo/`, one per public-key format, and both must PASS with their negative control firing. It then runs `scripts/reject_malformed.py`, which hands the verifier three files that are not certificates -- a coefficient replaced by `0.25`, one replaced by an infinity, and a correct key re-typed to floating point -- and requires the first two to be refused and the third to be accepted. That stage is there because the two demonstration pairs, on their own, only ever show the verifier integer candidates, so they cannot tell a sound checker apart from one that converts its input before checking it; the third case is what keeps the guard from being an outage rather than a check. Those pairs are throwaway keys generated for this purpose and are **not** the keys the paper recovers; the campaign keys and their recovered vectors are under `data/campaign/`, and `make campaign` is what puts the verifier in front of one of those. What a reviewer needs to be able to check is that the criterion is sound and mechanically applied, and a demonstration key exercises that completely: same code, same two predicates, same negative control. `make demokey` generates your own if you would rather not use ours, and `make selftest` exercises the same criterion from the other side, on a key it generates itself.

**Which program applies the two-conjunct criterion, and which one does not.** Here it is `analysis/verify.py`, named rather than left to be inferred, because the criterion is a conjunction and its two halves are not interchangeable. It prints them on separate lines on every run -- $\mathrm{pk\_zero} = 1.0$ over the $KN$ syndrome coefficients, and alphabet legality over all $(M+K)N$ -- pass or fail, and inside the negative control as well, so a reader sees which half did the rejecting instead of a verdict that hides it. `pk.SUCCESS_CRITERION` is the single point of truth and `verify.py` is a driver over it: the driver cross-checks its own two printed predicates against `pk.is_certificate` and refuses to report a verdict at all, exit `3`, if they ever disagree. The second half carries weight rather than decorating the first, and this is checkable here. Once the enumerated support spans the $KN$ syndrome columns a solution exists for *any* residual, so a candidate containing no true error can be repaired into satisfying the public-key relation exactly and reading a bare $\mathrm{pk\_zero}$ of $1.0$; `python3 analysis/pk.py selftest` builds that vector at $KN$ and again at $KN - 1$, on both parameter sets, and prints the alphabet half rejecting each one.

**The campaign-era verifier is a different program, and it decides on one conjunct.** It is not shipped here -- it is committed in the authors' research repository, as `Attack/verify_recovery.py` -- so this is a statement about code a reader of this artifact cannot run, recorded because leaving the two to be confused is worse than recording an unrunnable fact. That program's support ladder accepts at the first rung where $\mathrm{pk\_zero} = 1.0$ and stops there; the GF($q$) syndrome solve it calls carries no alphabet predicate anywhere in it, so the repaired candidate is never re-checked against the alphabet; and its closing report compares coefficient by coefficient against the **true** secret key read out of the key file, which `verify.py` refuses to read at all. That is adversarial audit finding B1, and it is why the paper's recovery table distinguishes legality established by the solver from legality reconstructed afterwards from archived material. Nothing in this artifact depends on that program, and nothing here reproduces it.

**Exercised on synthetic instances.** The endgame and its certificate are the exception. `make drill` builds a wrong candidate for a key the reference implementation generated and drives the *real* endgame code over it -- the same syndrome solve, the same support ladder, the same success criterion -- so you can watch the machinery work without collecting $10^{12}$ signatures first. It carries two instance models, and the difference between them is the point: one injects a controlled number of errors and synthesises the confidence order, which demonstrates the machinery but fixes its own apparent capacity with a knob; the other synthesises a noisy estimate and lets the production calibration build the order, which is the model behind the paper's $n_{\mathrm{err}}^{\star} \approx 45$. The default prints both, and prints why they differ.

## Claims and the commands that support them

The audit command is not a proof checker. Its registry contains supplied structural descriptions, not proofs about arbitrary implementations. `S2-ABSENT` concerns only the specified branch-correlated pilot class of a profile explicitly declaring no bimodal branch. `UNRESOLVED` withholds a certificate: full accepted-kernel and public-parity premises and a nonzero D4 pairing are not verified here. `make audit` first runs small evidence-boundary controls, then runs each full quantizer enumeration once. Exit zero means the diagnostics completed.

| Paper claim | Command | What you should see |
| --- | --- | --- |
| Quantizer reflection counts and the declared bimodal pilot-route scope | `make audit` | `0, 0, 0` for ML-DSA and `756, 756, 1512` for HAETAE, computed by enumeration. The three supplied ML-DSA profiles report `S2-ABSENT` because they explicitly have no bimodal branch; the four other profiles report `UNRESOLVED`. These counts do not decide accepted-law leakage |
| A zero quantizer count is not a complete absence proof | `make audit` | The uninstantiated BLISS SIS diagnostic uses an identity quantizer and reports its computed $V=0$ with the certificate withheld. Neither a candidate pilot expression nor zero/nonzero $V$ establishes a full S1 proof or a nonzero D4 pairing |
| The fold enumeration: obstruction counts per parameter set, and the closed form $V = m\lvert s + \varepsilon\rvert$ behind them | `make fold` | the same six counts, plus the calibration controls. The verdict block reads its numbers back out of the table above it and aborts if the two could disagree |
| Those transcriptions agree with the reference implementations as compiled, bit for bit | `make fold` (compiled arm) | agreement over all $129026$ HAETAE residues and all $8380417$ ML-DSA residues |
| The collector's one deviation from the reference -- hoisting key-only expansion out of the signing loop -- changes no output byte | `make selftest` | hoisted and non-hoisted streams compare identical |
| Sufficient statistics are additive only over disjoint message bands, and disjointness is enforced by machine, not by convention | `make selftest` | a duplicate file is refused; a disjoint band exactly doubles the count |
| The success criterion is $\mathrm{pk\_zero} = 1$ **and** every coefficient in the legal alphabet, and the first half alone is forgeable both once the support spans the syndrome space and one column below it, where a legal candidate off by one in two coefficients suffices | `make selftest`, and `analysis/pk.py` | a forgery is constructed and rejected at both rungs: at HAETAE-260 it reads $\mathrm{pk\_zero} = 1.0$ with $1023$ (resp. $1024$) coefficients outside the alphabet, agreeing with the true key in $1535/2560$ positions |
| A certificate can be checked by a third party from the public key alone, with no ground truth | `make verify-demo`, or `make verify PK=... CERT=...` for your own pair | both halves of the criterion printed **separately** -- $\mathrm{pk\_zero}$ over the $KN$ syndrome coefficients, and alphabet legality over all $(M+K)N$ -- then their conjunction, on both public-key formats. A negative control corrupts the candidate and must be rejected before `PASS` is reported; an input that cannot be read says `CANNOT READ`, which is never rendered as a failed check (see the note on exit codes below) |
| The legal alphabet differs between the formats, and the verifier follows it | `make verify-demo` | the $d = 0$ pair is checked against $\lvert s_2\rvert \le 1$ and the $d = 1$ pair against $\lvert s_2\rvert \le 2$; corruption B pushes one coefficient one step outside whichever alphabet applies and the second predicate catches it |
| The public-key hash prefixes in the recovery table are hashes of real keys of the stated parameter sets | `make hashes` | the four campaign **public** keys hash to `019af309`, `ba56ec97`, `aa50aac0`, `4dd54038` and decode as HAETAE-120, HAETAE-120, HAETAE-260, HAETAE-120. This settles two rows of that table from a public key alone; the remaining six are campaign readings and `make campaign` is what produces those |
| All four campaign keys are recoverable, passively, from sufficient statistics and a public key | `make campaign` | each of the four keys recovers: $\mathrm{pk\_zero} = 1.0$, every coefficient legal, and every coefficient equal to the shipped truth. `analysis/verify.py` then re-decides the criterion on each candidate from the public key alone, with its negative control firing. A few minutes for all four. **The table's cells for key D, a later pass for the other three** -- see the row below |
| The recovery table's $\mathrm{cnt}$, $\rho$, $n_{\mathrm{err}}$ and support cells, key D | `make campaign-D` | reproduced: $\mathrm{cnt} = 1237790118118$, $\rho = 0.9646$, $n_{\mathrm{err}} = 50$, support $511$. The table pins the first pass on which the criterion held, and for this key that pass was copied to read-only storage as it was written, so the statistics shipped here are that pass |
| The recovery table's $\mathrm{cnt}$, $\rho$, $n_{\mathrm{err}}$ and support cells, keys A, B and C | *not reproduced* | for these three the first certifying pass was overwritten in place by later merges. What ships is a later merged state, so `make campaign` prints different values at a different count. The two rows it does settle in the table's own terms are $\mathrm{pk\_zero} = 1$ with a legal alphabet, and the full coefficient match |
| The GF(q) endgame, the support ladder and the certificate | `make drill` | the endgame closes synthetic instances and reports its certificate, next to `rank_needed` -- the smallest support that covers every error, which is what actually decides a rung |
| The endgame capacity $n_{\mathrm{err}}^{\star} \approx 45$ at HAETAE-260, and why a drill can miss it | `make drill`, then `python3 analysis/drill.py --model noisy` | with the estimator's own noise driving the confidence order, the default command prints the capacity of each of $8$ draws for a freshly generated key and the min-to-max spread over them (typically the low forties to the eighties; the key is regenerated on every run, so the printed numbers move between runs even at the default `--seed`). The script prints `THE SPREAD IS THE RESULT, not the median`. The paper's median $48$ and 5th-to-95th range $24$ to $74$ come from a $63$-pair measurement recorded in the script's docstring, not from this command's output; both the paper's $45$ and the $67$ its recovery reached lie inside that range. The injected-error model's ceiling is $341$, exactly $(KN-1)/$`--slack`, so its error counts are a demonstration and not a capacity |
| The pipeline collects, aggregates and analyses | `make demo` | statistics accumulate; the merge reports cnt, $\rho$, $T_0$ and the forecast |

### Checks the artifact makes on itself

These are **not** paper claims and are not listed above for that reason: the paper makes no claim about the CUDA path at all, and says so -- the CPU path covers all three parameter sets and every number in the paper comes from it. The GPU exists because collection is the expensive half of the work. What follows is what this artifact checks about its own code.

| Artifact check | Command | What you should see |
| --- | --- | --- |
| The CUDA collector agrees with the CPU collector | `make gpu && make gpu-kat` | the two record streams compare byte-identical. Needs the CPU collector at `collector/bin/collector` built at HAETAE-260 (`make build HPA_MODE=5`); `make gpu` does not build it |
| The on-GPU accumulator agrees with the CPU accumulator | `make gpu-acc-kat` (also run at the end of `make gpu-kat`) | agreement within $10^{-9}$; the integer-domain sums agree exactly. **Prerequisite:** the CPU collector at `collector/bin/collector`, built at HAETAE-260 (`make build HPA_MODE=5`) -- `make gpu` does not build it, and after `make clean && make gpu` this script runs its GPU-only checks, prints `INCOMPLETE` and exits `2`. The first full run signs its own reference records (a few minutes, about $2.3$ GiB under `gpu/kat_work`, removed by `make clean`); later runs reuse them and take seconds. `HPA_ACC_N` shrinks the record count when this runs from `make gpu-kat`. **Until 2026-08-28 this row named a script that no `make` target invoked**, so the gate was correct, documented and never actually run; it now has a target of its own and is called at the end of `make gpu-kat` |
| A GPU signature satisfies the **reference verifier** | `make gpu-sigverify` (also run at the end of `make gpu-kat`) | the GPU signs a few messages, the reference implementation's own `pack_sig` serialises what it produced, and the reference's own `crypto_sign_verify` accepts it given only the public key. This is the one check here that is not an agreement check: everything else compares the GPU against *our* CPU collector, and two implementations that share a mistake agree perfectly. Six negative controls run with it and must all be rejected -- two of them damage the GPU's own output rather than the encoding, so they show the check would notice a kernel that computed the hint or `HighBits(z1)` wrongly. Scope, exactly: the signature *content* is GPU-produced, the entropy-coded *container* is built on the host by upstream code, because the device computes only the encoded size (it needs it for the accept/reject decision) and never serialises the bytes. Exit `0` verified, `1` a signature failed or a control was accepted, `2` could not run here -- which is not a pass |
| Every component KAT under `gpu/` can actually fail | `make gpu-mutation` | each mutation test breaks one component on a scratch copy and requires the corresponding KAT to notice; the four hyperball negative controls must each be rejected. A surviving mutant, or a control that was never exercised, fails the suite. Exit `0` all caught, `1` one survived, `2` a part could not run on this host -- which is not a pass |

### A note on exit codes

`analysis/verify.py` returns four distinct codes on purpose -- `0` PASS, `1` FAIL, `2` CANNOT READ, `3` the driver diverged from `pk.is_certificate` -- because "the input could not be read" must never be reported as "the certificate is invalid". **GNU make cannot carry them**: it answers any failed recipe with its own exit `2`, so through `make verify` and `make verify-demo` a FAIL, a CANNOT READ and even a usage error all come back as `2`. Those targets therefore print the verifier's own code on the last line before make exits. If you need the code itself -- in a script, say -- invoke the verifier directly, which preserves it:

```bash
python3 analysis/verify.py --pk KEY --candidate CERT.npz; echo $?
bash scripts/verify_demo.sh; echo $?      # worst code over both shipped formats
```

## Two lessons the self-test encodes

Both are general, and a reader experimenting with this code will meet them.

**An invariant that holds vacuously is not protection.** Sufficient statistics may be summed only over disjoint message bands, and the pipeline enforces that structurally: each worker is handed a band it alone consumes, signs exactly that band, and exits. The check that catches a double-counted band is therefore the one safeguard the pipeline leans on hardest -- and it is blind to precisely one case. Statistics produced by the self-test carry a band that is disjoint from every real band *by construction*, so the disjointness test passes them without looking. Nothing structural can catch that; only a check on the label can. `stats.py` therefore refuses self-test data by name, and the self-test asserts that it does. The general form is worth stating: when an invariant is satisfied trivially rather than substantively, it has stopped being evidence, and the case it cannot see is usually the case you introduced yourself.

**The legal alphabet differs between the two parameter families, and that difference is load-bearing.** At $d = 0$ both secret vectors are uniform ternary. At $d = 1$ key generation folds the commitment rounding residue back into $s_2$, which widens it from $\{-1,0,1\}$ to $\{-2,\ldots,2\}$; the packed public key stores a halved quantity, and the fold is what restores the public relation. Since the success criterion tests membership in the legal alphabet, getting this wrong would either reject a correct key or accept an illegal one. The artifact derives the widening from the packing arithmetic, and it is independently corroborated by one of the paper's recovered keys, whose $768$ coefficients of $s_1$ all lie in $\{-1,0,1\}$ and whose $512$ coefficients of $s_2$ all lie in $\{-2,\ldots,2\}$. `analysis/pk.py selftest` exercises both alphabets, so it demonstrates the distinction rather than asserting it.

## Layout

```
README.md              this file
LICENSE                the MIT licence this artifact's own code is under
THIRD_PARTY_NOTICES.md the upstream copyright and MIT licence notice, and
                       exactly which files it covers
Makefile               the entry point; every target is a one-liner below
requirements.txt       the numpy pin (>= 1.19, < 3), and why each bound is there
data/
  README.md            what ships, what does not, and why -- read this one
  demo/                two DEMONSTRATION key pairs, public and secret, one per
                       public-key format; generated fresh, not the paper's keys
  campaign/            the four campaign public keys, their summed sufficient
                       statistics (stats/) and their recovered secret vectors
                       (truth/); `make campaign` recovers all four from these
scripts/
  fetch_reference.sh   clone the pinned reference implementations, verify every
                       file against the pin, and re-verify on later runs
  make_demo_key.sh     generate your own demonstration key pair
  verify_demo.sh       run the verifier on both shipped formats
  check_campaign_keys.py  the campaign public keys against the paper's table
  run_campaign.sh      `make campaign`: recover all four campaign keys, then
                       verify each certificate from the public key alone
  test_campaign_stats.py  checks on the shipped statistics, run before any
                       recovery is attempted
  convert_legacy_parts.py  the key-A conversion, shipped so it can be read
  convert_campaign_key.py  the key-D reduction: what was dropped and what was
                       recomputed rather than copied, shipped for the same reason
collector/
  src/collector.c      the instrumented collector: signs a band, streams records
  build.sh             AVX2 build with a portable fallback; verifies record geometry
analysis/
  params.py            the three parameter sets; every other module reads them
  ntt.py               negacyclic transform helpers
  alloc.py             disjoint uint64 message bands, never reissued
  accumulator.py       streaming sufficient statistics from a record stream
  stats.py             load, verify and sum statistics; the three invariants
  aggregate.py         combine many part files into one
  estimate.py          the centred pilot-weighted estimator; rho, T_0, forecast
  pk.py                public-key checkers (d=0 and d=1), syndrome solve, criterion
  merge.py             the analysis driver and the endgame
  verify.py            check one certificate: a public key and a candidate
  drill.py             the endgame on synthetic instances; two instance models
  fold.py              exhaustive fold enumeration
  fold_balanced.py     the same counts re-derived independently, plus the
                       repaired (F4) labelling; shares no code with fold.py
  fold_floor.c         the uniform-class floor over ALL 64513 rotation classes
                       (`make fold-floor`); ANSI C, about a second
  compactness.py       the paper's geometric thresholds, recomputed
  audit_recipe.py      quantizer diagnostics and supplied pilot-route scope
  _numpy_req.py        the numpy floor, enforced at import time
gpu/                   the CUDA collector and accumulator, and their KATs
  run_mutation_suite.sh  every mutation test and negative control, in one
                       command (`make gpu-mutation`): the proof that those
                       KATs can fail
selftest/              the wiring proof
third_party/           fetched, pinned, never patched (not in version control)
```

## Parameter sets

`HPA_MODE` selects the parameter set everywhere: `2` = HAETAE-120 ($d = 1$), `3` = HAETAE-180 ($d = 1$), `5` = HAETAE-260 ($d = 0$, the default). Setting $d = 0$ removes the commitment rounding from key generation and changes the public equation, so the recovery code has two paths and both are shipped. The CUDA implementation covers HAETAE-260 only; see `gpu/README.md` for why, and what extending it would take.

## Scaling up

The demo defaults are sized to finish in minutes. To collect more, raise `SIGS` and `JOBS`:

```bash
make demo HPA_MODE=5 JOBS=8 SIGS=200000
```

Each worker signs its own half-open band of message counters and exits, so bands cannot overlap by construction. Statistics from any number of workers, on any number of machines, are summed by `analysis/aggregate.py`, which re-checks the invariants every time.

## Notes on the CUDA path

The CUDA implementation covers HAETAE-260 only and says so with an `#error` rather than pretending to a generality it has not been tested at; `gpu/README.md` explains what extending it would involve. The CPU path covers all three parameter sets, so nothing in the paper depends on the GPU.

Two practical points. First, the build fat-binaries several architectures and `nvcc` is slow, so `make gpu` takes a few minutes; set `NVCC_ARCH` to your own architecture alone if you would rather not wait. Second, GPU presence is detected by running the binary, not by looking for `nvidia-smi`: that tool ships separately from the driver and is missing on some perfectly working setups, WSL2 in particular, where gating on it would report "no GPU" on a machine that runs the code fine.

Because collectors on different devices must not consume the same message counters, CPU and GPU workers must be given distinct allocator groups. `analysis/alloc.py` is the single source of truth for that arithmetic.

## Requirements

A C compiler with AVX2 (the portable fallback builds without it, at about a third of the throughput), Python 3.8 or later, numpy in the range `numpy>=1.19,<3` pinned by `requirements.txt` at this root (`python3 -m pip install -r requirements.txt`), and `git` for the two pinned clones. The lower bound is enforced rather than requested: `analysis/_numpy_req.py` refuses an older numpy at import time, from every `analysis/` module that imports numpy and not only from the package `__init__` (the two helper scripts under `scripts/` reach it through the modules they import), because the commands above run these files as scripts and a script run never executes that `__init__`. The reason for the floor is that integer floor division and modulo on negative operands -- which both fold quantisers and the GF($q$) endgame reduction are written in terms of -- would otherwise differ silently rather than fail. The upper bound is caution at install time and is deliberately **not** asserted in code: numpy 3 does not exist yet, so asserting against it would refuse a future environment on no evidence. `make fold-floor` needs `cc`, but nothing else -- the program is ANSI C with no dependency beyond the standard library. The CUDA path additionally needs `nvcc` and a GPU; everything else runs without one.

## The reference implementation is not modified

The reference is fetched pristine from its public upstream at a pinned commit and is never patched, and `scripts/fetch_reference.sh` checks that rather than asserting it: every extracted file is hashed against the blob the pinned commit records, the commit and a sha-256 manifest are written into the tree, and both are read back on every later run. A tree that is already present is re-verified against the manifest and refused if it has drifted; a tree this artifact did not fetch -- one supplied through `HAETAE_REF` -- is reported as `UNVERIFIED` in so many words. All instrumentation lives outside that tree, in `collector/` and `gpu/`, and is compiled against it. The single behavioural difference between our collector and the reference collector -- hoisting key-only expansions out of the signing loop -- is switchable at compile time and is checked byte for byte by the self-test, so it is verifiable rather than merely asserted.

## Third-party material and its licence

Two files here are generated from the HAETAE reference and carry upstream numeric tables verbatim: `gpu/hpa_ntt_consts.h` reproduces the `qdata` twiddle table from `consts.c`, and `gpu/hpa_rans_tables.h` reproduces the rANS encoder symbol tables from `encoding.c`. That material is upstream work, redistributed here under the MIT licence granted by Team HAETAE. `THIRD_PARTY_NOTICES.md` carries the copyright line and the licence text, and names those two files and nothing else -- the rest of `analysis/`, `collector/` and `gpu/` is our own.

This artifact's own code is under the **MIT licence in `LICENSE`** at the artifact root -- `analysis/`, `collector/`, `gpu/`, `scripts/`, `selftest/`, `data/`, the `Makefile` and the documentation, including the parts of `gpu/` that are a derivative work of the reference. The copyright holder is deliberately unnamed while the submission is under double-blind review; `LICENSE` says so, and says that the names go in at deanonymisation without the grant changing. `THIRD_PARTY_NOTICES.md` explains how the two grants stack: material covered by both carries both notices, and neither supersedes the other.
