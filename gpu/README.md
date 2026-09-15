# The CUDA collector

A GPU implementation of the same collect stage the CPU path performs: it signs a band of distinct messages and emits the identical record stream, and it can optionally fold the sufficient statistics on the device so that records never cross the bus at all.

Nothing in the paper depends on this code. The CPU path covers all three parameter sets and produces the same numbers; the GPU exists because collection is the expensive half of the work, and a single card replaces roughly a hundred cores.

## Provenance, licence, and what has been tested

The CUDA collector here is a **derivative work of the HAETAE reference implementation**. It is compiled against the pristine upstream tree that `scripts/fetch_reference.sh` fetches at pinned commit `0896ebec2441804f13ce2fca9c942f32fc62805c` and never patches; two of its headers (`hpa_ntt_consts.h`, `hpa_rans_tables.h`) reproduce upstream numeric tables verbatim under the MIT grant recorded in `../THIRD_PARTY_NOTICES.md`; and its kernels are a hand transcription of that tree's signing routines. The code itself is the authors' own, offered under the MIT licence in `../LICENSE`. It implements **HAETAE-260 only** and refuses to compile at any other parameter set -- six sources carry the `#error` (see the next section).

What has been tested is agreement with our CPU collector -- itself a driver over the reference's compiled primitives -- on the instrumented record stream, **compared at the signing core rather than at `crypto_sign()`**: 100,000 records at each of five message-index bands including the $2^{64}$ wraparound band, and at three further launch configurations, byte-identical under `cmp` in every case. Beneath that, each component (NTT, symmetric primitives, hyperball sampler, reject/pack, mod-$2q$ hint chain) has a known-answer test whose expected values are *return values of the reference's own C functions*, and `make gpu-mutation` shows those tests can fail: 49 injected mutants caught, 5 declared-equivalent survivors, 4 sampler negative controls each rejected. That first figure read 52 until 2026-08-29, and unlike most corrections in this project 52 was never right for any configuration: the reject/pack harness added to its catch counter a survivor it had itself declared equivalent, so the same three mutants were counted in both halves of one sentence. Re-measured end to end on 2026-08-30, the five parts read 10+1, 5+0, 14+0, 13+3 and 7+1 caught plus declared-equivalent over 54 injected mutants, which is where 49 and 5 come from. Both generated constant headers were regenerated from the pinned tree and came back byte-identical to the shipped copies.

Since 2026-08-28 there is also a check against the reference **verifier**, which is a different question from agreement with our collector: `run_sig_verify.sh` has the GPU sign a few messages in `sig` mode, packs what the kernel produced with the reference's own `pack_sig`, and hands the result to the reference's own `crypto_sign_verify` with nothing but the public key. Six negative controls run with it and must all be rejected; two of them damage the GPU's own output rather than the encoding, which is what makes the check evidence about the kernel rather than about the encoder. Read its scope literally: the signature **content** (`c`, `HighBits`/`LowBits(z1)`, `h`) is produced on the GPU by the same `sign_one` that writes the records, while the entropy-coded **container** is built on the host by upstream code, because the device computes only the encoded *size* -- it needs that for the accept/reject decision, see `hpa_rejpack.cuh` -- and never serialises the bytes. So the claim is *the signatures this kernel computes are valid HAETAE-260 signatures under the public key*, not *this kernel emits signature bytes*.

**Not established, and deliberately not claimed anywhere in this artifact:**

- Nothing compares either collector against the reference's own `crypto_sign()` entry point. The comparison is at the signing core, which is where the instrumented record is defined.

- The throughput and accumulator figures below come from **one key on one GPU**.

So "this port is KAT-compatible with the C reference" is not a sentence this artifact supports, and it is not one it makes. What it supports is the two-layer statement above: component known-answer tests against the reference's own functions, and byte-identity against our CPU collector end to end.

## HAETAE-260 only, and why that guard stays

The device headers pin the parameter geometry as compile-time literals, which is a large part of why the kernels are fast. The port was written, tested and measured at HAETAE-260 ($d = 0$) and at no other parameter set, so it refuses to build against any other reference tree:

```
#if !defined(HAETAE_MODE) || HAETAE_MODE != 5
#    error "The CUDA port implements HAETAE-260 (HAETAE_MODE 5) only; ..."
#endif
```

The six are `hpa_gpu_keyexpand.c`, `hintchain_ref.c`, `hintchain_kat_gen.c`, `kat_ntt_gen.c`, `kat_symgen_gen.c` and `hpa_sig_verify.c`. This count read `five` until 2026-09-06 and named the first five; `hpa_sig_verify.c` was added with the same guard later and the list was not extended. A seventh file, `hpa_gen_rans_tables.c`, checks the same condition at run time with an `fprintf` and carries no `#error`, so it is not one of the six -- the difference is whether the refusal happens at compile time or at run time, and this section is about the compile-time one.

**Note what actually trips it, because the obvious experiment does not.** `HAETAE_MODE` comes from the reference tree's own `config.h`, not from your command line, so `-DHAETAE_MODE=2` while including the `HAETAE5` tree compiles cleanly: the tree's definition wins. What trips the guard is pointing a build at a different reference tree, which is the case it exists to catch. Compiling `hpa_sig_verify.c` against `third_party/haetae-ref/HAETAE2/avx2` yields `error: #error "hpa_sig_verify checks HAETAE-260 (HAETAE_MODE 5) dumps; build it against the HAETAE5 reference tree."` and exit `1`, and the same command against the `HAETAE5` tree is silent at exit `0`.

The guard is deliberately kept rather than generalised. Relaxing it would be a few lines of edit and would produce a binary nobody has validated, and the failure mode of a wrong parameter set here is not a crash but a plausible-looking record stream of the wrong shape. If you want the other parameter sets, use the CPU collector, which supports all three and is checked against this one.

Extending the port properly would mean turning the pinned geometry into template parameters or a second compilation unit, regenerating the constant tables (`hpa_gen_ntt_consts.c`, `hpa_gen_rans_tables.c`) for the target set, and re-running the whole known-answer suite at that set. The suite is what makes such a change safe, and it is all here.

## Build

```bash
make gpu                 # from the artifact root
NVCC_ARCH="sm_89" make gpu                                  # just your card
```

`NVCC_ARCH` is a comma- or space-separated list of `sm_XX` names, not a `-gencode` phrase: `kat_common.sh` probes each name and builds the `-gencode` itself. Handing it a full `-gencode ...` string makes every probe fail and the build stop with `nvcc accepted none of:`.

The default fat-binaries several architectures, and `nvcc` is slow, so expect a few minutes. Each gencode is probed before use rather than assumed, because `nvcc` drops older architectures between major releases and one rejected gencode would otherwise fail the whole build.

GPU presence is detected by running the binary and reading its exit status, not by looking for `nvidia-smi`. That tool is packaged separately from the driver and is absent on some perfectly working setups, WSL2 in particular, where gating on it reports "no GPU" on a machine that runs the code fine.

## Verify

Three checks matter. Two compare against the CPU path rather than against a stored expectation; the third does not compare against us at all.

```bash
bash gpu/run_e2e_kat.sh        # record streams must be byte-identical
bash gpu/run_acc_kat.sh        # statistics must agree within 1e-9
bash gpu/run_sig_verify.sh     # the reference verifier must accept a GPU signature
```

`run_sig_verify.sh` is the one that is not an agreement check, and `run_e2e_kat.sh` runs it at the end so that `make gpu-kat` reaches it -- a correct check nothing invokes is worth nothing, which is a mistake this directory has already made once. On its own it takes seconds and needs no CPU collector: a GPU, the pinned reference tree and a compiler. Its exit codes are `0` verified, `1` a signature did not verify or a negative control was accepted, `2` could not run here -- and `2` is not a pass, so `run_e2e_kat.sh` reports it as its own outcome instead of folding it into either of the others.

`run_e2e_kat.sh` is the acceptance gate. It signs the same key over the same bands with both collectors and compares the streams byte for byte, at offsets chosen to be awkward: $0$, $2^{32}$ (where a 32-bit counter would truncate to $0$), $2^{40}$, an allocator-shaped base, and $2^{64} - n$ so the last message is $2^{64}-1$. It also varies the launch configuration, which must not change a single output byte. This test subsumes the component tests, because a record is a function of every stage, and it is the only one that can catch a defect introduced by assembling correct components wrongly. It needs the CPU collector at `collector/bin/collector`, built at HAETAE-260.

Measured on an RTX 4070 SUPER (sm_89) while writing this: byte-identical at all five bands, launch-configuration independent across three configurations, and the on-device accumulator agreeing with the CPU accumulator to a worst relative difference of $1.8 \times 10^{-14}$, with the four integer-domain sums agreeing exactly. That split is expected and is documented in the accumulator header: sums formed from integers are bit-exact, while the ones that pass through the transform are only close.

### Where they work, and what they leave

Both tests write their scratch under `gpu/kat_work/`, inside the tree, and `make clean` removes it. Two things follow from that choice. `make clean` also deletes `gpu/bin`, and the key the tests sign under lives there, so a clean throws away the key and the records signed with it together -- which is the point: a record file outlives its key otherwise, and a record file signed under a superseded key has exactly the right size and entirely the wrong contents. The accumulator test therefore stamps its cached record file with the hash of the public key that signed it, the parameter set and the record count, and regenerates rather than reuses when the stamp does not match. The second consequence is that neither test writes to `/tmp`, which on many current distributions and in most containers is a RAM disk; these tests write gigabytes, and gigabytes into a RAM disk is memory pressure rather than a disk-full error. `HPA_KAT_WORK=<dir>` moves the working areas elsewhere if the checkout is on a small filesystem; `make clean` cannot reach them then.

The budget, at the default sizes: `run_acc_kat.sh` leaves about 2.3 GiB, the cached record stream, and peaks roughly 120 MB above that. `run_e2e_kat.sh` caches nothing -- it re-signs every band on each run -- so it deletes each band once compared and leaves an empty directory, peaking at three record files, about 3.4 GiB. Both refuse to start if the filesystem cannot hold that, rather than filling it and failing halfway through.

Beneath those two there is a component-level suite -- transform, symmetric primitives, the rejection and packing path, the hint chain, the hyperball sampler -- each with a generator that links the reference implementation and a checker that demands an exact match, plus mutation tests that deliberately corrupt each component to prove the corresponding check would notice.

```bash
make gpu-mutation                    # or: bash gpu/run_mutation_suite.sh
```

That runs all of them: five NTT mutants, fourteen symmetric-component mutants, sixteen reject/pack mutants (three of which are argued to be equivalent and are re-tested as such rather than waved away), the hint-chain mutants on the host and again compiled into the CUDA kernels, and the four hyperball negative controls. A mutant that survives, or a control that never compiled and so was never exercised, fails the suite; a part that cannot run on this host is reported by name and exits `2`, which is not a pass. It also pulls in `build_ntt_kat.sh`, which is the only check anywhere that the vendored generated header `hpa_ntt_consts.h` still matches the reference `consts.c` it came from.

The defaults are sized to finish in about ten minutes on one desktop card; `MUT_NTT_ITEMS`, `MUT_SYMGEN_ITEMS`, `MUT_REJPACK_ENC` and the rest shrink it, and `NVCC_ARCH="sm_89"` avoids fat-binarying every mutant. It writes under `gpu/kat_work/mutation` and `gpu/kat`, both removed by `make clean`.

## Message bands, if you run CPU and GPU together

Collectors on different devices must never consume the same message counters. Signing is deterministic, so a band collected twice does not average away: it biases the estimate. `analysis/alloc.py` is the single source of truth for the band arithmetic, and the GPU uses the same scheme; `run_acc_kat.sh` checks the two implementations agree on every triple it tries, rejections included. Give CPU and GPU workers distinct allocator groups and the bands cannot overlap by construction.

## Notes on the implementation

The signing kernel uses persistent threads with an atomic work cursor, because acceptance is roughly $0.166$ and the rejection tail is geometric: with a fixed assignment one unlucky thread would stall an entire warp. Records are written indexed by message number, so the output is in message order regardless of which thread produced it.

The accumulator forbids FMA contraction (`__dmul_rn`, `__dadd_rn`) and reduces through a fixed segment tree rather than atomics. Both choices cost a little speed and buy determinism and agreement with the CPU: the goal is to match the reference computation, not to improve on it.
