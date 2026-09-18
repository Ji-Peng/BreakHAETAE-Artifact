# Shipped data: what these files are, and what they are not

This directory holds the only key material the artifact distributes. It is small on purpose, and the boundary it draws is deliberate rather than incidental, so it is stated here in full.

## `demo/` -- two demonstration key pairs, public **and** secret

```
demo/haetae120_d1.pk         992 B   packed public key, d = 1
demo/haetae120_d1.cert.npz           s1 (3, 256) and s2 (2, 256), int8
demo/haetae260_d0.pk        2080 B   packed public key, d = 0
demo/haetae260_d0.cert.npz           s1 (6, 256) and s2 (4, 256), int8
```

**These are not the keys the paper recovers.** They were generated fresh for this artifact, by `scripts/make_demo_key.sh`, which calls the pristine reference implementation's own key generation on a tree it never patches. They have signed nothing, they appear nowhere else in this work, and their secret halves are published here on purpose: a key whose only job is to exercise a checker has nothing to protect.

They exist because `analysis/verify.py` decides the success criterion from a public key and a candidate secret vector, and without inputs a reader can only read it. With these two, the reader can run it. One pair per format, because $d$ changes both halves of the criterion: it changes the public-key relation the syndrome comes from, and it changes the legal alphabet, since at $d = 1$ key generation folds the commitment rounding residue back into $s_2$ and widens it from $\{-1, 0, 1\}$ to $\{-2, \ldots, 2\}$. The shipped $d = 1$ secret does use the widened alphabet -- 81 of its 512 $s_2$ coefficients have magnitude 2 -- so the wider alphabet is exercised rather than merely permitted.

To generate your own instead of trusting ours, and confirm the verifier behaves the same on a key we never saw:

```bash
make demokey HPA_MODE=2 OUT=/tmp/mykey     # or HPA_MODE=3, HPA_MODE=5
```

That one needs a compiler and `make reference`, since it calls the reference implementation's own key generation. Checking the pairs already here does not need a compiler, but it does need `make reference`: the exact GF($q$) transform reads its twiddle table out of the reference source rather than transcribing it, so in a tree that has never fetched the reference the verifier exits 2 and says CANNOT READ instead of reporting a failed check.

## `campaign/` -- the four recovered keys, their statistics, and their truth

```
campaign/keyA_haetae120.pk          992 B   key A of the paper's recovery table
campaign/keyB_haetae120.pk          992 B   key B
campaign/keyC_haetae260.pk         2080 B   key C
campaign/keyD_haetae120.pk          992 B   key D
campaign/stats/keyA_haetae120.npz    61 KB  summed sufficient statistics, key A
campaign/stats/keyB_haetae120.npz   123 KB  key B
campaign/stats/keyC_haetae260.npz   235 KB  key C
campaign/stats/keyD_haetae120.npz   258 KB  key D
campaign/truth/keyA.npz             2.5 KB  s1_true (3, 256), s2_true (2, 256), int8
campaign/truth/keyB.npz             2.5 KB  s1_true (3, 256), s2_true (2, 256), int8
campaign/truth/keyC.npz             3.8 KB  s1_true (6, 256), s2_true (4, 256), int8
campaign/truth/keyD.npz             2.5 KB  s1_true (3, 256), s2_true (2, 256), int8
```

`make hashes` confirms the four public keys against the hash prefixes the paper's recovery table prints, which is a check on the keys alone and needs nothing else. `make campaign` is the larger one: it runs the shipped pipeline on the statistics and recovers all four signing keys, in a few minutes on a workstation.

### The statistics

Each `.npz` under `stats/` is one summed aggregate in the format `analysis/stats.py` reads: the sufficient statistics themselves, the signature count, the parameter set, the public-key hash, and the list of message bands the sum was built from. They are what the pipeline reduces a signature stream to, and they are the entire input the recovery needs -- the raw streams they came from ran to $10^{12}$ signatures per key and are not distributed, because nothing downstream reads them.

Each file is a **merged state of its campaign**, and which state matters:

- **key A** -- the parts held in the campaign's own recovery archive, summed here: $950$ part files, $\mathrm{cnt} = 1270660657600$.
- **key B** -- the final merged pass of 2026-08-05, $\mathrm{cnt} = 1231726581461$.
- **key C** -- the $21$ per-site aggregates of the 2026-08-15 to 2026-08-24 collection, summed with `analysis/aggregate.py`: $\mathrm{cnt} = 4601561006185$.
- **key D** -- the pass on which the criterion first held, 2026-09-17: $\mathrm{cnt} = 1237790118118$.

The first three are **not** the pass the paper's table pins. That table reports, for each key, the **first** pass on which the success criterion held, and for those three every later merge overwrote the recovered candidate and the merged aggregate in place, so those exact intermediate products no longer exist. What `make campaign` establishes for them is therefore not the table: it is that the public pipeline recovers each key from the statistics shipped here, with the readings it prints at the count shipped here.

**Key D is the exception, and it is the one to run first.** Its first-certifying pass was copied to read-only storage as it was written, before any later merge could overwrite it, so the file shipped here *is* that pass. Running `make campaign-D` reproduces the paper's key D row directly: the count, the correlation, the rounding-error count and the endgame support are the same readings, not a later state's. Key D is also the one key here signed by the official HAETAE 1.1.2 release. The top-level `README.md` maps all of this onto the table's rows.

### The one file the loader refuses by default

Key A's statistics were written by a collector older than the file format the rest of this pipeline reads. Those parts recorded the sufficient statistics and the count and nothing else -- no public-key hash, and **no message band**.

The public-key hash was added during the conversion, computed from `campaign/keyA_haetae120.pk` with this artifact's own `pk.pkhash_of`, so invariant 1 ("one key") is checkable for that file against a key you hold. The message bands could not be added, because they were never recorded, so invariant 3 ("disjoint message bands") cannot be re-verified for key A by anyone. For those signatures, disjointness rests on how that campaign was operated and on nothing this code can check.

That gap is data rather than silence. The file declares it, in the header field `bands_absent_cnt`, and `analysis/stats.py` **refuses to load it** unless `--allow-legacy-bands` is passed, which prints the gap on stderr at every load and every merge. An aggregate carrying an empty band list instead would have sailed through a check that had nothing to look at, which is the vacuous-invariant trap the top-level README names. `scripts/test_campaign_stats.py` asserts the refusal, and `scripts/convert_legacy_parts.py` is the conversion itself, shipped so that it can be read rather than taken on trust.

The other three files carry real bands -- $4032$ for key B, $8620$ for key C, $12688$ for key D -- and are accepted with no flag, their bands pairwise disjoint and their widths summing exactly to the count.

Key D's aggregate and truth were reduced from its campaign's own files by `scripts/convert_campaign_key.py`, which ships for the same reason: the campaign aggregate carried per-collector provenance, and that names machines, so it was dropped in the conversion rather than at export time. Nothing checkable went with it. The label a shipped aggregate carries is read only to sum a ledger and to refuse self-test data, and no recovery reads it at all, while the bands -- which are what invariant 3 actually decides -- ship in full. The public-key hash in the output is not copied from the input either: it is recomputed from the shipped public key, and the conversion refuses outright if the two disagree.

### The truth vectors

`truth/key{A,B,C,D}.npz` hold `s1_true` and `s2_true`, as `int8`, in the same shapes the demonstration certificates use. They let `rho`, `n_err` and the coefficient-agreement row be recomputed; `merge.py` reads them behind `--truth` and prints every readout that depends on them under a `MONITORING` heading, because an adversary has none of them and a decision that consulted one would make the demonstration circular. `analysis/verify.py` has no ground-truth input at all and ignores these fields when it finds them in a candidate.

**Shipping them discloses nothing the statistics do not already disclose.** The statistics determine each key through the public pipeline -- that is exactly what `make campaign` demonstrates, from the public key alone -- so the secret is already in this directory whether or not the vectors are beside it. What the vectors add is the ability to check the monitoring columns rather than take them on trust. These are experiment keys: they were generated for these measurements, they signed nothing outside them, and they protect nothing.

## What is not here

The raw signature streams. Each campaign signed on the order of $10^{12}$ signatures; the accumulator reduces each one into a fixed-size vector of additive sufficient statistics as it goes, and nothing downstream of that ever reads a signature again. The streams are therefore both enormous and unnecessary, and the files under `stats/` are what they were reduced to.

`make demo` runs the same collect -> aggregate -> estimate pipeline at a scale that finishes in minutes. It does not recover a key and is not built to: the correlation grows as $\rho^2 = \mathrm{cnt}/(\mathrm{cnt} + T_0)$ with $T_0$ on the order of $10^{11}$, so at demo scale $\rho$ is near zero by construction. Recovery at campaign scale is what `make campaign` shows, on the statistics above.
