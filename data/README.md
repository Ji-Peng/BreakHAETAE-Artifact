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

## `campaign/` -- three public keys, and no secrets

```
campaign/keyA_haetae120.pk   992 B   key A of the paper's recovery table
campaign/keyB_haetae120.pk   992 B   key B
campaign/keyC_haetae260.pk  2080 B   key C
```

These are the verification keys of the three keys the paper recovers. A verification key is public by construction, and shipping it lets a reader confirm that the hash prefixes printed in the recovery table are the hashes of real keys of the stated parameter sets, rather than labels:

```bash
make hashes
```

That command settles exactly two rows of that eight-row table -- the parameter set and the hash prefix. The other six are properties of a campaign, and nothing shipped here recomputes them.

One of those six is the certificate row, and the program that decides it here is `analysis/verify.py`: it evaluates the conjunction `pk_zero == 1.0` **and** alphabet legality, and prints the two halves on separate lines on every run. It is named because the campaign-era verifier committed in the authors' research repository is a *different* program that decides on `pk_zero` alone, and that one is not shipped here. The top-level `README.md` gives both in full.

**The three recovered secret vectors are not distributed, and this is not an oversight.** The recovery is exact: a recovered vector is the signing key. Publishing one would publish key material, and it would buy a reviewer nothing they need, because what has to be checkable is that the criterion is sound and mechanically applied, and a demonstration key exercises that completely -- the same code, the same two predicates, the same negative control.

## What is not here at all

The campaign statistics and the raw signature streams behind the recovery table are not distributed before release. They are large, and the table cannot be recomputed from anything in this artifact. `make demo` runs the same collect -> aggregate -> estimate pipeline at a scale that finishes in minutes, which shows the pipeline works and shows nothing about whether a key falls out; the correlation grows as $\rho^2 = \mathrm{cnt}/(\mathrm{cnt} + T_0)$ with $T_0$ on the order of $10^{11}$, so at demo scale $\rho$ is near zero by construction and no artifact evaluation closes that gap.
