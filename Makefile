# Passive-attack artifact: collect -> aggregate -> analyse.
#
# THE SMALLEST CHECKABLE PATH -- four checks, no cluster, no compiler:
#     make fold          # exhaustive fold enumeration: 0/0/0 vs 756/756/1512
#     make audit         # the structural diagnostics on ML-DSA and on HAETAE (not a proof checker)
#     make verify-demo   # recovery certificates, both d=0 and d=1 formats
#     make hashes        # the four campaign PUBLIC keys vs the paper's table
# and one command that runs all four in order:
#     make checkable
#
# Three of those need only Python and numpy.  `make verify-demo` also needs
# `make reference` -- a pinned clone, still no compiler -- because the exact
# GF(q) transform reads its twiddle table out of the reference source instead of
# transcribing it (analysis/ntt.py).  Without that tree it exits 2 and says
# CANNOT READ, which is not the same answer as a failed check.
#
# Three more analytic checks, each seconds, none needing a compiler except the
# last (ANSI C, no dependencies):
#     make compactness   # the paper's geometric thresholds, recomputed
#     make fold-balanced # an INDEPENDENT re-derivation of the fold counts,
#                        # plus the repaired (F4) labelling: V = 0/0/0
#     make fold-floor    # the uniform-class floor over ALL 64513 rotation
#                        # classes: V = m (252 and 504), never 0
#
# The pipeline itself (needs a compiler, and one pinned clone):
#     make reference     # fetch and VERIFY the pinned reference trees
#     make build         # build the AVX2 collector (default parameter set)
#     make selftest      # prove the pipeline is wired correctly
#     make demo          # a small collect -> aggregate -> estimate run
#     make drill         # the endgame and its certificate, synthetic instances
#
# The four campaign keys, from the statistics shipped under data/campaign/:
#     make campaign      # recover all four, then verify each from the public
#                        # key alone.  Needs `make reference` and numpy, no
#                        # compiler.  A few minutes on a workstation.
#     make campaign-A|-B|-C|-D   # one key at a time
#
# The CUDA path (needs nvcc and a GPU; nothing in the paper depends on it):
#     make gpu           # the CUDA collector and accumulator
#     make gpu-kat       # GPU and CPU record streams must be byte-identical,
#                        # one GPU signature must satisfy the reference
#                        # implementation's own crypto_sign_verify, and the
#                        # on-GPU accumulator must match the CPU one
#     make gpu-sigverify # just that last check, on its own
#     make gpu-acc-kat   # the on-GPU accumulator against the CPU accumulator
#     make gpu-mutation  # every mutation test and negative control under gpu/
#
# Knobs:
#     HPA_MODE=2|3|5     parameter set: 2 = HAETAE-120, 3 = HAETAE-180,
#                        5 = HAETAE-260 (default 5)
#     JOBS=<n>           parallel collector processes in the demo (default: all cores)
#     SIGS=<n>           signatures per process in the demo
#
# HPA_MODE IS STICKY, because it is baked into a BINARY and not into a flag:
# collector/bin/collector is whatever parameter set it was last built at, and it
# outlives the command that built it.  So `make demokey HPA_MODE=2` leaves a
# HAETAE-120 collector behind, and the next default-mode target that USES that
# binary aborts with "the built collector is HAETAE-120 but --mode asked for
# HAETAE-260".  Every target here that consumes the collector -- build, demo,
# selftest, demokey and (since this was the one that did not) drill -- rebuilds
# it for the mode it was asked for, so the sequence is self-healing at the make
# level.  Invoking the scripts directly is not: pass HPA_MODE there too.
#
# `make demo` does NOT recover a key and does not pretend to: the campaigns in
# the paper consumed about 1e12 signatures each, and a run of demo size sits at
# a correlation near zero by construction.  The campaign SUFFICIENT STATISTICS
# do ship, under data/campaign/stats/, and `make campaign` recovers all four
# keys from them; the raw signature streams they were reduced from do not ship
# and are not needed.  See README.md and data/README.md.

SHELL   := /bin/bash
HPA_MODE ?= 5
JOBS     ?= $(shell nproc 2>/dev/null || echo 4)
SIGS     ?= 20000
PY       ?= python3

# GNU make exits 2 for every failed recipe, so a target that wraps a program
# with a meaningful exit code destroys it.  The verifier has four codes and the
# difference between 1 and 2 is load-bearing (a FAILED check versus an input
# that could not be READ), so the two verify targets print the real code and
# name the invocation that preserves it.  Defined once, used twice.
SAY_EXIT = case $$rc in \
	  0) ;; \
	  *) echo; \
	     echo "verifier exit code $$rc  (0 = PASS, 1 = FAIL, 2 = CANNOT READ," \
	          "3 = driver diverged from pk.is_certificate)"; \
	     echo "make itself will now exit 2, as it does for any failed recipe;"; \
	     echo "for the code above, run analysis/verify.py directly:"; \
	     echo "    python3 analysis/verify.py --pk PK --candidate CERT; echo \$$?" ;; \
	  esac

.PHONY: all reference build gpu gpu-kat gpu-sigverify gpu-acc-kat \
        gpu-mutation selftest demo drill fold fold-balanced fold-floor \
        compactness audit verify verify-demo hashes \
        demokey checkable campaign campaign-A campaign-B campaign-C \
        campaign-D clean help

all: reference build selftest

# Print the leading comment block above, however long it is.  A hard-coded line
# range ("1,30p") went stale the first time that block grew and printed half a
# sentence; this cannot.
help:
	@awk '/^#/{print;next}{exit}' Makefile

reference:
	@bash scripts/fetch_reference.sh

build: reference
	@HPA_MODE=$(HPA_MODE) bash collector/build.sh

gpu:
	@bash gpu/build.sh

# The record-stream comparison, plus the two checks that are not comparisons
# against our own collector: the reference verifier and the accumulator gate.
# run_e2e_kat.sh calls both at the end and keeps each one's 0/1/2 verdict
# separate from its own, so "could not run" never prints as "passed".
#
# Cost, because this target grew: the comparison re-signs 5 * 100000 records on
# both devices and peaks at 3.4 GiB, deleting as it goes; the accumulator gate
# then leaves a 2.3 GiB cache behind, which makes its next run seconds instead
# of minutes.  HPA_ACC_N=20000 shrinks that to about 250 MB, and `make clean`
# removes all of it.  Run `make gpu-acc-kat` alone to exercise just that half.
gpu-kat:
	@bash gpu/run_e2e_kat.sh

# The one check here that is not an agreement check.  Everything else under
# gpu/ compares the GPU against our own CPU collector or against vectors that
# are return values of the reference's own C functions; two implementations
# that share a mistake pass all of it.  This signs a few messages on the GPU
# and hands the result to the reference implementation's own
# crypto_sign_verify, given only the public key -- so it can say the GPU
# produces VALID HAETAE-260 signatures, which nothing else here can.
#
# `make gpu-kat` runs it too, at the end.  It is also a target of its own
# because it is seconds rather than minutes and needs no CPU collector.
# Exit 0 verified, 1 a signature did not verify or a negative control was
# accepted, 2 could not run here (no GPU, no reference tree, no compiler) --
# which is not a pass.
gpu-sigverify:
	@bash gpu/run_sig_verify.sh

# The GPU accumulator against the CPU accumulator.  Eight checks, of which the
# agreement figure is only one: psi bit-identical to numpy's, the band
# allocation matching analysis/alloc.py including the triples it REFUSES, the
# npz structurally what np.savez writes, agreement at several sizes with
# bit-identity on the four exact integer sums, awkward sizes and a truncated
# final record, the in-process path bit-identical to the standalone one,
# run-to-run determinism, and a flipped bit in one record that must be caught.
#
# THIS TARGET EXISTS BECAUSE THE SCRIPT HAD NONE.  Until 2026-08-28 no target
# reached gpu/run_acc_kat.sh, so the gate was documented, correct and never
# run -- the same defect the sigverify check was written not to repeat, one
# level up.  `make gpu-kat` runs it too, at the end, for the same reason.
#
# Exit 0 pass, 1 fail, 2 INCOMPLETE -- which is not a pass.  2 is what it says
# when the CPU side is missing: `make gpu` does not build the CPU collector,
# so this needs `make build HPA_MODE=5` first.  Its first run signs its own
# 200000-record reference file (minutes, about 2.3 GiB under gpu/kat_work/acc,
# removed by `make clean`) and keeps it as a cache, so later runs take seconds.
# Pass a smaller count to shrink it: `bash gpu/run_acc_kat.sh 20000`.
gpu-acc-kat:
	@bash gpu/run_acc_kat.sh

# The mutation tests and negative controls under gpu/: each one breaks a
# component on a scratch copy and requires the corresponding known-answer test
# to notice.  They are what makes the component tests evidence rather than
# decoration, and until 2026-08-27 no target, README row or script reached any
# of them.  gpu/run_mutation_suite.sh explains what each part is and what its
# exit codes mean; briefly, 0 = every mutant caught, 1 = one survived, 2 = a
# part could not run here, which is not a pass.
#
# One of the parts pulls in gpu/build_ntt_kat.sh, which is the ONLY staleness
# check on the vendored generated header gpu/hpa_ntt_consts.h.
gpu-mutation:
	@bash gpu/run_mutation_suite.sh

selftest:
	@HPA_MODE=$(HPA_MODE) bash selftest/selftest.sh

demo: build
	@HPA_MODE=$(HPA_MODE) JOBS=$(JOBS) SIGS=$(SIGS) bash demo.sh

# The endgame and its certificate, exercised on a synthetic instance: this is
# how to see the recovery machinery work without collecting 1e12 signatures.
#
# `drill: build` for the reason spelled out in the knobs block above: drill needs
# the collector (it generates its key with the reference key generation) but used
# to take whatever binary happened to be lying there.  After `make demokey
# HPA_MODE=2` that binary is a HAETAE-120 one, and `make drill` then aborted --
# honestly, but on a sequence this file's own README offers.  Rebuilding costs
# seconds and `demo: build` already uses the idiom.
drill: build
	@HPA_MODE=$(HPA_MODE) $(PY) analysis/drill.py

# Check one recovery certificate against one public key: no ground truth, no
# collection data, no network, under a second.  Point it at your own pair; for
# the pair this artifact ships, use `make verify-demo`.
#
# MAKE CANNOT CARRY THE VERIFIER'S EXIT CODE, so this recipe prints it.
# analysis/verify.py distinguishes 0 PASS / 1 FAIL / 2 CANNOT READ / 3 DIVERGED
# on purpose -- "the input could not be read" must never be reported as "the
# certificate is invalid" -- but GNU make answers ANY failed recipe with its own
# exit 2, so through this target FAIL, CANNOT READ and even a usage error all
# come back as 2.  Collapsing them silently would undo the distinction the rest
# of this artifact works to keep, so the recipe names the verifier's own code on
# the last line and points at the direct invocation, which preserves it.
verify:
	@test -n "$(PK)" -a -n "$(CERT)" || { \
	  echo "usage: make verify PK=<public key or key container> CERT=<certificate.npz>"; \
	  echo "       or:  make verify-demo   (the demonstration keys shipped here)"; \
	  echo "note: this usage error also leaves make exiting 2; see below."; \
	  exit 2; }
	@$(PY) analysis/verify.py --pk "$(PK)" --candidate "$(CERT)"; rc=$$?; \
	  $(SAY_EXIT); exit $$rc

# The same verifier on both public-key formats, using the two DEMONSTRATION key
# pairs under data/demo/.  Those are throwaway keys generated for this purpose,
# not the keys the paper recovers; for those, see `make campaign`.
verify-demo:
	@bash scripts/verify_demo.sh; rc=$$?; $(SAY_EXIT); exit $$rc

# The four campaign PUBLIC keys against the paper's recovery table.  Two rows
# of that table are decidable from a public key -- the parameter set and the
# hash prefix -- and this checks those two and says so.
hashes:
	@$(PY) scripts/check_campaign_keys.py

# Recover the paper's four campaign keys from the sufficient statistics shipped
# under data/campaign/stats/, with the public pipeline: merge and force the
# endgame, then re-decide the criterion with analysis/verify.py, which is given
# the public key and the candidate and no ground truth at all.
#
# Needs `make reference` (the twiddle table, as verify-demo does) and numpy.  No
# compiler, no collection, no network beyond that clone.  Measured on a 14-core
# workstation: about 15 s for key A, 30 s for key B, 70 s for key C and 55 s
# for key D, so under three minutes for all four.
#
# THIS IS NOT THE PAPER'S RECOVERY TABLE, FOR THREE OF THE FOUR KEYS.  That
# table pins the first pass on which the criterion held for each key.  For keys
# A, B and C those intermediate products were overwritten by later merges, so
# what ships is a later merged state and what this target establishes for them
# is that the public pipeline recovers each key from the shipped statistics,
# with the readings it prints at the shipped count.  Key D's first-certifying
# pass was frozen read-only as it was written, so for that key the shipped state
# and the table's row are the same state.  README.md says which is which.
#
# Exit 0 all recovered and verified, 1 one did not, 2 an input could not be
# read -- which is not a failed recovery.
campaign: reference
	@bash scripts/run_campaign.sh

campaign-A: reference
	@bash scripts/run_campaign.sh A

campaign-B: reference
	@bash scripts/run_campaign.sh B

campaign-C: reference
	@bash scripts/run_campaign.sh C

campaign-D: reference
	@bash scripts/run_campaign.sh D

# Generate your own demonstration key pair with the reference implementation,
# instead of taking ours on trust:  make demokey HPA_MODE=2 OUT=/tmp/mykey
demokey:
	@OUT="$(OUT)"; test -n "$$OUT" || OUT=./demo_work/demokey; \
	  bash scripts/make_demo_key.sh $(HPA_MODE) "$$OUT"
	@echo
	@echo "note: collector/bin/collector is now built at HPA_MODE=$(HPA_MODE)."
	@echo "      Targets that consume it rebuild for the mode you ask them for,"
	@echo "      so nothing here needs undoing; a script run by hand does not."

# Everything in the smallest checkable path that needs neither a compiler nor
# the network.  `make demo` is the fifth piece and needs both.
# `reference` first, and deliberately: this is the first command the README
# offers, and in a tree that has never fetched the reference clone it used to
# exit 2 because verify-demo could not read the twiddle table.  That exit was
# honest -- CANNOT READ is not FAILED -- but a reviewer's very first command
# returning non-zero discredits every check that follows.  The prerequisite
# makes all four actually run; `build: reference` above already uses this
# idiom, and fetch_reference.sh is idempotent.
checkable: reference fold audit verify-demo hashes
	@echo
	@echo "fold, audit and hashes above ran on shipped inputs alone."
	@echo "verify-demo also reads the tree \`make reference\` clones, which this"
	@echo "target now fetches first.  Run on its own in a tree that never fetched"
	@echo "it, verify-demo says CANNOT READ and exits 2 -- not a failed check."
	@echo "The pipeline half of the path is: make build && make selftest && make demo."

# Analytic reproductions: no collection, no data, seconds to minutes.
fold:
	@$(PY) analysis/fold.py

# An INDEPENDENT re-derivation of the same fold counts, written from the paper's
# definitions rather than from analysis/fold.py's quantiser factory: it shares no
# code with that file, so agreement between the two is evidence and not an echo.
# It also builds the repaired (F4) labelling and reports the self-dual arc widths
# and centres for both.  Seconds, numpy only.  Exit 0 pass, 1 fail, 2 cannot run.
fold-balanced:
	@$(PY) analysis/fold_balanced.py

# The floor of the violation count over the WHOLE uniform-width family: every one
# of the 64513 rotation classes and every cyclic relabelling, at HAETAE-120 and
# -260.  The shipped Python scan walks a band of one bin width plus the two
# spares; this one walks all of it, and reaches the same floors, V = m.  C,
# because the class count times the label count is more than Python wants; it is
# single-threaded and finishes in about a second.
#
# Built with $(CC), which GNU make defaults to `cc` and you can override: this
# program is ANSI C with no dependency beyond the standard library, so anything
# that compiles C at all compiles it.  No AVX2, no reference tree, no numpy.
fold-floor: analysis/fold_floor
	@./analysis/fold_floor

analysis/fold_floor: analysis/fold_floor.c
	@$(CC) -O2 -o $@ $<

# The paper's compactness table, recomputed from B0, B1, D and M_rep as carried
# in analysis/params.py rather than transcribed.  Part (3) of the theorem makes
# the closed form and the realised ratio agree by construction, so this is a
# TRANSCRIPTION check and the target says so.  Instant, no data; numpy is
# imported only through analysis.params.
compactness:
	@$(PY) analysis/compactness.py

audit:
	@$(PY) scripts/test_audit_recipe.py
	@$(PY) analysis/audit_recipe.py

# gpu/kat_work and gpu/kat hold the KAT working areas, which are the largest
# thing this tree produces (a couple of gigabytes of generated signature
# records; gpu/kat is where the hyperball vectors land, because gpu_negctl.sh
# and build_hyperball_kat.sh agree on that path). They
# are removed together with gpu/bin on purpose: the key the KATs sign under
# lives in gpu/bin, so keeping records whose key has just been deleted would
# leave data that no longer corresponds to anything. HPA_KAT_WORK points the
# working areas elsewhere; nothing here can reach them then.
#
# data/ is NOT touched: it is shipped input, not build output.
clean:
	@rm -rf collector/bin gpu/bin gpu/kat_work gpu/kat demo_work selftest_work \
	        campaign_work analysis/fold_floor \
	        collector/build_*.log analysis/__pycache__ scripts/__pycache__
	@echo "cleaned (third_party/ and data/ kept; third_party/ is refetched by hand)"
