#!/usr/bin/env bash
# Every mutation test and negative control under gpu/, in one command.
#
# WHY THIS FILE EXISTS
# The component tests under gpu/ each ship with a companion that deliberately
# breaks the component and requires the test to notice.  Those companions are
# the reason the component tests are evidence rather than decoration -- this
# project has shipped a CUDA kernel that passed a 4096-item KAT and was still
# wrong on 2.3% of inputs -- and until 2026-08-27 not one of them was reachable
# from a target, a README row or another script.  They ran when somebody
# remembered them, which is to say they did not run.
#
# One of them carries something else nothing else carries: build_ntt_kat.sh, the
# prerequisite of the NTT mutation test, is the ONLY place that checks the
# vendored generated header gpu/hpa_ntt_consts.h still matches the reference
# consts.c it was generated from.  Nothing else in the tree reads that header's
# provenance, so with the NTT test unreachable a stale table was a silent
# wrong-answer machine.  Wiring the mutation test in wires that guard in.
#
#   bash gpu/run_mutation_suite.sh          # everything this host can run
#   make gpu-mutation                       # same thing
#
# EXIT CODES
#   0  every mutant was caught and every negative control was rejected
#   1  a mutant survived, a control was not rejected, or a part failed to build
#   2  a part could not be RUN here (no nvcc, no GPU, no AVX2, no reference)
# 2 is not a pass.  "Could not run" and "ran and found nothing" are different
# answers and this script never renders them as one; a part that could not run
# is listed by name in the summary.
#
# SIZES.  The defaults are chosen so the whole suite finishes in roughly ten
# minutes on one desktop GPU while every mutant still lands.  They are knobs
# because a reviewer with less patience should be able to shrink them, not
# because any of them is a threshold:
#   MUT_NTT_ITEMS, MUT_SYMGEN_ITEMS, MUT_REJPACK_{ENC,NORM,DEC},
#   MUT_HC_NSIG, MUT_HC_UNIT, MUT_HB_{NCAND,N4X,NHB,NRND}
# NVCC_ARCH="sm_89" (your card alone) cuts the nvcc time substantially; the
# default fat-binaries several architectures.
#
# One pause is expected and is not a stall: the reject/pack mutant HB_RANGE_LE
# does not fail, it HANGS -- the rANS renormalisation loop never terminates when
# its bound is wrong -- so it is killed on a timeout and counted as caught, with
# the word "hung" in its line.  That costs MUT_TIMEOUT seconds (default 180) and
# holds the GPU while it does.  Lowering MUT_TIMEOUT shortens it, at the price of
# eventually mistaking a merely slow mutant for a hung one, so the default is
# generous on purpose.
set -uo pipefail

# --selftest: check the DERIVATIONS above without running a single mutant.
# A derived number is only better than a typed one if the derivation itself is
# checked; otherwise a counter that silently returns the wrong figure prints it
# on every run with the authority of a measurement.  That happened here while
# this block was being written: the first MUTANTS reader stopped at the first
# physical line and returned 4 for a 16-name list.
SELFTEST=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --selftest) SELFTEST=1 ;;
    *) echo "FATAL unknown argument '$1' (only --selftest is accepted)" >&2; exit 2 ;;
  esac
  shift
done

HPA_HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_ART="$(cd "$HPA_HERE/.." && pwd)"
. "$HPA_HERE/kat_common.sh"

NTT_ITEMS="${MUT_NTT_ITEMS:-8192}"
SYMGEN_ITEMS="${MUT_SYMGEN_ITEMS:-1024}"
REJ_ENC="${MUT_REJPACK_ENC:-4096}"
REJ_NORM="${MUT_REJPACK_NORM:-4096}"
REJ_DEC="${MUT_REJPACK_DEC:-512}"
HC_NSIG="${MUT_HC_NSIG:-128}"
HC_UNIT="${MUT_HC_UNIT:-262144}"
export NCAND="${MUT_HB_NCAND:-131072}" N4X="${MUT_HB_N4X:-128}"
export NHB="${MUT_HB_NHB:-512}"        NRND="${MUT_HB_NRND:-256}"

WORK="$HPA_ART/gpu/kat_work/mutation"
mkdir -p "$WORK"

CAUGHT=(); FAILED=(); SKIPPED=()

# ---------------------------------------------------------------------------
# THE PART LABELS' MUTANT COUNTS ARE DERIVED, NOT TYPED.
#
# Until 2026-09-11 three of the five mutation parts named their mutant count in
# prose -- "NTT layer: 5 mutants must be caught", "symmetric components: 14",
# "reject/pack: 16 mutants, 3 of them proven equivalent" -- and the two
# hint-chain parts named none.  Both halves of that were wrong in the same way.
# A typed number is a number somebody has to remember to update: add a mutant
# to a child script and the label keeps announcing the old total, which is the
# one shape this project has been burned by repeatedly (the rejpack tally that
# published 49 as 52).  And a part with NO count has nothing to announce at all.
#
# Every count below is now read out of the child script's OWN declaration -- the
# same expression the child uses on itself where it has a denominator guard --
# so the label cannot disagree with the mutants.  Add or delete a mutant and
# both move together, with no edit here.
#
# WHAT THIS COSTS, said plainly rather than left to be rediscovered.  The
# guard inside mutation_test_symgen.sh carries a comment saying its INDEPENDENT
# declaration is "run_mutation_suite.sh's label, which names the number 14 in
# prose"; mutation_test_ntt.sh's header makes the same argument for itself.
# That independence is GONE as of this change: the label and the guard now read
# the same bytes of the same file, so a mutant DELETED at the source lowers
# both together and neither notices.  That blind spot is not new -- both
# guards' own comments already admit they cannot catch a deleted mutant -- but
# it was previously covered by a human-written number here, and it is not any
# more.  The trade was made deliberately: a stale label is a wrong number
# printed on every run, while a deleted mutant is a deliberate edit visible in
# a diff.  If real independence is wanted back, the place for it is a declared
# count in artifact/README.md checked against these, NOT a literal re-typed
# here.
#
# UNDERIVABLE IS EXIT 2, NEVER A GUESS.  If a declaration cannot be read the
# suite stops: a label reading "0 mutants must be caught" beside a part that
# passed would be the exact could-not-run-rendered-as-a-pass failure the rest
# of this file is built to avoid.
decl() {  # decl <what> <file> <mechanism-description> <count-expression...>
  local what="$1" file="$2" how="$3"; shift 3
  if [ ! -f "$file" ]; then
    echo "FATAL cannot read $file, so the declared $what for its part is" >&2
    echo "      unknown. The part's label would have to state a number this" >&2
    echo "      suite invented. Refusing to run." >&2
    exit 2
  fi
  local n
  n=$("$@" < /dev/null) || n=""
  case "${n:-}" in
    ''|*[!0-9]*)
      echo "FATAL the declared $what could not be read out of $file" >&2
      echo "      ($how). It came back as '${n:-empty}'. 'Could not read the" >&2
      echo "      declaration' and 'the declaration says zero' are different" >&2
      echo "      findings and this suite renders neither as a pass." >&2
      exit 2 ;;
  esac
  if [ "$n" -lt 1 ]; then
    echo "FATAL $file declares $n $what ($how). A mutation part with no" >&2
    echo "      mutants cannot catch anything, and a green line beside it" >&2
    echo "      would be meaningless." >&2
    exit 2
  fi
  printf '%s' "$n"
}

# One helper per mechanism, so the expression that reads a child's declaration
# lives in exactly one place.
_n_grep()  { "$GREP_" -c "$2" "$1"; }          # count lines matching a pattern
# A shell assignment's word list, read ACROSS BACKSLASH CONTINUATIONS.  The
# first version of this read only the first physical line and returned 4 for
# rejpack's 16-name MUTANTS list -- a wrong number that would have been printed
# on every run as though it had been measured.  That is why the numbers are
# asserted against their documented values in --selftest below instead of
# being trusted: a derivation is only better than a literal if the derivation
# is itself checked.
_n_words() { # _n_words <file> <VARNAME>
  awk -v v="$2" '$0 ~ "^" v "=\"", /"[[:space:]]*$/' "$1" \
    | tr -d '\\' | "$SED_" "s/^$2=\"//; s/\"[[:space:]]*\$//" | wc -w
}
# The words of a `for VAR in ... ; do` header, likewise across continuations.
# Scoped to the loop header on purpose: counting HB_NEGCTL_* over the whole
# file would also count the ones named in its comments, so a macro documented
# but never looped would raise the declared count without adding a control.
_n_forlist() { # _n_forlist <file>
  awk '/^for [A-Za-z_]+ in /,/; do[[:space:]]*$/' "$1" \
    | "$SED_" 's/^for [A-Za-z_]* in //; s/; do[[:space:]]*$//' | tr -d '\\' | wc -w
}
# The names of a pipe-separated assignment.
_n_pipes() { # _n_pipes <file> <VARNAME>
  "$SED_" -n "s/^$2=\"//p" "$1" | "$SED_" 's/"[[:space:]]*$//' \
    | tr '|' '\n' | "$GREP_" -c .
}
GREP_=grep; SED_=sed

HC_SH="$HPA_HERE/mutation_hintchain.sh"
HCG_SH="$HPA_HERE/mutation_hintchain_gpu.sh"
NTT_SH="$HPA_HERE/mutation_test_ntt.sh"
SYM_SH="$HPA_HERE/mutation_test_symgen.sh"
REJ_SH="$HPA_HERE/mutation_test_rejpack.sh"
NEG_SH="$HPA_HERE/gpu_negctl.sh"

# mutation_hintchain.sh / _gpu.sh: one invocation line per mutant; the ones
# whose second argument is `equivalent` are the declared-equivalent survivors.
N_HC=$(decl  "mutant count"      "$HC_SH"  "count of '^run_mutant \"' lines"      _n_grep "$HC_SH"  '^run_mutant "')
E_HC=$(decl  "equivalent count"  "$HC_SH"  "count of '^run_mutant ... equivalent'" _n_grep "$HC_SH"  '^run_mutant ".*" equivalent')
N_HCG=$(decl "mutant count"      "$HCG_SH" "count of '^build_and_run \"' lines"    _n_grep "$HCG_SH" '^build_and_run "')
E_HCG=$(decl "equivalent count"  "$HCG_SH" "count of '^build_and_run ... equivalent'" _n_grep "$HCG_SH" '^build_and_run ".*" equivalent')
# mutation_test_ntt.sh and mutation_test_symgen.sh: the SAME expressions their
# own denominator guards run against themselves (`grep -c '^score "'` and
# `grep -c '^run_mutation '`).  If either guard's expression is ever changed,
# change it here in the same edit or the two will disagree by construction.
N_NTT=$(decl "mutant count"      "$NTT_SH" "count of '^score \"' lines, the expression the script's own guard uses" _n_grep "$NTT_SH" '^score "')
N_SYM=$(decl "mutant count"      "$SYM_SH" "count of '^run_mutation ' lines, the expression the script's own guard uses" _n_grep "$SYM_SH" '^run_mutation ')
# mutation_test_rejpack.sh: a MUTANTS word list and a pipe-separated EQUIVALENT list.
N_REJ=$(decl "mutant count"      "$REJ_SH" "words in the MUTANTS list"            _n_words "$REJ_SH" MUTANTS)
E_REJ=$(decl "equivalent count"  "$REJ_SH" "names in the pipe-separated EQUIVALENT list" _n_pipes "$REJ_SH" EQUIVALENT)
# gpu_negctl.sh: the control macros are the words of its 'for D in ...; do' header.
N_NEG=$(decl "control count"     "$NEG_SH" "words in its 'for D in ...; do' header" _n_forlist "$NEG_SH")

echo
echo "  declared, read out of each script rather than typed here:"
printf '    %-34s %s mutant(s), %s declared equivalent\n' "mutation_hintchain.sh"     "$N_HC"  "$E_HC"
printf '    %-34s %s mutant(s)\n'                         "mutation_test_ntt.sh"      "$N_NTT"
printf '    %-34s %s mutant(s)\n'                         "mutation_test_symgen.sh"   "$N_SYM"
printf '    %-34s %s mutant(s), %s declared equivalent\n' "mutation_test_rejpack.sh"  "$N_REJ" "$E_REJ"
printf '    %-34s %s mutant(s), %s declared equivalent\n' "mutation_hintchain_gpu.sh" "$N_HCG" "$E_HCG"
printf '    %-34s %s negative control(s)\n'               "gpu_negctl.sh"             "$N_NEG"
printf '    %-34s %s injected, %s equivalent, %s must be caught\n' "TOTAL" \
  "$((N_HC + N_NTT + N_SYM + N_REJ + N_HCG))" \
  "$((E_HC + E_REJ + E_HCG))" \
  "$((N_HC + N_NTT + N_SYM + N_REJ + N_HCG - E_HC - E_REJ - E_HCG))"

if [ "$SELFTEST" = 1 ]; then
  echo
  echo "== --selftest: are the declared counts actually DERIVED? =="
  echo "  No literal expected value is asserted here on purpose -- that would"
  echo "  put back the stale number this change removed.  What is asserted is"
  echo "  that each counter RESPONDS to its own input: delete one declaration"
  echo "  line and the count must fall; empty the file and the count must be"
  echo "  refused rather than guessed."
  st_fail=0
  st_dir="$(mktemp -d)"
  # st_case <label> <file> <count-now> <drop-regex> <helper> [helper-arg]
  # The helper is called exactly as the real derivation calls it, file first,
  # so the selftest exercises the same code path the labels come from and not a
  # re-implementation of it.  Re-deriving thedata layout in the test is the mistake
  # this project has already recorded: probe with the reader itself.
  st_case() {
    local label="$1" file="$2" now="$3" drop="$4" helper="$5" harg="${6:-}"
    local cp="$st_dir/$(basename "$file")"
    cp "$file" "$cp"
    local ln
    ln=$("$GREP_" -nE "$drop" "$cp" | tail -1 | cut -d: -f1)
    if [ -z "$ln" ]; then
      echo "  [$label] SELFTEST BROKEN: found no declaration line matching"
      echo "           /$drop/ to drop, so this case measured nothing.  That is"
      echo "           not a pass."
      st_fail=$((st_fail+1)); return
    fi
    "$SED_" -i "${ln}d" "$cp"
    local then_
    if [ -n "$harg" ]; then then_=$("$helper" "$cp" "$harg" 2>/dev/null) || then_=""
    else                    then_=$("$helper" "$cp"          2>/dev/null) || then_=""; fi
    then_=$(printf '%s' "${then_:-}" | tr -d '[:space:]')
    case "${then_:-}" in ''|*[!0-9]*) then_=-1 ;; esac
    if [ "$then_" -ge "$now" ]; then
      echo "  [$label] RED: dropping one declaration line left the count at"
      echo "           $then_ against $now before.  The counter is not reading"
      echo "           the declarations it claims to read."
      st_fail=$((st_fail+1))
    else
      echo "  [$label] ok: $now -> $then_ when one declaration line is dropped"
    fi
    : > "$cp"
    if [ -n "$harg" ]
    then ( decl "probe" "$cp" "selftest" "$helper" "$cp" "$harg" >/dev/null 2>&1 )
    else ( decl "probe" "$cp" "selftest" "$helper" "$cp"         >/dev/null 2>&1 ); fi
    if [ $? -eq 0 ]; then
      echo "  [$label] RED: an EMPTY declaration file was accepted.  'Could not"
      echo "           read the declarations' would have been rendered as a part"
      echo "           with no mutants, which cannot fail."
      st_fail=$((st_fail+1))
    else
      echo "  [$label] ok: an empty declaration file is refused, not read as 0"
    fi
  }
  st_case "hintchain"     "$HC_SH"  "$N_HC"  '^run_mutant "'     _n_grep '^run_mutant "'
  st_case "hintchain_gpu" "$HCG_SH" "$N_HCG" '^build_and_run "'  _n_grep '^build_and_run "'
  st_case "ntt"           "$NTT_SH" "$N_NTT" '^score "'          _n_grep '^score "'
  st_case "symgen"        "$SYM_SH" "$N_SYM" '^run_mutation '    _n_grep '^run_mutation '
  st_case "rejpack"       "$REJ_SH" "$N_REJ" '^H_CUT_STRICT '    _n_words MUTANTS
  st_case "negctl"        "$NEG_SH" "$N_NEG" 'HB_NEGCTL_SMULH'   _n_forlist
  rm -rf "$st_dir"
  echo
  if [ "$st_fail" -gt 0 ]; then
    echo "SELFTEST: FAIL -- $st_fail derivation check(s) went red.  The counts" >&2
    echo "printed in the part labels cannot be trusted until this is fixed." >&2
    exit 1
  fi
  echo "SELFTEST: PASS -- every declared count responds to its own declaration,"
  echo "and every unreadable declaration is refused instead of guessed."
  exit 0
fi

banner() {
  echo
  echo "======================================================================"
  echo " $*"
  echo "======================================================================"
}

# part <name> <command...>: run it, classify the outcome, never stop the suite.
# A part that fails does NOT abort the rest -- one blind test should not hide
# the state of the other five -- but it is remembered and it decides the exit.
# RECON_N / RECON_RE: an optional per-part reconciliation, consumed and cleared
# by part().  When set, the part's own output is counted for lines matching
# RECON_RE -- one per mutant -- and the count must equal RECON_N, the number
# read out of the child script's declaration.
#
# WHY ONLY SOME PARTS SET IT.  mutation_test_ntt.sh, mutation_test_symgen.sh
# and mutation_test_rejpack.sh each reconcile a tallied count against their own
# declared one and abort if the two differ, so doing it again here would add
# nothing.  mutation_hintchain.sh and mutation_hintchain_gpu.sh have NO
# denominator guard of any kind: they track a single FAILED flag, so a run that
# stopped after three of eleven mutants exits 0 and prints "every mutant
# caught".  Those two are exactly the parts that also carried no count in their
# label, and this is the guard they never had.
#
# THE PATTERN IS A SHAPE DEPENDENCY AND IS NAMED AS ONE.  It matches the five
# one-per-mutant outcome lines those scripts can print (build failure, survived
# as expected, mutant passed, caught by the header guard, caught by data/GPU).
# If either script's wording changes, this goes RED rather than quiet -- and a
# red here says "the count and the output disagree", which has two causes, a
# truncated run and a reworded line.  Both are named in the message, because
# reporting one of them as the other is how a harness starts lying.
RECON_N=""; RECON_RE=""
HC_OUTCOME_RE='(BUILD FAILED|survived, AS EXPECTED|MUTANT PASSED|caught by the KAT header guard|caught by data:|caught on GPU:)'

part() {
  local name="$1"; shift
  banner "$name"
  local rn="$RECON_N" rre="$RECON_RE" log=""
  RECON_N=""; RECON_RE=""
  local rc=0
  if [ -n "$rn" ]; then
    log="$WORK/part.$$.log"
    "$@" 2>&1 | tee "$log"
    rc="${PIPESTATUS[0]}"
  else
    "$@"; rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo
    echo "  ^^ $name FAILED (exit $rc)"
    FAILED+=("$name (exit $rc)")
    [ -n "$log" ] && rm -f "$log"
    return
  fi
  if [ -n "$rn" ]; then
    local seen
    seen=$("$GREP_" -cE "$rre" "$log" 2>/dev/null) || seen=0
    rm -f "$log"
    if [ "${seen:-0}" -ne "$rn" ]; then
      echo
      echo "  ^^ $name UNRECONCILED: its script declares $rn mutant(s) but its"
      echo "     output carried $seen per-mutant outcome line(s). Either the run"
      echo "     stopped early -- in which case the mutants it never reached said"
      echo "     nothing and the PASS above is not a pass -- or one of those"
      echo "     outcome lines was reworded and this suite's pattern no longer"
      echo "     matches it. Read the output above and decide which; do not"
      echo "     quote the verdict until you have."
      FAILED+=("$name (declared $rn, reconciled $seen)")
      return
    fi
    echo "  reconciled: $seen outcome line(s) for $rn declared mutant(s)"
  fi
  CAUGHT+=("$name")
}

skip() { echo "  SKIPPED: $2"; SKIPPED+=("$1 -- $2"); }

# --------------------------------------------------------------- what we have
banner "what this host can run"
HAVE_REF=1; hpa_ref >/dev/null 2>&1 || HAVE_REF=0
HAVE_AVX2=1; hpa_require_avx2 >/dev/null 2>&1 || HAVE_AVX2=0
HAVE_NVCC=1; hpa_nvcc >/dev/null 2>&1 || HAVE_NVCC=0
HAVE_GPU=0
if [ "$HAVE_NVCC" = 1 ]; then
  # Ask the binary, not nvidia-smi: that tool ships separately from the driver
  # and is missing on working setups (WSL2), where gating on it reports "no GPU"
  # on a machine that runs the code fine.  gpu/README.md says the same.
  T="$(mktemp -d)"
  printf '#include <cstdio>\nint main(){int n=0;return cudaGetDeviceCount(&n)||n<1;}\n' \
    > "$T/probe.cu"
  if "$NVCC" -o "$T/probe" "$T/probe.cu" >/dev/null 2>&1 && "$T/probe"; then
    HAVE_GPU=1
  fi
  rm -rf "$T"
fi
echo "  reference tree : $([ $HAVE_REF = 1 ] && echo yes || echo NO)"
echo "  host AVX2      : $([ $HAVE_AVX2 = 1 ] && echo yes || echo NO)"
echo "  nvcc           : $([ $HAVE_NVCC = 1 ] && echo yes || echo NO)"
echo "  usable GPU     : $([ $HAVE_GPU = 1 ] && echo yes || echo NO)"

if [ "$HAVE_REF" = 0 ]; then
  echo
  echo "FATAL no reference tree.  Every generator here links the pristine" >&2
  echo "      reference implementation, so nothing below can run without it." >&2
  echo "      Fix it with:  make reference" >&2
  exit 2
fi
if [ "$HAVE_AVX2" = 0 ]; then
  echo
  echo "FATAL the KAT generators ARE the AVX2 reference; on a host without" >&2
  echo "      AVX2 they do not answer wrongly, they SIGILL." >&2
  exit 2
fi

# A key.  None ships with the artifact on purpose (a shipped key invites the
# suspicion that the vectors were fitted to it), so mint one -- with the GPU
# collector if it is built, otherwise with the CPU one, which is enough here.
KEY="${HPA_KEY:-$HPA_HERE/bin/hpa.key}"
if [ ! -f "$KEY" ] && [ ! -x "$HPA_HERE/bin/hpa_gpu_collector" ] \
   && [ -x "$HPA_ART/collector/bin/collector" ]; then
  mkdir -p "$(dirname "$KEY")"
  echo "  minting a key with the CPU collector"
  "$HPA_ART/collector/bin/collector" keygen "$KEY" >/dev/null || true
fi
if ! hpa_key; then
  echo "FATAL no key and no collector to make one." >&2
  echo "      Build one:  make build HPA_MODE=5    (or: make gpu)" >&2
  exit 2
fi
echo "  key            : $KEY"

# ----------------------------------------------------- 1. the hint chain, CPU
# First because it is the only part that needs no GPU: on a CPU-only host it is
# the one thing here that still constitutes evidence.
hintchain_host() {
  bash "$HPA_HERE/build_hintchain.sh" gen > "$WORK/build_hintchain.log" 2>&1 || {
    echo "  build_hintchain.sh failed:"; tail -8 "$WORK/build_hintchain.log"; return 1; }
  "$HPA_HERE/bin/hintchain_kat_gen" "$WORK/hintchain.kat" "$HC_NSIG" "$KEY" \
      "$HC_UNIT" > "$WORK/hintchain_gen.log" 2>&1 || {
    echo "  hintchain_kat_gen failed:"; tail -8 "$WORK/hintchain_gen.log"; return 1; }
  bash "$HPA_HERE/mutation_hintchain.sh" "$WORK/hintchain.kat"
}
RECON_N="$N_HC"; RECON_RE="$HC_OUTCOME_RE"
part "mod-2q hint chain: $N_HC mutants, $E_HC declared equivalent, the rest must be caught (host, no GPU needed)" hintchain_host

if [ "$HAVE_NVCC" = 0 ] || [ "$HAVE_GPU" = 0 ]; then
  banner "the CUDA parts"
  skip "NTT mutants"            "needs nvcc and a GPU"
  skip "symmetric mutants"      "needs nvcc and a GPU"
  skip "reject/pack mutants"    "needs nvcc and a GPU"
  skip "hint chain on the GPU"  "needs nvcc and a GPU"
  skip "hyperball negative controls" "needs nvcc and a GPU"
else
  # ------------------------------------------------------------- 2. the NTT --
  # build_ntt_kat.sh is a prerequisite AND the staleness guard on
  # gpu/hpa_ntt_consts.h; see the header of this file.
  ntt_mutants() {
    bash "$HPA_HERE/build_ntt_kat.sh" > "$WORK/build_ntt.log" 2>&1 || {
      echo "  build_ntt_kat.sh failed (this is also the hpa_ntt_consts.h"
      echo "  staleness check -- read the log before assuming a build problem):"
      tail -8 "$WORK/build_ntt.log"; return 1; }
    grep -q 'hpa_ntt_consts.h is current' "$WORK/build_ntt.log" \
      && echo "  hpa_ntt_consts.h still matches the reference consts.c"
    # The UNMUTATED kernel must pass first.  Without this the mutants prove
    # nothing: on a kernel that is already broken every mutant "fails" too, and
    # the report reads exactly the same as a healthy one.  The reject/pack and
    # hint-chain harnesses check their own baseline; the NTT one does not, so
    # the baseline KAT is run here.
    bash "$HPA_HERE/run_ntt_kat.sh" "$NTT_ITEMS" > "$WORK/ntt_baseline.log" 2>&1 \
      && grep -q 'NTT KAT: all ops byte-identical' "$WORK/ntt_baseline.log" || {
      echo "  the UNMUTATED NTT KAT does not pass, so nothing the mutants say"
      echo "  below would mean anything:"
      grep -E 'FAILED|FAIL' "$WORK/ntt_baseline.log" | head -8; return 1; }
    echo "  baseline NTT KAT: all six ops byte-identical to the reference"
    bash "$HPA_HERE/mutation_test_ntt.sh" "$NTT_ITEMS"
  }
  part "NTT layer: $N_NTT mutants must be caught" ntt_mutants

  # ------------------------------------------ 3. the symmetric components ----
  symgen_mutants() {
    bash "$HPA_HERE/build_symgen_gen.sh" > "$WORK/build_symgen.log" 2>&1 || {
      echo "  build_symgen_gen.sh failed:"; tail -8 "$WORK/build_symgen.log"; return 1; }
    mkdir -p "$WORK/symgen"
    ( cd "$WORK/symgen" && "$HPA_HERE/bin/kat_symgen_gen" . "$SYMGEN_ITEMS" "$KEY" ) \
      > "$WORK/symgen_gen.log" 2>&1 || {
      echo "  kat_symgen_gen failed:"; tail -8 "$WORK/symgen_gen.log"; return 1; }
    # Same argument as for the NTT above: the unmutated checker must pass, or
    # the fourteen "caught" lines below are indistinguishable from fourteen
    # lines produced by a component that was broken to begin with.
    bash "$HPA_HERE/build_symgen_check.sh" > "$WORK/build_symgen_check.log" 2>&1 || {
      echo "  build_symgen_check.sh failed:"; tail -8 "$WORK/build_symgen_check.log"; return 1; }
    "$HPA_HERE/bin/kat_symgen_check" "$WORK/symgen" > "$WORK/symgen_baseline.log" 2>&1
    grep -q 'VERDICT: PASS' "$WORK/symgen_baseline.log" || {
      echo "  the UNMUTATED symmetric-component KAT does not pass:"
      grep -E '\] FAIL|VERDICT' "$WORK/symgen_baseline.log" | head -8; return 1; }
    echo "  baseline symmetric KAT: $(grep -c '\] PASS' "$WORK/symgen_baseline.log" || true) checks pass"
    bash "$HPA_HERE/mutation_test_symgen.sh" "$WORK/symgen"
  }
  part "symmetric components: $N_SYM mutants must be caught" symgen_mutants

  # ------------------------------------------------- 4. reject and pack ------
  # Self-building: it copies the sources to a scratch directory and points the
  # real runner at them, so the tree is never written to.
  part "reject/pack: $N_REJ mutants, $E_REJ of them proven equivalent" \
    bash "$HPA_HERE/mutation_test_rejpack.sh" "$REJ_ENC" "$REJ_NORM" "$REJ_DEC"

  # ---------------------------------------------- 5. the hint chain, on GPU --
  RECON_N="$N_HCG"; RECON_RE="$HC_OUTCOME_RE"
  part "mod-2q hint chain on the GPU: $N_HCG mutants, $E_HCG declared equivalent, the same defects compiled into the CUDA kernels" \
    bash "$HPA_HERE/mutation_hintchain_gpu.sh" "$WORK/hcgpu" "$HC_NSIG" "$HC_UNIT"

  # --------------------------------------- 6. hyperball negative controls ----
  hyperball_negctl() {
    bash "$HPA_HERE/build_hyperball_kat.sh" > "$WORK/build_hb.log" 2>&1 || {
      echo "  build_hyperball_kat.sh failed:"; tail -12 "$WORK/build_hb.log"; return 1; }
    grep -q 'VERDICT: ALL COMPONENTS BIT-EXACT' "$WORK/build_hb.log" || {
      echo "  the UNMUTATED hyperball KAT does not pass, so nothing a negative"
      echo "  control says below would mean anything:"
      grep -E 'mismatched|VERDICT' "$WORK/build_hb.log" | tail -12; return 1; }
    echo "  baseline hyperball KAT: all components bit-exact"
    bash "$HPA_HERE/gpu_negctl.sh"
  }
  part "hyperball sampler: $N_NEG negative controls must be rejected" hyperball_negctl
fi

# ------------------------------------------------------------------ summary --
banner "mutation suite summary"
for x in "${CAUGHT[@]:-}";  do [ -n "$x" ] && echo "  PASS     $x"; done
for x in "${SKIPPED[@]:-}"; do [ -n "$x" ] && echo "  NOT RUN  $x"; done
for x in "${FAILED[@]:-}";  do [ -n "$x" ] && echo "  FAIL     $x"; done
echo
nfail=0; for x in "${FAILED[@]:-}";  do [ -n "$x" ] && nfail=$((nfail+1)); done
nskip=0; for x in "${SKIPPED[@]:-}"; do [ -n "$x" ] && nskip=$((nskip+1)); done
if [ "$nfail" -gt 0 ]; then
  echo "MUTATION SUITE: FAIL -- $nfail part(s) did not catch what they must." >&2
  echo "A test that runs and cannot reject reports success forever; that is the" >&2
  echo "failure being reported here, not a flaky run." >&2
  exit 1
fi
if [ "$nskip" -gt 0 ]; then
  echo "MUTATION SUITE: INCOMPLETE -- $nskip part(s) could not run on this host."
  echo "Everything that ran, caught everything it had to.  This is not a pass:"
  echo "the parts listed NOT RUN above have said nothing either way."
  exit 2
fi
echo "MUTATION SUITE: PASS -- every mutant caught or declared equivalent, every control rejected."
