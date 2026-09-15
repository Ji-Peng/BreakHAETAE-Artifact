#!/usr/bin/env bash
# Does the NTT KAT actually have teeth?
#
# A KAT that passes proves nothing until you have seen it fail for the right
# reason.  This project has been burned by a CUDA kernel that passed a
# 4096-candidate KAT and was still wrong on 2.3% of inputs, because the KAT
# never reached the range where the bug lived.  So: deliberately break the
# kernel five ways and require every break to be caught.
#
# Mutation E is the interesting one.  It makes the butterfly BELIEVE the comment
# in poly.c -- "coefficients can grow by up to 8*Q" -- by truncating the
# multiplicand to 20 bits (8Q = 2^18.98).  Real signer data never exceeds ~3.5Q,
# so a KAT built only from realistic inputs passes it; the wider classes are
# what fail.  The per-class breakdown below shows exactly which ones caught it.
#
# The FIRST version of mutation E truncated the 64-bit vpmuldq PRODUCT to 56
# bits and was not caught -- correctly so, and worth recording.  Of the three
# multiplies in a butterfly, only zeta_qinv*h can reach 2^62, and its high bits
# are immediately discarded (the next vpmuldq consumes only the low dword), so
# truncating them is a semantic no-op.  The other two, zeta*h and Q*m, stay
# below 2^48.  That is a measurement, not a blind spot.
#
# The mutations are applied to a COPY of hpa_ntt.cuh in a scratch dir; the
# production header is never edited.
#
# ---------------------------------------------------------------------------
# THREE OUTCOMES, NOT TWO
#
#   CAUGHT        the checker ran to completion over the items it was asked for
#                 and reported a byte difference.
#   SURVIVED      the checker ran to completion over those same items and found
#                 no difference.  The KAT is blind to this mutation.
#   INCONCLUSIVE  the sed did not apply, the mutant did not build, the generator
#                 died, the checker never reached a verdict, or its verdict and
#                 its exit status disagree.  Nothing was measured, so nothing is
#                 scored -- in either direction.
#
# Until 2026-08-29 there were two.  The verdict was the single negative test
# "the checker did not print PASS", so EVERY way of failing to run counted as a
# catch.  Both statuses of the generator|checker pipeline were discarded, and
# so was the checker's exit 2, which is precisely how it reports "no KAT header
# on stdin" -- what a generator that dies before writing its header produces.
# Stubbing the generator to fail on `gen` (and nothing else) made the shipped
# script print "all 5 mutants caught" and exit 0 having compared zero items;
# the same mutant that reads SURVIVED on a healthy host read "caught" on that
# broken one.  Each verdict therefore now needs POSITIVE evidence: a verdict
# line that names the op, an item count equal to the count asked for, and an
# exit status that agrees with the line.
#
# THE DENOMINATOR IS DECLARED, NOT DERIVED
#
# Getting the branching right is only half of it.  Until 2026-08-30 the total
# printed at the end was the SUM of the three counters, so it agreed with
# itself no matter what happened: a `score` line that silently stopped running
# would have left the script printing "all 4 mutants caught", exit 0, with
# nothing anywhere to compare 4 against.  That is the same shape as the bug the
# sibling rejpack harness shipped with -- a number derived from what happened
# rather than checked against what was supposed to happen -- which is how three
# declared-equivalent survivors came to be counted in both halves of one
# sentence and 49 was published as 52.  The count of `score` lines in this file
# is now read back out of the file and the tally must equal it, or the run is
# fatal and none of the numbers above it may be quoted.
#
# For the same reason a catch now needs its own count to be positive.  "The
# checker printed FAIL" and "the checker found items that differ" are the same
# fact only for as long as the checker's FAIL line keeps its present shape.
#
# EXIT CODES
#   0  every mutant was caught
#   1  a mutant survived -- a hole in the KAT
#   2  a mutant could not be scored, or the tally did not add up.  This is NOT
#      a pass.  An inconclusive mutant has said nothing, and a harness that
#      reads silence as a catch is the thing this file exists to prevent.
# ---------------------------------------------------------------------------
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
HPA_HERE="$HERE"
HPA_ART="$(cd "$HERE/.." && pwd)"
. "$HERE/kat_common.sh"
BIN="$HERE/bin"
N="${1:-16384}"
ARCH="${NVCC_ARCH:-sm_89}"
ARCH="${ARCH%% *}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Print a diagnostic file, or say plainly that there was not one to print.
# "it printed nothing" and "it never ran" are different facts about a failure
# and must not come out as the same sentence.
quote_diag() { # $1=file $2=who
  if [ ! -f "$1" ]; then
    echo "        ($2 left no stderr at all -- it was never started)"
  elif [ ! -s "$1" ]; then
    echo "        ($2 failed without printing anything on stderr)"
  else
    sed -n '1,8p' "$1" | sed 's/^/        /'
  fi
}

[ -x "$BIN/kat_ntt_gen" ] || { echo "build first: ./build_ntt_kat.sh" >&2; exit 2; }
hpa_key || exit 2
QD="$WORK/qd.bin"
# The twiddle blob every mutant is checked against. Its status used to be
# discarded; a blob that is missing or short makes the checker exit 2 on every
# single mutant, which under the old two-outcome rule read as a clean sweep of
# catches. The two ways it can go wrong get two different messages.
"$BIN/kat_ntt_gen" consts > "$QD" 2>"$WORK/consts.err"
QRC=$?
if [ "$QRC" -ne 0 ]; then
  echo "FATAL kat_ntt_gen consts exited $QRC; there is no reference twiddle" >&2
  echo "      blob to check any mutant against." >&2
  quote_diag "$WORK/consts.err" "kat_ntt_gen consts" >&2
  exit 2
fi
if [ ! -s "$QD" ]; then
  echo "FATAL kat_ntt_gen consts succeeded but wrote an EMPTY blob to $QD." >&2
  echo "      That is a different fault from failing to run, and it is the" >&2
  echo "      quieter one: the checker would exit 2 on every mutant." >&2
  exit 2
fi

mutate() { # $1=name $2=op $3..=sed scripts -> 0 caught / 1 survived / 2 inconclusive
  local name="$1" op="$2"; shift 2
  # If this cp fails the sed below edits nothing, cmp compares a missing file,
  # and the mutant that gets built is whatever the previous iteration left
  # behind. Staging is a precondition, not a step whose status can be dropped.
  if ! cp "$HERE/hpa_ntt.cuh" "$HERE/hpa_ntt_consts.h" "$HERE/kat_ntt_check.cu" \
          "$HERE/kat_ntt_format.h" "$WORK/"; then
    echo "  $name: INCONCLUSIVE -- could not stage the scratch copy of the"
    echo "        sources, so nothing was mutated and nothing was measured."
    return 2
  fi
  for s in "$@"; do
    sed -i "$s" "$WORK/hpa_ntt.cuh"
  done
  if cmp -s "$HERE/hpa_ntt.cuh" "$WORK/hpa_ntt.cuh"; then
    echo "  $name: INCONCLUSIVE -- the sed did not apply, so no mutation was"
    echo "        introduced and whatever ran below was not about one."
    return 2
  fi
  if ! nvcc -O3 -std=c++14 -gencode arch=compute_${ARCH#sm_},code=$ARCH \
       -I"$WORK" "$WORK/kat_ntt_check.cu" -o "$WORK/chk" 2>"$WORK/nvcc.err"; then
    echo "  $name: INCONCLUSIVE -- the mutant did not compile, so it was never"
    echo "        run and the KAT was never given a chance to see it."
    quote_diag "$WORK/nvcc.err" "nvcc"
    return 2
  fi

  local out="$WORK/chk.out" generr="$WORK/gen.err"
  rm -f "$out" "$generr"
  # Run from the scratch dir: the checker dumps every failing item to its cwd,
  # and by design most mutants fail, so from the source dir it would carpet the
  # tree with kat_fail_*.bin.
  #
  # BOTH halves of this pipeline have their status read. `set -o pipefail` is
  # deliberately not used here, and not only for the reason recorded in
  # kat_common.sh (hpa_katwork takes a VALUE, not a status, from `df -Pm | awk`,
  # so pipefail would turn an unusual mount into an abort): it would not answer
  # the question either way. pipefail collapses "the generator died" and "the
  # checker died" into one non-zero bit, and this script has to tell those two
  # apart from each other AND from "the checker ran and disagreed" -- which is
  # exit 1 and is the outcome we are hoping for. PIPESTATUS reads both without
  # changing how any other pipeline in this tree behaves. The generator's
  # stderr is kept rather than sent to /dev/null so that when the generator is
  # the half that failed, its own diagnosis can be printed instead of being
  # inferred from the checker's silence.
  local -a st
  "$BIN/kat_ntt_gen" gen "$op" "$N" 4242 "$KEY" 512 2>"$generr" \
     | ( cd "$WORK" && ./chk --consts "$QD" ) > "$out" 2>&1
  st=("${PIPESTATUS[@]}")     # must be the very next command
  local grc="${st[0]}" crc="${st[1]}"

  if [ "$grc" -ne 0 ]; then
    echo "  $name ($op): INCONCLUSIVE -- the KAT GENERATOR exited $grc, so the"
    echo "        checker was handed a truncated or empty stream (it exited"
    echo "        $crc). This says nothing at all about the mutation."
    quote_diag "$generr" "the generator"
    return 2
  fi

  # Positive evidence only: the checker's own verdict line, which names the op
  # and carries the item count. A run that never printed one has not answered.
  local verdict="" nitems="" nbad=""
  if grep -q '^\[check\] PASS ' "$out"; then
    verdict=PASS
    nitems=$(sed -n 's/^\[check\] PASS [^:]*: [0-9]* \/ \([0-9]*\) items byte-identical.*/\1/p' "$out" | head -1)
    nbad=0
  elif grep -q '^\[check\] FAIL ' "$out"; then
    verdict=FAIL
    nbad=$(sed -n   's/^\[check\] FAIL [^:]*: \([0-9]*\) \/ [0-9]* items differ.*/\1/p' "$out" | head -1)
    nitems=$(sed -n 's/^\[check\] FAIL [^:]*: [0-9]* \/ \([0-9]*\) items differ.*/\1/p' "$out" | head -1)
  fi

  if [ -z "$verdict" ]; then
    # One of the checker's other exits looks enough like a catch to be worth
    # naming: a qdata mismatch also prints FAIL and also exits 1, but it means
    # the vendored hpa_ntt_consts.h no longer matches the reference consts.c.
    # No mutation here touches that header, so it is a staleness failure of the
    # harness, never a mutant being caught.
    if grep -q '^FAIL qdata\|^FAIL __constant__ qdata' "$out"; then
      echo "  $name ($op): INCONCLUSIVE -- the consts blob compiled into the"
      echo "        checker disagrees with the reference. hpa_ntt_consts.h is"
      echo "        stale; no mutation here touches it, so this is not a catch."
      echo "        Re-run build_ntt_kat.sh, which is the staleness guard."
    else
      echo "  $name ($op): INCONCLUSIVE -- the checker exited $crc without ever"
      echo "        reaching a verdict, so no items were compared. It said:"
      quote_diag "$out" "the checker"
    fi
    return 2
  fi

  # The line and the status must agree with each other, and the checker must
  # have seen the items that were asked for. A generator that writes a
  # well-formed header honestly declaring nitems=0 makes the checker print
  # "PASS 0 / 0 items byte-identical" and exit 0 -- a clean bill of health for
  # a comparison that never happened.
  local want=1
  if [ "$verdict" = PASS ]; then want=0; fi
  if [ "$crc" -ne "$want" ]; then
    echo "  $name ($op): INCONCLUSIVE -- the checker printed $verdict but exited"
    echo "        $crc (a $verdict is exit $want). Its own two answers disagree,"
    echo "        so neither is taken."
    return 2
  fi
  if [ -z "$nitems" ] || [ "$nitems" != "$N" ]; then
    echo "  $name ($op): INCONCLUSIVE -- the checker compared ${nitems:-an unreadable number of}"
    echo "        items, not the $N asked for. A short stream is not a result."
    return 2
  fi

  if [ "$verdict" = PASS ]; then
    echo "  $name ($op): *** SURVIVED (NOT CAUGHT) -- the KAT is blind to this ***"
    echo "        $nitems/$N items compared, 0 differ."
    return 1
  fi
  # A catch is "the comparison reported a difference", so the difference has to
  # be there to read. The checker only prints FAIL with nbad > 0 today; if that
  # line ever changes shape, an unparsed count would otherwise be scored as a
  # catch and printed as "caught, /8192" -- exactly the tell the old
  # two-outcome version left behind and nothing looked at. Written as a pattern
  # test rather than `[ "$nbad" -le 0 ]`, because on a non-numeric string that
  # arithmetic test errors and returns 2 -- non-zero, i.e. FALSE -- so the
  # unreadable count it exists to catch would sail straight through it.
  case "$nbad" in
    ''|*[!0-9]*|0)
      echo "  $name ($op): INCONCLUSIVE -- the checker printed FAIL but the number"
      echo "        of differing items read back as '${nbad:-empty}'. A catch with"
      echo "        no differing item is not a catch; the verdict line was not"
      echo "        understood, so it is not scored."
      return 2 ;;
  esac
  echo "  $name ($op): caught, $nbad/$nitems items differ"
  # Display only, and its status is not read: the middle `awk '$NF !~ /^0$/'`
  # this used to carry could never filter anything, because $NF on a raw class
  # line is the trailing "Q" of "|max|=3.13 Q". The final awk does the work.
  grep '^\[check\] class' "$out" \
    | sed -n 's/\[check\] \(class [0-9]* [^ ]*\) *ok=\([0-9]*\) *bad=\([0-9]*\).*/      \1 bad=\3/p' \
    | awk '$NF != "bad=0"'
  return 0
}

ncaught=0; nsurvived=0; ninconc=0
survived=(); inconclusive=()

# The number of mutants this script says it injects, read back out of the
# script itself so the two cannot drift: add a mutant and the expected count
# follows it, remove one and it follows that too. Read here, before anything
# has run, so the denominator is fixed independently of the outcome it will be
# used to check.
ndeclared=$(grep -c '^score "' "$0")
if [ "${ndeclared:-0}" -lt 1 ]; then
  echo "FATAL could not read the mutant list back out of $0, so there would be" >&2
  echo "      no declared count to check the scored mutants against and the" >&2
  echo "      total below would only agree with itself." >&2
  exit 2
fi

score() { # same arguments as mutate; records the outcome under its own name
  local rc
  mutate "$@"
  rc=$?
  case "$rc" in
    0) ncaught=$((ncaught+1)) ;;
    1) nsurvived=$((nsurvived+1)); survived+=("$1") ;;
    *) ninconc=$((ninconc+1));     inconclusive+=("$1") ;;
  esac
}

echo "mutation test ($ndeclared mutants declared, N=$N items each, arch=$ARCH)"

score "A wrong odd-lane twiddle (movshdup->movsldup)" ntt \
  's/y15 = ym_movshdup(_y2);/y15 = ym_movsldup(_y2);/'

score "B lost qword carry in the accumulator (addq->add)" pointwise_acc \
  's/se = ym_addq(se, pe);/se = ym_add(se, pe);/'

score "C forward butterfly output sign flipped" ntt \
  's/(h) = ym_add(_y12, _y13);/(h) = ym_sub(_y12, _y13);/'

score "D shuffle2 blend immediate 0xAA->0x55" ntt \
  's/_t = ym_blend(_a, _t, 0xAA);/_t = ym_blend(_a, _t, 0x55);/'

score "E butterfly trusts the '8Q' comment (multiplicand cut to 20 bits)" ntt \
  's|(h) = ym_pmuldq((zh0), (h));|{ hpa_ymm _tt=(h); for(int _i=0;_i<8;_i++) _tt.d[_i]=(uint32_t)(((int32_t)_tt.d[_i]<<12)>>12); (h)=ym_pmuldq((zh0),_tt); }|'

# Every mutant must land in exactly one of caught / survived / inconclusive.
# A `score` line that is present but does not run shows up here as a tally that
# does not add up, and that is fatal rather than rounded away: a wrong number
# here is precisely the failure this block exists to end.
ntotal=$((ncaught + nsurvived + ninconc))
echo
if [ "$ntotal" -ne "$ndeclared" ]; then
  echo "FATAL $ntotal mutant(s) were scored but this script declares" >&2
  echo "      $ndeclared. Every mutant must land in exactly one of caught /" >&2
  echo "      survived / inconclusive; the accounting is broken in a way this" >&2
  echo "      script did not anticipate, so do not quote any number above." >&2
  exit 2
fi
if [ "$nsurvived" -gt 0 ]; then
  echo "mutation test: $nsurvived of $ntotal mutant(s) SURVIVED -- the KAT is blind to:"
  for m in "${survived[@]}"; do echo "    $m"; done
fi
if [ "$ninconc" -gt 0 ]; then
  echo "mutation test: $ninconc of $ntotal mutant(s) COULD NOT BE SCORED:"
  for m in "${inconclusive[@]}"; do echo "    $m"; done
fi
if [ "$nsurvived" -gt 0 ]; then
  echo "A surviving mutant is a hole in the KAT, not a flaky run."
  exit 1
fi
if [ "$ninconc" -gt 0 ]; then
  echo "An inconclusive mutant is not a caught mutant: those runs measured"
  echo "nothing. Fix the harness and re-run before reading any number here."
  exit 2
fi
echo "mutation test: all $ncaught of $ndeclared mutants caught"
