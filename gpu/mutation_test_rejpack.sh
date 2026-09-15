#!/usr/bin/env bash
# A KAT that cannot fail proves nothing. This breaks hpa_rejpack.cuh in ways a
# careful person would plausibly write, on a SCRATCH COPY (the production
# header is never touched), and requires the KAT to catch every one.
#
# Each mutant is a realistic mistake, not a random corruption:
#   RANS_NO_RENORM_LOOP  renormalise with `if` instead of `while` -- correct
#                        whenever one byte suffices, which is most of the time
#   RANS_FLUSH_3         flush 3 bytes instead of 4 (a plausible misreading of
#                        RansEncFlush, which writes ptr[0..3])
#   RANS_HEADROOM_LE     `<= 4` instead of `< 4` on the memory-safety bail
#   RANS_Q_SHIFT32       bake the +32 into rcp_shift, as the reference's own
#                        comment invites on a 64-bit platform
#   H_CUT_STRICT         `<=` instead of `<` on the low side of the forbidden
#                        band, so h == H_CUT is wrongly rejected
#   H_MAP_GE             remap with `>=` instead of `>`, off by one symbol
#   H_SIGNED_CMP         do encode_h's range test in int32 instead of uint32
#   HB_RANGE_LE          `<` instead of `<=` on the hb_z1 alphabet bound
#   PACK_WINDOW_254      BASE+254 instead of BASE+255 for the one-byte offset
#   PACK_LOWER_OFF       the lower end of the size window, off by 40
#   PACK_NO_TOTAL        drop the "signature too big" total-size test
#   REJECT2_UNGATED      forget to gate reject2 on bit 1 of the branch byte
#   REJECT1_FLIP         swap the operands of reject1's subtraction
#   ROUND_HIGHBITS_LSR   logical instead of arithmetic shift in poly_highbits
#   LOWBITS_NO_CENTER    drop the centring correction in poly_lowbits
#   B1SQ_OFF_ONE         B1SQ off by one (a "surely harmless" transcription)
#
# Usage: ./mutation_test_rejpack.sh [n_encode] [n_norm] [n_decomp]
#
# ---------------------------------------------------------------------------
# FOUR OUTCOMES, NOT TWO
#
#   CAUGHT        the KAT reported a mismatch, or the mutant failed to compile,
#                 or it hung and was killed.  The defect was noticed.
#   SURVIVED, DECLARED EQUIVALENT
#                 the KAT ran clean AND there is an argument (see EQUIVALENT
#                 below) that no reachable input can tell the mutant from the
#                 original.  That argument is a CLAIM somebody can overturn, so
#                 these are reported BY NAME, never folded into a total.
#   SURVIVED, NOT DECLARED
#                 the KAT ran clean and nobody has argued it could not have
#                 done otherwise.  A blind spot in the KAT; exits non-zero.
#   INCONCLUSIVE  the mutation did not change the file, or the run failed for
#                 some reason that is not the KAT noticing.  Nothing was
#                 measured, so nothing is scored -- and it exits non-zero,
#                 because a harness that reads silence as a catch is the thing
#                 this file exists to prevent.
#
# Until 2026-08-29 there were two counters and a declared-equivalent SURVIVOR
# incremented the CATCH counter, so this part printed "caught 16 / 16" when it
# had caught 13 and three had survived.  The per-mutant verdicts were right the
# whole time; only the accounting was wrong -- and the artifact-level total
# built on it ("52 caught, 5 declared-equivalent survivors") therefore counted
# those same three mutants in BOTH halves of one sentence.
# ---------------------------------------------------------------------------
set -u
shopt -s extglob
HERE="$(cd "$(dirname "$0")" && pwd)"
NENC="${1:-8192}"
NNORM="${2:-8192}"
NDEC="${3:-1024}"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp "$HERE"/*.cuh "$HERE"/*.h "$HERE"/*.cu "$HERE"/*.c "$WORK"/ 2>/dev/null
mkdir -p "$WORK/bin/obj"
# Run the REAL runner, told to take its sources from the scratch copy. That way
# the harness cannot drift from the script it is supposed to be exercising, and
# nothing under the repo is ever written to.
export HPA_KAT_SRCDIR="$WORK"
KAT="$HERE/kat_rejpack_run.sh"

# Mutants that are PROVABLY unable to change the output, kept in the suite so
# the claim is re-tested on every run rather than asserted once:
#
#   H_MAP_GE  `tmp >= H_CUT+OFFSET_H` instead of `>`. The two differ only at
#             tmp == H_CUT+OFFSET_H == 487, and that value is already rejected
#             by the forbidden-band test on the line above (H_CUT < 487 <=
#             H_CUT+OFFSET_H), so the remap is unreachable there.
#   RANS_Q_SHIFT32  `(uint32_t)(prod >> 32) >> rcp_shift` vs
#             `(uint32_t)(prod >> (32 + rcp_shift))`. prod is at most 2^64, so
#             prod >> 32 is below 2^32 and the uint32 cast is lossless; the two
#             then perform the same shift on the same value. The reference's own
#             comment invites this rewrite ("just bake the +32 into rcp_shift"),
#             which is why it is in the suite: someone will eventually make it.
#   H_SIGNED_CMP  encode_h's band test in int32 rather than uint32. The two
#             agree for every tmp in [0, 2^31). h reaches encode_h only through
#             polyveck_caddDQ2ALPHA, whose output is in [0, 503], so they agree
#             on every reachable input. They differ only for negative h -- where
#             the REFERENCE indexes esyms_h[] out of bounds and has no defined
#             behaviour to compare against, so there is nothing to test.
EQUIVALENT="H_MAP_GE|RANS_Q_SHIFT32|H_SIGNED_CMP"

MUTANTS="RANS_NO_RENORM_LOOP RANS_FLUSH_3 RANS_HEADROOM_LE RANS_Q_SHIFT32 \
H_CUT_STRICT H_MAP_GE H_SIGNED_CMP HB_RANGE_LE PACK_WINDOW_254 PACK_LOWER_OFF PACK_NO_TOTAL \
REJECT2_UNGATED REJECT1_FLIP ROUND_HIGHBITS_LSR LOWBITS_NO_CENTER B1SQ_OFF_ONE"

apply() {
  local m="$1" f="$WORK/hpa_rejpack.cuh"
  cp "$HERE/hpa_rejpack.cuh" "$f"
  case "$m" in
  RANS_NO_RENORM_LOOP)
     python3 - "$f" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
s=s.replace("""    if (x >= x_max) {
        do {
            (*pos)++;
            x >>= 8;
        } while (x >= x_max);
    }""","""    if (x >= x_max) {
        (*pos)++;
        x >>= 8;
    }""")
open(p,'w').write(s)
PY
     ;;
  RANS_FLUSH_3)      sed -i 's/pos += 4; \/\* RansEncFlush writes exactly 4 bytes \*\//pos += 3;/; s/^    pos += 4;$/    pos += 3;/' "$f" ;;
  RANS_HEADROOM_LE)  sed -i 's/size_h - pos < 4/size_h - pos <= 4/; s/size_hb - pos < 4/size_hb - pos <= 4/' "$f" ;;
  RANS_Q_SHIFT32)    sed -i 's/>> 32) >>\n *s->rcp_shift/>> 32) >> s->rcp_shift/' "$f"
                     python3 - "$f" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
s=s.replace(""">> 32) >>
                 s->rcp_shift;""",""">> (32 + s->rcp_shift));""")
open(p,'w').write(s)
PY
                     ;;
  H_CUT_STRICT)      sed -i 's/if ((uint32_t)HPA_H_CUT < tmp \&\&/if ((uint32_t)HPA_H_CUT <= tmp \&\&/' "$f" ;;
  H_MAP_GE)          sed -i 's/tmp = (tmp > (uint32_t)(HPA_H_CUT + HPA_OFFSET_H))/tmp = (tmp >= (uint32_t)(HPA_H_CUT + HPA_OFFSET_H))/' "$f" ;;
  H_SIGNED_CMP)      python3 - "$f" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
s=s.replace("""        uint32_t tmp = (uint32_t)h[i - 1];
        if ((uint32_t)HPA_H_CUT < tmp &&
            tmp <= (uint32_t)(HPA_H_CUT + HPA_OFFSET_H))
            return 0;
        tmp = (tmp > (uint32_t)(HPA_H_CUT + HPA_OFFSET_H))
                  ? tmp - (uint32_t)HPA_OFFSET_H
                  : tmp;""","""        int32_t tmp = h[i - 1];
        if (HPA_H_CUT < tmp && tmp <= (HPA_H_CUT + HPA_OFFSET_H))
            return 0;
        tmp = (tmp > (HPA_H_CUT + HPA_OFFSET_H)) ? tmp - HPA_OFFSET_H : tmp;""")
open(p,'w').write(s)
PY
                     ;;
  HB_RANGE_LE)       sed -i 's/if (tmp < 0 || HPA_M_HB_Z1 <= tmp) return 0;/if (tmp < 0 || HPA_M_HB_Z1 < tmp) return 0;/' "$f" ;;
  PACK_WINDOW_254)   sed -i 's/HPA_BASE_ENC_H + 255/HPA_BASE_ENC_H + 254/; s/HPA_BASE_ENC_HB_Z1 + 255/HPA_BASE_ENC_HB_Z1 + 254/' "$f" ;;
  # The LOWER bound of the window. size_h < BASE_ENC_H is unreachable (the
  # encoder's floor is 393 > 358), so mutating it would be an equivalent
  # mutant and prove nothing; size_hb < BASE_ENC_HB_Z1 IS reachable, so that
  # is the one worth breaking.
  PACK_LOWER_OFF)    sed -i 's/size_hb < (uint32_t)HPA_BASE_ENC_HB_Z1/size_hb < (uint32_t)(HPA_BASE_ENC_HB_Z1 - 40)/' "$f" ;;
  PACK_NO_TOTAL)     python3 - "$f" <<'PY'
import sys
p=sys.argv[1]; s=open(p).read()
s=s.replace("""    if (32u + (uint32_t)(RP_L * RP_N) + 2u + size_hb + size_h >
        (uint32_t)HPA_CRYPTO_BYTES)
        return 1;""","")
open(p,'w').write(s)
PY
                     ;;
  REJECT2_UNGATED)   sed -i 's/return r \& (uint64_t)((b \& 0x2) >> 1);/return r;/' "$f" ;;
  REJECT1_FLIP)      sed -i 's/return ((RP_B1SQ_LN2 - sq_z) >> 63) \& 1u;/return ((sq_z - RP_B1SQ_LN2) >> 63) \& 1u;/' "$f" ;;
  ROUND_HIGHBITS_LSR) sed -i 's|a2\[i\] = (int32_t)((uint32_t)a\[i\] + 128u) >> 8;|a2[i] = (int32_t)(((uint32_t)a[i] + 128u) >> 8);|' "$f" ;;
  LOWBITS_NO_CENTER) sed -i 's/a1\[i\] = lb - center;/a1[i] = lb;/' "$f" ;;
  B1SQ_OFF_ONE)      sed -i 's/#define RP_B1SQ 498849991ULL/#define RP_B1SQ 498849992ULL/' "$f" ;;
  esac
  # every mutant must actually change the file
  cmp -s "$f" "$HERE/hpa_rejpack.cuh" && return 1
  return 0
}

# One counter per outcome.  "caught" must mean caught: a survivor that is
# argued to be equivalent is a survivor, and adding it to the catch count is
# how this script came to overstate its own result.
CAUGHTCNT=0
EQUIVCNT=0;  EQUIVLIST=()    # survived, with a proof it cannot matter
BLINDCNT=0;  BLINDLIST=()    # survived, with no such proof
INCONCCNT=0; INCONCLIST=()   # never actually tested
echo "=== baseline (unmutated) ==="
cp "$HERE/hpa_rejpack.cuh" "$WORK/hpa_rejpack.cuh"
if ! bash "$KAT" "$NENC" "$NNORM" "$NDEC" >"$WORK/base.log" 2>&1; then
  echo "FATAL the unmutated KAT does not pass; nothing below is meaningful" >&2
  tail -20 "$WORK/base.log" >&2
  exit 1
fi
tail -4 "$WORK/base.log"

for m in $MUTANTS; do
  printf '%-22s ' "$m"
  if ! apply "$m"; then
    echo "INCONCLUSIVE (mutation did not change the source!)"
    INCONCCNT=$((INCONCCNT+1)); INCONCLIST+=("$m -- the mutation did not change the source")
    continue
  fi
  # A hard timeout, because a mutant can HANG rather than fail: RansEncPutSymbol
  # renormalises with `do { x >>= 8; } while (x >= x_max)`, which never
  # terminates if x_max is 0, and a wedged GPU kernel holds the device until it
  # is killed. A hang is a catch, but it must be REPORTED as a hang rather than
  # silently counted as a failure to build.
  RC=0
  timeout "${MUT_TIMEOUT:-180}" bash "$KAT" "$NENC" "$NNORM" "$NDEC" >"$WORK/m.log" 2>&1 || RC=$?
  if [ "$RC" -ne 0 ]; then
    if [ "$RC" -eq 124 ]; then
      echo "CAUGHT (hung -- killed after ${MUT_TIMEOUT:-180}s)"
      CAUGHTCNT=$((CAUGHTCNT+1))
      pkill -f kat_rejpack_check 2>/dev/null
      pkill -f kat_rejpack_gen 2>/dev/null
      continue
    fi
    # Distinguish "the KAT reported mismatches" from "it did not build".
    if grep -q 'mismatching -> FAIL' "$WORK/m.log"; then
      echo "CAUGHT   ($(grep -o '[0-9]* mismatching' "$WORK/m.log" | head -3 | tr '\n' ' '))"
      CAUGHTCNT=$((CAUGHTCNT+1))
    elif grep -qi 'error' "$WORK/m.log"; then
      echo "CAUGHT (at compile time)"
      CAUGHTCNT=$((CAUGHTCNT+1))
    else
      echo "FAILED to run, rc=$RC -- inconclusive, not a catch"
      INCONCCNT=$((INCONCCNT+1)); INCONCLIST+=("$m -- the harness could not run it, rc=$RC")
      tail -5 "$WORK/m.log" | sed 's/^/    /'
    fi
  else
    # Not automatically a defect in the KAT: a mutant can be EQUIVALENT, i.e.
    # provably unable to change the output on any reachable input. Those must
    # be argued individually and moved to the list below, never waved away by
    # widening the vectors until the noise disappears.
    # `case` alternation needs |, not spaces. Using a space-separated list here
    # silently matched nothing, so three documented-equivalent mutants were
    # reported as blind spots -- a false alarm is as bad as a missed one.
    case "$m" in
    @($EQUIVALENT))
      echo "survived (PROVABLY EQUIVALENT -- proof in the notes at the top)"
      EQUIVCNT=$((EQUIVCNT+1)); EQUIVLIST+=("$m") ;;
    *)
      echo "*** SURVIVED *** the KAT is blind to this defect"
      BLINDCNT=$((BLINDCNT+1)); BLINDLIST+=("$m") ;;
    esac
  fi
done

echo
NMUT=0; for m in $MUTANTS; do NMUT=$((NMUT+1)); done
TALLIED=$((CAUGHTCNT + EQUIVCNT + BLINDCNT + INCONCCNT))
echo "=== reject/pack mutants: $NMUT injected ==="
echo "  CAUGHT by the KAT ...................... $CAUGHTCNT"
echo "  SURVIVED, declared equivalent .......... $EQUIVCNT"
for x in "${EQUIVLIST[@]:-}"; do
  [ -n "$x" ] && echo "        $x -- a claim (proof in the notes at the top), not a catch"
done
echo "  SURVIVED, NOT declared -- blind spots ... $BLINDCNT"
for x in "${BLINDLIST[@]:-}"; do [ -n "$x" ] && echo "        $x"; done
echo "  INCONCLUSIVE, never tested ............. $INCONCCNT"
for x in "${INCONCLIST[@]:-}"; do [ -n "$x" ] && echo "        $x"; done

# Every mutant in the list must land in exactly one of those four buckets. If
# the tally does not add up, the numbers above are wrong in a way this script
# did not anticipate -- and a wrong number here is precisely the failure this
# block was rewritten to end, so it is fatal rather than cosmetic.
if [ "$TALLIED" -ne "$NMUT" ]; then
  echo "FATAL the tally ($TALLIED) does not match the mutant list ($NMUT);" >&2
  echo "      the accounting above is broken -- do not quote any of it." >&2
  exit 1
fi

echo
echo "caught $CAUGHTCNT / $NMUT  ($EQUIVCNT declared-equivalent survivor(s), $BLINDCNT blind spot(s), $INCONCCNT inconclusive)"
if [ "$BLINDCNT" -ne 0 ] || [ "$INCONCCNT" -ne 0 ]; then
  echo "reject/pack mutation test: FAIL" >&2
  exit 1
fi
echo "reject/pack mutation test: PASS"
