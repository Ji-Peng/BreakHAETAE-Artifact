/**
 * hpa_gpu_collector.cu -- the HAETAE-260 sample collector, on a GPU.
 *
 * Emits records BYTE-IDENTICAL to the CPU collector (collector/bin/collector)
 * for the same message band and the same key:
 *
 *     z1rnd (L*N i32) | pub_z2 (K*N i32) | c (N i32) | bdiag (1 i32)
 *     = (7+4+1)*256 + 1 = 3073 int32 = 12292 bytes
 *
 * Usage (deliberately the same as the CPU collector's, plus an `acc` mode
 * that folds the statistics on the GPU and never materialises the records):
 *     ./hpa_gpu_collector keygen <keyfile>
 *     ./hpa_gpu_collector run <num> <offset> <keyfile> <out>
 *     ./hpa_gpu_collector acc <num> <offset> <keyfile> <out.npz> \
 *             --pkhash <hex> --group <g> --worker <w> --slot <s> [--ckpt <n>]
 *     ./hpa_gpu_collector sig <num> <offset> <keyfile> <out.sigs>
 *             (the pack_sig arguments for each accepted signature, for
 *              gpu/run_sig_verify.sh; a handful of signatures, not a campaign)
 *
 * ---------------------------------------------------------------------------
 * PROVENANCE, LICENCE, AND WHAT HAS ACTUALLY BEEN TESTED
 * ---------------------------------------------------------------------------
 * This collector and the device headers it includes are a DERIVATIVE WORK of
 * the HAETAE reference implementation.  They are compiled against the pristine
 * upstream tree that scripts/fetch_reference.sh fetches from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2 at the pinned commit
 * 0896ebec2441804f13ce2fca9c942f32fc62805c, which is never patched; the kernels
 * are a hand transcription of that tree's signing routines; and two of the
 * headers (hpa_ntt_consts.h, hpa_rans_tables.h) reproduce upstream numeric
 * tables verbatim under the MIT grant recorded in ../THIRD_PARTY_NOTICES.md.
 * The code here is the authors' own, under the MIT licence in ../LICENSE.
 *
 * What has been tested is agreement with our CPU collector -- itself a driver
 * over the reference's compiled primitives -- on the instrumented record
 * stream, compared at the SIGNING CORE rather than at crypto_sign():
 * 100,000 records at each of five message-index bands including the 2^64
 * wraparound band, and at three further launch configurations, byte-identical
 * under cmp in every case.  Beneath that, each component (NTT, symmetric
 * primitives, hyperball sampler, reject/pack, mod-2q hint chain) has a
 * known-answer test whose expected values are RETURN VALUES OF THE REFERENCE'S
 * OWN C FUNCTIONS, and `make gpu-mutation` shows those tests can fail: 49
 * injected mutants caught, 5 declared-equivalent survivors, 4 sampler negative
 * controls each rejected.  Both generated constant headers were regenerated
 * from the pinned tree and are byte-identical to the shipped copies.
 *
 * That first figure read 52 here until 2026-08-30, and unlike most corrections
 * in this tree 52 was never right for any configuration: the reject/pack
 * harness incremented its CATCH counter for a survivor it had itself declared
 * equivalent, so three mutants were counted in both halves of one sentence.
 * The counter was fixed on 2026-08-29 and gpu/README.md was corrected to 49
 * the same day; this copy was missed.  Worth recording WHY it was missed,
 * because the same thing will happen again: the number falls at the end of a
 * wrapped comment line, so a search for the string "52 injected" does not find
 * "52\n * injected", and a search for the claim rather than the digits is what
 * turned it up.  Per part the suite reads 10+1 / 5+0 / 14+0 / 13+3 / 7+1
 * (caught + declared-equivalent), i.e. 49 caught and 5 declared equivalent
 * over 54 injected mutants; re-measured end to end on 2026-08-30.
 *
 * Since 2026-08-28 there is also an end-to-end check against the reference
 * VERIFIER, which is a different question from agreement with our own CPU
 * collector: `sig` mode below emits the four arguments of the reference's
 * pack_sig for each accepted signature, and gpu/run_sig_verify.sh packs them
 * with the reference's own pack_sig and hands the result to the reference's
 * own crypto_sign_verify. Read the scope of that literally: the signature
 * CONTENT (c, HighBits/LowBits(z1), h) is produced here, on the GPU, by the
 * same sign_one that writes the records; the entropy-coded CONTAINER around it
 * is built by upstream code on the host. So the claim it supports is "the
 * signatures this kernel computes are valid HAETAE-260 signatures under the
 * public key", not "this kernel emits signature bytes".
 *
 * NOT ESTABLISHED, and not to be written as if it were: nothing here compares
 * either collector against the reference's own crypto_sign() entry point (the
 * comparison is at the signing core, and the GPU never serialises a signature
 * itself), and the throughput figures come from one key on one GPU.
 *
 * ---------------------------------------------------------------------------
 * PARAMETER SET: HAETAE-260 ONLY
 * ---------------------------------------------------------------------------
 * Every device header here pins the HAETAE-260 geometry (N=256, K=4, L=7,
 * d=0, ALPHA_HINT=256, and the rANS tables that follow from it) as compile-
 * time literals, because that is what makes a bit-exact derivative of the
 * AVX2 instruction stream possible at all. The build therefore refuses any
 * other parameter set outright rather than emitting a binary that would run
 * and be wrong; see hpa_gpu_keyexpand.c for the guard and README.md for what
 * extending it to HAETAE-120/180 would involve. The CPU collector, which is
 * generic over the reference's params.h, covers all three sets.
 *
 * ---------------------------------------------------------------------------
 * WHAT RUNS WHERE, AND WHY THE SPLIT IS NOT A CHEAT
 * ---------------------------------------------------------------------------
 * The CPU collector already hoists everything that depends only on the key out
 * of the signing loop: unpack_sk (which SHAKE-expands the whole K x L matrix A
 * by rejection sampling), the NTTs of s1 and s2, and the verifier's copy of A
 * rebuilt from the public key. That hoist is byte-exactness-preserving and was
 * verified as such when it was introduced.
 *
 * This program does the same hoist on the HOST, by calling the pristine
 * reference implementation itself (unpack_sk / polyvecm_ntt / polyveck_ntt /
 * unpack_pk), once, and uploads the results. So ExpandA and the secret-key
 * unpacking are not reimplemented on the GPU at all -- there is nothing there
 * to get wrong. Everything that is per-signature or per-attempt is on the GPU
 * and is a transcription that has been KAT'd component by component:
 *
 *   hpa_keccak.cuh    Keccak-f[1600] + SHAKE256/128 sponge
 *   hpa_symgen.cuh    seed schedule, packers, MODE=5 poly_challenge
 *   hpa_hb_sampler.cuh     polyfixveclk_sample_hyperball (the samplerx4 semantics,
 *                      including the leftover-lane quirk) + polyfix_round
 *   hpa_ntt.cuh       ntt / invntt / pointwise / pointwise_acc, following the
 *                      AVX2 instruction stream step for step
 *   hpa_hintchain.cuh      fromcrt / freeze2q / decompose_hint / caddDQ2ALPHA /
 *                      csubDQ2ALPHA / mul_alpha / reduce2q / div2 / lsb
 *   hpa_rejpack.cuh   polyfix arithmetic, sqnorm2, reject1/reject2,
 *                      highbits/lowbits/compose, rANS sizes, pack_sig gate
 *
 * ---------------------------------------------------------------------------
 * PERSISTENT THREADS, AND WHY THE RECORDS COME OUT IN MESSAGE ORDER ANYWAY
 * ---------------------------------------------------------------------------
 * Acceptance is 0.166, so a signature needs ~6 attempts and the number of
 * attempts is geometric. If a warp synchronised per signature, its 32 lanes
 * would wait for the max of 32 geometrics (~19), a 3x waste. Instead every
 * thread runs
 *
 *     for (;;) { idx = atomicAdd(cursor); if (idx >= chunk) break;
 *                sign(message base+idx) into rec[idx]; }
 *
 * so all lanes are always executing "one more attempt" of *some* message and
 * the geometric tail never stalls a warp; a lane that finishes early simply
 * takes the next message.
 *
 * Records land in message order for free, because a record is written to
 * rec[idx] -- indexed by MESSAGE, not by completion time. Out-of-order
 * completion permutes nothing. This is worth stating explicitly because the
 * obvious alternative (append to a compacted output queue) would have produced
 * a correct set of records in the wrong order, and the byte comparison against
 * the CPU stream would have failed for a reason that has nothing to do with
 * cryptography.
 *
 * ---------------------------------------------------------------------------
 * MESSAGE NUMBERING
 * ---------------------------------------------------------------------------
 * The message is 32 bytes, low 8 = little-endian uint64 (offset + t), the rest
 * zero. uint64, NOT uint32: a 4-byte message number caps the number of
 * distinct signatures at 2^32, and because signing is deterministic the
 * duplicates beyond that are not "extra samples" but the SAME sample counted
 * again, which biases the estimator systematically instead of averaging out.
 * That bug once voided an entire cluster's collection. `offset` is parsed with
 * strtoull and carried as uint64_t end to end, including into the kernel.
 */

#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cuda_runtime.h>

#include "hpa_hb_sampler.cuh"
#include "hpa_hintchain.cuh"
#include "hpa_keccak.cuh"
#include "hpa_ntt.cuh"
#include "hpa_rejpack.cuh"
#include "hpa_symgen.cuh"

/* The accumulator. Included here so that `acc` mode folds the statistics out
 * of the SAME device buffer the signer just wrote, with no host copy. The
 * alternative -- ship records to the host and accumulate there -- does not
 * scale: a record is 12292 bytes, so a card signing 70k signatures/s produces
 * 0.87 GB/s of records, which saturates the PCIe link and needs roughly 45 CPU
 * cores to absorb. Folding on the device removes both costs. */
#include "hpa_gpu_acc.cuh"

#include "hpa_acc_out.h"

/* The reference is reached only through this plain-C shim; see its header for
 * why nvcc must not parse the reference's __m256i-typed structs. */
#include "hpa_gpu_keyexpand.h"

#define CU(call)                                                               \
    do {                                                                       \
        cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                    __LINE__, cudaGetErrorString(e_));                         \
            exit(2);                                                           \
        }                                                                      \
    } while (0)

#define GN 256 /* N */
#define GK 4   /* K */
#define GL 7   /* L */
#define GM 6   /* M = L-1 */
#define G_PKBYTES 2080
#define G_RECI32 ((GL + GK + 1) * GN + 1) /* 3073 */
#define G_RECBYTES (G_RECI32 * 4)         /* 12292 */

/* `sig` mode's per-signature dump: exactly the four arguments the reference's
 * pack_sig takes, in its argument order, so that the host side is a memcpy and
 * a call rather than a reinterpretation. c | LowBits(z1) | HighBits(z1) | h.
 * This is NOT a record and is deliberately a different size, so a file of one
 * kind read as the other is short or long rather than plausible. */
#define G_SIGI32 ((1 + GL + GL + GK) * GN) /* 4864 */
#define G_SIGBYTES (G_SIGI32 * 4)          /* 19456 */

/* ======================= device-side key constants ======================= */
/* A1: K polyvecl (K*L*N int32). s1hat: M*N. s2hat: K*N. Uploaded once. */
__device__ __constant__ uint8_t d_key[32];
__device__ __constant__ uint8_t d_pk_prefix[G_PKBYTES];

/* ============================ per-thread state =========================== */
/* One struct per in-flight signature, in global memory. ~136 kB each: the
 * hyperball sampler's scratch dominates it and the per-attempt polynomials
 * account for the rest. It does not fit in registers or shared memory and is
 * not supposed to -- the kernel is bandwidth-bound on this state, and the
 * occupancy that matters is set by how many of these fit in VRAM. */
struct SigState {
    uint64_t samples[(size_t)(GK + GL) * GN]; /* 22528 B hyperball scratch */
    uint8_t signs[(GK + GL) * (GN / 8)];      /* 352 B */
    uint8_t mu[64];
    uint8_t seedbuf[64];
    uint8_t chalbuf[HPA_CHAL_INBYTES]; /* 1184 */

    int32_t y1[GL * GN], y2[GK * GN];
    int32_t z1[GL * GN], z2[GK * GN];
    int32_t z1tmp[GL * GN], z2tmp[GK * GN];
    int32_t z1rnd[GL * GN], z2rnd[GK * GN];
    int32_t Ay[GK * GN];
    int32_t highbits[GK * GN];
    int32_t cs1[GL * GN], cs2[GK * GN];
    int32_t c[GN], chat[GN];
    int32_t z1rnd0[GN], lsb[GN];
    int32_t h[GK * GN], htmp[GK * GN];
    int32_t lb_z1[GL * GN], hb_z1[GL * GN];
    /* reconstruct_hint_response */
    int32_t rz1[GL * GN], wprime[GN];
    int32_t rhb[GK * GN], w0[GK * GN], w1[GK * GN], pub_z2[GK * GN];
};

/* ============================ the signer kernel ========================== */

/* polyfixvec{l,k}_round over npoly polynomials. hb_round1 is the KAT'd
 * single-coefficient map from hpa_hb_sampler.cuh (polyfix.c polyfix_round,
 * including the negative-input correction that the plan document got wrong). */
__device__ __forceinline__ void round_vec(int32_t *a, const int32_t *b,
                                          int npoly)
{
    for (int i = 0; i < npoly * GN; i++) a[i] = hb_round1(b[i]);
}

/* `sigrec`, when non-NULL, additionally receives the four pack_sig arguments
 * for the accepted attempt. It is written from the SAME accepted attempt that
 * produces `rec`, in the same function, on the same code path -- which is the
 * point. A separate kernel that re-derived a signature would be a copy of this
 * one, and the verifier would then be checking the copy. */
__device__ __forceinline__ void sign_one(SigState *st, const int32_t *A1,
                                         const int32_t *s1hat,
                                         const int32_t *s2hat, uint64_t msgnum,
                                         int32_t *rec, int32_t *sigrec)
{
    uint8_t msg[32];
    uint8_t b = 0;
    uint16_t counter = 0;

    /* 32-byte message, low 8 = little-endian uint64. */
    for (int i = 0; i < 8; i++) msg[i] = (uint8_t)(msgnum >> (8 * i));
    for (int i = 8; i < 32; i++) msg[i] = 0;

    hpa_seed_schedule(st->mu, st->seedbuf, d_pk_prefix, G_PKBYTES, msg, 32,
                       d_key);

    for (;;) { /* the `reject:` label of sign_and_collect_hint */
        counter = hb_sample_hyperball(st->y1, st->y2, &b, st->seedbuf, counter,
                                      st->samples, st->signs);

        round_vec(st->z1rnd, st->y1, GL);
        round_vec(st->z2rnd, st->y2, GK);

        for (int i = 0; i < GN; i++) st->z1rnd0[i] = st->z1rnd[i];

        for (int i = 0; i < GL; i++) hpa_ntt(st->z1rnd + i * GN);
        for (int i = 0; i < GK; i++)
            hpa_pointwise_acc(st->Ay + i * GN, A1 + (size_t)i * GL * GN,
                               st->z1rnd);
        for (int i = 0; i < GK; i++) hpa_invntt_tomont(st->Ay + i * GN);

        rp_polyveck_double(st->z2rnd, GK);
        rp_poly_add(st->Ay, st->Ay, st->z2rnd, GK);

        /* polyveck_poly_fromcrt(&Ay, &Ay, &z1rnd0): channel 0 uses the parity
         * of z1rnd0, channels 1..K-1 use fromcrt0. */
        for (int j = 0; j < GN; j++)
            st->Ay[j] = hc_fromcrt(st->Ay[j], st->z1rnd0[j]);
        for (int i = 1; i < GK; i++)
            for (int j = 0; j < GN; j++)
                st->Ay[i * GN + j] = hc_fromcrt0(st->Ay[i * GN + j]);

        for (int i = 0; i < GK * GN; i++) st->Ay[i] = hc_freeze2q(st->Ay[i]);
        for (int i = 0; i < GK * GN; i++)
            st->highbits[i] = hc_decompose_hint(st->Ay[i]);

        hpa_poly_lsb(st->lsb, st->z1rnd0);

        hpa_polyveck_pack_highbits(st->chalbuf, st->highbits);
        hpa_poly_pack_lsb(st->chalbuf + HPA_POLYVECK_HIGHBITS_PACKEDBYTES,
                           st->lsb);
        hpa_poly_challenge(st->c, st->chalbuf, st->mu, NULL, NULL, NULL);

        for (int j = 0; j < GN; j++) st->cs1[j] = st->c[j];
        for (int j = 0; j < GN; j++) st->chat[j] = st->c[j];
        hpa_ntt(st->chat);

        for (int i = 1; i < GL; i++) {
            hpa_pointwise(st->cs1 + i * GN, st->chat,
                           s1hat + (size_t)(i - 1) * GN);
            hpa_invntt_tomont(st->cs1 + i * GN);
        }
        for (int i = 0; i < GK; i++) {
            hpa_pointwise(st->cs2 + i * GN, s2hat + (size_t)i * GN, st->chat);
            hpa_invntt_tomont(st->cs2 + i * GN);
        }

        rp_polyvec_cneg(st->cs1, (uint8_t)(b & 1), GL);
        rp_polyvec_cneg(st->cs2, (uint8_t)(b & 1), GK);
        rp_polyfix_add(st->z1, st->y1, st->cs1, GL);
        rp_polyfix_add(st->z2, st->y2, st->cs2, GK);

        uint64_t sq = rp_sqnorm2(st->z1, GL) + rp_sqnorm2(st->z2, GK);
        uint64_t reject1 = rp_reject1(sq);

        rp_polyfix_double(st->z1tmp, st->z1, GL);
        rp_polyfix_double(st->z2tmp, st->z2, GK);
        rp_polyfixfix_sub(st->z1tmp, st->z1tmp, st->y1, GL);
        rp_polyfixfix_sub(st->z2tmp, st->z2tmp, st->y2, GK);

        uint64_t sqt = rp_sqnorm2(st->z1tmp, GL) + rp_sqnorm2(st->z2tmp, GK);
        uint64_t reject2 = rp_reject2(sqt, b);

        if (reject1 | reject2) continue;

        round_vec(st->z1rnd, st->z1, GL);
        round_vec(st->z2rnd, st->z2, GK);
        /* z2rnd_out is the rounded value BEFORE the doubling below; the
         * collector keeps a copy but never emits it, so nothing to save. */

        rp_polyveck_double(st->z2rnd, GK);
        rp_poly_sub(st->htmp, st->Ay, st->z2rnd, GK);
        for (int i = 0; i < GK * GN; i++)
            st->htmp[i] = hc_freeze2q(st->htmp[i]);
        for (int i = 0; i < GK * GN; i++)
            st->htmp[i] = hc_decompose_hint(st->htmp[i]);
        rp_poly_sub(st->h, st->highbits, st->htmp, GK);
        for (int i = 0; i < GK * GN; i++) st->h[i] = hc_caddDQ2ALPHA(st->h[i]);

        rp_poly_lowbits(st->lb_z1, st->z1rnd, GL);
        rp_poly_highbits(st->hb_z1, st->z1rnd, GL);

        if (rp_pack_sig_reject(st->hb_z1, st->h, NULL)) continue;

        /* ---- accepted; reconstruct_hint_response (the verifier's view) ---- */
        rp_poly_compose(st->rz1, st->hb_z1, st->lb_z1, GL);
        rp_poly_sub(st->wprime, st->rz1, st->c, 1);
        hpa_poly_lsb(st->wprime, st->wprime);

        /* z1tmp is dead here; reuse it as the NTT of the composed z1. */
        for (int i = 0; i < GL * GN; i++) st->z1tmp[i] = st->rz1[i];
        for (int i = 0; i < GL; i++) hpa_ntt(st->z1tmp + i * GN);
        for (int i = 0; i < GK; i++)
            hpa_pointwise_acc(st->rhb + i * GN, A1 + (size_t)i * GL * GN,
                               st->z1tmp);
        for (int i = 0; i < GK; i++) hpa_invntt_tomont(st->rhb + i * GN);

        for (int j = 0; j < GN; j++)
            st->rhb[j] = hc_fromcrt(st->rhb[j], st->wprime[j]);
        for (int i = 1; i < GK; i++)
            for (int j = 0; j < GN; j++)
                st->rhb[i * GN + j] = hc_fromcrt0(st->rhb[i * GN + j]);
        for (int i = 0; i < GK * GN; i++) st->rhb[i] = hc_freeze2q(st->rhb[i]);

        for (int i = 0; i < GK * GN; i++)
            st->w0[i] = hc_decompose_hint(st->rhb[i]);
        rp_poly_add(st->w1, st->w0, st->h, GK);
        for (int i = 0; i < GK * GN; i++)
            st->w1[i] = hc_csubDQ2ALPHA(st->w1[i]);

        for (int i = 0; i < GK * GN; i++)
            st->pub_z2[i] = hc_mul_alpha(st->w1[i]);
        rp_poly_sub(st->pub_z2, st->pub_z2, st->rhb, GK);
        rp_poly_add(st->pub_z2, st->pub_z2, st->wprime, 1);
        for (int i = 0; i < GK * GN; i++)
            st->pub_z2[i] = hc_reduce2q(st->pub_z2[i]);
        for (int i = 0; i < GK * GN; i++)
            st->pub_z2[i] = hc_div2(st->pub_z2[i]);

        /* ---------------------------- the record --------------------------- */
        /* z1rnd here is round(z1), i.e. what the collector writes -- NOT the
         * NTT-clobbered round(y1) from the top of the loop, which was
         * overwritten in place by polyvecl_ntt. Same aliasing as the C. */
        int o = 0;
        for (int i = 0; i < GL * GN; i++) rec[o++] = st->z1rnd[i];
        for (int i = 0; i < GK * GN; i++) rec[o++] = st->pub_z2[i];
        for (int i = 0; i < GN; i++) rec[o++] = st->c[i];
        rec[o++] = (int32_t)(b & 0x3);

        /* ------------- the pack_sig arguments, for `sig` mode -------------- */
        /* Nothing above this point reads sigrec and nothing below writes c,
         * lb_z1, hb_z1 or h, so this is a pure copy-out and the record stream
         * is bit-for-bit what it was before this branch existed. The `run` and
         * `acc` paths pass NULL and never touch it. */
        if (sigrec) {
            int p = 0;
            for (int i = 0; i < GN; i++) sigrec[p++] = st->c[i];
            for (int i = 0; i < GL * GN; i++) sigrec[p++] = st->lb_z1[i];
            for (int i = 0; i < GL * GN; i++) sigrec[p++] = st->hb_z1[i];
            for (int i = 0; i < GK * GN; i++) sigrec[p++] = st->h[i];
        }
        return;
    }
}

__global__ void k_sign(SigState *states, const int32_t *A1,
                       const int32_t *s1hat, const int32_t *s2hat,
                       uint64_t base, uint32_t chunk, int32_t *recs,
                       int32_t *sigs, unsigned int *cursor)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    SigState *st = &states[tid];
    for (;;) {
        unsigned int idx = atomicAdd(cursor, 1u);
        if (idx >= chunk) return;
        sign_one(st, A1, s1hat, s2hat, base + (uint64_t)idx,
                 recs + (size_t)idx * G_RECI32,
                 sigs ? sigs + (size_t)idx * G_SIGI32 : NULL);
    }
}

/* ============================== host driver ============================== */

static void check_constants(void)
{
    /* Both directions of the parameter-set check, because a mismatch here is
     * the failure mode that produces plausible-looking wrong data rather than
     * an error: the device headers pin the geometry as literals, and the
     * reference pins it in params.h. B0SQ/B1SQ especially -- they are
     * TRUNCATED casts of a double product, not the square of a rounded bound,
     * and an early draft of hpa_rejpack.cuh took them from a plan document
     * that quoted B0/B1 to more digits than params.h has and got both wrong by
     * about 400. Nothing caught that except this assertion. */
    hpa_ref_params p;
    hpa_ref_get_params(&p);

    if (p.b0sq != RP_B0SQ || p.b1sq != RP_B1SQ) {
        fprintf(stderr,
                "FATAL B0SQ/B1SQ: params.h %llu/%llu vs device header %llu/%llu\n",
                (unsigned long long)p.b0sq, (unsigned long long)p.b1sq,
                (unsigned long long)RP_B0SQ, (unsigned long long)RP_B1SQ);
        exit(2);
    }
    if (p.n != GN || p.k != GK || p.l != GL || p.m != GM || p.d != 0 ||
        p.pkbytes != G_PKBYTES || p.ln != RP_LN || p.alpha_hint != 256) {
        fprintf(stderr, "FATAL the reference is not built for HAETAE-260 "
                        "(N=%d K=%d L=%d M=%d D=%d)\n",
                p.n, p.k, p.l, p.m, p.d);
        exit(2);
    }
    if (p.crypto_bytes != HPA_CRYPTO_BYTES ||
        p.base_enc_h != HPA_BASE_ENC_H ||
        p.base_enc_hb_z1 != HPA_BASE_ENC_HB_Z1) {
        fprintf(stderr, "FATAL hpa_rans_tables.h is stale; regenerate it\n");
        exit(2);
    }
    if (sizeof(SigState) % 32u) {
        fprintf(stderr, "FATAL SigState must stay 32-byte aligned so that every"
                        " thread's polynomials keep the same alignment\n");
        exit(2);
    }

    /* rp_rans_put renormalises with `do { x >>= 8; } while (x >= x_max)`.
     * If any x_max were 0 that loop would never terminate, because `x >= 0` is
     * always true for unsigned x -- a HUNG kernel, which is worse than a wrong
     * answer (a wrong answer at least ends) and which no output comparison can
     * ever catch. Every real table entry has x_max = freq << 21
     * with freq >= 1, so this is unreachable; validate it once here instead of
     * putting a branch in a loop that runs 2816 times per attempt. */
    for (int i = 0; i < HPA_M_H; i++)
        if (hpa_esyms_h[i].x_max == 0) {
            fprintf(stderr, "FATAL esyms_h[%d].x_max == 0 would hang the "
                            "renormalisation loop\n", i);
            exit(2);
        }
    for (int i = 0; i < HPA_M_HB_Z1; i++)
        if (hpa_esyms_hb_z1[i].x_max == 0) {
            fprintf(stderr, "FATAL esyms_hb_z1[%d].x_max == 0 would hang the "
                            "renormalisation loop\n", i);
            exit(2);
        }
}

/* Idempotent stop. Repeated SIGTERM/SIGINT/SIGHUP all mean "stop cleanly".
 * Treating the second one as "give up now" throws away everything since the
 * last checkpoint, and a second signal is routine rather than exceptional: a
 * supervisor that terminates a process group delivers one signal per member,
 * so number two lands milliseconds after number one. The explicit give-up path
 * is SIGQUIT. */
static volatile sig_atomic_t g_stop = 0;

static void on_stop(int) { g_stop = 1; }

int main(int argc, char **argv)
{
    check_constants();

    /* keygen. The reference's crypto_sign_keypair is already linked in -- the
     * key-expansion shim lives in the same translation unit -- so offering it
     * here costs nothing and makes the GPU half runnable on its own, which the
     * KATs need: they cannot compare anything without a key. The file layout is
     * pk||sk, plus a <keyfile>.meta carrying the geometry, the public key and
     * the secret polynomials; byte for byte what the CPU collector's keygen
     * writes, so either tool reads the other's key. */
    if (argc >= 3 && strcmp(argv[1], "keygen") == 0) {
        const char *kerr = hpa_ref_keygen(argv[2]);
        if (kerr) {
            fprintf(stderr, "keygen failed: %s\n", kerr);
            return 1;
        }
        fprintf(stderr, "keygen -> %s (+ .meta)  N=%d K=%d L=%d M=%d\n",
                argv[2], GN, GK, GL, GM);
        return 0;
    }

    int is_run = (argc >= 6 && strcmp(argv[1], "run") == 0);
    int is_acc = (argc >= 6 && strcmp(argv[1], "acc") == 0);
    /* `sig` shares the whole driver with `run` on purpose: same key load, same
     * kernel, same launch path. The only difference is which of sign_one's two
     * outputs is copied back. A mode that set anything else up differently
     * would be verifying a configuration nobody collects under. */
    int is_sig = (argc >= 6 && strcmp(argv[1], "sig") == 0);
    if (is_run || is_acc || is_sig) {
        uint64_t num_sigs = strtoull(argv[2], NULL, 10);
        uint64_t offset = strtoull(argv[3], NULL, 10);
        const char *keyfile = argv[4];
        const char *outfile = argv[5];

        /* acc mode: the record stream is never materialised, so the statistics
         * file has to carry the provenance itself. Same flags, same meanings
         * and the same band cross-check as analysis/accumulator.py. */
        HpaProv P;
        P.label = "worker";
        P.group = -1;
        P.worker = -1;
        P.slot = -1;
        P.off_lo = offset;
        uint64_t ckpt = 250000;
        for (int i = 6; i < argc; i++) {
            const char *a = argv[i];
            const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
            if (!v) {
                fprintf(stderr, "%s needs a value\n", a);
                return 2;
            }
            if (!strcmp(a, "--pkhash")) { P.pkhash = v; i++; }
            else if (!strcmp(a, "--group")) { P.group = strtol(v, NULL, 10); i++; }
            else if (!strcmp(a, "--worker")) { P.worker = strtol(v, NULL, 10); i++; }
            else if (!strcmp(a, "--slot")) { P.slot = strtol(v, NULL, 10); i++; }
            else if (!strcmp(a, "--label")) { P.label = v; i++; }
            else if (!strcmp(a, "--ckpt")) { ckpt = strtoull(v, NULL, 10); i++; }
            else { fprintf(stderr, "unknown argument %s\n", a); return 2; }
        }
        if (is_acc) {
            if (P.pkhash.empty() || P.group < 0 || P.worker < 0 || P.slot < 0) {
                fprintf(stderr,
                        "acc mode needs --pkhash --group --worker --slot\n");
                return 2;
            }
            uint64_t expect = 0;
            char aerr[256];
            if (hpa_alloc_offset(P.group, P.worker, P.slot, &expect, aerr,
                                 sizeof aerr)) {
                fprintf(stderr, "[gpu] FATAL %s\n", aerr);
                return 2;
            }
            if (expect != offset) {
                fprintf(stderr,
                        "[gpu] FATAL band mismatch: offset %llu but "
                        "alloc(%ld,%ld,%ld) = %llu\n",
                        (unsigned long long)offset, P.group, P.worker, P.slot,
                        (unsigned long long)expect);
                return 2;
            }
            /* A slot owns exactly [off_lo, off_lo + SLOT_WIDTH). Refuse to
             * start a run that would sign past it rather than record a band
             * narrower than what was actually signed -- that understatement is
             * how two slots come to overlap without anyone noticing. */
            if (num_sigs > HPA_SLOT_WIDTH) {
                fprintf(stderr,
                        "[gpu] FATAL %llu signatures exceeds the slot width "
                        "%llu; bands would overlap\n",
                        (unsigned long long)num_sigs,
                        (unsigned long long)HPA_SLOT_WIDTH);
                return 2;
            }
            struct sigaction sa;
            memset(&sa, 0, sizeof sa);
            sa.sa_handler = on_stop;
            sigaction(SIGTERM, &sa, NULL);
            sigaction(SIGINT, &sa, NULL);
            sigaction(SIGHUP, &sa, NULL);
        }

        uint32_t chunk = (uint32_t)atoi(getenv("HPA_GPU_CHUNK")
                                            ? getenv("HPA_GPU_CHUNK")
                                            : "16384");
        int nthreads = atoi(getenv("HPA_GPU_THREADS")
                                ? getenv("HPA_GPU_THREADS")
                                : "8192");
        int tpb = atoi(getenv("HPA_GPU_TPB") ? getenv("HPA_GPU_TPB") : "64");
        if (nthreads % tpb) nthreads = (nthreads / tpb + 1) * tpb;
        if (chunk < (uint32_t)nthreads) chunk = (uint32_t)nthreads;
        if (is_sig) {
            /* A handful of signatures is the point here, not throughput. At
             * the collection defaults the per-thread signing state alone is
             * 8192 * 137 kB = 1.1 GB, for a check that wants four signatures;
             * shrink the launch to what was actually asked for. Every message
             * is signed independently and deterministically -- run_e2e_kat.sh
             * pins that as launch-configuration independence -- so this
             * changes how long it takes and nothing else. */
            if (num_sigs > 0 && num_sigs < chunk) chunk = (uint32_t)num_sigs;
            if (chunk == 0) chunk = 1;
            if ((uint32_t)nthreads > chunk) {
                nthreads = (int)chunk;
                if (nthreads % tpb) nthreads = (nthreads / tpb + 1) * tpb;
            }
        }

        hpa_ref_params rp;
        hpa_ref_get_params(&rp);
        uint8_t pk[2080];
        uint8_t sk[2752];
        if (rp.pkbytes != (int32_t)sizeof pk || rp.skbytes != (int32_t)sizeof sk) {
            fprintf(stderr, "FATAL key sizes changed\n");
            return 2;
        }
        FILE *kf = fopen(keyfile, "rb");
        if (!kf) {
            fprintf(stderr, "cannot read keyfile %s\n", keyfile);
            return 1;
        }
        if (fread(pk, 1, sizeof pk, kf) != sizeof pk ||
            fread(sk, 1, sizeof sk, kf) != sizeof sk) {
            fprintf(stderr, "keyfile too short\n");
            fclose(kf);
            return 1;
        }
        fclose(kf);

        FILE *fp = NULL;
        if (is_run || is_sig) {
            fp = (strcmp(outfile, "-") == 0) ? stdout : fopen(outfile, "wb");
            if (!fp) {
                fprintf(stderr, "cannot open %s\n", outfile);
                return 1;
            }
        }
        /* A self-describing header, so that a dump written by one build cannot
         * be silently read as something else by another: the reader checks the
         * magic AND the geometry, so a HAETAE-120 dump (were the port ever
         * extended) would fail on K/L rather than on length. */
        if (is_sig) {
            struct {
                char magic[8];
                uint32_t n, n_coeffs, k, l;
                uint64_t off;
            } hdr;
            memcpy(hdr.magic, "HPASIG1", 8);
            hdr.n = (uint32_t)num_sigs;
            hdr.n_coeffs = GN;
            hdr.k = GK;
            hdr.l = GL;
            hdr.off = offset;
            if (fwrite(&hdr, sizeof hdr, 1, fp) != 1) {
                fprintf(stderr, "cannot write the dump header to %s\n", outfile);
                return 2;
            }
        }

        static int32_t A1_h[(size_t)GK * GL * GN];
        static int32_t s1_h[(size_t)GM * GN];
        static int32_t s2_h[(size_t)GK * GN];
        uint8_t key_h[32];
        hpa_ref_expand_key(pk, sk, A1_h, s1_h, s2_h, key_h);

        int32_t *d_A1, *d_s1, *d_s2, *d_recs, *d_sigs = NULL;
        SigState *d_states;
        unsigned int *d_cursor;
        CU(cudaMalloc(&d_A1, sizeof A1_h));
        CU(cudaMalloc(&d_s1, sizeof s1_h));
        CU(cudaMalloc(&d_s2, sizeof s2_h));
        CU(cudaMemcpy(d_A1, A1_h, sizeof A1_h, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_s1, s1_h, sizeof s1_h, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_s2, s2_h, sizeof s2_h, cudaMemcpyHostToDevice));
        CU(cudaMemcpyToSymbol(d_key, key_h, 32));
        CU(cudaMemcpyToSymbol(d_pk_prefix, sk, G_PKBYTES));
        CU(cudaMemcpyToSymbol(rp_esyms_h_d, hpa_esyms_h, sizeof hpa_esyms_h));
        CU(cudaMemcpyToSymbol(rp_esyms_hb_z1_d, hpa_esyms_hb_z1,
                              sizeof hpa_esyms_hb_z1));

        size_t stbytes = (size_t)nthreads * sizeof(SigState);
        size_t recbytes = (size_t)chunk * G_RECBYTES;
        fprintf(stderr,
                "[gpu] threads=%d tpb=%d chunk=%u  state=%.2f GB recs=%.2f GB "
                "(%zu B/thread)\n",
                nthreads, tpb, chunk, stbytes / 1073741824.0,
                recbytes / 1073741824.0, sizeof(SigState));
        CU(cudaMalloc(&d_states, stbytes));
        CU(cudaMalloc(&d_recs, recbytes));
        CU(cudaMalloc(&d_cursor, sizeof(unsigned int)));

        int32_t *h_recs = NULL, *h_sigs = NULL;
        if (is_run) {
            h_recs = (int32_t *)malloc(recbytes);
            if (!h_recs) {
                fprintf(stderr, "host record buffer alloc failed\n");
                return 2;
            }
        }
        if (is_sig) {
            size_t sigbytes = (size_t)chunk * G_SIGBYTES;
            CU(cudaMalloc(&d_sigs, sigbytes));
            h_sigs = (int32_t *)malloc(sigbytes);
            if (!h_sigs) {
                fprintf(stderr, "host signature buffer alloc failed\n");
                return 2;
            }
        }

        /* The accumulator's capacity is the launch chunk, so a chunk is folded
         * in one call and the batching of the two paths is identical -- which
         * is what makes `run | hpa_gpu_accumulator --blk <chunk>` and `acc`
         * produce bit-identical statistics rather than merely equal ones. */
        HpaAcc A;
        HpaAccStats S;
        memset(&S, 0, sizeof S);
        /* The accumulator's batch is INDEPENDENT of the signer's launch chunk.
         * It saturates at ~4096 records (measured: 1.51 M rec/s at 4096 vs
         * 1.52 at 32768) while its device memory grows linearly with it, so
         * tying it to a 32768-record signing chunk would spend 1.5 GB of VRAM
         * -- VRAM the per-thread signing state wants -- for nothing. */
        uint32_t accblk = (uint32_t)atoi(getenv("HPA_ACC_BLK")
                                             ? getenv("HPA_ACC_BLK")
                                             : "4096");
        if (accblk == 0) accblk = 4096;
        if (is_acc) {
            acc_init(&A, accblk);
            fprintf(stderr, "[gpu] accumulator on device: +%.2f GB, records "
                            "never leave VRAM\n",
                    A.vram / 1073741824.0);
            if (!hpa_acc_save(outfile, S, P)) { /* publish the band up front */
                fprintf(stderr, "[gpu] FATAL cannot write %s\n", outfile);
                return 2;
            }
        }

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint64_t done = 0, last_ckpt = 0;
        while (done < num_sigs) {
            uint32_t this_chunk = (uint32_t)((num_sigs - done) < chunk
                                                 ? (num_sigs - done)
                                                 : chunk);
            CU(cudaMemset(d_cursor, 0, sizeof(unsigned int)));
            k_sign<<<nthreads / tpb, tpb>>>(d_states, d_A1, d_s1, d_s2,
                                            offset + done, this_chunk, d_recs,
                                            d_sigs, d_cursor);
            CU(cudaGetLastError());
            CU(cudaDeviceSynchronize());
            if (is_run) {
                CU(cudaMemcpy(h_recs, d_recs, (size_t)this_chunk * G_RECBYTES,
                              cudaMemcpyDeviceToHost));
                if (fwrite(h_recs, G_RECBYTES, this_chunk, fp) != this_chunk) {
                    fprintf(stderr, "short write\n");
                    return 2;
                }
            } else if (is_sig) {
                CU(cudaMemcpy(h_sigs, d_sigs, (size_t)this_chunk * G_SIGBYTES,
                              cudaMemcpyDeviceToHost));
                if (fwrite(h_sigs, G_SIGBYTES, this_chunk, fp) != this_chunk) {
                    fprintf(stderr, "short write\n");
                    return 2;
                }
            } else {
                acc_add_many(&A, d_recs, this_chunk);
            }
            done += this_chunk;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double el = (t1.tv_sec - t0.tv_sec) +
                        1e-9 * (t1.tv_nsec - t0.tv_nsec);
            fprintf(stderr, "  off=%llu [%llu/%llu] %.0f sigs/sec\n",
                    (unsigned long long)offset, (unsigned long long)done,
                    (unsigned long long)num_sigs, done / el);
            if (is_acc && (done - last_ckpt >= ckpt || done == num_sigs)) {
                acc_read(&A, &S);
                hpa_acc_save(outfile, S, P);
                last_ckpt = done;
            }
            /* Deferred to a chunk boundary, never mid-chunk: the checkpoint
             * records a band [off_lo, off_lo+cnt), and flushing between the
             * statistics update and the count would publish a band that does
             * not cover what was summed. */
            if (g_stop) {
                fprintf(stderr, "[gpu] stop requested; flushing at %llu\n",
                        (unsigned long long)done);
                break;
            }
        }
        if (is_acc) {
            acc_read(&A, &S);
            if (!hpa_acc_save(outfile, S, P)) {
                fprintf(stderr, "[gpu] FATAL cannot write %s\n", outfile);
                return 2;
            }
            fprintf(stderr, "[gpu] FINAL cnt=%llu band=[%llu,%llu)\n",
                    (unsigned long long)S.cnt, (unsigned long long)P.off_lo,
                    (unsigned long long)(P.off_lo + S.cnt));
            acc_free(&A);
        } else if (fp != stdout) {
            fclose(fp);
        } else {
            fflush(fp);
        }
        free(h_recs);
        free(h_sigs);
        CU(cudaFree(d_states));
        CU(cudaFree(d_recs));
        if (d_sigs) CU(cudaFree(d_sigs));
        CU(cudaFree(d_A1));
        CU(cudaFree(d_s1));
        CU(cudaFree(d_s2));
        CU(cudaFree(d_cursor));
        return 0;
    }

    fprintf(stderr,
            "Usage:\n  %s keygen <keyfile>\n"
            "  %s run <num> <offset> <keyfile> <out>\n"
            "  %s acc <num> <offset> <keyfile> <out.npz> --pkhash H\n"
            "        --group G --worker W --slot S [--label NAME] [--ckpt R]\n"
            "     (`acc` accumulates the statistics on the GPU; the records\n"
            "      are never copied to the host at all)\n"
            "  %s sig <num> <offset> <keyfile> <out.sigs>\n"
            "     (the four pack_sig arguments per accepted signature --\n"
            "      c, LowBits(z1), HighBits(z1), h -- for run_sig_verify.sh,\n"
            "      which packs them with the reference's own pack_sig and\n"
            "      checks them with the reference's own crypto_sign_verify)\n"
            "Env: HPA_GPU_THREADS (in-flight signatures, default 8192)\n"
            "     HPA_GPU_CHUNK   (records per launch, default 16384)\n"
            "     HPA_GPU_TPB     (threads per block, default 64)\n"
            "     HPA_ACC_BLK     (acc mode: records per accumulator batch,\n"
            "                      default 4096; more costs VRAM, not speed)\n",
            argv[0], argv[0], argv[0], argv[0]);
    return 1;
}
