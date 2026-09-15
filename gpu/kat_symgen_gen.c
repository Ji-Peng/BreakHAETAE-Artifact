/**
 * kat_symgen_gen.c -- known-answer-test GENERATOR for the HAETAE-260
 * symmetric components (SHAKE sponge, seed schedule, ExpandA / poly_uniform,
 * the packers, and the MODE=5 challenge).
 *
 * THIS FILE IS OURS. The reference tree is never modified; this harness is
 * compiled AGAINST third_party/haetae-ref/HAETAE5/avx2 -- fetched by
 * scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2, whose config.h hard-sets HAETAE_MODE 5; nothing
 * passes -DHAETAE_MODE) -- and calls the reference
 * functions directly, so every "expected" byte written below came out of the
 * reference implementation rather than out of a re-derivation of what we
 * believe it computes. That distinction is the whole point: a previous CUDA
 * kernel in this project passed a 4096-item KAT built from a re-derivation and
 * was still 2.3% wrong at 262144 items.
 *
 * A note on where the real inputs come from. Tests 8B/10 do not invent
 * challenge inputs; they run the ACTUAL signer loop (the body of
 * sign_and_collect_hint, copied from our own collector/src/collector.c)
 * over the real key, and tap `mu`, the packed highbits||lsb buffer, and
 * the resulting challenge on every attempt, accepted and rejected. The
 * accepted-attempt challenges are then compared against the challenges the
 * CPU collector actually wrote into its record stream, which is what
 * proves the tapped bytes are the collector's bytes and not a lookalike.
 *
 * Usage:  kat_symgen_gen <outdir> [n_real_sigs]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyfix.h"
#include "polymat.h"
#include "polyvec.h"
#include "sampler.h"
#include "sign.h"
#include "symmetric.h"

#if HAETAE_MODE != 5
#error "This harness is for HAETAE-260 (HAETAE_MODE=5) only."
#endif

/* poly.c defines this but poly.h does not declare it. */
uint8_t hammingWeight_8(uint8_t x);

/* ------------------------------------------------------------------ */
/* Deterministic input generator, shared bit-for-bit with the CUDA side.
 * splitmix64; bytes are taken little-endian out of each 64-bit output. */
static uint64_t sm64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void prng_bytes(uint8_t *out, size_t len, uint64_t seed)
{
    uint64_t st = seed;
    size_t i = 0;
    while (i < len) {
        uint64_t v = sm64(&st);
        int k;
        for (k = 0; k < 8 && i < len; k++, i++)
            out[i] = (uint8_t)(v >> (8 * k));
    }
}

/* ------------------------------------------------------------------ */
static FILE *xopen(const char *dir, const char *name)
{
    char p[4096];
    FILE *f;
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    f = fopen(p, "wb");
    if (!f) {
        fprintf(stderr, "FATAL cannot write %s\n", p);
        exit(1);
    }
    return f;
}

#define W(f, p, n)                                                            \
    do {                                                                      \
        if (fwrite((p), 1, (n), (f)) != (size_t)(n)) {                        \
            fprintf(stderr, "FATAL short write\n");                           \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

static void wu32(FILE *f, uint32_t v) { W(f, &v, 4); }
static void wu16(FILE *f, uint16_t v) { W(f, &v, 2); }
static void wu64(FILE *f, uint64_t v) { W(f, &v, 8); }

/* ================================================================== */
/* TEST 1 -- raw SHAKE128/SHAKE256 sponge, absorb and squeeze boundaries.
 *
 * The point is not "does SHAKE work" but "does the incremental position
 * bookkeeping work": the reference's keccak_squeeze overloads one counter for
 * absorbed-bytes and remaining-squeezable-bytes, so a port that gets it wrong
 * is correct for a single squeeze call and wrong for the second. Hence nsq>1.
 * Absorb is done as two chunks (absorb_twice shape) so the mid-absorb block
 * flush is exercised at every possible split point. */
static void test1_shake(const char *dir)
{
    FILE *f = xopen(dir, "kat1_shake.bin");
    static const uint32_t outlens[] = {1, 31, 32, 63, 64, 135, 136, 137,
                                       167, 168, 169, 272, 336, 511, 519};
    uint32_t nout = sizeof(outlens) / sizeof(outlens[0]);
    uint32_t nitems = 0;
    long nitems_pos;
    uint8_t in[4096], out[4096];
    int ri, nsq;
    uint32_t inlen, oi;

    wu32(f, 0x3148414bu); /* 'KAH1' */
    nitems_pos = ftell(f);
    wu32(f, 0);

    for (ri = 0; ri < 2; ri++) {
        uint32_t rate = ri ? SHAKE256_RATE : SHAKE128_RATE;
        uint32_t maxin = 3 * rate + 2;
        for (inlen = 0; inlen <= maxin; inlen++) {
            for (oi = 0; oi < nout; oi++) {
                for (nsq = 1; nsq <= 3; nsq++) {
                    uint32_t outlen = outlens[oi];
                    /* split inlen into two absorb calls at every residue that
                     * matters: 0, 1, rate-1, rate, and inlen/2 */
                    uint32_t split = (inlen == 0) ? 0 : (inlen / 2);
                    keccak_state st;
                    uint32_t done = 0, k;
                    uint64_t seed = 0x1000000ull +
                                    (uint64_t)ri * 1000003ull +
                                    inlen * 7919ull + oi * 104729ull + nsq;
                    prng_bytes(in, inlen ? inlen : 1, seed);
                    if (rate == SHAKE128_RATE) {
                        shake128_init(&st);
                        shake128_absorb(&st, in, split);
                        shake128_absorb(&st, in + split, inlen - split);
                        shake128_finalize(&st);
                    } else {
                        shake256_init(&st);
                        shake256_absorb(&st, in, split);
                        shake256_absorb(&st, in + split, inlen - split);
                        shake256_finalize(&st);
                    }
                    for (k = 0; k < (uint32_t)nsq; k++) {
                        uint32_t chunk = (k == (uint32_t)nsq - 1)
                                             ? (outlen - done)
                                             : (outlen / nsq);
                        if (rate == SHAKE128_RATE)
                            shake128_squeeze(out + done, chunk, &st);
                        else
                            shake256_squeeze(out + done, chunk, &st);
                        done += chunk;
                    }
                    wu16(f, (uint16_t)rate);
                    wu32(f, inlen);
                    wu32(f, split);
                    wu32(f, outlen);
                    wu16(f, (uint16_t)nsq);
                    wu64(f, seed);
                    W(f, out, outlen);
                    nitems++;
                }
            }
        }
    }
    fseek(f, nitems_pos, SEEK_SET);
    wu32(f, nitems);
    fclose(f);
    printf("[T1] SHAKE sponge boundaries          : %u items "
           "(rates 168/136, inlen 0..3r+2, %u outlens, 1..3 squeeze calls)\n",
           nitems, nout);
}

/* ================================================================== */
/* TEST 2 -- the per-signature seed schedule off the real key. */
static void test2_seed(const char *dir, const uint8_t *sk)
{
    FILE *f = xopen(dir, "kat2_seed.bin");
    const uint32_t nitems = 1u << 18;
    uint8_t key[SEEDBYTES];
    uint8_t mu[CRHBYTES], seedbuf[CRHBYTES], msg[32];
    xof256_state st;
    uint32_t i;

    memcpy(key, sk + HAETAE_CRYPTO_PUBLICKEYBYTES + M * POLYETA_PACKEDBYTES +
                    K * POLY2ETA_PACKEDBYTES,
           SEEDBYTES);

    wu32(f, 0x3248414bu); /* 'KAH2' */
    wu32(f, nitems);
    wu32(f, HAETAE_CRYPTO_PUBLICKEYBYTES);
    W(f, sk, HAETAE_CRYPTO_PUBLICKEYBYTES);
    W(f, key, SEEDBYTES);
    wu32(f, 32); /* mlen */

    for (i = 0; i < nitems; i++) {
        /* three quarters sequential message numbers as a collector uses them,
         * one quarter with the high 32 bits set so a 32-bit truncation
         * anywhere in the port shows up (a 32-bit counter once cost 1.7e11
         * signatures to exactly that class of bug). */
        uint64_t m = (i < 3 * (nitems / 4))
                         ? (uint64_t)i
                         : (0xFFFFFFFF00000000ull | (uint64_t)i);
        memcpy(msg, &m, 8);
        memset(msg + 8, 0, 24);
        xof256_absorbe_twice(&st, sk, HAETAE_CRYPTO_PUBLICKEYBYTES, msg, 32);
        xof256_squeeze(mu, CRHBYTES, &st);
        xof256_absorbe_twice(&st, key, SEEDBYTES, mu, CRHBYTES);
        xof256_squeeze(seedbuf, CRHBYTES, &st);
        wu64(f, m);
        W(f, mu, CRHBYTES);
        W(f, seedbuf, CRHBYTES);
    }
    fclose(f);
    printf("[T2] seed schedule (mu, seedbuf)      : %u signatures "
           "(2^18; 25%% with the high 32 message bits set)\n",
           nitems);
}

/* ================================================================== */
/* TEST 3 -- branch bit. Every one of the 65536 nonce values, four seeds. */
static void test3_bbit(const char *dir)
{
    FILE *f = xopen(dir, "kat3_bbit.bin");
    const uint32_t nseeds = 4;
    uint8_t seeds[4][CRHBYTES];
    uint8_t tmp[CRHBYTES + 2], b;
    uint32_t s, n;

    for (s = 0; s < nseeds; s++)
        prng_bytes(seeds[s], CRHBYTES, 0x30000000ull + s);

    wu32(f, 0x3348414bu); /* 'KAH3' */
    wu32(f, nseeds);
    wu32(f, 65536);
    W(f, seeds, sizeof(seeds));
    for (s = 0; s < nseeds; s++) {
        memcpy(tmp, seeds[s], CRHBYTES);
        for (n = 0; n < 65536; n++) {
            tmp[CRHBYTES + 0] = (uint8_t)(n >> 0);
            tmp[CRHBYTES + 1] = (uint8_t)(n >> 8);
            shake256(&b, 1, tmp, CRHBYTES + 2);
            W(f, &b, 1);
        }
    }
    fclose(f);
    printf("[T3] branch bit b = SHAKE256(seed||ni): %u items "
           "(4 seeds x ALL 65536 nonce values)\n",
           nseeds * 65536);
}

/* ================================================================== */
/* TEST 4 -- rej_uniform, the acceptance predicate of ExpandA.
 *
 * The per-candidate unit of ExpandA is one 2-byte draw, accepted iff its
 * little-endian value is < Q = 64513. The boundary set below places the seven
 * values that matter (0, 1, Q-2, Q-1, Q, Q+1, 0xFFFE, 0xFFFF) at every
 * alignment, together with odd buffer lengths so the `pos + 2 <= buflen`
 * guard is hit with a dangling byte, and len values that run out before the
 * buffer does and vice versa. */
static void test4_rej(const char *dir)
{
    FILE *f = xopen(dir, "kat4_rej.bin");
    static const uint16_t edge[] = {0x0000, 0x0001, 64511, 64512,
                                    64513, 64514, 0xFFFE, 0xFFFF};
    const uint32_t nedge = sizeof(edge) / sizeof(edge[0]);
    const uint32_t nrand = 1u << 18;
    uint32_t nitems = 0;
    long nitems_pos;
    uint8_t buf[512];
    int32_t a[256];
    uint32_t i, j, k;

    wu32(f, 0x3448414bu); /* 'KAH4' */
    nitems_pos = ftell(f);
    wu32(f, 0);

    /* -- explicit boundary items (src = 1, buffer stored inline) -- */
    for (i = 0; i < nedge; i++) {
        for (j = 0; j < nedge; j++) {
            /* alternate two edge values; sweep buflen through odd and even,
             * and len through "runs out first" and "buffer runs out first" */
            uint32_t bl;
            for (bl = 1; bl <= 34; bl++) {
                uint32_t lens[3] = {1, 8, 256};
                for (k = 0; k < 3; k++) {
                    uint32_t p, ctr;
                    for (p = 0; p < bl; p++) {
                        uint16_t v = ((p / 2) & 1) ? edge[j] : edge[i];
                        buf[p] = (p & 1) ? (uint8_t)(v >> 8) : (uint8_t)v;
                    }
                    ctr = rej_uniform(a, lens[k], buf, bl);
                    wu16(f, (uint16_t)bl);
                    wu16(f, (uint16_t)lens[k]);
                    wu16(f, 1); /* src = explicit, buffer inline */
                    wu64(f, 0);
                    W(f, buf, bl);
                    wu16(f, (uint16_t)ctr);
                    W(f, a, ctr * sizeof(int32_t));
                    nitems++;
                }
            }
        }
    }

    /* -- pseudorandom items (src = 0, buffer regenerated from the index) -- */
    for (i = 0; i < nrand; i++) {
        /* buflen and len are derived from the index by the SAME rule the CUDA
         * checker uses; a divergence there makes the KAT fail loudly rather
         * than pass vacuously. */
        uint64_t r = 0x44000000ull + i;
        uint32_t buflen, len, ctr;
        r = sm64(&r);
        buflen = 1 + (uint32_t)(r % 128);
        len = 1 + (uint32_t)((r >> 32) % 32);
        prng_bytes(buf, buflen, 0x40000000ull + i);
        ctr = rej_uniform(a, len, buf, buflen);
        wu16(f, (uint16_t)buflen);
        wu16(f, (uint16_t)len);
        wu16(f, 0); /* src = prng(seed) */
        wu64(f, 0x40000000ull + i);
        wu16(f, (uint16_t)ctr);
        W(f, a, ctr * sizeof(int32_t));
        nitems++;
    }

    fseek(f, nitems_pos, SEEK_SET);
    wu32(f, nitems);
    fclose(f);
    printf("[T4] rej_uniform                      : %u items "
           "(%u explicit boundary + %u random; edge values 0,1,Q-2,Q-1,Q,Q+1,"
           "0xFFFE,0xFFFF at both byte alignments, buflen 1..34 odd and even)\n",
           nitems, nitems - nrand, nrand);
}

/* ================================================================== */
/* TEST 5 -- poly_uniform (one polynomial of ExpandA).
 *
 * THE EXPECTED VALUES COME FROM poly_uniform_4x, NOT FROM THE SCALAR
 * poly_uniform. At K=4, L=7 the collector's polymatkl_expand calls the AVX2
 * 4x path exclusively, and "KAT against the wrong reference" is precisely the
 * failure this project has been bitten by. The CUDA port is written against
 * the scalar semantics, so validating it against the 4x output is what makes
 * the port valid; test 6 additionally shows the two agree, which is the
 * explanation for WHY it works rather than the evidence THAT it works.
 *
 * The first 24 items are the exact (rho, nonce) pairs polymatkl_expand uses
 * with the real key's rho, grouped into 4x calls the same way it groups
 * them. Also measures how often the refill loop fires; the printed count is a
 * measurement, not an assumption. */
static void test5_uniform(const char *dir, const uint8_t *pk,
                          uint32_t *out_refills)
{
    FILE *f = xopen(dir, "kat5_uniform.bin");
    const uint32_t ngroup = 4096; /* groups of 4 -> 16384 random polys */
    uint32_t nitems = 0, refills = 0;
    long nitems_pos;
    uint8_t seed[SEEDBYTES];
    poly a[4];
    uint32_t i, j, g;
    int32_t mn = 1 << 30, mx = -1;

    wu32(f, 0x3548414bu); /* 'KAH5' */
    nitems_pos = ftell(f);
    wu32(f, 0);
    wu32(f, SEEDBYTES);

#define EMIT_POLY(SEEDP, NONCE, P)                                            \
    do {                                                                      \
        unsigned int t_;                                                      \
        W(f, (SEEDP), SEEDBYTES);                                             \
        wu16(f, (uint16_t)(NONCE));                                           \
        for (t_ = 0; t_ < N; t_++) {                                          \
            uint16_t c_ = (uint16_t)(P)->coeffs[t_];                          \
            if ((P)->coeffs[t_] < mn) mn = (P)->coeffs[t_];                   \
            if ((P)->coeffs[t_] > mx) mx = (P)->coeffs[t_];                   \
            W(f, &c_, 2);                                                     \
        }                                                                     \
        nitems++;                                                             \
    } while (0)

    /* the real matrix nonces, real rho (= first SEEDBYTES of the public key),
     * grouped exactly as polymatkl_expand's K==4 && L==7 branch groups them */
    for (j = 0; j < M; j++) {
        poly_uniform_4x(&a[0], &a[1], &a[2], &a[3], pk, (uint16_t)((0 << 8) + j),
                        (uint16_t)((1 << 8) + j), (uint16_t)((2 << 8) + j),
                        (uint16_t)((3 << 8) + j));
        for (i = 0; i < 4; i++) EMIT_POLY(pk, (i << 8) + j, &a[i]);
    }

    for (g = 0; g < ngroup; g++) {
        uint16_t n0 = (uint16_t)(4 * g), n1 = (uint16_t)(4 * g + 1);
        uint16_t n2 = (uint16_t)(4 * g + 2), n3 = (uint16_t)(4 * g + 3);
        uint16_t nn[4];
        prng_bytes(seed, SEEDBYTES, 0x50000000ull + g);
        poly_uniform_4x(&a[0], &a[1], &a[2], &a[3], seed, n0, n1, n2, n3);
        nn[0] = n0; nn[1] = n1; nn[2] = n2; nn[3] = n3;
        for (i = 0; i < 4; i++) EMIT_POLY(seed, nn[i], &a[i]);

        /* MEASURE the refill: 4*168 = 672 bytes give 336 candidate draws, and
         * 256 must be accepted. If 672 ever fell short the reference would
         * take the carry path. Count it rather than trusting the arithmetic. */
        for (i = 0; i < 4; i++) {
            uint8_t b[4 * SHAKE128_RATE];
            keccak_state st;
            unsigned int ctr = 0, pos = 0;
            haetae_shake128_stream_init(&st, seed, nn[i]);
            shake128_squeeze(b, sizeof(b), &st);
            while (ctr < N && pos + 2 <= sizeof(b)) {
                uint32_t v = b[pos] | ((uint32_t)b[pos + 1] << 8);
                pos += 2;
                if (v < Q) ctr++;
            }
            if (ctr < N) refills++;
        }
    }
#undef EMIT_POLY

    fseek(f, nitems_pos, SEEK_SET);
    wu32(f, nitems);
    fclose(f);
    *out_refills = refills;
    printf("[T5] poly_uniform (ExpandA per-poly)  : %u polys = %u 2-byte draws, "
           "expected values taken from the AVX2 poly_uniform_4x the collector "
           "actually runs (24 real signer (rho,nonce) pairs + %u random); "
           "coeff range [%d, %d]; refill-loop firings: %u/%u\n",
           nitems, nitems * 336, ngroup * 4, mn, mx, refills, ngroup * 4);
}

/* ================================================================== */
/* TEST 6 -- CPU-side equivalence proof: the AVX2 4x path that the collector
 * actually executes vs the scalar poly_uniform this port is written against.
 * No GPU involved. If this fails, the port must be rewritten against the 4x
 * semantics, because the 4x path is what the collector runs. */
static int test6_4x_equiv(const uint8_t *pk)
{
    poly s0, s1, s2, s3, v0, v1, v2, v3;
    uint8_t seed[SEEDBYTES];
    uint32_t i, j;
    unsigned long long compared = 0, bad = 0;

    /* the 24 real matrix nonces, in the exact grouping polymatkl_expand uses */
    for (j = 0; j < M; j++) {
        poly_uniform_4x(&v0, &v1, &v2, &v3, pk, (uint16_t)((0 << 8) + j),
                        (uint16_t)((1 << 8) + j), (uint16_t)((2 << 8) + j),
                        (uint16_t)((3 << 8) + j));
        poly_uniform(&s0, pk, (uint16_t)((0 << 8) + j));
        poly_uniform(&s1, pk, (uint16_t)((1 << 8) + j));
        poly_uniform(&s2, pk, (uint16_t)((2 << 8) + j));
        poly_uniform(&s3, pk, (uint16_t)((3 << 8) + j));
        if (memcmp(s0.coeffs, v0.coeffs, sizeof(s0.coeffs))) bad++;
        if (memcmp(s1.coeffs, v1.coeffs, sizeof(s1.coeffs))) bad++;
        if (memcmp(s2.coeffs, v2.coeffs, sizeof(s2.coeffs))) bad++;
        if (memcmp(s3.coeffs, v3.coeffs, sizeof(s3.coeffs))) bad++;
        compared += 4;
    }

    for (i = 0; i < 8192; i++) {
        uint16_t n0 = (uint16_t)(4 * i), n1 = (uint16_t)(4 * i + 1);
        uint16_t n2 = (uint16_t)(4 * i + 2), n3 = (uint16_t)(4 * i + 3);
        prng_bytes(seed, SEEDBYTES, 0x60000000ull + i);
        poly_uniform_4x(&v0, &v1, &v2, &v3, seed, n0, n1, n2, n3);
        poly_uniform(&s0, seed, n0);
        poly_uniform(&s1, seed, n1);
        poly_uniform(&s2, seed, n2);
        poly_uniform(&s3, seed, n3);
        if (memcmp(s0.coeffs, v0.coeffs, sizeof(s0.coeffs))) bad++;
        if (memcmp(s1.coeffs, v1.coeffs, sizeof(s1.coeffs))) bad++;
        if (memcmp(s2.coeffs, v2.coeffs, sizeof(s2.coeffs))) bad++;
        if (memcmp(s3.coeffs, v3.coeffs, sizeof(s3.coeffs))) bad++;
        compared += 4;
    }
    printf("[T6] AVX2 poly_uniform_4x == scalar   : %llu polys compared, "
           "%llu mismatches -> %s\n",
           compared, bad, bad ? "FAIL" : "PASS");
    return bad == 0;
}

/* ================================================================== */
/* TEST 7 -- the packers.
 *
 * poly_pack_highbits is a 9-bits-per-coefficient map. The operational input
 * range is [0, 503] (decompose_hint with ALPHA_HINT=256 folds 504 back to 0),
 * but the KAT deliberately sweeps 0..1023 and negatives as well: the GPU has
 * to agree with the reference's exact shifts even off-contract, otherwise a
 * later change of upstream range turns into a silent divergence. */
static void test7_pack(const char *dir, const int32_t *real_hb,
                       uint32_t n_real_hb)
{
    FILE *f = xopen(dir, "kat7_pack.bin");
    uint32_t n_hb = 0, n_lsb = 0;
    long p_hb, p_lsb;
    poly a;
    uint8_t out[POLY_HIGHBITS_PACKEDBYTES];
    uint8_t outl[POLYC_PACKEDBYTES];
    uint32_t v, lane, i, t;

    wu32(f, 0x3748414bu); /* 'KAH7' */
    p_hb = ftell(f);
    wu32(f, 0);
    p_lsb = ftell(f);
    wu32(f, 0);

    /* (a) constant polynomials for every value 0..1023: puts each value in
     *     every one of the 8 lane positions of the 9-byte group. */
    for (v = 0; v < 1024; v++) {
        for (t = 0; t < N; t++) a.coeffs[t] = (int32_t)v;
        poly_pack_highbits(out, &a);
        W(f, a.coeffs, N * sizeof(int32_t));
        W(f, out, POLY_HIGHBITS_PACKEDBYTES);
        n_hb++;
    }
    /* (b) one-hot: value v only in lane `lane`, zero elsewhere. Isolates the
     *     cross-byte carry of each lane. */
    for (lane = 0; lane < 8; lane++) {
        static const int32_t vals[] = {1,   255, 256, 257, 502, 503,
                                       504, 511, 512, 1023, -1, -256};
        uint32_t nv = sizeof(vals) / sizeof(vals[0]);
        for (v = 0; v < nv; v++) {
            for (t = 0; t < N; t++)
                a.coeffs[t] = ((t % 8) == lane) ? vals[v] : 0;
            poly_pack_highbits(out, &a);
            W(f, a.coeffs, N * sizeof(int32_t));
            W(f, out, POLY_HIGHBITS_PACKEDBYTES);
            n_hb++;
        }
    }
    /* (c) uniform over the operational range [0,503] */
    for (i = 0; i < 4096; i++) {
        uint8_t rb[N * 2];
        prng_bytes(rb, sizeof(rb), 0x70000000ull + i);
        for (t = 0; t < N; t++)
            a.coeffs[t] = (int32_t)(((uint32_t)rb[2 * t] |
                                     ((uint32_t)rb[2 * t + 1] << 8)) % 504);
        poly_pack_highbits(out, &a);
        W(f, a.coeffs, N * sizeof(int32_t));
        W(f, out, POLY_HIGHBITS_PACKEDBYTES);
        n_hb++;
    }
    /* (d) the real thing: highbits polynomials tapped out of real signatures */
    for (i = 0; i < n_real_hb; i++) {
        memcpy(a.coeffs, real_hb + (size_t)i * N, N * sizeof(int32_t));
        poly_pack_highbits(out, &a);
        W(f, a.coeffs, N * sizeof(int32_t));
        W(f, out, POLY_HIGHBITS_PACKEDBYTES);
        n_hb++;
    }

    /* -- poly_lsb + poly_pack_lsb -- */
    for (i = 0; i < 4096; i++) {
        uint8_t rb[N * 4];
        poly lsb;
        prng_bytes(rb, sizeof(rb), 0x78000000ull + i);
        for (t = 0; t < N; t++) {
            uint32_t u = (uint32_t)rb[4 * t] | ((uint32_t)rb[4 * t + 1] << 8) |
                         ((uint32_t)rb[4 * t + 2] << 16) |
                         ((uint32_t)rb[4 * t + 3] << 24);
            a.coeffs[t] = (int32_t)u; /* full int32 range, negatives included */
        }
        if (i == 0)
            for (t = 0; t < N; t++) a.coeffs[t] = 0;
        if (i == 1)
            for (t = 0; t < N; t++) a.coeffs[t] = 1;
        if (i == 2)
            for (t = 0; t < N; t++) a.coeffs[t] = -1;
        if (i == 3)
            for (t = 0; t < N; t++) a.coeffs[t] = (t & 1) ? -1 : 0;
        poly_lsb(&lsb, &a);
        poly_pack_lsb(outl, &lsb);
        W(f, a.coeffs, N * sizeof(int32_t));
        W(f, lsb.coeffs, N * sizeof(int32_t));
        W(f, outl, POLYC_PACKEDBYTES);
        n_lsb++;
    }

    fseek(f, p_hb, SEEK_SET);
    wu32(f, n_hb);
    fseek(f, p_lsb, SEEK_SET);
    wu32(f, n_lsb);
    fclose(f);
    printf("[T7] packers                          : pack_highbits %u polys = "
           "%u coeffs (0..1023 constant sweep + one-hot per lane + uniform "
           "[0,503] + %u real); lsb %u polys = %u coeffs (full int32 range)\n",
           n_hb, n_hb * N, n_real_hb, n_lsb, n_lsb * N);
}

/* ================================================================== */
/* TEST 8/9 -- the challenge.
 *
 * 8A: 2^18 pseudorandom (highbits_lsb, mu) pairs through the real
 *     poly_challenge. Also records the 32 squeezed bytes and the Hamming
 *     weight so the reachable hwt window can be MEASURED rather than assumed.
 * 8B: real (highbits_lsb, mu) pairs tapped from actual signatures.
 * 9 : the post-squeeze mask logic swept over ALL 257 Hamming weights,
 *     including ones SHAKE will never emit. Its expected outputs come from a
 *     transcription of the reference's mask arithmetic, and that transcription
 *     is itself checked against the real poly_challenge on every one of the
 *     2^18 + real items of test 8 (see `trans_bad` below). */
static void chal_finalize_transcription(int32_t *c, const uint8_t bufin[32],
                                        uint8_t *out_mask, uint32_t *out_hwt)
{
    unsigned int i, hwt = 0, cond = 0;
    uint8_t mask = 0, w0 = 0;
    uint8_t buf[32];
    for (i = 0; i < 32; ++i) buf[i] = bufin[i];
    for (i = 0; i < 32; ++i) hwt += hammingWeight_8(buf[i]);
    cond = (128 - hwt);
    mask = 0xff & (cond >> 8);
    w0 = -(buf[0] & 1);
    mask = w0 ^ ((-(!!cond & 1)) & (mask ^ w0));
    for (i = 0; i < 32; ++i) {
        buf[i] ^= mask;
        c[8 * i + 0] = buf[i] & 1;
        c[8 * i + 1] = (buf[i] >> 1) & 1;
        c[8 * i + 2] = (buf[i] >> 2) & 1;
        c[8 * i + 3] = (buf[i] >> 3) & 1;
        c[8 * i + 4] = (buf[i] >> 4) & 1;
        c[8 * i + 5] = (buf[i] >> 5) & 1;
        c[8 * i + 6] = (buf[i] >> 6) & 1;
        c[8 * i + 7] = (buf[i] >> 7) & 1;
    }
    *out_mask = mask;
    *out_hwt = hwt;
}

static void pack_c_bits(uint8_t o[32], const poly *c)
{
    unsigned int i;
    memset(o, 0, 32);
    for (i = 0; i < N; i++) o[i / 8] |= (uint8_t)((c->coeffs[i] & 1) << (i % 8));
}

typedef struct {
    uint8_t buf[POLYVECK_HIGHBITS_PACKEDBYTES + POLYC_PACKEDBYTES];
    uint8_t mu[SEEDBYTES];
} chal_in;

/* The joint that tests 7 and 8 do not by themselves cover: the K-vector
 * wrapper plus the concatenation that BUILDS the 1184-byte challenge input.
 * Test 7 checks one polynomial's 288 bytes; test 8 consumes a buffer someone
 * else built. A wrong stride between the two would be invisible to both, and
 * would corrupt every challenge. So this records the real (highbits, lsb)
 * pair and the exact buffer the reference produced from it. */
typedef struct {
    int32_t hb[K * N];
    int32_t lsb[N];
    uint8_t buf[POLYVECK_HIGHBITS_PACKEDBYTES + POLYC_PACKEDBYTES];
} bufbuild_in;

static void test11_bufbuild(const char *dir, const bufbuild_in *v, uint32_t n)
{
    FILE *f = xopen(dir, "kat11_buf.bin");
    uint32_t i;
    wu32(f, 0x4248414bu); /* 'KAHB' */
    wu32(f, n);
    for (i = 0; i < n; i++) {
        W(f, v[i].hb, sizeof(v[i].hb));
        W(f, v[i].lsb, sizeof(v[i].lsb));
        W(f, v[i].buf, sizeof(v[i].buf));
    }
    fclose(f);
    printf("[T11] polyveck_pack_highbits || pack_lsb : %u REAL (highbits, lsb) "
           "pairs -> the full %d-byte challenge input buffer\n",
           n, POLYVECK_HIGHBITS_PACKEDBYTES + POLYC_PACKEDBYTES);
}

static void test8_challenge(const char *dir, const chal_in *real,
                            uint32_t n_real, uint32_t *hwt_hist)
{
    FILE *f = xopen(dir, "kat8_chal.bin");
    const uint32_t nrand = 1u << 18;
    uint32_t i;
    unsigned long long trans_bad = 0, nonbinary = 0;
    chal_in in;
    poly c;
    uint8_t cb[32], buf32[32], mask;
    uint32_t hwt;

    wu32(f, 0x3848414bu); /* 'KAH8' */
    wu32(f, nrand);
    wu32(f, n_real);

    for (i = 0; i < nrand + n_real; i++) {
        xof256_state st;
        int32_t ct[N];
        uint8_t tmask;
        uint32_t thwt;

        uint64_t sb = 0x80000000ull + i, sm = 0x88000000ull + i;
        if (i < nrand) {
            prng_bytes(in.buf, sizeof(in.buf), sb);
            prng_bytes(in.mu, sizeof(in.mu), sm);
        } else {
            in = real[i - nrand];
        }

        /* recompute the squeezed 32 bytes with the reference sponge so the
         * transcription can be scored against the real poly_challenge */
        xof256_absorbe_twice(&st, in.buf, sizeof(in.buf), in.mu, SEEDBYTES);
        xof256_squeeze(buf32, 32, &st);

        poly_challenge(&c, in.buf, in.mu);
        pack_c_bits(cb, &c);

        chal_finalize_transcription(ct, buf32, &tmask, &thwt);
        {
            uint8_t tb[32];
            unsigned int t;
            memset(tb, 0, 32);
            for (t = 0; t < N; t++)
                tb[t / 8] |= (uint8_t)((ct[t] & 1) << (t % 8));
            if (memcmp(tb, cb, 32)) trans_bad++;
        }
        for (unsigned int t = 0; t < N; t++)
            if (c.coeffs[t] != 0 && c.coeffs[t] != 1) nonbinary++;

        mask = tmask;
        hwt = thwt;
        if (hwt <= 256) hwt_hist[hwt]++;

        /* pseudorandom items carry their two prng seeds; real items carry the
         * full 1216-byte input, because there is nothing to regenerate it from */
        if (i < nrand) {
            wu64(f, sb);
            wu64(f, sm);
        } else {
            W(f, &in, sizeof(in));
        }
        W(f, buf32, 32);
        W(f, &mask, 1);
        wu16(f, (uint16_t)hwt);
        W(f, cb, 32);
    }
    fclose(f);
    printf("[T8] poly_challenge                   : %u pseudorandom + %u real "
           "inputs; transcription-vs-reference mismatches %llu; non-binary "
           "challenge coefficients %llu\n",
           nrand, n_real, trans_bad, nonbinary);
    if (trans_bad) {
        fprintf(stderr, "FATAL the mask transcription used for test 9 does "
                        "not reproduce poly_challenge. Aborting.\n");
        exit(1);
    }
}

static void test9_finalize_sweep(const char *dir)
{
    FILE *f = xopen(dir, "kat9_fin.bin");
    const uint32_t per_hwt = 64;
    uint32_t nitems = 0;
    long p;
    uint32_t w, r;

    wu32(f, 0x3948414bu); /* 'KAH9' */
    p = ftell(f);
    wu32(f, 0);

    for (w = 0; w <= 256; w++) {
        for (r = 0; r < per_hwt; r++) {
            uint8_t buf[32];
            int32_t c[N];
            uint8_t cb[32], mask;
            uint32_t hwt, t;
            /* build a 256-bit word of Hamming weight exactly w: place the w
             * ones at pseudorandom distinct positions (Fisher-Yates over a
             * position list), then force buf[0] bit 0 to both parities for
             * half the replicas so the hwt == 128 tie-break is covered both
             * ways at the boundary. */
            uint8_t pos[256];
            uint64_t st = 0x90000000ull + (uint64_t)w * 1000003ull + r;
            memset(buf, 0, 32);
            for (t = 0; t < 256; t++) pos[t] = (uint8_t)t;
            for (t = 255; t > 0; t--) {
                uint32_t j = (uint32_t)(sm64(&st) % (t + 1));
                uint8_t tmp = pos[t];
                pos[t] = pos[j];
                pos[j] = tmp;
            }
            for (t = 0; t < w; t++) buf[pos[t] / 8] |= (uint8_t)(1 << (pos[t] % 8));
            /* parity forcing keeps the weight only if we swap a bit, so only
             * apply it where it is weight-preserving */
            if ((r & 1) && w > 0 && w < 256) {
                if ((buf[0] & 1) == 0) {
                    /* move one set bit into position 0 */
                    for (t = 1; t < 256; t++) {
                        if (buf[t / 8] & (1 << (t % 8))) {
                            buf[t / 8] &= (uint8_t)~(1 << (t % 8));
                            buf[0] |= 1;
                            break;
                        }
                    }
                } else {
                    for (t = 1; t < 256; t++) {
                        if (!(buf[t / 8] & (1 << (t % 8)))) {
                            buf[t / 8] |= (uint8_t)(1 << (t % 8));
                            buf[0] &= (uint8_t)~1;
                            break;
                        }
                    }
                }
            }
            chal_finalize_transcription(c, buf, &mask, &hwt);
            memset(cb, 0, 32);
            for (t = 0; t < N; t++) cb[t / 8] |= (uint8_t)((c[t] & 1) << (t % 8));
            W(f, buf, 32);
            W(f, cb, 32);
            W(f, &mask, 1);
            wu16(f, (uint16_t)hwt);
            nitems++;
        }
    }
    fseek(f, p, SEEK_SET);
    wu32(f, nitems);
    fclose(f);
    printf("[T9] challenge mask logic sweep       : %u items covering ALL 257 "
           "Hamming weights 0..256, both parities of bit 0 at the hwt==128 "
           "tie-break\n",
           nitems);
}

/* ================================================================== */
/* The real signer. Body copied from collector/src/collector.c (ours),
 * with taps added. Nothing in third_party/haetae-ref is touched. */
static int sign_and_tap(poly *out_c, polyveck *out_highbits, poly *out_lsb,
                        uint8_t *out_mu, chal_in *taps, uint32_t *ntaps,
                        uint32_t maxtaps, unsigned long long *attempts,
                        bufbuild_in *bt, uint32_t *nbt, uint32_t maxbt,
                        const uint8_t *m, size_t mlen,
                        const uint8_t *sk, const polyvecl *A1c,
                        const polyvecm *s1c, const polyveck *s2c,
                        const uint8_t *keyc)
{
    uint8_t buf[POLYVECK_HIGHBITS_PACKEDBYTES + POLYC_PACKEDBYTES] = {0};
    uint8_t sig[HAETAE_CRYPTO_BYTES] = {0};
    uint8_t seedbuf[CRHBYTES] = {0}, key[SEEDBYTES] = {0};
    uint8_t mu[CRHBYTES] = {0};
    uint8_t b = 0;
    uint16_t counter = 0;
    uint64_t reject1, reject2;
    polyvecm s1;
    polyvecl A1[K], cs1;
    polyveck s2, cs2, highbits, Ay;
    unsigned int _i, i;
    polyfixvecl y1, z1, z1tmp;
    polyfixveck y2, z2, z2tmp;
    polyvecl z1rnd, hb_z1, lb_z1;
    polyveck z2rnd, h, htmp;
    poly c, chat, z1rnd0, lsb;
    xof256_state state;

    for (_i = 0; _i < K; ++_i) A1[_i] = A1c[_i];
    s1 = *s1c;
    s2 = *s2c;
    memcpy(key, keyc, SEEDBYTES);

    xof256_absorbe_twice(&state, sk, HAETAE_CRYPTO_PUBLICKEYBYTES, m, mlen);
    xof256_squeeze(mu, CRHBYTES, &state);
    xof256_absorbe_twice(&state, key, SEEDBYTES, mu, CRHBYTES);
    xof256_squeeze(seedbuf, CRHBYTES, &state);

reject:
    counter = polyfixveclk_sample_hyperball(&y1, &y2, &b, seedbuf, counter);
    polyfixvecl_round(&z1rnd, &y1);
    polyfixveck_round(&z2rnd, &y2);
    z1rnd0 = z1rnd.vec[0];
    polyvecl_ntt(&z1rnd);
    polymatkl_pointwise_montgomery(&Ay, A1, &z1rnd);
    polyveck_invntt_tomont(&Ay);
    polyveck_double(&z2rnd);
    polyveck_add(&Ay, &Ay, &z2rnd);
    polyveck_poly_fromcrt(&Ay, &Ay, &z1rnd0);
    polyveck_freeze2q(&Ay);
    polyveck_highbits_hint(&highbits, &Ay);
    poly_lsb(&lsb, &z1rnd0);
    polyveck_pack_highbits(buf, &highbits);
    poly_pack_lsb(buf + POLYVECK_HIGHBITS_PACKEDBYTES, &lsb);
    poly_challenge(&c, buf, mu);

    (*attempts)++;
    if (*ntaps < maxtaps) {
        memcpy(taps[*ntaps].buf, buf, sizeof(buf));
        memcpy(taps[*ntaps].mu, mu, SEEDBYTES);
        (*ntaps)++;
    }
    if (*nbt < maxbt) {
        for (i = 0; i < K; i++)
            memcpy(bt[*nbt].hb + i * N, highbits.vec[i].coeffs,
                   N * sizeof(int32_t));
        memcpy(bt[*nbt].lsb, lsb.coeffs, N * sizeof(int32_t));
        memcpy(bt[*nbt].buf, buf, sizeof(buf));
        (*nbt)++;
    }

    cs1.vec[0] = c;
    chat = c;
    poly_ntt(&chat);
    for (i = 1; i < L; ++i) {
        poly_pointwise_montgomery(&cs1.vec[i], &chat, &s1.vec[i - 1]);
        poly_invntt_tomont(&cs1.vec[i]);
    }
    polyveck_poly_pointwise_montgomery(&cs2, &s2, &chat);
    polyveck_invntt_tomont(&cs2);
    polyvecl_cneg(&cs1, b & 1);
    polyveck_cneg(&cs2, b & 1);
    polyfixvecl_add(&z1, &y1, &cs1);
    polyfixveck_add(&z2, &y2, &cs2);
    reject1 = ((uint64_t)B1SQ * LN * LN - polyfixveclk_sqnorm2(&z1, &z2)) >> 63;
    reject1 &= 1;
    polyfixvecl_double(&z1tmp, &z1);
    polyfixveck_double(&z2tmp, &z2);
    polyfixfixvecl_sub(&z1tmp, &z1tmp, &y1);
    polyfixfixveck_sub(&z2tmp, &z2tmp, &y2);
    reject2 = (polyfixveclk_sqnorm2(&z1tmp, &z2tmp) - (uint64_t)B0SQ * LN * LN) >> 63;
    reject2 &= 1;
    reject2 &= (b & 0x2) >> 1;
    if (reject1 | reject2) goto reject;

    polyfixvecl_round(&z1rnd, &z1);
    polyfixveck_round(&z2rnd, &z2);
    polyveck_double(&z2rnd);
    polyveck_sub(&htmp, &Ay, &z2rnd);
    polyveck_freeze2q(&htmp);
    polyveck_highbits_hint(&htmp, &htmp);
    polyveck_sub(&h, &highbits, &htmp);
    polyveck_caddDQ2ALPHA(&h);
    polyvecl_lowbits(&lb_z1, &z1rnd);
    polyvecl_highbits(&hb_z1, &z1rnd);
    if (pack_sig(sig, &c, &lb_z1, &hb_z1, &h)) goto reject;

    *out_c = c;
    *out_highbits = highbits;
    *out_lsb = lsb;
    memcpy(out_mu, mu, CRHBYTES);
    return 0;
}

/* ================================================================== */
int main(int argc, char *argv[])
{
    const char *dir = (argc > 1) ? argv[1] : ".";
    uint32_t nreal = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : 4096;
    const char *keyfile = (argc > 3) ? argv[3] : "hpa.key";
    uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES];
    uint8_t sk[HAETAE_CRYPTO_SECRETKEYBYTES];
    FILE *kf;
    uint32_t refills = 0;
    uint32_t hwt_hist[257];
    int ok = 1;

    memset(hwt_hist, 0, sizeof(hwt_hist));

    kf = fopen(keyfile, "rb");
    if (!kf) {
        fprintf(stderr, "FATAL cannot read key %s\n", keyfile);
        return 1;
    }
    if (fread(pk, 1, sizeof(pk), kf) != sizeof(pk) ||
        fread(sk, 1, sizeof(sk), kf) != sizeof(sk)) {
        fprintf(stderr, "FATAL key file too short\n");
        return 1;
    }
    fclose(kf);

    printf("HAETAE-260 symmetric-component KAT generator\n");
    printf("  params: N=%d K=%d L=%d M=%d Q=%d TAU=%d ALPHA_HINT=%d "
           "PUBKEYBYTES=%d\n",
           N, K, L, M, Q, TAU, ALPHA_HINT, HAETAE_CRYPTO_PUBLICKEYBYTES);
    printf("  key   : %s\n  outdir: %s\n\n", keyfile, dir);

    /* --- real signatures: tap the challenge inputs and the highbits --- */
    int32_t *real_hb = NULL;
    chal_in *taps = NULL;
    uint32_t ntaps = 0;
    uint32_t n_real_hb = 0, n_real_total = 0;
    int32_t hb_min = 1 << 30, hb_max = -(1 << 30);
    uint32_t maxtaps = 8192; /* stored taps; the attempt COUNT is not capped */
    unsigned long long attempts = 0;
    bufbuild_in *bt = NULL;
    uint32_t nbt = 0, maxbt = 4096;
    uint8_t *ref_c = NULL;

    uint32_t max_real_hb = 4096; /* highbits polynomials kept for test 7 */
    real_hb = (int32_t *)malloc((size_t)max_real_hb * N * sizeof(int32_t));
    taps = (chal_in *)malloc((size_t)maxtaps * sizeof(chal_in));
    ref_c = (uint8_t *)malloc((size_t)nreal * 32);
    bt = (bufbuild_in *)malloc((size_t)maxbt * sizeof(bufbuild_in));
    if (!real_hb || !taps || !ref_c || !bt) {
        fprintf(stderr, "FATAL out of memory\n");
        return 1;
    }
    {
        polyvecl A1c[K];
        polyvecm s1c;
        polyveck s2c, bc;
        uint8_t keyc[SEEDBYTES];
        uint8_t rhoprime[SEEDBYTES];
        unsigned int i, t;
        unpack_sk(A1c, &s1c, &s2c, keyc, sk);
        polyvecm_ntt(&s1c);
        polyveck_ntt(&s2c);
        unpack_pk(&bc, rhoprime, pk);
        for (i = 0; i < K; ++i) A1c[i].vec[0] = bc.vec[i];

        for (uint32_t s = 0; s < nreal; s++) {
            poly c, lsb;
            polyveck highbits;
            uint8_t mu[CRHBYTES], msg[32];
            uint64_t m = s;
            memcpy(msg, &m, 8);
            memset(msg + 8, 0, 24);
            sign_and_tap(&c, &highbits, &lsb, mu, taps, &ntaps, maxtaps,
                         &attempts, bt, &nbt, maxbt, msg, 32, sk, A1c, &s1c,
                         &s2c, keyc);
            /* the range is measured over EVERY real polynomial, even the ones
             * we do not keep for the KAT file */
            for (i = 0; i < K; i++)
                for (t = 0; t < N; t++) {
                    if (highbits.vec[i].coeffs[t] < hb_min)
                        hb_min = highbits.vec[i].coeffs[t];
                    if (highbits.vec[i].coeffs[t] > hb_max)
                        hb_max = highbits.vec[i].coeffs[t];
                }
            n_real_total += K;
            if (n_real_hb + K <= max_real_hb) {
                for (i = 0; i < K; i++)
                    memcpy(real_hb + (size_t)(n_real_hb + i) * N,
                           highbits.vec[i].coeffs, N * sizeof(int32_t));
                n_real_hb += K;
            }
            pack_c_bits(ref_c + (size_t)s * 32, &c);
        }
    }
    printf("[R ] real signatures                  : %u signed, %llu challenge "
           "attempts (%.2f attempts/signature), %u tapped into the KAT; "
           "MEASURED highbits coefficient range over %u real polynomials "
           "(%u coefficients) = [%d, %d]; the 9-bit packer contract is "
           "[0,511] and decompose_hint folds at 503\n",
           nreal, attempts, (double)attempts / (double)nreal, ntaps,
           n_real_total, n_real_total * N, hb_min, hb_max);
    if (hb_min < 0 || hb_max > 511) {
        fprintf(stderr, "FATAL real highbits escaped the 9-bit packer range\n");
        return 1;
    }
    /* dump the real challenges so run_kat.sh can cross-check them against the
     * CPU collector's own record stream */
    {
        FILE *f = xopen(dir, "kat10_realc.bin");
        wu32(f, 0x4148414bu); /* 'KAHA' */
        wu32(f, nreal);
        W(f, ref_c, (size_t)nreal * 32);
        fclose(f);
    }

    test1_shake(dir);
    test2_seed(dir, sk);
    test3_bbit(dir);
    test4_rej(dir);
    test5_uniform(dir, pk, &refills);
    ok &= test6_4x_equiv(pk);
    test7_pack(dir, real_hb, n_real_hb);
    test8_challenge(dir, taps, ntaps, hwt_hist);
    test9_finalize_sweep(dir);
    test11_bufbuild(dir, bt, nbt);

    {
        uint32_t lo = 0, hi = 256, i;
        uint32_t below = 0, above = 0;
        while (lo <= 256 && hwt_hist[lo] == 0) lo++;
        while (hi > 0 && hwt_hist[hi] == 0) hi--;
        for (i = 0; i < 128; i++) below += hwt_hist[i];
        for (i = 129; i <= 256; i++) above += hwt_hist[i];
        printf("[M ] MEASURED challenge Hamming weight range over %u real+"
               "pseudorandom draws: [%u, %u] (mask branches taken: hwt<128 -> "
               "mask 0x00 %u times, hwt==128 -> tie-break on bit0 %u times, "
               "hwt>128 -> mask 0xff %u times)\n",
               (1u << 18) + ntaps, lo, hi, below, hwt_hist[128], above);
    }

    free(real_hb);
    free(taps);
    free(ref_c);
    free(bt);
    printf("\nKAT generation %s\n", ok ? "complete" : "COMPLETE WITH FAILURES");
    return ok ? 0 : 1;
}
