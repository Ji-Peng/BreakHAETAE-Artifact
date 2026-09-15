/**
 * collector.c -- an instrumented HAETAE signature collector.
 *
 * This is the "collect" stage of the collect -> aggregate -> analyse pipeline.
 * It signs a contiguous, half-open band of distinct messages under one key and
 * streams one fixed-size record per signature to a file or to stdout, where the
 * accumulator consumes it.
 *
 * WHY THIS FILE IS NOT INSIDE THE REFERENCE TREE
 * The reference implementation is fetched pristine and is never patched, so the
 * claim that the measurements were produced by unmodified reference code stays
 * checkable by a reader rather than merely asserted.  All instrumentation lives
 * here, outside that tree, and is compiled AGAINST it.  This file began as a
 * copy of the reference tree's own bulk-collection test program.
 *
 * THE ONE DEVIATION FROM THAT ORIGINAL, AND THE ARGUMENT THAT IT IS SAFE
 * The reference collector rebuilds, for every single signature, quantities that
 * depend only on the key: unpack_sk re-expands the whole K x L matrix A by
 * SHAKE rejection sampling, the NTTs of s1 and s2 are recomputed, and the
 * verifier-side reconstruction expands A a second time from the public key.
 * All of that is hoisted out of the signing loop below and computed once.  It
 * is worth roughly five percent, and more where SHAKE is slow relative to the
 * rest.
 *
 * The safety argument is not that the transformation looks equivalent.  It is
 * that the output is byte-identical: signing the same message bands with the
 * unmodified reference collector and with this one yields the same stream.
 * That check is not optional, because the hoist also makes the signer and the
 * verifier-side reconstruction share one copy of A -- which is legitimate only
 * if those two were already equal.  The byte comparison is what establishes it.
 * The self-test performs this comparison; see selftest/.
 *
 * DETERMINISM AND WHY THE MESSAGE COUNTER IS 64 BITS
 * The scheme signs deterministically, so signing the same message twice yields
 * the identical transcript.  The estimator downstream is a ratio of running
 * sums, so a transcript counted twice does not average away: it moves both sums
 * in a fixed direction and biases the estimate.  Distinctness of messages is
 * therefore a correctness requirement, not bookkeeping.  The message counter is
 * uint64 and the low eight bytes of the 32-byte message carry it little-endian,
 * so the number of distinct messages is not capped below 2^64.  A 32-bit
 * counter would silently cap it at about 4.3e9 and make workers re-sign the
 * same range without any error being raised.
 *
 * PARAMETER SETS
 * Generic over the three HAETAE parameter sets; the set is selected at compile
 * time by the reference tree being linked (HAETAE_MODE 2, 3 or 5).  The record
 * geometry follows from it, and the build verifies the geometry by measurement
 * rather than trusting the flag.
 *
 * ON-DISK FORMATS
 * Two files, and neither carries a magic number or a per-record header: the
 * record is fixed-size and its size is derived from the parameter set, which
 * the build verifies by measuring an actual record rather than by trusting a
 * compile-time flag.
 *
 * 1. The record stream written by `run`.  No file header at all.  Per
 *    signature, exactly (L + K + 1) * N + 1 little-endian int32:
 *
 *      z1     L polynomials, N coefficients each -- the signer's rounded
 *             first response.  Channel 0 is the keyless pilot: the first
 *             secret coordinate is pinned to the constant 1, so this channel
 *             carries no key material, which is why L = M + 1.
 *      z2v    K polynomials -- the VERIFIER'S RECONSTRUCTION of the second
 *             response, recomputed from (z1, h, c) and the public key.  See
 *             the warning below.
 *      c      N coefficients -- the challenge, as a 0/1 vector.
 *      b      ONE int32 -- the branch diagnostic, the accepted mode's sign as
 *             (b & 3).  The accumulator reads bit 0 only.  NOT PUBLIC: the
 *             signer never transmits it, so every quantity formed against it
 *             is a diagnostic of ours and not an adversary's to compute.
 *
 *    That is 7172 bytes per record at HAETAE-120, 10244 at HAETAE-180 and
 *    12292 at HAETAE-260.
 *
 *    WHAT z2v IS NOT.  It is the verifier's reconstruction, NOT the signer's
 *    own rounded second response.  The two are different objects: emitting
 *    both and diffing them over 500 signatures at HAETAE-260 has 99.25% of
 *    coefficients disagree, on every record, by a median of 32.  That is
 *    benign low-order commitment traffic and not an error, but a parser that
 *    takes one for the other is reading a different quantity than it thinks.
 *
 *    The signer's own z2 is computed inside this file and deliberately NOT
 *    written: an adversary does not see it, so
 *    letting it into the stream would put a non-transcript quantity in front
 *    of the estimator.  For the same reason the hint h, the hint base w0, the
 *    reconstructed w1 and the raw pre-hint value are computed and discarded.
 *
 * 2. The key material written by `keygen`, which the collectors share and the
 *    analysis reads.  This is a SEPARATE pair of files, never part of the
 *    record stream:
 *
 *      <keyfile>        pk || sk, raw bytes, no header.
 *      <keyfile>.meta   five uint32 (N, K, L, M, pk_bytes), then pk_bytes of
 *                       public key, then M polynomials of s1 and K of s2 as
 *                       int32.
 *
 *    The secret vectors in the .meta file are FOR SCORING ONLY.  Nothing on
 *    the estimation path reads them; they exist so a run can be graded after
 *    the fact against ground truth.
 *
 * Usage: collector keygen <keyfile>
 *        collector run <num_sigs> <offset> <keyfile> <out>
 *        <out> = "-" streams the records to stdout; logs go to stderr.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyfix.h"
#include "polymat.h"
#include "polyvec.h"
#include "randombytes.h"
#include "sign.h"
#include "symmetric.h"

#define HINT_PK_VIEW_MAGIC 0x31504848u

static void reconstruct_hint_response(polyvecl *out_z1, polyveck *out_z2,
                                      polyveck *out_w0, polyveck *out_w1,
                                      polyveck *out_raw, const uint8_t *pk,
                                      const poly *c,
                                      const polyvecl *lowbits_z1,
                                      const polyvecl *highbits_z1,
                                      const polyveck *h,
                                      const polyvecl *A1c)
{
    unsigned int i;
    polyvecl A1[K], z1tmp;
    polyveck highbits;
    poly wprime;

    for (i = 0; i < K; ++i)
        A1[i] = A1c[i];

    for (i = 0; i < L; ++i) {
        poly_compose(&out_z1->vec[i], &highbits_z1->vec[i],
                     &lowbits_z1->vec[i]);
    }
    z1tmp = *out_z1;

    poly_sub(&wprime, &z1tmp.vec[0], c);
    poly_lsb(&wprime, &wprime);

    polyvecl_ntt(&z1tmp);
    polymatkl_pointwise_montgomery(&highbits, A1, &z1tmp);
    polyveck_invntt_tomont(&highbits);
    polyveck_poly_fromcrt(&highbits, &highbits, &wprime);
    polyveck_freeze2q(&highbits);

    *out_raw = highbits;
    polyveck_highbits_hint(out_w0, &highbits);
    *out_w1 = *out_w0;
    polyveck_add(out_w1, out_w1, h);
    polyveck_csubDQ2ALPHA(out_w1);

    polyveck_mul_alpha(out_z2, out_w1);
    polyveck_sub(out_z2, out_z2, &highbits);
    poly_add(&out_z2->vec[0], &out_z2->vec[0], &wprime);
    polyveck_reduce2q(out_z2);
    polyveck_div2(out_z2);
}

static int sign_and_collect_hint(
    polyvecl *out_z1rnd, polyveck *out_z2rnd, polyvecl *out_pub_z1,
    polyveck *out_pub_z2, poly *out_c, polyveck *out_h, polyveck *out_w0,
    polyveck *out_w1, polyveck *out_raw, int32_t *out_b, const uint8_t *m,
    size_t mlen, const uint8_t *pk, const uint8_t *sk,
    const polyvecl *A1c, const polyvecm *s1c, const polyveck *s2c,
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
    unsigned int _i;
    polyfixvecl y1, z1, z1tmp;
    polyfixveck y2, z2, z2tmp;
    polyvecl z1rnd, hb_z1, lb_z1;
    polyveck z2rnd, z2rnd_out, h, htmp;
    poly c, chat, z1rnd0, lsb;
    xof256_state state;
    unsigned int i;

    for (_i = 0; _i < K; ++_i)
        A1[_i] = A1c[_i];
    s1 = *s1c;
    s2 = *s2c;
    memcpy(key, keyc, SEEDBYTES);

    xof256_absorbe_twice(&state, sk, HAETAE_CRYPTO_PUBLICKEYBYTES, m,
                         mlen);
    xof256_squeeze(mu, CRHBYTES, &state);
    xof256_absorbe_twice(&state, key, SEEDBYTES, mu, CRHBYTES);
    xof256_squeeze(seedbuf, CRHBYTES, &state);

reject:
    counter =
        polyfixveclk_sample_hyperball(&y1, &y2, &b, seedbuf, counter);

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

    reject1 =
        ((uint64_t)B1SQ * LN * LN - polyfixveclk_sqnorm2(&z1, &z2)) >> 63;
    reject1 &= 1;

    polyfixvecl_double(&z1tmp, &z1);
    polyfixveck_double(&z2tmp, &z2);
    polyfixfixvecl_sub(&z1tmp, &z1tmp, &y1);
    polyfixfixveck_sub(&z2tmp, &z2tmp, &y2);

    reject2 = (polyfixveclk_sqnorm2(&z1tmp, &z2tmp) -
               (uint64_t)B0SQ * LN * LN) >>
              63;
    reject2 &= 1;
    reject2 &= (b & 0x2) >> 1;

    if (reject1 | reject2) {
        goto reject;
    }

    polyfixvecl_round(&z1rnd, &z1);
    polyfixveck_round(&z2rnd, &z2);
    z2rnd_out = z2rnd;

    polyveck_double(&z2rnd);
    polyveck_sub(&htmp, &Ay, &z2rnd);
    polyveck_freeze2q(&htmp);
    polyveck_highbits_hint(&htmp, &htmp);
    polyveck_sub(&h, &highbits, &htmp);
    polyveck_caddDQ2ALPHA(&h);

    polyvecl_lowbits(&lb_z1, &z1rnd);
    polyvecl_highbits(&hb_z1, &z1rnd);

    if (pack_sig(sig, &c, &lb_z1, &hb_z1, &h)) {
        goto reject;
    }

    *out_z1rnd = z1rnd;
    *out_z2rnd = z2rnd_out;
    *out_c = c;
    *out_h = h;
    *out_b = (int32_t)(b & 0x3);
    reconstruct_hint_response(out_pub_z1, out_pub_z2, out_w0, out_w1,
                              out_raw, pk, &c, &lb_z1, &hb_z1, &h, A1c);
    return 0;
}

/* The two subcommands.  Layout of every file named here is documented in full
 * at the top of this file; this block is the interface only.
 *
 *   collector keygen <keyfile>
 *       generate ONE shared key; write <keyfile> (pk||sk) and <keyfile>.meta
 *       (N K L M pkbytes, pk, s1, s2) for scoring.
 *   collector run <num> <offset> <keyfile> <out>
 *       load the shared key; sign messages [offset, offset+num); stream a
 *       minimal record per signature to <out> ("-" = stdout):
 *           z1 (L*N i32) | z2v (K*N i32, the VERIFIER's reconstruction)
 *             | c (N i32) | b (1 i32, branch diagnostic, not public)
 *       so many processes can share one key over disjoint message ranges.
 */
int main(int argc, char *argv[])
{
    if (argc >= 3 && strcmp(argv[1], "keygen") == 0) {
        const char *keyfile = argv[2];
        uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES];
        uint8_t sk[HAETAE_CRYPTO_SECRETKEYBYTES];
        crypto_sign_keypair(pk, sk);
        FILE *kf = fopen(keyfile, "wb");
        if (!kf) { fprintf(stderr, "cannot write keyfile %s\n", keyfile); return 1; }
        fwrite(pk, 1, HAETAE_CRYPTO_PUBLICKEYBYTES, kf);
        fwrite(sk, 1, HAETAE_CRYPTO_SECRETKEYBYTES, kf);
        fclose(kf);

        polyvecl A1_dummy[K];
        polyvecm s1;
        polyveck s2;
        uint8_t key_dummy[SEEDBYTES];
        unpack_sk(A1_dummy, &s1, &s2, key_dummy, sk);

        char metafile[2048];
        snprintf(metafile, sizeof(metafile), "%s.meta", keyfile);
        FILE *mf = fopen(metafile, "wb");
        if (!mf) { fprintf(stderr, "cannot write meta\n"); return 1; }
        uint32_t mh[5] = {(uint32_t)N, (uint32_t)K, (uint32_t)L, (uint32_t)M,
                          (uint32_t)HAETAE_CRYPTO_PUBLICKEYBYTES};
        fwrite(mh, sizeof(uint32_t), 5, mf);
        fwrite(pk, 1, HAETAE_CRYPTO_PUBLICKEYBYTES, mf);
        for (unsigned int i = 0; i < M; i++)
            fwrite(s1.vec[i].coeffs, sizeof(int32_t), N, mf);
        for (unsigned int i = 0; i < K; i++)
            fwrite(s2.vec[i].coeffs, sizeof(int32_t), N, mf);
        fclose(mf);
        fprintf(stderr, "keygen -> %s (+ .meta) N=%d K=%d L=%d M=%d\n",
                keyfile, N, K, L, M);
        return 0;
    }

    if (argc >= 6 && strcmp(argv[1], "run") == 0) {
        uint64_t num_sigs = strtoull(argv[2], NULL, 10);
        uint64_t offset = strtoull(argv[3], NULL, 10);
        const char *keyfile = argv[4];
        const char *outfile = argv[5];

        uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES];
        uint8_t sk[HAETAE_CRYPTO_SECRETKEYBYTES];
        FILE *kf = fopen(keyfile, "rb");
        if (!kf) { fprintf(stderr, "cannot read keyfile %s\n", keyfile); return 1; }
        if (fread(pk, 1, HAETAE_CRYPTO_PUBLICKEYBYTES, kf) != HAETAE_CRYPTO_PUBLICKEYBYTES ||
            fread(sk, 1, HAETAE_CRYPTO_SECRETKEYBYTES, kf) != HAETAE_CRYPTO_SECRETKEYBYTES) {
            fprintf(stderr, "keyfile too short\n"); fclose(kf); return 1;
        }
        fclose(kf);

        FILE *fp = (strcmp(outfile, "-") == 0) ? stdout : fopen(outfile, "wb");
        if (!fp) { fprintf(stderr, "cannot open %s\n", outfile); return 1; }

        /* HOISTED: A (from the seed), the NTT of the secret and the verifier's
         * copy of A are all functions of the KEY only.  The reference collector
         * rebuilds them for every single signature -- two full matrix
         * expansions, each a K*L-polynomial SHAKE rejection sampling.
         *
         * This is the ONE deviation from the reference collector, so it is made
         * switchable rather than merely asserted to be safe.  Building with
         * -DHPA_NO_HOIST recomputes the block inside the loop, exactly as the
         * reference does.  The self-test builds both and compares the two
         * record streams byte for byte; they must be identical.  That check is
         * what licenses the hoist, and it also establishes the thing the hoist
         * quietly assumes -- that the signer's copy of A and the verifier's
         * reconstruction of it from the public key were already equal. */
        polyvecl A1c[K];
        polyvecm s1c;
        polyveck s2c, bc;
        uint8_t keyc[SEEDBYTES];
        {
            uint8_t rhoprime[SEEDBYTES];
            unsigned int i;
            unpack_sk(A1c, &s1c, &s2c, keyc, sk);
            polyvecm_ntt(&s1c);
            polyveck_ntt(&s2c);
            /* verifier-side copy: identical construction from the public key */
            unpack_pk(&bc, rhoprime, pk);
#if D == 1
            { polyveck ac; polyveck_expand(&ac, rhoprime);
              polyveck_double(&bc); polyveck_sub(&bc, &ac, &bc);
              polyveck_double(&bc); polyveck_ntt(&bc); }
#endif
            for (i = 0; i < K; ++i) A1c[i].vec[0] = bc.vec[i];
        }
#define HPA_EXPAND_KEY()                                                       \
        do {                                                                   \
            uint8_t rhoprime_[SEEDBYTES];                                      \
            unsigned int i_;                                                   \
            unpack_sk(A1c, &s1c, &s2c, keyc, sk);                              \
            polyvecm_ntt(&s1c);                                                \
            polyveck_ntt(&s2c);                                                \
            unpack_pk(&bc, rhoprime_, pk);                                     \
            HPA_D1_FIXUP();                                                    \
            for (i_ = 0; i_ < K; ++i_) A1c[i_].vec[0] = bc.vec[i_];            \
        } while (0)
#if D == 1
#define HPA_D1_FIXUP()                                                         \
        do { polyveck ac_; polyveck_expand(&ac_, rhoprime_);                   \
             polyveck_double(&bc); polyveck_sub(&bc, &ac_, &bc);               \
             polyveck_double(&bc); polyveck_ntt(&bc); } while (0)
#else
#define HPA_D1_FIXUP() do { } while (0)
#endif

        polyvecl z1rnd, pub_z1;
        polyveck z2rnd, pub_z2, h, w0, w1, raw;
        poly c;
        int32_t bdiag;
        uint8_t msg[32];
        clock_t start = clock();

        for (uint64_t t = 0; t < num_sigs; t++) {
#ifdef HPA_NO_HOIST
            /* Reference behaviour: rebuild the key-only quantities every
             * signature.  Slower, and must produce the identical stream. */
            HPA_EXPAND_KEY();
#endif
            uint64_t m = t + offset;       /* 8-byte message: 2^64 distinct, NEVER wraps */
            memcpy(msg, &m, sizeof(m));     /* low 8 bytes = little-endian m */
            memset(msg + sizeof(m), 0, sizeof(msg) - sizeof(m));
            sign_and_collect_hint(&z1rnd, &z2rnd, &pub_z1, &pub_z2, &c, &h,
                                  &w0, &w1, &raw, &bdiag, msg, sizeof(msg), pk, sk,
                                  A1c, &s1c, &s2c, keyc);
            for (unsigned int i = 0; i < L; i++)
                fwrite(z1rnd.vec[i].coeffs, sizeof(int32_t), N, fp);
            for (unsigned int i = 0; i < K; i++)
                fwrite(pub_z2.vec[i].coeffs, sizeof(int32_t), N, fp);
            fwrite(c.coeffs, sizeof(int32_t), N, fp);
            fwrite(&bdiag, sizeof(int32_t), 1, fp);

            if ((t + 1) % 100000 == 0) {
                double el = (double)(clock() - start) / CLOCKS_PER_SEC;
                fprintf(stderr, "  off=%llu [%llu/%llu] %.0f sigs/sec\n",
                        (unsigned long long)offset, (unsigned long long)(t + 1),
                        (unsigned long long)num_sigs, (t + 1) / el);
            }
        }
        if (fp != stdout) fclose(fp); else fflush(fp);
        return 0;
    }

    fprintf(stderr,
            "Usage:\n  %s keygen <keyfile>\n  %s run <num> <offset> <keyfile> <out>\n",
            argv[0], argv[0]);
    return 1;
}
