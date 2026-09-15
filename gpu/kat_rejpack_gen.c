/**
 * kat_rejpack_gen.c -- reference vectors for the reject/pack component.
 *
 * WHY THIS EXISTS EVEN THOUGH THE FULL PIPELINE ALREADY COMPARES
 * BYTE-FOR-BYTE
 * ---------------------------------------------------------------------------
 * The end-to-end record comparison is a strong test of almost everything,
 * but it is nearly BLIND to the rANS encoder. The encoded bytes are not in
 * the record; only the encoded SIZE is, and only through the accept/reject
 * gate, and only when that size crosses one of four thresholds. A size
 * computation that is off by a byte or two on ordinary inputs produces the
 * same accept decision on essentially every real signature -- so 500 000
 * identical records would prove nothing about it, right up until the day a
 * size lands on a boundary and the two implementations start signing
 * different messages.
 *
 * That is exactly the failure this project has already been burned by
 * twice (a 4096-sample KAT that hid a 2.3% error; a variant that was inert
 * because the vectorised path ran instead). So the encoder is compared
 * against the reference's actual uint16_t return value, on inputs chosen
 * to sweep the size across and past every threshold, not on inputs that
 * look like real data.
 *
 * The vectors stream over a PIPE to the checker (no multi-hundred-MB
 * files), and every expected value comes from calling the reference
 * function -- the real encode_h / encode_hb_z1 / pack_sig /
 * polyfixveclk_sqnorm2 / poly_highbits / poly_lowbits / poly_compose,
 * linked from the pristine tree.
 *
 *   ./kat_rejpack_gen <nitems> | ./kat_rejpack_check
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoding.h"
#include "kat_rejpack_format.h"
#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyfix.h"
#include "polyvec.h"

/* ---------------------------------------------------------------- rng
 * ---- */
/* xorshift128+, so the checker never needs to agree on a PRNG: every input
 * travels down the pipe next to its expected output. */
static uint64_t rs[2] = {0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL};
static uint64_t rnd64(void)
{
    uint64_t x = rs[0], y = rs[1];
    rs[0] = y;
    x ^= x << 23;
    rs[1] = x ^ y ^ (x >> 17) ^ (y >> 26);
    return rs[1] + y;
}
static uint32_t rnd32(void)
{
    return (uint32_t)(rnd64() >> 11);
}
static uint32_t rndbelow(uint32_t n)
{
    return rnd32() % n;
}

static void emit(const void *p, size_t n)
{
    if (fwrite(p, 1, n, stdout) != n) {
        fprintf(stderr, "kat_rejpack_gen: short write\n");
        exit(3);
    }
}

/* ------------------------------------------ the reference, as this KAT
 * sees it */
/* Thin wrappers so every expected value in the stream is literally the
 * return value of the reference function, never a re-derivation of it. */
static uint32_t encode_h_size_ref(const int32_t *h)
{
    static uint8_t buf[N * K];
    return encode_h(buf, h);
}
static uint32_t encode_hb_z1_size_ref(const int32_t *hb)
{
    static uint8_t buf[N * L];
    return encode_hb_z1(buf, hb);
}
/* pack_sig's return value depends on `c` and `lowbits_z1` only through the
 * bytes it writes into `sig`, never through the size test, so they are
 * filled with an arbitrary fixed pattern. The signature buffer is real, so
 * the "SEEDBYTES + L*N + 2 + sizes > HAETAE_CRYPTO_BYTES" test is the
 * reference's own. */
static int pack_sig_reject_ref(const int32_t *hb, const int32_t *h)
{
    static uint8_t sig[HAETAE_CRYPTO_BYTES];
    static poly c;
    static polyvecl lb, hbv;
    static polyveck hv;
    for (unsigned i = 0; i < N; i++)
        c.coeffs[i] = (int32_t)(i & 1);
    for (unsigned i = 0; i < L; i++)
        for (unsigned j = 0; j < N; j++) {
            lb.vec[i].coeffs[j] = 0;
            hbv.vec[i].coeffs[j] = hb[i * N + j];
        }
    for (unsigned i = 0; i < K; i++)
        for (unsigned j = 0; j < N; j++)
            hv.vec[i].coeffs[j] = h[i * N + j];
    return pack_sig(sig, &c, &lb, &hbv, &hv);
}

/* ------------------------------------------------- real signer
 * intermediates */
/* Tapped by re-running the collector's per-attempt flow on the real
 * key, so the "real" classes below are the actual distribution the signer
 * sees and not a guess at it. */
#define TAP_MAX 4096
static int32_t tap_h[TAP_MAX][N * K];
static int32_t tap_hb[TAP_MAX][N * L];
static int32_t tap_z1rnd[TAP_MAX][N * L];
static int ntap = 0;

extern void hpa_kat_tap_real(
    int want); /* defined below, after the helpers */

/* A stripped copy of sign_and_collect_hint that stops once it has the two
 * arrays this component consumes. It is a COPY, so it could drift from the
 * collector; the drift is bounded by the fact that these vectors only have
 * to be *representative*, while correctness is established by the
 * full-pipeline byte comparison. Boundary coverage below does not depend
 * on it at all. */
#include "polymat.h"
#include "sign.h"
#include "symmetric.h"

static void tap_real(const char *keyfile, int want)
{
    uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES],
        sk[HAETAE_CRYPTO_SECRETKEYBYTES];
    FILE *kf = fopen(keyfile, "rb");
    if (!kf) {
        fprintf(stderr, "kat_rejpack_gen: cannot open %s\n", keyfile);
        exit(3);
    }
    if (fread(pk, 1, sizeof pk, kf) != sizeof pk ||
        fread(sk, 1, sizeof sk, kf) != sizeof sk) {
        fprintf(stderr, "kat_rejpack_gen: key too short\n");
        exit(3);
    }
    fclose(kf);

    polyvecl A1c[K];
    polyvecm s1c;
    polyveck s2c, bc;
    uint8_t keyc[SEEDBYTES], rhoprime[SEEDBYTES];
    unpack_sk(A1c, &s1c, &s2c, keyc, sk);
    polyvecm_ntt(&s1c);
    polyveck_ntt(&s2c);
    unpack_pk(&bc, rhoprime, pk);
    for (unsigned i = 0; i < K; ++i)
        A1c[i].vec[0] = bc.vec[i];

    for (uint64_t t = 0; ntap < want && t < 200000; t++) {
        uint8_t buf[POLYVECK_HIGHBITS_PACKEDBYTES + POLYC_PACKEDBYTES] = {
            0};
        uint8_t seedbuf[CRHBYTES] = {0}, mu[CRHBYTES] = {0}, b = 0;
        uint8_t msg[32];
        uint16_t counter = 0;
        xof256_state state;
        polyvecm s1 = s1c;
        polyveck s2 = s2c;
        polyvecl A1[K];
        for (unsigned i = 0; i < K; ++i)
            A1[i] = A1c[i];

        memcpy(msg, &t, 8);
        memset(msg + 8, 0, 24);
        xof256_absorbe_twice(&state, sk, HAETAE_CRYPTO_PUBLICKEYBYTES, msg,
                             32);
        xof256_squeeze(mu, CRHBYTES, &state);
        xof256_absorbe_twice(&state, keyc, SEEDBYTES, mu, CRHBYTES);
        xof256_squeeze(seedbuf, CRHBYTES, &state);

        for (int guard = 0; guard < 200 && ntap < want; guard++) {
            polyfixvecl y1, z1, z1tmp;
            polyfixveck y2, z2, z2tmp;
            polyvecl z1rnd, hb_z1, lb_z1, cs1;
            polyveck z2rnd, h, htmp, highbits, Ay, cs2;
            poly c, chat, z1rnd0, lsb;
            uint64_t reject1, reject2;

            counter = polyfixveclk_sample_hyperball(&y1, &y2, &b, seedbuf,
                                                    counter);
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
            for (unsigned i = 1; i < L; ++i) {
                poly_pointwise_montgomery(&cs1.vec[i], &chat,
                                          &s1.vec[i - 1]);
                poly_invntt_tomont(&cs1.vec[i]);
            }
            polyveck_poly_pointwise_montgomery(&cs2, &s2, &chat);
            polyveck_invntt_tomont(&cs2);
            polyvecl_cneg(&cs1, b & 1);
            polyveck_cneg(&cs2, b & 1);
            polyfixvecl_add(&z1, &y1, &cs1);
            polyfixveck_add(&z2, &y2, &cs2);
            reject1 = ((uint64_t)B1SQ * LN * LN -
                       polyfixveclk_sqnorm2(&z1, &z2)) >>
                      63;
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
            if (reject1 | reject2)
                continue;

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

            for (unsigned i = 0; i < K; i++)
                memcpy(tap_h[ntap] + i * N, h.vec[i].coeffs,
                       N * sizeof(int32_t));
            for (unsigned i = 0; i < L; i++) {
                memcpy(tap_hb[ntap] + i * N, hb_z1.vec[i].coeffs,
                       N * sizeof(int32_t));
                memcpy(tap_z1rnd[ntap] + i * N, z1rnd.vec[i].coeffs,
                       N * sizeof(int32_t));
            }
            ntap++;
            break; /* one accepted attempt per message */
        }
    }
    fprintf(stderr, "[gen] tapped %d real accepted attempts\n", ntap);
}

/* ----------------------------------------------------- input generators
 * --- */

/* h symbol s in [0, M_H) maps back to a coefficient:
 *   s <= H_CUT      -> h = s
 *   s >  H_CUT      -> h = s + OFFSET_H
 * (the inverse of encode_h's "map the upper likely part next to the
 * lower"). */
static int32_t h_from_symbol(int s)
{
    return (s <= KAT_H_CUT) ? (int32_t)s : (int32_t)(s + KAT_OFFSET_H);
}

/* Fill 1024 h coefficients. `cls` selects a distribution; several of them
 * are deliberately nothing like real data, because the point is to sweep
 * the ENCODED SIZE across the accept window and out both ends. Real h is
 * heavily concentrated on symbol 0/32 and lands near BASE_ENC_H; drawing
 * symbols uniformly instead produces a much larger encoding and walks the
 * size past BASE+255 and into the "fewer than 4 bytes of headroom" bail.
 */
static void fill_h(int32_t *h, int cls, int idx)
{
    const int n = N * K;
    switch (cls) {
        case 0: /* real */
            memcpy(h, tap_h[idx % (ntap ? ntap : 1)], n * sizeof(int32_t));
            break;
        case 1: /* all one symbol: minimum-entropy, minimum size */
            for (int i = 0; i < n; i++)
                h[i] = h_from_symbol(idx % KAT_M_H);
            break;
        case 2: /* uniform over all symbols: maximum entropy, oversized */
            for (int i = 0; i < n; i++)
                h[i] = h_from_symbol(rndbelow(KAT_M_H));
            break;
        case 3: { /* tunable mixture: sweeps the size continuously through
                     the whole accept window and past both ends */
            uint32_t p = rndbelow(1025);
            for (int i = 0; i < n; i++)
                h[i] = (rndbelow(1024) < p)
                           ? h_from_symbol(rndbelow(KAT_M_H))
                           : h_from_symbol(rndbelow(2) ? 0 : 32);
            break;
        }
        case 4: { /* real, with ONE forbidden value planted -> encode_h
                     returns 0. Position matters: the reference walks the
                     array BACKWARDS, so a bail at index 0 costs a full
                     pass and one at n-1 bails immediately. Both are
                     exercised. */
            memcpy(h, tap_h[idx % (ntap ? ntap : 1)], n * sizeof(int32_t));
            int pos = (idx % 3 == 0) ? 0 : (idx % 3 == 1) ? n / 2 : n - 1;
            /* anything in (H_CUT, H_CUT+OFFSET_H] is rejected */
            int32_t bad[6] = {KAT_H_CUT + 1,
                              KAT_H_CUT + 2,
                              (KAT_H_CUT + KAT_OFFSET_H) / 2,
                              KAT_H_CUT + KAT_OFFSET_H - 1,
                              KAT_H_CUT + KAT_OFFSET_H,
                              KAT_H_CUT + 3};
            h[pos] = bad[idx % 6];
            break;
        }
        case 5: /* the two edges of the forbidden band, which must be
                   ACCEPTED: H_CUT itself and H_CUT+OFFSET_H+1 */
            for (int i = 0; i < n; i++) {
                int r = rndbelow(4);
                h[i] = (r == 0)   ? KAT_H_CUT
                       : (r == 1) ? (KAT_H_CUT + KAT_OFFSET_H + 1)
                       : (r == 2) ? 0
                                  : h_from_symbol(KAT_M_H - 1);
            }
            break;
        default: /* mostly-rare symbols: the largest encodings, deep into
                    the headroom bail */
            for (int i = 0; i < n; i++)
                h[i] = h_from_symbol(10 + (int)rndbelow(14));
            break;
    }
}

/* ---- boundary search --------------------------------------------------
 */
/* Random inputs hit an exact threshold only by luck: at 4096 items the
 * encoder never once produced size == BASE+255, and the PACK_WINDOW_254
 * mutant (BASE+254 instead of BASE+255) survived the whole mutation suite
 * as a result. Luck is not coverage. So SEARCH for inputs whose encoded
 * size is exactly the value wanted.
 *
 * The knob is monotone enough to bisect: take a fixed pseudo-random
 * position order, give the first k positions a uniformly random symbol and
 * the rest the cheapest symbol. size(k) rises from the entropy floor to
 * well past the top of the window as k goes 0 -> n. Bisect on k, then scan
 * a few neighbours, because size(k) is only *nearly* monotone. Returns the
 * size achieved, which the caller reports -- an approximate hit is honest,
 * a silent miss is not. */
#define SEARCH_MAXN (KAT_N * KAT_L)
static int srch_order[SEARCH_MAXN];
static int srch_ready = 0;

static void srch_init(void)
{
    if (srch_ready)
        return;
    for (int i = 0; i < SEARCH_MAXN; i++)
        srch_order[i] = i;
    for (int i = SEARCH_MAXN - 1; i > 0; i--) { /* Fisher-Yates */
        int j = (int)rndbelow((uint32_t)i + 1);
        int t = srch_order[i];
        srch_order[i] = srch_order[j];
        srch_order[j] = t;
    }
    srch_ready = 1;
}

/* `kind` 0 = h (n = 1024, cheap symbol 0), 1 = hb_z1 (n = 1792, cheap
 * symbol is the most probable one, index 9 -> coefficient 0).
 *
 * `mode` 0 fills the chosen positions with a UNIFORM symbol, mode 1 with
 * one of the RAREST symbols (frequency 1/1024, i.e. 10 bits each). Mode 0
 * alone tops out around size 953 for h, which is below the 1024-byte
 * scratch buffer, so it can never reach the bail edge -- and that is
 * precisely why RANS_HEADROOM_LE survived the mutation suite until mode 1
 * existed. Measured with a standalone sweep: with rare symbols, size_h ==
 * 1024 occurs readily. */
static void srch_build(int32_t *v, int kind, int k, uint64_t seed,
                       int mode)
{
    /* h: symbols 10..23 have frequency 1. hb_z1: 0..3 and 15..18 do. */
    static const int rare_h[14] = {10, 11, 12, 13, 14, 15, 16,
                                   17, 18, 19, 20, 21, 22, 23};
    static const int rare_b[8] = {0, 1, 2, 3, 15, 16, 17, 18};
    uint64_t sv[2];
    sv[0] = rs[0];
    sv[1] = rs[1];
    rs[0] = seed | 1;
    rs[1] = seed * 6364136223846793005ULL + 1;
    int n = kind ? (KAT_N * KAT_L) : (KAT_N * KAT_K);
    for (int i = 0; i < n; i++)
        v[i] = kind ? 0 : h_from_symbol(0);
    for (int i = 0; i < k; i++) {
        int pos = srch_order[i] % n;
        if (kind)
            v[pos] =
                mode ? (rare_b[rndbelow(8)] - KAT_OFFSET_HB_Z1)
                     : ((int32_t)rndbelow(KAT_M_HB_Z1) - KAT_OFFSET_HB_Z1);
        else
            v[pos] = mode ? h_from_symbol(rare_h[rndbelow(14)])
                          : h_from_symbol((int)rndbelow(KAT_M_H));
    }
    rs[0] = sv[0];
    rs[1] = sv[1];
}

static uint32_t srch_size(const int32_t *v, int kind)
{
    return kind ? encode_hb_z1_size_ref(v) : encode_h_size_ref(v);
}

static uint32_t srch_for(int32_t *v, int kind, uint32_t want,
                         uint64_t seed)
{
    int n = kind ? (KAT_N * KAT_L) : (KAT_N * KAT_K);
    uint32_t best = 0;
    int bestk = 0, bestmode = 0;
    long bestd = -1;

    srch_init();
    /* Both fill modes are tried, because neither covers the whole size
     * range: uniform symbols cannot reach the top (the scratch-buffer
     * bail), rare symbols overshoot the bottom (the window). */
    for (int mode = 0; mode < 2; mode++) {
        int lo = 0, hi = n;
        /* size 0 means "bailed", which for the search orders above every
         * real size, so map it to a sentinel. */
        for (int it = 0; it < 24 && lo < hi; it++) {
            int mid = (lo + hi) / 2;
            srch_build(v, kind, mid, seed, mode);
            uint32_t sz = srch_size(v, kind);
            uint32_t eff = sz ? sz : 0xffffffu;
            if (eff < want)
                lo = mid + 1;
            else
                hi = mid;
        }
        for (int k = (lo > 32 ? lo - 32 : 0); k <= lo + 32 && k <= n;
             k++) {
            srch_build(v, kind, k, seed, mode);
            uint32_t sz = srch_size(v, kind);
            if (!sz)
                continue;
            long d = (long)sz - (long)want;
            if (d < 0)
                d = -d;
            if (bestd < 0 || d < bestd) {
                bestd = d;
                bestk = k;
                bestmode = mode;
                best = sz;
            }
            if (d == 0)
                break;
        }
        if (bestd == 0)
            break;
    }
    srch_build(v, kind, bestk, seed, bestmode);
    return best;
}

static void fill_hb(int32_t *hb, int cls, int idx)
{
    const int n = N * L;
    switch (cls) {
        case 0:
            memcpy(hb, tap_hb[idx % (ntap ? ntap : 1)],
                   n * sizeof(int32_t));
            break;
        case 1:
            for (int i = 0; i < n; i++)
                hb[i] = (int32_t)(idx % KAT_M_HB_Z1) - KAT_OFFSET_HB_Z1;
            break;
        case 2:
            for (int i = 0; i < n; i++)
                hb[i] = (int32_t)rndbelow(KAT_M_HB_Z1) - KAT_OFFSET_HB_Z1;
            break;
        case 3: {
            uint32_t p = rndbelow(1025);
            for (int i = 0; i < n; i++)
                hb[i] =
                    (rndbelow(1024) < p)
                        ? (int32_t)rndbelow(KAT_M_HB_Z1) - KAT_OFFSET_HB_Z1
                        : 0;
            break;
        }
        case 4: { /* out of the 19-symbol alphabet -> encode_hb_z1 returns
                     0. This one is REACHABLE in the real signer: hb_z1 =
                     (z1rnd+128)>>8 and a long response leaves the window.
                     Both the tmp<0 and the M_HB_Z1<=tmp branches, at three
                     positions. */
            memcpy(hb, tap_hb[idx % (ntap ? ntap : 1)],
                   n * sizeof(int32_t));
            int pos = (idx % 3 == 0) ? 0 : (idx % 3 == 1) ? n / 2 : n - 1;
            int32_t bad[6] = {-KAT_OFFSET_HB_Z1 - 1,
                              KAT_M_HB_Z1 - KAT_OFFSET_HB_Z1,
                              -1000,
                              1000,
                              -KAT_OFFSET_HB_Z1 - 2,
                              KAT_M_HB_Z1 - KAT_OFFSET_HB_Z1 + 1};
            hb[pos] = bad[idx % 6];
            break;
        }
        case 5: /* both extremes of the valid alphabet only */
            for (int i = 0; i < n; i++)
                hb[i] = rndbelow(2) ? -KAT_OFFSET_HB_Z1
                                    : (KAT_M_HB_Z1 - 1 - KAT_OFFSET_HB_Z1);
            break;
        default:
            for (int i = 0; i < n; i++)
                hb[i] =
                    (int32_t)rndbelow(5) - 2 +
                    (rndbelow(16) == 0 ? (int32_t)rndbelow(19) - 9 : 0);
            break;
    }
}

/* ------------------------------------------------------------- sections
 * --- */

static void sect_encode(int nitems)
{
    static int32_t h[N * K], hb[N * L];
    kat_hdr hdr = {KAT_SECT_ENCODE, (uint32_t)nitems};
    emit(&hdr, sizeof hdr);

    uint32_t histmin_h = 0xffffffff, histmax_h = 0, zero_h = 0;
    uint32_t histmin_b = 0xffffffff, histmax_b = 0, zero_b = 0;
    uint32_t inwin_h = 0, inwin_b = 0, rej = 0, acc = 0;
    /* The four thresholds pack_sig tests, hit EXACTLY. An off-by-one in
     * the size or in the comparison shows up here and nowhere else; a size
     * that is merely "in the right ballpark" would pass everything else.
     * Also count the total-size test (SEEDBYTES + L*N + 2 + sizes >
     * HAETAE_CRYPTO_BYTES), which is a separate gate that a correct pair
     * of sizes can still trip. */
    uint32_t exact[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t bail_edge[2] = {0, 0};
    uint32_t total_gate = 0;

    /* A dedicated boundary stratum FIRST, so the exact thresholds are
     * covered even in a small run. Everything after it is distributional.
     */
    /* The last two targets are the SCRATCH-BUFFER bail, not the window.
     * encode_h's `if (ptr < encoding + 4) return 0` is `size - pos < 4`,
     * and the only input that distinguishes `< 4` from `<= 4` is one where
     * the encoding finishes with pos == size - 4 exactly -- that is, one
     * whose returned size is exactly N*K = 1024 (or N*L = 1792 for hb_z1).
     * Nothing else in the KAT drives that, so it is targeted explicitly;
     * without it the off-by-one survives the mutation suite. */
    const uint32_t wants_h[8] = {
        KAT_BASE_ENC_H - 1,   KAT_BASE_ENC_H,       KAT_BASE_ENC_H + 254,
        KAT_BASE_ENC_H + 255, KAT_BASE_ENC_H + 256, KAT_BASE_ENC_H + 257,
        KAT_N * KAT_K,        KAT_N * KAT_K - 1};
    const uint32_t wants_b[8] = {KAT_BASE_ENC_HB_Z1 - 1,
                                 KAT_BASE_ENC_HB_Z1,
                                 KAT_BASE_ENC_HB_Z1 + 254,
                                 KAT_BASE_ENC_HB_Z1 + 255,
                                 KAT_BASE_ENC_HB_Z1 + 256,
                                 KAT_BASE_ENC_HB_Z1 + 257,
                                 KAT_N * KAT_L,
                                 KAT_N * KAT_L - 1};
    int nbnd = nitems / 8;
    if (nbnd > 2048)
        nbnd = 2048;
    if (nbnd < 128 && nitems >= 128)
        nbnd = 128;

    for (int i = 0; i < nitems; i++) {
        int cls_h = i % 7, cls_b = (i / 7) % 7;
        if (i < nbnd) {
            /* Both arrays are searched, independently, so the two size
             * tests and the combined total-size test are all driven at
             * their boundaries at the same time. */
            srch_for(h, 0, wants_h[(i / 8) % 8],
                     0x9e3779b97f4a7c15ULL * (i + 1));
            srch_for(hb, 1, wants_b[i % 8],
                     0xbf58476d1ce4e5b9ULL * (i + 3));
        } else {
            fill_h(h, cls_h, i);
            fill_hb(hb, cls_b, i);
        }

        kat_encode_item it;
        it.size_h = encode_h_size_ref(h);
        it.size_hb = encode_hb_z1_size_ref(hb);
        it.reject = (uint8_t)pack_sig_reject_ref(hb, h);
        it.pad[0] = it.pad[1] = it.pad[2] = 0;

        if (it.size_h) {
            if (it.size_h < histmin_h)
                histmin_h = it.size_h;
            if (it.size_h > histmax_h)
                histmax_h = it.size_h;
            if (it.size_h >= KAT_BASE_ENC_H &&
                it.size_h <= KAT_BASE_ENC_H + 255)
                inwin_h++;
        } else
            zero_h++;
        if (it.size_hb) {
            if (it.size_hb < histmin_b)
                histmin_b = it.size_hb;
            if (it.size_hb > histmax_b)
                histmax_b = it.size_hb;
            if (it.size_hb >= KAT_BASE_ENC_HB_Z1 &&
                it.size_hb <= KAT_BASE_ENC_HB_Z1 + 255)
                inwin_b++;
        } else
            zero_b++;
        if (it.reject)
            rej++;
        else
            acc++;
        if (it.size_h == KAT_BASE_ENC_H)
            exact[0]++;
        if (it.size_h == KAT_BASE_ENC_H - 1)
            exact[1]++;
        if (it.size_h == KAT_BASE_ENC_H + 255)
            exact[2]++;
        if (it.size_h == KAT_BASE_ENC_H + 256)
            exact[3]++;
        if (it.size_hb == KAT_BASE_ENC_HB_Z1)
            exact[4]++;
        if (it.size_hb == KAT_BASE_ENC_HB_Z1 - 1)
            exact[5]++;
        if (it.size_hb == KAT_BASE_ENC_HB_Z1 + 255)
            exact[6]++;
        if (it.size_hb == KAT_BASE_ENC_HB_Z1 + 256)
            exact[7]++;
        if (it.size_h == (uint32_t)(KAT_N * KAT_K))
            bail_edge[0]++;
        if (it.size_hb == (uint32_t)(KAT_N * KAT_L))
            bail_edge[1]++;
        if (it.size_h && it.size_hb &&
            32u + 7u * 256u + 2u + it.size_h + it.size_hb >
                (uint32_t)KAT_CRYPTO_BYTES)
            total_gate++;

        emit(h, sizeof h);
        emit(hb, sizeof hb);
        emit(&it, sizeof it);
    }
    fprintf(
        stderr,
        "[gen] encode: n=%d  size_h in [%u,%u] (%u in window, %u bail)  "
        "size_hb in [%u,%u] (%u in window, %u bail)  pack_sig accept=%u "
        "reject=%u\n",
        nitems, histmin_h, histmax_h, inwin_h, zero_h, histmin_b,
        histmax_b, inwin_b, zero_b, acc, rej);
    fprintf(
        stderr,
        "[gen] encode boundary hits: size_h ==BASE %u, ==BASE-1 %u, "
        "==BASE+255 %u, ==BASE+256 %u | size_hb ==BASE %u, ==BASE-1 %u, "
        "==BASE+255 %u, ==BASE+256 %u | total-size gate %u\n",
        exact[0], exact[1], exact[2], exact[3], exact[4], exact[5],
        exact[6], exact[7], total_gate);
    fprintf(
        stderr,
        "[gen] scratch-buffer bail edge (size == the buffer length, the "
        "only input separating `< 4` from `<= 4`): size_h == %d hit %u, "
        "size_hb == %d hit %u\n",
        KAT_N * KAT_K, bail_edge[0], KAT_N * KAT_L, bail_edge[1]);
    /* Two of the eight thresholds are UNREACHABLE, and that is a property
     * of the symbol tables, not a gap in these input classes. The most
     * probable symbol of esyms_h has frequency 122/1024, so no input can
     * encode 1024 symbols in fewer than 1024*log2(1024/122)/8 = 393 bytes
     * -- comfortably above BASE_ENC_H = 358. So `size_h < BASE_ENC_H` is
     * dead code in the REFERENCE too, and the class-1 minimum measured
     * above (396) is within three bytes of that floor, i.e. the sweep
     * really is at the wall. (encode_hb_z1's floor is
     * 1792*log2(1024/245)/8 = 462 < BASE_ENC_HB_Z1 = 501, so its lower
     * threshold IS reachable and IS hit -- see exact[4] and exact[5]
     * above.)
     *
     * This is flagged rather than silently tolerated: if the tables ever
     * change, "unreachable" could quietly become "reachable and untested".
     */
    static const char *tname[8] = {
        "size_h  == BASE",     "size_h  == BASE-1",  "size_h  == BASE+255",
        "size_h  == BASE+256", "size_hb == BASE",    "size_hb == BASE-1",
        "size_hb == BASE+255", "size_hb == BASE+256"};
    for (int t = 0; t < 8; t++) {
        if (exact[t])
            continue;
        if (t == 0 || t == 1)
            fprintf(
                stderr,
                "[gen] note: %s unreachable for ANY input (encode_h floor "
                "is 393 bytes > BASE_ENC_H = %d), so the reference cannot "
                "take that branch either\n",
                tname[t], KAT_BASE_ENC_H);
        else
            fprintf(stderr,
                    "[gen] WARNING %s was never hit exactly -- the input "
                    "classes are not sweeping the size far enough\n",
                    tname[t]);
    }
}

/* sqnorm2 + reject1/reject2, driven at the real decision boundary.
 *
 * Random polynomials would put the norm astronomically far from B0SQ*LN*LN
 * and test nothing but the adder. So most items here are SCALED to land
 * within a few ULP of the threshold: pick a target norm near the bound,
 * then adjust one coefficient until the sum matches. That makes the >> 63
 * borrow test the thing under test, which is the point. */
static void sect_norm(int nitems)
{
    static polyfixvecl a;
    static polyfixveck b;
    kat_hdr hdr = {KAT_SECT_NORM, (uint32_t)nitems};
    emit(&hdr, sizeof hdr);

    const uint64_t BND0 = (uint64_t)B0SQ * LN * LN;
    const uint64_t BND1 = (uint64_t)B1SQ * LN * LN;
    uint32_t r1 = 0, r2 = 0, atbnd = 0;

    for (int i = 0; i < nitems; i++) {
        /* reject1 flips at sqnorm2 == BND1, reject2 at BND0. Both are
         * exact 64-bit borrow tests, so the values that matter are the
         * bounds themselves and their immediate neighbours -- and, because
         * an error in B0SQ/B1SQ shifts a bound by a MULTIPLE of LN*LN =
         * 67108864, a ring of offsets at that scale too. */
        static const int64_t nudge[8] = {0, -1,        1,        -2,
                                         2, -67108864, 67108864, 33554432};
        int cls = i % 8;
        uint64_t target;
        if (cls < 4)
            target = (uint64_t)((int64_t)BND1 + nudge[i % 8]);
        else if (cls < 7)
            target = (uint64_t)((int64_t)BND0 + nudge[i % 8]);
        else
            target = BND1 / 4 + (rnd64() % (BND1 + BND1 / 2));
        atbnd += (cls < 7);

        /* Build a coefficient vector whose sqnorm2 is EXACTLY `target`.
         *
         * The first version of this filled 2815 random coefficients and
         * then "closed the gap" with floor(sqrt(gap)) in the last one.
         * That leaves the actual norm up to 2*sqrt(gap) ~= 3.4e8 BELOW the
         * target, and always below, never above -- so items aimed at a
         * bound landed in a wide one-sided smear around it, and
         * B1SQ_OFF_ONE (which moves the bound by LN*LN = 6.7e7) survived
         * the mutation test because no item ever landed in the band it
         * changes. Aiming at a bound is worthless unless you actually hit
         * it.
         *
         * So: fill most coefficients with values small enough to leave
         * room, then close the gap EXACTLY with a greedy sqrt cascade.
         * Each step takes v = floor(sqrt(rem)) and leaves rem - v*v <
         * 2*sqrt(rem) + 1, so the remainder collapses (3e16 -> 3.6e8
         * -> 3.8e4 -> 390 -> ...) and terminates in about a dozen
         * coefficients, exactly. */
        int32_t *p1 = a.vec[0].coeffs, *p2 = b.vec[0].coeffs;
        const int n1 = L * N, n2 = K * N;
        const int nres = 24; /* coefficients reserved for the cascade */
        uint64_t acc = 0;

        for (int j = 0; j < n1 + n2 - nres; j++) {
            /* keep the bulk sum comfortably under target so the cascade
             * has room to work */
            int32_t v = (int32_t)(rnd32() % 2097152) - 1048576;
            uint64_t sq2 = (uint64_t)((int64_t)v * v);
            if (acc + sq2 > target / 2) {
                v = 0;
                sq2 = 0;
            }
            acc += sq2;
            if (j < n1)
                p1[j] = v;
            else
                p2[j - n1] = v;
        }
        for (int j = n1 + n2 - nres; j < n1 + n2; j++) {
            if (j < n1)
                p1[j] = 0;
            else
                p2[j - n1] = 0;
        }

        uint64_t rem = target - acc;
        for (int r = 0; r < nres && rem; r++) {
            int64_t v = (int64_t)sqrt((double)rem);
            if (v > 2147483647LL)
                v = 2147483647LL;
            while (v > 0 && (uint64_t)v * (uint64_t)v > rem)
                v--;
            while ((uint64_t)(v + 1) * (uint64_t)(v + 1) <= rem &&
                   v + 1 <= 2147483647LL)
                v++;
            rem -= (uint64_t)v * (uint64_t)v;
            int idx = n1 + n2 - nres + r;
            int32_t sv = (int32_t)((rnd32() & 1) ? v : -v);
            if (idx < n1)
                p1[idx] = sv;
            else
                p2[idx - n1] = sv;
        }
        if (rem) {
            fprintf(stderr,
                    "[gen] FATAL sqrt cascade left %llu; widen nres\n",
                    (unsigned long long)rem);
            exit(3);
        }

        uint64_t sq = polyfixveclk_sqnorm2(&a, &b);
        uint8_t bb = (uint8_t)(rnd32() & 3);
        kat_norm_item it;
        it.sq = sq;
        it.b = bb;
        it.reject1 =
            (uint8_t)((((uint64_t)B1SQ * LN * LN - sq) >> 63) & 1);
        it.reject2 =
            (uint8_t)(((((sq - (uint64_t)B0SQ * LN * LN) >> 63) & 1) &
                       ((bb & 0x2) >> 1)));
        it.pad = 0;
        r1 += it.reject1;
        r2 += it.reject2;

        emit(a.vec[0].coeffs, (size_t)n1 * sizeof(int32_t));
        emit(b.vec[0].coeffs, (size_t)n2 * sizeof(int32_t));
        emit(&it, sizeof it);
    }
    fprintf(
        stderr,
        "[gen] norm: n=%d  reject1=%u reject2=%u  (%u items placed "
        "EXACTLY "
        "on a bound or a nudge of it: 0, +-1, +-2, +-LN*LN, +LN*LN/2)\n",
        nitems, r1, r2, atbnd);
}

/* highbits / lowbits / compose, per coefficient. Blocked into polynomials
 * so the reference's poly_* entry points are what produces the expected
 * values. */
static void sect_decomp(int nblocks)
{
    static poly in, hi, lo, re;
    kat_hdr hdr = {KAT_SECT_DECOMP, (uint32_t)nblocks};
    emit(&hdr, sizeof hdr);

    /* Values that matter: exact multiples of 256, +-1 around them, both
     * signs, the int32 extremes (where +128 overflows), and the real z1rnd
     * distribution. The lowbits centring branch flips at lb == 128. */
    static const int32_t edge[] = {
        0,          1,           -1,    127,        128,
        129,        -127,        -128,  -129,       255,
        256,        257,         -255,  -256,       -257,
        511,        512,         -511,  -512,       2303,
        2304,       -2303,       -2304, 2147483647, -2147483647 - 1,
        2147483520, -2147483520, 65535, 65536,      -65536};
    const int nedge = (int)(sizeof edge / sizeof edge[0]);

    for (int blk = 0; blk < nblocks; blk++) {
        int cls = blk % 4;
        for (int i = 0; i < N; i++) {
            if (cls == 0)
                in.coeffs[i] = edge[(blk * N + i) % nedge];
            else if (cls == 1)
                in.coeffs[i] = (int32_t)rnd32();
            else if (cls == 2)
                in.coeffs[i] = (int32_t)(rnd32() % 8192) - 4096;
            else
                in.coeffs[i] = tap_z1rnd[blk % (ntap ? ntap : 1)][i];
        }
        poly_highbits(&hi, &in);
        poly_lowbits(&lo, &in);
        poly_compose(&re, &hi, &lo);
        emit(in.coeffs, N * sizeof(int32_t));
        emit(hi.coeffs, N * sizeof(int32_t));
        emit(lo.coeffs, N * sizeof(int32_t));
        emit(re.coeffs, N * sizeof(int32_t));
    }
    fprintf(stderr, "[gen] decomp: %d blocks = %d coefficients\n", nblocks,
            nblocks * N);
}

int main(int argc, char **argv)
{
    int nenc = (argc > 1) ? atoi(argv[1]) : 65536;
    int nnorm = (argc > 2) ? atoi(argv[2]) : 65536;
    int ndec = (argc > 3) ? atoi(argv[3]) : 4096;
    const char *keyf = (argc > 4) ? argv[4] : "hpa.key";

    /* Pin the constants the device header hardcodes. If params.h ever
     * moves, the KAT must fail loudly rather than validate the GPU against
     * a stale expectation. */
    if ((uint64_t)B0SQ != KAT_B0SQ || (uint64_t)B1SQ != KAT_B1SQ ||
        N != 256 || K != 4 || L != 7 || LN != 8192 || D != 0 ||
        BASE_ENC_H != KAT_BASE_ENC_H ||
        BASE_ENC_HB_Z1 != KAT_BASE_ENC_HB_Z1 ||
        HAETAE_CRYPTO_BYTES != KAT_CRYPTO_BYTES) {
        fprintf(stderr,
                "kat_rejpack_gen: params.h disagrees with "
                "kat_rejpack_format.h "
                "(B0SQ=%llu B1SQ=%llu BASE_ENC_H=%d BASE_ENC_HB_Z1=%d "
                "CRYPTO_BYTES=%d)\n",
                (unsigned long long)B0SQ, (unsigned long long)B1SQ,
                BASE_ENC_H, BASE_ENC_HB_Z1, HAETAE_CRYPTO_BYTES);
        return 3;
    }

    tap_real(keyf, TAP_MAX);
    if (ntap == 0) {
        fprintf(stderr, "kat_rejpack_gen: no real attempts tapped\n");
        return 3;
    }

    sect_encode(nenc);
    sect_norm(nnorm);
    sect_decomp(ndec);

    kat_hdr eof = {KAT_SECT_EOF, 0};
    emit(&eof, sizeof eof);
    fflush(stdout);
    return 0;
}
