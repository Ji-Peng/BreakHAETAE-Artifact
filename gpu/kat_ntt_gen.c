/* kat_ntt_gen.c -- KAT generator for the HAETAE-260 NTT layer.
 *
 * Streams {class, inputs, reference outputs} triples to stdout.  The
 * reference outputs come from the ACTUAL reference routines (ntt_avx /
 * invntt_avx / nttunpack_avx / pointwise_avx / pointwise_acc_avx in
 * third_party/haetae-ref/HAETAE5/avx2), never from a re-derivation of what
 * they are believed to compute -- that is the whole point.  The reference tree
 * is not modified; this file only links against it.
 *
 * PROVENANCE.  That tree is fetched by scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c, where it is
 * crypto_sign/HAETAE5/avx2 (the fetch flattens crypto_sign/ away).  The
 * parameter set comes from that directory's config.h, which hard-sets
 * HAETAE_MODE 5; nothing passes -DHAETAE_MODE.
 *
 * Streaming to stdout (the checker reads stdin) keeps total KAT size
 * unbounded while touching zero disk, which matters because we run 2^18
 * items per op.
 *
 * Subcommands
 *   consts                              624 int32 of qdata, for header
 * checking gen <op> <nitems> <seed> [keyfile]  KAT stream on stdout ranges
 * <keyfile> <nattempts>        measured dynamic range at each interface
 *
 * ops: ntt invntt nttunpack pointwise pointwise_acc
 *
 * Coefficient classes (see kat_class_name): every batch cycles through all
 * of them, so tails/extremes are present at a fixed rate rather than by
 * luck.
 */
#define _GNU_SOURCE
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "consts.h"
#include "decompose.h"
#include "kat_ntt_format.h"
#include "ntt.h"
#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyfix.h"
#include "polymat.h"
#include "polyvec.h"
#include "sign.h"
#include "symmetric.h"

#if HAETAE_MODE != 5
#    error "this KAT is HAETAE-260 only (build with -DHAETAE_MODE=5)"
#endif

/* ---------------------------------------------------------- deterministic
 * rng xorshift64*: reproducible, and every bit pattern it produced is written
 * into the stream anyway, so the checker never has to reproduce the rng.
 */
static uint64_t rng_s;
static void rng_seed(uint64_t s)
{
    rng_s = s ? s : 0x9E3779B97F4A7C15ull;
}
static uint64_t rng_next(void)
{
    uint64_t x = rng_s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_s = x;
    return x * 0x2545F4914F6CDD1Dull;
}
static uint32_t rng32(void)
{
    return (uint32_t)(rng_next() >> 32);
}
static int32_t rng_range(int32_t lo, int32_t hi) /* inclusive */
{
    uint64_t span = (uint64_t)((int64_t)hi - (int64_t)lo) + 1;
    return (int32_t)((int64_t)lo + (int64_t)(rng_next() % span));
}

/* the extreme values that matter for this component: the int32 wrap
 * boundary (vpaddd/vpsubd), the sign boundary of the montgomery reduction,
 * the q-related points, and the 8Q growth bound quoted in poly.c */
static const int32_t extreme_tab[] = {0,
                                      1,
                                      -1,
                                      2,
                                      -2,
                                      Q - 1,
                                      Q,
                                      Q + 1,
                                      -(Q - 1),
                                      -Q,
                                      -(Q + 1),
                                      2 * Q,
                                      -2 * Q,
                                      4 * Q,
                                      -4 * Q,
                                      8 * Q,
                                      -8 * Q,
                                      8 * Q + 1,
                                      -8 * Q - 1,
                                      32768,
                                      -32768,
                                      65536,
                                      -65536,
                                      (int32_t)0x40000000,
                                      (int32_t)0xC0000000,
                                      2147483647,
                                      (int32_t)-2147483647 - 1,
                                      2147483646,
                                      (int32_t)-2147483647,
                                      1431655765,
                                      (int32_t)-1431655766};
#define NEXTREME ((int)(sizeof(extreme_tab) / sizeof(extreme_tab[0])))

static void fill_class(int32_t *p, int n, uint32_t klass)
{
    int i;
    switch (klass) {
        case KC_ZERO:
            memset(p, 0, (size_t)n * sizeof(int32_t));
            break;
        case KC_CONSTEXT: {
            int32_t v = extreme_tab[rng32() % NEXTREME];
            for (i = 0; i < n; i++)
                p[i] = v;
            break;
        }
        case KC_UNIFQ:
            for (i = 0; i < n; i++)
                p[i] = (int32_t)(rng32() % Q);
            break;
        case KC_CENTQ:
            for (i = 0; i < n; i++)
                p[i] = rng_range(-(Q - 1), Q - 1);
            break;
        case KC_EIGHTQ:
            for (i = 0; i < n; i++)
                p[i] = rng_range(-8 * Q, 8 * Q);
            break;
        case KC_FULL32:
            for (i = 0; i < n; i++)
                p[i] = (int32_t)rng32();
            break;
        case KC_EXTREME:
            for (i = 0; i < n; i++)
                p[i] = extreme_tab[rng32() % NEXTREME];
            break;
        case KC_IMPULSE:
            memset(p, 0, (size_t)n * sizeof(int32_t));
            p[rng32() % (uint32_t)n] = extreme_tab[rng32() % NEXTREME];
            break;
        case KC_BINARY:
            for (i = 0; i < n; i++)
                p[i] = (int32_t)(rng32() & 1);
            break;
        default:
            for (i = 0; i < n; i++)
                p[i] = (int32_t)rng32();
            break;
    }
}

/* ------------------------------------------------------------- real
 * signer Replicates the per-attempt flow of
 * collector/src/collector.c up to the rejection test, so the
 * polynomials handed to the NTT layer carry the real signer
 * distribution.  Only the accept/reject bookkeeping is abbreviated
 * (pack_sig is not run); that changes which attempts are "accepted" but
 * not the distribution of the polynomials, because every attempt --
 * accepted or not -- feeds the transforms from a fresh hyperball draw.
 */
typedef struct {
    polyvecl A1[K]; /* key-constant, NTT domain */
    polyvecm s1;    /* key-constant, NTT domain */
    polyveck s2;    /* key-constant, NTT domain */
    /* per-attempt taps */
    int32_t *z1rnd; /* [nat][L][N]  input to polyvecl_ntt              */
    int32_t *z1ntt; /* [nat][L][N]  its output = pointwise_acc operand */
    int32_t *ay;    /* [nat][K][N]  input to polyveck_invntt_tomont    */
    int32_t *chat;  /* [nat][N]     input & output of poly_ntt on c    */
    int32_t *cpoly; /* [nat][N]     the challenge before poly_ntt      */
    int32_t *cs;    /* [nat][L-1+K][N] invntt inputs from the pointwise*/
    int nat;
} realtap;

/* measured ranges */
typedef struct {
    int32_t mn, mx;
    int seen;
} rng_t;
static void rng_upd(rng_t *r, const int32_t *p, int n)
{
    int i;
    for (i = 0; i < n; i++) {
        if (!r->seen) {
            r->mn = r->mx = p[i];
            r->seen = 1;
        } else {
            if (p[i] < r->mn)
                r->mn = p[i];
            if (p[i] > r->mx)
                r->mx = p[i];
        }
    }
}
static struct {
    rng_t ntt_in_z1, ntt_out_z1, ntt_in_c, ntt_out_c;
    rng_t mat_a, pw_s1, pw_s2, pw_out_cs;
    rng_t acc_out_ay, invntt_out_ay, invntt_out_cs;
    int64_t
        acc_absmax_hi; /* max |64-bit accumulator| seen in pointwise_acc */
    uint64_t attempts;
} G;

static void measure_acc(const polyvecl mat[K], const polyvecl *v)
{
    /* recompute the 64-bit accumulator of pointwise_acc_avx in plain C
     * purely to MEASURE its magnitude (the comment in poly.c bounds
     * coefficients by 8Q but says nothing about the sum of L products) */
    unsigned int i, j, c;
    for (i = 0; i < K; i++) {
        for (c = 0; c < N; c++) {
            int64_t s = 0;
            for (j = 0; j < L; j++)
                s += (int64_t)mat[i].vec[j].coeffs[c] *
                     (int64_t)v->vec[j].coeffs[c];
            if (s < 0 ? (-s > G.acc_absmax_hi) : (s > G.acc_absmax_hi))
                G.acc_absmax_hi = s < 0 ? -s : s;
        }
    }
}

static void real_init(realtap *rt, const char *keyfile, int nattempts,
                      int measure)
{
    uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES],
        sk[HAETAE_CRYPTO_SECRETKEYBYTES];
    uint8_t keyc[SEEDBYTES], rhoprime[SEEDBYTES];
    polyveck bc;
    FILE *kf;
    unsigned int i;
    int at = 0;
    uint64_t msgno = 0;

    memset(rt, 0, sizeof(*rt));
    kf = fopen(keyfile, "rb");
    if (!kf) {
        fprintf(stderr, "cannot read keyfile %s\n", keyfile);
        exit(1);
    }
    if (fread(pk, 1, sizeof pk, kf) != sizeof pk ||
        fread(sk, 1, sizeof sk, kf) != sizeof sk) {
        fprintf(stderr, "keyfile too short\n");
        exit(1);
    }
    fclose(kf);

    unpack_sk(rt->A1, &rt->s1, &rt->s2, keyc, sk);
    polyvecm_ntt(&rt->s1);
    polyveck_ntt(&rt->s2);
    unpack_pk(&bc, rhoprime, pk);
#if D == 1
    {
        polyveck ac;
        polyveck_expand(&ac, rhoprime);
        polyveck_double(&bc);
        polyveck_sub(&bc, &ac, &bc);
        polyveck_double(&bc);
        polyveck_ntt(&bc);
    }
#endif
    for (i = 0; i < K; ++i)
        rt->A1[i].vec[0] = bc.vec[i];

    rt->z1rnd =
        (int32_t *)malloc((size_t)nattempts * L * N * sizeof(int32_t));
    rt->z1ntt =
        (int32_t *)malloc((size_t)nattempts * L * N * sizeof(int32_t));
    rt->ay =
        (int32_t *)malloc((size_t)nattempts * K * N * sizeof(int32_t));
    rt->chat = (int32_t *)malloc((size_t)nattempts * N * sizeof(int32_t));
    rt->cpoly = (int32_t *)malloc((size_t)nattempts * N * sizeof(int32_t));
    rt->cs = (int32_t *)malloc((size_t)nattempts * (L - 1 + K) * N *
                               sizeof(int32_t));
    if (!rt->z1rnd || !rt->z1ntt || !rt->ay || !rt->chat || !rt->cpoly ||
        !rt->cs) {
        fprintf(stderr, "oom in real_init (nattempts=%d)\n", nattempts);
        exit(1);
    }

    for (i = 0; i < K; i++)
        rng_upd(&G.mat_a, rt->A1[i].vec[0].coeffs, L * N);
    for (i = 0; i < M; i++)
        rng_upd(&G.pw_s1, rt->s1.vec[i].coeffs, N);
    for (i = 0; i < K; i++)
        rng_upd(&G.pw_s2, rt->s2.vec[i].coeffs, N);

    while (at < nattempts) {
        uint8_t buf[POLYVECK_HIGHBITS_PACKEDBYTES + POLYC_PACKEDBYTES] = {
            0};
        uint8_t seedbuf[CRHBYTES] = {0}, mu[CRHBYTES] = {0},
                key[SEEDBYTES] = {0};
        uint8_t b = 0, msg[32];
        uint16_t counter = 0;
        xof256_state state;
        polyfixvecl y1, z1, z1tmp;
        polyfixveck y2, z2, z2tmp;
        polyvecl z1rnd, cs1;
        polyveck z2rnd, cs2, highbits, Ay;
        poly c, chat, z1rnd0, lsb;
        uint64_t reject1, reject2;
        polyvecl A1[K];
        polyvecm s1;
        polyveck s2;
        unsigned int j;

        memcpy(msg, &msgno, sizeof msgno);
        memset(msg + sizeof msgno, 0, sizeof msg - sizeof msgno);
        msgno++;
        memcpy(key, keyc, SEEDBYTES);
        xof256_absorbe_twice(&state, sk, HAETAE_CRYPTO_PUBLICKEYBYTES, msg,
                             sizeof msg);
        xof256_squeeze(mu, CRHBYTES, &state);
        xof256_absorbe_twice(&state, key, SEEDBYTES, mu, CRHBYTES);
        xof256_squeeze(seedbuf, CRHBYTES, &state);

        for (;;) {
            for (j = 0; j < K; j++)
                A1[j] = rt->A1[j];
            s1 = rt->s1;
            s2 = rt->s2;

            counter = polyfixveclk_sample_hyperball(&y1, &y2, &b, seedbuf,
                                                    counter);
            polyfixvecl_round(&z1rnd, &y1);
            polyfixveck_round(&z2rnd, &y2);
            z1rnd0 = z1rnd.vec[0];

            memcpy(rt->z1rnd + (size_t)at * L * N, z1rnd.vec[0].coeffs,
                   (size_t)L * N * sizeof(int32_t));
            rng_upd(&G.ntt_in_z1, z1rnd.vec[0].coeffs, L * N);

            polyvecl_ntt(&z1rnd);
            memcpy(rt->z1ntt + (size_t)at * L * N, z1rnd.vec[0].coeffs,
                   (size_t)L * N * sizeof(int32_t));
            rng_upd(&G.ntt_out_z1, z1rnd.vec[0].coeffs, L * N);
            if (measure)
                measure_acc(A1, &z1rnd);

            polymatkl_pointwise_montgomery(&Ay, A1, &z1rnd);
            memcpy(rt->ay + (size_t)at * K * N, Ay.vec[0].coeffs,
                   (size_t)K * N * sizeof(int32_t));
            rng_upd(&G.acc_out_ay, Ay.vec[0].coeffs, K * N);

            polyveck_invntt_tomont(&Ay);
            rng_upd(&G.invntt_out_ay, Ay.vec[0].coeffs, K * N);

            polyveck_double(&z2rnd);
            polyveck_add(&Ay, &Ay, &z2rnd);
            polyveck_poly_fromcrt(&Ay, &Ay, &z1rnd0);
            polyveck_freeze2q(&Ay);
            polyveck_highbits_hint(&highbits, &Ay);
            poly_lsb(&lsb, &z1rnd0);
            polyveck_pack_highbits(buf, &highbits);
            poly_pack_lsb(buf + POLYVECK_HIGHBITS_PACKEDBYTES, &lsb);
            poly_challenge(&c, buf, mu);

            memcpy(rt->cpoly + (size_t)at * N, c.coeffs,
                   (size_t)N * sizeof(int32_t));
            rng_upd(&G.ntt_in_c, c.coeffs, N);
            cs1.vec[0] = c;
            chat = c;
            poly_ntt(&chat);
            memcpy(rt->chat + (size_t)at * N, chat.coeffs,
                   (size_t)N * sizeof(int32_t));
            rng_upd(&G.ntt_out_c, chat.coeffs, N);

            for (j = 1; j < L; ++j)
                poly_pointwise_montgomery(&cs1.vec[j], &chat,
                                          &s1.vec[j - 1]);
            polyveck_poly_pointwise_montgomery(&cs2, &s2, &chat);
            for (j = 1; j < L; ++j)
                memcpy(rt->cs + ((size_t)at * (L - 1 + K) + (j - 1)) * N,
                       cs1.vec[j].coeffs, (size_t)N * sizeof(int32_t));
            for (j = 0; j < K; ++j)
                memcpy(
                    rt->cs + ((size_t)at * (L - 1 + K) + (L - 1) + j) * N,
                    cs2.vec[j].coeffs, (size_t)N * sizeof(int32_t));
            rng_upd(&G.pw_out_cs, rt->cs + (size_t)at * (L - 1 + K) * N,
                    (L - 1 + K) * N);

            for (j = 1; j < L; ++j)
                poly_invntt_tomont(&cs1.vec[j]);
            polyveck_invntt_tomont(&cs2);
            for (j = 1; j < L; ++j)
                rng_upd(&G.invntt_out_cs, cs1.vec[j].coeffs, N);
            for (j = 0; j < K; ++j)
                rng_upd(&G.invntt_out_cs, cs2.vec[j].coeffs, N);

            G.attempts++;
            at++;
            if (at >= nattempts)
                break;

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
            if (!(reject1 | reject2))
                break; /* accepted: move to the next message */
        }
    }
    rt->nat = at;
}

/* -------------------------------------------------------------------
 * output */
static void emit(const void *p, size_t n)
{
    fwrite(p, 1, n, stdout);
}

int main(int argc, char **argv)
{
    if (argc >= 2 && !strcmp(argv[1], "consts")) {
        emit(&qdata, 624 * sizeof(int32_t));
        return 0;
    }

    if (argc >= 2 && !strcmp(argv[1], "cpubench")) {
        /* single-thread throughput of the AVX2 reference, so the GPU
         * numbers have a denominator.  Same shapes as the KAT ops. */
        int reps = argc >= 3 ? atoi(argv[2]) : 200000;
        static polyvecl u, v;
        static poly a, b, c;
        static polyveck w;
        static polyvecl mat[K];
        clock_t t0;
        int i;
        double el;

        rng_seed(1);
        fill_class(a.coeffs, N, KC_CENTQ);
        fill_class(b.coeffs, N, KC_CENTQ);
        for (i = 0; i < L; i++) {
            fill_class(u.vec[i].coeffs, N, KC_CENTQ);
            fill_class(v.vec[i].coeffs, N, KC_CENTQ);
        }
        for (i = 0; i < K; i++)
            fill_class(mat[i].vec[0].coeffs, L * N, KC_CENTQ);

        t0 = clock();
        for (i = 0; i < reps; i++)
            ntt_avx(a.vec, qdata.vec);
        el = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("ntt_avx           %10.3g poly/s/core\n", reps / el);

        t0 = clock();
        for (i = 0; i < reps; i++)
            invntt_avx(a.vec, qdata.vec);
        el = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("invntt_avx        %10.3g poly/s/core\n", reps / el);

        t0 = clock();
        for (i = 0; i < reps; i++)
            pointwise_avx(c.vec, a.vec, b.vec, qdata.vec);
        el = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("pointwise_avx     %10.3g poly/s/core\n", reps / el);

        t0 = clock();
        for (i = 0; i < reps; i++)
            pointwise_acc_avx(c.vec, u.vec->vec, v.vec->vec, qdata.vec);
        el = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("pointwise_acc_avx %10.3g poly/s/core\n", reps / el);

        t0 = clock();
        for (i = 0; i < reps / 8; i++) {
            polyvecl_ntt(&u);
            polymatkl_pointwise_montgomery(&w, mat, &u);
            polyveck_invntt_tomont(&w);
        }
        el = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("ntt+matvec+invntt %10.3g  item/s/core\n", (reps / 8) / el);
        return 0;
    }

    if (argc >= 3 && !strcmp(argv[1], "ranges")) {
        const char *keyfile = argv[2];
        int nat = argc >= 4 ? atoi(argv[3]) : 512;
        realtap rt;
        memset(&G, 0, sizeof G);
        real_init(&rt, keyfile, nat, 1);
        printf("attempts                     : %" PRIu64 "\n", G.attempts);
        printf("poly_ntt   in  (z1rnd)       : [%d, %d]\n", G.ntt_in_z1.mn,
               G.ntt_in_z1.mx);
        printf("poly_ntt   out (z1rnd)       : [%d, %d]   (%.2f Q)\n",
               G.ntt_out_z1.mn, G.ntt_out_z1.mx,
               (double)(G.ntt_out_z1.mx > -G.ntt_out_z1.mn
                            ? G.ntt_out_z1.mx
                            : -G.ntt_out_z1.mn) /
                   Q);
        printf("poly_ntt   in  (c)           : [%d, %d]\n", G.ntt_in_c.mn,
               G.ntt_in_c.mx);
        printf(
            "poly_ntt   out (chat)        : [%d, %d]   (%.2f Q)\n",
            G.ntt_out_c.mn, G.ntt_out_c.mx,
            (double)(G.ntt_out_c.mx > -G.ntt_out_c.mn ? G.ntt_out_c.mx
                                                      : -G.ntt_out_c.mn) /
                Q);
        printf("matrix A1  (NTT domain)      : [%d, %d]\n", G.mat_a.mn,
               G.mat_a.mx);
        printf("s1hat                        : [%d, %d]\n", G.pw_s1.mn,
               G.pw_s1.mx);
        printf("s2hat                        : [%d, %d]\n", G.pw_s2.mn,
               G.pw_s2.mx);
        printf("pointwise  out (cs1,cs2)     : [%d, %d]\n", G.pw_out_cs.mn,
               G.pw_out_cs.mx);
        printf("pw_acc     out (Ay, NTT dom) : [%d, %d]\n",
               G.acc_out_ay.mn, G.acc_out_ay.mx);
        printf("invntt     out (Ay)          : [%d, %d]\n",
               G.invntt_out_ay.mn, G.invntt_out_ay.mx);
        printf("invntt     out (cs1,cs2)     : [%d, %d]\n",
               G.invntt_out_cs.mn, G.invntt_out_cs.mx);
        printf("pw_acc 64-bit |sum| max      : %" PRId64
               "  (2^%.2f, int64 headroom 2^%.2f)\n",
               G.acc_absmax_hi,
               G.acc_absmax_hi ? log2((double)G.acc_absmax_hi) : 0.0,
               63.0 - (G.acc_absmax_hi ? log2((double)G.acc_absmax_hi)
                                       : 0.0));
        printf("Q=%d  8Q=%d  int32 max=%d\n", Q, 8 * Q, 2147483647);
        return 0;
    }

    if (argc >= 5 && !strcmp(argv[1], "gen")) {
        const char *opname = argv[2];
        uint64_t nitems = strtoull(argv[3], NULL, 10);
        uint64_t seed = strtoull(argv[4], NULL, 10);
        const char *keyfile = argc >= 6 ? argv[5] : NULL;
        int nreal_attempts = argc >= 7 ? atoi(argv[6]) : 512;
        kat_hdr h;
        realtap rt;
        int have_real = 0;
        uint64_t i;
        uint32_t op;
        int in_words, out_words;
        int32_t *in, *out;
        uint64_t nclass[KC_NCLASS];

        memset(nclass, 0, sizeof nclass);
        if (!strcmp(opname, "ntt"))
            op = OP_NTT;
        else if (!strcmp(opname, "invntt"))
            op = OP_INVNTT;
        else if (!strcmp(opname, "nttunpack"))
            op = OP_NTTUNPACK;
        else if (!strcmp(opname, "pointwise"))
            op = OP_POINTWISE;
        else if (!strcmp(opname, "pointwise_acc"))
            op = OP_POINTWISE_ACC;
        else if (!strcmp(opname, "matvec"))
            op = OP_MATVEC;
        else {
            fprintf(stderr, "unknown op %s\n", opname);
            return 1;
        }
        in_words = kat_in_words(op);
        out_words = kat_out_words(op);

        rng_seed(seed);
        if (keyfile) {
            memset(&G, 0, sizeof G);
            real_init(&rt, keyfile, nreal_attempts, 0);
            have_real = 1;
            fprintf(stderr, "[gen] real taps: %d attempts\n", rt.nat);
        }

        memset(&h, 0, sizeof h);
        memcpy(h.magic, KAT_MAGIC, 8);
        h.op = op;
        h.nitems = nitems;
        h.in_words = in_words;
        h.out_words = out_words;
        h.mode = HAETAE_MODE;
        h.n = N;
        h.k = K;
        h.l = L;
        emit(&h, sizeof h);

        in = (int32_t *)aligned_alloc(64,
                                      (size_t)in_words * sizeof(int32_t));
        out = (int32_t *)aligned_alloc(
            64, (size_t)out_words * sizeof(int32_t));

        for (i = 0; i < nitems; i++) {
            uint32_t klass = (uint32_t)(i % KC_NCLASS);
            if (klass == KC_REAL && !have_real)
                klass = KC_FULL32;

            if (klass == KC_REAL) {
                int a = (int)(rng32() % (uint32_t)rt.nat);
                switch (op) {
                    case OP_NTT:
                        /* alternate z1rnd polys and the challenge */
                        if (i & 16)
                            memcpy(in, rt.cpoly + (size_t)a * N,
                                   N * sizeof(int32_t));
                        else
                            memcpy(in,
                                   rt.z1rnd +
                                       ((size_t)a * L + (rng32() % L)) * N,
                                   N * sizeof(int32_t));
                        break;
                    case OP_INVNTT:
                        if (i & 16)
                            memcpy(in,
                                   rt.ay +
                                       ((size_t)a * K + (rng32() % K)) * N,
                                   N * sizeof(int32_t));
                        else
                            memcpy(in,
                                   rt.cs + ((size_t)a * (L - 1 + K) +
                                            (rng32() % (L - 1 + K))) *
                                               N,
                                   N * sizeof(int32_t));
                        break;
                    case OP_NTTUNPACK:
                        memcpy(
                            in,
                            rt.z1ntt + ((size_t)a * L + (rng32() % L)) * N,
                            N * sizeof(int32_t));
                        break;
                    case OP_POINTWISE:
                        memcpy(in, rt.chat + (size_t)a * N,
                               N * sizeof(int32_t));
                        {
                            uint32_t w = rng32() % (M + K);
                            if (w < M)
                                memcpy(in + N, rt.s1.vec[w].coeffs,
                                       N * sizeof(int32_t));
                            else
                                memcpy(in + N, rt.s2.vec[w - M].coeffs,
                                       N * sizeof(int32_t));
                        }
                        break;
                    case OP_POINTWISE_ACC:
                        memcpy(in, rt.A1[rng32() % K].vec[0].coeffs,
                               (size_t)L * N * sizeof(int32_t));
                        memcpy(in + L * N, rt.z1ntt + (size_t)a * L * N,
                               (size_t)L * N * sizeof(int32_t));
                        break;
                    case OP_MATVEC: {
                        unsigned int q;
                        memcpy(in, rt.z1rnd + (size_t)a * L * N,
                               (size_t)L * N * sizeof(int32_t));
                        for (q = 0; q < K; q++)
                            memcpy(in + (L + q * L) * N,
                                   rt.A1[q].vec[0].coeffs,
                                   (size_t)L * N * sizeof(int32_t));
                        break;
                    }
                }
            } else {
                /* fill per POLYNOMIAL, not per item.  Filling the whole
                 * item at once made the impulse class useless for the
                 * multi-operand ops (the single non-zero landed in one
                 * operand, the other stayed all-zero, and the product was
                 * trivially zero) -- 10% of the KAT testing nothing.
                 * Caught by the per-class output-range report, which
                 * showed impulse pinned at [0,0]. */
                int r;
                for (r = 0; r < in_words / N; r++)
                    fill_class(in + (size_t)r * N, N, klass);
            }

            switch (op) {
                case OP_NTT:
                    memcpy(out, in, (size_t)N * sizeof(int32_t));
                    ntt_avx((__m256i *)out, qdata.vec);
                    break;
                case OP_INVNTT:
                    memcpy(out, in, (size_t)N * sizeof(int32_t));
                    invntt_avx((__m256i *)out, qdata.vec);
                    break;
                case OP_NTTUNPACK:
                    memcpy(out, in, (size_t)N * sizeof(int32_t));
                    nttunpack_avx((__m256i *)out);
                    break;
                case OP_POINTWISE:
                    pointwise_avx((__m256i *)out, (const __m256i *)in,
                                  (const __m256i *)(in + N), qdata.vec);
                    break;
                case OP_POINTWISE_ACC:
                    pointwise_acc_avx((__m256i *)out, (const __m256i *)in,
                                      (const __m256i *)(in + L * N),
                                      qdata.vec);
                    break;
                case OP_MATVEC: {
                    /* exactly hpa_collector.c:195-197 */
                    static polyvecl mv_z1, mv_A[K];
                    static polyveck mv_ay;
                    unsigned int q;
                    memcpy(mv_z1.vec[0].coeffs, in,
                           (size_t)L * N * sizeof(int32_t));
                    for (q = 0; q < K; q++)
                        memcpy(mv_A[q].vec[0].coeffs, in + (L + q * L) * N,
                               (size_t)L * N * sizeof(int32_t));
                    polyvecl_ntt(&mv_z1);
                    polymatkl_pointwise_montgomery(&mv_ay, mv_A, &mv_z1);
                    polyveck_invntt_tomont(&mv_ay);
                    memcpy(out, mv_ay.vec[0].coeffs,
                           (size_t)K * N * sizeof(int32_t));
                    break;
                }
            }

            emit(&klass, sizeof klass);
            emit(in, (size_t)in_words * sizeof(int32_t));
            emit(out, (size_t)out_words * sizeof(int32_t));
            nclass[klass]++;
        }
        fflush(stdout);
        for (i = 0; i < KC_NCLASS; i++)
            fprintf(stderr, "[gen] class %2d %-30s %" PRIu64 "\n", (int)i,
                    kat_class_name((uint32_t)i), nclass[i]);
        return 0;
    }

    fprintf(stderr,
            "usage:\n"
            "  %s consts\n"
            "  %s gen <ntt|invntt|nttunpack|pointwise|pointwise_acc> "
            "<nitems> <seed> "
            "[keyfile [nattempts]]\n"
            "  %s ranges <keyfile> [nattempts]\n",
            argv[0], argv[0], argv[0]);
    return 1;
}
