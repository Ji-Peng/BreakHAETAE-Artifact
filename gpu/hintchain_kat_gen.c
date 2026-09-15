/* hintchain_kat_gen.c -- dump a KAT for the HAETAE-260 mod-2q
 * commitment/hint chain straight out of the CPU reference
 * (third_party/haetae-ref/HAETAE5/avx2, MODE=5).
 *
 * The reference functions are called directly; nothing here re-derives
 * what they "should" compute.  The composite sections are tapped out of a
 * faithful copy of the collector's signer loop
 * (collector/src/collector.c), so the chain inputs are the real
 * ones, drawn from the real key.
 *
 * The reference tree is NOT modified: this file only #includes its headers
 * and links against its objects.  It is fetched by
 * scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2); MODE=5 comes from that directory's config.h.
 *
 * Usage:
 *   hintchain_kat_gen <out.kat> <nsig> [keyfile] [unit_items]
 * [records.bin]
 *
 * The optional records.bin re-emits the collector's own 12292-byte record
 * stream, so `sha256sum` against `bin/hpa_collector run <nsig> 0 <key> -`
 * proves the tapped signer here has not drifted from the one the collector
 * runs.
 *
 * File format (little-endian, int32 payloads):
 *   char     magic[8] = "HPAHC01"
 *   uint32   ver, mode, N, K, L, Q, DQ, alpha_hint, dq2a, dqrec, nsec
 *   nsec x { char name[24]; uint32 nitems, win, wout; int32
 * in[nitems*win]; int32 out[nitems*wout]; }
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "decompose.h"
#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyfix.h"
#include "polymat.h"
#include "polyvec.h"
#include "sign.h"
#include "symmetric.h"

#if HAETAE_MODE != 5
#    error "this KAT is HAETAE-260 (HAETAE_MODE=5) only"
#endif

#define KN (K * N)
#define DQ2A ((DQ - 2) / ALPHA_HINT)

/* ------------------------------------------------------------------ */
/* range meter                                                        */
/* ------------------------------------------------------------------ */
typedef struct {
    const char *name;
    int64_t lo, hi;
    uint64_t n;
} meter;
static meter g_meters[32];
static int g_nmeters;
static meter *meter_get(const char *name)
{
    for (int i = 0; i < g_nmeters; i++)
        if (strcmp(g_meters[i].name, name) == 0)
            return &g_meters[i];
    g_meters[g_nmeters].name = name;
    g_meters[g_nmeters].lo = INT64_MAX;
    g_meters[g_nmeters].hi = INT64_MIN;
    g_meters[g_nmeters].n = 0;
    return &g_meters[g_nmeters++];
}
static void meter_feed(const char *name, const int32_t *v, size_t n)
{
    meter *m = meter_get(name);
    for (size_t i = 0; i < n; i++) {
        if (v[i] < m->lo)
            m->lo = v[i];
        if (v[i] > m->hi)
            m->hi = v[i];
    }
    m->n += n;
}

/* Branch-boundary coverage counters for the real signer.  A KAT that never
 * drives a branch proves nothing about it, so count the hits instead of
 * assuming them. */
static struct {
    uint64_t n_coeff;  /* coefficients seen by decompose_hint            */
    uint64_t fold_hit; /* hb would have been (DQ-2)/ALPHA=504 -> folded  */
    uint64_t hb_zero_nat; /* hb == 0 without folding (r < HALF_ALPHA) */
    uint64_t cadd_hit; /* caddDQ2ALPHA actually added 504                */
    uint64_t cadd_n;
    uint64_t csub_hit; /* csubDQ2ALPHA actually subtracted 504           */
    uint64_t csub_n;
    uint64_t frz_neg; /* freeze2q input < 0                             */
    uint64_t frz_ge_dq; /* freeze2q input >= DQ */
    uint64_t frz_n;
    uint64_t red_neg; /* reduce2q input < 0                             */
    uint64_t red_n;
    uint64_t crt_add; /* fromcrt/fromcrt0 actually added Q              */
    uint64_t crt_n;
    uint64_t div2_neg; /* div2 input < 0 (arithmetic shift path)         */
} g_cov;

static void cov_dechint(const int32_t *r, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        int32_t hb = (r[i] + HALF_ALPHA_HINT) >> LOG_ALPHA_HINT;
        g_cov.n_coeff++;
        if (hb >= DQ2A)
            g_cov.fold_hit++;
        else if (hb == 0)
            g_cov.hb_zero_nat++;
    }
}
static void cov_cadd(const int32_t *h, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        g_cov.cadd_n++;
        if (h[i] < 0)
            g_cov.cadd_hit++;
    }
}
static void cov_csub(const int32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        g_cov.csub_n++;
        if (v[i] >= DQ2A)
            g_cov.csub_hit++;
    }
}
static void cov_frz(const int32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        g_cov.frz_n++;
        if (v[i] < 0)
            g_cov.frz_neg++;
        if (v[i] >= DQ)
            g_cov.frz_ge_dq++;
    }
}
static void cov_red(const int32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        g_cov.red_n++;
        if (v[i] < 0)
            g_cov.red_neg++;
    }
}
static void cov_crt(const int32_t *u, const int32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        g_cov.crt_n++;
        if (((u[i] ^ (v ? v[i] : 0)) & 1))
            g_cov.crt_add++;
    }
}
static void cov_div2(const int32_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (v[i] < 0)
            g_cov.div2_neg++;
}

/* ------------------------------------------------------------------ */
/* deterministic PRNG (xorshift64*), identical on any host            */
/* ------------------------------------------------------------------ */
static uint64_t g_rs = 0x243F6A8885A308D3ULL;
static uint64_t xrand(void)
{
    g_rs ^= g_rs >> 12;
    g_rs ^= g_rs << 25;
    g_rs ^= g_rs >> 27;
    return g_rs * 2685821657736338717ULL;
}

/* ------------------------------------------------------------------ */
/* KAT writer                                                         */
/* ------------------------------------------------------------------ */
static FILE *g_fp;
static uint32_t g_nsec;
static long g_nsec_off;

static void wr(const void *p, size_t n)
{
    if (fwrite(p, 1, n, g_fp) != n) {
        fprintf(stderr, "write failed\n");
        exit(1);
    }
}
static void wr_u32(uint32_t v)
{
    wr(&v, 4);
}

static void hdr_open(const char *path)
{
    g_fp = fopen(path, "wb");
    if (!g_fp) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    wr("HPAHC01", 8);
    wr_u32(1);
    wr_u32(HAETAE_MODE);
    wr_u32(N);
    wr_u32(K);
    wr_u32(L);
    wr_u32(Q);
    wr_u32(DQ);
    wr_u32(ALPHA_HINT);
    wr_u32(DQ2A);
    wr_u32(DQREC);
    g_nsec_off = ftell(g_fp);
    wr_u32(0); /* patched at close */
}
static void sec_write(const char *name, uint32_t nitems, uint32_t win,
                      uint32_t wout, const int32_t *in, const int32_t *out)
{
    char nb[24];
    memset(nb, 0, sizeof(nb));
    strncpy(nb, name, sizeof(nb) - 1);
    wr(nb, 24);
    wr_u32(nitems);
    wr_u32(win);
    wr_u32(wout);
    wr(in, (size_t)nitems * win * 4);
    wr(out, (size_t)nitems * wout * 4);
    g_nsec++;
    fprintf(stderr,
            "  [sec] %-16s nitems=%-9u win=%u wout=%u  (%.1f MiB)\n", name,
            nitems, win, wout,
            (double)nitems * (win + wout) * 4 / 1048576.0);
}
static void hdr_close(void)
{
    fseek(g_fp, g_nsec_off, SEEK_SET);
    wr_u32(g_nsec);
    fclose(g_fp);
}

/* ------------------------------------------------------------------ */
/* aligned helpers                                                    */
/* ------------------------------------------------------------------ */
static void *xaligned(size_t n)
{
    void *p = NULL;
    if (posix_memalign(&p, 64, n) != 0 || !p) {
        fprintf(stderr, "OOM (%zu bytes)\n", n);
        exit(1);
    }
    return p;
}

/* ================================================================== */
/* Unit input construction                                            */
/* ================================================================== */

/* Every value the chain can plausibly meet a decision boundary at, plus
 * the int32 extremes where the wrapping behaviour of the intrinsics is the
 * only thing that defines the answer. */
static void push(int32_t **p, int32_t *end, int64_t v)
{
    if (*p < end)
        *(*p)++ = (int32_t)v;
}

static uint64_t build_unit_inputs(int32_t *buf, uint64_t cap)
{
    int32_t *p = buf, *end = buf + cap;

    /* (1) DENSE exhaustive block [-4*DQ, 4*DQ].  This alone contains every
     *     r in [0,2Q) (the freeze2q image, i.e. the whole legal domain of
     *     decompose_hint), every ALPHA_HINT=256 bucket edge for
     * |hb|<=2016, the fold point hb=504 (r in [128896,129025]), the
     * cadd/csub boundaries 0 and 504, and the freeze2q/reduce2q branch
     * points at 0, Q, DQ and their negatives. */
    for (int64_t v = -4LL * DQ; v <= 4LL * DQ; v++)
        push(&p, end, v);

    /* (2) explicit specials: parameter multiples, powers of two around the
     *     mul_alpha (<<8) overflow, and the int32 extremes. */
    static const int64_t base[] = {
        0,
        1,
        2,
        3,
        Q - 1,
        Q,
        Q + 1,
        DQ - 2,
        DQ - 1,
        DQ,
        DQ + 1,
        2 * DQ,
        3 * DQ,
        4 * DQ,
        DQ2A - 1,
        DQ2A,
        DQ2A + 1,
        128,
        127,
        129,
        255,
        256,
        257,
        128895,
        128896,
        129023,
        129024,
        129025,
        (1 << 22),
        (1 << 23),
        (1 << 23) - 1,
        (1 << 23) + 1,
        (1 << 24),
        (1 << 24) - 1,
        (1 << 30),
        (1 << 30) - 1,
        2147483646LL,
        2147483647LL,
    };
    for (size_t i = 0; i < sizeof(base) / sizeof(base[0]); i++)
        for (int64_t d = -2; d <= 2; d++) {
            push(&p, end, base[i] + d);
            push(&p, end, -base[i] + d);
        }
    push(&p, end, INT32_MIN);
    push(&p, end, INT32_MIN + 1);
    push(&p, end, INT32_MIN + 2);
    push(&p, end, INT32_MAX);

    /* (3) k*DQ + d and k*Q + d for a wide k: the Barrett quotient steps.
     */
    for (int64_t k = -16400; k <= 16400; k += 7)
        for (int64_t d = -1; d <= 1; d++) {
            push(&p, end, k * DQ + d);
            push(&p, end, k * Q + d);
            push(&p, end, k * ALPHA_HINT + HALF_ALPHA_HINT + d);
        }

    /* (4) fill the rest uniformly over the whole int32 range. */
    while (p < end)
        *p++ = (int32_t)(uint32_t)xrand();

    return (uint64_t)(p - buf);
}

/* ================================================================== */
/* Unit sections                                                      */
/* ================================================================== */
static void gen_unit(uint64_t nitems)
{
    /* nitems must be a multiple of KN so a polyveck call covers it
     * exactly. */
    if (nitems % KN)
        nitems -= nitems % KN;
    int32_t *in = xaligned(nitems * 4);
    int32_t *in2 = xaligned(nitems * 4);
    int32_t *pair = xaligned(nitems * 8);
    int32_t *out = xaligned(nitems * 4);
    polyveck *a = xaligned(sizeof(polyveck));
    polyveck *b = xaligned(sizeof(polyveck));
    polyveck *c = xaligned(sizeof(polyveck));

    build_unit_inputs(in, nitems);
    /* second operand for fromcrt: a rotated copy XORed with a parity sweep
     * so all four (u,v) parity combinations meet every special value. */
    for (uint64_t i = 0; i < nitems; i++)
        in2[i] = in[(i + nitems / 3 + 1) % nitems] ^ (int32_t)(i & 1);
    for (uint64_t i = 0; i < nitems; i++) {
        pair[2 * i] = in[i];
        pair[2 * i + 1] = in2[i];
    }

#define BLOCKS(BODY)                                  \
    for (uint64_t off = 0; off < nitems; off += KN) { \
        memcpy(a, in + off, KN * 4);                  \
        memcpy(b, in2 + off, KN * 4);                 \
        BODY;                                         \
        memcpy(out + off, c, KN * 4);                 \
    }

    /* poly_freeze2q via polyveck_freeze2q -- exactly the collector's call.
     */
    BLOCKS({
        *c = *a;
        polyveck_freeze2q(c);
    })
    sec_write("freeze2q", nitems, 1, 1, in, out);

    BLOCKS({
        *c = *a;
        polyveck_reduce2q(c);
    })
    sec_write("reduce2q", nitems, 1, 1, in, out);

    BLOCKS({ polyveck_highbits_hint(c, a); })
    sec_write("dechint", nitems, 1, 1, in, out);

    /* cross-check the scalar decompose_hint against the AVX2 vector form
     * on the same inputs; they must agree, and if they ever do not, the
     * AVX2 one is the binding reference because that is what the collector
     * runs. */
    {
        uint64_t bad = 0;
        for (uint64_t i = 0; i < nitems; i++) {
            int32_t s;
            decompose_hint(&s, in[i]);
            if (s != out[i])
                bad++;
        }
        fprintf(stderr,
                "  [xchk] decompose_hint(scalar) vs highbits_hint(avx2): "
                "%llu/%llu disagree\n",
                (unsigned long long)bad, (unsigned long long)nitems);
    }

    BLOCKS({
        *c = *a;
        polyveck_caddDQ2ALPHA(c);
    })
    sec_write("cadd", nitems, 1, 1, in, out);

    BLOCKS({
        *c = *a;
        polyveck_csubDQ2ALPHA(c);
    })
    sec_write("csub", nitems, 1, 1, in, out);

    BLOCKS({ polyveck_mul_alpha(c, a); })
    sec_write("mulalpha", nitems, 1, 1, in, out);

    BLOCKS({
        *c = *a;
        polyveck_div2(c);
    })
    sec_write("div2", nitems, 1, 1, in, out);

    /* fromcrt0 is applied to channels 1..K-1; drive all K channels with
     * it. */
    BLOCKS({
        for (int ch = 0; ch < K; ch++)
            poly_fromcrt0(&c->vec[ch], &a->vec[ch]);
    })
    sec_write("fromcrt0", nitems, 1, 1, in, out);

    /* fromcrt is channel 0 only; drive all K channels with it. */
    BLOCKS({
        for (int ch = 0; ch < K; ch++)
            poly_fromcrt(&c->vec[ch], &a->vec[ch], &b->vec[ch]);
    })
    sec_write("fromcrt", nitems, 2, 1, pair, out);

    BLOCKS({
        for (int ch = 0; ch < K; ch++)
            poly_lsb(&c->vec[ch], &a->vec[ch]);
    })
    sec_write("lsb", nitems, 1, 1, in, out);

#undef BLOCKS
    free(in);
    free(in2);
    free(pair);
    free(out);
    free(a);
    free(b);
    free(c);
}

/* ================================================================== */
/* Composite chain sections, tapped from the real signer              */
/* ================================================================== */

/* Buffers grow as attempts accumulate. */
typedef struct {
    int32_t *in, *out;
    uint64_t n, cap, win, wout;
} chainbuf;
static void cb_init(chainbuf *b, uint64_t win, uint64_t wout, uint64_t cap)
{
    b->win = win;
    b->wout = wout;
    b->cap = cap;
    b->n = 0;
    b->in = xaligned(cap * win * 4);
    b->out = xaligned(cap * wout * 4);
}
static int32_t *cb_in(chainbuf *b)
{
    return b->in + b->n * b->win;
}
static int32_t *cb_out(chainbuf *b)
{
    return b->out + b->n * b->wout;
}

static chainbuf CB_SIG, CB_HINT, CB_VFY;

/* Optional: re-emit the collector's own 12292-byte record so the tapped
 * copy of sign_and_collect_hint can be proved identical to
 * bin/hpa_collector rather than merely believed to be.  A silent drift
 * here would make the whole KAT describe a signer nobody runs. */
static FILE *g_recfp;

/* A faithful copy of the collector's sign_and_collect_hint, with the
 * mod-2q chain values tapped out.  Copied from
 * collector/src/collector.c (our code, not the reference tree); the
 * reference calls are unchanged. */
static void sign_and_tap(const uint8_t *m, size_t mlen, const uint8_t *sk,
                         const polyvecl *A1c, const polyvecm *s1c,
                         const polyveck *s2c, const uint8_t *keyc)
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
    polyveck s2, cs2, highbits, Ay, Ay_pre;
    unsigned int _i, i;
    polyfixvecl y1, z1, z1tmp;
    polyfixveck y2, z2, z2tmp;
    polyvecl z1rnd, hb_z1, lb_z1;
    polyveck z2rnd, h, htmp;
    poly c, chat, z1rnd0, lsb;
    xof256_state state;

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

    /* ---- TAP: signer chain input ---- */
    Ay_pre = Ay;
    if (CB_SIG.n < CB_SIG.cap) {
        int32_t *ip = cb_in(&CB_SIG);
        for (i = 0; i < K; i++)
            memcpy(ip + i * N, Ay_pre.vec[i].coeffs, N * 4);
        memcpy(ip + KN, z1rnd0.coeffs, N * 4);
    }
    for (i = 0; i < K; i++)
        meter_feed("Ay_pre", Ay_pre.vec[i].coeffs, N);
    meter_feed("z1rnd0", z1rnd0.coeffs, N);

    cov_crt(Ay_pre.vec[0].coeffs, z1rnd0.coeffs, N);
    for (i = 1; i < K; i++)
        cov_crt(Ay_pre.vec[i].coeffs, NULL, N);
    polyveck_poly_fromcrt(&Ay, &Ay, &z1rnd0);
    {
        polyveck tmp = Ay;
        for (i = 0; i < K; i++) {
            meter_feed("post_fromcrt", tmp.vec[i].coeffs, N);
            cov_frz(tmp.vec[i].coeffs, N);
        }
    }
    polyveck_freeze2q(&Ay);
    for (i = 0; i < K; i++)
        cov_dechint(Ay.vec[i].coeffs, N);
    polyveck_highbits_hint(&highbits, &Ay);

    /* ---- TAP: signer chain output ---- */
    if (CB_SIG.n < CB_SIG.cap) {
        int32_t *op = cb_out(&CB_SIG);
        for (i = 0; i < K; i++) {
            memcpy(op + i * N, Ay.vec[i].coeffs, N * 4);
            memcpy(op + KN + i * N, highbits.vec[i].coeffs, N * 4);
        }
        CB_SIG.n++;
    }
    for (i = 0; i < K; i++) {
        meter_feed("Ay_frozen", Ay.vec[i].coeffs, N);
        meter_feed("highbits", highbits.vec[i].coeffs, N);
    }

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

    if (reject1 | reject2)
        goto reject;

    polyfixvecl_round(&z1rnd, &z1);
    polyfixveck_round(&z2rnd, &z2);
    polyveck_double(&z2rnd);

    /* ---- TAP: hint chain input ---- */
    if (CB_HINT.n < CB_HINT.cap) {
        int32_t *ip = cb_in(&CB_HINT);
        for (i = 0; i < K; i++) {
            memcpy(ip + i * N, Ay.vec[i].coeffs, N * 4);
            memcpy(ip + KN + i * N, z2rnd.vec[i].coeffs, N * 4);
            memcpy(ip + 2 * KN + i * N, highbits.vec[i].coeffs, N * 4);
        }
    }
    for (i = 0; i < K; i++)
        meter_feed("z2rnd_doubled", z2rnd.vec[i].coeffs, N);

    polyveck_sub(&htmp, &Ay, &z2rnd);
    for (i = 0; i < K; i++) {
        meter_feed("htmp_pre_freeze", htmp.vec[i].coeffs, N);
        cov_frz(htmp.vec[i].coeffs, N);
    }
    polyveck_freeze2q(&htmp);
    {
        polyveck frz = htmp, hpre;
        for (i = 0; i < K; i++)
            cov_dechint(frz.vec[i].coeffs, N);
        polyveck_highbits_hint(&htmp, &htmp);
        polyveck_sub(&h, &highbits, &htmp);
        hpre = h;
        for (i = 0; i < K; i++)
            cov_cadd(hpre.vec[i].coeffs, N);
        polyveck_caddDQ2ALPHA(&h);
        if (CB_HINT.n < CB_HINT.cap) {
            int32_t *op = cb_out(&CB_HINT);
            for (i = 0; i < K; i++) {
                memcpy(op + i * N, frz.vec[i].coeffs, N * 4);
                memcpy(op + KN + i * N, htmp.vec[i].coeffs, N * 4);
                memcpy(op + 2 * KN + i * N, h.vec[i].coeffs, N * 4);
            }
            CB_HINT.n++;
        }
        for (i = 0; i < K; i++) {
            meter_feed("htmp_frozen", frz.vec[i].coeffs, N);
            meter_feed("htmp_hb", htmp.vec[i].coeffs, N);
            meter_feed("h", h.vec[i].coeffs, N);
        }
    }

    polyvecl_lowbits(&lb_z1, &z1rnd);
    polyvecl_highbits(&hb_z1, &z1rnd);
    if (pack_sig(sig, &c, &lb_z1, &hb_z1, &h))
        goto reject;

    /* ---------------- verifier side (reconstruct_hint_response) ---------
     */
    {
        polyvecl A1v[K], z1tmpv, out_z1;
        polyveck rawpre, raw, w0, w1, out_z2;
        poly wprime;
        for (i = 0; i < K; ++i)
            A1v[i] = A1c[i];
        for (i = 0; i < L; ++i)
            poly_compose(&out_z1.vec[i], &hb_z1.vec[i], &lb_z1.vec[i]);
        z1tmpv = out_z1;
        poly_sub(&wprime, &z1tmpv.vec[0], &c);
        poly_lsb(&wprime, &wprime);
        polyvecl_ntt(&z1tmpv);
        polymatkl_pointwise_montgomery(&rawpre, A1v, &z1tmpv);
        polyveck_invntt_tomont(&rawpre);

        /* ---- TAP: verifier chain input ---- */
        if (CB_VFY.n < CB_VFY.cap) {
            int32_t *ip = cb_in(&CB_VFY);
            for (i = 0; i < K; i++)
                memcpy(ip + i * N, rawpre.vec[i].coeffs, N * 4);
            memcpy(ip + KN, wprime.coeffs, N * 4);
            for (i = 0; i < K; i++)
                memcpy(ip + KN + N + i * N, h.vec[i].coeffs, N * 4);
        }
        for (i = 0; i < K; i++)
            meter_feed("raw_pre", rawpre.vec[i].coeffs, N);
        meter_feed("wprime", wprime.coeffs, N);

        raw = rawpre;
        cov_crt(rawpre.vec[0].coeffs, wprime.coeffs, N);
        for (i = 1; i < K; i++)
            cov_crt(rawpre.vec[i].coeffs, NULL, N);
        polyveck_poly_fromcrt(&raw, &raw, &wprime);
        for (i = 0; i < K; i++)
            cov_frz(raw.vec[i].coeffs, N);
        polyveck_freeze2q(&raw);
        for (i = 0; i < K; i++)
            cov_dechint(raw.vec[i].coeffs, N);
        polyveck_highbits_hint(&w0, &raw);
        w1 = w0;
        polyveck_add(&w1, &w1, &h);
        for (i = 0; i < K; i++) {
            meter_feed("w0_plus_h", w1.vec[i].coeffs, N);
            cov_csub(w1.vec[i].coeffs, N);
        }
        polyveck_csubDQ2ALPHA(&w1);

        polyveck_mul_alpha(&out_z2, &w1);
        for (i = 0; i < K; i++)
            meter_feed("mul_alpha_out", out_z2.vec[i].coeffs, N);
        polyveck_sub(&out_z2, &out_z2, &raw);
        poly_add(&out_z2.vec[0], &out_z2.vec[0], &wprime);
        for (i = 0; i < K; i++) {
            meter_feed("pre_reduce2q", out_z2.vec[i].coeffs, N);
            cov_red(out_z2.vec[i].coeffs, N);
        }
        polyveck_reduce2q(&out_z2);
        for (i = 0; i < K; i++)
            cov_div2(out_z2.vec[i].coeffs, N);
        polyveck_div2(&out_z2);

        if (CB_VFY.n < CB_VFY.cap) {
            int32_t *op = cb_out(&CB_VFY);
            for (i = 0; i < K; i++) {
                memcpy(op + i * N, raw.vec[i].coeffs, N * 4);
                memcpy(op + KN + i * N, w0.vec[i].coeffs, N * 4);
                memcpy(op + 2 * KN + i * N, w1.vec[i].coeffs, N * 4);
                memcpy(op + 3 * KN + i * N, out_z2.vec[i].coeffs, N * 4);
            }
            CB_VFY.n++;
        }
        for (i = 0; i < K; i++) {
            meter_feed("raw_frozen", raw.vec[i].coeffs, N);
            meter_feed("w0", w0.vec[i].coeffs, N);
            meter_feed("w1", w1.vec[i].coeffs, N);
            meter_feed("pub_z2", out_z2.vec[i].coeffs, N);
        }
        if (g_recfp) {
            int32_t bdiag = (int32_t)(b & 0x3);
            for (i = 0; i < L; i++)
                fwrite(z1rnd.vec[i].coeffs, sizeof(int32_t), N, g_recfp);
            for (i = 0; i < K; i++)
                fwrite(out_z2.vec[i].coeffs, sizeof(int32_t), N, g_recfp);
            fwrite(c.coeffs, sizeof(int32_t), N, g_recfp);
            fwrite(&bdiag, sizeof(int32_t), 1, g_recfp);
        }
    }
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(
            stderr,
            "usage: %s <out.kat> <nsig> [keyfile] [unit_items] "
            "[records.bin]\n"
            "  nsig       accepted signatures to tap for the chain "
            "sections\n"
            "  unit_items per-coefficient KAT size (default "
            "4194304=2^22)\n"
            "  records    optional: also write the collector-format\n"
            "             12292-byte record stream here, for a sha256\n"
            "             comparison against bin/hpa_collector\n",
            argv[0]);
        return 1;
    }
    const char *outpath = argv[1];
    uint64_t nsig = strtoull(argv[2], NULL, 10);
    const char *keyfile = (argc > 3) ? argv[3] : "hpa.key";
    uint64_t unit_items =
        (argc > 4) ? strtoull(argv[4], NULL, 10) : (1u << 22);
    if (argc > 5) {
        g_recfp = fopen(argv[5], "wb");
        if (!g_recfp) {
            fprintf(stderr, "cannot write records to %s\n", argv[5]);
            return 1;
        }
    }

    fprintf(stderr, "HAETAE_MODE=%d N=%d K=%d L=%d Q=%d DQ=%d\n",
            HAETAE_MODE, N, K, L, Q, DQ);
    fprintf(stderr,
            "ALPHA_HINT=%d LOG=%d HALF=%d (DQ-2)/ALPHA=%d DQREC=%d\n",
            ALPHA_HINT, LOG_ALPHA_HINT, HALF_ALPHA_HINT, DQ2A, DQREC);

    /* ---- key ---- */
    uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES];
    uint8_t sk[HAETAE_CRYPTO_SECRETKEYBYTES];
    FILE *kf = fopen(keyfile, "rb");
    if (!kf) {
        fprintf(stderr, "cannot read keyfile %s\n", keyfile);
        return 1;
    }
    if (fread(pk, 1, sizeof(pk), kf) != sizeof(pk) ||
        fread(sk, 1, sizeof(sk), kf) != sizeof(sk)) {
        fprintf(stderr, "keyfile too short\n");
        return 1;
    }
    fclose(kf);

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
            A1c[i].vec[0] = bc.vec[i];
    }

    hdr_open(outpath);

    fprintf(stderr, "[gen] unit sections, %llu items each\n",
            (unsigned long long)unit_items);
    gen_unit(unit_items);

    fprintf(stderr, "[gen] chain sections from %llu signatures\n",
            (unsigned long long)nsig);
    /* attempts outnumber accepted signatures ~6:1 at MODE=5, so the signer
     * section gets ~6x nsig items; cap it generously. */
    cb_init(&CB_SIG, KN + N, 2 * KN, nsig * 12 + 64);
    cb_init(&CB_HINT, 3 * KN, 3 * KN, nsig + 8);
    cb_init(&CB_VFY, 2 * KN + N, 4 * KN, nsig + 8);

    uint8_t msg[32];
    for (uint64_t t = 0; t < nsig; t++) {
        uint64_t mnum = t; /* message band [0, nsig) -- the same band the
                            * CPU collector signs with `run <n> 0` */
        memcpy(msg, &mnum, sizeof(mnum));
        memset(msg + sizeof(mnum), 0, sizeof(msg) - sizeof(mnum));
        sign_and_tap(msg, sizeof(msg), sk, A1c, &s1c, &s2c, keyc);
        if ((t + 1) % 200 == 0)
            fprintf(stderr, "    %llu/%llu sigs (%llu signer attempts)\n",
                    (unsigned long long)(t + 1), (unsigned long long)nsig,
                    (unsigned long long)CB_SIG.n);
    }

    sec_write("chain_signer", (uint32_t)CB_SIG.n, KN + N, 2 * KN,
              CB_SIG.in, CB_SIG.out);
    sec_write("chain_hint", (uint32_t)CB_HINT.n, 3 * KN, 3 * KN,
              CB_HINT.in, CB_HINT.out);
    sec_write("chain_verify", (uint32_t)CB_VFY.n, 2 * KN + N, 4 * KN,
              CB_VFY.in, CB_VFY.out);
    hdr_close();

    fprintf(stderr,
            "\n[gen] MEASURED attained ranges (real signer, %llu sigs, "
            "%llu attempts):\n",
            (unsigned long long)nsig, (unsigned long long)CB_SIG.n);
    for (int i = 0; i < g_nmeters; i++)
        fprintf(stderr, "    %-18s n=%-12llu min=%-14lld max=%-14lld\n",
                g_meters[i].name, (unsigned long long)g_meters[i].n,
                (long long)g_meters[i].lo, (long long)g_meters[i].hi);
    fprintf(stderr,
            "\n[gen] BRANCH COVERAGE inside the real signer+verifier "
            "chain:\n");
    fprintf(
        stderr,
        "    decompose_hint  n=%llu  fold(hb==%d -> 0) hit=%llu (%.4f%%)  "
        "hb==0 naturally=%llu\n",
        (unsigned long long)g_cov.n_coeff, DQ2A,
        (unsigned long long)g_cov.fold_hit,
        100.0 * g_cov.fold_hit / (g_cov.n_coeff ? g_cov.n_coeff : 1),
        (unsigned long long)g_cov.hb_zero_nat);
    fprintf(stderr,
            "    freeze2q        n=%llu  input<0=%llu (%.2f%%)  "
            "input>=DQ=%llu "
            "(%.2f%%)\n",
            (unsigned long long)g_cov.frz_n,
            (unsigned long long)g_cov.frz_neg,
            100.0 * g_cov.frz_neg / (g_cov.frz_n ? g_cov.frz_n : 1),
            (unsigned long long)g_cov.frz_ge_dq,
            100.0 * g_cov.frz_ge_dq / (g_cov.frz_n ? g_cov.frz_n : 1));
    fprintf(stderr, "    reduce2q        n=%llu  input<0=%llu (%.2f%%)\n",
            (unsigned long long)g_cov.red_n,
            (unsigned long long)g_cov.red_neg,
            100.0 * g_cov.red_neg / (g_cov.red_n ? g_cov.red_n : 1));
    fprintf(stderr,
            "    caddDQ2ALPHA    n=%llu  added %d: %llu (%.2f%%)\n",
            (unsigned long long)g_cov.cadd_n, DQ2A,
            (unsigned long long)g_cov.cadd_hit,
            100.0 * g_cov.cadd_hit / (g_cov.cadd_n ? g_cov.cadd_n : 1));
    fprintf(stderr,
            "    csubDQ2ALPHA    n=%llu  subtracted %d: %llu (%.2f%%)\n",
            (unsigned long long)g_cov.csub_n, DQ2A,
            (unsigned long long)g_cov.csub_hit,
            100.0 * g_cov.csub_hit / (g_cov.csub_n ? g_cov.csub_n : 1));
    fprintf(stderr, "    fromcrt(+0)     n=%llu  added Q: %llu (%.2f%%)\n",
            (unsigned long long)g_cov.crt_n,
            (unsigned long long)g_cov.crt_add,
            100.0 * g_cov.crt_add / (g_cov.crt_n ? g_cov.crt_n : 1));
    fprintf(stderr,
            "    div2            negative (arith-shift) inputs=%llu\n",
            (unsigned long long)g_cov.div2_neg);

    fprintf(stderr, "\n[gen] wrote %s (%u sections)\n", outpath, g_nsec);
    return 0;
}
