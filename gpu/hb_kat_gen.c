/* KAT generator for the HAETAE-260 hyperball sampler + polyfix rounding.
 *
 * Dumps INPUTS and REFERENCE OUTPUTS straight out of
 * third_party/haetae-ref/HAETAE5/avx2 -- the tree
 * scripts/fetch_reference.sh fetches from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2), whose config.h hard-sets HAETAE_MODE 5.
 * Nothing here re-derives what the reference
 * "should" compute: sampler.c is #included so the static per-candidate routine
 * is reachable, and everything else is called through its real symbol.
 *
 * The reference tree is not modified.
 *
 * Vectors produced (all little-endian, fixed-width):
 *
 *  cdt.bin      per-candidate CDT boundary vectors
 *               rec: u32 rand16 | u64 x                          (n = 65536+)
 *  cand.bin     per-candidate scalar path (sample_gauss_sigma76)
 *               rec: u8 rnd[17] | u64 r | u64 sqr0 | u64 sqr1 | u32 acc
 *  gauss4x.bin  one sample_gauss_N_4x call (the path MODE=5 actually runs)
 *               rec: u8 seed[64] | u16 n0..n3 | u32 len0..len3 |
 *                    u64 samples[4*(N+1)] | u8 signs[4*32] | u64 sqsum[2]
 *  hyper.bin    whole polyfixveclk_sample_hyperball
 *               rec: u8 seed[64] | u16 nonce | i32 y1[L*N] | i32 y2[K*N] |
 *                    u8 b | u16 ni_out
 *  round.bin    polyfix_round, boundary + real-distribution inputs
 *               rec: i32 in[N] | i32 out[N]
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "params.h"
#include "polyfix.h"
#include "sampler.h"

#include "sampler.c" /* static sample_gauss_sigma76 / sample_gauss16 */

/* hpa_hb_sampler.cuh pins two constants that params.h only defines through double
 * arithmetic (B0, SQNM).  Recomputing them in CUDA would invite a host/device
 * float drift, so they are integers there -- and checked HERE against the real
 * reference build.  A silent mismatch would change the outer rejection bound
 * and the sample scale, so this aborts. */
#define HB_CHECK_ONLY
#include "hpa_hb_sampler.cuh"
static void hb_check_constants(void)
{
    uint64_t b = (uint64_t)B0SQ * LN * LN;
    uint64_t y = (uint64_t)(B0 * LN + SQNM / 2) << (28 - 13);
    int bad = 0;
    if (b != HB_B0SQ_LN2) {
        printf("FATAL HB_B0SQ_LN2 pinned %llu, params.h gives %llu\n",
               (unsigned long long)HB_B0SQ_LN2, (unsigned long long)b);
        bad = 1;
    }
    if (y != HB_MULHIGH_Y) {
        printf("FATAL HB_MULHIGH_Y pinned %llu, params.h gives %llu\n",
               (unsigned long long)HB_MULHIGH_Y, (unsigned long long)y);
        bad = 1;
    }
    if (N != HB_N || K != HB_K || L != HB_L || CRHBYTES != HB_CRHBYTES ||
        LN != HB_LN) {
        printf("FATAL parameter mismatch: this is not HAETAE-260\n");
        bad = 1;
    }
    if (bad) exit(3);
    printf("constants   : B0SQ*LN*LN = %llu, mul_high y = %llu (match "
           "hpa_hb_sampler.cuh)\n", (unsigned long long)b, (unsigned long long)y);
}

static uint64_t xs = 0x243f6a8885a308d3ULL;
static uint64_t rnd64(void)
{
    xs ^= xs << 13;
    xs ^= xs >> 7;
    xs ^= xs << 17;
    return xs;
}
static uint8_t rnd8(void) { return (uint8_t)(rnd64() >> 24); }

static void w(FILE *f, const void *p, size_t n) { fwrite(p, 1, n, f); }

/* ---- CDT: every table entry and its neighbours, plus the two ends ------- */
static void gen_cdt(void)
{
    FILE *f = fopen("cdt.bin", "wb");
    uint32_t n = 0;
    /* exhaustive over the whole 16-bit input space: 65536 items, so every
       boundary is covered by construction, not by sampling */
    for (uint32_t v = 0; v < 65536; v++) {
        uint64_t x = sample_gauss16(v);
        w(f, &v, 4);
        w(f, &x, 8);
        n++;
    }
    fclose(f);
    printf("cdt.bin      : %u items (exhaustive over all 16-bit inputs)\n", n);
}

/* ---- per-candidate scalar path ----------------------------------------- */
static void gen_cand(size_t nc)
{
    FILE *f = fopen("cand.bin", "wb");
    size_t nacc = 0, nzero = 0, ntail = 0;
    uint8_t rb[17];
    for (size_t i = 0; i < nc; i++) {
        for (int k = 0; k < 17; k++) rb[k] = rnd8();
        /* Force the boundaries the random stream would essentially never hit:
         *  - the zero-sample coin  (r == 0 && rand_rej == 0)
         *  - the extreme tails of the CDT (x = 0 and x = 64)
         *  - rand_rej just below / just above the acceptance threshold */
        if (i < 8) memset(rb, 0, 17); /* r==0, rand_rej==0 -> must reject */
        else if (i < 16) { memset(rb, 0, 17); rb[2] = 1; }
        else if (i < 4096) { rb[0] = 0xff; rb[1] = 0xff; } /* x = 64 */
        else if (i < 8192) { rb[0] = 0; rb[1] = 0; }       /* x = 0  */
        else if (i < 12288) {
            /* rand_rej set to approx_exp(exp_in)-1 / +0 / +1 exactly */
            uint64_t r0;
            fp96_76 s0;
            uint8_t t[17];
            memcpy(t, rb, 17);
            memset(t + 2, 0, 6);
            sample_gauss_sigma76(&r0, &s0, t);
            uint64_t x = sample_gauss16((uint64_t)t[0] | ((uint64_t)t[1] << 8));
            uint64_t ei = s0.limb48[1] - ((x * x) << 20);
            ei <<= 20;
            ei |= s0.limb48[0] >> 28;
            ei += 1;
            ei >>= 1;
            uint64_t av = approx_exp(ei);
            uint64_t rr = av + (uint64_t)((int)(i % 3) - 1); /* av-1, av, av+1 */
            memcpy(rb, t, 17);
            for (int k = 0; k < 6; k++) rb[2 + k] = (uint8_t)(rr >> (8 * k));
        }
        uint64_t r;
        fp96_76 sqr;
        uint32_t acc = (uint32_t)sample_gauss_sigma76(&r, &sqr, rb);
        w(f, rb, 17);
        w(f, &r, 8);
        w(f, &sqr.limb48[0], 8);
        w(f, &sqr.limb48[1], 8);
        w(f, &acc, 4);
        nacc += acc;
        nzero += (r == 0);
        {
            uint64_t x = sample_gauss16((uint64_t)rb[0] | ((uint64_t)rb[1] << 8));
            ntail += (x == 0 || x >= 60);
        }
    }
    fclose(f);
    printf("cand.bin     : %zu items, %zu accepted, %zu with r==0, %zu tail "
           "(x==0 or x>=60)\n",
           nc, nacc, nzero, ntail);
}

/* ---- sample_gauss_N_4x -------------------------------------------------- */
static void gen_gauss4x(size_t ncall)
{
    FILE *f = fopen("gauss4x.bin", "wb");
    size_t nrefill = 0, ncand = 0;
    uint64_t *smp = malloc(sizeof(uint64_t) * 4 * (N + 1));
    uint8_t sg[4][N / 8];
    for (size_t c = 0; c < ncall; c++) {
        uint8_t seed[CRHBYTES];
        for (int i = 0; i < CRHBYTES; i++) seed[i] = rnd8();
        uint16_t nn[4];
        uint32_t ll[4];
        /* cycle the three length shapes the signer actually uses */
        switch (c % 3) {
            case 0:
                ll[0] = N + 1; ll[1] = N + 1; ll[2] = N; ll[3] = N; break;
            case 1:
                ll[0] = N; ll[1] = N; ll[2] = N; ll[3] = N; break;
            default:
                ll[0] = N; ll[1] = N; ll[2] = N; ll[3] = 0; break;
        }
        for (int i = 0; i < 4; i++) nn[i] = (uint16_t)(c * 4 + i);
        memset(smp, 0, sizeof(uint64_t) * 4 * (N + 1));
        memset(sg, 0, sizeof sg);
        fp96_76 q = {{0, 0}};
        sample_gauss_N_4x(smp, smp + (N + 1), smp + 2 * (N + 1),
                          smp + 3 * (N + 1), sg[0], sg[1], sg[2], sg[3], &q,
                          seed, nn[0], nn[1], nn[2], nn[3], ll[0], ll[1],
                          ll[2], ll[3]);
        w(f, seed, CRHBYTES);
        w(f, nn, 8);
        w(f, ll, 16);
        w(f, smp, sizeof(uint64_t) * 4 * (N + 1));
        w(f, sg, sizeof sg);
        w(f, &q.limb48[0], 8);
        w(f, &q.limb48[1], 8);
        ncand += 4 * 278;
    }
    fclose(f);
    free(smp);
    printf("gauss4x.bin  : %zu calls x 4 lanes x 278 pre-computed candidates "
           "= %zu candidates\n", ncall, ncand);
    (void)nrefill;
}

/* ---- sample_gauss (the SCALAR refill inner loop), called directly ------- */
static void gen_sgauss(size_t nc)
{
    FILE *f = fopen("sgauss.bin", "wb");
    uint8_t buf[600];
    uint64_t r[40];
    size_t nearly = 0;
    for (size_t c = 0; c < nc; c++) {
        /* buflen deliberately sweeps across multiples of 17 so the
         * "fewer than GAUSS_RAND_BYTES left" early return is hit, and both
         * dont_write_last settings are used */
        uint32_t buflen = (uint32_t)(2 + (c % 34) + 17 * ((c / 34) % 20));
        uint32_t len = (uint32_t)(1 + (c % 31));
        uint32_t dwl = (uint32_t)(c & 1);
        if (buflen > sizeof buf) buflen = (uint32_t)sizeof buf;
        for (uint32_t i = 0; i < buflen; i++) buf[i] = rnd8();
        for (uint32_t i = 0; i < 40; i++) r[i] = 0xdeadbeefcafef00dULL;
        fp96_76 q = {{0, 0}};
        int got = sample_gauss(r, &q, buf, buflen, len, (int)dwl);
        w(f, &buflen, 4);
        w(f, &len, 4);
        w(f, &dwl, 4);
        w(f, buf, buflen);
        {
            uint32_t g = (uint32_t)got;
            w(f, &g, 4);
        }
        w(f, r, 8 * 40);
        w(f, &q.limb48[0], 8);
        w(f, &q.limb48[1], 8);
        nearly += ((uint32_t)got < len);
    }
    fclose(f);
    printf("sgauss.bin   : %zu sample_gauss calls, %zu of them ran out of "
           "bytes early (the `bytecnt < 17` return)\n", nc, nearly);
}

/* ---- sample_gauss_N_4x calls that FORCE the scalar refill --------------- */
/* Random seeds never reach it: 278 candidates at ~0.974 acceptance yield 256+
 * accepted with probability 1 - ~1e-6.  refill_seeds.txt lists (acc, nonce,
 * seed) triples found by kat/find_refill.c; each is placed at every one of the
 * four lane positions and run with len 256 and 257, so all four leftover-byte
 * source mappings and 1..4 refilled coefficients are covered. */
static void gen_refill(const char *path)
{
    FILE *in = fopen(path, "r");
    if (!in) { printf("refill.bin   : SKIPPED (%s missing)\n", path); return; }
    FILE *f = fopen("refill.bin", "wb");
    uint64_t *smp = malloc(sizeof(uint64_t) * 4 * (N + 1));
    uint8_t sg[4][N / 8];
    char line[400];
    size_t nrec = 0, nshort = 0;
    while (fgets(line, sizeof line, in)) {
        int acc = 0;
        unsigned nn0 = 0;
        char hex[200];
        if (sscanf(line, "%d %u %s", &acc, &nn0, hex) != 3) continue;
        uint8_t seed[CRHBYTES];
        for (int i = 0; i < CRHBYTES; i++) {
            unsigned b;
            sscanf(hex + 2 * i, "%2x", &b);
            seed[i] = (uint8_t)b;
        }
        for (int lane = 0; lane < 4; lane++) {
            for (int shape = 0; shape < 2; shape++) {
                uint16_t nn[4];
                uint32_t ll[4];
                for (int i = 0; i < 4; i++) {
                    nn[i] = (uint16_t)(nn0 + 1000 + i);
                    ll[i] = N;
                }
                nn[lane] = (uint16_t)nn0;
                ll[lane] = shape ? (uint32_t)(N + 1) : (uint32_t)N;
                memset(smp, 0, sizeof(uint64_t) * 4 * (N + 1));
                memset(sg, 0, sizeof sg);
                fp96_76 q = {{0, 0}};
                sample_gauss_N_4x(smp, smp + (N + 1), smp + 2 * (N + 1),
                                  smp + 3 * (N + 1), sg[0], sg[1], sg[2],
                                  sg[3], &q, seed, nn[0], nn[1], nn[2], nn[3],
                                  ll[0], ll[1], ll[2], ll[3]);
                w(f, seed, CRHBYTES);
                w(f, nn, 8);
                w(f, ll, 16);
                w(f, smp, sizeof(uint64_t) * 4 * (N + 1));
                w(f, sg, sizeof sg);
                w(f, &q.limb48[0], 8);
                w(f, &q.limb48[1], 8);
                nrec++;
                nshort += (size_t)((int)ll[lane] - acc > 0 ? (int)ll[lane] - acc : 0);
            }
        }
    }
    fclose(in);
    fclose(f);
    free(smp);
    printf("refill.bin   : %zu sample_gauss_N_4x calls that take the SCALAR "
           "refill path (%zu refilled coefficients in total)\n", nrec, nshort);
}

/* ---- polyfixveclk_sample_hyperball -------------------------------------- */
static void gen_hyper(size_t ncall)
{
    FILE *f = fopen("hyper.bin", "wb");
    polyfixvecl y1;
    polyfixveck y2;
    for (size_t c = 0; c < ncall; c++) {
        uint8_t seed[CRHBYTES], b = 0;
        for (int i = 0; i < CRHBYTES; i++) seed[i] = rnd8();
        uint16_t nonce = (uint16_t)(rnd64() & 0xffff);
        uint16_t ni = polyfixveclk_sample_hyperball(&y1, &y2, &b, seed, nonce);
        w(f, seed, CRHBYTES);
        w(f, &nonce, 2);
        for (int i = 0; i < L; i++) w(f, y1.vec[i].coeffs, 4 * N);
        for (int i = 0; i < K; i++) w(f, y2.vec[i].coeffs, 4 * N);
        w(f, &b, 1);
        w(f, &ni, 2);
    }
    fclose(f);
    printf("hyper.bin    : %zu polyfixveclk_sample_hyperball calls "
           "(%zu polynomials, >= %zu candidates)\n",
           ncall, ncall * (L + K), ncall * (L + K) * 278);
}

/* ---- polyfix_round ------------------------------------------------------ */
static void gen_round(size_t nvec)
{
    FILE *f = fopen("round.bin", "wb");
    polyfix in;
    poly out;
    size_t nbound = 0;
    for (size_t v = 0; v < nvec; v++) {
        for (int j = 0; j < N; j++) {
            int32_t x;
            if (v == 0) {
                /* exact multiples of LN and their neighbours, both signs,
                 * plus the values where the negative correction fires */
                static const int32_t base[] = {0, 1, -1, LN, -LN, LN / 2,
                                               -LN / 2, LN - 1, -LN + 1};
                int32_t m = (int32_t)((j / 9) - 14) * LN;
                x = m + base[j % 9];
                nbound++;
            } else if (v == 1) {
                x = (int32_t)(j - 128) * (LN / 2) + (int32_t)(j % 3) - 1;
                nbound++;
            } else if (v == 2) {
                /* int32 extremes (the shift/add must not be assumed in-range) */
                int32_t e[] = {INT32_MIN, INT32_MIN + 1, INT32_MAX,
                               INT32_MAX - 1, INT32_MIN / 2, INT32_MAX / 2};
                x = e[j % 6] + (int32_t)(j / 6) - 21;
                nbound++;
            } else {
                /* the real distribution: |coeff| <~ B0*LN/sqrt(dim) */
                x = (int32_t)(rnd64() % 4000001) - 2000000;
            }
            in.coeffs[j] = x;
        }
        polyfix_round(&out, &in);
        w(f, in.coeffs, 4 * N);
        w(f, out.coeffs, 4 * N);
    }
    fclose(f);
    printf("round.bin    : %zu vectors x %d coefficients = %zu items "
           "(%zu boundary-constructed vectors)\n",
           nvec, N, nvec * N, nbound ? (size_t)3 : (size_t)0);
}

int main(int argc, char **argv)
{
    size_t ncand = (argc > 1) ? strtoull(argv[1], 0, 0) : (1u << 20);
    size_t n4x = (argc > 2) ? strtoull(argv[2], 0, 0) : 512;
    size_t nhb = (argc > 3) ? strtoull(argv[3], 0, 0) : 256;
    size_t nrnd = (argc > 4) ? strtoull(argv[4], 0, 0) : 1024;

    hb_check_constants();

    gen_cdt();
    gen_cand(ncand);
    gen_gauss4x(n4x);
    gen_sgauss(4096);
    gen_refill("refill_seeds.txt");
    gen_hyper(nhb);
    gen_round(nrnd);
    return 0;
}
