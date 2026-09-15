/* HAETAE-260 (HAETAE_MODE=5) hyperball Gaussian sampler + polyfix rounding.
 *
 * ONE source, two compilations:
 *   - under nvcc  -> __device__ code for the CUDA collector
 *   - under gcc   -> a plain-C model, so the same lines can be diffed against
 *                    the AVX2 reference on the host before a GPU is involved.
 * A divergence between the two builds is therefore impossible by construction;
 * the only thing that has to be proven is "this source == the pinned
 * reference", i.e. third_party/haetae-ref/HAETAE5/avx2, fetched by
 * scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).  HAETAE_MODE 5 comes from that directory's
 * config.h.
 *
 * DERIVATIVE WORK.  This file is a derivative work of that reference tree: a
 * hand transcription of its hyperball sampler and polyfix rounding, written to
 * be bit-exact against them.  It is the authors' own code under the MIT licence
 * in ../LICENSE and carries no upstream source text.  It implements HAETAE-260
 * only.  What is tested is agreement with the reference's own compiled
 * routines on the KAT stream, the four sampler negative controls, and above
 * that byte-identity with our CPU collector on the record stream.  No signature
 * produced through this file is checked by the reference verifier.
 *
 * WHAT THIS DERIVES FROM, AND WHY IT IS NOT sampler.c
 * ---------------------------------------------------
 * At K=4,L=7 polyfixveclk_sample_hyperball() calls sample_gauss_N_4x()
 * (samplerx4.c) for all 11 polynomials.  samplerx4.c is an INDEPENDENT
 * implementation, not a vectorisation of sampler.c, and the two are NOT
 * bit-identical:
 *
 *   - sample_candidates_x4() squares the 79-bit candidate with a different
 *     truncation chain than fixpoint_square().  Measured: 115 of 2^20 random
 *     candidates get a different 96-bit square.  Those feed sqsum, so
 *     sample_gauss_N_4x and sample_gauss_N return different sqsum in ~7.8% of
 *     calls (measured 319/4096).  The written samples still agree, because the
 *     accept decision is a coarse threshold.
 *   - approx_exp_4x() uses smulh48_avx (24-bit limbs) where sampler.c uses the
 *     __int128 smulh48, AND it uses LOGICAL 64-bit shifts on values that are
 *     always negative at that point.  Both differences cancel exactly: the
 *     logical shift of a negative v is (v>>3)+2^61, and smulh48_avx feeds `a`
 *     through _mm256_mul_epi32, which only looks at the low 32 bits of a>>24 --
 *     bit 61 lands at bit 37 and is dropped.  Modelling smulh48_avx with a
 *     full-width `ah` (the obvious port) is WRONG.
 *   - the refill loop inside sample_gauss_N_4x calls the SCALAR sample_gauss(),
 *     so a single polynomial can use both arithmetics.  Both are implemented
 *     here (hb_cand_x4 / hb_cand_scalar) and must not be interchanged.
 *
 * Deliberate reference bugs reproduced verbatim (do NOT "fix" them):
 *   - sq48()/fixpoint_square() drop the carry out of the low limb.
 *   - sample_gauss_N_4x's leftover-byte copy indexes outbuf linearly while the
 *     buffer is 4-way interleaved in 8-byte groups, so the 2 bytes carried into
 *     the refill come from a DIFFERENT lane.  See hb_quirk_src().
 */
#ifndef HB_SAMPLER_CUH
#define HB_SAMPLER_CUH

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define HBDEV __device__ __forceinline__
#define HBFUN __device__
#define HB_UMULHI(a, b) __umul64hi((a), (b))
#define HB_CONST __device__ __constant__
#else
#define HBDEV static inline
#define HBFUN static
#define HB_UMULHI(a, b) \
    ((uint64_t)(((unsigned __int128)(a) * (unsigned __int128)(b)) >> 64))
#define HB_CONST static const
#endif

/* ---------------- HAETAE-260 parameters (params.h, HAETAE_MODE=5) -------- */
#define HB_N 256
#define HB_K 4
#define HB_L 7
#define HB_KL (HB_K + HB_L) /* 11 */
#define HB_CRHBYTES 64
#define HB_LN 8192
#define HB_RATE 136 /* SHAKE256 rate */
#define HB_GRB 17   /* GAUSS_RAND_BYTES */
#define HB_NG 278   /* NUM_GAUSSIANS */
#define HB_M48 ((1ULL << 48) - 1)

/* Derived floating-point constants.  params.h defines B0 and SQNM as doubles;
 * evaluating them on the device would invite host/device float drift, so they
 * are pinned as integers here and verified against the real reference build by
 * hb_check_constants() in hb_kat_gen.c, which aborts on a mismatch. */
#define HB_B0SQ_LN2 33503371683954688ULL /* B0SQ * LN * LN */
#define HB_MULHIGH_Y 5997831421952ULL /* ((uint64_t)(B0*LN+SQNM/2)) << 15 */

/* start_cube / start_times_threehalves for L == 7 (fixpoint.c) */
#define HB_SC0 0x700ff3e8890dULL
#define HB_SC1 0x702ULL
#define HB_ST0 0x5768588eed31ULL
#define HB_ST1 0x73bd40ULL

/* ============================== Keccak / SHAKE256 ======================== */
HB_CONST uint64_t hb_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

HBDEV uint64_t hb_rol(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }

HBFUN void hb_keccakf(uint64_t s[25])
{
    for (int r = 0; r < 24; r++) {
        uint64_t c[5], d[5], b[25];
        for (int i = 0; i < 5; i++)
            c[i] = s[i] ^ s[i + 5] ^ s[i + 10] ^ s[i + 15] ^ s[i + 20];
        for (int i = 0; i < 5; i++)
            d[i] = c[(i + 4) % 5] ^ hb_rol(c[(i + 1) % 5], 1);
        for (int i = 0; i < 25; i += 5)
            for (int j = 0; j < 5; j++) s[i + j] ^= d[j];

        static const int rho[25] = {0,  1,  62, 28, 27, 36, 44, 6,  55,
                                    20, 3,  10, 43, 25, 39, 41, 45, 15,
                                    21, 8,  18, 2,  61, 56, 14};
        static const int pi[25] = {0,  6,  12, 18, 24, 3,  9,  10, 16,
                                   22, 1,  7,  13, 19, 20, 4,  5,  11,
                                   17, 23, 2,  8,  14, 15, 21};
        for (int i = 0; i < 25; i++)
            b[i] = rho[pi[i]] ? hb_rol(s[pi[i]], rho[pi[i]]) : s[pi[i]];
        for (int i = 0; i < 25; i += 5)
            for (int j = 0; j < 5; j++)
                s[i + j] = b[i + j] ^ ((~b[i + (j + 1) % 5]) & b[i + (j + 2) % 5]);
        s[0] ^= hb_rc[r];
    }
}

/* SHAKE256 absorb of a single (short) message, domain-separated and padded. */
HBFUN void hb_shake256_absorb_once(uint64_t s[25], const uint8_t *in,
                                   int inlen)
{
    for (int i = 0; i < 25; i++) s[i] = 0;
    for (int i = 0; i < inlen; i++)
        s[i / 8] ^= (uint64_t)in[i] << (8 * (i % 8));
    s[inlen / 8] ^= (uint64_t)0x1F << (8 * (inlen % 8));
    s[(HB_RATE - 1) / 8] ^= 0x8000000000000000ULL;
}

HBFUN void hb_shake256_squeezeblock(uint64_t s[25], uint8_t out[HB_RATE])
{
    hb_keccakf(s);
    for (int i = 0; i < HB_RATE; i++)
        out[i] = (uint8_t)(s[i / 8] >> (8 * (i % 8)));
}

/* fixpoint_square lives in the scalar section below; hb_cand_x4 only touches it
 * through the HB_NEGCTL_SCALAR_SQUARE negative control, so forward-declare it
 * rather than reordering the file. */
HBDEV void hb_fixpoint_square(uint64_t sq[2], uint64_t x0, uint64_t x1);

/* ======================== per-candidate: the 4x path ===================== */
HB_CONST uint32_t hb_cdt_tab[64] = {
    3266,  6520,  9748,  12938, 16079, 19159, 22168, 25096, 27934, 30674,
    33309, 35833, 38241, 40531, 42698, 44742, 46663, 48460, 50135, 51690,
    53128, 54454, 55670, 56781, 57794, 58712, 59541, 60287, 60956, 61554,
    62085, 62556, 62972, 63337, 63657, 63936, 64178, 64388, 64569, 64724,
    64857, 64970, 65066, 65148, 65216, 65273, 65321, 65361, 65394, 65422,
    65444, 65463, 65478, 65490, 65500, 65508, 65514, 65519, 65523, 65527,
    65529, 65531, 65533, 65534};

/* x = #{ j : CDT[j] < rand16 }.  Identical in sampler.c (unsigned underflow
 * test) and samplerx4.c (signed 32-bit cmpgt).  Range 0..64. */
HBDEV uint64_t hb_cdt(uint32_t rand16)
{
    uint64_t r = 0;
#pragma unroll
    for (int i = 0; i < 64; i++) r += (hb_cdt_tab[i] < rand16) ? 1u : 0u;
    return r;
}

/* sample_candidates_x4's squaring chain.  NOT fixpoint_square. */
HBDEV void hb_square_x4(uint64_t sq[2], uint64_t x0, uint64_t x1)
{
    uint64_t a0 = x0 & 0xffffffffULL;
    uint64_t a1 = (x0 >> 32) & 0xffffffffULL;
    uint64_t a2 = x1 & 0xffffffffULL; /* < 2^31 */
    uint64_t p00 = a0 * a0, p01 = a0 * a1, p02 = a0 * a2;
    uint64_t p11 = a1 * a1, p12 = a1 * a2, p22 = a2 * a2;
    uint64_t lo, hi;

    lo = p00 >> 33;
    lo += p01;
    lo >>= 16;
    lo += p02;
    lo >>= 15;
    lo += p11;
    lo >>= 12;
    hi = p22 >> 28;
    lo = (p12 << 5) + lo;
    lo = ((p22 << 20) & HB_M48) + lo;
    hi = hi + (lo >> 48);
    sq[0] = lo & HB_M48;
    sq[1] = hi;
}

/* smulh48_avx.  `a` is fed through _mm256_mul_epi32, which uses only the LOW
 * 32 BITS of a>>24 -- so `a` is effectively reduced mod 2^56 and reinterpreted
 * as signed at bit 55.  That truncation is what makes approx_exp_4x's logical
 * right shifts harmless; a full-width `ah` would NOT reproduce the reference. */
HBDEV int64_t hb_smulh48_avx(uint64_t a, uint64_t b)
{
#ifdef HB_NEGCTL_SMULH_FULLWIDTH
    /* NEGATIVE CONTROL: the obvious port, with a full-width ah. */
    int64_t ah = (int64_t)a >> 24;
#else
    int64_t ah = (int64_t)(int32_t)(uint32_t)(a >> 24);
#endif
    int64_t al = (int64_t)(a & 0xffffffULL);
    int64_t bl = (int64_t)(b & 0xffffffULL);
    int64_t bh = (int64_t)(int32_t)(uint32_t)(b >> 24);
    int64_t t = (int64_t)(((uint64_t)(al * bl)) >> 24);
    t = t + al * bh + ah * bl + (1LL << 23);
    t >>= 24;
    return t + ah * bh;
}

/* approx_exp_4x: same coefficients as sampler.c's approx_exp, but the shifts
 * are LOGICAL (srli_epi64) on lanes that are always negative.  Kept verbatim. */
HBDEV uint64_t hb_approx_exp_x4(uint64_t x)
{
    uint64_t r = (uint64_t)(-0x0000B6C6340925AELL);
    r = (((uint64_t)hb_smulh48_avx(r, x) + 4ULL) >> 3) + 0x0000B4BD4DF85227ULL;
    r = (((uint64_t)hb_smulh48_avx(r, x) + 4ULL) >> 3) - 0x0000887F727491E2ULL;
    r = (((uint64_t)hb_smulh48_avx(r, x) + 2ULL) >> 2) + 0x0000AAAA643C7E8DULL;
    r = (((uint64_t)hb_smulh48_avx(r, x) + 2ULL) >> 2) - 0x0000AAAAA98179E6ULL;
    r = (((uint64_t)hb_smulh48_avx(r, x) + 1ULL) >> 1) + 0x0000FFFFFFFB2E7AULL;
    r = (((uint64_t)hb_smulh48_avx(r, x) + 1ULL) >> 1) - 0x0000FFFFFFFFF85FULL;
    r = (uint64_t)hb_smulh48_avx(r, x) + 0x0000FFFFFFFFFFFCULL;
    return r;
}

/* One candidate through the 4x pipeline.  rnd is the 17-byte window that
 * preprocessing_x4 carves out (verified equal to the scalar field layout).
 * Returns the accept bit; *r is the rounded candidate; sqr[] the 96-bit square
 * that sum_sqr_4x accumulates. */
HBDEV int hb_cand_x4(uint64_t *r, uint64_t sqr[2], const uint8_t rnd[17])
{
    uint64_t rand16 = (uint64_t)rnd[0] | ((uint64_t)rnd[1] << 8);
    uint64_t rrej = (uint64_t)rnd[2] | ((uint64_t)rnd[3] << 8) |
                    ((uint64_t)rnd[4] << 16) | ((uint64_t)rnd[5] << 24) |
                    ((uint64_t)rnd[6] << 32) | ((uint64_t)rnd[7] << 40);
    uint64_t y0 = (uint64_t)rnd[8] | ((uint64_t)rnd[9] << 8) |
                  ((uint64_t)rnd[10] << 16) | ((uint64_t)rnd[11] << 24) |
                  ((uint64_t)rnd[12] << 32) | ((uint64_t)rnd[13] << 40);
    uint64_t y1 = (uint64_t)rnd[14] | ((uint64_t)rnd[15] << 8) |
                  ((uint64_t)rnd[16] << 16);
    uint64_t x = hb_cdt((uint32_t)rand16);
    uint64_t yhi = y1 | (x << 24);

#ifdef HB_NEGCTL_SCALAR_SQUARE
    /* NEGATIVE CONTROL: use fixpoint_square (the scalar chain) here. */
    hb_fixpoint_square(sqr, y0, yhi);
#else
    hb_square_x4(sqr, y0, yhi);
#endif

    *r = ((y0 >> 15) | (yhi << 33));
    *r += 1;
    *r >>= 1;

    uint64_t exp_in = sqr[1] - ((x * x) << 20);
    exp_in <<= 20;
    exp_in |= sqr[0] >> 28;
    exp_in += 1;
    exp_in >>= 1;

    uint64_t ev = hb_approx_exp_x4(exp_in);
    /* _rejcond: (exp > rej&~1) && (r != 0 || (rej & 1)).
     *
     * ONLY BIT 0 of rej is the zero-coin on this path. samplerx4.c:626-637
     * computes reg[4] = or(reg[3], ioreg[0]) with the full 48-bit rej, but the
     * following _mm256_and_si256(reg[2], *one) keeps only bit 0.
     *
     * sampler.c:285 tests the FULL 48-bit rand_rej. The two reference paths
     * genuinely disagree, and that is not a typo to be tidied up: at K=4,L=7 the
     * binary runs the 4x path for 10 of the 11 polynomials, so the 4x semantics
     * are what "byte-identical to the reference" means. Do not unify them, and
     * do not copy either one onto the other -- this line previously carried the
     * SCALAR test, which is this project's "inert variant" trap inverted.
     *
     * The divergence is invisible to uniform testing: 6.7M random candidates
     * find nothing, because it needs r == 0 (x == 0, y1 == 0, y0 < 2^15) with
     * rej even and non-zero, about 1.7e-19 per candidate. A DIRECTED corner
     * generator hits it 100% of the time -- see the corner mode in the
     * hyperball KAT, which exists precisely because volume does not help here. */
    int acc = ((int64_t)ev > (int64_t)(rrej & ~1ULL)) ? 1 : 0;
    int nz = ((*r != 0) || ((rrej & 1ULL) != 0)) ? 1 : 0;
    return acc & nz;
}

/* ==================== per-candidate: the scalar path ===================== */
/* Used ONLY by the refill loop (sample_gauss in sampler.c), which
 * sample_gauss_N_4x calls once the 278 pre-computed candidates run out. */
HBDEV int64_t hb_smulh48(int64_t a, uint64_t b)
{
    uint64_t lo = (uint64_t)a * b;
    int64_t hi = (int64_t)HB_UMULHI((uint64_t)a, b);
    if (a < 0) hi -= (int64_t)b; /* signed high half from the unsigned one */
    uint64_t lo2 = lo + (1ULL << 47);
    if (lo2 < lo) hi += 1;
    return (int64_t)((lo2 >> 48) | ((uint64_t)hi << 16));
}

HBDEV uint64_t hb_approx_exp(uint64_t x)
{
    int64_t r = -0x0000B6C6340925AELL;
    r = ((hb_smulh48(r, x) + (1LL << 2)) >> 3) + 0x0000B4BD4DF85227LL;
    r = ((hb_smulh48(r, x) + (1LL << 2)) >> 3) - 0x0000887F727491E2LL;
    r = ((hb_smulh48(r, x) + (1LL << 1)) >> 2) + 0x0000AAAA643C7E8DLL;
    r = ((hb_smulh48(r, x) + (1LL << 1)) >> 2) - 0x0000AAAAA98179E6LL;
    r = ((hb_smulh48(r, x) + 1LL) >> 1) + 0x0000FFFFFFFB2E7ALL;
    r = ((hb_smulh48(r, x) + 1LL) >> 1) - 0x0000FFFFFFFFF85FLL;
    r = (hb_smulh48(r, x)) + 0x0000FFFFFFFFFFFCLL;
    return (uint64_t)r;
}

/* fixpoint_square (fixpoint.c), carry omission included. */
HBDEV void hb_fixpoint_square(uint64_t sq[2], uint64_t x0, uint64_t x1)
{
    uint64_t t0, t1, al = x0 & 0xffffffffULL, ah = x0 >> 32;
    sq[0] = x0 * x0;
    sq[1] = (al * ah) << 1;
    sq[1] >>= 32;
    sq[1] += ah * ah;
    sq[1] <<= 16;
    sq[1] ^= sq[0] >> 48;
    sq[0] &= HB_M48;

    sq[0] >>= 48;
    sq[0] += sq[1];

    t0 = x0 * x1;
    t1 = HB_UMULHI(x0, x1);
    t1 <<= 16;
    t1 ^= t0 >> 48;
    t0 &= HB_M48;
    sq[0] += t0 << 1;
    sq[1] = t1 << 1;

    sq[0] >>= 28;
    sq[0] += (sq[1] << 20) & HB_M48;
    sq[1] >>= 28;

    t0 = x1 * x1;
    t1 = HB_UMULHI(x1, x1);
    sq[0] += (t0 << 20) & HB_M48;
    sq[1] += (t0 >> 28) + (t1 << 36);

    sq[1] += sq[0] >> 48;
    sq[0] &= HB_M48;
}

HBDEV int hb_cand_scalar(uint64_t *r, uint64_t sqr[2], const uint8_t rnd[17])
{
    uint64_t rand16 = (uint64_t)rnd[0] | ((uint64_t)rnd[1] << 8);
    uint64_t rrej = (uint64_t)rnd[2] | ((uint64_t)rnd[3] << 8) |
                    ((uint64_t)rnd[4] << 16) | ((uint64_t)rnd[5] << 24) |
                    ((uint64_t)rnd[6] << 32) | ((uint64_t)rnd[7] << 40);
    uint64_t y0 = (uint64_t)rnd[8] | ((uint64_t)rnd[9] << 8) |
                  ((uint64_t)rnd[10] << 16) | ((uint64_t)rnd[11] << 24) |
                  ((uint64_t)rnd[12] << 32) | ((uint64_t)rnd[13] << 40);
    uint64_t y1 = (uint64_t)rnd[14] | ((uint64_t)rnd[15] << 8) |
                  ((uint64_t)rnd[16] << 16);
    uint64_t x = hb_cdt((uint32_t)rand16);
    uint64_t yhi = y1 | (x << 24);

    *r = (y0 >> 15) ^ (yhi << 33);
    *r += 1;
    *r >>= 1;

    hb_fixpoint_square(sqr, y0, yhi);

    uint64_t exp_in = sqr[1] - ((x * x) << 20);
    exp_in <<= 20;
    exp_in |= sqr[0] >> 28;
    exp_in += 1;
    exp_in >>= 1;

    uint64_t rrz = rrej & ~1ULL;
    uint64_t av = hb_approx_exp(exp_in);
    int acc = ((int64_t)rrz < (int64_t)av) ? 1 : 0;
    int nz = ((*r != 0) || (rrej != 0)) ? 1 : 0;
    return acc & nz;
}

/* ============================ fixed point ================================ */
HBDEV void hb_renorm(uint64_t x[2])
{
    x[1] += x[0] >> 48;
    x[0] &= HB_M48;
}

HBDEV void hb_mul48(uint64_t r[2], uint64_t b, uint64_t a)
{
    r[0] = a * b;
    r[1] = HB_UMULHI(a, b);
    r[1] <<= 16;
    r[1] ^= r[0] >> 48;
    r[0] &= HB_M48;
}

HBDEV void hb_fp_mul(uint64_t xy[2], const uint64_t x[2], const uint64_t y[2])
{
    uint64_t tmp[2];
    hb_mul48(xy, x[0], y[0]);
    xy[0] = xy[1] + (((xy[0] >> 47) + 1) >> 1);

    hb_mul48(tmp, x[0], y[1]);
    xy[0] += tmp[0];
    xy[1] = tmp[1];
    {
        uint64_t t2[2];
        hb_mul48(t2, x[1], y[0]);
        xy[0] += t2[0];
        xy[1] += t2[1];
    }
    xy[0] += 1ULL << 27;
    xy[0] >>= 28;
    xy[0] += (xy[1] << 20) & HB_M48;
    xy[1] >>= 28;

    tmp[0] = x[1] * y[1];
    tmp[1] = HB_UMULHI(x[1], y[1]);
    xy[0] += (tmp[0] << 20) & HB_M48;
    xy[1] += (tmp[0] >> 28) + (tmp[1] << 36);
    hb_renorm(xy);
}

HBDEV void hb_copy_cneg(uint64_t y[2], const uint64_t x[2], uint8_t sign)
{
    y[0] = ((uint64_t)(-(int64_t)sign) & HB_M48) ^ x[0];
    y[1] = x[1] ^ (uint64_t)(-(int64_t)sign);
    y[0] += sign;
    hb_renorm(y);
}

HBDEV void hb_cneg(uint64_t x[2], uint8_t sign)
{
    x[0] ^= (uint64_t)(-(int64_t)sign) & HB_M48;
    x[1] ^= (uint64_t)(-(int64_t)sign);
    x[0] += sign;
    hb_renorm(x);
}

HBDEV void hb_fp_sub(uint64_t d[2], const uint64_t x[2], const uint64_t y[2])
{
    uint64_t yn[2];
    hb_copy_cneg(yn, y, 1);
    d[0] = x[0] + yn[0];
    d[1] = x[1] + yn[1];
}

HBDEV void hb_sub_from_threehalves(uint64_t x[2])
{
    hb_cneg(x, 1);
    x[1] += 3ULL << 27;
    hb_renorm(x);
}

HBDEV void hb_newton_invsqrt(uint64_t inv[2], const uint64_t xhalf[2])
{
    uint64_t tmp[2], tmp2[2];
    const uint64_t sc[2] = {HB_SC0, HB_SC1};
    const uint64_t st[2] = {HB_ST0, HB_ST1};
    hb_fp_mul(tmp, xhalf, sc);
    hb_fp_sub(inv, st, tmp);
    for (int i = 0; i < 6; i++) {
        uint64_t z[2];
        hb_fixpoint_square(tmp, inv[0], inv[1]);
        hb_fp_mul(tmp2, xhalf, tmp);
        hb_sub_from_threehalves(tmp2);
        /* fixpoint_unsigned_signed_mul(invsqrtx, tmp2) */
        {
            uint8_t sg = (uint8_t)((tmp2[1] >> 63) & 1);
            uint64_t a[2];
            hb_copy_cneg(a, tmp2, sg);
            hb_fp_mul(z, a, inv);
            hb_copy_cneg(inv, z, sg);
        }
    }
}

HBDEV void hb_mul_high(uint64_t xy[2], const uint64_t x[2], uint64_t y)
{
    uint64_t tmp[2];
    hb_mul48(xy, x[0], y);
    hb_mul48(tmp, x[1], y);
    xy[1] += tmp[0];
    xy[0] += 1ULL << 27;
    xy[0] >>= 28;
    xy[0] += (xy[1] << 20) & HB_M48;
    xy[1] >>= 28;
    xy[1] += tmp[1] << 20;
    hb_renorm(xy);
}

/* polyfix.c's AVX _mul_rnd13 / __mr13.  NOT fixpoint_mul_rnd13. */
HBDEV int32_t hb_mul_rnd13(uint64_t smp, const uint32_t is[3], uint8_t sign)
{
    uint64_t s0 = smp & 0xffffffffULL;
    uint64_t s1 = (smp >> 32) & 0xffffffffULL;
    uint64_t t0 = s0 * is[0], t1 = s1 * is[0];
    uint64_t t2 = s0 * is[1], t3 = s1 * is[1];
    uint64_t t4 = s0 * is[2], t5 = s1 * is[2];
    uint64_t a = t0 >> 46;
    a += t2;
    a += 2ULL;
    a >>= 2;
    a += t1;
    a += 1ULL << 27;
    a >>= 28;
    a += t4;
    a >>= 2;
    a += t3;
    a >>= 30;
    a += t5;
    a += 1ULL << 30;
    a >>= 31;
    int32_t v = (int32_t)(uint32_t)a;
    return sign ? -v : v;
}

HBDEV void hb_invsqrt_limbs(uint32_t is[3], const uint64_t inv[2])
{
    const uint32_t M30 = (1u << 30) - 1;
    is[0] = (uint32_t)(inv[0] & M30);
    is[1] = (uint32_t)(((inv[0] >> 30) | (inv[1] << 18)) & M30);
    is[2] = (uint32_t)((inv[1] >> 12) & M30);
}

/* ======================= polyfix_round (component C) ===================== */
/* polyfix.c polyfix_round, AVX2 form:
 *   t  = b + (b<0 ? -LN+1 : 0) + LN/2
 *   a  = t >> 13                        (arithmetic)
 *   a += (b < 0) && ((t & (LN-1)) != 0)
 * NOTE the low-bit test is on t, the ADJUSTED value -- not on b. */
HBDEV int32_t hb_round1(int32_t b)
{
    int32_t adj = (b >> 31) & (-HB_LN + 1);
    int32_t t = b + adj + (HB_LN / 2);
    int32_t a = t >> 13;
    int32_t neg = (int32_t)((uint32_t)b >> 31);
#ifdef HB_NEGCTL_ROUND_NOFIX
    /* NEGATIVE CONTROL: drop the negative-side correction. */
    return a;
#else
    int32_t lowz = ((t & (HB_LN - 1)) == 0) ? 1 : 0;
    return a + (neg & (1 - lowz));
#endif
}

HBDEV void hb_poly_round(int32_t *a, const int32_t *b)
{
    for (int i = 0; i < HB_N; i++) a[i] = hb_round1(b[i]);
}

/* polyfixveclk_sqnorm2: plain sum of squares in uint64 (the AVX form squares
 * the two 32-bit halves of each 64-bit lane separately, which is the same). */
HBDEV uint64_t hb_sqnorm2(const int32_t *y, int npoly)
{
    uint64_t s = 0;
    for (int i = 0; i < npoly * HB_N; i++) {
        int64_t c = (int64_t)y[i];
        s += (uint64_t)(c * c);
    }
    return s;
}

/* ====================== sample_gauss (scalar refill) ===================== */
/* Returns coefficients produced; updates sqsum.  Mirrors sampler.c exactly,
 * including the early return when fewer than 17 bytes remain. */
HBDEV int hb_sample_gauss(uint64_t *r, uint64_t sqsum[2], const uint8_t *buf,
                          int buflen, int len, int dont_write_last)
{
    int bytecnt = buflen, coefcnt = 0;
    const uint8_t *pos = buf;
    while (coefcnt < len) {
        if (bytecnt < HB_GRB) {
            hb_renorm(sqsum);
            return coefcnt;
        }
        uint64_t sqr[2], dummy, val;
        int accepted;
        if (dont_write_last && coefcnt == len - 1)
            accepted = hb_cand_scalar(&dummy, sqr, pos);
        else {
            accepted = hb_cand_scalar(&val, sqr, pos);
            if (accepted) r[coefcnt] = val;
            /* the reference always writes *r; only accepted ones survive
               because coefcnt does not advance otherwise.  Writing only on
               accept is observationally identical. */
        }
        coefcnt += accepted;
        pos += HB_GRB;
        bytecnt -= HB_GRB;
        sqsum[0] += sqr[0] & (uint64_t)(-(int64_t)accepted);
        sqsum[1] += sqr[1] & (uint64_t)(-(int64_t)accepted);
    }
    hb_renorm(sqsum);
    return len;
}

/* ================= sample_gauss_N_4x, one lane at a time ================= */
/* Each of the four AVX lanes is an independent SHAKE256(seed || nonce_le16)
 * stream: shake256x4 is four independent permutations, and the 8-byte
 * interleave in `outbuf` maps lane l's logical byte j to index
 *     32*(j/8) + 8*l + (j%8).
 *
 * hb_quirk_src(): the reference carries `bytecnt` (= 2) leftover bytes into
 * the refill buffer by reading outbuf.coeffs[2 + 278*17 + 32 + 8*l] linearly,
 * which under the interleave is NOT lane l's own bytes 4758..4759.  Decoding
 * index p -> (lane = (p%32)/8, logical byte = 8*(p/32) + p%8):
 *     lane 0 <- lane 3 bytes 1184,1185
 *     lane 1 <- lane 0 bytes 1192,1193
 *     lane 2 <- lane 1 bytes 1192,1193
 *     lane 3 <- lane 2 bytes 1192,1193
 * Only reached when that lane needs a refill (~20% of polynomials), but those
 * two bytes are rand[0..1] of the first refill candidate, i.e. the CDT draw.
 */
HBDEV void hb_quirk_src(int lane, int *src_lane, int *src_byte)
{
#ifdef HB_NEGCTL_QUIRK_OWN_LANE
    /* NEGATIVE CONTROL: the "obviously intended" reading -- lane l carries its
     * OWN last two bytes.  Must make the sample_gauss_N_4x KAT FAIL, otherwise
     * the KAT has no power over this quirk and the claim is worthless. */
    *src_lane = lane;
    *src_byte = 4758;
#else
    int p = 4760 + 8 * lane;
    *src_lane = (p % 32) / 8;
    *src_byte = 8 * (p / 32) + (p % 8);
#endif
}

/* A forward-only, never-re-squeezing window over one lane's SHAKE256 stream.
 * Two blocks are kept resident so a 17-byte candidate may straddle a boundary.
 * Re-squeezing would be a correctness bug, not just a slowdown: the reference
 * squeezes exactly 35 blocks in the main phase and continues from block 35 in
 * the refill loop, so the block counter must be shared between the two. */
typedef struct {
    uint64_t st[25];
    uint8_t buf[2 * HB_RATE];
    int base; /* logical offset of buf[0] */
    int have; /* blocks resident: 0, 1 or 2 */
} hb_stream;

HBFUN void hb_str_init(hb_stream *s, const uint8_t seed[HB_CRHBYTES],
                       uint16_t nonce)
{
    uint8_t sb[HB_CRHBYTES + 2];
    for (int i = 0; i < HB_CRHBYTES; i++) sb[i] = seed[i];
    sb[HB_CRHBYTES] = (uint8_t)nonce;
    sb[HB_CRHBYTES + 1] = (uint8_t)(nonce >> 8);
    hb_shake256_absorb_once(s->st, sb, HB_CRHBYTES + 2);
    s->base = 0;
    s->have = 0;
}

HBFUN void hb_str_read(hb_stream *s, uint8_t *out, int p, int n)
{
    while (p + n > s->base + HB_RATE * s->have) {
        if (s->have < 2) {
            hb_shake256_squeezeblock(s->st, s->buf + HB_RATE * s->have);
            s->have++;
        } else {
            for (int i = 0; i < HB_RATE; i++) s->buf[i] = s->buf[HB_RATE + i];
            s->base += HB_RATE;
            s->have = 1;
        }
    }
    for (int i = 0; i < n; i++) out[i] = s->buf[p - s->base + i];
}

/* Fill `out` with `n` bytes of the (seed,nonce) stream at logical offset off. */
HBFUN void hb_stream_at(uint8_t *out, int n, const uint8_t seed[HB_CRHBYTES],
                        uint16_t nonce, int off)
{
    hb_stream s;
    hb_str_init(&s, seed, nonce);
    hb_str_read(&s, out, off, n);
}

/* One lane of sample_gauss_N_4x.
 *   r      : output samples, capacity len - len%N
 *   signs  : output sign bytes, signlen bytes (the reference uses len0/8 for
 *            ALL FOUR lanes; pass that value in)
 *   sqsum  : accumulated, NOT reset
 *   quirk  : the two leftover bytes for this lane (see hb_quirk_src)
 * Returns the number of coefficients accounted for (ctr). */
#define HB_MAINBLKS 35 /* POLY_HYPERBALL_NBLOCKS_4X */
#define HB_REFILL_POS (HB_MAINBLKS * HB_RATE) /* 4760 */

HBFUN int hb_gauss_lane(uint64_t *r, uint8_t *signs, int signlen,
                        uint64_t sqsum[2], const uint8_t seed[HB_CRHBYTES],
                        uint16_t nonce, int len, uint16_t src_nonce,
                        int src_byte, int *refilled)
{
    hb_stream s;
    uint8_t rnd[HB_GRB];
    hb_str_init(&s, seed, nonce);

    for (int i = 0; i < signlen; i++) hb_str_read(&s, signs + i, i, 1);

    int wcap = len - len % HB_N; /* move_to_mem_4x's write cap */
    int ctr = 0;                 /* move_to_mem_4x's own counter */
    int remaining = len;         /* sum_sqr_4x's countdown */

    for (int i = 0; i < HB_NG; i++) {
        hb_str_read(&s, rnd, 32 + HB_GRB * i, HB_GRB);
        uint64_t val, sqr[2];
        int acc = hb_cand_x4(&val, sqr, rnd);
        int contribute = acc && (remaining > 0);
        remaining -= acc;
        if (contribute) {
            sqsum[0] += sqr[0];
            sqsum[1] += sqr[1];
        }
        if (ctr < wcap) {
            r[ctr] = val; /* the reference stores unconditionally, then
                             advances only on accept */
            ctr += acc;
        }
    }
    hb_renorm(sqsum);

    /* ctr0 = len.arr>0 ? len - len.arr : len   (the reference's convention) */
    int done = (remaining > 0) ? (len - remaining) : len;
    if (refilled) *refilled = (done < len);
    if (done >= len) return len;

    /* ---- refill: scalar sample_gauss over 2 leftover + 136k fresh bytes ---
     * The stream continues at block 35; hb_stream never re-squeezes, so the
     * block counter is automatically shared with the main phase. */
    uint8_t rb[HB_RATE * 2 + 8], quirk[2];
    hb_stream_at(quirk, 2, seed, src_nonce, src_byte); /* lazy: ~20% of polys */
    int bytecnt = 2, pos = HB_REFILL_POS;
    rb[0] = quirk[0];
    rb[1] = quirk[1];
    int dwl = len % HB_N;
    while (done < len) {
        hb_str_read(&s, rb + bytecnt, pos, HB_RATE);
        pos += HB_RATE;
        bytecnt += HB_RATE;
        int got = hb_sample_gauss(r + done, sqsum, rb, bytecnt, len - done,
                                  dwl);
        done += got;
        if (done < len) {
            int offset = (bytecnt / HB_GRB) * HB_GRB;
            int rem = bytecnt - offset;
            for (int i = 0; i < rem; i++) rb[i] = rb[i + offset];
            bytecnt = rem;
        }
    }
    return done;
}

/* ================= polyfixveclk_sample_hyperball (K=4, L=7) ==============
 * y1 : L*N int32, y2 : K*N int32, b : 1 byte branch bit.
 * `samples` (N*(L+K) uint64) and `signs` (N*(L+K)/8 bytes) are caller-provided
 * scratch -- 22.5 kB per in-flight signature, far too big for registers or
 * shared memory, so on the GPU it lives in global memory.
 * Returns the updated nonce. */
HBFUN uint16_t hb_sample_hyperball(int32_t *y1, int32_t *y2, uint8_t *b,
                                   const uint8_t seed[HB_CRHBYTES],
                                   uint16_t nonce, uint64_t *samples,
                                   uint8_t *signs)
{
    uint16_t ni = nonce;
    uint64_t sqsum[2], invsqrt[2];

    for (;;) {
        sqsum[0] = 0;
        sqsum[1] = 0;

        /* three sample_gauss_N_4x groups, K=4 && L=7 branch of polyfix.c */
        for (int g = 0; g < 3; g++) {
            uint16_t gn[4];
            int glen[4], gpoly[4];
            if (g == 0) {
                gn[0] = ni; gn[1] = ni + 1; gn[2] = ni + 2; gn[3] = ni + 3;
                glen[0] = HB_N + 1; glen[1] = HB_N + 1;
                glen[2] = HB_N; glen[3] = HB_N;
                gpoly[0] = 0; gpoly[1] = 1; gpoly[2] = 2; gpoly[3] = 3;
            } else if (g == 1) {
                gn[0] = ni + 4; gn[1] = ni + 5; gn[2] = ni + 6; gn[3] = ni + 7;
                glen[0] = glen[1] = glen[2] = glen[3] = HB_N;
                gpoly[0] = 4; gpoly[1] = 5; gpoly[2] = 6; gpoly[3] = 7;
            } else {
                gn[0] = ni + 8; gn[1] = ni + 9; gn[2] = ni + 10; gn[3] = ni;
                glen[0] = glen[1] = glen[2] = HB_N;
                glen[3] = 0; /* dummy lane: r=NULL, signs aliased to poly 0 */
                gpoly[0] = 8; gpoly[1] = 9; gpoly[2] = 10; gpoly[3] = 0;
            }
            int signlen = glen[0] / 8; /* the reference uses len0/8 for all 4 */
            for (int l = 0; l < 4; l++) {
                if (glen[l] == 0) continue; /* lane 3 of group 2 writes only
                                               signs, and with nonce == ni
                                               those bytes are already there */
                int sl, sb;
                hb_quirk_src(l, &sl, &sb);
                hb_gauss_lane(samples + (size_t)gpoly[l] * HB_N,
                              signs + (size_t)gpoly[l] * (HB_N / 8), signlen,
                              sqsum, seed, gn[l], glen[l], gn[sl], sb, 0);
            }
        }
        ni += HB_KL;

        /* halve sqsum, then 1/sqrt */
        sqsum[0] += 1;
        sqsum[0] >>= 1;
        sqsum[0] += (sqsum[1] & 1) << 47;
        sqsum[1] >>= 1;
        sqsum[1] += sqsum[0] >> 48;
        sqsum[0] &= HB_M48;
        hb_newton_invsqrt(invsqrt, sqsum);
        hb_mul_high(sqsum, invsqrt, HB_MULHIGH_Y);

        uint32_t is[3];
        hb_invsqrt_limbs(is, sqsum);
        for (int i = 0; i < HB_KL; i++) {
            int32_t *dst = (i < HB_L) ? (y1 + (size_t)i * HB_N)
                                      : (y2 + (size_t)(i - HB_L) * HB_N);
            const uint64_t *sp = samples + (size_t)i * HB_N;
            const uint8_t *sg = signs + (size_t)i * (HB_N / 8);
            for (int j = 0; j < HB_N; j++)
                dst[j] = hb_mul_rnd13(sp[j], is, (uint8_t)((sg[j / 8] >> (j % 8)) & 1));
        }

        uint64_t nrm = hb_sqnorm2(y1, HB_L) + hb_sqnorm2(y2, HB_K);
        if (nrm <= HB_B0SQ_LN2) break;
    }

    {
        uint8_t tmp[HB_CRHBYTES + 2];
        uint64_t st[25];
        uint8_t blk[HB_RATE];
        for (int i = 0; i < HB_CRHBYTES; i++) tmp[i] = seed[i];
        tmp[HB_CRHBYTES + 0] = (uint8_t)ni;
        tmp[HB_CRHBYTES + 1] = (uint8_t)(ni >> 8);
        hb_shake256_absorb_once(st, tmp, HB_CRHBYTES + 2);
        hb_shake256_squeezeblock(st, blk);
        *b = blk[0];
    }
    return ni;
}

#endif /* HB_SAMPLER_CUH */
