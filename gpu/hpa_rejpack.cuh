/**
 * hpa_rejpack.cuh -- the rejection tests and the pack_sig size gate,
 *                     HAETAE-260 (HAETAE_MODE=5, K=4, L=7, N=256).
 *
 * This file owns the last three things between an attempt and an emitted
 * record:
 *
 *   G. polyfix arithmetic + polyfixveclk_sqnorm2 + reject1 / reject2
 *      (ref/polyfix.c, ref/polyvec.c)
 *   H. poly_highbits / poly_lowbits / poly_compose   (ref/poly.c)
 *   I. encode_h / encode_hb_z1 SIZES and the pack_sig accept decision
 *      (ref/encoding.c, ref/rans_byte.h, ref/packing.c)
 *
 * `ref/` is third_party/haetae-ref/HAETAE5/avx2, the tree
 * scripts/fetch_reference.sh fetches from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).
 *
 * WHY pack_sig IS ON THE HOT PATH EVEN THOUGH ITS BYTES ARE NOT IN THE RECORD
 * ---------------------------------------------------------------------------
 * The record is z1rnd | pub_z2 | c | bdiag; none of it is the packed signature.
 * It is tempting to conclude that the rANS coder can be skipped. It cannot.
 * `pack_sig` returns 1 ("too big") when either encoder bails or when a size
 * falls outside its one-byte offset window, and the signer's response is
 * `goto reject` -- a whole new hyperball draw. So the encoded SIZE is part of
 * the accept/reject decision. Get it wrong and the GPU accepts a different
 * subset of attempts than the CPU, and from that message onward the two record
 * streams are different signatures of the same message. Not "statistically
 * similar" -- different.
 *
 * THE SIZE IS COMPUTED WITHOUT AN OUTPUT BUFFER, AND THAT IS EXACT
 * ---------------------------------------------------------------------------
 * rANS writes its bytes backwards from the end of a scratch buffer, but the
 * encoder STATE never depends on the bytes already emitted -- only on how many.
 * RansEncPutSymbol renormalises by shifting bytes out of x until x < x_max;
 * which bytes leave is irrelevant to the next state. So tracking a single
 * counter `pos` (bytes emitted so far) reproduces:
 *   - the final size            = pos + 4 (the flush)
 *   - the "at least 4 bytes of headroom" bail, `ptr < encoding + 4`, which is
 *     literally `size - pos < 4`.
 * That is a data-structure change, not a semantic one, and the KAT compares
 * against the reference's actual uint16_t return values, not against this
 * argument.
 *
 * THREE REFERENCE QUIRKS REPRODUCED DELIBERATELY (do not "fix" these)
 * ---------------------------------------------------------------------------
 * 1. encode_h compares in UNSIGNED 32-bit: `uint32_t tmp = h[i-1]` and then
 *    `H_CUT < tmp && tmp <= H_CUT + OFFSET_H`. A negative h would wrap to a
 *    huge unsigned and take the *other* branch. h comes out of
 *    polyveck_caddDQ2ALPHA so it is in [0, DQ2ALPHA-1] = [0, 503] and this is
 *    unreachable, but the unsigned type is transcribed anyway.
 * 2. encode_hb_z1 compares in SIGNED 32-bit (`int32_t tmp`, `tmp < 0`), which
 *    is a genuinely reachable rejection: hb_z1 is (z1rnd + 128) >> 8 and a
 *    large response coefficient leaves the 19-symbol alphabet.
 * 3. pack_sig calls encode_hb_z1 FIRST and encode_h second, then tests both.
 *    Both always run, so for the boolean the order is immaterial -- but the
 *    order is kept so the code reads against the source.
 *
 * Compiles as __device__ code under nvcc and as plain C under gcc (host
 * emulation for the KAT), from this single source, so a host/device divergence
 * is structurally impossible.
 */
#ifndef HPA_REJPACK_CUH
#define HPA_REJPACK_CUH

#include <stdint.h>

#include "hpa_rans_tables.h"

#ifdef __CUDACC__
#define RP_FN __device__ __forceinline__
#define RP_TAB __device__ __constant__
#else
#define RP_FN static inline
#define RP_TAB static const
#endif

#define RP_N 256
#define RP_K 4
#define RP_L 7
#define RP_LN 8192 /* 1 << 13 */

/* params.h at HAETAE_MODE=5: B0 = 22343.66, B1 = 22334.95, and
 *   B0SQ = (uint64_t)(B0*B0)   B1SQ = (uint64_t)(B1*B1)
 * are TRUNCATED casts of a double product, so they are NOT (round(B0))^2 and
 * must not be re-derived by hand -- an early draft of this file used values
 * from a plan document that quoted B0 to more digits than params.h has, and
 * got both constants wrong by ~400. The values below were printed from a
 * program that includes params.h, and hpa_rejpack_selftest re-asserts them
 * against params.h on every build. */
#define RP_B0SQ 499239142ULL
#define RP_B1SQ 498849991ULL
#define RP_B0SQ_LN2 (RP_B0SQ * (uint64_t)RP_LN * (uint64_t)RP_LN)
#define RP_B1SQ_LN2 (RP_B1SQ * (uint64_t)RP_LN * (uint64_t)RP_LN)

/* ============================ G. polyfix arithmetic ====================== */

/* polyfix_add: c = a + (b << 13). LN = 1<<13 is hardcoded in the reference
 * behind an #error, so the shift count is a constant there too. */
RP_FN void rp_polyfix_add(int32_t *c, const int32_t *a, const int32_t *b,
                          int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        c[i] = (int32_t)((uint32_t)a[i] + ((uint32_t)b[i] << 13));
}

/* polyfixfix_sub: plain 32-bit wrapping subtract (vpsubd), no reduction. */
RP_FN void rp_polyfixfix_sub(int32_t *c, const int32_t *a, const int32_t *b,
                             int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        c[i] = (int32_t)((uint32_t)a[i] - (uint32_t)b[i]);
}

/* polyfixvec{l,k}_double: b = 2*a, written coefficient-wise in the reference
 * (not an intrinsic), so plain 32-bit wraparound. */
RP_FN void rp_polyfix_double(int32_t *b, const int32_t *a, int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        b[i] = (int32_t)(2u * (uint32_t)a[i]);
}

/* polyvec{l,k}_cneg: v *= (1 - 2*b), i.e. negate iff b. vpmulld, so wrapping. */
RP_FN void rp_polyvec_cneg(int32_t *v, uint8_t b, int npoly)
{
    const uint32_t f = (uint32_t)(int32_t)(1 - 2 * (int32_t)b);
    for (int i = 0; i < npoly * RP_N; i++)
        v[i] = (int32_t)((uint32_t)v[i] * f);
}

/* polyveck_double (the INTEGER one in polyvec.c, vpaddd with itself). */
RP_FN void rp_polyveck_double(int32_t *v, int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        v[i] = (int32_t)((uint32_t)v[i] + (uint32_t)v[i]);
}

RP_FN void rp_poly_add(int32_t *c, const int32_t *a, const int32_t *b,
                       int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        c[i] = (int32_t)((uint32_t)a[i] + (uint32_t)b[i]);
}

RP_FN void rp_poly_sub(int32_t *c, const int32_t *a, const int32_t *b,
                       int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        c[i] = (int32_t)((uint32_t)a[i] - (uint32_t)b[i]);
}

/* polyfixveclk_sqnorm2.
 *
 * The AVX2 form squares the two 32-bit halves of every 64-bit lane separately
 * (vpmuldq on the lane, and on the lane >> 32) and accumulates in 64 bits.
 * Since a polyfix is an array of int32 and _mm256_mul_epi32 sign-extends the
 * low dword of each lane, that is exactly "sum of (int64)c * c over all int32
 * coefficients". The 64-bit adds wrap, which is reproduced by using uint64.
 *
 * Written as one flat loop over npoly*N int32 rather than as a lane simulation
 * because the lane order only permutes the summands of a wrapping uint64 sum,
 * which is associative and commutative. */
RP_FN uint64_t rp_sqnorm2(const int32_t *y, int npoly)
{
    uint64_t s = 0;
    for (int i = 0; i < npoly * RP_N; i++) {
        int64_t c = (int64_t)y[i];
        s += (uint64_t)(c * c);
    }
    return s;
}

/* reject1 = (B1SQ*LN*LN - sqnorm2(z1,z2)) >> 63, i.e. "the response is too
 * long". reject2 = (sqnorm2(z1tmp,z2tmp) - B0SQ*LN*LN) >> 63 gated by bit 1 of
 * the branch byte -- note the OPPOSITE subtraction order, so it fires when the
 * mirrored point is INSIDE the ball. Both are borrow-bit tests on unsigned
 * 64-bit arithmetic; the sign of the mathematical difference is what is meant,
 * and the wrapping is what is written. */
RP_FN uint64_t rp_reject1(uint64_t sq_z)
{
    return ((RP_B1SQ_LN2 - sq_z) >> 63) & 1u;
}

RP_FN uint64_t rp_reject2(uint64_t sq_ztmp, uint8_t b)
{
    uint64_t r = ((sq_ztmp - RP_B0SQ_LN2) >> 63) & 1u;
    return r & (uint64_t)((b & 0x2) >> 1);
}

/* ======================= H. z1 decomposition (alpha = 256) =============== */
/* poly.c decomp_data_avx = {255, 128, 1, 256}; these are literals in the
 * reference and are NOT ALPHA_HINT (which is 256 here too, by coincidence --
 * at MODE 2/3 ALPHA_HINT is 512 while these stay 256). */

RP_FN void rp_poly_highbits(int32_t *a2, const int32_t *a, int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        a2[i] = (int32_t)((uint32_t)a[i] + 128u) >> 8; /* arithmetic srai 8 */
}

RP_FN void rp_poly_lowbits(int32_t *a1, const int32_t *a, int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++) {
        int32_t lb = (int32_t)((uint32_t)a[i] & 255u);
        int32_t center = (int32_t)(128u - (uint32_t)(lb + 1));
        center = (center >> 31) & 256;
        a1[i] = lb - center;
    }
}

RP_FN void rp_poly_compose(int32_t *a, const int32_t *ha, const int32_t *la,
                           int npoly)
{
    for (int i = 0; i < npoly * RP_N; i++)
        a[i] = (int32_t)(((uint32_t)ha[i] << 8) + (uint32_t)la[i]);
}

/* ============================ I. rANS sizes ============================== */

#ifdef __CUDACC__
/* __constant__ copies; the host copies stay available for the C build and for
 * the launcher to upload from. 33 + 19 symbols = 624 bytes, well inside the
 * 64 kB constant bank, and every thread reads the same entry pattern. */
__device__ __constant__ hpa_rans_sym rp_esyms_h_d[HPA_M_H];
__device__ __constant__ hpa_rans_sym rp_esyms_hb_z1_d[HPA_M_HB_Z1];
#define RP_ESYM_H rp_esyms_h_d
#define RP_ESYM_HB rp_esyms_hb_z1_d
#else
#define RP_ESYM_H hpa_esyms_h
#define RP_ESYM_HB hpa_esyms_hb_z1
#endif

/* RansEncPutSymbol, byte-count-only. Returns the updated state; *pos is the
 * running count of emitted bytes. */
RP_FN uint32_t rp_rans_put(uint32_t x, const hpa_rans_sym *s, int *pos)
{
    uint32_t x_max = s->x_max;
    if (x >= x_max) {
        do {
            (*pos)++;
            x >>= 8;
        } while (x >= x_max);
    }
    uint32_t q = (uint32_t)(((uint64_t)x * (uint64_t)s->rcp_freq) >> 32) >>
                 s->rcp_shift;
    return x + s->bias + q * (uint32_t)s->cmpl_freq;
}

/* encode_h: returns the encoded size, or 0 on the reference's two bail-outs. */
RP_FN uint32_t rp_encode_h_size(const int32_t *h)
{
    const int size_h = RP_N * RP_K; /* 1024 */
    uint32_t rans = HPA_RANS_BYTE_L;
    int pos = 0;

    for (int i = size_h; i > 0; i--) {
        uint32_t tmp = (uint32_t)h[i - 1];
        if ((uint32_t)HPA_H_CUT < tmp &&
            tmp <= (uint32_t)(HPA_H_CUT + HPA_OFFSET_H))
            return 0;
        tmp = (tmp > (uint32_t)(HPA_H_CUT + HPA_OFFSET_H))
                  ? tmp - (uint32_t)HPA_OFFSET_H
                  : tmp;
        uint8_t s = (uint8_t)tmp;
        /* The reference indexes esyms_h[s] with no bound check. s is in
         * [0, M_H) for every h the signer can produce (h in [0,503] after
         * caddDQ2ALPHA), which the KAT's measured range confirms. A GPU
         * out-of-bounds __constant__ read is not a trap but it would be a
         * silent wrong answer, so clamp -- and make the clamp observable
         * rather than silent by returning 0 (= reject), which can only ever
         * differ from the reference on an input the reference itself has
         * undefined behaviour on. */
        if (s >= (uint8_t)HPA_M_H) return 0;
        rans = rp_rans_put(rans, &RP_ESYM_H[s], &pos);
        if (size_h - pos < 4) return 0;
    }
    pos += 4; /* RansEncFlush writes exactly 4 bytes */
    return (uint32_t)pos;
}

RP_FN uint32_t rp_encode_hb_z1_size(const int32_t *hb_z1)
{
    const int size_hb = RP_N * RP_L; /* 1792 */
    uint32_t rans = HPA_RANS_BYTE_L;
    int pos = 0;

    for (int i = size_hb; i > 0; i--) {
        int32_t tmp = hb_z1[i - 1] + HPA_OFFSET_HB_Z1;
        if (tmp < 0 || HPA_M_HB_Z1 <= tmp) return 0;
        rans = rp_rans_put(rans, &RP_ESYM_HB[tmp], &pos);
        if (size_hb - pos < 4) return 0;
    }
    pos += 4;
    return (uint32_t)pos;
}

/* pack_sig, decision only. Returns 1 == "too big" == reject, like the
 * reference. `out_sizes` is for the KAT; pass NULL in the signer. */
RP_FN int rp_pack_sig_reject(const int32_t *hb_z1, const int32_t *h,
                             uint32_t *out_sizes)
{
    uint32_t size_hb = rp_encode_hb_z1_size(hb_z1);
    uint32_t size_h = rp_encode_h_size(h);

    if (out_sizes) {
        out_sizes[0] = size_hb;
        out_sizes[1] = size_h;
    }

    if (size_h == 0 || size_hb == 0) return 1;
    if (size_h < (uint32_t)HPA_BASE_ENC_H ||
        size_hb < (uint32_t)HPA_BASE_ENC_HB_Z1 ||
        size_h > (uint32_t)(HPA_BASE_ENC_H + 255) ||
        size_hb > (uint32_t)(HPA_BASE_ENC_HB_Z1 + 255))
        return 1;
    /* SEEDBYTES + L*N + 2 + size_hb + size_h > HAETAE_CRYPTO_BYTES */
    if (32u + (uint32_t)(RP_L * RP_N) + 2u + size_hb + size_h >
        (uint32_t)HPA_CRYPTO_BYTES)
        return 1;
    return 0;
}

#endif /* HPA_REJPACK_CUH */
