/* hpa_ntt.cuh -- HAETAE-260 (HAETAE_MODE=5) NTT layer for CUDA.
 *
 * PROVENANCE.  `ref/` below is third_party/haetae-ref/HAETAE5/avx2, the tree
 * scripts/fetch_reference.sh fetches from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).  HAETAE_MODE 5 is set by that directory's
 * config.h, not by -D.
 *
 *   hpa_ntt              == ntt_avx            (ref/ntt.S)
 *   hpa_invntt_tomont    == invntt_avx         (ref/invntt.S)
 *   hpa_nttunpack        == nttunpack_avx      (ref/shuffle.S)
 *   hpa_pointwise        == pointwise_avx      (ref/pointwise.S)
 *   hpa_pointwise_acc    == pointwise_acc_avx  (idem, the K x L matrix-vector row)
 *
 * DERIVATIVE WORK.  This file is a derivative work of that reference tree: a
 * hand transcription of its NTT layer, written to be bit-exact against it.  It
 * is the authors' own code under the MIT licence in ../LICENSE and carries no
 * upstream source text; the two generated headers that do carry upstream
 * tables are named in ../THIRD_PARTY_NOTICES.md.  It implements HAETAE-260
 * only.  What is tested is agreement with the reference's own compiled
 * routines on the KAT stream (kat_ntt_gen links them and its return values are
 * the expected values), and above that byte-identity with our CPU collector on
 * the record stream.  No signature produced through this file is checked by
 * the reference verifier.
 *
 * BIT-EXACTNESS STRATEGY.  These are not "a mathematically equivalent NTT".
 * The reference leaves coefficients unreduced (they grow to ~8Q, and nothing in
 * the signer reduces them before the pointwise product), so two mathematically
 * equivalent evaluation orders produce DIFFERENT int32 words, and the collector
 * record is defined by the words.  This file therefore follows the AVX2
 * instruction stream step for step: one `hpa_ymm` == one ymm
 * register (8 x int32), one helper == one instruction, same order, same
 * clobbers.  Every arithmetic step is done in uint32 so the wraparound of
 * vpaddd/vpsubd is defined rather than UB, and vpmuldq is the exact signed
 * 32x32->64 of the EVEN dwords, which is what makes the odd/even lane dance in
 * the reference (vmovshdup / vpblendd $0xAA) meaningful.
 *
 * Three notes on that correspondence, each verified against the source:
 *
 *  1. AT&T operand order is reversed.  `vpsubd %ymmA,%ymmB,%ymmC` is C = B - A;
 *     `vpblendd $imm,%ymmA,%ymmB,%ymmC` is C = blend(src1=B, src2=A) taking A
 *     where the imm bit is set.  ym_sub()/ym_blend() below follow the Intel
 *     (dst, src1, src2) convention, so the call sites read swapped w.r.t. .S.
 *
 *  2. `shuffle2` clobbers its r0 input (vpsrlq $32 in place).  Every one of the
 *     nine call sites in ntt.S / invntt.S / shuffle.S has that register dead or
 *     immediately rewritten -- checked one by one -- so the macro here, which
 *     snapshots the inputs first and only writes r2/r3, is equivalent.
 *
 *  3. vmovshdup and vpsrlq $32 are interchangeable as a vpmuldq *source*
 *     (vpmuldq only looks at the low dword of each qword) and as a vpblendd
 *     *even-lane* source; the reference uses both spellings for the same job.
 *     They are NOT interchangeable in general, so each site follows the
 *     instruction actually written.
 *
 * Butterfly semantics, derived and then confirmed by KAT:
 *     forward (ntt.S):    t = mont_reduce(zeta * h);  h' = l - t;  l' = l + t
 *     inverse (invntt.S): t = h - l;  l' = l + h;  h' = mont_reduce(zeta * t)
 * with mont_reduce(a) = (a - (int32)(a*QINV) * Q) >> 32, and the per-coefficient
 * zeta taken index-matched from the loaded twiddle vector (broadcast at levels
 * 0-4, per-lane at 5-7).  The code below does not USE that derivation -- it
 * follows the instruction stream -- the derivation is only here to make review
 * possible.
 */
#ifndef HPA_NTT_CUH
#define HPA_NTT_CUH

#include <stdint.h>
#include "hpa_ntt_consts.h"

#ifndef HPA_N
#define HPA_N 256
#endif
#ifndef HPA_L
#define HPA_L 7 /* HAETAE_MODE=5 */
#endif

#if defined(__CUDACC__)
#define HPA_HD __host__ __device__
#define HPA_HDI __host__ __device__ __forceinline__
#else
#define HPA_HD static
#define HPA_HDI static inline
#endif

/* ---------------------------------------------------------------- twiddles */
#if defined(__CUDACC__)
static __constant__ int32_t hpa_qdata_dev[HPA_QDATA_WORDS] = HPA_QDATA_INIT;
#endif
static const int32_t hpa_qdata_host[HPA_QDATA_WORDS] = HPA_QDATA_INIT;

HPA_HDI const int32_t *hpa_qd(void)
{
#if defined(__CUDA_ARCH__)
    return hpa_qdata_dev;
#else
    return hpa_qdata_host;
#endif
}

/* ------------------------------------------------------- one ymm register */
typedef struct {
    uint32_t d[8];
} hpa_ymm;

HPA_HDI hpa_ymm ym_ld(const int32_t *p)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 8; i++)
        r.d[i] = (uint32_t)p[i];
    return r;
}

HPA_HDI void ym_st(int32_t *p, hpa_ymm a)
{
#pragma unroll
    for (int i = 0; i < 8; i++)
        p[i] = (int32_t)a.d[i];
}

/* vpbroadcastd */
HPA_HDI hpa_ymm ym_bcast(int32_t v)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 8; i++)
        r.d[i] = (uint32_t)v;
    return r;
}

/* vpmuldq: per 64-bit lane, sign-extended low dwords multiplied to 64 bits */
HPA_HDI hpa_ymm ym_pmuldq(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int64_t p = (int64_t)(int32_t)a.d[2 * j] * (int64_t)(int32_t)b.d[2 * j];
        uint64_t u = (uint64_t)p;
        r.d[2 * j] = (uint32_t)u;
        r.d[2 * j + 1] = (uint32_t)(u >> 32);
    }
    return r;
}

/* vmovshdup: odd dwords duplicated down */
HPA_HDI hpa_ymm ym_movshdup(hpa_ymm a)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        r.d[2 * j] = a.d[2 * j + 1];
        r.d[2 * j + 1] = a.d[2 * j + 1];
    }
    return r;
}

/* vmovsldup: even dwords duplicated up */
HPA_HDI hpa_ymm ym_movsldup(hpa_ymm a)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        r.d[2 * j] = a.d[2 * j];
        r.d[2 * j + 1] = a.d[2 * j];
    }
    return r;
}

/* vpsrlq $32 */
HPA_HDI hpa_ymm ym_srlq32(hpa_ymm a)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        r.d[2 * j] = a.d[2 * j + 1];
        r.d[2 * j + 1] = 0;
    }
    return r;
}

/* vpblendd, Intel order: dst[i] = (imm>>i)&1 ? src2[i] : src1[i] */
HPA_HDI hpa_ymm ym_blend(hpa_ymm s1, hpa_ymm s2, int imm)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 8; i++)
        r.d[i] = ((imm >> i) & 1) ? s2.d[i] : s1.d[i];
    return r;
}

/* vpaddd / vpsubd, Intel order: dst = a op b */
HPA_HDI hpa_ymm ym_add(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 8; i++)
        r.d[i] = a.d[i] + b.d[i];
    return r;
}

HPA_HDI hpa_ymm ym_sub(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 8; i++)
        r.d[i] = a.d[i] - b.d[i];
    return r;
}

/* vpaddq / vpsubq, 64-bit lanes.  pointwise.S uses the q forms where invntt.S
 * uses the d forms; for the reduction step the two agree (the low dwords are
 * equal so no borrow crosses), but follow what is written. */
HPA_HDI hpa_ymm ym_addq(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint64_t s = (((uint64_t)a.d[2 * j + 1] << 32) | a.d[2 * j]) +
                     (((uint64_t)b.d[2 * j + 1] << 32) | b.d[2 * j]);
        r.d[2 * j] = (uint32_t)s;
        r.d[2 * j + 1] = (uint32_t)(s >> 32);
    }
    return r;
}

HPA_HDI hpa_ymm ym_subq(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        uint64_t s = (((uint64_t)a.d[2 * j + 1] << 32) | a.d[2 * j]) -
                     (((uint64_t)b.d[2 * j + 1] << 32) | b.d[2 * j]);
        r.d[2 * j] = (uint32_t)s;
        r.d[2 * j + 1] = (uint32_t)(s >> 32);
    }
    return r;
}

/* vperm2i128 $0x20 / $0x31, Intel order (src1, src2) */
HPA_HDI hpa_ymm ym_perm2i128_20(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        r.d[i] = a.d[i];
        r.d[4 + i] = b.d[i];
    }
    return r;
}

HPA_HDI hpa_ymm ym_perm2i128_31(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        r.d[i] = a.d[4 + i];
        r.d[4 + i] = b.d[4 + i];
    }
    return r;
}

/* vpunpcklqdq / vpunpckhqdq, Intel order (src1, src2) */
HPA_HDI hpa_ymm ym_unpcklqdq(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
    r.d[0] = a.d[0];
    r.d[1] = a.d[1];
    r.d[2] = b.d[0];
    r.d[3] = b.d[1];
    r.d[4] = a.d[4];
    r.d[5] = a.d[5];
    r.d[6] = b.d[4];
    r.d[7] = b.d[5];
    return r;
}

HPA_HDI hpa_ymm ym_unpckhqdq(hpa_ymm a, hpa_ymm b)
{
    hpa_ymm r;
    r.d[0] = a.d[2];
    r.d[1] = a.d[3];
    r.d[2] = b.d[2];
    r.d[3] = b.d[3];
    r.d[4] = a.d[6];
    r.d[5] = a.d[7];
    r.d[6] = b.d[6];
    r.d[7] = b.d[7];
    return r;
}

/* vpermq $0x1B: reverse the four qwords */
HPA_HDI hpa_ymm ym_permq_1b(hpa_ymm a)
{
    hpa_ymm r;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        r.d[2 * j] = a.d[2 * (3 - j)];
        r.d[2 * j + 1] = a.d[2 * (3 - j) + 1];
    }
    return r;
}

/* shuffle.inc, with the inputs snapshotted (see note 2 at the top) */
#define HPA_SH8(r0, r1, o2, o3)                                               \
    do {                                                                       \
        hpa_ymm _a = (r0), _b = (r1);                                         \
        (o2) = ym_perm2i128_20(_a, _b);                                        \
        (o3) = ym_perm2i128_31(_a, _b);                                        \
    } while (0)

#define HPA_SH4(r0, r1, o2, o3)                                               \
    do {                                                                       \
        hpa_ymm _a = (r0), _b = (r1);                                         \
        (o2) = ym_unpcklqdq(_a, _b);                                           \
        (o3) = ym_unpckhqdq(_a, _b);                                           \
    } while (0)

#define HPA_SH2(r0, r1, o2, o3)                                               \
    do {                                                                       \
        hpa_ymm _a = (r0), _b = (r1), _t;                                     \
        _t = ym_movsldup(_b);                                                  \
        _t = ym_blend(_a, _t, 0xAA);                                           \
        _a = ym_srlq32(_a);                                                    \
        (o3) = ym_blend(_a, _b, 0xAA);                                         \
        (o2) = _t;                                                             \
    } while (0)

/* ---------------------------------------------------------------- ntt.S */
/* .macro butterfly l,h,zl0,zl1,zh0,zh1   (forward) */
#define HPA_FBFLY(l, h, zl0, zl1, zh0, zh1)                                   \
    do {                                                                       \
        hpa_ymm _y12, _y13, _y14;                                             \
        _y13 = ym_pmuldq((zl0), (h));                                          \
        _y12 = ym_movshdup((h));                                               \
        _y14 = ym_pmuldq((zl1), _y12);                                         \
        (h) = ym_pmuldq((zh0), (h));                                           \
        _y12 = ym_pmuldq((zh1), _y12);                                         \
        _y13 = ym_pmuldq(_q8, _y13);                                           \
        _y14 = ym_pmuldq(_q8, _y14);                                           \
        (h) = ym_movshdup((h));                                                \
        (h) = ym_blend((h), _y12, 0xAA);                                       \
        _y12 = ym_sub((l), (h));                                               \
        (l) = ym_add((l), (h));                                                \
        _y13 = ym_movshdup(_y13);                                              \
        _y13 = ym_blend(_y13, _y14, 0xAA);                                     \
        (h) = ym_add(_y12, _y13);                                              \
        (l) = ym_sub((l), _y13);                                               \
    } while (0)

#define HPA_FBF(l, h) HPA_FBFLY(l, h, _y1, _y1, _y2, _y2)

HPA_HD void hpa_ntt(int32_t a[HPA_N])
{
    const int32_t *qd = hpa_qd();
    const hpa_ymm _q8 = ym_ld(qd + HPA_8XQ);
    hpa_ymm _y1, _y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y15;
    int off;

    /* levels0t1 0..3 */
    for (off = 0; off < 4; off++) {
        int32_t *p = a + 8 * off;

        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 1]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 1]);

        y4 = ym_ld(p + 0);
        y5 = ym_ld(p + 32);
        y6 = ym_ld(p + 64);
        y7 = ym_ld(p + 96);
        y8 = ym_ld(p + 128);
        y9 = ym_ld(p + 160);
        y10 = ym_ld(p + 192);
        y11 = ym_ld(p + 224);

        HPA_FBF(y4, y8);
        HPA_FBF(y5, y9);
        HPA_FBF(y6, y10);
        HPA_FBF(y7, y11);

        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 2]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 2]);
        HPA_FBF(y4, y6);
        HPA_FBF(y5, y7);

        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 3]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 3]);
        HPA_FBF(y8, y10);
        HPA_FBF(y9, y11);

        ym_st(p + 0, y4);
        ym_st(p + 32, y5);
        ym_st(p + 64, y6);
        ym_st(p + 96, y7);
        ym_st(p + 128, y8);
        ym_st(p + 160, y9);
        ym_st(p + 192, y10);
        ym_st(p + 224, y11);
    }

    /* levels2t7 0..3 */
    for (off = 0; off < 4; off++) {
        int32_t *p = a + 64 * off;

        y4 = ym_ld(p + 0);
        y5 = ym_ld(p + 8);
        y6 = ym_ld(p + 16);
        y7 = ym_ld(p + 24);
        y8 = ym_ld(p + 32);
        y9 = ym_ld(p + 40);
        y10 = ym_ld(p + 48);
        y11 = ym_ld(p + 56);

        /* level 2 */
        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 4 + off]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 4 + off]);
        HPA_FBF(y4, y8);
        HPA_FBF(y5, y9);
        HPA_FBF(y6, y10);
        HPA_FBF(y7, y11);

        HPA_SH8(y4, y8, y3, y8);
        HPA_SH8(y5, y9, y4, y9);
        HPA_SH8(y6, y10, y5, y10);
        HPA_SH8(y7, y11, y6, y11);

        /* level 3 */
        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 8 + 8 * off);
        _y2 = ym_ld(qd + HPA_ZETAS + 8 + 8 * off);
        HPA_FBF(y3, y5);
        HPA_FBF(y8, y10);
        HPA_FBF(y4, y6);
        HPA_FBF(y9, y11);

        HPA_SH4(y3, y5, y7, y5);
        HPA_SH4(y8, y10, y3, y10);
        HPA_SH4(y4, y6, y8, y6);
        HPA_SH4(y9, y11, y4, y11);

        /* level 4 */
        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 40 + 8 * off);
        _y2 = ym_ld(qd + HPA_ZETAS + 40 + 8 * off);
        HPA_FBF(y7, y8);
        HPA_FBF(y5, y6);
        HPA_FBF(y3, y4);
        HPA_FBF(y10, y11);

        HPA_SH2(y7, y8, y9, y8);
        HPA_SH2(y5, y6, y7, y6);
        HPA_SH2(y3, y4, y5, y4);
        HPA_SH2(y10, y11, y3, y11);

        /* level 5 */
        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 72 + 8 * off);
        _y2 = ym_ld(qd + HPA_ZETAS + 72 + 8 * off);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y9, y5, _y1, y10, _y2, y15);
        HPA_FBFLY(y8, y4, _y1, y10, _y2, y15);
        HPA_FBFLY(y7, y3, _y1, y10, _y2, y15);
        HPA_FBFLY(y6, y11, _y1, y10, _y2, y15);

        /* level 6 */
        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 104 + 8 * off);
        _y2 = ym_ld(qd + HPA_ZETAS + 104 + 8 * off);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y9, y7, _y1, y10, _y2, y15);
        HPA_FBFLY(y8, y6, _y1, y10, _y2, y15);

        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 104 + 8 * off + 32);
        _y2 = ym_ld(qd + HPA_ZETAS + 104 + 8 * off + 32);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y5, y3, _y1, y10, _y2, y15);
        HPA_FBFLY(y4, y11, _y1, y10, _y2, y15);

        /* level 7 */
        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 168 + 8 * off);
        _y2 = ym_ld(qd + HPA_ZETAS + 168 + 8 * off);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y9, y8, _y1, y10, _y2, y15);

        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 168 + 8 * off + 32);
        _y2 = ym_ld(qd + HPA_ZETAS + 168 + 8 * off + 32);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y7, y6, _y1, y10, _y2, y15);

        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 168 + 8 * off + 64);
        _y2 = ym_ld(qd + HPA_ZETAS + 168 + 8 * off + 64);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y5, y4, _y1, y10, _y2, y15);

        _y1 = ym_ld(qd + HPA_ZETAS_QINV + 168 + 8 * off + 96);
        _y2 = ym_ld(qd + HPA_ZETAS + 168 + 8 * off + 96);
        y10 = ym_srlq32(_y1);
        y15 = ym_movshdup(_y2);
        HPA_FBFLY(y3, y11, _y1, y10, _y2, y15);

        ym_st(p + 0, y9);
        ym_st(p + 8, y8);
        ym_st(p + 16, y7);
        ym_st(p + 24, y6);
        ym_st(p + 32, y5);
        ym_st(p + 40, y4);
        ym_st(p + 48, y3);
        ym_st(p + 56, y11);
    }
}

/* ------------------------------------------------------------- invntt.S */
/* .macro butterfly l,h,zl0,zl1,zh0,zh1   (inverse) */
#define HPA_IBFLY(l, h, zl0, zl1, zh0, zh1)                                   \
    do {                                                                       \
        hpa_ymm _y12, _y13, _y14;                                             \
        _y12 = ym_sub((h), (l));                                               \
        (l) = ym_add((l), (h));                                                \
        _y13 = ym_pmuldq((zl0), _y12);                                         \
        (h) = ym_movshdup(_y12);                                               \
        _y14 = ym_pmuldq((zl1), (h));                                          \
        _y12 = ym_pmuldq((zh0), _y12);                                         \
        (h) = ym_pmuldq((zh1), (h));                                           \
        _y13 = ym_pmuldq(_q8, _y13);                                           \
        _y14 = ym_pmuldq(_q8, _y14);                                           \
        _y12 = ym_sub(_y12, _y13);                                             \
        (h) = ym_sub((h), _y14);                                               \
        _y12 = ym_movshdup(_y12);                                              \
        (h) = ym_blend(_y12, (h), 0xAA);                                       \
    } while (0)

#define HPA_IBF(l, h) HPA_IBFLY(l, h, _y1, _y1, _y2, _y2)

HPA_HD void hpa_invntt_tomont(int32_t a[HPA_N])
{
    const int32_t *qd = hpa_qd();
    const hpa_ymm _q8 = ym_ld(qd + HPA_8XQ);
    hpa_ymm _y1, _y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15;
    int off;

    /* levels0t5 0..3 */
    for (off = 0; off < 4; off++) {
        int32_t *p = a + 64 * off;

        y4 = ym_ld(p + 0);
        y5 = ym_ld(p + 8);
        y6 = ym_ld(p + 16);
        y7 = ym_ld(p + 24);
        y8 = ym_ld(p + 32);
        y9 = ym_ld(p + 40);
        y10 = ym_ld(p + 48);
        y11 = ym_ld(p + 56);

        /* level 0 */
        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 296 - 8 * off - 8));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 296 - 8 * off - 8));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y4, y5, _y1, y3, _y2, y15);

        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 296 - 8 * off - 40));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 296 - 8 * off - 40));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y6, y7, _y1, y3, _y2, y15);

        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 296 - 8 * off - 72));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 296 - 8 * off - 72));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y8, y9, _y1, y3, _y2, y15);

        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 296 - 8 * off - 104));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 296 - 8 * off - 104));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y10, y11, _y1, y3, _y2, y15);

        /* level 1 */
        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 168 - 8 * off - 8));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 168 - 8 * off - 8));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y4, y6, _y1, y3, _y2, y15);
        HPA_IBFLY(y5, y7, _y1, y3, _y2, y15);

        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 168 - 8 * off - 40));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 168 - 8 * off - 40));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y8, y10, _y1, y3, _y2, y15);
        HPA_IBFLY(y9, y11, _y1, y3, _y2, y15);

        /* level 2 */
        y3 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 104 - 8 * off - 8));
        y15 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 104 - 8 * off - 8));
        _y1 = ym_movshdup(y3);
        _y2 = ym_movshdup(y15);
        HPA_IBFLY(y4, y8, _y1, y3, _y2, y15);
        HPA_IBFLY(y5, y9, _y1, y3, _y2, y15);
        HPA_IBFLY(y6, y10, _y1, y3, _y2, y15);
        HPA_IBFLY(y7, y11, _y1, y3, _y2, y15);

        /* level 3 */
        HPA_SH2(y4, y5, y3, y5);
        HPA_SH2(y6, y7, y4, y7);
        HPA_SH2(y8, y9, y6, y9);
        HPA_SH2(y10, y11, y8, y11);

        _y1 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 72 - 8 * off - 8));
        _y2 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 72 - 8 * off - 8));
        HPA_IBF(y3, y5);
        HPA_IBF(y4, y7);
        HPA_IBF(y6, y9);
        HPA_IBF(y8, y11);

        /* level 4 */
        HPA_SH4(y3, y4, y10, y4);
        HPA_SH4(y6, y8, y3, y8);
        HPA_SH4(y5, y7, y6, y7);
        HPA_SH4(y9, y11, y5, y11);

        _y1 = ym_permq_1b(ym_ld(qd + HPA_ZETAS_QINV + 40 - 8 * off - 8));
        _y2 = ym_permq_1b(ym_ld(qd + HPA_ZETAS + 40 - 8 * off - 8));
        HPA_IBF(y10, y4);
        HPA_IBF(y3, y8);
        HPA_IBF(y6, y7);
        HPA_IBF(y5, y11);

        /* level 5 */
        HPA_SH8(y10, y3, y9, y3);
        HPA_SH8(y6, y5, y10, y5);
        HPA_SH8(y4, y8, y6, y8);
        HPA_SH8(y7, y11, y4, y11);

        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 7 - off]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 7 - off]);
        HPA_IBF(y9, y3);
        HPA_IBF(y10, y5);
        HPA_IBF(y6, y8);
        HPA_IBF(y4, y11);

        ym_st(p + 0, y9);
        ym_st(p + 8, y10);
        ym_st(p + 16, y6);
        ym_st(p + 24, y4);
        ym_st(p + 32, y3);
        ym_st(p + 40, y5);
        ym_st(p + 48, y8);
        ym_st(p + 56, y11);
    }

    /* levels6t7 0..3 */
    for (off = 0; off < 4; off++) {
        int32_t *p = a + 8 * off;

        y4 = ym_ld(p + 0);
        y5 = ym_ld(p + 32);
        y6 = ym_ld(p + 64);
        y7 = ym_ld(p + 96);
        y8 = ym_ld(p + 128);
        y9 = ym_ld(p + 160);
        y10 = ym_ld(p + 192);
        y11 = ym_ld(p + 224);

        /* level 6 */
        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 3]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 3]);
        HPA_IBF(y4, y6);
        HPA_IBF(y5, y7);

        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 2]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 2]);
        HPA_IBF(y8, y10);
        HPA_IBF(y9, y11);

        /* level 7 */
        _y1 = ym_bcast(qd[HPA_ZETAS_QINV + 0]);
        _y2 = ym_bcast(qd[HPA_ZETAS + 0]);
        HPA_IBF(y4, y8);
        HPA_IBF(y5, y9);
        HPA_IBF(y6, y10);
        HPA_IBF(y7, y11);

        ym_st(p + 128, y8);
        ym_st(p + 160, y9);
        ym_st(p + 192, y10);
        ym_st(p + 224, y11);

        /* multiply the surviving halves by mont^2/256 */
        _y1 = ym_ld(qd + HPA_8XDIV_QINV);
        _y2 = ym_ld(qd + HPA_8XDIV);

        y12 = ym_pmuldq(_y1, y4);
        y13 = ym_pmuldq(_y1, y5);
        y8 = ym_movshdup(y4);
        y9 = ym_movshdup(y5);
        y14 = ym_pmuldq(_y1, y8);
        y15 = ym_pmuldq(_y1, y9);
        y4 = ym_pmuldq(_y2, y4);
        y5 = ym_pmuldq(_y2, y5);
        y8 = ym_pmuldq(_y2, y8);
        y9 = ym_pmuldq(_y2, y9);
        y12 = ym_pmuldq(_q8, y12);
        y13 = ym_pmuldq(_q8, y13);
        y14 = ym_pmuldq(_q8, y14);
        y15 = ym_pmuldq(_q8, y15);
        y4 = ym_sub(y4, y12);
        y5 = ym_sub(y5, y13);
        y8 = ym_sub(y8, y14);
        y9 = ym_sub(y9, y15);
        y4 = ym_movshdup(y4);
        y5 = ym_movshdup(y5);
        y4 = ym_blend(y4, y8, 0xAA);
        y5 = ym_blend(y5, y9, 0xAA);

        y12 = ym_pmuldq(_y1, y6);
        y13 = ym_pmuldq(_y1, y7);
        y8 = ym_movshdup(y6);
        y9 = ym_movshdup(y7);
        y14 = ym_pmuldq(_y1, y8);
        y15 = ym_pmuldq(_y1, y9);
        y6 = ym_pmuldq(_y2, y6);
        y7 = ym_pmuldq(_y2, y7);
        y8 = ym_pmuldq(_y2, y8);
        y9 = ym_pmuldq(_y2, y9);
        y12 = ym_pmuldq(_q8, y12);
        y13 = ym_pmuldq(_q8, y13);
        y14 = ym_pmuldq(_q8, y14);
        y15 = ym_pmuldq(_q8, y15);
        y6 = ym_sub(y6, y12);
        y7 = ym_sub(y7, y13);
        y8 = ym_sub(y8, y14);
        y9 = ym_sub(y9, y15);
        y6 = ym_movshdup(y6);
        y7 = ym_movshdup(y7);
        y6 = ym_blend(y6, y8, 0xAA);
        y7 = ym_blend(y7, y9, 0xAA);

        ym_st(p + 0, y4);
        ym_st(p + 32, y5);
        ym_st(p + 64, y6);
        ym_st(p + 96, y7);
    }
}

/* ------------------------------------------------------------ shuffle.S */
HPA_HD void hpa_nttunpack(int32_t a[HPA_N])
{
    hpa_ymm y3, y4, y5, y6, y7, y8, y9, y10, y11;
    int blk;

    for (blk = 0; blk < 4; blk++) {
        int32_t *p = a + 64 * blk;

        y4 = ym_ld(p + 0);
        y5 = ym_ld(p + 8);
        y6 = ym_ld(p + 16);
        y7 = ym_ld(p + 24);
        y8 = ym_ld(p + 32);
        y9 = ym_ld(p + 40);
        y10 = ym_ld(p + 48);
        y11 = ym_ld(p + 56);

        HPA_SH8(y4, y8, y3, y8);
        HPA_SH8(y5, y9, y4, y9);
        HPA_SH8(y6, y10, y5, y10);
        HPA_SH8(y7, y11, y6, y11);

        HPA_SH4(y3, y5, y7, y5);
        HPA_SH4(y8, y10, y3, y10);
        HPA_SH4(y4, y6, y8, y6);
        HPA_SH4(y9, y11, y4, y11);

        HPA_SH2(y7, y8, y9, y8);
        HPA_SH2(y5, y6, y7, y6);
        HPA_SH2(y3, y4, y5, y4);
        HPA_SH2(y10, y11, y3, y11);

        ym_st(p + 0, y9);
        ym_st(p + 8, y8);
        ym_st(p + 16, y7);
        ym_st(p + 24, y6);
        ym_st(p + 32, y5);
        ym_st(p + 40, y4);
        ym_st(p + 48, y3);
        ym_st(p + 56, y11);
    }
}

/* ---------------------------------------------------------- pointwise.S */
/* pointwise_avx: c = montgomery_reduce(a*b), coefficientwise.
 * The reference walks 10 iterations of 3 ymm plus a 2-ymm tail; the tail uses a
 * different blend immediate but computes the same map, so the shapes are folded
 * into one 32-register loop here.  That equivalence is not assumed -- the KAT
 * compares all 256 output words including the last 16, which are exactly the
 * tail. */
HPA_HD void hpa_pointwise(int32_t c[HPA_N], const int32_t a[HPA_N], const int32_t b[HPA_N])
{
    const int32_t *qd = hpa_qd();
    const hpa_ymm q8 = ym_ld(qd + HPA_8XQ);
    const hpa_ymm q8inv = ym_ld(qd + HPA_8XQINV);
    int i;

    for (i = 0; i < HPA_N / 8; i++) {
        hpa_ymm av = ym_ld(a + 8 * i);
        hpa_ymm bv = ym_ld(b + 8 * i);
        hpa_ymm ao = ym_srlq32(av);
        hpa_ymm bo = ym_movshdup(bv);
        hpa_ymm pe = ym_pmuldq(av, bv);
        hpa_ymm po = ym_pmuldq(ao, bo);
        hpa_ymm me = ym_pmuldq(q8inv, pe);
        hpa_ymm mo = ym_pmuldq(q8inv, po);
        me = ym_pmuldq(q8, me);
        mo = ym_pmuldq(q8, mo);
        pe = ym_subq(pe, me);
        po = ym_subq(po, mo);
        pe = ym_srlq32(pe);
        ym_st(c + 8 * i, ym_blend(pe, po, 0xAA));
    }
}

/* pointwise_acc_avx: w = montgomery_reduce(sum_j u[j]*v[j]), the 64-bit sum
 * taken BEFORE the single reduction.  u and v are L contiguous polynomials
 * (a polyvecl), which is how polyvecl_pointwise_acc_montgomery calls it. */
HPA_HD void hpa_pointwise_acc(int32_t w[HPA_N], const int32_t *u, const int32_t *v)
{
    const int32_t *qd = hpa_qd();
    const hpa_ymm q8 = ym_ld(qd + HPA_8XQ);
    const hpa_ymm q8inv = ym_ld(qd + HPA_8XQINV);
    int i, j;

    for (i = 0; i < HPA_N / 8; i++) {
        hpa_ymm se, so, me, mo;
        for (j = 0; j < HPA_L; j++) {
            hpa_ymm av = ym_ld(u + j * HPA_N + 8 * i);
            hpa_ymm bv = ym_ld(v + j * HPA_N + 8 * i);
            hpa_ymm ao = ym_srlq32(av);
            hpa_ymm bo = ym_movshdup(bv);
            hpa_ymm pe = ym_pmuldq(av, bv);
            hpa_ymm po = ym_pmuldq(ao, bo);
            if (j == 0) {
                se = pe;
                so = po;
            } else {
                se = ym_addq(se, pe);
                so = ym_addq(so, po);
            }
        }
        me = ym_pmuldq(q8inv, se);
        mo = ym_pmuldq(q8inv, so);
        me = ym_pmuldq(q8, me);
        mo = ym_pmuldq(q8, mo);
        se = ym_subq(se, me);
        so = ym_subq(so, mo);
        se = ym_srlq32(se);
        ym_st(w + 8 * i, ym_blend(se, so, 0xAA));
    }
}

#endif /* HPA_NTT_CUH */
