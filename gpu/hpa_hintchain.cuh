/* hpa_hintchain.cuh -- CUDA implementation of the HAETAE-260 mod-2q commitment /
 * hint chain, bit-exact against third_party/haetae-ref/HAETAE5/avx2 at
 * HAETAE_MODE=5 (set by that directory's config.h).  That tree is fetched by
 * scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).
 *
 * Covered reference functions (all of that avx2/ tree, which is what the
 * collector runs):
 *   poly_fromcrt, poly_fromcrt0        (poly.c)
 *   poly_freeze2q  / polyveck_freeze2q (poly.c, polyvec.c)
 *   poly_reduce2q  / polyveck_reduce2q (poly.c, polyvec.c)
 *   polyveck_highbits_hint  == decompose_hint  (polyvec.c, decompose.c)
 *   polyveck_caddDQ2ALPHA, polyveck_csubDQ2ALPHA
 *   polyveck_mul_alpha, polyveck_div2
 *   poly_lsb
 * plus the three composite chains the collector actually runs
 * (collector/src/collector.c).
 *
 * DERIVATIVE WORK.  This file is a derivative work of that reference tree: a
 * hand transcription of the routines listed above, written to be bit-exact
 * against them.  It is the authors' own code under the MIT licence in
 * ../LICENSE and carries no upstream source text.  It implements HAETAE-260
 * only.  What is tested is agreement with the reference's own compiled
 * routines (hintchain_kat_gen links them and its return values are the
 * expected values), and above that byte-identity with our CPU collector on the
 * record stream.  No signature produced through this file is checked by the
 * reference verifier.
 *
 * ------------------------------------------------------------------------
 * WHY THIS FILE DERIVES FROM THE INTRINSICS AND NOT FROM THE COMMENTS
 * ------------------------------------------------------------------------
 * avx2/poly.c carries a commented-out scalar body above poly_freeze2q /
 * poly_reduce2q.  The intrinsic body below it does NOT compute that body
 * literally: it zero-extends each 32-bit coefficient into a 64-bit lane
 * (_mm256_and_si256 with 2^32-1 / _mm256_srli_epi64 by 32), so a negative
 * coefficient enters as a + 2^32, and the >>32 after the DQREC multiply is a
 * LOGICAL shift (_mm256_srli_epi64), not an arithmetic one.  Every subsequent
 * decision is taken on the low 32 bits (blendv_ps tests bit 31 of each 32-bit
 * lane; the corrections are _mm256_sub_epi32), and the result is extracted as
 * the low 32 bits.  The two agree mod 2^32 for in-range inputs, but the
 * emulation below reproduces the lane arithmetic itself so that the agreement
 * is a *measured* fact (see the exhaustive sweep in hintchain_kat_check.cu),
 * not an assumption.
 *
 * CONSTANT THAT DIFFERS FROM MODE 2/3 (and from the engineering plan):
 *   (DQ-2)/ALPHA_HINT = (129026-2)/256 = 504    <-- MODE=5
 *   (DQ-2)/ALPHA_HINT = (129026-2)/512 = 252    <-- MODE=2/3
 * The plan said 503.  It is 504; 129024 = 256*504 exactly.  Verified by
 * compiling params.h with -DHAETAE_MODE=5.
 */
#ifndef HPA_HINTCHAIN_CUH
#define HPA_HINTCHAIN_CUH

#include <stdint.h>

#ifdef __CUDACC__
#define HC_FN static __device__ __host__ __forceinline__
#define HC_KERNEL_OK 1
#else
#define HC_FN static inline
#define HC_KERNEL_OK 0
#endif

/* ---- HAETAE-260 (HAETAE_MODE=5) parameters, taken from params.h ---- */
#define HC_N 256
#define HC_K 4
#define HC_L 7
#define HC_Q 64513
#define HC_DQ (HC_Q << 1) /* 129026 */
#define HC_DQREC 33287    /* 2^32 / DQ, Barrett */
/* The three ALPHA_HINT constants and the fold constant are overridable ONLY so
 * that mutation_hintchain.sh can inject a known-wrong value and confirm the KAT
 * actually fails.  Nothing else may define them. */
#ifndef HC_ALPHA_HINT
#define HC_ALPHA_HINT 256
#endif
#ifndef HC_LOG_ALPHA_HINT
#define HC_LOG_ALPHA_HINT 8
#endif
#ifndef HC_HALF_ALPHA_HINT
#define HC_HALF_ALPHA_HINT 128
#endif
#ifndef HC_DQ2A
#define HC_DQ2A ((HC_DQ - 2) / HC_ALPHA_HINT) /* 504 -- NOT 503, NOT 252 */
#endif

/* ------------------------------------------------------------------ */
/* Primitives with defined behaviour for every int32 input.           */
/* Signed overflow / negative shifts are UB in C, but the AVX2        */
/* instructions they stand for are total functions, so we spell the   */
/* total function out.                                                */
/* ------------------------------------------------------------------ */

/* _mm256_srai_epi32 */
HC_FN int32_t hc_sar32(int32_t x, int s)
{
    uint32_t u = (uint32_t)x;
    uint32_t r = u >> s;
    if (x < 0 && s > 0)
        r |= ~((uint32_t)0) << (32 - s);
    return (int32_t)r;
}
/* _mm256_add_epi32 / _mm256_sub_epi32 (wrapping) */
HC_FN int32_t hc_add32(int32_t a, int32_t b)
{
    return (int32_t)((uint32_t)a + (uint32_t)b);
}
HC_FN int32_t hc_sub32(int32_t a, int32_t b)
{
    return (int32_t)((uint32_t)a - (uint32_t)b);
}
/* _mm256_slli_epi32 */
HC_FN int32_t hc_shl32(int32_t a, int s)
{
    return (int32_t)((uint32_t)a << s);
}

/* ------------------------------------------------------------------ */
/* poly_freeze2q  (avx2/poly.c)  --  standard representative in [0,2Q) */
/* ------------------------------------------------------------------ */
HC_FN int32_t hc_freeze2q(int32_t a)
{
    /* tmp[0]/tmp[3]: the coefficient ZERO-extended into the 64-bit lane. */
    uint64_t u = (uint64_t)(uint32_t)a;
    /* _mm256_mul_epi32(a, DQREC): signed 32x32 -> 64. */
    int64_t p = (int64_t)a * (int64_t)HC_DQREC;
    /* _mm256_srli_epi64(.,32): LOGICAL, not arithmetic. */
#ifdef HC_MUT_ARITH_SHIFT
    uint64_t t = (uint64_t)(p >> 32); /* MUTANT: arithmetic shift */
#else
    uint64_t t = ((uint64_t)p) >> 32;
#endif
    /* _mm256_mul_epi32(t, DQ): only the low 32 bits of t take part, signed. */
    int32_t m = (int32_t)(uint32_t)t;
    /* _mm256_sub_epi64(zext(a), m*DQ) -- only the low 32 bits can matter. */
    uint32_t lo = (uint32_t)(u - (uint64_t)((int64_t)m * (int64_t)HC_DQ));
    /* t += (t>>31) & (DQ*2): blendv_ps on bit 31, then _mm256_add_epi32. */
    lo = lo + ((lo >> 31) ? (uint32_t)(2 * HC_DQ) : 0u);
    /* t -= ~((t-DQ)>>31) & DQ: sub_epi32, blendv on bit 31, sub_epi32. */
    lo = lo - (((int32_t)(lo - (uint32_t)HC_DQ) < 0) ? 0u : (uint32_t)HC_DQ);
#ifdef HC_MUT_FREEZE_EXTRA_Q
    /* MUTANT: freeze2q must NOT take reduce2q's third step. */
    lo = lo - (((int32_t)(lo - (uint32_t)HC_Q) < 0) ? 0u : (uint32_t)HC_DQ);
#endif
    return (int32_t)lo;
}

/* ------------------------------------------------------------------ */
/* poly_reduce2q (avx2/poly.c) -- centered representative in (-Q, Q)   */
/* ------------------------------------------------------------------ */
HC_FN int32_t hc_reduce2q(int32_t a)
{
    uint64_t u = (uint64_t)(uint32_t)a;
    int64_t p = (int64_t)a * (int64_t)HC_DQREC;
    uint64_t t = ((uint64_t)p) >> 32;
    int32_t m = (int32_t)(uint32_t)t;
    uint32_t lo = (uint32_t)(u - (uint64_t)((int64_t)m * (int64_t)HC_DQ));
    lo = lo + ((lo >> 31) ? (uint32_t)(2 * HC_DQ) : 0u);
    lo = lo - (((int32_t)(lo - (uint32_t)HC_DQ) < 0) ? 0u : (uint32_t)HC_DQ);
    lo = lo - (((int32_t)(lo - (uint32_t)HC_Q) < 0) ? 0u : (uint32_t)HC_DQ);
    return (int32_t)lo;
}

/* ------------------------------------------------------------------ */
/* decompose_hint / polyveck_highbits_hint                            */
/* The AVX2 form is edgecase = ((DQ-2)/ALPHA - 1 - hb) >> 31, the      */
/* scalar form is ((DQ-2)/ALPHA - (hb+1)) >> 31; identical.            */
/* The fold sends hb == 504 back to 0 -- reproduce it, do not fix it.  */
/* ------------------------------------------------------------------ */
HC_FN int32_t hc_decompose_hint(int32_t r)
{
    int32_t hb = hc_sar32(hc_add32(r, HC_HALF_ALPHA_HINT), HC_LOG_ALPHA_HINT);
#ifdef HC_MUT_NO_FOLD
    return hb; /* MUTANT: drop the reflection fold */
#else
    int32_t edge = hc_sar32(hc_sub32(HC_DQ2A - 1, hb), 31);
    return hc_sub32(hb, edge & HC_DQ2A);
#endif
}

/* polyveck_caddDQ2ALPHA: add 504 where the coefficient is negative. */
HC_FN int32_t hc_caddDQ2ALPHA(int32_t h)
{
    return hc_add32(h, (h < 0) ? HC_DQ2A : 0);
}
/* polyveck_csubDQ2ALPHA: subtract 504 where the coefficient is >= 504. */
HC_FN int32_t hc_csubDQ2ALPHA(int32_t v)
{
#ifdef HC_MUT_CSUB_STRICT
    /* MUTANT: subtract only when strictly greater, i.e. leave v == 504 alone.
     * The reference blends on the sign of (v - 504), so v == 504 IS reduced. */
    int32_t t = hc_sub32(v, HC_DQ2A + 1);
    return hc_sub32(v, (t < 0) ? 0 : HC_DQ2A);
#else
    int32_t t = hc_sub32(v, HC_DQ2A);
    return hc_sub32(v, (t < 0) ? 0 : HC_DQ2A);
#endif
}
/* polyveck_mul_alpha: _mm256_slli_epi32(u, LOG_ALPHA_HINT). */
HC_FN int32_t hc_mul_alpha(int32_t u)
{
    return hc_shl32(u, HC_LOG_ALPHA_HINT);
}
/* polyveck_div2: _mm256_srai_epi32(v, 1). */
HC_FN int32_t hc_div2(int32_t v)
{
#ifdef HC_MUT_LOGICAL_DIV2
    return (int32_t)(((uint32_t)v) >> 1); /* MUTANT: logical shift */
#else
    return hc_sar32(v, 1);
#endif
}
/* poly_fromcrt: w = u + (Q & -((u^v)&1)) -- adds Q when the parities DIFFER. */
HC_FN int32_t hc_fromcrt(int32_t u, int32_t v)
{
#ifdef HC_MUT_CRT_INVERTED
    /* MUTANT: the engineering plan's (1 - ((u^v)&1)) * Q, i.e. Q added when
     * the parities AGREE.  The source says the opposite. */
    return hc_add32(u, (int32_t)((1 - (int32_t)(((uint32_t)u ^ (uint32_t)v) &
                                                1u)) *
                                 HC_Q));
#else
    return hc_add32(u, HC_Q & -(int32_t)(((uint32_t)u ^ (uint32_t)v) & 1u));
#endif
}
/* poly_fromcrt0: w = u + (Q & -(u&1)). */
HC_FN int32_t hc_fromcrt0(int32_t u)
{
#ifdef HC_MUT_CRT_INVERTED
    return hc_add32(u, (int32_t)((1 - (int32_t)((uint32_t)u & 1u)) * HC_Q));
#else
    return hc_add32(u, HC_Q & -(int32_t)((uint32_t)u & 1u));
#endif
}
/* poly_lsb */
HC_FN int32_t hc_lsb(int32_t a)
{
    return (int32_t)((uint32_t)a & 1u);
}

#ifdef __CUDACC__

/* ================================================================== */
/* Unit kernels: one thread per coefficient.                          */
/* ================================================================== */
#define HC_UNARY_KERNEL(name, fn)                                            \
    __global__ void name(int32_t *out, const int32_t *in, uint64_t n)        \
    {                                                                        \
        uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;         \
        uint64_t stride = (uint64_t)gridDim.x * blockDim.x;                   \
        for (; i < n; i += stride)                                            \
            out[i] = fn(in[i]);                                               \
    }

HC_UNARY_KERNEL(hc_k_freeze2q, hc_freeze2q)
HC_UNARY_KERNEL(hc_k_reduce2q, hc_reduce2q)
HC_UNARY_KERNEL(hc_k_dechint, hc_decompose_hint)
HC_UNARY_KERNEL(hc_k_cadd, hc_caddDQ2ALPHA)
HC_UNARY_KERNEL(hc_k_csub, hc_csubDQ2ALPHA)
HC_UNARY_KERNEL(hc_k_mulalpha, hc_mul_alpha)
HC_UNARY_KERNEL(hc_k_div2, hc_div2)
HC_UNARY_KERNEL(hc_k_fromcrt0, hc_fromcrt0)
HC_UNARY_KERNEL(hc_k_lsb, hc_lsb)

__global__ void hc_k_fromcrt(int32_t *out, const int32_t *in, uint64_t n)
{
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride)
        out[i] = hc_fromcrt(in[2 * i], in[2 * i + 1]);
}

/* Kernel used only by the exhaustive sweep: input is the index itself. */
#define HC_SWEEP_KERNEL(name, fn)                                            \
    __global__ void name(int32_t *out, int64_t base, uint64_t n)             \
    {                                                                        \
        uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;         \
        uint64_t stride = (uint64_t)gridDim.x * blockDim.x;                   \
        for (; i < n; i += stride)                                            \
            out[i] = fn((int32_t)(uint32_t)(uint64_t)(base + (int64_t)i));    \
    }
HC_SWEEP_KERNEL(hc_s_freeze2q, hc_freeze2q)
HC_SWEEP_KERNEL(hc_s_reduce2q, hc_reduce2q)
HC_SWEEP_KERNEL(hc_s_dechint, hc_decompose_hint)
HC_SWEEP_KERNEL(hc_s_cadd, hc_caddDQ2ALPHA)
HC_SWEEP_KERNEL(hc_s_csub, hc_csubDQ2ALPHA)
HC_SWEEP_KERNEL(hc_s_mulalpha, hc_mul_alpha)
HC_SWEEP_KERNEL(hc_s_div2, hc_div2)
HC_SWEEP_KERNEL(hc_s_fromcrt0, hc_fromcrt0)
HC_SWEEP_KERNEL(hc_s_lsb, hc_lsb)

/* ================================================================== */
/* Composite chains, one CUDA block per signature/attempt.            */
/*                                                                    */
/* Layouts (all int32, N=256, K=4 so KN = 1024):                      */
/*                                                                    */
/*  SIGNER  in : Ay_pre[KN] | z1rnd0[N]         (1280 words)          */
/*          out: Ay_frz[KN] | highbits[KN]      (2048 words)          */
/*      == polyveck_poly_fromcrt(Ay,Ay,z1rnd0); polyveck_freeze2q(Ay);*/
/*         polyveck_highbits_hint(highbits, Ay)                       */
/*                                                                    */
/*  HINT    in : Ay_frz[KN] | z2rnd2[KN] | highbits[KN]  (3072 words) */
/*          out: htmp_frz[KN] | htmp_hb[KN] | h[KN]      (3072 words) */
/*      == polyveck_sub(htmp,Ay,z2rnd2); polyveck_freeze2q(htmp);     */
/*         polyveck_highbits_hint(htmp,htmp);                         */
/*         polyveck_sub(h,highbits,htmp); polyveck_caddDQ2ALPHA(h)    */
/*      (z2rnd2 is the already-doubled polyveck_double(&z2rnd))       */
/*                                                                    */
/*  VERIFY  in : raw_pre[KN] | wprime[N] | h[KN]         (2304 words) */
/*          out: raw[KN] | w0[KN] | w1[KN] | z2out[KN]   (4096 words) */
/*      == the tail of reconstruct_hint_response()                    */
/* ================================================================== */
#define HC_KN (HC_K * HC_N)

__global__ void hc_k_chain_signer(int32_t *out, const int32_t *in)
{
    const int32_t *ay = in + (size_t)blockIdx.x * (HC_KN + HC_N);
    const int32_t *z1rnd0 = ay + HC_KN;
    int32_t *ofrz = out + (size_t)blockIdx.x * (2 * HC_KN);
    int32_t *ohb = ofrz + HC_KN;

    for (int i = threadIdx.x; i < HC_KN; i += blockDim.x) {
        int32_t ch = i / HC_N, j = i % HC_N;
        int32_t w = (ch == 0) ? hc_fromcrt(ay[i], z1rnd0[j]) : hc_fromcrt0(ay[i]);
        w = hc_freeze2q(w);
        ofrz[i] = w;
        ohb[i] = hc_decompose_hint(w);
    }
}

__global__ void hc_k_chain_hint(int32_t *out, const int32_t *in)
{
    const int32_t *ay = in + (size_t)blockIdx.x * (3 * HC_KN);
    const int32_t *z2rnd2 = ay + HC_KN;
    const int32_t *hb = ay + 2 * HC_KN;
    int32_t *ofrz = out + (size_t)blockIdx.x * (3 * HC_KN);
    int32_t *ohb = ofrz + HC_KN;
    int32_t *oh = ofrz + 2 * HC_KN;

    for (int i = threadIdx.x; i < HC_KN; i += blockDim.x) {
        int32_t t = hc_freeze2q(hc_sub32(ay[i], z2rnd2[i]));
        ofrz[i] = t;
        t = hc_decompose_hint(t);
        ohb[i] = t;
        oh[i] = hc_caddDQ2ALPHA(hc_sub32(hb[i], t));
    }
}

__global__ void hc_k_chain_verify(int32_t *out, const int32_t *in)
{
    const int32_t *rawpre = in + (size_t)blockIdx.x * (2 * HC_KN + HC_N);
    const int32_t *wprime = rawpre + HC_KN;
    const int32_t *h = rawpre + HC_KN + HC_N;
    int32_t *oraw = out + (size_t)blockIdx.x * (4 * HC_KN);
    int32_t *ow0 = oraw + HC_KN;
    int32_t *ow1 = oraw + 2 * HC_KN;
    int32_t *oz2 = oraw + 3 * HC_KN;

    for (int i = threadIdx.x; i < HC_KN; i += blockDim.x) {
        int32_t ch = i / HC_N, j = i % HC_N;
        int32_t raw = (ch == 0) ? hc_fromcrt(rawpre[i], wprime[j])
                                : hc_fromcrt0(rawpre[i]);
        raw = hc_freeze2q(raw);
        oraw[i] = raw;
        int32_t w0 = hc_decompose_hint(raw);
        ow0[i] = w0;
        int32_t w1 = hc_csubDQ2ALPHA(hc_add32(w0, h[i]));
        ow1[i] = w1;
        /* z2 = mul_alpha(w1) - raw ; channel 0 also += wprime ; reduce2q ; /2 */
        int32_t z2 = hc_sub32(hc_mul_alpha(w1), raw);
        if (ch == 0)
            z2 = hc_add32(z2, wprime[j]);
        oz2[i] = hc_div2(hc_reduce2q(z2));
    }
}

#endif /* __CUDACC__ */

#endif /* HPA_HINTCHAIN_CUH */
