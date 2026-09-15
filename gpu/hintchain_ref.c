/* hintchain_ref.c -- see hintchain_ref.h.  Compiled by gcc with -mavx2
 * against third_party/haetae-ref/HAETAE5/avx2 (which is never modified);
 * linked into the CUDA binary.
 *
 * That tree is fetched by scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).
 */
#include "hintchain_ref.h"

#include "decompose.h"
#include "params.h"
#include "poly.h"
#include "polyvec.h"
#include "reduce.h"

#if HAETAE_MODE != 5
#    error "hintchain_ref.c must be built with -DHAETAE_MODE=5"
#endif
#if (K * N) != HCREF_KN
#    error "HCREF_KN disagrees with K*N"
#endif

void hcref_params(int32_t *mode, int32_t *n, int32_t *k, int32_t *l,
                  int32_t *q, int32_t *dq, int32_t *alpha, int32_t *dq2a,
                  int32_t *dqrec)
{
    *mode = HAETAE_MODE;
    *n = N;
    *k = K;
    *l = L;
    *q = Q;
    *dq = DQ;
    *alpha = ALPHA_HINT;
    *dq2a = (DQ - 2) / ALPHA_HINT;
    *dqrec = DQREC;
}

/* A 32-byte-aligned scratch polyveck pair.  __m256i members give the union
 * its alignment, so plain statics are fine. */
static polyveck s_a, s_b;

static void load(polyveck *v, const int32_t *src)
{
    for (int i = 0; i < K; i++)
        for (int j = 0; j < N; j++)
            v->vec[i].coeffs[j] = src[i * N + j];
}
static void store(int32_t *dst, const polyveck *v)
{
    for (int i = 0; i < K; i++)
        for (int j = 0; j < N; j++)
            dst[i * N + j] = v->vec[i].coeffs[j];
}

#define HCREF_WRAP(name, BODY)                                 \
    void name(int32_t *dst, const int32_t *src, size_t n)      \
    {                                                          \
        for (size_t o = 0; o + HCREF_KN <= n; o += HCREF_KN) { \
            load(&s_a, src + o);                               \
            BODY;                                              \
            store(dst + o, &s_b);                              \
        }                                                      \
    }

HCREF_WRAP(hcref_freeze2q, {
    s_b = s_a;
    polyveck_freeze2q(&s_b);
})
HCREF_WRAP(hcref_reduce2q, {
    s_b = s_a;
    polyveck_reduce2q(&s_b);
})
HCREF_WRAP(hcref_dechint, { polyveck_highbits_hint(&s_b, &s_a); })
HCREF_WRAP(hcref_cadd, {
    s_b = s_a;
    polyveck_caddDQ2ALPHA(&s_b);
})
HCREF_WRAP(hcref_csub, {
    s_b = s_a;
    polyveck_csubDQ2ALPHA(&s_b);
})
HCREF_WRAP(hcref_mulalpha, { polyveck_mul_alpha(&s_b, &s_a); })
HCREF_WRAP(hcref_div2, {
    s_b = s_a;
    polyveck_div2(&s_b);
})
HCREF_WRAP(hcref_fromcrt0, {
    for (int i = 0; i < K; i++)
        poly_fromcrt0(&s_b.vec[i], &s_a.vec[i]);
})
HCREF_WRAP(hcref_lsb, {
    for (int i = 0; i < K; i++)
        poly_lsb(&s_b.vec[i], &s_a.vec[i]);
})

/* The scalar decompose_hint from decompose.c, for the avx2-vs-scalar
 * cross-check.  The AVX2 one is the binding reference: it is what runs. */
void hcref_dechint_scalar(int32_t *dst, const int32_t *src, size_t n)
{
    for (size_t i = 0; i < n; i++)
        decompose_hint(&dst[i], src[i]);
}

void hcref_fromcrt(int32_t *dst, const int32_t *u, const int32_t *v,
                   size_t n)
{
    static polyveck s_c;
    for (size_t o = 0; o + HCREF_KN <= n; o += HCREF_KN) {
        load(&s_a, u + o);
        load(&s_b, v + o);
        for (int i = 0; i < K; i++)
            poly_fromcrt(&s_c.vec[i], &s_a.vec[i], &s_b.vec[i]);
        store(dst + o, &s_c);
    }
}
