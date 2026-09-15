/* hintchain_ref.h -- plain-int32 shim around the mod-2q chain in
 * third_party/haetae-ref/HAETAE5/avx2, so the CUDA translation unit never has
 * to parse <immintrin.h> or the reference's __m256i-bearing types.
 *
 * That tree is fetched by scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).
 *
 * Every function below is a thin wrapper that calls the reference routine
 * on a real polyveck; n must be a multiple of HCREF_KN.
 */
#ifndef HPA_HINTCHAIN_REF_H
#define HPA_HINTCHAIN_REF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HCREF_KN 1024 /* K*N at HAETAE_MODE=5 */

/* Compile-time constants of the reference build, so the CUDA side can
 * assert it was built for the same parameter set. */
void hcref_params(int32_t *mode, int32_t *n, int32_t *k, int32_t *l,
                  int32_t *q, int32_t *dq, int32_t *alpha, int32_t *dq2a,
                  int32_t *dqrec);

void hcref_freeze2q(int32_t *dst, const int32_t *src, size_t n);
void hcref_reduce2q(int32_t *dst, const int32_t *src, size_t n);
void hcref_dechint(int32_t *dst, const int32_t *src, size_t n);
void hcref_dechint_scalar(int32_t *dst, const int32_t *src, size_t n);
void hcref_cadd(int32_t *dst, const int32_t *src, size_t n);
void hcref_csub(int32_t *dst, const int32_t *src, size_t n);
void hcref_mulalpha(int32_t *dst, const int32_t *src, size_t n);
void hcref_div2(int32_t *dst, const int32_t *src, size_t n);
void hcref_fromcrt0(int32_t *dst, const int32_t *src, size_t n);
void hcref_lsb(int32_t *dst, const int32_t *src, size_t n);
void hcref_fromcrt(int32_t *dst, const int32_t *u, const int32_t *v,
                   size_t n);

#ifdef __cplusplus
}
#endif

#endif
