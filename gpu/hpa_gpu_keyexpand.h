/*
 * hpa_gpu_keyexpand.h -- plain-C shim over the AVX2 reference, for the
 * parts of the collector that depend only on the KEY.
 *
 * The .cu file must not include the reference headers directly: they pull
 * in <immintrin.h> and declare polyvecl/polyveck as unions over __m256i,
 * and making nvcc's host pass swallow that (and agree with gcc on
 * alignment and struct layout) is a needless risk for code that runs
 * exactly once. So the reference is compiled by gcc as C, behind this
 * int32-array interface.
 */
#ifndef HPA_GPU_KEYEXPAND_H
#define HPA_GPU_KEYEXPAND_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The build asserts these against params.h; the .cu asserts them against
 * its own constants. Both directions, because a silent parameter-set
 * mismatch is the failure mode that produces plausible-looking wrong data.
 */
typedef struct {
    int32_t n, k, l, m, d;
    int32_t pkbytes, skbytes, crypto_bytes;
    int32_t alpha_hint, ln;
    uint64_t b0sq, b1sq;
    int32_t base_enc_h, base_enc_hb_z1;
} hpa_ref_params;

void hpa_ref_get_params(hpa_ref_params *p);

/*
 * Exactly the hoisted block of hpa_collector.c (lines 344-362):
 *   unpack_sk -> A1c, s1c, s2c, key
 *   polyvecm_ntt(s1c); polyveck_ntt(s2c)
 *   unpack_pk -> bc;   A1c[i].vec[0] = bc.vec[i]     (D == 0, no ExpandA
 * on b)
 *
 * A1_out : K*L*N int32, row i = the polyvecl A1c[i] (L contiguous polys)
 * s1_out : M*N int32 (NTT domain)
 * s2_out : K*N int32 (NTT domain)
 * key_out: SEEDBYTES = 32 bytes
 */
void hpa_ref_expand_key(const uint8_t *pk, const uint8_t *sk,
                        int32_t *A1_out, int32_t *s1_out, int32_t *s2_out,
                        uint8_t *key_out);

/*
 * Generate one key pair and write it as <keyfile> = pk||sk, plus
 * <keyfile>.meta = (N K L M pkbytes as uint32) || pk || s1 || s2, the
 * secret polynomials being what a scoring script needs to check a recovery
 * against. Byte for byte the CPU collector's `keygen` format.
 *
 * Returns NULL on success, or a static error string. It lives here rather
 * than in the .cu for the same reason expand_key does: crypto_sign_keypair
 * and unpack_sk are declared in headers nvcc must not parse.
 */
const char *hpa_ref_keygen(const char *keyfile);

#ifdef __cplusplus
}
#endif

#endif /* HPA_GPU_KEYEXPAND_H */
