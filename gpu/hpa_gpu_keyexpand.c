/* See hpa_gpu_keyexpand.h. Compiled by gcc against the pristine
 * reference. */
#include "hpa_gpu_keyexpand.h"

#include <stdio.h>
#include <string.h>

#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polymat.h"
#include "polyvec.h"
#include "sign.h"

/*
 * ===========================================================================
 * THE CUDA PATH IS HAETAE-260 ONLY. THIS GUARD IS DELIBERATE.
 * ===========================================================================
 * Every device header in gpu/ pins the HAETAE-260 geometry as compile-time
 * literals -- N=256, K=4, L=7, M=6, d=0, ALPHA_HINT=256, the NTT constant
 * table, the rANS symbol tables, and the SigState layout that follows from
 * them. That is not laziness: the NTT and hyperball kernels are literal
 * transcriptions of the AVX2 instruction stream, and a parameterised
 * transcription would be a different (and unvalidated) program.
 *
 * The failure that this guard prevents is the dangerous kind. A HAETAE-120
 * build would still compile, still run, and still emit records -- 7172 bytes
 * each instead of 12292 -- and every statistic computed from the mis-parsed
 * stream would look plausible. So the build refuses instead.
 *
 * The CPU collector has no such restriction: it is generic over params.h and
 * covers HAETAE-120, -180 and -260. Use it for the other parameter sets.
 *
 * TO EXTEND THIS PORT TO ANOTHER PARAMETER SET, in dependency order:
 *   1. regenerate hpa_ntt_consts.h and hpa_rans_tables.h from that set's
 *      reference tree (hpa_gen_ntt_consts.c / hpa_gen_rans_tables.c already
 *      take whatever tree they are compiled against);
 *   2. re-derive the literals at the top of hpa_gpu_collector.cu (GN/GK/GL/GM,
 *      G_PKBYTES, G_RECI32) and in hpa_rejpack.cuh (B0SQ/B1SQ, LN, the
 *      half-open z1 split) and hpa_hintchain.cuh (ALPHA_HINT and the
 *      DQ2ALPHA coset constants);
 *   3. for d != 0, restore the branch this shim's expand_key drops: with
 *      d > 0 the public key stores b and A must be re-derived from rhoprime,
 *      whereas at d = 0 the public key already stores -2b;
 *   4. re-run the whole KAT suite against that tree. The component KATs are
 *      generated from the reference, so they follow the parameter set
 *      automatically -- but they are the only thing standing between a
 *      plausible number and a correct one, so none of them is optional.
 * ===========================================================================
 */
#if !defined(HAETAE_MODE) || HAETAE_MODE != 5
#    error \
        "The CUDA port implements HAETAE-260 (HAETAE_MODE 5) only; its device headers pin that geometry as literals. Build against the HAETAE5 reference tree, or use the CPU collector, which covers all three parameter sets. See the comment above for what extending the port would involve."
#endif
#if D != 0
#    error \
        "HAETAE-260 must have D == 0; this reference tree disagrees, so one of the two is not what it claims to be."
#endif

void hpa_ref_get_params(hpa_ref_params *p)
{
    p->n = N;
    p->k = K;
    p->l = L;
    p->m = M;
    p->d = D;
    p->pkbytes = HAETAE_CRYPTO_PUBLICKEYBYTES;
    p->skbytes = HAETAE_CRYPTO_SECRETKEYBYTES;
    p->crypto_bytes = HAETAE_CRYPTO_BYTES;
    p->alpha_hint = ALPHA_HINT;
    p->ln = LN;
    p->b0sq = (uint64_t)B0SQ;
    p->b1sq = (uint64_t)B1SQ;
    p->base_enc_h = BASE_ENC_H;
    p->base_enc_hb_z1 = BASE_ENC_HB_Z1;
}

void hpa_ref_expand_key(const uint8_t *pk, const uint8_t *sk,
                        int32_t *A1_out, int32_t *s1_out, int32_t *s2_out,
                        uint8_t *key_out)
{
    polyvecl A1c[K];
    polyvecm s1c;
    polyveck s2c, bc;
    uint8_t rhoprime[SEEDBYTES];
    unsigned int i, j;

    unpack_sk(A1c, &s1c, &s2c, key_out, (uint8_t *)sk);
    polyvecm_ntt(&s1c);
    polyveck_ntt(&s2c);
    unpack_pk(&bc, rhoprime, (uint8_t *)pk);
    /* D == 1 would rebuild b from rhoprime here; D == 0 stores -2b
     * directly. */
    for (i = 0; i < K; ++i)
        A1c[i].vec[0] = bc.vec[i];

    for (i = 0; i < K; ++i)
        for (j = 0; j < L; ++j)
            memcpy(A1_out + ((size_t)i * L + j) * N, A1c[i].vec[j].coeffs,
                   N * sizeof(int32_t));
    for (i = 0; i < M; ++i)
        memcpy(s1_out + (size_t)i * N, s1c.vec[i].coeffs,
               N * sizeof(int32_t));
    for (i = 0; i < K; ++i)
        memcpy(s2_out + (size_t)i * N, s2c.vec[i].coeffs,
               N * sizeof(int32_t));
}

const char *hpa_ref_keygen(const char *keyfile)
{
    uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES];
    uint8_t sk[HAETAE_CRYPTO_SECRETKEYBYTES];
    polyvecl A1_dummy[K];
    polyvecm s1;
    polyveck s2;
    uint8_t key_dummy[SEEDBYTES];
    uint32_t hdr[5];
    char metafile[4096];
    FILE *f;
    unsigned int i;

    if (crypto_sign_keypair(pk, sk) != 0)
        return "crypto_sign_keypair failed";

    f = fopen(keyfile, "wb");
    if (!f) return "cannot open the key file for writing";
    if (fwrite(pk, 1, sizeof pk, f) != sizeof pk ||
        fwrite(sk, 1, sizeof sk, f) != sizeof sk) {
        fclose(f);
        return "short write on the key file";
    }
    fclose(f);

    /* The meta file carries the secret polynomials in the same NTT-free form
     * unpack_sk produces. It is used only for scoring a recovery attempt after
     * the fact; nothing in the collection path reads it. */
    unpack_sk(A1_dummy, &s1, &s2, key_dummy, sk);
    if ((size_t)snprintf(metafile, sizeof metafile, "%s.meta", keyfile) >=
        sizeof metafile)
        return "key file path too long";
    f = fopen(metafile, "wb");
    if (!f) return "cannot open the meta file for writing";
    hdr[0] = (uint32_t)N;
    hdr[1] = (uint32_t)K;
    hdr[2] = (uint32_t)L;
    hdr[3] = (uint32_t)M;
    hdr[4] = (uint32_t)HAETAE_CRYPTO_PUBLICKEYBYTES;
    if (fwrite(hdr, sizeof hdr[0], 5, f) != 5 ||
        fwrite(pk, 1, sizeof pk, f) != sizeof pk) {
        fclose(f);
        return "short write on the meta file";
    }
    for (i = 0; i < M; i++)
        if (fwrite(s1.vec[i].coeffs, sizeof(int32_t), N, f) != (size_t)N) {
            fclose(f);
            return "short write on the meta file";
        }
    for (i = 0; i < K; i++)
        if (fwrite(s2.vec[i].coeffs, sizeof(int32_t), N, f) != (size_t)N) {
            fclose(f);
            return "short write on the meta file";
        }
    fclose(f);
    return NULL;
}
