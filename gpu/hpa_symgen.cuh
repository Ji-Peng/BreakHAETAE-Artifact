/**
 * hpa_symgen.cuh -- CUDA port of the HAETAE-260 *symmetric* components.
 *
 * Scope (this file owns exactly these, at HAETAE_MODE=5 / K=4, L=7, N=256,
 * Q=64513, TAU=128, ALPHA_HINT=256):
 *
 *   A. the seed schedule      mu      = SHAKE256(pk_prefix || m)          [64 B]
 *                             seedbuf = SHAKE256(key || mu)               [64 B]
 *                             b       = SHAKE256(seed || ni_le16)[0]      [1 B]
 *   B. ExpandA                rej_uniform / poly_uniform (SHAKE128 stream)
 *   C. the packers            poly_lsb, poly_pack_lsb,
 *                             poly_pack_highbits, polyveck_pack_highbits
 *   D. the challenge          poly_challenge, MODE=5 branch
 *
 * Everything here is a transcription of, in order,
 *   ref/sampler.c                  (rej_uniform)
 *   ref/poly.c                     (poly_uniform, poly_uniform_4x,
 *                                   poly_lsb, poly_challenge,
 *                                   poly_pack_highbits, poly_pack_lsb)
 *   ref/polyvec.c                  (polyveck_pack_highbits)
 *   ref/polymat.c                  (polymatkl_expand nonce schedule)
 *   ref/polyfix.c                  (branch-bit tail of sample_hyperball)
 *   collector/src/collector.c      (mu / seedbuf schedule)
 *
 * `ref/` is third_party/haetae-ref/HAETAE5/avx2, the tree
 * scripts/fetch_reference.sh fetches from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2).  HAETAE_MODE 5 is set by that directory's
 * config.h, not by -D.
 *
 * DERIVATIVE WORK.  This file is a derivative work of that reference tree: a
 * hand transcription of the routines listed above, written to be bit-exact
 * against them.  It is the authors' own code under the MIT licence in
 * ../LICENSE and carries no upstream source text.  It implements HAETAE-260
 * only.  What is tested is agreement with the reference's own compiled
 * routines on the KAT stream (kat_symgen_gen links them and its return values
 * are the expected values), and above that byte-identity with our CPU
 * collector on the record stream.  No signature produced through this file is
 * checked by the reference verifier.
 *
 * TWO THINGS THAT ARE EASY TO GET WRONG AND ARE DELIBERATE HERE.
 *
 * 1. poly_challenge absorbs only the FIRST 32 BYTES of mu. The collector
 *    computes mu as CRHBYTES=64 bytes, but the prototype is
 *    `poly_challenge(..., const uint8_t mu[SEEDBYTES])` and the absorb length
 *    is SEEDBYTES=32. The upper 32 bytes of mu never reach the challenge.
 *    Reproduced, not "fixed".
 *
 * 2. What actually runs in the collector for ExpandA is poly_uniform_4x
 *    (SHAKE128 x4 AVX2), not the scalar poly_uniform. The two are only
 *    equivalent because SHAKE128_RATE=168 is even, so poly_uniform's
 *    `off = buflen % 2` carry is always 0 and never actually carries a byte.
 *    That equivalence is not assumed -- kat_symgen_gen.c test 6 checks it
 *    lane-by-lane against the real AVX2 4x path, which is the code the
 *    collector
 *    executes. The port below is written against the scalar semantics and is
 *    valid only because that check passes.
 */
#ifndef HPA_SYMGEN_CUH
#define HPA_SYMGEN_CUH

#include "hpa_keccak.cuh"

#define HPA_N 256
#define HPA_K 4
#define HPA_L 7
#define HPA_M (HPA_L - 1)
#define HPA_Q 64513
#define HPA_SEEDBYTES 32
#define HPA_CRHBYTES 64
#define HPA_POLYC_PACKEDBYTES 32
#define HPA_POLY_HIGHBITS_PACKEDBYTES (HPA_N * 9 / 8) /* 288 */
#define HPA_POLYVECK_HIGHBITS_PACKEDBYTES (HPA_POLY_HIGHBITS_PACKEDBYTES * HPA_K) /* 1152 */
#define HPA_CHAL_INBYTES (HPA_POLYVECK_HIGHBITS_PACKEDBYTES + HPA_POLYC_PACKEDBYTES) /* 1184 */

/* POLY_UNIFORM_NBLOCKS = ceil(512 / 168) = 4 */
#define HPA_POLY_UNIFORM_NBLOCKS 4
#define HPA_POLY_UNIFORM_BUFLEN (HPA_POLY_UNIFORM_NBLOCKS * SHAKE128_RATE) /* 672 */

/* ===================== B. ExpandA ===================== */

/* sampler.c rej_uniform, verbatim. Returns the number of coefficients written. */
__device__ __forceinline__ unsigned int hpa_rej_uniform(int32_t *a,
                                                         unsigned int len,
                                                         const uint8_t *buf,
                                                         unsigned int buflen)
{
    unsigned int ctr, pos;
    uint32_t t;

    ctr = pos = 0;
    while (ctr < len && pos + 2 <= buflen) {
        t = buf[pos++];
        t |= (uint32_t)buf[pos++] << 8;

        if (t < HPA_Q) a[ctr++] = (int32_t)t;
    }
    return ctr;
}

/* poly.c poly_uniform, literal: materialise the whole 4-block buffer, run
 * rej_uniform over it, then refill one block at a time carrying `buflen % 2`
 * bytes forward. Kept as the reference-shaped variant so the streamed one
 * below has something exact to be compared against. */
__device__ __forceinline__ void hpa_poly_uniform_faithful(
    int32_t *a, const uint8_t *seed, uint32_t seedlen, uint16_t nonce)
{
    unsigned int i, ctr, off;
    unsigned int buflen = HPA_POLY_UNIFORM_BUFLEN;
    uint8_t buf[HPA_POLY_UNIFORM_BUFLEN + 1];
    hpa_keccak_state state;

    hpa_shake128_stream_init(&state, seed, seedlen, nonce);
    hpa_shake128_squeeze(buf, HPA_POLY_UNIFORM_NBLOCKS * SHAKE128_RATE,
                          &state);

    ctr = hpa_rej_uniform(a, HPA_N, buf, buflen);

    while (ctr < HPA_N) {
        off = buflen % 2;
        for (i = 0; i < off; ++i) buf[i] = buf[buflen - off + i];

        hpa_shake128_squeeze(buf + off, SHAKE128_RATE, &state);
        buflen = SHAKE128_RATE + off;
        ctr += hpa_rej_uniform(a + ctr, HPA_N - ctr, buf, buflen);
    }
}

/* The variant a production kernel wants: never materialise 672 bytes, consume
 * one 168-byte block at a time straight out of the sponge state.
 *
 * WHY THIS IS BIT-IDENTICAL, not just "statistically the same":
 *   - rej_uniform consumes strictly 2-byte pairs starting at pos 0, and
 *     SHAKE128_RATE = 168 is even, so a pair NEVER straddles a block boundary;
 *     splitting the 672-byte scan into four 168-byte scans visits exactly the
 *     same pairs in exactly the same order.
 *   - the `off = buflen % 2` carry in the reference is provably always 0
 *     (672 % 2 == 0, then 168 % 2 == 0 forever), so no byte is ever carried.
 *   - bytes left unconsumed when ctr reaches N are discarded by the reference
 *     too, and the sponge state is dropped with the poly, so stopping early
 *     cannot change any output.
 * KAT test 5 compares this against hpa_poly_uniform_faithful AND against the
 * CPU reference on the same inputs, so the argument above is checked, not
 * merely asserted. */
__device__ __forceinline__ void hpa_poly_uniform_stream(
    int32_t *a, const uint8_t *seed, uint32_t seedlen, uint16_t nonce)
{
    hpa_keccak_state state;
    uint8_t blk[SHAKE128_RATE];
    unsigned int ctr = 0;

    hpa_shake128_stream_init(&state, seed, seedlen, nonce);

    /* The reference squeezes the first 4 blocks in one call; whether we do
     * that in one call or four is immaterial because a squeeze of a whole
     * number of blocks leaves the sponge position at 0 either way. Three
     * blocks only carry 252 pairs, so this loop always runs at least 4 times
     * and never terminates early relative to the reference. */
    while (ctr < HPA_N) {
        hpa_shake128_squeeze(blk, SHAKE128_RATE, &state);
        ctr += hpa_rej_uniform(a + ctr, HPA_N - ctr, blk, SHAKE128_RATE);
    }
}

/* polymat.c polymatkl_expand, K==4 && L==7 branch: the nonce for A[i][j+1] is
 * (i << 8) + j, i in [0,K), j in [0,M). NOTE: the reference then applies
 * poly_nttunpack, which belongs to the NTT component and is deliberately NOT
 * done here -- this function returns the pre-unpack rejection-sampled
 * coefficients, which is the well-defined boundary between the two components. */
__device__ __forceinline__ uint16_t hpa_expandA_nonce(int i, int j)
{
    return (uint16_t)((i << 8) + j);
}

/* ===================== A. seed schedule ===================== */

/* Collector lines 181-185:
 *   mu      = SHAKE256(sk[0 .. HAETAE_CRYPTO_PUBLICKEYBYTES) || m)   64 bytes
 *   seedbuf = SHAKE256(key[0..32) || mu[0..64))                      64 bytes */
__device__ __forceinline__ void hpa_seed_schedule(
    uint8_t mu[64], uint8_t seedbuf[64], const uint8_t *pk_prefix,
    uint32_t pk_prefix_len, const uint8_t *m, uint32_t mlen,
    const uint8_t key[32])
{
    hpa_keccak_state st;
    hpa_shake256_absorb_twice(&st, pk_prefix, pk_prefix_len, m, mlen);
    hpa_shake256_squeeze(mu, HPA_CRHBYTES, &st);
    hpa_shake256_absorb_twice(&st, key, HPA_SEEDBYTES, mu, HPA_CRHBYTES);
    hpa_shake256_squeeze(seedbuf, HPA_CRHBYTES, &st);
}

/* polyfix.c, tail of polyfixveclk_sample_hyperball:
 *   tmp = seed[0..CRHBYTES) || (ni & 0xff) || (ni >> 8);  b = SHAKE256(tmp)[0] */
__device__ __forceinline__ uint8_t hpa_branch_bit(const uint8_t seed[64],
                                                   uint16_t ni)
{
    uint8_t tmp[HPA_CRHBYTES + 2];
    uint8_t b;
    for (int i = 0; i < HPA_CRHBYTES; i++) tmp[i] = seed[i];
    tmp[HPA_CRHBYTES + 0] = (uint8_t)(ni >> 0);
    tmp[HPA_CRHBYTES + 1] = (uint8_t)(ni >> 8);
    hpa_shake256(&b, 1, tmp, HPA_CRHBYTES + 2);
    return b;
}

/* ===================== C. packers ===================== */

/* poly.c poly_lsb: coefficient-wise AND with 1. */
__device__ __forceinline__ void hpa_poly_lsb(int32_t *a0, const int32_t *a)
{
    for (int i = 0; i < HPA_N; i++) a0[i] = a[i] & 1;
}

/* poly.c poly_pack_lsb: 1 bit per coefficient, LSB-first within each byte. */
__device__ __forceinline__ void hpa_poly_pack_lsb(uint8_t *buf,
                                                   const int32_t *a)
{
    for (int i = 0; i < HPA_N; i++) {
        if ((i % 8) == 0) buf[i / 8] = 0;
        buf[i / 8] |= (uint8_t)((a[i] & 1) << (i % 8));
    }
}

/* poly.c poly_pack_highbits: 9 bits per coefficient, 8 coefficients into 9
 * bytes. Transcribed constant by constant -- the shift/mask constants are
 * asymmetric
 * and re-deriving them is exactly how a silent off-by-one gets in. */
__device__ __forceinline__ void hpa_poly_pack_highbits(uint8_t *buf,
                                                        const int32_t *a)
{
    for (int i = 0; i < HPA_N / 8; i++) {
        buf[9 * i + 0] = (uint8_t)(a[8 * i + 0] & 0xff);

        buf[9 * i + 1] = (uint8_t)((a[8 * i + 0] >> 8) & 0x01);
        buf[9 * i + 1] |= (uint8_t)((a[8 * i + 1] << 1) & 0xff);

        buf[9 * i + 2] = (uint8_t)((a[8 * i + 1] >> 7) & 0x03);
        buf[9 * i + 2] |= (uint8_t)((a[8 * i + 2] << 2) & 0xff);

        buf[9 * i + 3] = (uint8_t)((a[8 * i + 2] >> 6) & 0x07);
        buf[9 * i + 3] |= (uint8_t)((a[8 * i + 3] << 3) & 0xff);

        buf[9 * i + 4] = (uint8_t)((a[8 * i + 3] >> 5) & 0x0f);
        buf[9 * i + 4] |= (uint8_t)((a[8 * i + 4] << 4) & 0xff);

        buf[9 * i + 5] = (uint8_t)((a[8 * i + 4] >> 4) & 0x1f);
        buf[9 * i + 5] |= (uint8_t)((a[8 * i + 5] << 5) & 0xff);

        buf[9 * i + 6] = (uint8_t)((a[8 * i + 5] >> 3) & 0x3f);
        buf[9 * i + 6] |= (uint8_t)((a[8 * i + 6] << 6) & 0xff);

        buf[9 * i + 7] = (uint8_t)((a[8 * i + 6] >> 2) & 0x7f);
        buf[9 * i + 7] |= (uint8_t)((a[8 * i + 7] << 7) & 0xff);

        buf[9 * i + 8] = (uint8_t)((a[8 * i + 7] >> 1) & 0xff);
    }
}

__device__ __forceinline__ void hpa_polyveck_pack_highbits(uint8_t *buf,
                                                            const int32_t *v)
{
    for (int i = 0; i < HPA_K; i++)
        hpa_poly_pack_highbits(buf + i * HPA_POLY_HIGHBITS_PACKEDBYTES,
                                v + i * HPA_N);
}

/* ===================== D. challenge ===================== */

__device__ __forceinline__ uint8_t hpa_hamming_weight_8(uint8_t x)
{
    x = (uint8_t)((x & 0x55) + ((x >> 1) & 0x55));
    x = (uint8_t)((x & 0x33) + ((x >> 2) & 0x33));
    x = (uint8_t)((x & 0x0F) + ((x >> 4) & 0x0F));
    return x;
}

/* The post-squeeze half of poly_challenge (MODE=5): 32 squeezed bytes -> c.
 *
 * The mask arithmetic is transcribed with the reference's exact integer types
 * because they are load-bearing:
 *   `cond = 128 - hwt` is computed in UNSIGNED int, so hwt > 128 wraps and
 *   `(cond >> 8) & 0xff` becomes 0xff; hwt < 128 gives cond in [1,128] and
 *   mask 0; hwt == 128 gives cond == 0 and the tie is broken by w0, i.e. by
 *   bit 0 of the first squeezed byte. Net effect: the challenge always has
 *   Hamming weight <= TAU = 128.
 * Split out as its own function so the mask logic can be swept over ALL 257
 * possible Hamming weights, including the ones a real SHAKE will never
 * produce. */
__device__ __forceinline__ void hpa_challenge_finalize(int32_t *c,
                                                        const uint8_t buf_in[32],
                                                        uint8_t *out_mask,
                                                        uint32_t *out_hwt)
{
    unsigned int i, hwt = 0, cond = 0;
    uint8_t mask = 0, w0 = 0;
    uint8_t buf[32];

    for (i = 0; i < 32; ++i) buf[i] = buf_in[i];
    for (i = 0; i < 32; ++i) hwt += hpa_hamming_weight_8(buf[i]);

    cond = (128u - hwt);
    mask = (uint8_t)(0xff & (cond >> 8));
    w0 = (uint8_t)(-(int)(buf[0] & 1));
    mask = (uint8_t)(w0 ^ ((-(int)((!!cond) & 1)) & (mask ^ w0)));

    for (i = 0; i < 32; ++i) {
        buf[i] ^= mask;
        c[8 * i + 0] = buf[i] & 1;
        c[8 * i + 1] = (buf[i] >> 1) & 1;
        c[8 * i + 2] = (buf[i] >> 2) & 1;
        c[8 * i + 3] = (buf[i] >> 3) & 1;
        c[8 * i + 4] = (buf[i] >> 4) & 1;
        c[8 * i + 5] = (buf[i] >> 5) & 1;
        c[8 * i + 6] = (buf[i] >> 6) & 1;
        c[8 * i + 7] = (buf[i] >> 7) & 1;
    }
    if (out_mask) *out_mask = mask;
    if (out_hwt) *out_hwt = hwt;
}

/* Full poly_challenge, MODE=5.
 * mu is absorbed with length SEEDBYTES = 32, NOT CRHBYTES. See the file header. */
__device__ __forceinline__ void hpa_poly_challenge(int32_t *c,
                                                    const uint8_t *highbits_lsb,
                                                    const uint8_t *mu,
                                                    uint8_t *out_buf32,
                                                    uint8_t *out_mask,
                                                    uint32_t *out_hwt)
{
    hpa_keccak_state st;
    uint8_t buf[32];

    hpa_shake256_absorb_twice(&st, highbits_lsb, HPA_CHAL_INBYTES, mu,
                               HPA_SEEDBYTES);
    hpa_shake256_squeeze(buf, 32, &st);

    if (out_buf32)
        for (int i = 0; i < 32; i++) out_buf32[i] = buf[i];

    hpa_challenge_finalize(c, buf, out_mask, out_hwt);
}

#endif /* HPA_SYMGEN_CUH */
