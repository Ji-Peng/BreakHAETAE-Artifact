/**
 * hpa_keccak.cuh -- device-side Keccak-f[1600] / SHAKE128 / SHAKE256.
 *
 * This is the sponge that every symmetric component of the HAETAE-260 signer
 * sits on: ExpandA (SHAKE128), the seed schedule and the challenge (SHAKE256),
 * the branch bit, and the hyperball sampler's byte stream.
 *
 * PROVENANCE. The permutation `keccakf` and the round-constant table are a
 * standard transcription of Keccak-f[1600] and were validated against a
 * SHAKE256("") known-answer test before anything was built on them. Everything
 * above the permutation (absorb, finalize, squeeze, and the incremental
 * position bookkeeping) is a derivative work of
 *   third_party/haetae-ref/common/Keccak_avx2/fips202.c
 * and follows it step for step, INCLUDING its unusual incremental convention
 * (`s[25]` holds the number of *not yet squeezed* bytes left in the current
 * block, and the extract offset is `r - s[25]`). Getting that convention
 * wrong is invisible for a single squeeze and wrong for the second one, so it
 * is reproduced rather than re-derived, and KAT test 1 exercises multi-call
 * squeezes across block boundaries on purpose.
 *
 * That tree is fetched by scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c, where the file is
 * common/Keccak_avx2/fips202.c.  Note common/ is a SIBLING of the
 * parameter-set directories (HAETAE2/ HAETAE3/ HAETAE5/), not a child of one,
 * so this file is shared across parameter sets.
 *
 * Endianness: the Keccak state is absorbed/extracted little-endian, so byte i
 * of the rate lives in bits 8*(i%8) of lane i/8. All the byte<->lane traffic
 * below uses that and nothing else.
 *
 * LICENCE.  This file is the authors' own code under the MIT licence in
 * ../LICENSE.  It carries no upstream source text; the two generated headers
 * that do carry upstream tables are named in ../THIRD_PARTY_NOTICES.md.  What
 * is tested is the component KAT above plus byte-identity with our CPU
 * collector on the record stream; no signature is checked by the reference
 * verifier.
 */
#ifndef HPA_KECCAK_CUH
#define HPA_KECCAK_CUH

#include <stdint.h>

#define SHAKE128_RATE 168
#define SHAKE256_RATE 136

__device__ __constant__ uint64_t d_keccak_rc[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

__device__ __forceinline__ uint64_t hpa_rol(uint64_t x, int n)
{
    return (x << n) | (x >> (64 - n));
}

/* Keccak-f[1600]. Standalone, KAT'd against SHAKE256("") before use. */
__device__ __forceinline__ void hpa_keccakf(uint64_t s[25])
{
#pragma unroll 1
    for (int r = 0; r < 24; r++) {
        uint64_t c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
        uint64_t c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
        uint64_t c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
        uint64_t c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
        uint64_t c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];
        uint64_t d0 = c4 ^ hpa_rol(c1, 1), d1 = c0 ^ hpa_rol(c2, 1);
        uint64_t d2 = c1 ^ hpa_rol(c3, 1), d3 = c2 ^ hpa_rol(c4, 1);
        uint64_t d4 = c3 ^ hpa_rol(c0, 1);
        uint64_t b[25];
        b[0]  = s[0] ^ d0;
        b[10] = hpa_rol(s[1] ^ d1, 1);
        b[20] = hpa_rol(s[2] ^ d2, 62);
        b[5]  = hpa_rol(s[3] ^ d3, 28);
        b[15] = hpa_rol(s[4] ^ d4, 27);
        b[16] = hpa_rol(s[5] ^ d0, 36);
        b[1]  = hpa_rol(s[6] ^ d1, 44);
        b[11] = hpa_rol(s[7] ^ d2, 6);
        b[21] = hpa_rol(s[8] ^ d3, 55);
        b[6]  = hpa_rol(s[9] ^ d4, 20);
        b[7]  = hpa_rol(s[10] ^ d0, 3);
        b[17] = hpa_rol(s[11] ^ d1, 10);
        b[2]  = hpa_rol(s[12] ^ d2, 43);
        b[12] = hpa_rol(s[13] ^ d3, 25);
        b[22] = hpa_rol(s[14] ^ d4, 39);
        b[23] = hpa_rol(s[15] ^ d0, 41);
        b[8]  = hpa_rol(s[16] ^ d1, 45);
        b[18] = hpa_rol(s[17] ^ d2, 15);
        b[3]  = hpa_rol(s[18] ^ d3, 21);
        b[13] = hpa_rol(s[19] ^ d4, 8);
        b[14] = hpa_rol(s[20] ^ d0, 18);
        b[24] = hpa_rol(s[21] ^ d1, 2);
        b[9]  = hpa_rol(s[22] ^ d2, 61);
        b[19] = hpa_rol(s[23] ^ d3, 56);
        b[4]  = hpa_rol(s[24] ^ d4, 14);
#pragma unroll
        for (int i = 0; i < 25; i += 5) {
            s[i + 0] = b[i + 0] ^ ((~b[i + 1]) & b[i + 2]);
            s[i + 1] = b[i + 1] ^ ((~b[i + 2]) & b[i + 3]);
            s[i + 2] = b[i + 2] ^ ((~b[i + 3]) & b[i + 4]);
            s[i + 3] = b[i + 3] ^ ((~b[i + 4]) & b[i + 0]);
            s[i + 4] = b[i + 4] ^ ((~b[i + 0]) & b[i + 1]);
        }
        s[0] ^= d_keccak_rc[r];
    }
}

/* Incremental sponge state, same shape as the reference's keccak_state:
 *   s[0..24] = the permutation state
 *   pos      = reference s[25]. During absorb it is "bytes already absorbed
 *              into the current block"; during squeeze it is "bytes still
 *              available in the current block". The reference overloads the
 *              same slot for both, and so do we, because the transition
 *              (finalize sets it to 0) is what makes the first squeeze
 *              permute before extracting. */
typedef struct {
    uint64_t s[25];
    uint32_t pos;
} hpa_keccak_state;

__device__ __forceinline__ void hpa_keccak_init(hpa_keccak_state *st)
{
#pragma unroll
    for (int i = 0; i < 25; i++) st->s[i] = 0;
    st->pos = 0;
}

__device__ __forceinline__ void hpa_state_addbytes(uint64_t *s,
                                                    const uint8_t *m,
                                                    uint32_t offset,
                                                    uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        uint32_t o = offset + i;
        s[o >> 3] ^= ((uint64_t)m[i]) << (8 * (o & 7));
    }
}

__device__ __forceinline__ void hpa_state_extract(const uint64_t *s,
                                                   uint8_t *h,
                                                   uint32_t offset,
                                                   uint32_t len)
{
    for (uint32_t i = 0; i < len; i++) {
        uint32_t o = offset + i;
        h[i] = (uint8_t)(s[o >> 3] >> (8 * (o & 7)));
    }
}

/* Mirrors keccak_absorb() in the reference, incremental and re-entrant. */
__device__ __forceinline__ void hpa_keccak_absorb(hpa_keccak_state *st,
                                                   uint32_t r,
                                                   const uint8_t *m,
                                                   size_t mlen)
{
    if (st->pos && mlen + st->pos >= r) {
        uint32_t c = r - st->pos;
        hpa_state_addbytes(st->s, m, st->pos, c);
        hpa_keccakf(st->s);
        mlen -= c;
        m += c;
        st->pos = 0;
    }
    while (mlen >= r) {
        hpa_state_addbytes(st->s, m, 0, r);
        hpa_keccakf(st->s);
        mlen -= r;
        m += r;
    }
    hpa_state_addbytes(st->s, m, st->pos, (uint32_t)mlen);
    st->pos += (uint32_t)mlen;
}

/* Mirrors keccak_finalize(): domain byte at pos, 0x80 at r-1, pos := 0. */
__device__ __forceinline__ void hpa_keccak_finalize(hpa_keccak_state *st,
                                                     uint32_t r, uint8_t p)
{
    st->s[st->pos >> 3] ^= ((uint64_t)p) << (8 * (st->pos & 7));
    st->s[(r - 1) >> 3] ^= ((uint64_t)0x80) << (8 * ((r - 1) & 7));
    st->pos = 0;
}

/* Mirrors keccak_squeeze() EXACTLY, including the degenerate zero-length
 * first extract that only exists to trigger the leading permutation. */
__device__ __forceinline__ void hpa_keccak_squeeze(uint8_t *h, size_t outlen,
                                                    hpa_keccak_state *st,
                                                    uint32_t r)
{
    while (outlen > st->pos) {
        hpa_state_extract(st->s, h, r - st->pos, st->pos);
        hpa_keccakf(st->s);
        h += st->pos;
        outlen -= st->pos;
        st->pos = r;
    }
    hpa_state_extract(st->s, h, r - st->pos, (uint32_t)outlen);
    st->pos -= (uint32_t)outlen;
}

/* ---- convenience wrappers matching symmetric-shake.c ---- */

__device__ __forceinline__ void hpa_shake256_absorb_once(
    hpa_keccak_state *st, const uint8_t *in1, size_t len1)
{
    hpa_keccak_init(st);
    hpa_keccak_absorb(st, SHAKE256_RATE, in1, len1);
    hpa_keccak_finalize(st, SHAKE256_RATE, 0x1F);
}

__device__ __forceinline__ void hpa_shake256_absorb_twice(
    hpa_keccak_state *st, const uint8_t *in1, size_t len1,
    const uint8_t *in2, size_t len2)
{
    hpa_keccak_init(st);
    hpa_keccak_absorb(st, SHAKE256_RATE, in1, len1);
    hpa_keccak_absorb(st, SHAKE256_RATE, in2, len2);
    hpa_keccak_finalize(st, SHAKE256_RATE, 0x1F);
}

__device__ __forceinline__ void hpa_shake256_squeeze(uint8_t *out,
                                                      size_t outlen,
                                                      hpa_keccak_state *st)
{
    hpa_keccak_squeeze(out, outlen, st, SHAKE256_RATE);
}

/* One-shot SHAKE256, the form used for the branch bit. */
__device__ __forceinline__ void hpa_shake256(uint8_t *out, size_t outlen,
                                              const uint8_t *in, size_t inlen)
{
    hpa_keccak_state st;
    hpa_shake256_absorb_once(&st, in, inlen);
    hpa_keccak_squeeze(out, outlen, &st, SHAKE256_RATE);
}

/* SHAKE128 stream init, derived from haetae_shake128_stream_init():
 * absorb(seed, SEEDBYTES) then absorb(nonce_le16, 2). */
__device__ __forceinline__ void hpa_shake128_stream_init(
    hpa_keccak_state *st, const uint8_t *seed, uint32_t seedlen,
    uint16_t nonce)
{
    uint8_t t[2];
    t[0] = (uint8_t)nonce;
    t[1] = (uint8_t)(nonce >> 8);
    hpa_keccak_init(st);
    hpa_keccak_absorb(st, SHAKE128_RATE, seed, seedlen);
    hpa_keccak_absorb(st, SHAKE128_RATE, t, 2);
    hpa_keccak_finalize(st, SHAKE128_RATE, 0x1F);
}

__device__ __forceinline__ void hpa_shake128_squeeze(uint8_t *out,
                                                      size_t outlen,
                                                      hpa_keccak_state *st)
{
    hpa_keccak_squeeze(out, outlen, st, SHAKE128_RATE);
}

#endif /* HPA_KECCAK_CUH */
