/*
 * kat_rejpack_format.h -- the wire format between kat_rejpack_gen (gcc,
 * links the pristine reference) and kat_rejpack_check (nvcc, runs the
 * device code).
 *
 * The two talk over a pipe: every item carries its INPUT next to the
 * reference's OUTPUT, so the checker never has to reproduce a PRNG and
 * cannot drift from the generator.
 *
 * The constants below are duplicated from params.h ON PURPOSE, and the
 * generator refuses to run if they disagree with it. The device header
 * hpa_rejpack.cuh hardcodes the same values; if params.h ever changes,
 * the KAT must fail loudly rather than quietly validate the GPU against a
 * stale expectation.
 */
#ifndef KAT_REJPACK_FORMAT_H
#define KAT_REJPACK_FORMAT_H

#include <stdint.h>

#define KAT_N 256
#define KAT_K 4
#define KAT_L 7

#define KAT_B0SQ 499239142ULL
#define KAT_B1SQ 498849991ULL
#define KAT_M_H 33
#define KAT_OFFSET_H 471
#define KAT_H_CUT 16
#define KAT_M_HB_Z1 19
#define KAT_OFFSET_HB_Z1 9
#define KAT_BASE_ENC_H 358
#define KAT_BASE_ENC_HB_Z1 501
#define KAT_CRYPTO_BYTES 2948

#define KAT_SECT_ENCODE 1
#define KAT_SECT_NORM 2
#define KAT_SECT_DECOMP 3
#define KAT_SECT_EOF 0xffffffffu

typedef struct {
    uint32_t sect;
    uint32_t nitems;
} kat_hdr;

/* KAT_SECT_ENCODE item: h[N*K] i32, hb[N*L] i32, then this. */
typedef struct {
    uint32_t size_h;  /* encode_h return value, 0 == bail */
    uint32_t size_hb; /* encode_hb_z1 return value */
    uint8_t reject;   /* pack_sig return value */
    uint8_t pad[3];
} kat_encode_item;

/* KAT_SECT_NORM item: a[L*N] i32, b[K*N] i32, then this. */
typedef struct {
    uint64_t sq; /* polyfixveclk_sqnorm2 */
    uint8_t b;   /* branch byte */
    uint8_t reject1;
    uint8_t reject2;
    uint8_t pad;
} kat_norm_item;

/* KAT_SECT_DECOMP item: in[N], highbits[N], lowbits[N], compose[N] -- all
 * i32, no trailing struct. */

#endif /* KAT_REJPACK_FORMAT_H */
