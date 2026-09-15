/* kat_ntt_format.h -- wire format shared by kat_ntt_gen (C, links the
 * reference) and kat_ntt_check (CUDA).  Stream layout:
 *
 *   kat_hdr
 *   nitems x { uint32 class ; int32 in[in_words] ; int32 out[out_words] }
 *
 * Inputs travel with the item on purpose: the checker never regenerates
 * them, so the two sides cannot silently drift apart the way a shared-PRNG
 * design would.
 */
#ifndef KAT_NTT_FORMAT_H
#define KAT_NTT_FORMAT_H

#include <stdint.h>

#define KAT_MAGIC "HPANTT1"

enum {
    OP_NTT = 0,
    OP_INVNTT = 1,
    OP_NTTUNPACK = 2,
    OP_POINTWISE = 3,
    OP_POINTWISE_ACC = 4,
    /* the composed per-attempt call of hpa_collector.c lines 195-197:
     *   polyvecl_ntt(z1rnd); polymatkl_pointwise_montgomery(Ay,A1,z1rnd);
     *   polyveck_invntt_tomont(Ay)
     * Individually-exact stages compose exactly, but this is the sequence
     * the signer runs, so it is checked as a sequence rather than argued
     * about. */
    OP_MATVEC = 5
};

enum {
    KC_ZERO = 0,
    KC_CONSTEXT = 1,
    KC_UNIFQ = 2,
    KC_CENTQ = 3,
    KC_EIGHTQ = 4,
    KC_FULL32 = 5,
    KC_EXTREME = 6,
    KC_IMPULSE = 7,
    KC_BINARY = 8,
    KC_REAL = 9,
    KC_NCLASS = 10
};

typedef struct {
    char magic[8];
    uint32_t op;
    uint32_t nitems;
    uint32_t in_words;
    uint32_t out_words;
    uint32_t mode;
    uint32_t n;
    uint32_t k;
    uint32_t l;
} kat_hdr;

#ifndef KAT_N
#    define KAT_N 256
#endif
#ifndef KAT_L
#    define KAT_L 7
#endif
#ifndef KAT_K
#    define KAT_K 4
#endif

static inline int kat_in_words(uint32_t op)
{
    switch (op) {
        case OP_NTT:
        case OP_INVNTT:
        case OP_NTTUNPACK:
            return KAT_N;
        case OP_POINTWISE:
            return 2 * KAT_N;
        case OP_POINTWISE_ACC:
            return 2 * KAT_L * KAT_N;
        case OP_MATVEC:
            return (KAT_L + KAT_K * KAT_L) * KAT_N; /* z1rnd | A1[K][L] */
    }
    return 0;
}

static inline int kat_out_words(uint32_t op)
{
    return (op == OP_MATVEC) ? KAT_K * KAT_N : KAT_N;
}

static inline const char *kat_op_name(uint32_t op)
{
    switch (op) {
        case OP_NTT:
            return "ntt_avx";
        case OP_INVNTT:
            return "invntt_avx";
        case OP_NTTUNPACK:
            return "nttunpack_avx";
        case OP_POINTWISE:
            return "pointwise_avx";
        case OP_POINTWISE_ACC:
            return "pointwise_acc_avx";
        case OP_MATVEC:
            return "ntt+matvec+invntt";
    }
    return "?";
}

static inline const char *kat_class_name(uint32_t c)
{
    switch (c) {
        case KC_ZERO:
            return "zero";
        case KC_CONSTEXT:
            return "const-extreme";
        case KC_UNIFQ:
            return "uniform[0,Q)";
        case KC_CENTQ:
            return "uniform(-Q,Q)";
        case KC_EIGHTQ:
            return "uniform[-8Q,8Q]";
        case KC_FULL32:
            return "uniform-int32-wrap";
        case KC_EXTREME:
            return "extreme-table";
        case KC_IMPULSE:
            return "impulse";
        case KC_BINARY:
            return "binary{0,1}";
        case KC_REAL:
            return "real-signer";
    }
    return "?";
}

#endif
