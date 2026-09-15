/* R0: is sample_gauss_N_4x (what HAETAE-260 actually runs) bit-identical to the
 * scalar sample_gauss_N?
 *
 * The Scout plan says "prove it, and if they differ, match the 4x path".  This
 * harness calls BOTH reference functions on the same (seed, nonce, len) and
 * byte-compares samples[], signs[] and the sqsum contribution.
 *
 * It also measures the attained ranges of the per-candidate intermediates
 * (x, exp_in, sqr limbs, |a| inside approx_exp) so no kernel has to trust the
 * "exp_in well below 2^25" comment in sampler.c -- which is false.
 *
 * Builds against the HAETAE-260 reference tree, which is NOT modified:
 * sampler.c is #included so that its static routines become reachable.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "params.h"
#include "sampler.h"

/* Reach the static scalar per-candidate routine.  sampler.c also defines the
 * non-static sample_gauss / sample_gauss_N, so this TU must be linked WITHOUT
 * a separate sampler.o. */
#include "sampler.c"

static uint64_t xs;
static uint8_t rnd8(void)
{
    xs ^= xs << 13;
    xs ^= xs >> 7;
    xs ^= xs << 17;
    return (uint8_t)(xs >> 24);
}

int main(int argc, char **argv)
{
    size_t ncall = (argc > 1) ? (size_t)strtoull(argv[1], 0, 0) : 4096;
    xs = (argc > 2) ? strtoull(argv[2], 0, 0) : 0x9e3779b97f4a7c15ULL;

    uint64_t *s4 = malloc(sizeof(uint64_t) * (N + 1) * 4);
    uint64_t *s1 = malloc(sizeof(uint64_t) * (N + 1) * 4);
    uint8_t sg4[4][N / 8 + 8], sg1[4][N / 8 + 8];
    size_t bad_samples = 0, bad_signs = 0, bad_sqsum = 0, ncmp = 0;
    size_t bad_calls = 0;

    /* range probes, measured on the scalar per-candidate routine over the same
     * byte stream shape */
    uint64_t max_x = 0, max_expin = 0, max_sq0 = 0, max_sq1 = 0, nprobe = 0;
    uint64_t max_r = 0;

    for (size_t c = 0; c < ncall; c++) {
        uint8_t seed[CRHBYTES];
        for (int i = 0; i < CRHBYTES; i++) seed[i] = rnd8();
        uint16_t n0 = (uint16_t)(c * 4 + 0), n1 = (uint16_t)(c * 4 + 1),
                 n2 = (uint16_t)(c * 4 + 2), n3 = (uint16_t)(c * 4 + 3);
        /* the two length shapes the signer uses */
        size_t l0 = (c & 1) ? N + 1 : N, l1 = (c & 1) ? N + 1 : N;
        size_t l2 = N, l3 = (c % 3 == 0) ? 0 : N;

        memset(s4, 0xAA, sizeof(uint64_t) * (N + 1) * 4);
        memset(s1, 0xAA, sizeof(uint64_t) * (N + 1) * 4);
        memset(sg4, 0x55, sizeof sg4);
        memset(sg1, 0x55, sizeof sg1);

        fp96_76 q4 = {{0, 0}}, q1 = {{0, 0}};
        sample_gauss_N_4x(s4, s4 + (N + 1), s4 + 2 * (N + 1),
                          s4 + 3 * (N + 1), sg4[0], sg4[1], sg4[2], sg4[3],
                          &q4, seed, n0, n1, n2, n3, l0, l1, l2, l3);

        size_t len[4] = {l0, l1, l2, l3};
        uint16_t non[4] = {n0, n1, n2, n3};
        for (int j = 0; j < 4; j++) {
            if (!len[j]) continue;
            sample_gauss_N(s1 + (size_t)j * (N + 1), sg1[j], &q1, seed,
                           non[j], len[j]);
        }

        int callbad = 0;
        for (int j = 0; j < 4; j++) {
            if (!len[j]) continue;
            size_t w = len[j] - len[j] % N; /* written coefficients */
            for (size_t i = 0; i < w; i++) {
                ncmp++;
                if (s4[(size_t)j * (N + 1) + i] !=
                    s1[(size_t)j * (N + 1) + i]) {
                    bad_samples++;
                    callbad = 1;
                }
            }
            for (size_t i = 0; i < len[j] / 8; i++)
                if (sg4[j][i] != sg1[j][i]) { bad_signs++; callbad = 1; }
        }
        if (q4.limb48[0] != q1.limb48[0] || q4.limb48[1] != q1.limb48[1]) {
            bad_sqsum++;
            callbad = 1;
        }
        bad_calls += callbad;

        /* range probe on raw 17-byte draws */
        if (c < 64) {
            uint8_t rb[17];
            for (int t = 0; t < 4096; t++) {
                for (int i = 0; i < 17; i++) rb[i] = rnd8();
                uint64_t r;
                fp96_76 sqr;
                uint64_t rand16 = rb[0] | ((uint64_t)rb[1] << 8);
                uint64_t x = sample_gauss16(rand16);
                sample_gauss_sigma76(&r, &sqr, rb);
                uint64_t ei = sqr.limb48[1] - ((x * x) << 20);
                ei <<= 20;
                ei |= sqr.limb48[0] >> 28;
                ei += 1;
                ei >>= 1;
                if (x > max_x) max_x = x;
                if (ei > max_expin) max_expin = ei;
                if (sqr.limb48[0] > max_sq0) max_sq0 = sqr.limb48[0];
                if (sqr.limb48[1] > max_sq1) max_sq1 = sqr.limb48[1];
                if (r > max_r) max_r = r;
                nprobe++;
            }
        }
    }

    printf("R0 sample_gauss_N_4x vs sample_gauss_N\n");
    printf("  calls              : %zu (4 lanes each)\n", ncall);
    printf("  coefficients cmp'd : %zu\n", ncmp);
    printf("  differing samples  : %zu\n", bad_samples);
    printf("  differing signs    : %zu\n", bad_signs);
    printf("  differing sqsum    : %zu / %zu calls\n", bad_sqsum, ncall);
    printf("  calls with any diff: %zu\n", bad_calls);
    printf("  VERDICT            : %s\n",
           (bad_samples || bad_signs || bad_sqsum) ? "DIFFER -> GPU MUST MATCH THE 4x PATH"
                                                   : "bit-identical");
    printf("range probe over %zu scalar candidates:\n", nprobe);
    printf("  max x       = %llu  (2^%.2f)\n", (unsigned long long)max_x,
           max_x ? log2((double)max_x) : 0.0);
    printf("  max exp_in  = %llu  (2^%.2f)\n", (unsigned long long)max_expin,
           max_expin ? log2((double)max_expin) : 0.0);
    printf("  max sqr[0]  = %llu  (2^%.2f)\n", (unsigned long long)max_sq0,
           max_sq0 ? log2((double)max_sq0) : 0.0);
    printf("  max sqr[1]  = %llu  (2^%.2f)\n", (unsigned long long)max_sq1,
           max_sq1 ? log2((double)max_sq1) : 0.0);
    printf("  max r       = %llu  (2^%.2f)\n", (unsigned long long)max_r,
           max_r ? log2((double)max_r) : 0.0);
    return 0;
}
