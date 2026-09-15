/* The scalar refill path inside sample_gauss_N_4x fires only when the 278
 * pre-computed candidates do not yield N (or N+1) accepted samples.  With a
 * per-candidate acceptance around 0.974 that is a ~5.5 sigma event, so random
 * seeds never hit it -- 2048 lanes gave 0.  It DOES happen in production
 * (1e12 signatures x 11 polynomials), and it is where the interleave quirk
 * lives, so it has to be tested.
 *
 * This searches for (seed, nonce) pairs whose accepted count falls short, using
 * the validated model's MAIN phase only (which is already proven bit-exact
 * against the reference over 569k candidates).  The found seeds are then fed
 * to the reference KAT generator, so the ground truth still comes from
 * third_party/haetae-ref/HAETAE5/avx2 -- fetched by
 * scripts/fetch_reference.sh from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2) -- and the search only decides WHICH inputs to
 * test.
 *
 * Also reports the accepted-count histogram, i.e. the measured refill rate.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hpa_hb_sampler.cuh"

/* count how many of the 278 pre-computed candidates are accepted */
static int accepted_278(const uint8_t seed[64], uint16_t nonce)
{
    hb_stream s;
    uint8_t rnd[HB_GRB];
    int acc = 0;
    hb_str_init(&s, seed, nonce);
    for (int i = 0; i < HB_NG; i++) {
        uint64_t v, sq[2];
        hb_str_read(&s, rnd, 32 + HB_GRB * i, HB_GRB);
        acc += hb_cand_x4(&v, sq, rnd);
    }
    return acc;
}

int main(int argc, char **argv)
{
    uint64_t ntry = (argc > 1) ? strtoull(argv[1], 0, 0) : 1000000;
    uint64_t seed0 = (argc > 2) ? strtoull(argv[2], 0, 0) : 1;
    int want = (argc > 3) ? atoi(argv[3]) : HB_N; /* report acc < want */
    long hist[300];
    memset(hist, 0, sizeof hist);
    uint64_t xs = seed0 * 0x9e3779b97f4a7c15ULL + 12345;
    long nhit = 0;

    for (uint64_t t = 0; t < ntry; t++) {
        uint8_t seed[64];
        for (int i = 0; i < 64; i += 8) {
            xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17;
            memcpy(seed + i, &xs, 8);
        }
        uint16_t nonce = (uint16_t)(xs >> 40);
        int a = accepted_278(seed, nonce);
        if (a >= 0 && a < 300) hist[a]++;
        if (a < want) {
            printf("HIT acc=%d nonce=%u seed=", a, nonce);
            for (int i = 0; i < 64; i++) printf("%02x", seed[i]);
            printf("\n");
            fflush(stdout);
            nhit++;
        }
    }
    fprintf(stderr, "tried %llu, hits(acc<%d) %ld\n",
            (unsigned long long)ntry, want, nhit);
    fprintf(stderr, "accepted-count histogram (nonzero bins):\n");
    for (int i = 0; i < 300; i++)
        if (hist[i]) fprintf(stderr, "  %3d : %ld\n", i, hist[i]);
    return 0;
}
