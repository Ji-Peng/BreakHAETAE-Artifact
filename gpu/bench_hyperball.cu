/* Throughput of the hyperball component alone (sampling + rounding scale).
 * Deliberately NOT a signer benchmark: it measures exactly what this component
 * costs, so the number cannot be mistaken for an end-to-end figure. */
#include <stdio.h>
#include <stdlib.h>
#include "hpa_hb_sampler.cuh"

#define CK(x)                                                                \
    do {                                                                     \
        cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__,               \
                    cudaGetErrorString(e_));                                 \
            exit(2);                                                         \
        }                                                                    \
    } while (0)

__global__ void k_bench(const uint8_t *seed, int32_t *y1, int32_t *y2,
                        uint8_t *bb, uint16_t *nout, uint64_t *scratch,
                        uint8_t *sgn, uint32_t n, uint32_t reps)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t acc = 0;
    for (uint32_t r = 0; r < reps; r++)
        acc ^= hb_sample_hyperball(y1 + (size_t)i * HB_L * HB_N,
                                   y2 + (size_t)i * HB_K * HB_N, bb + i,
                                   seed + (size_t)i * HB_CRHBYTES,
                                   (uint16_t)(i * 11 + r * 977),
                                   scratch + (size_t)i * HB_N * HB_KL,
                                   sgn + (size_t)i * (HB_N * HB_KL / 8));
    nout[i] = acc;
}

int main(int argc, char **argv)
{
    uint32_t n = (argc > 1) ? (uint32_t)atoi(argv[1]) : 16384;
    uint32_t reps = (argc > 2) ? (uint32_t)atoi(argv[2]) : 4;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 32768));
    printf("device %s sm_%d%d %d SMs\n", pr.name, pr.major, pr.minor,
           pr.multiProcessorCount);

    uint8_t *seed, *bb, *sgn;
    int32_t *y1, *y2;
    uint16_t *no;
    uint64_t *sc;
    size_t bytes = (size_t)n * (HB_CRHBYTES + 1 + HB_N * HB_KL / 8 +
                                4 * HB_L * HB_N + 4 * HB_K * HB_N + 2 +
                                8 * HB_N * HB_KL);
    printf("in flight: %u draws, device memory %.1f MB (%.1f kB/draw)\n", n,
           bytes / 1048576.0, bytes / 1024.0 / n);
    CK(cudaMalloc(&seed, (size_t)n * HB_CRHBYTES));
    CK(cudaMemset(seed, 0x5a, (size_t)n * HB_CRHBYTES));
    CK(cudaMalloc(&y1, (size_t)n * 4 * HB_L * HB_N));
    CK(cudaMalloc(&y2, (size_t)n * 4 * HB_K * HB_N));
    CK(cudaMalloc(&bb, n));
    CK(cudaMalloc(&no, 2ull * n));
    CK(cudaMalloc(&sc, (size_t)n * HB_N * HB_KL * 8));
    CK(cudaMalloc(&sgn, (size_t)n * HB_N * HB_KL / 8));

    for (int warm = 0; warm < 2; warm++) {
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0);
        cudaEventCreate(&t1);
        cudaEventRecord(t0);
        k_bench<<<(n + 63) / 64, 64>>>(seed, y1, y2, bb, no, sc, sgn, n, reps);
        cudaEventRecord(t1);
        CK(cudaDeviceSynchronize());
        float ms = 0;
        cudaEventElapsedTime(&ms, t0, t1);
        double draws = (double)n * reps;
        if (warm)
            printf("hyperball draws : %.0f in %.1f ms -> %.3f M draws/s "
                   "(%.3f M polynomials/s, %.2f G candidates/s)\n",
                   draws, ms, draws / (ms * 1e3), draws * HB_KL / (ms * 1e3),
                   draws * HB_KL * HB_NG / (ms * 1e6));
    }
    return 0;
}
