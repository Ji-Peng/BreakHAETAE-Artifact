/* kat_ntt_check.cu -- run the CUDA NTT layer on the KAT stream and compare
 * BYTE FOR BYTE against the reference outputs produced by kat_ntt_gen.
 *
 *   kat_ntt_gen gen ntt 262144 1 key | kat_ntt_check ntt [--cpu] [--consts f]
 *
 * The same binary can run the device code on the host (--cpu), because
 * hpa_ntt.cuh is __host__ __device__.  That is a debugging convenience only:
 * a --cpu pass proves nothing about the GPU and is reported as such.
 *
 * Exit status is 0 only if every one of the nitems outputs matched in all
 * 256 int32 words.  A mismatch prints the item index, its input class, the
 * first differing word and both values, and dumps the offending item to
 * ./kat_fail_<op>_<idx>.bin so it can be replayed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>

#include "hpa_ntt.cuh"
#include "kat_ntt_format.h"

#define CUDA_OK(x)                                                             \
    do {                                                                       \
        cudaError_t _e = (x);                                                  \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,       \
                    __LINE__);                                                 \
            exit(2);                                                           \
        }                                                                      \
    } while (0)

/* ------------------------------------------------------------------ kernels */
__global__ void k_ntt(const int32_t *__restrict__ in, int32_t *__restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int32_t a[HPA_N];
#pragma unroll 8
    for (int j = 0; j < HPA_N; j++)
        a[j] = in[(size_t)i * HPA_N + j];
    hpa_ntt(a);
#pragma unroll 8
    for (int j = 0; j < HPA_N; j++)
        out[(size_t)i * HPA_N + j] = a[j];
}

__global__ void k_invntt(const int32_t *__restrict__ in, int32_t *__restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int32_t a[HPA_N];
#pragma unroll 8
    for (int j = 0; j < HPA_N; j++)
        a[j] = in[(size_t)i * HPA_N + j];
    hpa_invntt_tomont(a);
#pragma unroll 8
    for (int j = 0; j < HPA_N; j++)
        out[(size_t)i * HPA_N + j] = a[j];
}

__global__ void k_nttunpack(const int32_t *__restrict__ in, int32_t *__restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int32_t a[HPA_N];
#pragma unroll 8
    for (int j = 0; j < HPA_N; j++)
        a[j] = in[(size_t)i * HPA_N + j];
    hpa_nttunpack(a);
#pragma unroll 8
    for (int j = 0; j < HPA_N; j++)
        out[(size_t)i * HPA_N + j] = a[j];
}

/* pointwise needs no per-thread scratch: one thread per 8-coefficient group */
__global__ void k_pointwise(const int32_t *__restrict__ in, int32_t *__restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t *a = in + (size_t)i * 2 * HPA_N;
    hpa_pointwise(out + (size_t)i * HPA_N, a, a + HPA_N);
}

__global__ void k_pointwise_acc(const int32_t *__restrict__ in, int32_t *__restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t *u = in + (size_t)i * 2 * HPA_L * HPA_N;
    hpa_pointwise_acc(out + (size_t)i * HPA_N, u, u + HPA_L * HPA_N);
}

/* the composed per-attempt sequence: NTT the L-vector, K accumulated matrix
 * rows, inverse NTT each row.  One thread per item; the L*N working set lives
 * in local memory, which is what the real signer kernel will do too. */
#ifndef HPA_K
#define HPA_K 4
#endif
__global__ void k_matvec(const int32_t *__restrict__ in, int32_t *__restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int32_t *src = in + (size_t)i * (HPA_L + HPA_K * HPA_L) * HPA_N;
    int32_t z[HPA_L * HPA_N];
    int32_t ay[HPA_N];
    for (int j = 0; j < HPA_L * HPA_N; j++)
        z[j] = src[j];
    for (int j = 0; j < HPA_L; j++)
        hpa_ntt(z + j * HPA_N);
    for (int r = 0; r < HPA_K; r++) {
        hpa_pointwise_acc(ay, src + (HPA_L + r * HPA_L) * HPA_N, z);
        hpa_invntt_tomont(ay);
        for (int j = 0; j < HPA_N; j++)
            out[(size_t)i * HPA_K * HPA_N + r * HPA_N + j] = ay[j];
    }
}

static void run_gpu(uint32_t op, const int32_t *d_in, int32_t *d_out, int n, int tpb)
{
    int blocks = (n + tpb - 1) / tpb;
    switch (op) {
    case OP_MATVEC:        k_matvec<<<blocks, tpb>>>(d_in, d_out, n); break;
    case OP_NTT:           k_ntt<<<blocks, tpb>>>(d_in, d_out, n); break;
    case OP_INVNTT:        k_invntt<<<blocks, tpb>>>(d_in, d_out, n); break;
    case OP_NTTUNPACK:     k_nttunpack<<<blocks, tpb>>>(d_in, d_out, n); break;
    case OP_POINTWISE:     k_pointwise<<<blocks, tpb>>>(d_in, d_out, n); break;
    case OP_POINTWISE_ACC: k_pointwise_acc<<<blocks, tpb>>>(d_in, d_out, n); break;
    }
}

static void run_cpu(uint32_t op, const int32_t *in, int32_t *out, int n, int in_words)
{
    for (int i = 0; i < n; i++) {
        const int32_t *p = in + (size_t)i * in_words;
        int32_t *o = out + (size_t)i * HPA_N;
        switch (op) {
        case OP_NTT:
            memcpy(o, p, HPA_N * sizeof(int32_t));
            hpa_ntt(o);
            break;
        case OP_INVNTT:
            memcpy(o, p, HPA_N * sizeof(int32_t));
            hpa_invntt_tomont(o);
            break;
        case OP_NTTUNPACK:
            memcpy(o, p, HPA_N * sizeof(int32_t));
            hpa_nttunpack(o);
            break;
        case OP_POINTWISE:
            hpa_pointwise(o, p, p + HPA_N);
            break;
        case OP_POINTWISE_ACC:
            hpa_pointwise_acc(o, p, p + HPA_L * HPA_N);
            break;
        case OP_MATVEC: {
            static int32_t z[HPA_L * HPA_N];
            memcpy(z, p, sizeof z);
            for (int j = 0; j < HPA_L; j++)
                hpa_ntt(z + j * HPA_N);
            for (int r = 0; r < HPA_K; r++) {
                hpa_pointwise_acc(o + r * HPA_N, p + (HPA_L + r * HPA_L) * HPA_N, z);
                hpa_invntt_tomont(o + r * HPA_N);
            }
            break;
        }
        }
    }
}

static int read_full(void *p, size_t n)
{
    size_t got = fread(p, 1, n, stdin);
    return got == n;
}

int main(int argc, char **argv)
{
    int use_cpu = 0, bench = 0, tpb = 128;
    const char *constsfile = NULL;
    uint64_t bench_items = 1u << 20;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cpu"))
            use_cpu = 1;
        else if (!strcmp(argv[i], "--consts") && i + 1 < argc)
            constsfile = argv[++i];
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc)
            bench = atoi(argv[++i]) ? 1 : 0, bench_items = strtoull(argv[i], NULL, 10);
        else if (!strcmp(argv[i], "--tpb") && i + 1 < argc)
            tpb = atoi(argv[++i]);
    }

    /* 1. the twiddle blob compiled into the kernel must still equal the
     *    reference blob.  A stale generated header would otherwise be a silent
     *    wrong-answer machine on any future reference update. */
    if (constsfile) {
        FILE *f = fopen(constsfile, "rb");
        int32_t ref[HPA_QDATA_WORDS];
        if (!f) {
            fprintf(stderr, "cannot open %s\n", constsfile);
            return 2;
        }
        if (fread(ref, sizeof(int32_t), HPA_QDATA_WORDS, f) != HPA_QDATA_WORDS) {
            fprintf(stderr, "%s too short\n", constsfile);
            return 2;
        }
        fclose(f);
        if (memcmp(ref, hpa_qdata_host, sizeof ref)) {
            for (int i = 0; i < HPA_QDATA_WORDS; i++)
                if (ref[i] != hpa_qdata_host[i]) {
                    fprintf(stderr,
                            "FAIL qdata word %d: reference %d, hpa_ntt_consts.h %d\n", i, ref[i],
                            hpa_qdata_host[i]);
                    break;
                }
            return 1;
        }
        fprintf(stderr, "[check] qdata: %d words identical to the reference\n", HPA_QDATA_WORDS);
        /* and the copy the device will actually read */
        if (!use_cpu) {
            int32_t dev[HPA_QDATA_WORDS];
            CUDA_OK(cudaMemcpyFromSymbol(dev, hpa_qdata_dev, sizeof dev));
            if (memcmp(dev, ref, sizeof dev)) {
                fprintf(stderr, "FAIL __constant__ qdata on the device differs\n");
                return 1;
            }
            fprintf(stderr, "[check] qdata: device __constant__ copy identical too\n");
        }
    }

    kat_hdr h;
    if (!read_full(&h, sizeof h)) {
        fprintf(stderr, "no KAT header on stdin\n");
        return 2;
    }
    if (memcmp(h.magic, KAT_MAGIC, 8)) {
        fprintf(stderr, "bad KAT magic\n");
        return 2;
    }
    if (h.mode != 5 || h.n != HPA_N || h.l != HPA_L) {
        fprintf(stderr, "KAT is MODE=%u N=%u K=%u L=%u, kernel is MODE=5 N=%d L=%d\n", h.mode, h.n,
                h.k, h.l, HPA_N, HPA_L);
        return 2;
    }

    const int in_words = (int)h.in_words, out_words = (int)h.out_words;
    const uint64_t nitems = h.nitems;
    const int CH = (in_words + out_words > 4096) ? 2048 : 16384; /* items per chunk */

    fprintf(stderr, "[check] op=%s items=%" PRIu64 " in=%d out=%d backend=%s\n",
            kat_op_name(h.op), nitems, in_words, out_words, use_cpu ? "CPU-emulation" : "GPU");

    uint32_t *klass = (uint32_t *)malloc((size_t)CH * sizeof(uint32_t));
    int32_t *hin = (int32_t *)malloc((size_t)CH * in_words * sizeof(int32_t));
    int32_t *href = (int32_t *)malloc((size_t)CH * out_words * sizeof(int32_t));
    int32_t *hgot = (int32_t *)malloc((size_t)CH * out_words * sizeof(int32_t));
    int32_t *d_in = NULL, *d_out = NULL;
    if (!use_cpu) {
        CUDA_OK(cudaMalloc(&d_in, (size_t)CH * in_words * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_out, (size_t)CH * out_words * sizeof(int32_t)));
    }

    uint64_t done = 0, bad = 0;
    uint64_t per_class_ok[KC_NCLASS], per_class_bad[KC_NCLASS];
    int32_t cls_min[KC_NCLASS], cls_max[KC_NCLASS];
    memset(per_class_ok, 0, sizeof per_class_ok);
    memset(per_class_bad, 0, sizeof per_class_bad);
    for (int c = 0; c < KC_NCLASS; c++) {
        cls_min[c] = 2147483647;
        cls_max[c] = -2147483647 - 1;
    }
    int32_t out_min = 2147483647, out_max = -2147483647 - 1;

    while (done < nitems) {
        int n = (int)((nitems - done) < (uint64_t)CH ? (nitems - done) : (uint64_t)CH);
        for (int i = 0; i < n; i++) {
            if (!read_full(&klass[i], sizeof(uint32_t)) ||
                !read_full(hin + (size_t)i * in_words, (size_t)in_words * sizeof(int32_t)) ||
                !read_full(href + (size_t)i * out_words, (size_t)out_words * sizeof(int32_t))) {
                fprintf(stderr, "KAT stream truncated at item %" PRIu64 "\n", done + i);
                return 2;
            }
        }

        if (use_cpu) {
            run_cpu(h.op, hin, hgot, n, in_words);
        } else {
            CUDA_OK(cudaMemcpy(d_in, hin, (size_t)n * in_words * sizeof(int32_t),
                               cudaMemcpyHostToDevice));
            run_gpu(h.op, d_in, d_out, n, tpb);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaMemcpy(hgot, d_out, (size_t)n * out_words * sizeof(int32_t),
                               cudaMemcpyDeviceToHost));
        }

        for (int i = 0; i < n; i++) {
            const int32_t *r = href + (size_t)i * out_words;
            const int32_t *g = hgot + (size_t)i * out_words;
            uint32_t kc = klass[i] % KC_NCLASS;
            for (int j = 0; j < out_words; j++) {
                if (r[j] < out_min)
                    out_min = r[j];
                if (r[j] > out_max)
                    out_max = r[j];
                if (r[j] < cls_min[kc])
                    cls_min[kc] = r[j];
                if (r[j] > cls_max[kc])
                    cls_max[kc] = r[j];
            }
            if (memcmp(r, g, (size_t)out_words * sizeof(int32_t)) == 0) {
                per_class_ok[klass[i] % KC_NCLASS]++;
                continue;
            }
            per_class_bad[klass[i] % KC_NCLASS]++;
            if (bad < 8) {
                int j = 0;
                while (j < out_words && r[j] == g[j])
                    j++;
                fprintf(stderr,
                        "MISMATCH item %" PRIu64 " class %u: word %d reference %d, cuda %d\n",
                        done + i, klass[i], j, r[j], g[j]);
                char fn[256];
                snprintf(fn, sizeof fn, "kat_fail_%s_%" PRIu64 ".bin", kat_op_name(h.op), done + i);
                FILE *f = fopen(fn, "wb");
                if (f) {
                    fwrite(&klass[i], 4, 1, f);
                    fwrite(hin + (size_t)i * in_words, 4, in_words, f);
                    fwrite(r, 4, out_words, f);
                    fwrite(g, 4, out_words, f);
                    fclose(f);
                    fprintf(stderr, "         dumped to %s\n", fn);
                }
            }
            bad++;
        }
        done += n;
        if ((done & 0xFFFF) == 0)
            fprintf(stderr, "\r[check] %" PRIu64 "/%" PRIu64 " ...", done, nitems);
    }
    fprintf(stderr, "\r");

    fprintf(stderr, "[check] reference output range over the whole KAT: [%d, %d]\n", out_min,
            out_max);
    for (int c = 0; c < KC_NCLASS; c++)
        if (per_class_ok[c] || per_class_bad[c])
            fprintf(stderr,
                    "[check] class %d %-20s ok=%-8" PRIu64 " bad=%-6" PRIu64
                    " ref-out [%11d, %11d]  |max|=%.2f Q\n",
                    c, kat_class_name((uint32_t)c), per_class_ok[c], per_class_bad[c], cls_min[c],
                    cls_max[c],
                    (double)(cls_max[c] > -(int64_t)cls_min[c] ? (int64_t)cls_max[c]
                                                               : -(int64_t)cls_min[c]) /
                        64513.0);

    /* optional throughput measurement.
     * Sized so the GPU is actually full: a chunk of 16384 items is only ~128
     * blocks, i.e. ~1 block per SM on an A100, which measures launch overhead
     * rather than the kernel.  Use a separate ~1 GB device buffer instead,
     * filled by repeating the KAT chunk (the data is representative; the timing
     * does not depend on values, there are no data-dependent branches here). */
    if (bench && !use_cpu) {
        size_t bytes_per = (size_t)in_words * sizeof(int32_t);
        int n = (int)(1000000000ull / bytes_per);
        if (n > 262144)
            n = 262144;
        if (n < CH)
            n = CH;
        int32_t *d_bin = NULL, *d_bout = NULL;
        CUDA_OK(cudaMalloc(&d_bin, (size_t)n * bytes_per));
        CUDA_OK(cudaMalloc(&d_bout, (size_t)n * out_words * sizeof(int32_t)));
        for (int o = 0; o < n; o += CH) {
            int m = (o + CH <= n) ? CH : (n - o);
            CUDA_OK(cudaMemcpy(d_bin + (size_t)o * in_words, hin, (size_t)m * bytes_per,
                               cudaMemcpyHostToDevice));
        }
        cudaFree(d_in);
        cudaFree(d_out);
        d_in = d_bin;
        d_out = d_bout;
        cudaEvent_t a, b;
        CUDA_OK(cudaEventCreate(&a));
        CUDA_OK(cudaEventCreate(&b));
        for (int w = 0; w < 5; w++)
            run_gpu(h.op, d_in, d_out, n, tpb);
        CUDA_OK(cudaDeviceSynchronize());
        int iters = (int)((bench_items + n - 1) / n);
        CUDA_OK(cudaEventRecord(a));
        for (int it = 0; it < iters; it++)
            run_gpu(h.op, d_in, d_out, n, tpb);
        CUDA_OK(cudaEventRecord(b));
        CUDA_OK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_OK(cudaEventElapsedTime(&ms, a, b));
        double ops = (double)n * iters;
        cudaDeviceProp prop;
        CUDA_OK(cudaGetDeviceProperties(&prop, 0));
        fprintf(stderr,
                "[bench] %s on %s: %.0f items in %.2f ms = %.4g items/s "
                "(tpb=%d, batch=%d, %d blocks over %d SMs)\n",
                kat_op_name(h.op), prop.name, ops, ms, ops / (ms * 1e-3), tpb, n,
                (n + tpb - 1) / tpb, prop.multiProcessorCount);
    }

    if (bad) {
        fprintf(stderr, "[check] FAIL %s: %" PRIu64 " / %" PRIu64 " items differ\n",
                kat_op_name(h.op), bad, nitems);
        return 1;
    }
    fprintf(stderr, "[check] PASS %s: %" PRIu64 " / %" PRIu64 " items byte-identical (%" PRIu64
                    " int32 words)\n",
            kat_op_name(h.op), nitems, nitems, nitems * (uint64_t)out_words);
    return 0;
}
