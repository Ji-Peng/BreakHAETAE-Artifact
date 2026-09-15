/**
 * kat_rejpack_check.cu -- run hpa_rejpack.cuh on the GPU against the
 * reference vectors streaming in on stdin from kat_rejpack_gen.
 *
 * Comparison is EXACT everywhere: encoded sizes, the pack_sig boolean, the
 * 64-bit sqnorm, both reject bits, and the highbits/lowbits/compose triple.
 * There is no tolerance anywhere in this file, because there is nothing here
 * that is allowed to differ.
 *
 *   ./kat_rejpack_gen 65536 65536 4096 <keyfile> | ./kat_rejpack_check
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cuda_runtime.h>

#include "kat_rejpack_format.h"
#include "hpa_rejpack.cuh"

#define CU(call)                                                               \
    do {                                                                       \
        cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(e_));                                   \
            exit(2);                                                           \
        }                                                                      \
    } while (0)

#define HN (KAT_N * KAT_K) /* 1024 */
#define BN (KAT_N * KAT_L) /* 1792 */

/* ------------------------------------------------------------- kernels ---- */

__global__ void k_encode(const int32_t *h, const int32_t *hb, uint32_t *out,
                         int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t sizes[2];
    int rej = rp_pack_sig_reject(hb + (size_t)i * BN, h + (size_t)i * HN, sizes);
    out[3 * i + 0] = rp_encode_h_size(h + (size_t)i * HN);
    out[3 * i + 1] = sizes[0];
    out[3 * i + 2] = (uint32_t)rej;
}

__global__ void k_norm(const int32_t *a, const int32_t *b, const uint8_t *bb,
                       uint64_t *sq_out, uint8_t *rej_out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t *pa = a + (size_t)i * KAT_L * KAT_N;
    const int32_t *pb = b + (size_t)i * KAT_K * KAT_N;
    uint64_t sq = rp_sqnorm2(pa, KAT_L) + rp_sqnorm2(pb, KAT_K);
    sq_out[i] = sq;
    rej_out[2 * i + 0] = (uint8_t)rp_reject1(sq);
    rej_out[2 * i + 1] = (uint8_t)rp_reject2(sq, bb[i]);
}

__global__ void k_decomp(const int32_t *in, int32_t *hi, int32_t *lo,
                         int32_t *re, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t *p = in + (size_t)i * KAT_N;
    int32_t *ph = hi + (size_t)i * KAT_N;
    int32_t *pl = lo + (size_t)i * KAT_N;
    int32_t *pr = re + (size_t)i * KAT_N;
    rp_poly_highbits(ph, p, 1);
    rp_poly_lowbits(pl, p, 1);
    rp_poly_compose(pr, ph, pl, 1);
}

/* ---------------------------------------------------------------- io ------ */

static void rd(void *p, size_t n)
{
    if (fread(p, 1, n, stdin) != n) {
        fprintf(stderr, "kat_rejpack_check: truncated input stream\n");
        exit(3);
    }
}

static long long g_bad = 0, g_items = 0;

static void fail(const char *what, int item, const char *det)
{
    if (g_bad < 20)
        fprintf(stderr, "  MISMATCH %s item %d: %s\n", what, item, det);
    g_bad++;
}

/* ------------------------------------------------------------- sections --- */

static void do_encode(uint32_t n)
{
    size_t hb_h = (size_t)n * HN * sizeof(int32_t);
    size_t hb_b = (size_t)n * BN * sizeof(int32_t);
    int32_t *h = (int32_t *)malloc(hb_h), *hb = (int32_t *)malloc(hb_b);
    kat_encode_item *exp =
        (kat_encode_item *)malloc((size_t)n * sizeof(kat_encode_item));
    if (!h || !hb || !exp) { fprintf(stderr, "oom\n"); exit(2); }

    for (uint32_t i = 0; i < n; i++) {
        rd(h + (size_t)i * HN, HN * sizeof(int32_t));
        rd(hb + (size_t)i * BN, BN * sizeof(int32_t));
        rd(&exp[i], sizeof exp[i]);
    }

    int32_t *dh, *dhb;
    uint32_t *dout;
    CU(cudaMalloc(&dh, hb_h));
    CU(cudaMalloc(&dhb, hb_b));
    CU(cudaMalloc(&dout, (size_t)n * 3 * sizeof(uint32_t)));
    CU(cudaMemcpy(dh, h, hb_h, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dhb, hb, hb_b, cudaMemcpyHostToDevice));
    CU(cudaMemcpyToSymbol(rp_esyms_h_d, hpa_esyms_h, sizeof hpa_esyms_h));
    CU(cudaMemcpyToSymbol(rp_esyms_hb_z1_d, hpa_esyms_hb_z1,
                          sizeof hpa_esyms_hb_z1));
    k_encode<<<(n + 63) / 64, 64>>>(dh, dhb, dout, (int)n);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    uint32_t *got = (uint32_t *)malloc((size_t)n * 3 * sizeof(uint32_t));
    CU(cudaMemcpy(got, dout, (size_t)n * 3 * sizeof(uint32_t),
                  cudaMemcpyDeviceToHost));

    long long bad0 = g_bad;
    for (uint32_t i = 0; i < n; i++) {
        char det[256];
        if (got[3 * i + 0] != exp[i].size_h) {
            snprintf(det, sizeof det, "size_h ref=%u gpu=%u", exp[i].size_h,
                     got[3 * i + 0]);
            fail("encode_h", (int)i, det);
        }
        if (got[3 * i + 1] != exp[i].size_hb) {
            snprintf(det, sizeof det, "size_hb ref=%u gpu=%u", exp[i].size_hb,
                     got[3 * i + 1]);
            fail("encode_hb_z1", (int)i, det);
        }
        if (got[3 * i + 2] != (uint32_t)exp[i].reject) {
            snprintf(det, sizeof det, "pack_sig ref=%u gpu=%u",
                     (unsigned)exp[i].reject, got[3 * i + 2]);
            fail("pack_sig", (int)i, det);
        }
        g_items++;
    }
    printf("  encode      : %8u items, %lld mismatching\n", n, g_bad - bad0);
    free(h); free(hb); free(exp); free(got);
    CU(cudaFree(dh)); CU(cudaFree(dhb)); CU(cudaFree(dout));
}

static void do_norm(uint32_t n)
{
    size_t ba = (size_t)n * KAT_L * KAT_N * sizeof(int32_t);
    size_t bb = (size_t)n * KAT_K * KAT_N * sizeof(int32_t);
    int32_t *a = (int32_t *)malloc(ba), *b = (int32_t *)malloc(bb);
    uint8_t *bbyte = (uint8_t *)malloc(n);
    kat_norm_item *exp =
        (kat_norm_item *)malloc((size_t)n * sizeof(kat_norm_item));
    if (!a || !b || !bbyte || !exp) { fprintf(stderr, "oom\n"); exit(2); }

    for (uint32_t i = 0; i < n; i++) {
        rd(a + (size_t)i * KAT_L * KAT_N, KAT_L * KAT_N * sizeof(int32_t));
        rd(b + (size_t)i * KAT_K * KAT_N, KAT_K * KAT_N * sizeof(int32_t));
        rd(&exp[i], sizeof exp[i]);
        bbyte[i] = exp[i].b;
    }

    int32_t *da, *db;
    uint8_t *dbb, *drej;
    uint64_t *dsq;
    CU(cudaMalloc(&da, ba));
    CU(cudaMalloc(&db, bb));
    CU(cudaMalloc(&dbb, n));
    CU(cudaMalloc(&dsq, (size_t)n * sizeof(uint64_t)));
    CU(cudaMalloc(&drej, (size_t)n * 2));
    CU(cudaMemcpy(da, a, ba, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(db, b, bb, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dbb, bbyte, n, cudaMemcpyHostToDevice));
    k_norm<<<(n + 63) / 64, 64>>>(da, db, dbb, dsq, drej, (int)n);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    uint64_t *gsq = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint8_t *grej = (uint8_t *)malloc((size_t)n * 2);
    CU(cudaMemcpy(gsq, dsq, (size_t)n * sizeof(uint64_t),
                  cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(grej, drej, (size_t)n * 2, cudaMemcpyDeviceToHost));

    long long bad0 = g_bad;
    for (uint32_t i = 0; i < n; i++) {
        char det[256];
        if (gsq[i] != exp[i].sq) {
            snprintf(det, sizeof det, "sqnorm2 ref=%llu gpu=%llu",
                     (unsigned long long)exp[i].sq,
                     (unsigned long long)gsq[i]);
            fail("sqnorm2", (int)i, det);
        }
        if (grej[2 * i] != exp[i].reject1) {
            snprintf(det, sizeof det, "reject1 ref=%u gpu=%u",
                     exp[i].reject1, grej[2 * i]);
            fail("reject1", (int)i, det);
        }
        if (grej[2 * i + 1] != exp[i].reject2) {
            snprintf(det, sizeof det, "reject2 ref=%u gpu=%u (b=%u)",
                     exp[i].reject2, grej[2 * i + 1], exp[i].b);
            fail("reject2", (int)i, det);
        }
        g_items++;
    }
    printf("  norm/reject : %8u items, %lld mismatching\n", n, g_bad - bad0);
    free(a); free(b); free(bbyte); free(exp); free(gsq); free(grej);
    CU(cudaFree(da)); CU(cudaFree(db)); CU(cudaFree(dbb));
    CU(cudaFree(dsq)); CU(cudaFree(drej));
}

static void do_decomp(uint32_t n)
{
    size_t sz = (size_t)n * KAT_N * sizeof(int32_t);
    int32_t *in = (int32_t *)malloc(sz), *ehi = (int32_t *)malloc(sz);
    int32_t *elo = (int32_t *)malloc(sz), *ere = (int32_t *)malloc(sz);
    if (!in || !ehi || !elo || !ere) { fprintf(stderr, "oom\n"); exit(2); }
    for (uint32_t i = 0; i < n; i++) {
        rd(in + (size_t)i * KAT_N, KAT_N * sizeof(int32_t));
        rd(ehi + (size_t)i * KAT_N, KAT_N * sizeof(int32_t));
        rd(elo + (size_t)i * KAT_N, KAT_N * sizeof(int32_t));
        rd(ere + (size_t)i * KAT_N, KAT_N * sizeof(int32_t));
    }
    int32_t *din, *dhi, *dlo, *dre;
    CU(cudaMalloc(&din, sz)); CU(cudaMalloc(&dhi, sz));
    CU(cudaMalloc(&dlo, sz)); CU(cudaMalloc(&dre, sz));
    CU(cudaMemcpy(din, in, sz, cudaMemcpyHostToDevice));
    k_decomp<<<(n + 63) / 64, 64>>>(din, dhi, dlo, dre, (int)n);
    CU(cudaGetLastError());
    CU(cudaDeviceSynchronize());
    int32_t *ghi = (int32_t *)malloc(sz), *glo = (int32_t *)malloc(sz),
            *gre = (int32_t *)malloc(sz);
    CU(cudaMemcpy(ghi, dhi, sz, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(glo, dlo, sz, cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(gre, dre, sz, cudaMemcpyDeviceToHost));

    long long bad0 = g_bad;
    for (size_t i = 0; i < (size_t)n * KAT_N; i++) {
        char det[256];
        if (ghi[i] != ehi[i] || glo[i] != elo[i] || gre[i] != ere[i]) {
            snprintf(det, sizeof det,
                     "in=%d hi ref=%d gpu=%d, lo ref=%d gpu=%d, re ref=%d "
                     "gpu=%d",
                     in[i], ehi[i], ghi[i], elo[i], glo[i], ere[i], gre[i]);
            fail("decomp", (int)i, det);
        }
        g_items++;
    }
    printf("  decompose   : %8u polys (%u coefficients), %lld mismatching\n", n,
           n * KAT_N, g_bad - bad0);
    free(in); free(ehi); free(elo); free(ere);
    free(ghi); free(glo); free(gre);
    CU(cudaFree(din)); CU(cudaFree(dhi)); CU(cudaFree(dlo)); CU(cudaFree(dre));
}

int main(void)
{
    int dev = 0;
    cudaDeviceProp prop;
    CU(cudaGetDevice(&dev));
    CU(cudaGetDeviceProperties(&prop, dev));
    printf("kat_rejpack_check on %s (sm_%d%d, %d SMs)\n", prop.name,
           prop.major, prop.minor, prop.multiProcessorCount);

    for (;;) {
        kat_hdr hdr;
        rd(&hdr, sizeof hdr);
        if (hdr.sect == KAT_SECT_EOF) break;
        switch (hdr.sect) {
        case KAT_SECT_ENCODE: do_encode(hdr.nitems); break;
        case KAT_SECT_NORM: do_norm(hdr.nitems); break;
        case KAT_SECT_DECOMP: do_decomp(hdr.nitems); break;
        default:
            fprintf(stderr, "unknown section %u\n", hdr.sect);
            return 3;
        }
    }

    printf("---- %lld comparisons, %lld mismatching -> %s\n", g_items, g_bad,
           g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}
