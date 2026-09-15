/**
 * kat_symgen_check.cu -- run the CUDA port of the HAETAE-260 symmetric
 * components on the KAT vectors produced by kat_symgen_gen and compare
 * BYTE FOR BYTE.
 *
 * Every test either prints "PASS <n> items, 0 mismatching bytes" or dumps the
 * first few differing items with the exact byte offset. There is no tolerance
 * anywhere in this file: these are integers, and the bar for the signer is
 * byte-identical output, not agreement to some epsilon.
 *
 * Usage:  kat_symgen_check <katdir> [--bench]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hpa_symgen.cuh"

#define CUDA_OK(x)                                                            \
    do {                                                                      \
        cudaError_t e_ = (x);                                                 \
        if (e_ != cudaSuccess) {                                              \
            printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_),        \
                   __FILE__, __LINE__);                                       \
            exit(2);                                                          \
        }                                                                     \
    } while (0)

/* ---- the deterministic input generator, identical to the C generator ---- */
__host__ __device__ __forceinline__ uint64_t sm64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
__host__ __device__ __forceinline__ void prng_bytes(uint8_t *out, size_t len,
                                                    uint64_t seed)
{
    uint64_t st = seed;
    size_t i = 0;
    while (i < len) {
        uint64_t v = sm64(&st);
        for (int k = 0; k < 8 && i < len; k++, i++)
            out[i] = (uint8_t)(v >> (8 * k));
    }
}

/* ---- host-side file reader ---- */
static uint8_t *slurp(const char *dir, const char *name, size_t *len)
{
    char p[4096];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) {
        printf("FATAL cannot open %s\n", p);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) {
        printf("FATAL short read %s\n", p);
        exit(2);
    }
    fclose(f);
    *len = (size_t)n;
    return b;
}

struct Rd {
    const uint8_t *p;
    const uint8_t *end;
};
static inline uint32_t rd32(Rd &r) { uint32_t v; memcpy(&v, r.p, 4); r.p += 4; return v; }
static inline uint16_t rd16(Rd &r) { uint16_t v; memcpy(&v, r.p, 2); r.p += 2; return v; }
static inline uint64_t rd64(Rd &r) { uint64_t v; memcpy(&v, r.p, 8); r.p += 8; return v; }
static inline const uint8_t *rdb(Rd &r, size_t n) { const uint8_t *q = r.p; r.p += n; return q; }

static int g_fail = 0;

/* Byte comparison with a bounded, informative dump. */
static void cmp_report(const char *tag, const uint8_t *got, const uint8_t *exp,
                       size_t nitems, size_t stride, const char *what)
{
    size_t badit = 0, badby = 0;
    int shown = 0;
    for (size_t i = 0; i < nitems; i++) {
        int bad = 0;
        for (size_t j = 0; j < stride; j++)
            if (got[i * stride + j] != exp[i * stride + j]) {
                badby++;
                if (!bad && shown < 5) {
                    printf("      item %zu byte %zu: gpu %02x cpu %02x\n", i, j,
                           got[i * stride + j], exp[i * stride + j]);
                    shown++;
                }
                bad = 1;
            }
        badit += bad;
    }
    if (badby) {
        printf("[%s] FAIL  %zu items, %s: %zu items differ, %zu bytes differ\n",
               tag, nitems, what, badit, badby);
        g_fail = 1;
    } else {
        printf("[%s] PASS  %zu items x %zu bytes = %zu bytes, %s: 0 mismatches\n",
               tag, nitems, stride, nitems * stride, what);
    }
}

/* ================================================================== */
/* T1: raw sponge */
struct T1Item {
    uint16_t rate;
    uint32_t inlen, split, outlen;
    uint16_t nsq;
    uint64_t seed;
    uint32_t outoff;
};

__global__ void k_t1(const T1Item *it, uint32_t n, uint8_t *out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T1Item t = it[i];
    uint8_t in[520], o[520];
    prng_bytes(in, t.inlen ? t.inlen : 1, t.seed);
    hpa_keccak_state st;
    hpa_keccak_init(&st);
    hpa_keccak_absorb(&st, t.rate, in, t.split);
    hpa_keccak_absorb(&st, t.rate, in + t.split, t.inlen - t.split);
    hpa_keccak_finalize(&st, t.rate, 0x1F);
    uint32_t done = 0;
    for (uint32_t k = 0; k < t.nsq; k++) {
        uint32_t chunk = (k == t.nsq - 1) ? (t.outlen - done) : (t.outlen / t.nsq);
        hpa_keccak_squeeze(o + done, chunk, &st, t.rate);
        done += chunk;
    }
    for (uint32_t j = 0; j < t.outlen; j++) out[t.outoff + j] = o[j];
}

static void test1(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat1_shake.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3148414bu) { printf("[T1] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t n = rd32(r);
    T1Item *h = (T1Item *)malloc(n * sizeof(T1Item));
    size_t total = 0;
    /* first pass: sizes */
    Rd r0 = r;
    for (uint32_t i = 0; i < n; i++) {
        h[i].rate = rd16(r); h[i].inlen = rd32(r); h[i].split = rd32(r);
        h[i].outlen = rd32(r); h[i].nsq = rd16(r); h[i].seed = rd64(r);
        h[i].outoff = (uint32_t)total;
        total += h[i].outlen;
        rdb(r, h[i].outlen);
    }
    uint8_t *exp = (uint8_t *)malloc(total);
    r = r0;
    for (uint32_t i = 0; i < n; i++) {
        rd16(r); rd32(r); rd32(r); rd32(r); rd16(r); rd64(r);
        memcpy(exp + h[i].outoff, rdb(r, h[i].outlen), h[i].outlen);
    }
    T1Item *d_it; uint8_t *d_out;
    CUDA_OK(cudaMalloc(&d_it, n * sizeof(T1Item)));
    CUDA_OK(cudaMalloc(&d_out, total));
    CUDA_OK(cudaMemcpy(d_it, h, n * sizeof(T1Item), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_out, 0xAA, total));
    k_t1<<<(n + 63) / 64, 64>>>(d_it, n, d_out);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *got = (uint8_t *)malloc(total);
    CUDA_OK(cudaMemcpy(got, d_out, total, cudaMemcpyDeviceToHost));
    cmp_report("T1", got, exp, 1, total, "SHAKE128/256 squeezed bytes");
    printf("      (%u items: rates 168 and 136, absorb split at every offset, "
           "1..3 separate squeeze calls per item, %zu output bytes total)\n",
           n, total);
    cudaFree(d_it); cudaFree(d_out); free(h); free(exp); free(got); free(raw);
}

/* ================================================================== */
/* T2: seed schedule */
__global__ void k_t2(const uint64_t *msgnum, uint32_t n, const uint8_t *pkpfx,
                     uint32_t pkpfxlen, const uint8_t *key, uint8_t *out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t msg[32], mu[64], sb[64];
    uint64_t m = msgnum[i];
    for (int k = 0; k < 8; k++) msg[k] = (uint8_t)(m >> (8 * k));
    for (int k = 8; k < 32; k++) msg[k] = 0;
    hpa_seed_schedule(mu, sb, pkpfx, pkpfxlen, msg, 32, key);
    for (int k = 0; k < 64; k++) out[(size_t)i * 128 + k] = mu[k];
    for (int k = 0; k < 64; k++) out[(size_t)i * 128 + 64 + k] = sb[k];
}

static void test2(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat2_seed.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3248414bu) { printf("[T2] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t n = rd32(r);
    uint32_t pkl = rd32(r);
    const uint8_t *pk = rdb(r, pkl);
    const uint8_t *key = rdb(r, 32);
    rd32(r); /* mlen */
    uint64_t *msg = (uint64_t *)malloc((size_t)n * 8);
    uint8_t *exp = (uint8_t *)malloc((size_t)n * 128);
    for (uint32_t i = 0; i < n; i++) {
        msg[i] = rd64(r);
        memcpy(exp + (size_t)i * 128, rdb(r, 128), 128);
    }
    uint64_t *d_msg; uint8_t *d_pk, *d_key, *d_out;
    CUDA_OK(cudaMalloc(&d_msg, (size_t)n * 8));
    CUDA_OK(cudaMalloc(&d_pk, pkl));
    CUDA_OK(cudaMalloc(&d_key, 32));
    CUDA_OK(cudaMalloc(&d_out, (size_t)n * 128));
    CUDA_OK(cudaMemcpy(d_msg, msg, (size_t)n * 8, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_pk, pk, pkl, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_key, key, 32, cudaMemcpyHostToDevice));
    k_t2<<<(n + 127) / 128, 128>>>(d_msg, n, d_pk, pkl, d_key, d_out);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *got = (uint8_t *)malloc((size_t)n * 128);
    CUDA_OK(cudaMemcpy(got, d_out, (size_t)n * 128, cudaMemcpyDeviceToHost));
    cmp_report("T2", got, exp, n, 128, "mu[64] || seedbuf[64]");
    cudaFree(d_msg); cudaFree(d_pk); cudaFree(d_key); cudaFree(d_out);
    free(msg); free(exp); free(got); free(raw);
}

/* ================================================================== */
/* T3: branch bit */
__global__ void k_t3(const uint8_t *seeds, uint32_t nseeds, uint32_t nnonce,
                     uint8_t *out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nseeds * nnonce) return;
    uint32_t s = i / nnonce, nn = i % nnonce;
    out[i] = hpa_branch_bit(seeds + (size_t)s * 64, (uint16_t)nn);
}

static void test3(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat3_bbit.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3348414bu) { printf("[T3] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t ns = rd32(r), nn = rd32(r);
    const uint8_t *seeds = rdb(r, (size_t)ns * 64);
    const uint8_t *exp = rdb(r, (size_t)ns * nn);
    uint8_t *d_s, *d_o;
    CUDA_OK(cudaMalloc(&d_s, (size_t)ns * 64));
    CUDA_OK(cudaMalloc(&d_o, (size_t)ns * nn));
    CUDA_OK(cudaMemcpy(d_s, seeds, (size_t)ns * 64, cudaMemcpyHostToDevice));
    k_t3<<<(ns * nn + 255) / 256, 256>>>(d_s, ns, nn, d_o);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *got = (uint8_t *)malloc((size_t)ns * nn);
    CUDA_OK(cudaMemcpy(got, d_o, (size_t)ns * nn, cudaMemcpyDeviceToHost));
    cmp_report("T3", got, exp, 1, (size_t)ns * nn,
               "branch bit over ALL 65536 nonces x 4 seeds");
    cudaFree(d_s); cudaFree(d_o); free(got); free(raw);
}

/* ================================================================== */
/* T4: rej_uniform */
struct T4Item {
    uint16_t buflen, len, src;
    uint64_t seed;
    uint32_t bufoff;  /* into the flat explicit-buffer array (src == 1) */
    uint32_t outoff;  /* into the flat output array */
};

__global__ void k_t4(const T4Item *it, uint32_t n, const uint8_t *bufs,
                     int32_t *out, uint16_t *ctrs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T4Item t = it[i];
    uint8_t buf[130];
    if (t.src) {
        for (uint32_t j = 0; j < t.buflen; j++) buf[j] = bufs[t.bufoff + j];
    } else {
        prng_bytes(buf, t.buflen, t.seed);
    }
    int32_t a[260];
    unsigned int ctr = hpa_rej_uniform(a, t.len, buf, t.buflen);
    ctrs[i] = (uint16_t)ctr;
    for (unsigned int j = 0; j < ctr; j++) out[t.outoff + j] = a[j];
}

static void test4(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat4_rej.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3448414bu) { printf("[T4] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t n = rd32(r);
    T4Item *h = (T4Item *)malloc(n * sizeof(T4Item));
    uint16_t *exp_ctr = (uint16_t *)malloc(n * 2);
    size_t bufsz = 0, outsz = 0, draws = 0;
    Rd r0 = r;
    for (uint32_t i = 0; i < n; i++) {
        h[i].buflen = rd16(r); h[i].len = rd16(r); h[i].src = rd16(r);
        h[i].seed = rd64(r);
        h[i].bufoff = (uint32_t)bufsz;
        draws += h[i].buflen / 2;
        if (h[i].src) { rdb(r, h[i].buflen); bufsz += h[i].buflen; }
        exp_ctr[i] = rd16(r);
        h[i].outoff = (uint32_t)outsz;
        outsz += exp_ctr[i];
        rdb(r, (size_t)exp_ctr[i] * 4);
    }
    uint8_t *bufs = (uint8_t *)malloc(bufsz ? bufsz : 1);
    int32_t *exp = (int32_t *)malloc((outsz ? outsz : 1) * 4);
    r = r0;
    for (uint32_t i = 0; i < n; i++) {
        rd16(r); rd16(r); rd16(r); rd64(r);
        if (h[i].src) memcpy(bufs + h[i].bufoff, rdb(r, h[i].buflen), h[i].buflen);
        rd16(r);
        memcpy(exp + h[i].outoff, rdb(r, (size_t)exp_ctr[i] * 4),
               (size_t)exp_ctr[i] * 4);
    }
    T4Item *d_it; uint8_t *d_bufs; int32_t *d_out; uint16_t *d_ctr;
    CUDA_OK(cudaMalloc(&d_it, n * sizeof(T4Item)));
    CUDA_OK(cudaMalloc(&d_bufs, bufsz ? bufsz : 1));
    CUDA_OK(cudaMalloc(&d_out, (outsz ? outsz : 1) * 4));
    CUDA_OK(cudaMalloc(&d_ctr, n * 2));
    CUDA_OK(cudaMemcpy(d_it, h, n * sizeof(T4Item), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bufs, bufs, bufsz ? bufsz : 1, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_out, 0xAA, (outsz ? outsz : 1) * 4));
    k_t4<<<(n + 127) / 128, 128>>>(d_it, n, d_bufs, d_out, d_ctr);
    CUDA_OK(cudaDeviceSynchronize());
    int32_t *got = (int32_t *)malloc((outsz ? outsz : 1) * 4);
    uint16_t *gctr = (uint16_t *)malloc(n * 2);
    CUDA_OK(cudaMemcpy(got, d_out, (outsz ? outsz : 1) * 4, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gctr, d_ctr, n * 2, cudaMemcpyDeviceToHost));
    cmp_report("T4a", (uint8_t *)gctr, (uint8_t *)exp_ctr, 1, (size_t)n * 2,
               "rej_uniform accepted-count");
    cmp_report("T4b", (uint8_t *)got, (uint8_t *)exp, 1, outsz * 4,
               "rej_uniform accepted coefficients");
    printf("      (%u items, %zu candidate 2-byte draws available, %zu "
           "accepted)\n", n, draws, outsz);
    cudaFree(d_it); cudaFree(d_bufs); cudaFree(d_out); cudaFree(d_ctr);
    free(h); free(exp_ctr); free(bufs); free(exp); free(got); free(gctr); free(raw);
}

/* ================================================================== */
/* T5: poly_uniform, BOTH the reference-shaped and the streamed variant */
__global__ void k_t5(const uint8_t *seeds, const uint16_t *nonces, uint32_t n,
                     uint16_t *out_faithful, uint16_t *out_stream)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t a[HPA_N], b[HPA_N];
    hpa_poly_uniform_faithful(a, seeds + (size_t)i * 32, 32, nonces[i]);
    hpa_poly_uniform_stream(b, seeds + (size_t)i * 32, 32, nonces[i]);
    for (int j = 0; j < HPA_N; j++) {
        out_faithful[(size_t)i * HPA_N + j] = (uint16_t)a[j];
        out_stream[(size_t)i * HPA_N + j] = (uint16_t)b[j];
    }
}

static void test5(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat5_uniform.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3548414bu) { printf("[T5] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t n = rd32(r), sl = rd32(r);
    uint8_t *seeds = (uint8_t *)malloc((size_t)n * sl);
    uint16_t *nonces = (uint16_t *)malloc((size_t)n * 2);
    uint16_t *exp = (uint16_t *)malloc((size_t)n * 256 * 2);
    for (uint32_t i = 0; i < n; i++) {
        memcpy(seeds + (size_t)i * sl, rdb(r, sl), sl);
        nonces[i] = rd16(r);
        memcpy(exp + (size_t)i * 256, rdb(r, 512), 512);
    }
    uint8_t *d_s; uint16_t *d_n, *d_f, *d_st;
    CUDA_OK(cudaMalloc(&d_s, (size_t)n * sl));
    CUDA_OK(cudaMalloc(&d_n, (size_t)n * 2));
    CUDA_OK(cudaMalloc(&d_f, (size_t)n * 512));
    CUDA_OK(cudaMalloc(&d_st, (size_t)n * 512));
    CUDA_OK(cudaMemcpy(d_s, seeds, (size_t)n * sl, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_n, nonces, (size_t)n * 2, cudaMemcpyHostToDevice));
    k_t5<<<(n + 63) / 64, 64>>>(d_s, d_n, n, d_f, d_st);
    CUDA_OK(cudaDeviceSynchronize());
    uint16_t *gf = (uint16_t *)malloc((size_t)n * 512);
    uint16_t *gs = (uint16_t *)malloc((size_t)n * 512);
    CUDA_OK(cudaMemcpy(gf, d_f, (size_t)n * 512, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(gs, d_st, (size_t)n * 512, cudaMemcpyDeviceToHost));
    cmp_report("T5a", (uint8_t *)gf, (uint8_t *)exp, n, 512,
               "poly_uniform, reference-shaped (672-byte buffer + carry)");
    cmp_report("T5b", (uint8_t *)gs, (uint8_t *)exp, n, 512,
               "poly_uniform, streamed one 168-byte block at a time");
    printf("      (%u polys = %u 2-byte candidate draws; the first 24 are the "
           "real polymatkl_expand nonces on the real key rho)\n",
           n, n * 336);
    cudaFree(d_s); cudaFree(d_n); cudaFree(d_f); cudaFree(d_st);
    free(seeds); free(nonces); free(exp); free(gf); free(gs); free(raw);
}

/* ================================================================== */
/* T7: packers */
__global__ void k_t7hb(const int32_t *in, uint32_t n, uint8_t *out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    hpa_poly_pack_highbits(out + (size_t)i * HPA_POLY_HIGHBITS_PACKEDBYTES,
                            in + (size_t)i * HPA_N);
}
__global__ void k_t7lsb(const int32_t *in, uint32_t n, int32_t *out_lsb,
                        uint8_t *out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t t[HPA_N];
    hpa_poly_lsb(t, in + (size_t)i * HPA_N);
    for (int j = 0; j < HPA_N; j++) out_lsb[(size_t)i * HPA_N + j] = t[j];
    hpa_poly_pack_lsb(out + (size_t)i * 32, t);
}

static void test7(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat7_pack.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3748414bu) { printf("[T7] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t nhb = rd32(r), nlsb = rd32(r);
    int32_t *in = (int32_t *)malloc((size_t)nhb * 256 * 4);
    uint8_t *exp = (uint8_t *)malloc((size_t)nhb * 288);
    for (uint32_t i = 0; i < nhb; i++) {
        memcpy(in + (size_t)i * 256, rdb(r, 1024), 1024);
        memcpy(exp + (size_t)i * 288, rdb(r, 288), 288);
    }
    int32_t *lin = (int32_t *)malloc((size_t)nlsb * 256 * 4);
    int32_t *lexp = (int32_t *)malloc((size_t)nlsb * 256 * 4);
    uint8_t *lpexp = (uint8_t *)malloc((size_t)nlsb * 32);
    for (uint32_t i = 0; i < nlsb; i++) {
        memcpy(lin + (size_t)i * 256, rdb(r, 1024), 1024);
        memcpy(lexp + (size_t)i * 256, rdb(r, 1024), 1024);
        memcpy(lpexp + (size_t)i * 32, rdb(r, 32), 32);
    }
    int32_t *d_in; uint8_t *d_out;
    CUDA_OK(cudaMalloc(&d_in, (size_t)nhb * 1024));
    CUDA_OK(cudaMalloc(&d_out, (size_t)nhb * 288));
    CUDA_OK(cudaMemcpy(d_in, in, (size_t)nhb * 1024, cudaMemcpyHostToDevice));
    k_t7hb<<<(nhb + 127) / 128, 128>>>(d_in, nhb, d_out);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *got = (uint8_t *)malloc((size_t)nhb * 288);
    CUDA_OK(cudaMemcpy(got, d_out, (size_t)nhb * 288, cudaMemcpyDeviceToHost));
    cmp_report("T7a", got, exp, nhb, 288, "poly_pack_highbits (9 bits/coeff)");

    int32_t *d_lin, *d_lout; uint8_t *d_lp;
    CUDA_OK(cudaMalloc(&d_lin, (size_t)nlsb * 1024));
    CUDA_OK(cudaMalloc(&d_lout, (size_t)nlsb * 1024));
    CUDA_OK(cudaMalloc(&d_lp, (size_t)nlsb * 32));
    CUDA_OK(cudaMemcpy(d_lin, lin, (size_t)nlsb * 1024, cudaMemcpyHostToDevice));
    k_t7lsb<<<(nlsb + 127) / 128, 128>>>(d_lin, nlsb, d_lout, d_lp);
    CUDA_OK(cudaDeviceSynchronize());
    int32_t *glo = (int32_t *)malloc((size_t)nlsb * 1024);
    uint8_t *glp = (uint8_t *)malloc((size_t)nlsb * 32);
    CUDA_OK(cudaMemcpy(glo, d_lout, (size_t)nlsb * 1024, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(glp, d_lp, (size_t)nlsb * 32, cudaMemcpyDeviceToHost));
    cmp_report("T7b", (uint8_t *)glo, (uint8_t *)lexp, nlsb, 1024, "poly_lsb");
    cmp_report("T7c", glp, lpexp, nlsb, 32, "poly_pack_lsb (1 bit/coeff)");
    printf("      (%u highbits polys = %u coeffs; %u lsb polys = %u coeffs)\n",
           nhb, nhb * 256, nlsb, nlsb * 256);
    cudaFree(d_in); cudaFree(d_out); cudaFree(d_lin); cudaFree(d_lout); cudaFree(d_lp);
    free(in); free(exp); free(lin); free(lexp); free(lpexp);
    free(got); free(glo); free(glp); free(raw);
}

/* ================================================================== */
/* T8: poly_challenge */
__global__ void k_t8(uint32_t nrand, uint32_t nreal, const uint64_t *seeds,
                     const uint8_t *realin, uint8_t *out_buf32,
                     uint8_t *out_mask, uint16_t *out_hwt, uint8_t *out_c)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrand + nreal) return;
    uint8_t buf[HPA_CHAL_INBYTES], mu[32];
    if (i < nrand) {
        prng_bytes(buf, HPA_CHAL_INBYTES, seeds[2 * i]);
        prng_bytes(mu, 32, seeds[2 * i + 1]);
    } else {
        const uint8_t *p = realin + (size_t)(i - nrand) * (HPA_CHAL_INBYTES + 32);
        for (int j = 0; j < HPA_CHAL_INBYTES; j++) buf[j] = p[j];
        for (int j = 0; j < 32; j++) mu[j] = p[HPA_CHAL_INBYTES + j];
    }
    int32_t c[HPA_N];
    uint8_t b32[32], mask;
    uint32_t hwt;
    hpa_poly_challenge(c, buf, mu, b32, &mask, &hwt);
    for (int j = 0; j < 32; j++) out_buf32[(size_t)i * 32 + j] = b32[j];
    out_mask[i] = mask;
    out_hwt[i] = (uint16_t)hwt;
    uint8_t cb[32];
    for (int j = 0; j < 32; j++) cb[j] = 0;
    for (int j = 0; j < HPA_N; j++) cb[j / 8] |= (uint8_t)((c[j] & 1) << (j % 8));
    for (int j = 0; j < 32; j++) out_c[(size_t)i * 32 + j] = cb[j];
}

static void test8(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat8_chal.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3848414bu) { printf("[T8] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t nrand = rd32(r), nreal = rd32(r);
    uint32_t n = nrand + nreal;
    uint64_t *seeds = (uint64_t *)calloc(2 * (size_t)n, 8);
    uint8_t *realin = (uint8_t *)malloc((size_t)(nreal ? nreal : 1) * (1184 + 32));
    uint8_t *e_buf = (uint8_t *)malloc((size_t)n * 32);
    uint8_t *e_mask = (uint8_t *)malloc(n);
    uint16_t *e_hwt = (uint16_t *)malloc((size_t)n * 2);
    uint8_t *e_c = (uint8_t *)malloc((size_t)n * 32);
    for (uint32_t i = 0; i < n; i++) {
        if (i < nrand) { seeds[2 * i] = rd64(r); seeds[2 * i + 1] = rd64(r); }
        else memcpy(realin + (size_t)(i - nrand) * 1216, rdb(r, 1216), 1216);
        memcpy(e_buf + (size_t)i * 32, rdb(r, 32), 32);
        e_mask[i] = *rdb(r, 1);
        e_hwt[i] = rd16(r);
        memcpy(e_c + (size_t)i * 32, rdb(r, 32), 32);
    }
    uint64_t *d_seeds; uint8_t *d_real, *d_buf, *d_mask, *d_c; uint16_t *d_hwt;
    CUDA_OK(cudaMalloc(&d_seeds, 2 * (size_t)n * 8));
    CUDA_OK(cudaMalloc(&d_real, (size_t)(nreal ? nreal : 1) * 1216));
    CUDA_OK(cudaMalloc(&d_buf, (size_t)n * 32));
    CUDA_OK(cudaMalloc(&d_mask, n));
    CUDA_OK(cudaMalloc(&d_hwt, (size_t)n * 2));
    CUDA_OK(cudaMalloc(&d_c, (size_t)n * 32));
    CUDA_OK(cudaMemcpy(d_seeds, seeds, 2 * (size_t)n * 8, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_real, realin, (size_t)(nreal ? nreal : 1) * 1216,
                       cudaMemcpyHostToDevice));
    k_t8<<<(n + 63) / 64, 64>>>(nrand, nreal, d_seeds, d_real, d_buf, d_mask,
                                d_hwt, d_c);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *g_buf = (uint8_t *)malloc((size_t)n * 32);
    uint8_t *g_mask = (uint8_t *)malloc(n);
    uint16_t *g_hwt = (uint16_t *)malloc((size_t)n * 2);
    uint8_t *g_c = (uint8_t *)malloc((size_t)n * 32);
    CUDA_OK(cudaMemcpy(g_buf, d_buf, (size_t)n * 32, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_mask, d_mask, n, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_hwt, d_hwt, (size_t)n * 2, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_c, d_c, (size_t)n * 32, cudaMemcpyDeviceToHost));
    cmp_report("T8a", g_buf, e_buf, n, 32, "challenge 32 squeezed bytes");
    cmp_report("T8b", g_mask, e_mask, 1, n, "challenge unbias mask");
    cmp_report("T8c", (uint8_t *)g_hwt, (uint8_t *)e_hwt, 1, (size_t)n * 2,
               "challenge Hamming weight");
    cmp_report("T8d", g_c, e_c, n, 32, "challenge polynomial c (256 bits)");
    printf("      (%u pseudorandom + %u REAL-signature inputs)\n", nrand, nreal);
    cudaFree(d_seeds); cudaFree(d_real); cudaFree(d_buf); cudaFree(d_mask);
    cudaFree(d_hwt); cudaFree(d_c);
    free(seeds); free(realin); free(e_buf); free(e_mask); free(e_hwt); free(e_c);
    free(g_buf); free(g_mask); free(g_hwt); free(g_c); free(raw);
}

/* ================================================================== */
/* T9: mask logic over all 257 Hamming weights */
__global__ void k_t9(const uint8_t *in, uint32_t n, uint8_t *out_c,
                     uint8_t *out_mask, uint16_t *out_hwt)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t c[HPA_N];
    uint8_t mask;
    uint32_t hwt;
    hpa_challenge_finalize(c, in + (size_t)i * 32, &mask, &hwt);
    uint8_t cb[32];
    for (int j = 0; j < 32; j++) cb[j] = 0;
    for (int j = 0; j < HPA_N; j++) cb[j / 8] |= (uint8_t)((c[j] & 1) << (j % 8));
    for (int j = 0; j < 32; j++) out_c[(size_t)i * 32 + j] = cb[j];
    out_mask[i] = mask;
    out_hwt[i] = (uint16_t)hwt;
}

static void test9(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat9_fin.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x3948414bu) { printf("[T9] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t n = rd32(r);
    uint8_t *in = (uint8_t *)malloc((size_t)n * 32);
    uint8_t *e_c = (uint8_t *)malloc((size_t)n * 32);
    uint8_t *e_m = (uint8_t *)malloc(n);
    uint16_t *e_h = (uint16_t *)malloc((size_t)n * 2);
    for (uint32_t i = 0; i < n; i++) {
        memcpy(in + (size_t)i * 32, rdb(r, 32), 32);
        memcpy(e_c + (size_t)i * 32, rdb(r, 32), 32);
        e_m[i] = *rdb(r, 1);
        e_h[i] = rd16(r);
    }
    uint8_t *d_in, *d_c, *d_m; uint16_t *d_h;
    CUDA_OK(cudaMalloc(&d_in, (size_t)n * 32));
    CUDA_OK(cudaMalloc(&d_c, (size_t)n * 32));
    CUDA_OK(cudaMalloc(&d_m, n));
    CUDA_OK(cudaMalloc(&d_h, (size_t)n * 2));
    CUDA_OK(cudaMemcpy(d_in, in, (size_t)n * 32, cudaMemcpyHostToDevice));
    k_t9<<<(n + 127) / 128, 128>>>(d_in, n, d_c, d_m, d_h);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *g_c = (uint8_t *)malloc((size_t)n * 32);
    uint8_t *g_m = (uint8_t *)malloc(n);
    uint16_t *g_h = (uint16_t *)malloc((size_t)n * 2);
    CUDA_OK(cudaMemcpy(g_c, d_c, (size_t)n * 32, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_m, d_m, n, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(g_h, d_h, (size_t)n * 2, cudaMemcpyDeviceToHost));
    cmp_report("T9a", g_c, e_c, n, 32, "challenge c over hwt 0..256");
    cmp_report("T9b", g_m, e_m, 1, n, "unbias mask over hwt 0..256");
    cmp_report("T9c", (uint8_t *)g_h, (uint8_t *)e_h, 1, (size_t)n * 2,
               "Hamming weight over hwt 0..256");
    cudaFree(d_in); cudaFree(d_c); cudaFree(d_m); cudaFree(d_h);
    free(in); free(e_c); free(e_m); free(e_h); free(g_c); free(g_m); free(g_h);
    free(raw);
}

/* ================================================================== */
/* T11: the K-vector packer plus the concatenation that builds the 1184-byte
 * challenge input. Test 7 covers one polynomial and test 8 consumes a buffer
 * someone else built, so a wrong stride between them would slip past both. */
__global__ void k_t11(const int32_t *hb, const int32_t *lsb, uint32_t n,
                      uint8_t *out)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t *o = out + (size_t)i * HPA_CHAL_INBYTES;
    hpa_polyveck_pack_highbits(o, hb + (size_t)i * HPA_K * HPA_N);
    hpa_poly_pack_lsb(o + HPA_POLYVECK_HIGHBITS_PACKEDBYTES,
                       lsb + (size_t)i * HPA_N);
}

static void test11(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat11_buf.bin", &len);
    Rd r{raw, raw + len};
    if (rd32(r) != 0x4248414bu) { printf("[T11] FAIL bad magic\n"); g_fail = 1; return; }
    uint32_t n = rd32(r);
    const size_t HBB = (size_t)HPA_K * HPA_N * 4, LSB = (size_t)HPA_N * 4;
    int32_t *hb = (int32_t *)malloc((size_t)n * HBB);
    int32_t *ls = (int32_t *)malloc((size_t)n * LSB);
    uint8_t *exp = (uint8_t *)malloc((size_t)n * HPA_CHAL_INBYTES);
    for (uint32_t i = 0; i < n; i++) {
        memcpy((uint8_t *)hb + (size_t)i * HBB, rdb(r, HBB), HBB);
        memcpy((uint8_t *)ls + (size_t)i * LSB, rdb(r, LSB), LSB);
        memcpy(exp + (size_t)i * HPA_CHAL_INBYTES,
               rdb(r, HPA_CHAL_INBYTES), HPA_CHAL_INBYTES);
    }
    int32_t *d_hb, *d_ls; uint8_t *d_o;
    CUDA_OK(cudaMalloc(&d_hb, (size_t)n * HBB));
    CUDA_OK(cudaMalloc(&d_ls, (size_t)n * LSB));
    CUDA_OK(cudaMalloc(&d_o, (size_t)n * HPA_CHAL_INBYTES));
    CUDA_OK(cudaMemcpy(d_hb, hb, (size_t)n * HBB, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ls, ls, (size_t)n * LSB, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_o, 0xAA, (size_t)n * HPA_CHAL_INBYTES));
    k_t11<<<(n + 127) / 128, 128>>>(d_hb, d_ls, n, d_o);
    CUDA_OK(cudaDeviceSynchronize());
    uint8_t *got = (uint8_t *)malloc((size_t)n * HPA_CHAL_INBYTES);
    CUDA_OK(cudaMemcpy(got, d_o, (size_t)n * HPA_CHAL_INBYTES,
                       cudaMemcpyDeviceToHost));
    cmp_report("T11", got, exp, n, HPA_CHAL_INBYTES,
               "polyveck_pack_highbits || poly_pack_lsb, from REAL signatures");
    cudaFree(d_hb); cudaFree(d_ls); cudaFree(d_o);
    free(hb); free(ls); free(exp); free(got); free(raw);
}

/* ================================================================== */
/* Throughput. Measured on the real work shapes, not on an empty loop. */
__global__ void k_bench_uniform(const uint8_t *seed, uint32_t n, int32_t *sink)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int32_t a[HPA_N];
    hpa_poly_uniform_stream(a, seed, 32, (uint16_t)i);
    sink[i] = a[i & 255];
}
__global__ void k_bench_chal(const uint8_t *buf, const uint8_t *mu, uint32_t n,
                             uint8_t *sink)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t b[HPA_CHAL_INBYTES];
    for (int j = 0; j < HPA_CHAL_INBYTES; j++) b[j] = buf[j];
    b[0] ^= (uint8_t)i;
    b[1] ^= (uint8_t)(i >> 8);
    b[2] ^= (uint8_t)(i >> 16);
    int32_t c[HPA_N];
    hpa_poly_challenge(c, b, mu, NULL, NULL, NULL);
    sink[i] = (uint8_t)c[i & 255];
}
__global__ void k_bench_seed(const uint8_t *pk, uint32_t pkl, const uint8_t *key,
                             uint32_t n, uint8_t *sink)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t msg[32], mu[64], sb[64];
    for (int k = 0; k < 8; k++) msg[k] = (uint8_t)(((uint64_t)i) >> (8 * k));
    for (int k = 8; k < 32; k++) msg[k] = 0;
    hpa_seed_schedule(mu, sb, pk, pkl, msg, 32, key);
    sink[i] = sb[0];
}

static void bench(const char *dir)
{
    size_t len;
    uint8_t *raw = slurp(dir, "kat2_seed.bin", &len);
    Rd r{raw, raw + len};
    rd32(r); rd32(r);
    uint32_t pkl = rd32(r);
    const uint8_t *pk = rdb(r, pkl);
    const uint8_t *key = rdb(r, 32);

    uint8_t *d_pk, *d_key, *d_sink, *d_buf, *d_mu;
    int32_t *d_isink;
    CUDA_OK(cudaMalloc(&d_pk, pkl));
    CUDA_OK(cudaMalloc(&d_key, 32));
    CUDA_OK(cudaMemcpy(d_pk, pk, pkl, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_key, key, 32, cudaMemcpyHostToDevice));

    const uint32_t NU = 1u << 20;
    CUDA_OK(cudaMalloc(&d_isink, (size_t)NU * 4));
    CUDA_OK(cudaMalloc(&d_sink, NU));
    CUDA_OK(cudaMalloc(&d_buf, HPA_CHAL_INBYTES));
    CUDA_OK(cudaMalloc(&d_mu, 32));
    CUDA_OK(cudaMemset(d_buf, 0x5A, HPA_CHAL_INBYTES));
    CUDA_OK(cudaMemset(d_mu, 0xA5, 32));

    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    float ms;
    int NT = 64;

    k_bench_uniform<<<(NU + NT - 1) / NT, NT>>>(d_key, NU, d_isink);
    CUDA_OK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    k_bench_uniform<<<(NU + NT - 1) / NT, NT>>>(d_key, NU, d_isink);
    cudaEventRecord(b); CUDA_OK(cudaEventSynchronize(b));
    cudaEventElapsedTime(&ms, a, b);
    printf("[BENCH] poly_uniform (ExpandA)  : %.2f M poly/s   (%u polys in %.2f ms)"
           "  -> %.2f M matrix-expansions/s at 24 polys each\n",
           NU / (ms * 1e3), NU, ms, NU / (ms * 1e3) / 24.0);

    k_bench_chal<<<(NU + NT - 1) / NT, NT>>>(d_buf, d_mu, NU, d_sink);
    CUDA_OK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    k_bench_chal<<<(NU + NT - 1) / NT, NT>>>(d_buf, d_mu, NU, d_sink);
    cudaEventRecord(b); CUDA_OK(cudaEventSynchronize(b));
    cudaEventElapsedTime(&ms, a, b);
    printf("[BENCH] poly_challenge          : %.2f M challenge/s (%u in %.2f ms)"
           "  -> at 5.9 attempts/signature that is %.2f M signatures/s\n",
           NU / (ms * 1e3), NU, ms, NU / (ms * 1e3) / 5.9);

    k_bench_seed<<<(NU + NT - 1) / NT, NT>>>(d_pk, pkl, d_key, NU, d_sink);
    CUDA_OK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    k_bench_seed<<<(NU + NT - 1) / NT, NT>>>(d_pk, pkl, d_key, NU, d_sink);
    cudaEventRecord(b); CUDA_OK(cudaEventSynchronize(b));
    cudaEventElapsedTime(&ms, a, b);
    printf("[BENCH] seed schedule           : %.2f M signature-seedings/s "
           "(%u in %.2f ms; absorbs %u+32 bytes then 32+64)\n",
           NU / (ms * 1e3), NU, ms, pkl);

    cudaFree(d_pk); cudaFree(d_key); cudaFree(d_sink); cudaFree(d_isink);
    cudaFree(d_buf); cudaFree(d_mu);
    free(raw);
}

/* ================================================================== */
int main(int argc, char *argv[])
{
    const char *dir = (argc > 1) ? argv[1] : ".";
    int do_bench = 0;
    for (int i = 2; i < argc; i++)
        if (!strcmp(argv[i], "--bench")) do_bench = 1;

    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    printf("HAETAE-260 symmetric-component CUDA KAT checker\n");
    printf("  GPU: %s  sm_%d%d  %d SMs  %.1f GB\n\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / 1073741824.0);

    /* the whole KAT lives in local arrays inside the kernels; give the driver
     * room for it rather than finding out via an unspecified launch failure */
    CUDA_OK(cudaDeviceSetLimit(cudaLimitStackSize, 16384));

    test1(dir);
    test2(dir);
    test3(dir);
    test4(dir);
    test5(dir);
    test7(dir);
    test8(dir);
    test9(dir);
    test11(dir);

    if (do_bench) { printf("\n"); bench(dir); }

    printf("\n==== VERDICT: %s ====\n", g_fail ? "FAIL" : "PASS (bit-exact)");
    return g_fail ? 1 : 0;
}
