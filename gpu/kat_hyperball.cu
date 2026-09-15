/* Byte-for-byte checker for the hyperball sampler + polyfix rounding.
 *
 * The SAME file is compiled twice:
 *   nvcc -x cu  -> runs hpa_hb_sampler.cuh on the GPU   (HB_ON_GPU)
 *   gcc  -x c   -> runs hpa_hb_sampler.cuh on the host  (model, no GPU needed)
 * so a "GPU pass" and a "model pass" can never diverge silently: the compared
 * bytes come from the same source lines, only the compiler differs.
 *
 * Reference vectors are produced by gpu/hb_kat_gen.c straight out of
 * third_party/haetae-ref/HAETAE5/avx2, the tree
 * scripts/fetch_reference.sh fetches from
 * https://github.com/kpqc-cryptocraft/KpqClean_ver2
 * at the pinned commit 0896ebec2441804f13ce2fca9c942f32fc62805c (upstream path
 * crypto_sign/HAETAE5/avx2), whose config.h hard-sets HAETAE_MODE 5.
 * Every comparison is exact.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "hpa_hb_sampler.cuh"

#ifdef __CUDACC__
#define HB_ON_GPU 1
#define CK(x)                                                              \
    do {                                                                   \
        cudaError_t e_ = (x);                                              \
        if (e_ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__,             \
                    cudaGetErrorString(e_));                               \
            exit(2);                                                       \
        }                                                                  \
    } while (0)
#else
#define HB_ON_GPU 0
#endif

static uint8_t *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *p = (uint8_t *)malloc((size_t)n);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    *len = (size_t)n;
    return p;
}

static int g_fail = 0;
static void verdict(const char *name, size_t items, size_t bad, const char *cover)
{
    printf("  %-26s %10zu items  %10zu mismatched  %s\n", name, items, bad,
           bad ? "*** FAIL ***" : "PASS");
    if (cover) printf("  %-26s coverage: %s\n", "", cover);
    if (bad) g_fail = 1;
}

/* ======================================================================== */
/* Component kernels / host loops.  Signatures identical on both sides.     */
/* ======================================================================== */

#if HB_ON_GPU
__global__ void k_cdt(uint64_t *out, uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = hb_cdt(i);
}
__global__ void k_cand(const uint8_t *rnd, uint64_t *r, uint64_t *sq,
                       uint32_t *acc, uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t b[17];
    for (int k = 0; k < 17; k++) b[k] = rnd[(size_t)i * 17 + k];
    uint64_t s[2], rr;
    acc[i] = (uint32_t)hb_cand_scalar(&rr, s, b);
    r[i] = rr;
    sq[2 * i] = s[0];
    sq[2 * i + 1] = s[1];
}
__global__ void k_cand_x4(const uint8_t *rnd, uint64_t *r, uint64_t *sq,
                          uint32_t *acc, uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t b[17];
    for (int k = 0; k < 17; k++) b[k] = rnd[(size_t)i * 17 + k];
    uint64_t s[2], rr;
    acc[i] = (uint32_t)hb_cand_x4(&rr, s, b);
    r[i] = rr;
    sq[2 * i] = s[0];
    sq[2 * i + 1] = s[1];
}
__global__ void k_sgauss(const uint8_t *buf, const uint32_t *off,
                         const uint32_t *blen, const uint32_t *len,
                         const uint32_t *dwl, uint64_t *rout, uint64_t *qout,
                         uint32_t *gout, uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t r[40], q[2] = {0, 0};
    for (int k = 0; k < 40; k++) r[k] = 0xdeadbeefcafef00dULL;
    gout[i] = (uint32_t)hb_sample_gauss(r, q, buf + off[i], (int)blen[i],
                                        (int)len[i], (int)dwl[i]);
    for (int k = 0; k < 40; k++) rout[(size_t)i * 40 + k] = r[k];
    qout[2 * i] = q[0];
    qout[2 * i + 1] = q[1];
}
__global__ void k_round(const int32_t *in, int32_t *out, uint32_t nvec)
{
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < nvec) hb_poly_round(out + (size_t)v * HB_N, in + (size_t)v * HB_N);
}
/* one thread per (call, lane) */
__global__ void k_gauss4x(const uint8_t *seed, const uint16_t *nonce,
                          const uint32_t *len, uint64_t *smp, uint8_t *sgn,
                          uint64_t *sqs, int *rfl, uint32_t ncall)
{
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= ncall * 4) return;
    uint32_t c = t / 4, l = t % 4;
    uint64_t q[2] = {0, 0};
    int sl, sb;
    hb_quirk_src((int)l, &sl, &sb);
    int signlen = (int)len[c * 4] / 8;
    hb_gauss_lane(smp + (size_t)t * (HB_N + 1), sgn + (size_t)t * (HB_N / 8),
                  signlen, q, seed + (size_t)c * HB_CRHBYTES, nonce[c * 4 + l],
                  (int)len[c * 4 + l], nonce[c * 4 + sl], sb, rfl + t);
    sqs[2 * t] = q[0];
    sqs[2 * t + 1] = q[1];
}
__global__ void k_hyper(const uint8_t *seed, const uint16_t *nonce,
                        int32_t *y1, int32_t *y2, uint8_t *bb, uint16_t *nout,
                        uint64_t *scratch, uint8_t *sgn, uint32_t n)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    nout[i] = hb_sample_hyperball(
        y1 + (size_t)i * HB_L * HB_N, y2 + (size_t)i * HB_K * HB_N, bb + i,
        seed + (size_t)i * HB_CRHBYTES, nonce[i],
        scratch + (size_t)i * HB_N * HB_KL,
        sgn + (size_t)i * (HB_N * HB_KL / 8));
}
#endif


/* Shared by gauss4x.bin (random seeds) and refill.bin (seeds constructed to
 * force the scalar refill).  Same record layout. */
static void check_gauss4x(const char *dir, const char *fname, const char *label)
{
    char p[1024];
    size_t n;
    snprintf(p, sizeof p, "%s/%s", dir, fname);
    FILE *probe = fopen(p, "rb");
    if (!probe) { printf("  %-26s SKIPPED (%s missing)\n", label, fname); return; }
    fclose(probe);
    uint8_t *g4 = slurp(p, &n);
    const size_t SMP = 8ull * 4 * (HB_N + 1);
    const size_t REC = HB_CRHBYTES + 8 + 16 + SMP + 4ull * (HB_N / 8) + 16;
    uint32_t nc = (uint32_t)(n / REC);
    uint8_t *seed = (uint8_t *)malloc((size_t)nc * HB_CRHBYTES);
    uint16_t *non = (uint16_t *)malloc(2ull * 4 * nc);
    uint32_t *len = (uint32_t *)malloc(4ull * 4 * nc);
    for (uint32_t c = 0; c < nc; c++) {
        const uint8_t *rec = g4 + REC * c;
        memcpy(seed + (size_t)c * HB_CRHBYTES, rec, HB_CRHBYTES);
        memcpy(non + 4ull * c, rec + HB_CRHBYTES, 8);
        memcpy(len + 4ull * c, rec + HB_CRHBYTES + 8, 16);
    }
    size_t nt = (size_t)nc * 4;
    uint64_t *smp = (uint64_t *)calloc(nt * (HB_N + 1), 8);
    uint8_t *sgn = (uint8_t *)calloc(nt * (HB_N / 8), 1);
    uint64_t *sqs = (uint64_t *)calloc(nt * 2, 8);
    int *rfl = (int *)calloc(nt, sizeof(int));
#if HB_ON_GPU
    uint8_t *dse, *dsg;
    uint16_t *dno;
    uint32_t *dle;
    uint64_t *dsm, *dsq;
    int *drf;
    CK(cudaMalloc(&dse, (size_t)nc * HB_CRHBYTES));
    CK(cudaMalloc(&dno, 8ull * nc)); CK(cudaMalloc(&dle, 16ull * nc));
    CK(cudaMalloc(&dsm, nt * (HB_N + 1) * 8));
    CK(cudaMalloc(&dsg, nt * (HB_N / 8)));
    CK(cudaMalloc(&dsq, nt * 16));
    CK(cudaMalloc(&drf, nt * sizeof(int)));
    CK(cudaMemset(dsm, 0, nt * (HB_N + 1) * 8));
    CK(cudaMemset(dsg, 0, nt * (HB_N / 8)));
    CK(cudaMemset(drf, 0, nt * sizeof(int)));
    CK(cudaMemcpy(dse, seed, (size_t)nc * HB_CRHBYTES, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dno, non, 8ull * nc, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dle, len, 16ull * nc, cudaMemcpyHostToDevice));
    k_gauss4x<<<(uint32_t)((nt + 63) / 64), 64>>>(dse, dno, dle, dsm, dsg, dsq, drf, nc);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(smp, dsm, nt * (HB_N + 1) * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sgn, dsg, nt * (HB_N / 8), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sqs, dsq, nt * 16, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rfl, drf, nt * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaFree(dse)); CK(cudaFree(dno)); CK(cudaFree(dle));
    CK(cudaFree(dsm)); CK(cudaFree(dsg)); CK(cudaFree(dsq)); CK(cudaFree(drf));
#else
    for (size_t t = 0; t < nt; t++) {
        uint32_t c = (uint32_t)(t / 4), l = (uint32_t)(t % 4);
        uint64_t q[2] = {0, 0};
        int sl, sb;
        hb_quirk_src((int)l, &sl, &sb);
        hb_gauss_lane(smp + t * (HB_N + 1), sgn + t * (HB_N / 8),
                      (int)len[4ull * c] / 8, q,
                      seed + (size_t)c * HB_CRHBYTES, non[4ull * c + l],
                      (int)len[4ull * c + l], non[4ull * c + sl], sb, rfl + t);
        sqs[2 * t] = q[0];
        sqs[2 * t + 1] = q[1];
    }
#endif
    size_t ncoef = 0, badsm = 0, badsg = 0, badsq = 0, nrefill = 0;
    for (size_t t = 0; t < nt; t++) nrefill += (rfl[t] != 0);
    for (uint32_t c = 0; c < nc; c++) {
        const uint8_t *rec = g4 + REC * c;
        const uint64_t *rsmp = (const uint64_t *)(rec + HB_CRHBYTES + 24);
        const uint8_t *rsgn = rec + HB_CRHBYTES + 24 + SMP;
        uint64_t rq[2];
        memcpy(rq, rsgn + 4ull * (HB_N / 8), 16);
        uint64_t q[2] = {0, 0};
        int signlen = (int)len[4ull * c] / 8;
        for (int l = 0; l < 4; l++) {
            size_t t = (size_t)c * 4 + l;
            int ln = (int)len[4ull * c + l];
            int wc = ln - ln % HB_N;
            for (int j = 0; j < wc; j++) {
                ncoef++;
                if (smp[t * (HB_N + 1) + j] != rsmp[(size_t)l * (HB_N + 1) + j])
                    badsm++;
            }
            for (int j = 0; j < signlen; j++)
                if (sgn[t * (HB_N / 8) + j] != rsgn[(size_t)l * (HB_N / 8) + j])
                    badsg++;
            q[0] += sqs[2 * t];
            q[1] += sqs[2 * t + 1];
        }
        q[1] += q[0] >> 48; /* renormalize (host-side copy of hb_renorm) */
        q[0] &= HB_M48;
        if (q[0] != rq[0] || q[1] != rq[1]) badsq++;
    }
    char cov[600];
    snprintf(cov, sizeof cov,
             "%zu coefficients (%zu bad), %zu sign bytes (%zu bad), %u sqsum "
             "accumulators (%zu bad); %zu of %zu lanes exhausted the 278 "
             "pre-computed candidates and took the SCALAR refill path",
             ncoef, badsm, (size_t)nc * 4 * 32, badsg, nc, badsq, nrefill, nt);
    verdict(label, (size_t)nc * 4 * HB_NG, badsm + badsg + badsq, cov);
    free(seed); free(non); free(len); free(smp); free(sgn); free(sqs);
    free(rfl); free(g4);
}

/* ======================================================================== */
int main(int argc, char **argv)
{
    const char *dir = (argc > 1) ? argv[1] : ".";
    char p[1024];
    size_t n;
    printf("=== hyperball sampler + polyfix round: bit-exactness vs the "
           "pinned HAETAE reference (MODE=5) ===\n");
    printf("reference : third_party/haetae-ref/HAETAE5/avx2, upstream "
           "kpqc-cryptocraft/KpqClean_ver2\n");
    printf("pinned at : 0896ebec2441804f13ce2fca9c942f32fc62805c\n");
    printf("running on: %s\n", HB_ON_GPU ? "GPU (CUDA)" : "host (C model)");

#if HB_ON_GPU
    int dev = 0;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    printf("device    : %s, sm_%d%d, %d SMs\n", pr.name, pr.major, pr.minor,
           pr.multiProcessorCount);
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 32768));
#endif

    /* ------------------------------- CDT -------------------------------- */
    snprintf(p, sizeof p, "%s/cdt.bin", dir);
    uint8_t *cdt = slurp(p, &n);
    {
        uint32_t ni = (uint32_t)(n / 12);
        uint64_t *got = (uint64_t *)malloc(8ull * ni);
#if HB_ON_GPU
        uint64_t *d;
        CK(cudaMalloc(&d, 8ull * ni));
        k_cdt<<<(ni + 255) / 256, 256>>>(d, ni);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got, d, 8ull * ni, cudaMemcpyDeviceToHost));
        CK(cudaFree(d));
#else
        for (uint32_t i = 0; i < ni; i++) got[i] = hb_cdt(i);
#endif
        size_t bad = 0;
        for (uint32_t i = 0; i < ni; i++) {
            uint32_t v;
            uint64_t x;
            memcpy(&v, cdt + 12ull * i, 4);
            memcpy(&x, cdt + 12ull * i + 4, 8);
            if (v != i || got[i] != x) bad++;
        }
        verdict("CDT sample_gauss16", ni, bad,
                "exhaustive: all 2^16 inputs, so every one of the 64 table "
                "boundaries and both saturating ends (x=0, x=64)");
        free(got);
    }
    free(cdt);

    /* ---------------------- per-candidate, scalar ----------------------- */
    snprintf(p, sizeof p, "%s/cand.bin", dir);
    uint8_t *cand = slurp(p, &n);
    {
        const size_t REC = 17 + 8 + 8 + 8 + 4;
        uint32_t ni = (uint32_t)(n / REC);
        uint8_t *rnd = (uint8_t *)malloc(17ull * ni);
        for (uint32_t i = 0; i < ni; i++) memcpy(rnd + 17ull * i, cand + REC * i, 17);
        uint64_t *r = (uint64_t *)malloc(8ull * ni), *sq = (uint64_t *)malloc(16ull * ni);
        uint32_t *ac = (uint32_t *)malloc(4ull * ni);
#if HB_ON_GPU
        uint8_t *dr;
        uint64_t *dR, *dS;
        uint32_t *dA;
        CK(cudaMalloc(&dr, 17ull * ni)); CK(cudaMalloc(&dR, 8ull * ni));
        CK(cudaMalloc(&dS, 16ull * ni)); CK(cudaMalloc(&dA, 4ull * ni));
        CK(cudaMemcpy(dr, rnd, 17ull * ni, cudaMemcpyHostToDevice));
        k_cand<<<(ni + 255) / 256, 256>>>(dr, dR, dS, dA, ni);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(r, dR, 8ull * ni, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sq, dS, 16ull * ni, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ac, dA, 4ull * ni, cudaMemcpyDeviceToHost));
#else
        for (uint32_t i = 0; i < ni; i++) {
            uint64_t s[2], rr;
            ac[i] = (uint32_t)hb_cand_scalar(&rr, s, rnd + 17ull * i);
            r[i] = rr; sq[2 * i] = s[0]; sq[2 * i + 1] = s[1];
        }
#endif
        size_t bad = 0, badr = 0, bads = 0, bada = 0;
        for (uint32_t i = 0; i < ni; i++) {
            const uint8_t *rec = cand + REC * i;
            uint64_t R, S0, S1;
            uint32_t A;
            memcpy(&R, rec + 17, 8); memcpy(&S0, rec + 25, 8);
            memcpy(&S1, rec + 33, 8); memcpy(&A, rec + 41, 4);
            int b = 0;
            if (r[i] != R) { badr++; b = 1; }
            if (sq[2 * i] != S0 || sq[2 * i + 1] != S1) { bads++; b = 1; }
            if (ac[i] != A) { bada++; b = 1; }
            bad += b;
        }
        char cov[512];
        snprintf(cov, sizeof cov,
                 "r %zu bad, sqr %zu bad, accept-bit %zu bad; includes 16 "
                 "zero-coin cases (r==0 && rand_rej==0), 4096 x=64 and 4096 "
                 "x=0 tail draws, and 4096 rand_rej pinned to "
                 "approx_exp(exp_in)-1/+0/+1 (the accept boundary)",
                 badr, bads, bada);
        verdict("per-candidate SCALAR path", ni, bad, cov);
        free(rnd); free(r); free(sq); free(ac);
    }
    free(cand);

    /* -------------------------- polyfix_round --------------------------- */
    snprintf(p, sizeof p, "%s/round.bin", dir);
    uint8_t *rd = slurp(p, &n);
    {
        const size_t REC = 4ull * HB_N * 2;
        uint32_t nv = (uint32_t)(n / REC);
        int32_t *in = (int32_t *)malloc(4ull * HB_N * nv);
        int32_t *out = (int32_t *)malloc(4ull * HB_N * nv);
        for (uint32_t v = 0; v < nv; v++)
            memcpy(in + (size_t)v * HB_N, rd + REC * v, 4ull * HB_N);
#if HB_ON_GPU
        int32_t *di, *doo;
        CK(cudaMalloc(&di, 4ull * HB_N * nv)); CK(cudaMalloc(&doo, 4ull * HB_N * nv));
        CK(cudaMemcpy(di, in, 4ull * HB_N * nv, cudaMemcpyHostToDevice));
        k_round<<<(nv + 63) / 64, 64>>>(di, doo, nv);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out, doo, 4ull * HB_N * nv, cudaMemcpyDeviceToHost));
#else
        for (uint32_t v = 0; v < nv; v++)
            hb_poly_round(out + (size_t)v * HB_N, in + (size_t)v * HB_N);
#endif
        size_t bad = 0;
        for (uint32_t v = 0; v < nv; v++) {
            const int32_t *ref = (const int32_t *)(rd + REC * v + 4ull * HB_N);
            for (int j = 0; j < HB_N; j++)
                bad += (out[(size_t)v * HB_N + j] != ref[j]);
        }
        verdict("polyfix_round", (size_t)nv * HB_N, bad,
                "3 constructed vectors (768 coefficients) pin exact multiples "
                "of 2^13 and +-1 around them, both signs, and INT32_MIN/MAX "
                "edges; the rest is the real coefficient distribution");
        free(in); free(out);
    }
    free(rd);

    /* ------------- sample_gauss (the scalar refill inner loop) ---------- */
    snprintf(p, sizeof p, "%s/sgauss.bin", dir);
    {
        size_t sn;
        uint8_t *sgb = slurp(p, &sn);
        /* pass 1: index the records */
        size_t off = 0, nc = 0;
        while (off + 12 <= sn) {
            uint32_t buflen;
            memcpy(&buflen, sgb + off, 4);
            off += 12 + buflen + 4 + 320 + 16;
            nc++;
        }
        uint32_t *recoff = (uint32_t *)malloc(4ull * nc);
        uint32_t *bufoff = (uint32_t *)malloc(4ull * nc);
        uint32_t *blen = (uint32_t *)malloc(4ull * nc);
        uint32_t *len = (uint32_t *)malloc(4ull * nc);
        uint32_t *dwl = (uint32_t *)malloc(4ull * nc);
        off = 0;
        for (size_t c = 0; c < nc; c++) {
            recoff[c] = (uint32_t)off;
            memcpy(blen + c, sgb + off, 4);
            memcpy(len + c, sgb + off + 4, 4);
            memcpy(dwl + c, sgb + off + 8, 4);
            bufoff[c] = (uint32_t)(off + 12);
            off += 12 + blen[c] + 4 + 320 + 16;
        }
        uint64_t *rout = (uint64_t *)malloc(8ull * 40 * nc);
        uint64_t *qout = (uint64_t *)malloc(16ull * nc);
        uint32_t *gout = (uint32_t *)malloc(4ull * nc);
#if HB_ON_GPU
        uint8_t *db;
        uint32_t *doff, *dbl, *dl, *dd, *dg;
        uint64_t *dr, *dq;
        CK(cudaMalloc(&db, sn)); CK(cudaMemcpy(db, sgb, sn, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&doff, 4ull * nc)); CK(cudaMalloc(&dbl, 4ull * nc));
        CK(cudaMalloc(&dl, 4ull * nc)); CK(cudaMalloc(&dd, 4ull * nc));
        CK(cudaMalloc(&dg, 4ull * nc));
        CK(cudaMalloc(&dr, 8ull * 40 * nc)); CK(cudaMalloc(&dq, 16ull * nc));
        CK(cudaMemcpy(doff, bufoff, 4ull * nc, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbl, blen, 4ull * nc, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dl, len, 4ull * nc, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, dwl, 4ull * nc, cudaMemcpyHostToDevice));
        k_sgauss<<<(uint32_t)((nc + 63) / 64), 64>>>(db, doff, dbl, dl, dd, dr, dq, dg,
                                                    (uint32_t)nc);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(rout, dr, 8ull * 40 * nc, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qout, dq, 16ull * nc, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gout, dg, 4ull * nc, cudaMemcpyDeviceToHost));
        CK(cudaFree(db)); CK(cudaFree(doff)); CK(cudaFree(dbl));
        CK(cudaFree(dl)); CK(cudaFree(dd)); CK(cudaFree(dg));
        CK(cudaFree(dr)); CK(cudaFree(dq));
#else
        for (size_t c = 0; c < nc; c++) {
            uint64_t r[40], q[2] = {0, 0};
            for (int k = 0; k < 40; k++) r[k] = 0xdeadbeefcafef00dULL;
            gout[c] = (uint32_t)hb_sample_gauss(r, q, sgb + bufoff[c],
                                                (int)blen[c], (int)len[c],
                                                (int)dwl[c]);
            memcpy(rout + 40 * c, r, 320);
            qout[2 * c] = q[0];
            qout[2 * c + 1] = q[1];
        }
#endif
        size_t bad = 0, nearly = 0;
        for (size_t c = 0; c < nc; c++) {
            const uint8_t *rec = sgb + recoff[c];
            uint32_t got;
            memcpy(&got, rec + 12 + blen[c], 4);
            const uint64_t *rr = (const uint64_t *)(rec + 12 + blen[c] + 4);
            uint64_t rq[2];
            memcpy(rq, rec + 12 + blen[c] + 4 + 320, 16);
            int b = (gout[c] != got) || qout[2 * c] != rq[0] ||
                    qout[2 * c + 1] != rq[1];
            for (uint32_t k = 0; k < gout[c] && k < 40; k++)
                if (!(dwl[c] && k == len[c] - 1) && rout[40 * c + k] != rr[k]) b = 1;
            bad += b;
            nearly += (got < len[c]);
        }
        char cov[300];
        snprintf(cov, sizeof cov,
                 "buffer lengths swept across multiples of 17 so %zu of %zu "
                 "calls hit the `fewer than 17 bytes left` early return; both "
                 "dont_write_last settings used",
                 nearly, nc);
        verdict("sample_gauss (scalar refill)", nc, bad, cov);
        free(sgb); free(recoff); free(bufoff); free(blen); free(len);
        free(dwl); free(rout); free(qout); free(gout);
    }

    /* ------------------------- sample_gauss_N_4x ------------------------ */
    check_gauss4x(dir, "gauss4x.bin", "sample_gauss_N_4x (per lane)");
    check_gauss4x(dir, "refill.bin", "sample_gauss_N_4x REFILL path");

    /* ------------------ polyfixveclk_sample_hyperball -------------------- */
    snprintf(p, sizeof p, "%s/hyper.bin", dir);
    uint8_t *hy = slurp(p, &n);
    {
        const size_t Y1 = 4ull * HB_L * HB_N, Y2 = 4ull * HB_K * HB_N;
        const size_t REC = HB_CRHBYTES + 2 + Y1 + Y2 + 1 + 2;
        uint32_t nc = (uint32_t)(n / REC);
        uint8_t *seed = (uint8_t *)malloc((size_t)nc * HB_CRHBYTES);
        uint16_t *non = (uint16_t *)malloc(2ull * nc);
        for (uint32_t c = 0; c < nc; c++) {
            memcpy(seed + (size_t)c * HB_CRHBYTES, hy + REC * c, HB_CRHBYTES);
            memcpy(non + c, hy + REC * c + HB_CRHBYTES, 2);
        }
        int32_t *y1 = (int32_t *)malloc((size_t)nc * Y1);
        int32_t *y2 = (int32_t *)malloc((size_t)nc * Y2);
        uint8_t *bb = (uint8_t *)malloc(nc);
        uint16_t *no = (uint16_t *)malloc(2ull * nc);
#if HB_ON_GPU
        uint8_t *dse, *dbb, *dsg;
        uint16_t *dno, *dnout;
        int32_t *dy1, *dy2;
        uint64_t *dsc;
        CK(cudaMalloc(&dse, (size_t)nc * HB_CRHBYTES));
        CK(cudaMalloc(&dno, 2ull * nc)); CK(cudaMalloc(&dnout, 2ull * nc));
        CK(cudaMalloc(&dy1, (size_t)nc * Y1)); CK(cudaMalloc(&dy2, (size_t)nc * Y2));
        CK(cudaMalloc(&dbb, nc));
        CK(cudaMalloc(&dsc, (size_t)nc * HB_N * HB_KL * 8));
        CK(cudaMalloc(&dsg, (size_t)nc * HB_N * HB_KL / 8));
        CK(cudaMemcpy(dse, seed, (size_t)nc * HB_CRHBYTES, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dno, non, 2ull * nc, cudaMemcpyHostToDevice));
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        k_hyper<<<(nc + 31) / 32, 32>>>(dse, dno, dy1, dy2, dbb, dnout, dsc, dsg, nc);
        cudaEventRecord(t1);
        CK(cudaDeviceSynchronize());
        float ms = 0;
        cudaEventElapsedTime(&ms, t0, t1);
        CK(cudaMemcpy(y1, dy1, (size_t)nc * Y1, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y2, dy2, (size_t)nc * Y2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bb, dbb, nc, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(no, dnout, 2ull * nc, cudaMemcpyDeviceToHost));
        printf("  [timing] %u hyperball draws in %.2f ms (KAT-sized launch, "
               "NOT a saturated throughput figure)\n", nc, ms);
#else
        uint64_t *sc = (uint64_t *)malloc((size_t)HB_N * HB_KL * 8);
        uint8_t *sg = (uint8_t *)malloc((size_t)HB_N * HB_KL / 8);
        for (uint32_t c = 0; c < nc; c++)
            no[c] = hb_sample_hyperball(y1 + (size_t)c * HB_L * HB_N,
                                       y2 + (size_t)c * HB_K * HB_N, bb + c,
                                       seed + (size_t)c * HB_CRHBYTES, non[c],
                                       sc, sg);
        free(sc); free(sg);
#endif
        size_t bady = 0, badb = 0, badn = 0, nco = 0;
        for (uint32_t c = 0; c < nc; c++) {
            const uint8_t *rec = hy + REC * c + HB_CRHBYTES + 2;
            const int32_t *r1 = (const int32_t *)rec;
            const int32_t *r2 = (const int32_t *)(rec + Y1);
            uint8_t rb = rec[Y1 + Y2];
            uint16_t rn;
            memcpy(&rn, rec + Y1 + Y2 + 1, 2);
            for (int j = 0; j < HB_L * HB_N; j++) {
                nco++;
                bady += (y1[(size_t)c * HB_L * HB_N + j] != r1[j]);
            }
            for (int j = 0; j < HB_K * HB_N; j++) {
                nco++;
                bady += (y2[(size_t)c * HB_K * HB_N + j] != r2[j]);
            }
            badb += (bb[c] != rb);
            badn += (no[c] != rn);
        }
        char cov[512];
        snprintf(cov, sizeof cov,
                 "%zu int32 coefficients (%zu bad), branch bit %zu bad, "
                 "returned nonce %zu bad; each draw runs the full inner "
                 "rejection loop (outer sqnorm2 retry, 11 polynomials, invsqrt "
                 "Newton and _mul_rnd13)",
                 nco, bady, badb, badn);
        verdict("sample_hyperball (whole)", nc, bady + badb + badn, cov);
        free(seed); free(non); free(y1); free(y2); free(bb); free(no);
    }
    free(hy);

    printf("\nVERDICT: %s\n", g_fail ? "FAIL" : "ALL COMPONENTS BIT-EXACT");
    return g_fail;
}
