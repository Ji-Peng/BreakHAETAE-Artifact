/* hintchain_kat_check.cu -- run the CUDA mod-2q hint chain on the exact inputs
 * the CPU reference was given and compare BYTE FOR BYTE.
 *
 * Modes:
 *   check <file.kat>   replay every section on the GPU, memcmp the raw output
 *                      bytes against the reference's.
 *   sweep              exhaustive: every one of the 2^32 int32 inputs pushed
 *                      through each per-coefficient map on the GPU and
 *                      compared, in 2^24-value chunks, against the AVX2
 *                      reference computed in-process on the same node.
 *                      Needs -DHC_HAVE_REF (links hintchain_ref.c).
 *   bench [n]          throughput of the three composite chains.
 *   all <file.kat>     check, then sweep, then bench.
 *
 * "PASS" means: not one byte differs.  Anything else prints the first
 * offending item with both values and exits non-zero.
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hpa_hintchain.cuh"
#ifdef HC_HAVE_REF
#include "hintchain_ref.h"
#endif

#define CK(x)                                                                 \
    do {                                                                      \
        cudaError_t e_ = (x);                                                 \
        if (e_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA %s @ %s:%d\n", cudaGetErrorString(e_),      \
                    __FILE__, __LINE__);                                      \
            exit(2);                                                          \
        }                                                                     \
    } while (0)

static int g_fail = 0;

/* ------------------------------------------------------------------ */
/* KAT reader                                                         */
/* ------------------------------------------------------------------ */
typedef struct {
    char name[24];
    uint32_t nitems, win, wout;
    int32_t *in, *out;
} section;

typedef struct {
    uint32_t ver, mode, N, K, L, Q, DQ, alpha, dq2a, dqrec, nsec;
    section *sec;
} katfile;

static void rd(FILE *f, void *p, size_t n)
{
    if (fread(p, 1, n, f) != n) {
        fprintf(stderr, "short read\n");
        exit(1);
    }
}

static void kat_load(const char *path, katfile *kf)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    char magic[8];
    rd(f, magic, 8);
    if (memcmp(magic, "HPAHC01", 8)) {
        fprintf(stderr, "bad magic\n");
        exit(1);
    }
    rd(f, &kf->ver, 4);
    rd(f, &kf->mode, 4);
    rd(f, &kf->N, 4);
    rd(f, &kf->K, 4);
    rd(f, &kf->L, 4);
    rd(f, &kf->Q, 4);
    rd(f, &kf->DQ, 4);
    rd(f, &kf->alpha, 4);
    rd(f, &kf->dq2a, 4);
    rd(f, &kf->dqrec, 4);
    rd(f, &kf->nsec, 4);

    /* A KAT for the wrong parameter set that still parses is precisely the
     * silent failure this project keeps paying for.  Refuse it. */
    if (kf->mode != 5 || kf->N != HC_N || kf->K != HC_K || kf->L != HC_L ||
        kf->Q != HC_Q || kf->DQ != HC_DQ || kf->alpha != HC_ALPHA_HINT ||
        kf->dq2a != HC_DQ2A || kf->dqrec != HC_DQREC) {
        fprintf(stderr,
                "FATAL parameter mismatch: kat(mode=%u N=%u K=%u L=%u Q=%u "
                "DQ=%u alpha=%u dq2a=%u dqrec=%u) vs gpu(mode=5 N=%d K=%d "
                "L=%d Q=%d DQ=%d alpha=%d dq2a=%d dqrec=%d)\n",
                kf->mode, kf->N, kf->K, kf->L, kf->Q, kf->DQ, kf->alpha,
                kf->dq2a, kf->dqrec, HC_N, HC_K, HC_L, HC_Q, HC_DQ,
                HC_ALPHA_HINT, HC_DQ2A, HC_DQREC);
        exit(1);
    }
    printf("KAT header OK: mode=%u N=%u K=%u L=%u Q=%u DQ=%u ALPHA_HINT=%u "
           "(DQ-2)/ALPHA=%u DQREC=%u nsec=%u\n",
           kf->mode, kf->N, kf->K, kf->L, kf->Q, kf->DQ, kf->alpha, kf->dq2a,
           kf->dqrec, kf->nsec);

    kf->sec = (section *)calloc(kf->nsec, sizeof(section));
    for (uint32_t s = 0; s < kf->nsec; s++) {
        section *S = &kf->sec[s];
        rd(f, S->name, 24);
        S->name[23] = 0;
        rd(f, &S->nitems, 4);
        rd(f, &S->win, 4);
        rd(f, &S->wout, 4);
        size_t nin = (size_t)S->nitems * S->win;
        size_t nout = (size_t)S->nitems * S->wout;
        S->in = (int32_t *)malloc(nin * 4 + 4);
        S->out = (int32_t *)malloc(nout * 4 + 4);
        if (!S->in || !S->out) {
            fprintf(stderr, "OOM loading section %s\n", S->name);
            exit(1);
        }
        rd(f, S->in, nin * 4);
        rd(f, S->out, nout * 4);
    }
    fclose(f);
}

/* ------------------------------------------------------------------ */
/* byte-for-byte comparison                                           */
/* ------------------------------------------------------------------ */
static void compare(const char *what, const int32_t *ref, const int32_t *got,
                    size_t nwords, const int32_t *in, uint32_t win)
{
    if (memcmp(ref, got, nwords * 4) == 0) {
        printf("  %-14s PASS  %zu words / %zu bytes identical\n", what, nwords,
               nwords * 4);
        return;
    }
    size_t bad = 0, first = (size_t)-1;
    for (size_t i = 0; i < nwords; i++)
        if (ref[i] != got[i]) {
            if (first == (size_t)-1)
                first = i;
            bad++;
        }
    printf("  %-14s FAIL  %zu/%zu words differ; first at word %zu: ref=%d "
           "gpu=%d",
           what, bad, nwords, first, ref[first], got[first]);
    if (in && win)
        printf("  input[0]=%d", in[first * win]);
    printf("\n");
    g_fail = 1;
}

/* ------------------------------------------------------------------ */
/* check mode                                                         */
/* ------------------------------------------------------------------ */
typedef void (*unary_k)(int32_t *, const int32_t *, uint64_t);

static void run_unary(const section *S, unary_k k)
{
    size_t nin = (size_t)S->nitems * S->win;
    size_t nout = (size_t)S->nitems * S->wout;
    int32_t *din, *dout;
    CK(cudaMalloc(&din, nin * 4));
    CK(cudaMalloc(&dout, nout * 4));
    CK(cudaMemcpy(din, S->in, nin * 4, cudaMemcpyHostToDevice));
    k<<<4096, 256>>>(dout, din, S->nitems);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int32_t *host = (int32_t *)malloc(nout * 4);
    CK(cudaMemcpy(host, dout, nout * 4, cudaMemcpyDeviceToHost));
    compare(S->name, S->out, host, nout, S->in, S->win);
    free(host);
    CK(cudaFree(din));
    CK(cudaFree(dout));
}

static void run_chain(const section *S, int which)
{
    size_t nin = (size_t)S->nitems * S->win;
    size_t nout = (size_t)S->nitems * S->wout;
    if (S->nitems == 0) {
        printf("  %-14s FAIL (empty section)\n", S->name);
        g_fail = 1;
        return;
    }
    int32_t *din, *dout;
    CK(cudaMalloc(&din, nin * 4));
    CK(cudaMalloc(&dout, nout * 4));
    CK(cudaMemcpy(din, S->in, nin * 4, cudaMemcpyHostToDevice));
    if (which == 0)
        hc_k_chain_signer<<<S->nitems, 256>>>(dout, din);
    else if (which == 1)
        hc_k_chain_hint<<<S->nitems, 256>>>(dout, din);
    else
        hc_k_chain_verify<<<S->nitems, 256>>>(dout, din);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    int32_t *host = (int32_t *)malloc(nout * 4);
    CK(cudaMemcpy(host, dout, nout * 4, cudaMemcpyDeviceToHost));
    compare(S->name, S->out, host, nout, NULL, 0);
    free(host);
    CK(cudaFree(din));
    CK(cudaFree(dout));
}

static void mode_check(const char *path)
{
    katfile kf;
    kat_load(path, &kf);
    printf("\n[check] replaying %u sections on the GPU\n", kf.nsec);
    for (uint32_t s = 0; s < kf.nsec; s++) {
        section *S = &kf.sec[s];
        if (!strcmp(S->name, "freeze2q"))
            run_unary(S, hc_k_freeze2q);
        else if (!strcmp(S->name, "reduce2q"))
            run_unary(S, hc_k_reduce2q);
        else if (!strcmp(S->name, "dechint"))
            run_unary(S, hc_k_dechint);
        else if (!strcmp(S->name, "cadd"))
            run_unary(S, hc_k_cadd);
        else if (!strcmp(S->name, "csub"))
            run_unary(S, hc_k_csub);
        else if (!strcmp(S->name, "mulalpha"))
            run_unary(S, hc_k_mulalpha);
        else if (!strcmp(S->name, "div2"))
            run_unary(S, hc_k_div2);
        else if (!strcmp(S->name, "fromcrt0"))
            run_unary(S, hc_k_fromcrt0);
        else if (!strcmp(S->name, "lsb"))
            run_unary(S, hc_k_lsb);
        else if (!strcmp(S->name, "fromcrt"))
            run_unary(S, hc_k_fromcrt);
        else if (!strcmp(S->name, "chain_signer"))
            run_chain(S, 0);
        else if (!strcmp(S->name, "chain_hint"))
            run_chain(S, 1);
        else if (!strcmp(S->name, "chain_verify"))
            run_chain(S, 2);
        else {
            printf("  %-14s UNKNOWN SECTION -- not checked\n", S->name);
            g_fail = 1;
        }
    }
}

/* ------------------------------------------------------------------ */
/* exhaustive sweep over the whole int32 domain                       */
/* ------------------------------------------------------------------ */
#ifdef HC_HAVE_REF
typedef void (*sweep_k)(int32_t *, int64_t, uint64_t);
typedef void (*ref_fn)(int32_t *, const int32_t *, size_t);

#define SWEEP_CHUNK (1ull << 24) /* 16 Mi values = 64 MiB per buffer */

static void sweep_one(const char *name, sweep_k gk, ref_fn rf, int32_t *dout,
                      int32_t *hg, int32_t *hr, int32_t *hidx)
{
    uint64_t bad = 0;
    int64_t firstbad = 0;
    int32_t fr = 0, fg = 0;
    for (uint64_t off = 0; off < (1ull << 32); off += SWEEP_CHUNK) {
        int64_t base = (int64_t)INT32_MIN + (int64_t)off;
        gk<<<4096, 256>>>(dout, base, SWEEP_CHUNK);
        for (uint64_t i = 0; i < SWEEP_CHUNK; i++)
            hidx[i] = (int32_t)(base + (int64_t)i);
        rf(hr, hidx, SWEEP_CHUNK);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hg, dout, SWEEP_CHUNK * 4, cudaMemcpyDeviceToHost));
        if (memcmp(hr, hg, SWEEP_CHUNK * 4) != 0)
            for (uint64_t i = 0; i < SWEEP_CHUNK; i++)
                if (hr[i] != hg[i]) {
                    if (!bad) {
                        firstbad = base + (int64_t)i;
                        fr = hr[i];
                        fg = hg[i];
                    }
                    bad++;
                }
    }
    if (bad == 0)
        printf("  %-14s PASS  all 4294967296 int32 inputs identical\n", name);
    else {
        printf("  %-14s FAIL  %llu/4294967296 differ; first at input %lld: "
               "ref=%d gpu=%d\n",
               name, (unsigned long long)bad, (long long)firstbad, fr, fg);
        g_fail = 1;
    }
}

static void mode_sweep(void)
{
    int32_t mode, n, k, l, q, dq, alpha, dq2a, dqrec;
    hcref_params(&mode, &n, &k, &l, &q, &dq, &alpha, &dq2a, &dqrec);
    printf("\n[sweep] linked reference: mode=%d N=%d K=%d L=%d Q=%d DQ=%d "
           "ALPHA_HINT=%d (DQ-2)/ALPHA=%d DQREC=%d\n",
           mode, n, k, l, q, dq, alpha, dq2a, dqrec);
    if (mode != 5 || dq2a != HC_DQ2A || alpha != HC_ALPHA_HINT) {
        fprintf(stderr, "FATAL reference/GPU parameter mismatch\n");
        exit(1);
    }
    printf("[sweep] EXHAUSTIVE: every int32 input, GPU vs AVX2 reference, "
           "memcmp in 2^24-value chunks.\n");

    int32_t *dout;
    CK(cudaMalloc(&dout, SWEEP_CHUNK * 4));
    int32_t *hg = (int32_t *)malloc(SWEEP_CHUNK * 4);
    int32_t *hr = (int32_t *)malloc(SWEEP_CHUNK * 4);
    int32_t *hidx = (int32_t *)malloc(SWEEP_CHUNK * 4);
    if (!hg || !hr || !hidx) {
        fprintf(stderr, "OOM\n");
        exit(2);
    }

    sweep_one("freeze2q", hc_s_freeze2q, hcref_freeze2q, dout, hg, hr, hidx);
    sweep_one("reduce2q", hc_s_reduce2q, hcref_reduce2q, dout, hg, hr, hidx);
    sweep_one("dechint", hc_s_dechint, hcref_dechint, dout, hg, hr, hidx);
    sweep_one("cadd", hc_s_cadd, hcref_cadd, dout, hg, hr, hidx);
    sweep_one("csub", hc_s_csub, hcref_csub, dout, hg, hr, hidx);
    sweep_one("mulalpha", hc_s_mulalpha, hcref_mulalpha, dout, hg, hr, hidx);
    sweep_one("div2", hc_s_div2, hcref_div2, dout, hg, hr, hidx);
    sweep_one("fromcrt0", hc_s_fromcrt0, hcref_fromcrt0, dout, hg, hr, hidx);
    sweep_one("lsb", hc_s_lsb, hcref_lsb, dout, hg, hr, hidx);

    /* Also sweep the AVX2 vector decompose_hint against the SCALAR
     * decompose_hint from decompose.c, over the whole domain.  They are two
     * different pieces of source; only the AVX2 one runs in the collector, so a
     * disagreement would mean the scalar "clean" build and the AVX2 build
     * produce different signatures.  Reported, not assumed. */
    {
        uint64_t bad = 0;
        int64_t firstbad = 0;
        int32_t fa = 0, fs = 0;
        int32_t *hs = (int32_t *)malloc(SWEEP_CHUNK * 4);
        for (uint64_t off = 0; off < (1ull << 32); off += SWEEP_CHUNK) {
            int64_t base = (int64_t)INT32_MIN + (int64_t)off;
            for (uint64_t i = 0; i < SWEEP_CHUNK; i++)
                hidx[i] = (int32_t)(base + (int64_t)i);
            hcref_dechint(hr, hidx, SWEEP_CHUNK);
            hcref_dechint_scalar(hs, hidx, SWEEP_CHUNK);
            if (memcmp(hr, hs, SWEEP_CHUNK * 4) != 0)
                for (uint64_t i = 0; i < SWEEP_CHUNK; i++)
                    if (hr[i] != hs[i]) {
                        if (!bad) {
                            firstbad = base + (int64_t)i;
                            fa = hr[i];
                            fs = hs[i];
                        }
                        bad++;
                    }
        }
        printf("  %-14s %s  avx2 highbits_hint vs scalar decompose_hint over "
               "all 2^32 inputs: %llu differ",
               "xchk-dechint", bad ? "NOTE" : "PASS", (unsigned long long)bad);
        if (bad)
            printf("; first at %lld avx2=%d scalar=%d", (long long)firstbad, fa,
                   fs);
        printf("\n");
        free(hs);
    }

    /* fromcrt is binary.  Its source is w = u + (Q & -((u^v)&1)), so it factors
     * through (u, v mod 2); sweep u over the whole int32 domain for both
     * parities of v, with pseudo-random high bits in v so that the "only bit 0
     * of v matters" property is exercised rather than assumed.  The KAT
     * section "fromcrt" additionally checks unrestricted (u,v) pairs. */
    {
        int32_t *din;
        CK(cudaMalloc(&din, SWEEP_CHUNK * 8));
        int32_t *hin = (int32_t *)malloc(SWEEP_CHUNK * 8);
        int32_t *hv = (int32_t *)malloc(SWEEP_CHUNK * 4);
        for (int par = 0; par < 2; par++) {
            uint64_t bad = 0;
            int64_t firstbad = 0;
            int32_t fr = 0, fg = 0;
            for (uint64_t off = 0; off < (1ull << 32); off += SWEEP_CHUNK) {
                int64_t base = (int64_t)INT32_MIN + (int64_t)off;
                for (uint64_t i = 0; i < SWEEP_CHUNK; i++) {
                    int32_t u = (int32_t)(base + (int64_t)i);
                    int32_t v =
                        (int32_t)((0x5bd1e995u * (uint32_t)(off + i)) &
                                  0xfffffffeu) |
                        par;
                    hidx[i] = u;
                    hv[i] = v;
                    hin[2 * i] = u;
                    hin[2 * i + 1] = v;
                }
                CK(cudaMemcpy(din, hin, SWEEP_CHUNK * 8,
                              cudaMemcpyHostToDevice));
                hc_k_fromcrt<<<4096, 256>>>(dout, din, SWEEP_CHUNK);
                hcref_fromcrt(hr, hidx, hv, SWEEP_CHUNK);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(hg, dout, SWEEP_CHUNK * 4,
                              cudaMemcpyDeviceToHost));
                if (memcmp(hr, hg, SWEEP_CHUNK * 4) != 0)
                    for (uint64_t i = 0; i < SWEEP_CHUNK; i++)
                        if (hr[i] != hg[i]) {
                            if (!bad) {
                                firstbad = base + (int64_t)i;
                                fr = hr[i];
                                fg = hg[i];
                            }
                            bad++;
                        }
            }
            if (bad == 0)
                printf("  %-14s PASS  all 4294967296 u, v parity %d, "
                       "identical\n",
                       "fromcrt", par);
            else {
                printf("  %-14s FAIL  parity %d: %llu differ; first u=%lld "
                       "ref=%d gpu=%d\n",
                       "fromcrt", par, (unsigned long long)bad,
                       (long long)firstbad, fr, fg);
                g_fail = 1;
            }
        }
        free(hin);
        free(hv);
        CK(cudaFree(din));
    }

    free(hg);
    free(hr);
    free(hidx);
    CK(cudaFree(dout));
}
#endif /* HC_HAVE_REF */

/* ------------------------------------------------------------------ */
/* throughput                                                         */
/* ------------------------------------------------------------------ */
static void mode_bench(uint64_t nsig)
{
    const int KN = HC_K * HC_N;
    struct {
        const char *name;
        int win, wout, which;
    } chains[3] = {{"chain_signer", KN + HC_N, 2 * KN, 0},
                   {"chain_hint", 3 * KN, 3 * KN, 1},
                   {"chain_verify", 2 * KN + HC_N, 4 * KN, 2}};
    printf("\n[bench] %llu items per launch, 256 threads/block, one block per "
           "item\n",
           (unsigned long long)nsig);
    for (int ci = 0; ci < 3; ci++) {
        size_t nin = nsig * chains[ci].win, nout = nsig * chains[ci].wout;
        int32_t *din, *dout;
        CK(cudaMalloc(&din, nin * 4));
        CK(cudaMalloc(&dout, nout * 4));
        CK(cudaMemset(din, 0x5a, nin * 4));
        cudaEvent_t t0, t1;
        CK(cudaEventCreate(&t0));
        CK(cudaEventCreate(&t1));
#define LAUNCH()                                                              \
    do {                                                                      \
        if (chains[ci].which == 0)                                            \
            hc_k_chain_signer<<<nsig, 256>>>(dout, din);                       \
        else if (chains[ci].which == 1)                                       \
            hc_k_chain_hint<<<nsig, 256>>>(dout, din);                         \
        else                                                                  \
            hc_k_chain_verify<<<nsig, 256>>>(dout, din);                       \
    } while (0)
        for (int rep = 0; rep < 3; rep++)
            LAUNCH();
        CK(cudaDeviceSynchronize());
        const int REP = 50;
        CK(cudaEventRecord(t0));
        for (int rep = 0; rep < REP; rep++)
            LAUNCH();
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
#undef LAUNCH
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        double per = ms / 1e3 / REP;
        printf("  %-14s %9.1f us/launch  %9.2f M items/s  %8.2f G coeff/s\n",
               chains[ci].name, per * 1e6, nsig / per / 1e6,
               (double)nsig * KN / per / 1e9);
        CK(cudaFree(din));
        CK(cudaFree(dout));
        CK(cudaEventDestroy(t0));
        CK(cudaEventDestroy(t1));
    }
}

int main(int argc, char **argv)
{
    int dev = 0;
    cudaDeviceProp prop;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s (sm_%d%d, %d SMs, %.1f GiB)\n", prop.name, prop.major,
           prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / 1073741824.0);
    printf("GPU code compiled with (DQ-2)/ALPHA_HINT = %d, ALPHA_HINT = %d\n",
           HC_DQ2A, HC_ALPHA_HINT);

    if (argc >= 3 && !strcmp(argv[1], "check")) {
        mode_check(argv[2]);
    } else if (argc >= 2 && !strcmp(argv[1], "sweep")) {
#ifdef HC_HAVE_REF
        mode_sweep();
#else
        fprintf(stderr, "built without HC_HAVE_REF; sweep unavailable\n");
        return 1;
#endif
    } else if (argc >= 2 && !strcmp(argv[1], "bench")) {
        mode_bench(argc >= 3 ? strtoull(argv[2], NULL, 10) : 65536);
    } else if (argc >= 3 && !strcmp(argv[1], "all")) {
        mode_check(argv[2]);
#ifdef HC_HAVE_REF
        mode_sweep();
#endif
        mode_bench(65536);
    } else {
        fprintf(stderr,
                "usage: %s check <file.kat> | sweep | bench [n] | all "
                "<file.kat>\n",
                argv[0]);
        return 1;
    }

    printf("\n=== VERDICT: %s ===\n",
           g_fail ? "FAIL" : "PASS (byte-identical)");
    return g_fail ? 1 : 0;
}
