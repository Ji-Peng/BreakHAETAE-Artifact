/* hintchain_hostcheck.c -- run the SAME source that the GPU runs
 * (hpa_hintchain.cuh, compiled here as ordinary C because __CUDACC__ is not
 * defined) against the AVX2 reference, on the CPU.
 *
 * This exists for two reasons:
 *  1. It catches logic errors before any GPU time is spent.
 *  2. If a GPU is unavailable, it is the honest fallback, and it must be
 *     reported as CPU-side emulation of the device source -- NOT as GPU
 *     validation.  It executes the identical per-coefficient expressions,
 * but it does not execute them on a GPU.
 *
 *   hintchain_hostcheck kat  <file.kat>   replay the KAT sections
 *   hintchain_hostcheck sweep             exhaustive over all 2^32 int32
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hpa_hintchain.cuh"
#include "hintchain_ref.h"

static int g_fail = 0;

static void rd(FILE *f, void *p, size_t n)
{
    if (fread(p, 1, n, f) != n) {
        fprintf(stderr, "short read\n");
        exit(1);
    }
}

static void say(const char *what, size_t bad, size_t n, size_t first,
                int32_t r, int32_t g)
{
    if (!bad) {
        printf("  %-14s PASS  %zu words / %zu bytes identical\n", what, n,
               n * 4);
        return;
    }
    printf("  %-14s FAIL  %zu/%zu differ; first at %zu ref=%d host=%d\n",
           what, bad, n, first, r, g);
    g_fail = 1;
}

static void cmp(const char *what, const int32_t *ref, const int32_t *got,
                size_t n)
{
    if (memcmp(ref, got, n * 4) == 0) {
        say(what, 0, n, 0, 0, 0);
        return;
    }
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < n; i++)
        if (ref[i] != got[i]) {
            if (!bad)
                first = i;
            bad++;
        }
    say(what, bad, n, first, ref[first], got[first]);
}

#define KN (HC_K * HC_N)

static void do_kat(const char *path)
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
    uint32_t hdr[11];
    rd(f, hdr, sizeof(hdr));
    if (hdr[1] != 5 || (int)hdr[7] != HC_ALPHA_HINT ||
        (int)hdr[8] != HC_DQ2A) {
#ifdef HC_MUT_SKIP_HDR_GUARD
        /* mutation_hintchain.sh only: prove the DATA also catches it, not
         * just this guard. */
        fprintf(stderr,
                "NOTE parameter mismatch (mode=%u alpha=%u dq2a=%u) -- "
                "guard bypassed for mutation testing\n",
                hdr[1], hdr[7], hdr[8]);
#else
        fprintf(stderr,
                "FATAL parameter mismatch (mode=%u alpha=%u dq2a=%u)\n",
                hdr[1], hdr[7], hdr[8]);
        exit(1);
#endif
    }
    printf(
        "KAT: mode=%u N=%u K=%u L=%u Q=%u DQ=%u ALPHA=%u (DQ-2)/ALPHA=%u "
        "DQREC=%u nsec=%u\n",
        hdr[1], hdr[2], hdr[3], hdr[4], hdr[5], hdr[6], hdr[7], hdr[8],
        hdr[9], hdr[10]);

    for (uint32_t s = 0; s < hdr[10]; s++) {
        char name[24];
        uint32_t nitems, win, wout;
        rd(f, name, 24);
        name[23] = 0;
        rd(f, &nitems, 4);
        rd(f, &win, 4);
        rd(f, &wout, 4);
        size_t nin = (size_t)nitems * win, nout = (size_t)nitems * wout;
        int32_t *in = malloc(nin * 4 + 4), *out = malloc(nout * 4 + 4);
        int32_t *got = malloc(nout * 4 + 4);
        rd(f, in, nin * 4);
        rd(f, out, nout * 4);

        if (!strcmp(name, "freeze2q"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_freeze2q(in[i]);
        else if (!strcmp(name, "reduce2q"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_reduce2q(in[i]);
        else if (!strcmp(name, "dechint"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_decompose_hint(in[i]);
        else if (!strcmp(name, "cadd"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_caddDQ2ALPHA(in[i]);
        else if (!strcmp(name, "csub"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_csubDQ2ALPHA(in[i]);
        else if (!strcmp(name, "mulalpha"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_mul_alpha(in[i]);
        else if (!strcmp(name, "div2"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_div2(in[i]);
        else if (!strcmp(name, "fromcrt0"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_fromcrt0(in[i]);
        else if (!strcmp(name, "lsb"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_lsb(in[i]);
        else if (!strcmp(name, "fromcrt"))
            for (size_t i = 0; i < nitems; i++)
                got[i] = hc_fromcrt(in[2 * i], in[2 * i + 1]);
        else if (!strcmp(name, "chain_signer")) {
            for (size_t b = 0; b < nitems; b++) {
                const int32_t *ay = in + b * (KN + HC_N);
                const int32_t *z1 = ay + KN;
                int32_t *of = got + b * (2 * KN), *oh = of + KN;
                for (int i = 0; i < KN; i++) {
                    int ch = i / HC_N, j = i % HC_N;
                    int32_t w =
                        ch ? hc_fromcrt0(ay[i]) : hc_fromcrt(ay[i], z1[j]);
                    w = hc_freeze2q(w);
                    of[i] = w;
                    oh[i] = hc_decompose_hint(w);
                }
            }
        } else if (!strcmp(name, "chain_hint")) {
            for (size_t b = 0; b < nitems; b++) {
                const int32_t *ay = in + b * (3 * KN);
                const int32_t *z2 = ay + KN, *hb = ay + 2 * KN;
                int32_t *of = got + b * (3 * KN), *oh = of + KN,
                        *ohh = of + 2 * KN;
                for (int i = 0; i < KN; i++) {
                    int32_t t = hc_freeze2q(hc_sub32(ay[i], z2[i]));
                    of[i] = t;
                    t = hc_decompose_hint(t);
                    oh[i] = t;
                    ohh[i] = hc_caddDQ2ALPHA(hc_sub32(hb[i], t));
                }
            }
        } else if (!strcmp(name, "chain_verify")) {
            for (size_t b = 0; b < nitems; b++) {
                const int32_t *rp = in + b * (2 * KN + HC_N);
                const int32_t *wp = rp + KN, *h = rp + KN + HC_N;
                int32_t *o0 = got + b * (4 * KN), *o1 = o0 + KN,
                        *o2 = o0 + 2 * KN, *o3 = o0 + 3 * KN;
                for (int i = 0; i < KN; i++) {
                    int ch = i / HC_N, j = i % HC_N;
                    int32_t raw =
                        ch ? hc_fromcrt0(rp[i]) : hc_fromcrt(rp[i], wp[j]);
                    raw = hc_freeze2q(raw);
                    o0[i] = raw;
                    int32_t w0 = hc_decompose_hint(raw);
                    o1[i] = w0;
                    int32_t w1 = hc_csubDQ2ALPHA(hc_add32(w0, h[i]));
                    o2[i] = w1;
                    int32_t z2 = hc_sub32(hc_mul_alpha(w1), raw);
                    if (!ch)
                        z2 = hc_add32(z2, wp[j]);
                    o3[i] = hc_div2(hc_reduce2q(z2));
                }
            }
        } else {
            printf("  %-14s UNKNOWN SECTION\n", name);
            g_fail = 1;
            free(in);
            free(out);
            free(got);
            continue;
        }
        cmp(name, out, got, nout);
        free(in);
        free(out);
        free(got);
    }
    fclose(f);
}

typedef void (*ref_fn)(int32_t *, const int32_t *, size_t);
typedef int32_t (*host_fn)(int32_t);

#define CHUNK (1u << 24)

static void sweep_one(const char *name, host_fn hf, ref_fn rf,
                      int32_t *idx, int32_t *ref, int32_t *got)
{
    uint64_t bad = 0;
    int64_t firstbad = 0;
    int32_t fr = 0, fg = 0;
    for (uint64_t off = 0; off < (1ull << 32); off += CHUNK) {
        int64_t base = (int64_t)INT32_MIN + (int64_t)off;
        for (uint32_t i = 0; i < CHUNK; i++) {
            idx[i] = (int32_t)(base + (int64_t)i);
            got[i] = hf(idx[i]);
        }
        rf(ref, idx, CHUNK);
        if (memcmp(ref, got, (size_t)CHUNK * 4))
            for (uint32_t i = 0; i < CHUNK; i++)
                if (ref[i] != got[i]) {
                    if (!bad) {
                        firstbad = base + (int64_t)i;
                        fr = ref[i];
                        fg = got[i];
                    }
                    bad++;
                }
    }
    if (!bad)
        printf("  %-14s PASS  all 4294967296 int32 inputs identical\n",
               name);
    else {
        printf(
            "  %-14s FAIL  %llu differ; first input %lld ref=%d host=%d\n",
            name, (unsigned long long)bad, (long long)firstbad, fr, fg);
        g_fail = 1;
    }
}

static void do_sweep(void)
{
    int32_t mode, n, k, l, q, dq, alpha, dq2a, dqrec;
    hcref_params(&mode, &n, &k, &l, &q, &dq, &alpha, &dq2a, &dqrec);
    printf(
        "reference: mode=%d N=%d K=%d L=%d Q=%d DQ=%d ALPHA=%d "
        "(DQ-2)/ALPHA=%d DQREC=%d\n",
        mode, n, k, l, q, dq, alpha, dq2a, dqrec);
    if (mode != 5 || dq2a != HC_DQ2A) {
        fprintf(stderr, "FATAL parameter mismatch\n");
        exit(1);
    }
    int32_t *idx, *ref, *got;
    if (posix_memalign((void **)&idx, 64, (size_t)CHUNK * 4) ||
        posix_memalign((void **)&ref, 64, (size_t)CHUNK * 4) ||
        posix_memalign((void **)&got, 64, (size_t)CHUNK * 4)) {
        fprintf(stderr, "OOM\n");
        exit(2);
    }
    sweep_one("freeze2q", hc_freeze2q, hcref_freeze2q, idx, ref, got);
    sweep_one("reduce2q", hc_reduce2q, hcref_reduce2q, idx, ref, got);
    sweep_one("dechint", hc_decompose_hint, hcref_dechint, idx, ref, got);
    sweep_one("cadd", hc_caddDQ2ALPHA, hcref_cadd, idx, ref, got);
    sweep_one("csub", hc_csubDQ2ALPHA, hcref_csub, idx, ref, got);
    sweep_one("mulalpha", hc_mul_alpha, hcref_mulalpha, idx, ref, got);
    sweep_one("div2", hc_div2, hcref_div2, idx, ref, got);
    sweep_one("fromcrt0", hc_fromcrt0, hcref_fromcrt0, idx, ref, got);
    sweep_one("lsb", hc_lsb, hcref_lsb, idx, ref, got);

    /* avx2 vector highbits_hint vs scalar decompose_hint, whole domain */
    {
        int32_t *sc;
        if (posix_memalign((void **)&sc, 64, (size_t)CHUNK * 4))
            exit(2);
        uint64_t bad = 0;
        for (uint64_t off = 0; off < (1ull << 32); off += CHUNK) {
            int64_t base = (int64_t)INT32_MIN + (int64_t)off;
            for (uint32_t i = 0; i < CHUNK; i++)
                idx[i] = (int32_t)(base + (int64_t)i);
            hcref_dechint(ref, idx, CHUNK);
            hcref_dechint_scalar(sc, idx, CHUNK);
            if (memcmp(ref, sc, (size_t)CHUNK * 4))
                for (uint32_t i = 0; i < CHUNK; i++)
                    if (ref[i] != sc[i])
                        bad++;
        }
        printf(
            "  %-14s %s  avx2 vs scalar decompose_hint, all 2^32: %llu "
            "differ\n",
            "xchk-dechint", bad ? "NOTE" : "PASS",
            (unsigned long long)bad);
        free(sc);
    }

    /* fromcrt: whole u domain for both parities of v */
    {
        int32_t *hv;
        if (posix_memalign((void **)&hv, 64, (size_t)CHUNK * 4))
            exit(2);
        for (int par = 0; par < 2; par++) {
            uint64_t bad = 0;
            for (uint64_t off = 0; off < (1ull << 32); off += CHUNK) {
                int64_t base = (int64_t)INT32_MIN + (int64_t)off;
                for (uint32_t i = 0; i < CHUNK; i++) {
                    idx[i] = (int32_t)(base + (int64_t)i);
                    hv[i] = (int32_t)((0x5bd1e995u * (uint32_t)(off + i)) &
                                      0xfffffffeu) |
                            par;
                    got[i] = hc_fromcrt(idx[i], hv[i]);
                }
                hcref_fromcrt(ref, idx, hv, CHUNK);
                if (memcmp(ref, got, (size_t)CHUNK * 4))
                    for (uint32_t i = 0; i < CHUNK; i++)
                        if (ref[i] != got[i])
                            bad++;
            }
            if (!bad)
                printf("  %-14s PASS  all 4294967296 u, v parity %d\n",
                       "fromcrt", par);
            else {
                printf("  %-14s FAIL  parity %d: %llu differ\n", "fromcrt",
                       par, (unsigned long long)bad);
                g_fail = 1;
            }
        }
        free(hv);
    }
    free(idx);
    free(ref);
    free(got);
}

int main(int argc, char **argv)
{
    printf(
        "hintchain host emulation (NOT a GPU run): ALPHA_HINT=%d "
        "(DQ-2)/ALPHA=%d\n",
        HC_ALPHA_HINT, HC_DQ2A);
    if (argc >= 3 && !strcmp(argv[1], "kat"))
        do_kat(argv[2]);
    else if (argc >= 2 && !strcmp(argv[1], "sweep"))
        do_sweep();
    else if (argc >= 3 && !strcmp(argv[1], "all")) {
        do_kat(argv[2]);
        do_sweep();
    } else {
        fprintf(stderr,
                "usage: %s kat <file.kat> | sweep | all <file.kat>\n",
                argv[0]);
        return 1;
    }
    printf("\n=== HOST VERDICT: %s ===\n",
           g_fail ? "FAIL" : "PASS (byte-identical)");
    return g_fail ? 1 : 0;
}
