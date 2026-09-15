/**
 * hpa_gpu_accumulator -- analysis/accumulator.py's arithmetic, on a GPU.
 *
 *     hpa_gpu_accumulator --out part.npz --pkhash <hex> --group <g> \
 *                         --worker <w> --slot <s> --off-lo <o> [--in FILE]
 *
 * Reads the collector's 12292-byte records from a file or stdin and writes the
 * same npz analysis/accumulator.py writes. This is the STANDALONE path: it
 * exists so the GPU statistics can be compared against numpy's on a record
 * stream produced by the CPU collector, and so a GPU can be put behind a CPU
 * signer. The path that matters for throughput is the in-process one
 * (hpa_gpu_collector's `acc` mode), where records are never copied anywhere:
 * they are accumulated out of the same VRAM buffer the signer wrote them to.
 *
 * The argument names, the band cross-check, the band-overrun refusal and the
 * checkpoint cadence are deliberately identical to the Python accumulator's,
 * so the two are drop-in replacements for one another.
 */
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include "hpa_gpu_acc.cuh"

#include "hpa_acc_out.h"

static volatile sig_atomic_t g_stop = 0;

/* Repeated SIGTERM/SIGINT/SIGHUP are IDEMPOTENT: they all mean "stop cleanly",
 * however many arrive. Counting them and treating the second as "give up now"
 * loses whatever has not been checkpointed, and a second signal is the common
 * case rather than an edge case: a process supervisor that terminates a group
 * delivers one signal per member, so the second lands milliseconds after the
 * first. The explicit give-up path is SIGQUIT, which is never sent by a
 * routine shutdown. */
static void on_stop(int)
{
    g_stop = 1;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: hpa_gpu_accumulator --out FILE.npz --pkhash HEX\n"
            "         --group G --worker W --slot S --off-lo O\n"
            "         [--label NAME] [--in FILE] [--blk N] [--ckpt N]\n");
}

/* Two things this program has to get right that no statistics comparison can
 * see, so they are dumped for a Python cross-check instead:
 *
 *   psi. If it were computed on the device, or with a different expression,
 *   every transform would be off in the last bits for a reason that has
 *   nothing to do with cuFFT -- and the agreement test would still pass, just
 *   less well. It has to be BIT-identical to numpy's np.exp(1j*pi*k/N), and
 *   that is checkable.
 *
 *   the band allocation. It is duplicated from analysis/alloc.py, and a
 *   drifted copy would hand out overlapping bands -- a systematic bias, not
 *   noise, because signing is deterministic. Nothing downstream can detect it
 *   once the bands are written, so it is dumped here to be diffed against the
 *   Python authority.
 */
static int dump_psi(void)
{
    for (int k = 0; k < ACC_N; k++) {
        double th = M_PI * (double)k / (double)ACC_N;
        printf("%d %a %a\n", k, cos(th), sin(th));
    }
    return 0;
}

static int dump_alloc(void)
{
    char err[256];
    /* Spot values plus every boundary: the first and last legal coordinate,
     * the first illegal one either side, and a negative. The rejections are as
     * much a part of the contract as the offsets -- a copy that accepted a
     * slot index one past the end would reissue a band that has been signed. */
    static const long groups[] = {0, 1, 2, 50, 99, 100, -1};
    static const long workers[] = {0, 1, 7, 42, 99, 100, -1};
    static const long slots[] = {0, 1, 348, 9999, 10000, -1};
    for (size_t g = 0; g < sizeof groups / sizeof groups[0]; g++)
        for (size_t w = 0; w < sizeof workers / sizeof workers[0]; w++)
            for (size_t t = 0; t < sizeof slots / sizeof slots[0]; t++) {
                uint64_t off = 0;
                int rc = hpa_alloc_offset(groups[g], workers[w], slots[t], &off,
                                          err, sizeof err);
                printf("%ld %ld %ld %s %llu\n", groups[g], workers[w], slots[t],
                       rc ? "REJECT" : "OK",
                       (unsigned long long)(rc ? 0 : off));
            }
    printf("SLOT_WIDTH %llu\n", (unsigned long long)HPA_SLOT_WIDTH);
    printf("WORKER_WINDOW %llu\n", (unsigned long long)HPA_WORKER_WINDOW);
    printf("GROUP_STRIDE %llu\n", (unsigned long long)HPA_GROUP_STRIDE);
    return 0;
}

/* Fold the same device-resident batch over and over.
 *
 * This is the only accumulator throughput number that is not confounded:
 * `--in FILE` is limited by the disk and by PCIe, and `acc` mode inside the
 * collector is limited by the signer. Here the records are
 * already in VRAM, exactly as they are when the signer has just written them,
 * and nothing crosses the bus. VRAM is reported from cudaMemGetInfo rather
 * than from a sum of the allocation sizes, so cuFFT's own workspace and the
 * context are included instead of guessed at. */
static int bench(uint32_t blk, int reps)
{
    size_t free0 = 0, total = 0;
    ACC_CU(cudaFree(0)); /* force context creation before the baseline */
    ACC_CU(cudaMemGetInfo(&free0, &total));

    HpaAcc A;
    acc_init(&A, blk);
    int32_t *d_recs = NULL;
    ACC_CU(cudaMalloc(&d_recs, (size_t)blk * ACC_RECI32 * sizeof(int32_t)));
    /* Plausible data: the timing of every kernel here is data-independent
     * (no branches on values), so a fixed pattern measures the same as real
     * records. Correctness is not being tested here; run_acc_kat.sh does that. */
    ACC_CU(cudaMemset(d_recs, 0x5A, (size_t)blk * ACC_RECI32 * sizeof(int32_t)));

    acc_add(&A, d_recs, blk); /* warm up: plan, JIT, first-touch */
    ACC_CU(cudaDeviceSynchronize());

    size_t free1 = 0;
    ACC_CU(cudaMemGetInfo(&free1, &total));

    cudaEvent_t e0, e1;
    ACC_CU(cudaEventCreate(&e0));
    ACC_CU(cudaEventCreate(&e1));
    ACC_CU(cudaEventRecord(e0));
    for (int r = 0; r < reps; r++) acc_add(&A, d_recs, blk);
    ACC_CU(cudaEventRecord(e1));
    ACC_CU(cudaEventSynchronize(e1));
    float ms = 0;
    ACC_CU(cudaEventElapsedTime(&ms, e0, e1));

    double rate = (double)blk * reps / (ms * 1e-3);
    printf("blk=%-7u reps=%-4d  %9.0f rec/s  device memory %6.0f MB "
           "(records %5.0f MB + accumulator %5.0f MB)\n",
           blk, reps, rate, (free0 - free1) / 1048576.0,
           (double)blk * ACC_RECI32 * 4 / 1048576.0,
           ((free0 - free1) - (double)blk * ACC_RECI32 * 4) / 1048576.0);
    fflush(stdout);
    cudaFree(d_recs);
    acc_free(&A);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--dump-psi")) return dump_psi();
    if (argc == 2 && !strcmp(argv[1], "--dump-alloc")) return dump_alloc();
    if (argc >= 2 && !strcmp(argv[1], "--bench")) {
        uint32_t blk = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : 16384;
        int reps = (argc > 3) ? atoi(argv[3]) : 50;
        return bench(blk, reps);
    }

    const char *out = NULL, *in = "-";
    HpaProv P;
    P.label = "worker";
    P.group = -1;
    P.worker = -1;
    P.slot = -1;
    P.off_lo = 0;
    bool have_off = false;
    /* MEASURED (--bench, RTX 4070 SUPER): 1.39 M rec/s at 2048, 1.51 at 4096,
     * 1.52 at 8192/16384/32768, while device memory goes 140 / 260 / 500 /
     * 980 / 1940 MB. Above 4096 the batch buys nothing but VRAM. */
    uint32_t blk = 4096;
    uint64_t ckpt = 250000;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define NEED(x)                                                                \
    do {                                                                       \
        if (!v) {                                                              \
            fprintf(stderr, "%s needs a value\n", a);                          \
            return 2;                                                          \
        }                                                                      \
        i++;                                                                   \
    } while (0)
        if (!strcmp(a, "--out")) { NEED(); out = v; }
        else if (!strcmp(a, "--in")) { NEED(); in = v; }
        else if (!strcmp(a, "--pkhash")) { NEED(); P.pkhash = v; }
        else if (!strcmp(a, "--group")) { NEED(); P.group = strtol(v, NULL, 10); }
        else if (!strcmp(a, "--worker")) { NEED(); P.worker = strtol(v, NULL, 10); }
        else if (!strcmp(a, "--slot")) { NEED(); P.slot = strtol(v, NULL, 10); }
        else if (!strcmp(a, "--label")) { NEED(); P.label = v; }
        else if (!strcmp(a, "--off-lo")) { NEED(); P.off_lo = strtoull(v, NULL, 10); have_off = true; }
        else if (!strcmp(a, "--blk")) { NEED(); blk = (uint32_t)strtoul(v, NULL, 10); }
        else if (!strcmp(a, "--ckpt")) { NEED(); ckpt = strtoull(v, NULL, 10); }
        else { fprintf(stderr, "unknown argument %s\n", a); usage(); return 2; }
#undef NEED
    }
    if (!out || P.pkhash.empty() || P.group < 0 || P.worker < 0 || P.slot < 0 ||
        !have_off) {
        usage();
        return 2;
    }
    if (blk == 0) blk = 4096;

    /* Cross-check the handed-in offset against the canonical allocation. A
     * launcher that miscomputes a band dies here instead of quietly polluting
     * the global sum. */
    uint64_t expect = 0;
    char err[256];
    if (hpa_alloc_offset(P.group, P.worker, P.slot, &expect, err, sizeof err)) {
        fprintf(stderr, "[gacc] FATAL %s\n", err);
        return 2;
    }
    if (expect != P.off_lo) {
        fprintf(stderr,
                "[gacc] FATAL band mismatch: --off-lo %llu but "
                "alloc(%ld,%ld,%ld) = %llu\n",
                (unsigned long long)P.off_lo, P.group, P.worker, P.slot,
                (unsigned long long)expect);
        return 2;
    }

    FILE *fin = (!strcmp(in, "-")) ? stdin : fopen(in, "rb");
    if (!fin) {
        fprintf(stderr, "[gacc] cannot open %s: %s\n", in, strerror(errno));
        return 2;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_stop;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);

    HpaAcc A;
    acc_init(&A, blk);
    int32_t *d_recs = NULL;
    ACC_CU(cudaMalloc(&d_recs, (size_t)blk * ACC_RECI32 * sizeof(int32_t)));
    int32_t *h_recs = NULL;
    ACC_CU(cudaMallocHost(&h_recs, (size_t)blk * ACC_RECI32 * sizeof(int32_t)));

    HpaAccStats S;
    memset(&S, 0, sizeof S);

    /* Publish the band immediately, before any data arrives -- an empty but
     * honest checkpoint is what tells the aggregator this slot exists. */
    if (!hpa_acc_save(out, S, P)) {
        fprintf(stderr, "[gacc] FATAL cannot write %s\n", out);
        return 2;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t last_ckpt = 0;
    size_t carry = 0; /* bytes of a partial record left over from the last read */
    int rc = 0;

    for (;;) {
        size_t want = (size_t)blk * ACC_RECI32 * sizeof(int32_t) - carry;
        size_t got = fread((uint8_t *)h_recs + carry, 1, want, fin);
        size_t have = carry + got;
        uint32_t nrec = (uint32_t)(have / (ACC_RECI32 * sizeof(int32_t)));
        carry = have - (size_t)nrec * ACC_RECI32 * sizeof(int32_t);

        if (nrec) {
            /* A slot owns exactly [off_lo, off_lo + SLOT_WIDTH). The collector
             * signs at most that many messages and exits, so this can only trip
             * if a launcher was edited past the slot width -- in which case the
             * band recorded here would understate what was signed and two slots
             * would silently overlap. Refuse rather than record a lie. */
            if (A.cnt + nrec > HPA_SLOT_WIDTH) {
                fprintf(stderr,
                        "[gacc] FATAL slot overrun: %llu records would exceed "
                        "the slot width %llu. Bands would overlap; stopping.\n",
                        (unsigned long long)(A.cnt + nrec),
                        (unsigned long long)HPA_SLOT_WIDTH);
                rc = 2;
                break;
            }
            ACC_CU(cudaMemcpy(d_recs, h_recs,
                              (size_t)nrec * ACC_RECI32 * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
            acc_add_many(&A, d_recs, nrec);
            if (carry) memmove(h_recs, (uint8_t *)h_recs + have - carry, carry);
        }

        if (A.cnt - last_ckpt >= ckpt) {
            acc_read(&A, &S);
            hpa_acc_save(out, S, P);
            last_ckpt = A.cnt;
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double el = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
            fprintf(stderr, "[gacc] cnt=%llu %.0f/s\n",
                    (unsigned long long)A.cnt, A.cnt / (el > 0 ? el : 1e-9));
        }
        if (got < want) break; /* EOF or short read */
        if (g_stop) break;
    }

    acc_read(&A, &S);
    if (!hpa_acc_save(out, S, P)) {
        fprintf(stderr, "[gacc] FATAL cannot write %s\n", out);
        rc = 2;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double el = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
    fprintf(stderr,
            "[gacc] FINAL cnt=%llu band=[%llu,%llu) in %.1fs (%.0f rec/s) "
            "vram=%.0f MB\n",
            (unsigned long long)A.cnt, (unsigned long long)P.off_lo,
            (unsigned long long)(P.off_lo + A.cnt), el,
            A.cnt / (el > 0 ? el : 1e-9),
            (A.vram + (double)blk * ACC_RECI32 * 4) / 1048576.0);
    if (carry)
        fprintf(stderr, "[gacc] WARNING %zu trailing bytes were not a whole "
                        "record and were dropped\n", carry);

    cudaFreeHost(h_recs);
    cudaFree(d_recs);
    acc_free(&A);
    if (fin != stdin) fclose(fin);
    return rc;
}
