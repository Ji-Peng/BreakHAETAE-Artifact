/**
 * hpa_gpu_acc.cuh -- the per-record accumulator of analysis/accumulator.py, on the
 * GPU, consuming records that never leave VRAM.
 *
 * Per record (nch = L+K = 11 channels of N = 256):
 *
 *     chat  = fft(c * psi)
 *     kappa = |chat|^2
 *     W     = fft(concat(z1, z2v) * psi) * conj(chat)
 *     a     = <z1[0], c>                        (the keyless pilot weight)
 *     sigma = +1 if (bdiag & 1) == 0 else -1
 *
 * and the additive statistics S_aW, S_W, S_a2k, S_ak, S_k, S_a, S_a2, S_asig,
 * S_sig. Everything is float64; nothing here is float32.
 *
 * ---------------------------------------------------------------------------
 * WHAT IS EXACT AND WHAT IS ONLY CLOSE -- read this before widening a tolerance
 * ---------------------------------------------------------------------------
 * The rest of this GPU port is byte-exact against the CPU reference and is
 * gated on sha256 of the record stream. This file is the ONE component where
 * that bar cannot be met, and it is worth being precise about which parts are
 * which, so that a future disagreement is diagnosed instead of absorbed.
 *
 * EXACT, bit for bit, by integer arithmetic that merely happens to be stored
 * in doubles:
 *
 *   a = <z1[0], c>.  c is 0/1 and |z1rnd| < B1 ~ 2.2e4, so |a| <= 256*B1 <
 *   2^23 -- an integer, exactly representable, and INDEPENDENT OF SUMMATION
 *   ORDER. numpy's pairwise np.sum and a sequential loop here give the same
 *   bits. (This matters: `a` multiplies everything else, so an order-dependent
 *   `a` would have contaminated every statistic.)
 *
 *   a^2 < 2^46, also exact.  S_a and S_asig are sums of exact integers and stay
 *   under 2^53 for any cnt one part file can reach (|S_a| <= cnt * 2^23, so
 *   cnt up to 2^30 = 1.07e9 per part, and a slot is capped at 1e10 -- see the
 *   note in acc_add()).  S_sig is a sum of +-1, exact.
 *
 * NOT exact, and not expected to be:
 *
 *   chat, W, kappa and everything summed from them. cuFFT and numpy's pocketfft
 *   are different exact-arithmetic-free algorithms for the same DFT; they agree
 *   to a few ulp and disagree in the last bits. It is the same class of
 *   difference two numpy versions already show against each other on the same
 *   input (measured ~2e-14), and it is checked the same way: acc_relerr.py at a
 *   1e-9 RELATIVE tolerance, with the exact keys required to be exact.
 *
 * Deliberate choices that keep the disagreement in the ulp regime rather than
 * letting it grow:
 *
 *   psi is computed on the HOST with cos/sin from the same libm numpy calls,
 *   and uploaded. np.exp(1j*pi*k/N) reduces to (cos(pi*k/N), sin(pi*k/N)) with
 *   exp(0)=1 exactly; the two agree on all 256 entries BIT FOR BIT (checked in
 *   the validation script). Computing psi on the device with CUDA's sin/cos
 *   would have introduced a second, avoidable, discrepancy.
 *
 *   Every accumulation is float64 with an explicit reduction tree, and the
 *   per-element arithmetic uses __dmul_rn/__dadd_rn/__dsub_rn so nvcc cannot
 *   contract a*b+c into an FMA. FMA is *more* accurate, which is exactly the
 *   problem: it makes the GPU differ from numpy for a reason unrelated to any
 *   bug, and this project has already been burned once by a GPU path that was
 *   "better" than the reference. Match, do not improve.
 *
 *   The reduction over records is a fixed two-level tree (SPLIT segments, each
 *   summed sequentially, then summed over segments in index order) rather than
 *   atomicAdd. atomicAdd on doubles is order-nondeterministic, so two runs on
 *   the same input would differ -- small, but it would make every future
 *   regression test fuzzy for no gain.
 */
#ifndef HPA_GPU_ACC_CUH
#define HPA_GPU_ACC_CUH

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cufft.h>

#define ACC_N 256
#define ACC_K 4
#define ACC_L 7
#define ACC_M 6
#define ACC_NCH (ACC_L + ACC_K)  /* 11 response channels */
#define ACC_NCH1 (ACC_NCH + 1)   /* + the challenge, transformed alongside */
#define ACC_RECI32 ((ACC_L + ACC_K + 1) * ACC_N + 1) /* 3073 */

/* Segments of the record batch that are summed independently and then combined
 * in index order. Large enough to fill a modern GPU (SPLIT * ACC_NCH * ACC_N
 * threads = 180k at 64), small enough that the sequential run inside a segment
 * is long. */
#define ACC_SPLIT 64

/* Host-side mirror of the statistics. Complex arrays are interleaved (re, im),
 * which is both what complex128 is in memory and what the npz writer wants. */
struct HpaAccStats {
    double S_aW[ACC_NCH * ACC_N * 2];
    double S_W[ACC_NCH * ACC_N * 2];
    double S_a2k[ACC_N];
    double S_ak[ACC_N];
    double S_k[ACC_N];
    double S_a, S_a2, S_asig, S_sig;
    uint64_t cnt;
};

/* ============================== kernels ================================= */

/* int32 record -> complex128 pre-multiplied by psi.
 *
 * The record's channel layout IS the transform's channel layout: z1 occupies
 * the first L*N words, z2v the next K*N, and c the next N, so channel ch of
 * the batch is simply rec[ch*N .. ch*N+N). Channel ACC_NCH is the challenge;
 * it rides along in the same cuFFT batch instead of a second plan. */
__global__ void acc_k_prep(const int32_t *__restrict__ recs, uint32_t nrec,
                           const double2 *__restrict__ psi,
                           cufftDoubleComplex *__restrict__ buf)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nrec * ACC_NCH1 * ACC_N;
    if (i >= tot) return;
    int k = (int)(i % ACC_N);
    int ch = (int)((i / ACC_N) % ACC_NCH1);
    size_t t = i / (ACC_N * ACC_NCH1);
    double v = (double)recs[t * ACC_RECI32 + (size_t)ch * ACC_N + k];
    buf[i].x = __dmul_rn(v, psi[k].x);
    buf[i].y = __dmul_rn(v, psi[k].y);
}

/* a = <z1[0], c> and sigma = +-1, one thread per record.
 *
 * a is accumulated in int64 and only then converted. It is an exact integer
 * either way (see the header comment), but doing it in integers makes that
 * property structural rather than something to re-derive from bounds every
 * time this file is read. */
__global__ void acc_k_pilot(const int32_t *__restrict__ recs, uint32_t nrec,
                            double *__restrict__ a_out,
                            double *__restrict__ sig_out)
{
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nrec) return;
    const int32_t *r = recs + (size_t)t * ACC_RECI32;
    const int32_t *c = r + (size_t)ACC_NCH * ACC_N;
    int64_t a = 0;
    for (int k = 0; k < ACC_N; k++) a += (int64_t)r[k] * (int64_t)c[k];
    a_out[t] = (double)a;
    sig_out[t] = ((r[ACC_RECI32 - 1] & 1) == 0) ? 1.0 : -1.0;
}

/* Partial sums of a*W and W over one segment of the batch, for one (ch, k).
 *
 * W = zhat * conj(chat) is written out in the same operation order numpy's
 * complex multiply uses:
 *     real = z.re*c.re - z.im*(-c.im) = z.re*c.re + z.im*c.im
 *     imag = z.re*(-c.im) + z.im*c.re = z.im*c.re - z.re*c.im
 * so the two rounded products and the one rounded add land identically. */
__global__ void acc_k_W(const cufftDoubleComplex *__restrict__ buf,
                        const double *__restrict__ a_in, uint32_t nrec,
                        double *__restrict__ p_aW, double *__restrict__ p_W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x; /* ch*N + k */
    int seg = blockIdx.y;
    if (idx >= ACC_NCH * ACC_N) return;

    uint32_t lo = (uint32_t)(((uint64_t)nrec * seg) / ACC_SPLIT);
    uint32_t hi = (uint32_t)(((uint64_t)nrec * (seg + 1)) / ACC_SPLIT);

    int ch = idx / ACC_N, k = idx % ACC_N;
    double aw_r = 0.0, aw_i = 0.0, w_r = 0.0, w_i = 0.0;
    for (uint32_t t = lo; t < hi; t++) {
        const cufftDoubleComplex *base = buf + (size_t)t * ACC_NCH1 * ACC_N;
        cufftDoubleComplex z = base[(size_t)ch * ACC_N + k];
        cufftDoubleComplex cc = base[(size_t)ACC_NCH * ACC_N + k];
        double wr = __dadd_rn(__dmul_rn(z.x, cc.x), __dmul_rn(z.y, cc.y));
        double wi = __dsub_rn(__dmul_rn(z.y, cc.x), __dmul_rn(z.x, cc.y));
        double a = a_in[t];
        aw_r = __dadd_rn(aw_r, __dmul_rn(a, wr));
        aw_i = __dadd_rn(aw_i, __dmul_rn(a, wi));
        w_r = __dadd_rn(w_r, wr);
        w_i = __dadd_rn(w_i, wi);
    }
    size_t o = (size_t)seg * ACC_NCH * ACC_N * 2 + (size_t)idx * 2;
    p_aW[o] = aw_r;
    p_aW[o + 1] = aw_i;
    p_W[o] = w_r;
    p_W[o + 1] = w_i;
}

/* Partial sums of a^2*kappa, a*kappa, kappa over one segment, for one k.
 *
 * kappa = real(chat * conj(chat)) = chat.re^2 + chat.im^2, which is what
 * numpy's complex multiply reduces to exactly (the b*(-b) term is a sign flip,
 * exact, so the two rounded squares and one rounded add match). */
__global__ void acc_k_kappa(const cufftDoubleComplex *__restrict__ buf,
                            const double *__restrict__ a_in, uint32_t nrec,
                            double *__restrict__ p_a2k, double *__restrict__ p_ak,
                            double *__restrict__ p_k)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int seg = blockIdx.y;
    if (k >= ACC_N) return;

    uint32_t lo = (uint32_t)(((uint64_t)nrec * seg) / ACC_SPLIT);
    uint32_t hi = (uint32_t)(((uint64_t)nrec * (seg + 1)) / ACC_SPLIT);

    double s_a2k = 0.0, s_ak = 0.0, s_k = 0.0;
    for (uint32_t t = lo; t < hi; t++) {
        cufftDoubleComplex cc =
            buf[(size_t)t * ACC_NCH1 * ACC_N + (size_t)ACC_NCH * ACC_N + k];
        double kap = __dadd_rn(__dmul_rn(cc.x, cc.x), __dmul_rn(cc.y, cc.y));
        double a = a_in[t];
        s_a2k = __dadd_rn(s_a2k, __dmul_rn(__dmul_rn(a, a), kap));
        s_ak = __dadd_rn(s_ak, __dmul_rn(a, kap));
        s_k = __dadd_rn(s_k, kap);
    }
    size_t o = (size_t)seg * ACC_N + k;
    p_a2k[o] = s_a2k;
    p_ak[o] = s_ak;
    p_k[o] = s_k;
}

/* Partial sums of a, a^2, a*sigma, sigma over one segment. */
__global__ void acc_k_scalar(const double *__restrict__ a_in,
                             const double *__restrict__ sig_in, uint32_t nrec,
                             double *__restrict__ p_s)
{
    int seg = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= ACC_SPLIT) return;
    uint32_t lo = (uint32_t)(((uint64_t)nrec * seg) / ACC_SPLIT);
    uint32_t hi = (uint32_t)(((uint64_t)nrec * (seg + 1)) / ACC_SPLIT);
    double s_a = 0.0, s_a2 = 0.0, s_as = 0.0, s_s = 0.0;
    for (uint32_t t = lo; t < hi; t++) {
        double a = a_in[t], sg = sig_in[t];
        s_a = __dadd_rn(s_a, a);
        s_a2 = __dadd_rn(s_a2, __dmul_rn(a, a));
        s_as = __dadd_rn(s_as, __dmul_rn(a, sg));
        s_s = __dadd_rn(s_s, sg);
    }
    p_s[(size_t)seg * 4 + 0] = s_a;
    p_s[(size_t)seg * 4 + 1] = s_a2;
    p_s[(size_t)seg * 4 + 2] = s_as;
    p_s[(size_t)seg * 4 + 3] = s_s;
}

/* Sum the ACC_SPLIT partials in index order and fold into the running total.
 * One thread per output element; the loop order is fixed, so the result is a
 * deterministic function of the input batch. */
__global__ void acc_k_fold(const double *__restrict__ part, int n,
                           double *__restrict__ total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = 0.0;
    for (int seg = 0; seg < ACC_SPLIT; seg++)
        s = __dadd_rn(s, part[(size_t)seg * n + i]);
    total[i] = __dadd_rn(total[i], s);
}

/* ============================== host side =============================== */

struct HpaAcc {
    uint32_t cap;  /* records per accumulate() call */
    cufftHandle plan;
    cufftDoubleComplex *d_buf;
    double *d_psi;
    double *d_a, *d_sig;
    double *d_p_aW, *d_p_W, *d_p_a2k, *d_p_ak, *d_p_k, *d_p_s;
    double *d_t_aW, *d_t_W, *d_t_a2k, *d_t_ak, *d_t_k, *d_t_s;
    uint64_t cnt;
    size_t vram; /* bytes this accumulator holds, excluding the record buffer */
};

#define ACC_CU(call)                                                           \
    do {                                                                       \
        cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                    __LINE__, cudaGetErrorString(e_));                         \
            exit(2);                                                           \
        }                                                                      \
    } while (0)

#define ACC_FFT(call)                                                          \
    do {                                                                       \
        cufftResult r_ = (call);                                               \
        if (r_ != CUFFT_SUCCESS) {                                             \
            fprintf(stderr, "cuFFT error %s at %s:%d: %d\n", #call, __FILE__,  \
                    __LINE__, (int)r_);                                        \
            exit(2);                                                           \
        }                                                                      \
    } while (0)

static inline void acc_init(HpaAcc *A, uint32_t cap)
{
    memset(A, 0, sizeof *A);
    A->cap = cap;

    size_t nbuf = (size_t)cap * ACC_NCH1 * ACC_N;
    size_t v = 0;
    ACC_CU(cudaMalloc(&A->d_buf, nbuf * sizeof(cufftDoubleComplex)));
    v += nbuf * sizeof(cufftDoubleComplex);

    /* psi EXACTLY as numpy builds it: np.exp(1j*pi*k/N) with a zero real part
     * is (cos(pi*k/N), sin(pi*k/N)) because exp(0) is 1.0 exactly. Computed
     * here with the host's libm -- the same libm numpy calls -- so the 256
     * entries are bit-identical rather than merely equal to a few ulp. Do NOT
     * move this onto the device: CUDA's sin/cos are correctly rounded to
     * within an ulp, which is a different ulp. */
    double h_psi[ACC_N * 2];
    for (int k = 0; k < ACC_N; k++) {
        double th = M_PI * (double)k / (double)ACC_N;
        h_psi[2 * k] = cos(th);
        h_psi[2 * k + 1] = sin(th);
    }
    ACC_CU(cudaMalloc(&A->d_psi, sizeof h_psi));
    ACC_CU(cudaMemcpy(A->d_psi, h_psi, sizeof h_psi, cudaMemcpyHostToDevice));
    v += sizeof h_psi;

    ACC_CU(cudaMalloc(&A->d_a, (size_t)cap * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_sig, (size_t)cap * sizeof(double)));
    v += 2 * (size_t)cap * sizeof(double);

    size_t nW = (size_t)ACC_NCH * ACC_N * 2;
    ACC_CU(cudaMalloc(&A->d_p_aW, ACC_SPLIT * nW * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_p_W, ACC_SPLIT * nW * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_p_a2k, ACC_SPLIT * ACC_N * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_p_ak, ACC_SPLIT * ACC_N * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_p_k, ACC_SPLIT * ACC_N * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_p_s, ACC_SPLIT * 4 * sizeof(double)));
    v += (2 * nW + 3 * ACC_N + 4) * ACC_SPLIT * sizeof(double);

    ACC_CU(cudaMalloc(&A->d_t_aW, nW * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_t_W, nW * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_t_a2k, ACC_N * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_t_ak, ACC_N * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_t_k, ACC_N * sizeof(double)));
    ACC_CU(cudaMalloc(&A->d_t_s, 4 * sizeof(double)));
    ACC_CU(cudaMemset(A->d_t_aW, 0, nW * sizeof(double)));
    ACC_CU(cudaMemset(A->d_t_W, 0, nW * sizeof(double)));
    ACC_CU(cudaMemset(A->d_t_a2k, 0, ACC_N * sizeof(double)));
    ACC_CU(cudaMemset(A->d_t_ak, 0, ACC_N * sizeof(double)));
    ACC_CU(cudaMemset(A->d_t_k, 0, ACC_N * sizeof(double)));
    ACC_CU(cudaMemset(A->d_t_s, 0, 4 * sizeof(double)));
    v += (2 * nW + 3 * ACC_N + 4) * sizeof(double);

    /* One plan for the largest batch. cuFFT lets a plan run a SMALLER batch
     * only by re-planning, so short final batches get their own plan in
     * acc_add(); that happens once per run, not per chunk. */
    int n = ACC_N;
    ACC_FFT(cufftPlanMany(&A->plan, 1, &n, NULL, 1, ACC_N, NULL, 1, ACC_N,
                          CUFFT_Z2Z, (int)(cap * ACC_NCH1)));
    size_t ws = 0;
    if (cufftGetSize(A->plan, &ws) == CUFFT_SUCCESS) v += ws;
    A->vram = v;
}

static inline void acc_free(HpaAcc *A)
{
    cufftDestroy(A->plan);
    cudaFree(A->d_buf);
    cudaFree(A->d_psi);
    cudaFree(A->d_a);
    cudaFree(A->d_sig);
    cudaFree(A->d_p_aW);
    cudaFree(A->d_p_W);
    cudaFree(A->d_p_a2k);
    cudaFree(A->d_p_ak);
    cudaFree(A->d_p_k);
    cudaFree(A->d_p_s);
    cudaFree(A->d_t_aW);
    cudaFree(A->d_t_W);
    cudaFree(A->d_t_a2k);
    cudaFree(A->d_t_ak);
    cudaFree(A->d_t_k);
    cudaFree(A->d_t_s);
}

/* Fold nrec records, already in device memory, into the running totals.
 *
 * `d_recs` is the collector's own output buffer. Nothing is copied to the host
 * here -- that is the entire point: at 12292 bytes per record and 70k
 * signatures/s per GPU, shipping records over PCIe costs 0.87 GB/s per GPU and
 * roughly 45 CPU cores to absorb -- which is more CPU than the GPU replaces. */
static inline void acc_add(HpaAcc *A, const int32_t *d_recs, uint32_t nrec)
{
    if (nrec == 0) return;
    if (nrec > A->cap) {
        fprintf(stderr, "[acc] FATAL batch %u exceeds capacity %u\n", nrec, A->cap);
        exit(2);
    }

    size_t tot = (size_t)nrec * ACC_NCH1 * ACC_N;
    acc_k_prep<<<(unsigned)((tot + 255) / 256), 256>>>(
        d_recs, nrec, (const double2 *)A->d_psi, A->d_buf);
    ACC_CU(cudaGetLastError());

    acc_k_pilot<<<(nrec + 255) / 256, 256>>>(d_recs, nrec, A->d_a, A->d_sig);
    ACC_CU(cudaGetLastError());

    if (nrec == A->cap) {
        ACC_FFT(cufftExecZ2Z(A->plan, A->d_buf, A->d_buf, CUFFT_FORWARD));
    } else {
        cufftHandle p;
        int n = ACC_N;
        ACC_FFT(cufftPlanMany(&p, 1, &n, NULL, 1, ACC_N, NULL, 1, ACC_N,
                              CUFFT_Z2Z, (int)(nrec * ACC_NCH1)));
        ACC_FFT(cufftExecZ2Z(p, A->d_buf, A->d_buf, CUFFT_FORWARD));
        ACC_CU(cudaDeviceSynchronize());
        cufftDestroy(p);
    }

    dim3 gW((ACC_NCH * ACC_N + 127) / 128, ACC_SPLIT);
    acc_k_W<<<gW, 128>>>(A->d_buf, A->d_a, nrec, A->d_p_aW, A->d_p_W);
    ACC_CU(cudaGetLastError());

    dim3 gk((ACC_N + 127) / 128, ACC_SPLIT);
    acc_k_kappa<<<gk, 128>>>(A->d_buf, A->d_a, nrec, A->d_p_a2k, A->d_p_ak,
                             A->d_p_k);
    ACC_CU(cudaGetLastError());

    acc_k_scalar<<<(ACC_SPLIT + 63) / 64, 64>>>(A->d_a, A->d_sig, nrec, A->d_p_s);
    ACC_CU(cudaGetLastError());

    int nW = ACC_NCH * ACC_N * 2;
    acc_k_fold<<<(nW + 255) / 256, 256>>>(A->d_p_aW, nW, A->d_t_aW);
    acc_k_fold<<<(nW + 255) / 256, 256>>>(A->d_p_W, nW, A->d_t_W);
    acc_k_fold<<<(ACC_N + 255) / 256, 256>>>(A->d_p_a2k, ACC_N, A->d_t_a2k);
    acc_k_fold<<<(ACC_N + 255) / 256, 256>>>(A->d_p_ak, ACC_N, A->d_t_ak);
    acc_k_fold<<<(ACC_N + 255) / 256, 256>>>(A->d_p_k, ACC_N, A->d_t_k);
    acc_k_fold<<<1, 32>>>(A->d_p_s, 4, A->d_t_s);
    ACC_CU(cudaGetLastError());

    A->cnt += nrec;
}

/* Fold an arbitrarily large device-resident batch, in capacity-sized pieces.
 *
 * This is what decouples the accumulator's VRAM from the signer's launch
 * chunk. The signer wants a big chunk (fewer launches, longer persistent-thread
 * runs); the accumulator gains nothing above ~4096 records -- MEASURED on an
 * RTX 4070 SUPER, 1.51 M rec/s at blk 4096 and 1.52 at 8192/16384/32768, while
 * the device memory grows linearly (260 MB -> 1940 MB). Coupling the two would
 * have spent 1.7 GB of VRAM the signer's per-thread state wants, for no
 * throughput at all.
 *
 * The piece size is therefore the ONLY thing that determines the summation
 * grouping, so the in-process path and `--blk` on the standalone path produce
 * bit-identical statistics when they agree, whatever the launch chunk is. */
static inline void acc_add_many(HpaAcc *A, const int32_t *d_recs, uint32_t nrec)
{
    uint32_t done = 0;
    while (done < nrec) {
        uint32_t take = (nrec - done < A->cap) ? (nrec - done) : A->cap;
        acc_add(A, d_recs + (size_t)done * ACC_RECI32, take);
        done += take;
    }
}

static inline void acc_read(HpaAcc *A, HpaAccStats *S)
{
    ACC_CU(cudaDeviceSynchronize());
    size_t nW = (size_t)ACC_NCH * ACC_N * 2;
    ACC_CU(cudaMemcpy(S->S_aW, A->d_t_aW, nW * sizeof(double),
                      cudaMemcpyDeviceToHost));
    ACC_CU(cudaMemcpy(S->S_W, A->d_t_W, nW * sizeof(double),
                      cudaMemcpyDeviceToHost));
    ACC_CU(cudaMemcpy(S->S_a2k, A->d_t_a2k, ACC_N * sizeof(double),
                      cudaMemcpyDeviceToHost));
    ACC_CU(cudaMemcpy(S->S_ak, A->d_t_ak, ACC_N * sizeof(double),
                      cudaMemcpyDeviceToHost));
    ACC_CU(cudaMemcpy(S->S_k, A->d_t_k, ACC_N * sizeof(double),
                      cudaMemcpyDeviceToHost));
    double s[4];
    ACC_CU(cudaMemcpy(s, A->d_t_s, 4 * sizeof(double), cudaMemcpyDeviceToHost));
    S->S_a = s[0];
    S->S_a2 = s[1];
    S->S_asig = s[2];
    S->S_sig = s[3];
    S->cnt = A->cnt;
}

#endif /* HPA_GPU_ACC_CUH */
