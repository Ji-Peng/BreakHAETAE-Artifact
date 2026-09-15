/*
 * hpa_sig_verify.c -- check GPU-produced HAETAE-260 signatures with the
 *                     REFERENCE implementation's own verifier.
 *
 *     hpa_sig_verify <dump.sigs> <keyfile>
 *
 * WHY THIS EXISTS, AND WHAT IT DOES NOT CLAIM
 * ---------------------------------------------------------------------------
 * Everything else under gpu/ compares the GPU against OUR CPU collector, or
 * against known-answer vectors that are return values of the reference's own C
 * functions. That is a strong claim about agreement and a weak one about
 * validity: two collectors that make the same mistake agree perfectly, and
 * until this file existed `crypto_sign_verify` was called nowhere in the
 * artifact. So the tree could say "the GPU matches our collector" and could
 * not say "the GPU produces valid HAETAE signatures".
 *
 * This closes that gap from the outside. The GPU signs (`hpa_gpu_collector
 * sig`), dumping the four arguments its accepted attempt would hand to
 * pack_sig -- c, LowBits(z1), HighBits(z1), h. This program packs them with
 * the reference's OWN pack_sig and hands the result to the reference's OWN
 * crypto_sign_verify, together with the public key and the 32-byte message the
 * GPU signed. Nothing of ours sits between the signature and the verdict.
 *
 * SCOPE, stated so it is not overstated later. The signature CONTENT is
 * GPU-produced: c, z1's high and low halves and the hint h all come out of the
 * device kernel, from the same accepted attempt that writes the record stream.
 * The entropy-coded CONTAINER is not: the GPU computes only the encoded SIZE
 * (it needs it for the accept/reject decision -- see hpa_rejpack.cuh) and
 * never serialises the bytes, so pack_sig here is upstream's, running on the
 * host. What this establishes is therefore "the signatures that kernel
 * computes verify under the public key", not "that kernel emits signature
 * bytes". Do not write it the second way.
 *
 * The negative controls below are the reason any of the above is evidence. A
 * verifier that accepted everything would print the same PASS lines, so each
 * control damages something specific -- one bit of the container, one
 * coefficient of the GPU's own output, or the message -- and REQUIRES a
 * rejection. Two of them target the content rather than the container: they
 * are the ones that show this check would notice a GPU that computed h or
 * HighBits(z1) wrongly, which is the failure it is here to rule out.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "packing.h"
#include "params.h"
#include "poly.h"
#include "polyvec.h"
#include "sign.h"

/* Same guard, same reason, as hpa_gpu_keyexpand.c: the CUDA path pins the
 * HAETAE-260 geometry as compile-time literals, so a dump from it cannot be
 * checked against any other parameter set's reference tree. Building this
 * against HAETAE2 would compile, run, and reject every signature -- which
 * reads as "the GPU is broken" rather than as "you built the wrong tree". */
#if !defined(HAETAE_MODE) || HAETAE_MODE != 5
#    error "hpa_sig_verify checks HAETAE-260 (HAETAE_MODE 5) dumps; build it against the HAETAE5 reference tree."
#endif

#define DUMP_MAGIC "HPASIG1"
#define SIG_I32 ((1 + L + L + K) * N)

/* The domain of h, which is the postcondition of the signer's last step on it,
 * polyveck_caddDQ2ALPHA: every coefficient lands in [0, DQ2ALPHA-1]. The
 * reference does not export that bound as a macro, so derive it from the two
 * parameters it is a function of rather than writing 504 down a second time.
 *
 * IT HAS TO BE CHECKED HERE, and this is not defensive programming. The
 * reference's encode_h does
 *     tmp = (tmp > (H_CUT + OFFSET_H)) ? tmp - OFFSET_H : tmp;
 *     s = (uint8_t) tmp;  RansEncPutSymbol(&rans, &ptr, &esyms_h[s]);
 * with no upper bound on s, so a coefficient above DQ2ALPHA-1 (or a negative
 * one, which the uint32_t comparison wraps) indexes a 33-entry table out of
 * range. encode_hb_z1 does bound-check its own symbol (`tmp < 0 || M_HB_Z1 <=
 * tmp` returns 0), so only h needs this. Measured, not assumed: a collector
 * built with one deliberately wrong hint coefficient made this program
 * SEGFAULT before the check existed -- a non-zero exit, but the wrong kind,
 * and a diagnosis pointing at this file rather than at the kernel that
 * produced the bad value. An out-of-domain coefficient is a finding about the
 * GPU and is reported as one. */
#define HPA_DQ2ALPHA ((2 * Q - 2) / ALPHA_HINT)

/* The header hpa_gpu_collector writes. Read the geometry back out of it and
 * check it, rather than trusting the length: a dump whose K and L happen to
 * multiply to the same total would otherwise be unpacked into the wrong
 * polynomials and rejected for the wrong reason. */
struct dump_hdr {
    char magic[8];
    uint32_t n, n_coeffs, k, l;
    uint64_t off;
};

static void unpack_dump(poly *c, polyvecl *lb, polyvecl *hb, polyveck *h,
                        const int32_t *p)
{
    size_t o = 0;
    unsigned int i, j;
    for (i = 0; i < N; i++) c->coeffs[i] = p[o++];
    for (i = 0; i < L; i++)
        for (j = 0; j < N; j++) lb->vec[i].coeffs[j] = p[o++];
    for (i = 0; i < L; i++)
        for (j = 0; j < N; j++) hb->vec[i].coeffs[j] = p[o++];
    for (i = 0; i < K; i++)
        for (j = 0; j < N; j++) h->vec[i].coeffs[j] = p[o++];
}

/* The GPU's message: 32 bytes, low 8 a little-endian uint64. This has to match
 * hpa_gpu_collector.cu's sign_one exactly; if it did not, every signature would
 * fail here and the diagnosis would land on the signer. */
static void message_of(uint8_t m[32], uint64_t num)
{
    int i;
    memset(m, 0, 32);
    for (i = 0; i < 8; i++) m[i] = (uint8_t)(num >> (8 * i));
}

/* First coefficient of h outside [0, DQ2ALPHA-1], or -1 if there is none.
 * Reports WHICH one, because "the GPU is wrong somewhere" is not a diagnosis. */
static int h_domain_fault(const polyveck *h, int32_t *value)
{
    unsigned int i, j;
    for (i = 0; i < K; i++)
        for (j = 0; j < N; j++) {
            int32_t v = h->vec[i].coeffs[j];
            if (v < 0 || v >= HPA_DQ2ALPHA) {
                *value = v;
                return (int)(i * N + j);
            }
        }
    return -1;
}

/* Pack and verify one signature. Returns 0 when the reference verifier accepts
 * it. The three ways it can say no are kept apart, because they are three
 * different findings:
 *   *domfault >= 0  a coefficient of h is outside the encoder's domain, so
 *                   pack_sig was never called (it would read out of bounds);
 *   *packrc != 0    the reference's own packer REFUSED what the GPU accepted
 *                   -- a disagreement about the accept/reject decision itself,
 *                   not about the signature;
 *   return != 0     the reference verifier rejected the signature. */
static int pack_and_verify(const poly *c, const polyvecl *lb,
                           const polyvecl *hb, const polyveck *h,
                           uint64_t msgnum, const uint8_t *pk, int *packrc,
                           int *domfault, int32_t *domvalue, uint8_t *sig_out)
{
    uint8_t sig[HAETAE_CRYPTO_BYTES];
    uint8_t msg[32];
    int rc;

    *packrc = 0;
    *domvalue = 0;
    *domfault = h_domain_fault(h, domvalue);
    if (*domfault >= 0) return -1;

    *packrc = pack_sig(sig, c, lb, hb, h);
    if (sig_out) memcpy(sig_out, sig, sizeof sig);
    if (*packrc) return -1;
    message_of(msg, msgnum);
    rc = crypto_sign_verify(sig, HAETAE_CRYPTO_BYTES, msg, 32, pk);
    return rc;
}

int main(int argc, char **argv)
{
    const char *dumpfile, *keyfile;
    FILE *f;
    struct dump_hdr hdr;
    int32_t *body = NULL;
    uint8_t pk[HAETAE_CRYPTO_PUBLICKEYBYTES];
    poly c;
    polyvecl lb, hb;
    polyveck h;
    uint8_t sig0[HAETAE_CRYPTO_BYTES];
    unsigned int i;
    int packrc, domfault, rc, fail = 0, nctl = 0, nctl_bad = 0;
    int32_t domvalue;

    if (argc != 3) {
        fprintf(stderr, "usage: %s <dump.sigs> <keyfile>\n", argv[0]);
        return 2;
    }
    dumpfile = argv[1];
    keyfile = argv[2];

    /* The key file is pk||sk, as both collectors' keygen writes it. Only the
     * public half is read here, and that is the point: the verifier is given
     * exactly what a passive observer would have. */
    f = fopen(keyfile, "rb");
    if (!f) {
        fprintf(stderr, "FATAL cannot read the key file %s\n", keyfile);
        return 2;
    }
    if (fread(pk, 1, sizeof pk, f) != sizeof pk) {
        fprintf(stderr, "FATAL %s is shorter than one public key (%d bytes)\n",
                keyfile, (int)sizeof pk);
        fclose(f);
        return 2;
    }
    fclose(f);

    f = fopen(dumpfile, "rb");
    if (!f) {
        fprintf(stderr, "FATAL cannot read the dump %s\n", dumpfile);
        return 2;
    }
    if (fread(&hdr, sizeof hdr, 1, f) != 1) {
        fprintf(stderr, "FATAL %s is too short to hold a header\n", dumpfile);
        fclose(f);
        return 2;
    }
    if (memcmp(hdr.magic, DUMP_MAGIC, 8) != 0) {
        fprintf(stderr, "FATAL %s is not a signature dump (bad magic)\n",
                dumpfile);
        fclose(f);
        return 2;
    }
    if (hdr.n_coeffs != N || hdr.k != K || hdr.l != L) {
        fprintf(stderr,
                "FATAL %s was written for N=%u K=%u L=%u; this build is "
                "N=%d K=%d L=%d. Different parameter sets.\n",
                dumpfile, hdr.n_coeffs, hdr.k, hdr.l, N, K, L);
        fclose(f);
        return 2;
    }
    if (hdr.n == 0) {
        fprintf(stderr, "FATAL %s holds zero signatures. Nothing to check is "
                        "not the same answer as everything checked out.\n",
                dumpfile);
        fclose(f);
        return 2;
    }
    body = (int32_t *)malloc((size_t)hdr.n * SIG_I32 * sizeof(int32_t));
    if (!body) {
        fprintf(stderr, "FATAL out of memory for %u signatures\n", hdr.n);
        fclose(f);
        return 2;
    }
    if (fread(body, SIG_I32 * sizeof(int32_t), hdr.n, f) != hdr.n) {
        fprintf(stderr, "FATAL %s is truncated: fewer than the %u signatures "
                        "its header claims\n",
                dumpfile, hdr.n);
        fclose(f);
        free(body);
        return 2;
    }
    fclose(f);

    printf("dump      : %s\n", dumpfile);
    printf("signatures: %u, messages %llu .. %llu\n", hdr.n,
           (unsigned long long)hdr.off,
           (unsigned long long)(hdr.off + hdr.n - 1));
    printf("verifier  : the reference implementation's own crypto_sign_verify,"
           "\n            over its own pack_sig, against the public key alone"
           "\n");
    printf("\n--- every GPU signature must VERIFY ---\n");

    for (i = 0; i < hdr.n; i++) {
        unpack_dump(&c, &lb, &hb, &h, body + (size_t)i * SIG_I32);
        rc = pack_and_verify(&c, &lb, &hb, &h, hdr.off + i, pk, &packrc,
                             &domfault, &domvalue, i == 0 ? sig0 : NULL);
        if (domfault >= 0) {
            printf("  FAIL  msg %llu: the GPU emitted h[%d] = %d, outside the "
                   "[0, %d] the hint chain must land in -- this is not a "
                   "signature that could be encoded at all\n",
                   (unsigned long long)(hdr.off + i), domfault, domvalue,
                   HPA_DQ2ALPHA - 1);
            fail = 1;
        } else if (packrc) {
            printf("  FAIL  msg %llu: the reference's pack_sig REFUSED (%d) a "
                   "signature the GPU accepted -- the two disagree about the "
                   "accept/reject decision itself\n",
                   (unsigned long long)(hdr.off + i), packrc);
            fail = 1;
        } else if (rc != 0) {
            printf("  FAIL  msg %llu: crypto_sign_verify rejected it (%d)\n",
                   (unsigned long long)(hdr.off + i), rc);
            fail = 1;
        } else {
            printf("  OK    msg %llu: valid HAETAE-260 signature under the "
                   "public key\n",
                   (unsigned long long)(hdr.off + i));
        }
    }

    /* ------------------------------------------------------------------ */
    /* Negative controls. Without these the block above is unfalsifiable:  */
    /* a verifier that returned 0 unconditionally would print the same     */
    /* lines. Each control must be REJECTED.                               */
    /* ------------------------------------------------------------------ */
    printf("\n--- negative controls: each must be REJECTED ---\n");
    unpack_dump(&c, &lb, &hb, &h, body);

#define CONTROL(what, cond)                                                    \
    do {                                                                       \
        nctl++;                                                                \
        if (cond) {                                                            \
            printf("  OK    rejected: %s\n", what);                            \
        } else {                                                               \
            printf("  FAIL  ACCEPTED: %s -- this verifier cannot tell a good "  \
                   "signature from a damaged one, so every OK above means "    \
                   "nothing\n",                                                \
                   what);                                                      \
            nctl_bad++;                                                        \
            fail = 1;                                                          \
        }                                                                      \
    } while (0)

    /* 1. one flipped bit in the packed challenge (byte 0 of the signature). */
    {
        uint8_t bad[HAETAE_CRYPTO_BYTES];
        uint8_t msg[32];
        memcpy(bad, sig0, sizeof bad);
        bad[0] ^= 1;
        message_of(msg, hdr.off);
        CONTROL("one flipped bit in the packed challenge",
                crypto_sign_verify(bad, HAETAE_CRYPTO_BYTES, msg, 32, pk) != 0);
    }

    /* 2. one flipped bit inside the rANS-encoded HighBits(z1) blob. Its
     *    offset is fixed by pack_sig's layout: SEEDBYTES challenge bits, then
     *    L*N bytes of packed LowBits(z1), then the two size offsets. */
    {
        uint8_t bad[HAETAE_CRYPTO_BYTES];
        uint8_t msg[32];
        const size_t enc_off = (size_t)SEEDBYTES + (size_t)L * N + 2;
        memcpy(bad, sig0, sizeof bad);
        bad[enc_off] ^= 0x40;
        message_of(msg, hdr.off);
        CONTROL("one flipped bit in the encoded HighBits(z1)",
                crypto_sign_verify(bad, HAETAE_CRYPTO_BYTES, msg, 32, pk) != 0);
    }

    /* 3. the right signature, the wrong message. mu is H(pk, m), so this is
     *    the control that shows the check is bound to the message at all. */
    {
        uint8_t msg[32];
        message_of(msg, hdr.off + 1);
        CONTROL("the first signature checked against the second message",
                crypto_sign_verify(sig0, HAETAE_CRYPTO_BYTES, msg, 32, pk) != 0);
    }

    /* 4. one coefficient of the GPU's OWN hint h, damaged before packing.
     *    This is a control on the CONTENT, not on the container: it is the one
     *    that shows this check would notice a device kernel that computed the
     *    hint chain wrongly. A refusal from pack_sig counts as a rejection --
     *    the damaged h leaves the encoder's alphabet -- and is reported as
     *    such rather than silently folded in with a verifier rejection. */
    {
        polyveck bad_h = h;
        int prc, dfa;
        int32_t dva;
        int vrc;
        bad_h.vec[0].coeffs[0] += 1;
        vrc = pack_and_verify(&c, &lb, &hb, &bad_h, hdr.off, pk, &prc, &dfa,
                              &dva, NULL);
        CONTROL(dfa >= 0 ? "h[0][0] + 1 (left the hint domain)"
                : prc ? "h[0][0] + 1 (pack_sig refused the damaged hint)"
                      : "h[0][0] + 1 (the verifier refused the damaged hint)",
                dfa >= 0 || prc != 0 || vrc != 0);
    }

    /* 5. the same, on HighBits(z1): the other half of the response. */
    {
        polyvecl bad_hb = hb;
        int prc, dfa;
        int32_t dva;
        int vrc;
        bad_hb.vec[0].coeffs[0] += 1;
        vrc = pack_and_verify(&c, &lb, &bad_hb, &h, hdr.off, pk, &prc, &dfa,
                              &dva, NULL);
        CONTROL(prc ? "HighBits(z1)[0][0] + 1 (pack_sig refused it)"
                    : "HighBits(z1)[0][0] + 1 (the verifier refused it)",
                dfa >= 0 || prc != 0 || vrc != 0);
    }

    /* 6. a signature of the right length made of nothing. If this were
     *    accepted the whole file would be measuring the weather. */
    {
        uint8_t zero[HAETAE_CRYPTO_BYTES];
        uint8_t msg[32];
        memset(zero, 0, sizeof zero);
        message_of(msg, hdr.off);
        CONTROL("an all-zero byte string of the right length",
                crypto_sign_verify(zero, HAETAE_CRYPTO_BYTES, msg, 32, pk) != 0);
    }
#undef CONTROL

    free(body);
    printf("\n");
    if (fail) {
        printf("GPU SIGNATURE VERIFY: FAIL\n");
        if (nctl_bad)
            printf("  %d of %d negative controls were ACCEPTED. Nothing this "
                   "program printed above is evidence.\n",
                   nctl_bad, nctl);
        return 1;
    }
    printf("GPU SIGNATURE VERIFY: PASS -- %u GPU signature(s) accepted by the "
           "reference verifier,\n"
           "                      %d negative controls all rejected.\n",
           hdr.n, nctl);
    return 0;
}
