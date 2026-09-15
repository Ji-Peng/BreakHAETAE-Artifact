/**
 * hpa_acc_out.h -- provenance and checkpoint emission for the GPU
 * accumulator.
 *
 * The statistics are only half of what a checkpoint carries. The other half is
 * the provenance that makes "no signature is ever counted twice" a
 * machine-checked property instead of a claim in a document: the public-key
 * hash, the free-form label, and the half-open message band [off_lo, off_hi)
 * the statistics were summed over. The aggregation and merge steps re-check
 * all of it -- they refuse a file whose pkhash disagrees with the others, and
 * they refuse two files whose bands overlap -- so this header exists to make
 * the GPU path emit exactly what the CPU path (analysis/accumulator.py) emits,
 * key for key and dtype for dtype.
 *
 * Why the band matters more than it looks: signing is deterministic, so the
 * same message signed twice yields the same record. Counting a message twice
 * therefore does not add an independent sample, it duplicates one, which
 * biases the estimate systematically instead of merely making it noisier. A
 * duplicate is invisible in every statistic; only disjointness of the bands,
 * checked mechanically, rules it out.
 *
 * THE BAND ALLOCATION IS MIRRORED FROM analysis/alloc.py
 * -----------------------------------------------------
 * The uint64 message space is carved into nested, non-overlapping windows:
 *
 *     offset(group, worker, slot) = group  * GROUP_STRIDE
 *                                 + worker * WORKER_WINDOW
 *                                 + slot   * SLOT_WIDTH
 *
 * A group is any set of workers kept in its own region of the space and
 * carries no meaning beyond that; a worker is one collection process family
 * within a group; a slot is one run of one pipeline. A collector signs at most
 * SLOT_WIDTH messages and then exits, so a pipeline cannot run past its own
 * slot.
 *
 * analysis/alloc.py is the SINGLE SOURCE OF TRUTH for this map. The copy here
 * exists only so the accumulator can refuse to start when the --off-lo it was
 * handed is not what the coordinates it was told imply. A drifted copy would
 * hand out overlapping bands, so the accumulator's --dump-alloc mode prints
 * this table for a mechanical diff against the Python authority, and
 * run_acc_kat.sh performs that diff. If the two ever disagree, fix this file
 * -- not the Python.
 */
#ifndef HPA_ACC_OUT_H
#define HPA_ACC_OUT_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <string>

#include "hpa_npz.h"

/* Must equal analysis/stats.py's PART_FMT: the loader keys off it. */
#define HPA_FMT "hpa-part-1"

/* Mirrors analysis/alloc.py. */
#define HPA_SLOT_WIDTH 10000000000ULL         /* 1e10 messages per slot   */
#define HPA_WORKER_WINDOW 100000000000000ULL  /* 1e14 = 10000 slots       */
#define HPA_GROUP_STRIDE 10000000000000000ULL /* 1e16 = 100 workers       */
#define HPA_MAX_SLOT (HPA_WORKER_WINDOW / HPA_SLOT_WIDTH)
#define HPA_MAX_WORKER (HPA_GROUP_STRIDE / HPA_WORKER_WINDOW)
/* Group 0 is unusable: an offset of 0 cannot be told apart from "unset". */
#define HPA_MIN_GROUP 1
#define HPA_MAX_GROUP 99

/* Returns 0 and sets *off on success; non-zero (with a message) otherwise.
 * The failure cases are exactly the ones alloc.py raises on, and they must
 * stay failures: a slot index past MAX_SLOT means the worker has exhausted its
 * window, and wrapping it would silently reissue a band that has already been
 * signed. */
static inline int hpa_alloc_offset(long group, long worker, long slot,
                                   uint64_t *off, char *err, size_t errsz)
{
    if (group < HPA_MIN_GROUP || group > HPA_MAX_GROUP) {
        snprintf(err, errsz, "group %ld out of range %d..%d", group,
                 HPA_MIN_GROUP, HPA_MAX_GROUP);
        return 1;
    }
    if (worker < 0 || (uint64_t)worker >= HPA_MAX_WORKER) {
        snprintf(err, errsz, "worker %ld out of range 0..%llu", worker,
                 (unsigned long long)HPA_MAX_WORKER - 1);
        return 1;
    }
    if (slot < 0 || (uint64_t)slot >= HPA_MAX_SLOT) {
        snprintf(err, errsz,
                 "slot %ld out of range 0..%llu: this worker has exhausted its "
                 "window -- do NOT wrap, allocate a new worker id",
                 slot, (unsigned long long)HPA_MAX_SLOT - 1);
        return 1;
    }
    uint64_t o = (uint64_t)group * HPA_GROUP_STRIDE +
                 (uint64_t)worker * HPA_WORKER_WINDOW +
                 (uint64_t)slot * HPA_SLOT_WIDTH;
    if (o > UINT64_MAX - HPA_SLOT_WIDTH) {
        snprintf(err, errsz, "offset %llu would overflow uint64",
                 (unsigned long long)o);
        return 1;
    }
    *off = o;
    return 0;
}

struct HpaProv {
    std::string pkhash;
    std::string label;
    long group;
    long worker;
    long slot;
    uint64_t off_lo;
};

/* Write one checkpoint. The key set, the dtypes and the values are those of
 * analysis/accumulator.py's payload(). */
static inline bool hpa_acc_save(const char *path, const HpaAccStats &S,
                                const HpaProv &P)
{
    HpaNpz z;
    std::vector<size_t> shW;
    shW.push_back(ACC_NCH);
    shW.push_back(ACC_N);
    std::vector<size_t> shN;
    shN.push_back(ACC_N);

    z.add_c16_array("S_aW", S.S_aW, shW);
    z.add_c16_array("S_W", S.S_W, shW);
    z.add_f8_array("S_a2k", S.S_a2k, shN);
    z.add_f8_array("S_ak", S.S_ak, shN);
    z.add_f8_array("S_k", S.S_k, shN);
    z.add_f8("S_a", S.S_a);
    z.add_f8("S_a2", S.S_a2);
    z.add_i8("cnt", (int64_t)S.cnt);
    z.add_f8("S_asig", S.S_asig);
    z.add_f8("S_sig", S.S_sig);
    z.add_i8("N", ACC_N);
    z.add_i8("K", ACC_K);
    z.add_i8("L", ACC_L);
    z.add_i8("M", ACC_M);
    z.add_i8("mode", 5); /* HAETAE-260; the CUDA path implements no other */
    z.add_str("fmt", HPA_FMT);
    z.add_str("pkhash", P.pkhash);
    z.add_str("label", P.label);
    z.add_i8("group", P.group);
    z.add_i8("worker", P.worker);
    z.add_i8("slot", P.slot);
    z.add_u8("off_lo", P.off_lo);
    /* uint64 addition, then stored as '<u8'. Offsets exceed 2^53, so anything
     * that went through a double here would round the band edge -- the trap
     * analysis/accumulator.py calls out by name on the Python side. */
    z.add_u8("off_hi", P.off_lo + S.cnt);
    return z.save(path);
}

#endif /* HPA_ACC_OUT_H */
