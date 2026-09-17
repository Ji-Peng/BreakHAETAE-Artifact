/* fold_floor -- the floor of the equivariance violation count over the WHOLE
 * uniform-width quantiser family, at HAETAE-120 and HAETAE-260.
 *
 * WHAT IT SCANS, AND WHY THAT IS ALL OF IT
 * ========================================
 * The uniform class Q_unif is what the specification fixes, because
 * verification rebuilds the low part as a label times the bin width and the
 * reference implementation does that with a left shift.  A member of the class
 * is one wide arc of width w + s absorbing the s spares, followed by m - 1 arcs
 * of width w, labelled in cyclic order.  The family is generated from the
 * canonical member Q_0 by
 *
 *      rigid rotation      Q_a(g)      := Q_0(g - a mod Mcom),   a in Z_Mcom
 *      cyclic relabelling  Q_{a,j}(g)  := (Q_a(g) + j) mod m,    j in Z_m
 *
 * and the violation count of the criterion Q(-g) == -Q(g) (mod m) is
 *
 *      V(a,j) = # { g : Q_0(g-a) + Q_0(-g-a) + 2j  !=  0  (mod m) }.
 *
 * Substituting h = g - a shows the dependence on a is only through
 * b := 2a mod Mcom.  Mcom = 2q is EVEN, so b runs over the 64513 even residues
 * and a and a + Mcom/2 fall in the same class: 64513 classes, ALL of which this
 * program visits.  That is the difference from the scan the artifact shipped
 * before, which walked a band of w + s = 514 rotations (258 at HAETAE-260) --
 * one bin width plus the two spares -- and reported the same floors.
 *
 * HOW IT IS FAST ENOUGH TO DO THAT
 * ================================
 * The naive double loop is 64513 * 129026 = 8.3e9 residue visits.  Instead,
 * note that h |-> Q_0(h) + Q_0(-h-b) is piecewise constant: it can only change
 * where one of the two terms changes, and each has exactly m breakpoints.  So
 * for a fixed b the function has at most 2m pieces, and one pass over those
 * pieces fills the histogram of (Q_0(h) + Q_0(-h-b)) mod m exactly.  Then
 *
 *      min_j V(b,j) = Mcom - max over EVEN residues r of hist[r],
 *
 * because -2j ranges over the even residues of Z_m (m is even here).  Total
 * work is 64513 * O(m), a few times 1e7 operations, not 8.3e9.  Single
 * threaded, well under a second on a laptop.
 *
 * WHAT THE ANSWER MEANS, AND WHAT IT DOES NOT
 * ===========================================
 * The floor is V = m: 252 at HAETAE-120, 504 at HAETAE-260.  Never zero.  This
 * is the measured half of the counting obstruction -- the proved half says no
 * member of Q_unif can reach zero when Mcom is even, which for HAETAE is a
 * specification identity (s = 2q - 2(q-1) = 2 for every conforming q and
 * alpha_h), not a parameter accident.
 *
 * V counts violations of a symmetry condition on a labelling.  It is NOT a
 * leakage rate and NOT a leakage magnitude, and the step from V to a non-zero
 * pilot mean is not established.  A floor of m says a uniform-width redesign
 * cannot remove the condition's failure; it says nothing about how much any
 * particular labelling leaks.
 *
 * EXIT CODES
 *      0  the floors are what the paper states
 *      1  they are not
 *      2  could not run
 *
 * Run with --selftest to see the FAIL path fire on a deliberately wrong
 * expected floor, and to see the scanner reproduce the DEPLOYED count (756 /
 * 1512) at the deployed class with j = 0, which is a value it must NOT
 * minimise away.
 *
 * Build:   make fold-floor        (or: cc -O2 -o analysis/fold_floor analysis/fold_floor.c)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EX_PASS 0
#define EX_FAIL 1
#define EX_CANNOT_RUN 2

/* q is the HAETAE modulus; the commitment lives modulo 2q. */
enum { QMOD = 64513, MCOM = 2 * QMOD };

typedef struct {
    const char *name;
    int alpha;        /* nominal bin width w */
    int m;            /* number of labels */
    int expect_floor; /* what the paper states */
    int expect_deployed; /* V of the deployed labelling, as a positive control */
} level_t;

/* Q_0: the canonical uniform-class member.  Wide arc [0, w+s) carries label 0,
 * then m-1 arcs of width w carry labels 1..m-1 in cyclic order. */
static inline int q0(int g, int w0, int alpha)
{
    return (g < w0) ? 0 : 1 + (g - w0) / alpha;
}

/* One class: b = 2a mod MCOM.  Returns min over j of V, and (through
 * v_at_j0) V at j = 0 for the same class. */
static int class_min(int b, int w0, int alpha, int m,
                     const int *A, int *Bsorted, int *P, int *hist,
                     int *v_at_j0)
{
    int i, k, n, c, p, nxt, seg, t, best;

    /* Breakpoints of h |-> Q_0(h): the arc starts, ascending, A[0] = 0. */
    /* Breakpoints of h |-> Q_0((MCOM - b - h) mod MCOM): the value changes
     * between h and h+1 exactly when (MCOM - b - h) mod MCOM is an arc start,
     * so the new piece begins at h = (MCOM - b - s + 1) mod MCOM. */
    c = (int)(((long long)MCOM - b + 1) % MCOM);

    /* B[i] = (c - A[i]) mod MCOM.  A is ascending, so the values descend and
     * wrap once; emit them ascending without a sort.  k = #{ i : A[i] <= c }. */
    k = 0;
    while (k < m && A[k] <= c)
        k++;
    n = 0;
    for (i = k - 1; i >= 0; i--)
        Bsorted[n++] = c - A[i];            /* in [0, c] */
    for (i = m - 1; i >= k; i--)
        Bsorted[n++] = c - A[i] + MCOM;     /* in (c, MCOM) */

    /* Merge the two ascending lists. */
    {
        int ia = 0, ib = 0;
        n = 0;
        while (ia < m && ib < m)
            P[n++] = (A[ia] <= Bsorted[ib]) ? A[ia++] : Bsorted[ib++];
        while (ia < m)
            P[n++] = A[ia++];
        while (ib < m)
            P[n++] = Bsorted[ib++];
    }

    memset(hist, 0, (size_t)m * sizeof(int));
    for (i = 0; i < n; i++) {
        p = P[i];
        nxt = (i + 1 < n) ? P[i + 1] : P[0] + MCOM;
        seg = nxt - p;
        if (seg <= 0)
            continue;                        /* duplicate breakpoint */
        {
            int x = (int)(((long long)MCOM - b - p) % MCOM);
            if (x < 0)
                x += MCOM;
            t = q0(p, w0, alpha) + q0(x, w0, alpha);
            t %= m;
        }
        hist[t] += seg;
    }

    /* Sanity: the pieces must tile Z_MCOM. */
    {
        long long tot = 0;
        for (i = 0; i < m; i++)
            tot += hist[i];
        if (tot != MCOM) {
            fprintf(stderr, "internal error: pieces sum to %lld, not %d\n",
                    tot, MCOM);
            exit(EX_CANNOT_RUN);
        }
    }

    *v_at_j0 = MCOM - hist[0];
    best = MCOM;
    for (i = 0; i < m; i += 2) {             /* -2j ranges over the even residues */
        int v = MCOM - hist[i];
        if (v < best)
            best = v;
    }
    return best;
}

static int scan(const level_t *lv, int selftest, int *out_floor, int *out_at)
{
    int w0 = lv->alpha + (MCOM - lv->m * lv->alpha);  /* w + s */
    int m = lv->m;
    int *A = malloc((size_t)m * sizeof(int));
    int *Bs = malloc((size_t)m * sizeof(int));
    int *P = malloc((size_t)2 * m * sizeof(int));
    int *hist = malloc((size_t)m * sizeof(int));
    int i, b, best = MCOM, best_b = -1, nclass = 0;
    int deployed_a, deployed_b, deployed_v = -1, dummy;

    if (!A || !Bs || !P || !hist) {
        fprintf(stderr, "CANNOT RUN: out of memory\n");
        return EX_CANNOT_RUN;
    }
    A[0] = 0;
    for (i = 1; i < m; i++)
        A[i] = w0 + (i - 1) * lv->alpha;

    /* The deployed labelling is Q_0 rotated so that its wide arc starts at
     * -(w+s)/2 - 1, i.e. a = MCOM - w0/2 - 1, with j = 0. */
    deployed_a = MCOM - w0 / 2 - 1;
    deployed_b = (int)((2LL * deployed_a) % MCOM);

    for (b = 0; b < MCOM; b += 2) {
        int v0;
        int v = class_min(b, w0, lv->alpha, m, A, Bs, P, hist, &v0);
        nclass++;
        if (v < best) {
            best = v;
            best_b = b;
        }
        if (b == deployed_b)
            deployed_v = v0;
    }
    (void)class_min(deployed_b, w0, lv->alpha, m, A, Bs, P, hist, &dummy);

    printf("%-12s  w = %4d, m = %4d, s = %d, wide arc %d\n",
           lv->name, lv->alpha, m, MCOM - m * lv->alpha, w0);
    printf("              scanned %d of the %d classes (b = 2a mod %d, even)\n",
           nclass, MCOM / 2, MCOM);
    printf("              minimum V over ALL classes and all m label offsets: "
           "%d  (expected %d)  %s\n",
           best, lv->expect_floor, best == lv->expect_floor ? "ok" : "MISMATCH");
    printf("              attained first at b = %d; V = m = %d, i.e. one "
           "violation per bin\n", best_b, m);
    printf("              positive control, the DEPLOYED class at j = 0: V = %d "
           "(expected %d)  %s\n",
           deployed_v, lv->expect_deployed,
           deployed_v == lv->expect_deployed ? "ok" : "MISMATCH");

    free(A); free(Bs); free(P); free(hist);
    *out_floor = best;
    *out_at = best_b;
    if (best != lv->expect_floor || deployed_v != lv->expect_deployed)
        return EX_FAIL;
    (void)selftest;
    return EX_PASS;
}

int main(int argc, char **argv)
{
    level_t levels[2];
    int selftest = 0, i, rc = EX_PASS, fl, at;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--selftest")) {
            selftest = 1;
        } else {
            fprintf(stderr, "usage: %s [--selftest]\n", argv[0]);
            return EX_CANNOT_RUN;
        }
    }

    levels[0].name = "HAETAE-120"; levels[0].alpha = 512; levels[0].m = 252;
    levels[0].expect_floor = 252;  levels[0].expect_deployed = 756;
    levels[1].name = "HAETAE-260"; levels[1].alpha = 256; levels[1].m = 504;
    levels[1].expect_floor = 504;  levels[1].expect_deployed = 1512;

    printf("uniform-class floor of the equivariance violation count V,\n");
    printf("over EVERY rotation class and EVERY cyclic relabelling.\n");
    printf("V counts violations of a symmetry condition; it is not a leakage "
           "rate or magnitude.\n\n");

    for (i = 0; i < 2; i++) {
        int r = scan(&levels[i], selftest, &fl, &at);
        if (r == EX_CANNOT_RUN)
            return EX_CANNOT_RUN;
        if (r != EX_PASS)
            rc = EX_FAIL;
        printf("\n");
    }

    if (rc == EX_PASS)
        printf("PASS  the floor is V = m at both parameter sets (252 and 504), "
               "never 0,\n      and the deployed class reproduces 756 / 1512 at "
               "j = 0.\n");
    else
        printf("FAIL  see the MISMATCH lines above.\n");

    if (selftest) {
        level_t bad = levels[0];
        int r2;
        bad.expect_floor = 251;          /* the red input: one below the truth */
        printf("\n--- selftest: the same scan with the expected floor set to "
               "251 instead of 252 ---\n");
        r2 = scan(&bad, 0, &fl, &at);
        if (r2 == EX_PASS) {
            printf("SELFTEST FAIL  a wrong expected floor did NOT make the scan "
                   "red.\n");
            return EX_FAIL;
        }
        printf("SELFTEST PASS  the red input is `expect floor 251 at "
               "HAETAE-120`, and it turns the scan red.\n");
    }
    return rc;
}
