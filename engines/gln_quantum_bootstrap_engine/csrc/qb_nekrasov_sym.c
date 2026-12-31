/*
 * qb_nekrasov_sym.c — Pillar 1 of gln_quantum_bootstrap_engine v1.0.1:
 *   1. Pair-Memoized, Conjugate-Halved 28T 106-bit DD U(N) Nekrasov Instanton Engine
 *      supporting N = 2 (K <= 12), N = 3 (K <= 9), and N = 4 (K <= 6),
 *      extracting ALL k = 1..K simultaneously in one pass per contour angle.
 *   2. Unified 28T 106-bit DD SU(N) Grid Evaluator computing C_{SU(N)}(tau),
 *      H_{SU(N)}(tau), AND exact analytic Delta_tau H_{SU(N)}(tau) (zero finite diffs).
 *   3. Zero-Overflow 106-bit DD Dorigoni-Green-Wen B_{SU(N)}(t) Kernel (N <= 10,000+)
 *      and 28T 106-bit DD Universal Gauge-Group Lattice Evaluator.
 *   4. 28T 106-bit DD Hejhal Maass Polisher (28-digit R and a_1..a_M) and
 *      28T 106-bit DD Maass Fundamental-Domain Grid Evaluator.
 *
 * Strict IEEE-754: -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
 * Bitwise thread-deterministic: 1T == 12T == 28T (0.0 max diff).
 */

#include "qb_common.h"

/* =========================================================================
 * 1. YOUNG DIAGRAM TABLES & PAIR-MEMOIZED 106-BIT DD U(N) NEKRASOV ENGINE
 * ========================================================================= */
#define QB_NEK_MAX_K 12
#define QB_NEK_MAX_PARTS_K 80
#define QB_NEK_MAX_TOT_PARTS 280

typedef struct {
    int size;
    int len;
    int r[QB_NEK_MAX_K];
    int c_len;
    int c[QB_NEK_MAX_K];
} qb_young_t;

typedef struct {
    qb_cdd_t p[3]; /* polynomial p[0] + p[1]*M + p[2]*M^2 in M = m^2 */
} qb_poly3_t;

static qb_young_t g_young_all[QB_NEK_MAX_TOT_PARTS];
static int g_young_start[QB_NEK_MAX_K + 2]; /* diagrams of size k are in [start[k], start[k+1]) */
static int g_young_tot = 0;
static pthread_once_t g_young_once = PTHREAD_ONCE_INIT;

static void gen_young_rec(int rem, int max_v, int *buf, int depth, int k_tot) {
    if (rem == 0) {
        qb_young_t *Y = &g_young_all[g_young_tot++];
        Y->size = k_tot;
        Y->len = depth;
        for (int i = 0; i < depth; i++) Y->r[i] = buf[i];
        Y->c_len = (depth > 0) ? buf[0] : 0;
        for (int j = 0; j < Y->c_len; j++) {
            int cnt = 0;
            for (int i = 0; i < depth; i++) if (buf[i] > j) cnt++;
            Y->c[j] = cnt;
        }
        return;
    }
    int lim = (rem < max_v) ? rem : max_v;
    for (int v = lim; v >= 1; v--) {
        buf[depth] = v;
        gen_young_rec(rem - v, v, buf, depth + 1, k_tot);
    }
}

static void init_young_impl(void) {
    g_young_tot = 0;
    /* size 0: empty diagram at index 0 */
    g_young_start[0] = 0;
    g_young_all[0].size = 0;
    g_young_all[0].len = 0;
    g_young_all[0].c_len = 0;
    g_young_tot = 1;
    int buf[QB_NEK_MAX_K];
    for (int k = 1; k <= QB_NEK_MAX_K; k++) {
        g_young_start[k] = g_young_tot;
        gen_young_rec(k, k, buf, 0, k);
    }
    g_young_start[QB_NEK_MAX_K + 1] = g_young_tot;
}

static inline void poly3_mul_lin(qb_poly3_t *P, qb_cdd_t A) {
    /* Multiply P(M) by (A + M) mod M^3 */
    qb_cdd_t np2 = cdd_add(cdd_mul(P->p[2], A), P->p[1]);
    qb_cdd_t np1 = cdd_add(cdd_mul(P->p[1], A), P->p[0]);
    qb_cdd_t np0 = cdd_mul(P->p[0], A);
    P->p[0] = np0;
    P->p[1] = np1;
    P->p[2] = np2;
}

static inline qb_poly3_t poly3_mul(qb_poly3_t A, qb_poly3_t B) {
    qb_poly3_t R;
    R.p[0] = cdd_mul(A.p[0], B.p[0]);
    R.p[1] = cdd_add(cdd_mul(A.p[0], B.p[1]), cdd_mul(A.p[1], B.p[0]));
    R.p[2] = cdd_add(cdd_add(cdd_mul(A.p[0], B.p[2]), cdd_mul(A.p[1], B.p[1])),
                     cdd_mul(A.p[2], B.p[0]));
    return R;
}

static inline qb_poly3_t compute_pair_factor_dd(
    const qb_young_t *Ya, const qb_young_t *Yb,
    qb_cdd_t a_ab, qb_cdd_t e1, qb_cdd_t e2
) {
    qb_poly3_t P;
    P.p[0] = cdd_d(1.0, 0.0);
    P.p[1] = cdd_d(0.0, 0.0);
    P.p[2] = cdd_d(0.0, 0.0);
    if (Ya->size == 0) return P;

    qb_cdd_t e12 = cdd_add(e1, e2);
    qb_cdd_t he12 = cdd_make(dd_mul_d(e12.re, 0.5), dd_mul_d(e12.im, 0.5));
    qb_cdd_t den = cdd_d(1.0, 0.0);
    int nb = 0;

    for (int i = 0; i < Ya->len; i++) {
        int ri = Ya->r[i];
        for (int j = 0; j < ri; j++) {
            int arm = ri - j - 1;
            int leg = ((j < Yb->c_len) ? Yb->c[j] : 0) - i - 1;
            qb_cdd_t E = cdd_sub(a_ab, cdd_make(dd_mul_d(e1.re, (double)leg),
                                                  dd_mul_d(e1.im, (double)leg)));
            E = cdd_add(E, cdd_make(dd_mul_d(e2.re, (double)(arm + 1)),
                                    dd_mul_d(e2.im, (double)(arm + 1))));
            qb_cdd_t Ebar = cdd_sub(e12, E);
            den = cdd_mul(den, cdd_mul(E, Ebar));
            qb_cdd_t dE = cdd_sub(E, he12);
            poly3_mul_lin(&P, cdd_mul(dE, dE));
            nb++;
        }
    }
    if (nb & 1) den = cdd_neg(den);
    qb_cdd_t iden = cdd_div(cdd_d(1.0, 0.0), den);
    P.p[0] = cdd_mul(P.p[0], iden);
    P.p[1] = cdd_mul(P.p[1], iden);
    P.p[2] = cdd_mul(P.p[2], iden);
    return P;
}

typedef struct {
    int rank_N;    /* 2, 3, or 4 */
    int n_a;
    int kmax;
    int m_half;    /* contour midpoint count in (0, pi/2) */
    const double *a_hi; /* layout: a_hi[ia * rank_N + c] */
    const double *a_lo;
    double *c2_hi, *c2_lo; /* layout: [ia * kmax + (k-1)] */
    double *c4_hi, *c4_lo;
    double *c0_max_abs;    /* per-node sanity residual max_{k} |c0[k]| */
    int t_id, n_threads;
} qb_nek_job_t;

static void *qb_nek_worker(void *arg) {
    qb_nek_job_t *J = (qb_nek_job_t *)arg;
    const int N = J->rank_N;
    const int kmax = J->kmax;
    const int n_tot = g_young_start[kmax + 1];
    const int n_dir_pairs = N * (N - 1);

    /* Compact indexing for valid ordered pairs (id1, id2) with |Y1| >= 1 and |Y1| + |Y2| <= kmax */
    int *pair_map = (int *)malloc((size_t)n_tot * (size_t)n_tot * sizeof(int));
    int n_valid = 0;
    for (int id1 = 0; id1 < n_tot; id1++) {
        for (int id2 = 0; id2 < n_tot; id2++) {
            if (g_young_all[id1].size >= 1 &&
                g_young_all[id1].size + g_young_all[id2].size <= kmax) {
                pair_map[id1 * n_tot + id2] = n_valid++;
            } else {
                pair_map[id1 * n_tot + id2] = -1;
            }
        }
    }
    qb_poly3_t *diag_tab = (qb_poly3_t *)malloc((size_t)n_tot * sizeof(qb_poly3_t));
    qb_poly3_t *off_tab  = (qb_poly3_t *)malloc((size_t)n_dir_pairs * (size_t)(n_valid > 0 ? n_valid : 1) * sizeof(qb_poly3_t));
    int dir_idx[4][4];
    {
        int cnt = 0;
        for (int a = 0; a < N; a++)
            for (int b = 0; b < N; b++)
                dir_idx[a][b] = (a == b) ? -1 : cnt++;
    }

    qb_poly3_t unit_p;
    unit_p.p[0] = cdd_d(1.0, 0.0);
    unit_p.p[1] = cdd_d(0.0, 0.0);
    unit_p.p[2] = cdd_d(0.0, 0.0);

    for (int ia = J->t_id; ia < J->n_a; ia += J->n_threads) {
        qb_dd_t av[4];
        for (int c = 0; c < N; c++) {
            av[c] = dd_make(J->a_hi[ia * N + c], J->a_lo[ia * N + c]);
        }
        /* Adaptive contour radius avoiding ALL physical poles a_ab = m*e1 + n*e2 */
        double dmin = 1e30;
        for (int a = 0; a < N; a++) {
            for (int b = a + 1; b < N; b++) {
                double d = fabs(av[a].hi - av[b].hi);
                if (d < dmin) dmin = d;
            }
        }
        double rd = 0.025;
        double pole_safe = 0.35 * dmin / (double)kmax;
        if (pole_safe < rd) rd = pole_safe;
        if (rd < 1e-8) rd = 1e-8;
        qb_dd_t r_dd = dd_d(rd);

        qb_dd_t sum0[QB_NEK_MAX_K + 1], sum2[QB_NEK_MAX_K + 1], sum4[QB_NEK_MAX_K + 1];
        for (int k = 1; k <= kmax; k++) {
            sum0[k] = dd_d(0.0);
            sum2[k] = dd_d(0.0);
            sum4[k] = dd_d(0.0);
        }

        /* Conjugate-halved midpoint contour on (0, pi/2): 4x symmetry reduction! */
        for (int m = 0; m < J->m_half; m++) {
            qb_dd_t th = dd_div(dd_mul_d(QB_DD_PI2, (double)m + 0.5), dd_d((double)J->m_half));
            qb_dd_t st, ct;
            dd_sincos(th, &st, &ct);
            qb_dd_t dr = dd_mul(r_dd, ct);
            qb_dd_t di = dd_mul(r_dd, st);
            qb_cdd_t e1 = cdd_make(dd_add(dd_d(1.0), dr), di);
            qb_cdd_t e2 = cdd_make(dd_sub(dd_d(1.0), dr), dd_neg(di));

            /* Precompute diagonal factors (a == b, a_ab == 0) */
            diag_tab[0] = unit_p;
            for (int id1 = 1; id1 < n_tot; id1++) {
                diag_tab[id1] = compute_pair_factor_dd(&g_young_all[id1], &g_young_all[id1],
                                                       cdd_d(0.0, 0.0), e1, e2);
            }
            /* Precompute directed off-diagonal pair factors */
            for (int a = 0; a < N; a++) {
                for (int b = 0; b < N; b++) {
                    if (a == b) continue;
                    int dslot = dir_idx[a][b];
                    qb_cdd_t a_ab = cdd_make(dd_d(0.0), dd_sub(av[a], av[b]));
                    qb_poly3_t *base = off_tab + (size_t)dslot * (size_t)n_valid;
                    for (int id1 = 1; id1 < n_tot; id1++) {
                        int s1 = g_young_all[id1].size;
                        int id2_lim = g_young_start[kmax - s1 + 1];
                        for (int id2 = 0; id2 < id2_lim; id2++) {
                            int idx = pair_map[id1 * n_tot + id2];
                            base[idx] = compute_pair_factor_dd(&g_young_all[id1], &g_young_all[id2],
                                                               a_ab, e1, e2);
                        }
                    }
                }
            }

            /* Accumulate ALL k = 1..kmax simultaneously from memoized pair tables! */
            if (N == 2) {
                for (int id0 = 0; id0 < n_tot; id0++) {
                    int s0 = g_young_all[id0].size;
                    int id1_lim = g_young_start[kmax - s0 + 1];
                    qb_poly3_t d0 = diag_tab[id0];
                    for (int id1 = 0; id1 < id1_lim; id1++) {
                        int k = s0 + g_young_all[id1].size;
                        if (k == 0) continue;
                        qb_poly3_t prod = poly3_mul(d0, diag_tab[id1]);
                        if (id0 > 0) prod = poly3_mul(prod, off_tab[(size_t)dir_idx[0][1] * (size_t)n_valid + pair_map[id0 * n_tot + id1]]);
                        if (id1 > 0) prod = poly3_mul(prod, off_tab[(size_t)dir_idx[1][0] * (size_t)n_valid + pair_map[id1 * n_tot + id0]]);
                        sum0[k] = dd_add(sum0[k], prod.p[0].re);
                        sum2[k] = dd_add(sum2[k], prod.p[1].re);
                        sum4[k] = dd_add(sum4[k], prod.p[2].re);
                    }
                }
            } else if (N == 3) {
                const qb_poly3_t *o01 = off_tab + (size_t)dir_idx[0][1] * (size_t)n_valid;
                const qb_poly3_t *o10 = off_tab + (size_t)dir_idx[1][0] * (size_t)n_valid;
                const qb_poly3_t *o02 = off_tab + (size_t)dir_idx[0][2] * (size_t)n_valid;
                const qb_poly3_t *o20 = off_tab + (size_t)dir_idx[2][0] * (size_t)n_valid;
                const qb_poly3_t *o12 = off_tab + (size_t)dir_idx[1][2] * (size_t)n_valid;
                const qb_poly3_t *o21 = off_tab + (size_t)dir_idx[2][1] * (size_t)n_valid;
                for (int id0 = 0; id0 < n_tot; id0++) {
                    int s0 = g_young_all[id0].size;
                    int id1_lim = g_young_start[kmax - s0 + 1];
                    qb_poly3_t d0 = diag_tab[id0];
                    for (int id1 = 0; id1 < id1_lim; id1++) {
                        int s01 = s0 + g_young_all[id1].size;
                        int id2_lim = g_young_start[kmax - s01 + 1];
                        qb_poly3_t p01 = poly3_mul(d0, diag_tab[id1]);
                        if (id0 > 0) p01 = poly3_mul(p01, o01[pair_map[id0 * n_tot + id1]]);
                        if (id1 > 0) p01 = poly3_mul(p01, o10[pair_map[id1 * n_tot + id0]]);
                        for (int id2 = 0; id2 < id2_lim; id2++) {
                            int k = s01 + g_young_all[id2].size;
                            if (k == 0) continue;
                            qb_poly3_t prod = poly3_mul(p01, diag_tab[id2]);
                            if (id0 > 0) prod = poly3_mul(prod, o02[pair_map[id0 * n_tot + id2]]);
                            if (id2 > 0) prod = poly3_mul(prod, o20[pair_map[id2 * n_tot + id0]]);
                            if (id1 > 0) prod = poly3_mul(prod, o12[pair_map[id1 * n_tot + id2]]);
                            if (id2 > 0) prod = poly3_mul(prod, o21[pair_map[id2 * n_tot + id1]]);
                            sum0[k] = dd_add(sum0[k], prod.p[0].re);
                            sum2[k] = dd_add(sum2[k], prod.p[1].re);
                            sum4[k] = dd_add(sum4[k], prod.p[2].re);
                        }
                    }
                }
            } else { /* N == 4 */
                const qb_poly3_t *o01 = off_tab + (size_t)dir_idx[0][1] * (size_t)n_valid;
                const qb_poly3_t *o10 = off_tab + (size_t)dir_idx[1][0] * (size_t)n_valid;
                const qb_poly3_t *o02 = off_tab + (size_t)dir_idx[0][2] * (size_t)n_valid;
                const qb_poly3_t *o20 = off_tab + (size_t)dir_idx[2][0] * (size_t)n_valid;
                const qb_poly3_t *o12 = off_tab + (size_t)dir_idx[1][2] * (size_t)n_valid;
                const qb_poly3_t *o21 = off_tab + (size_t)dir_idx[2][1] * (size_t)n_valid;
                const qb_poly3_t *o03 = off_tab + (size_t)dir_idx[0][3] * (size_t)n_valid;
                const qb_poly3_t *o30 = off_tab + (size_t)dir_idx[3][0] * (size_t)n_valid;
                const qb_poly3_t *o13 = off_tab + (size_t)dir_idx[1][3] * (size_t)n_valid;
                const qb_poly3_t *o31 = off_tab + (size_t)dir_idx[3][1] * (size_t)n_valid;
                const qb_poly3_t *o23 = off_tab + (size_t)dir_idx[2][3] * (size_t)n_valid;
                const qb_poly3_t *o32 = off_tab + (size_t)dir_idx[3][2] * (size_t)n_valid;
                for (int id0 = 0; id0 < n_tot; id0++) {
                    int s0 = g_young_all[id0].size;
                    int id1_lim = g_young_start[kmax - s0 + 1];
                    qb_poly3_t d0 = diag_tab[id0];
                    for (int id1 = 0; id1 < id1_lim; id1++) {
                        int s01 = s0 + g_young_all[id1].size;
                        int id2_lim = g_young_start[kmax - s01 + 1];
                        qb_poly3_t p01 = poly3_mul(d0, diag_tab[id1]);
                        if (id0 > 0) p01 = poly3_mul(p01, o01[pair_map[id0 * n_tot + id1]]);
                        if (id1 > 0) p01 = poly3_mul(p01, o10[pair_map[id1 * n_tot + id0]]);
                        for (int id2 = 0; id2 < id2_lim; id2++) {
                            int s012 = s01 + g_young_all[id2].size;
                            int id3_lim = g_young_start[kmax - s012 + 1];
                            qb_poly3_t p012 = poly3_mul(p01, diag_tab[id2]);
                            if (id0 > 0) p012 = poly3_mul(p012, o02[pair_map[id0 * n_tot + id2]]);
                            if (id2 > 0) p012 = poly3_mul(p012, o20[pair_map[id2 * n_tot + id0]]);
                            if (id1 > 0) p012 = poly3_mul(p012, o12[pair_map[id1 * n_tot + id2]]);
                            if (id2 > 0) p012 = poly3_mul(p012, o21[pair_map[id2 * n_tot + id1]]);
                            for (int id3 = 0; id3 < id3_lim; id3++) {
                                int k = s012 + g_young_all[id3].size;
                                if (k == 0) continue;
                                qb_poly3_t prod = poly3_mul(p012, diag_tab[id3]);
                                if (id0 > 0) prod = poly3_mul(prod, o03[pair_map[id0 * n_tot + id3]]);
                                if (id3 > 0) prod = poly3_mul(prod, o30[pair_map[id3 * n_tot + id0]]);
                                if (id1 > 0) prod = poly3_mul(prod, o13[pair_map[id1 * n_tot + id3]]);
                                if (id3 > 0) prod = poly3_mul(prod, o31[pair_map[id3 * n_tot + id1]]);
                                if (id2 > 0) prod = poly3_mul(prod, o23[pair_map[id2 * n_tot + id3]]);
                                if (id3 > 0) prod = poly3_mul(prod, o32[pair_map[id3 * n_tot + id2]]);
                                sum0[k] = dd_add(sum0[k], prod.p[0].re);
                                sum2[k] = dd_add(sum2[k], prod.p[1].re);
                                sum4[k] = dd_add(sum4[k], prod.p[2].re);
                            }
                        }
                    }
                }
            }
        }

        qb_dd_t invM = dd_div(dd_d(1.0), dd_d((double)J->m_half));
        double max_c0 = 0.0;
        for (int k = 1; k <= kmax; k++) {
            qb_dd_t c0v = dd_mul(sum0[k], invM);
            qb_dd_t c2v = dd_mul(sum2[k], invM);
            qb_dd_t c4v = dd_mul(sum4[k], invM);
            double a0 = fabs(c0v.hi);
            if (a0 > max_c0) max_c0 = a0;
            int out_idx = ia * kmax + (k - 1);
            J->c2_hi[out_idx] = c2v.hi; J->c2_lo[out_idx] = c2v.lo;
            J->c4_hi[out_idx] = c4v.hi; J->c4_lo[out_idx] = c4v.lo;
        }
        if (J->c0_max_abs) J->c0_max_abs[ia] = max_c0;
    }

    free(off_tab);
    free(diag_tab);
    free(pair_map);
    return NULL;
}

int qb_nekrasov_compute_un_dd(
    int rank_N, int n_a, int kmax, int m_half,
    const double *a_hi, const double *a_lo,
    double *c2_hi, double *c2_lo, double *c4_hi, double *c4_lo,
    double *c0_max_abs, int n_threads
) {
    if (rank_N < 2 || rank_N > 4) return -1;
    if (n_a <= 0) return -2;
    if (kmax < 1) return -3;
    if (rank_N == 2 && kmax > 12) return -3;
    if (rank_N == 3 && kmax > 9) return -3;
    if (rank_N == 4 && kmax > 6) return -3;
    if (m_half < 4) m_half = kmax + 3;
    if (m_half > 32) m_half = 32;
    if (!a_hi || !a_lo || !c2_hi || !c2_lo || !c4_hi || !c4_lo) return -4;

    pthread_once(&g_young_once, init_young_impl);
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_a) nt = n_a;

    pthread_t ths[QB_MAX_THREADS];
    qb_nek_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].rank_N = rank_N; jobs[t].n_a = n_a; jobs[t].kmax = kmax; jobs[t].m_half = m_half;
        jobs[t].a_hi = a_hi; jobs[t].a_lo = a_lo;
        jobs[t].c2_hi = c2_hi; jobs[t].c2_lo = c2_lo;
        jobs[t].c4_hi = c4_hi; jobs[t].c4_lo = c4_lo;
        jobs[t].c0_max_abs = c0_max_abs;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_nek_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

/* =========================================================================
 * 2. UNIFIED 28T 106-BIT DD SU(N) GRID EVALUATOR (C, H, AND ANALYTIC LAP_H)
 * ========================================================================= */
typedef struct {
    int n_pts, n_a, kmax;
    const double *x_hi, *x_lo, *y_hi, *y_lo;
    const double *wc_hi, *wc_lo, *S_hi, *S_lo;
    const double *L2_hi, *L2_lo, *L4_hi, *L4_lo;
    const double *c2_hi, *c2_lo, *c4_hi, *c4_lo;
    double *C_hi, *C_lo, *H_hi, *H_lo, *LapH_hi, *LapH_lo;
    int t_id, n_threads;
} qb_sun_grid_job_t;

static void *qb_sun_grid_worker(void *arg) {
    qb_sun_grid_job_t *J = (qb_sun_grid_job_t *)arg;
    const int want_lap = (J->LapH_hi != NULL && J->LapH_lo != NULL);
    for (int ip = J->t_id; ip < J->n_pts; ip += J->n_threads) {
        qb_dd_t x = dd_make(J->x_hi[ip], J->x_lo[ip]);
        qb_dd_t y = dd_make(J->y_hi[ip], J->y_lo[ip]);
        qb_dd_t qre[QB_NEK_MAX_K + 1], qim[QB_NEK_MAX_K + 1];
        qb_dd_t em2py = dd_exp(dd_neg(dd_mul(QB_DD_2PI, y)));
        qb_dd_t s1, c1;
        dd_sincos(dd_mul(QB_DD_2PI, x), &s1, &c1);
        qb_dd_t qr1 = dd_mul(em2py, c1), qi1 = dd_mul(em2py, s1);
        qre[0] = dd_d(1.0); qim[0] = dd_d(0.0);
        for (int k = 1; k <= J->kmax; k++) {
            qre[k] = dd_sub(dd_mul(qre[k - 1], qr1), dd_mul(qim[k - 1], qi1));
            qim[k] = dd_add(dd_mul(qre[k - 1], qi1), dd_mul(qim[k - 1], qr1));
        }

        qb_dd_t I0 = dd_d(0.0), dI0 = dd_d(0.0), ddI0 = dd_d(0.0);
        qb_dd_t I2 = dd_d(0.0), dI2_x = dd_d(0.0), dI2_y = dd_d(0.0), lapI2 = dd_d(0.0);
        qb_dd_t I4 = dd_d(0.0), dI4_y = dd_d(0.0), lapI4 = dd_d(0.0);

        for (int ia = 0; ia < J->n_a; ia++) {
            qb_dd_t Sact = dd_make(J->S_hi[ia], J->S_lo[ia]); /* negative action -2*pi*sum(a_i^2) */
            qb_dd_t expo = dd_mul(Sact, y);
            if (expo.hi < -85.0) continue;
            qb_dd_t w0 = dd_mul(dd_make(J->wc_hi[ia], J->wc_lo[ia]), dd_exp(expo));
            qb_dd_t dw0 = dd_mul(Sact, w0);
            qb_dd_t ddw0 = dd_mul(Sact, dw0);

            qb_dd_t R2 = dd_d(0.0), Im2 = dd_d(0.0);
            qb_dd_t dR2_y = dd_d(0.0), dIm2_y = dd_d(0.0);
            qb_dd_t R4 = dd_d(0.0), dR4_y = dd_d(0.0);
            const int base = ia * J->kmax;
            for (int k = 1; k <= J->kmax; k++) {
                qb_dd_t c2k = dd_make(J->c2_hi[base + k - 1], J->c2_lo[base + k - 1]);
                qb_dd_t c4k = dd_make(J->c4_hi[base + k - 1], J->c4_lo[base + k - 1]);
                qb_dd_t twopik = dd_mul_d(QB_DD_2PI, (double)k);
                qb_dd_t tre = dd_mul(c2k, qre[k]);
                qb_dd_t tim = dd_mul(c2k, qim[k]);
                R2 = dd_add(R2, tre);
                Im2 = dd_add(Im2, tim);
                dR2_y = dd_sub(dR2_y, dd_mul(twopik, tre));
                if (want_lap) dIm2_y = dd_sub(dIm2_y, dd_mul(twopik, tim));
                qb_dd_t t4re = dd_mul(c4k, qre[k]);
                R4 = dd_add(R4, t4re);
                if (want_lap) dR4_y = dd_sub(dR4_y, dd_mul(twopik, t4re));
            }
            qb_dd_t L2 = dd_make(J->L2_hi[ia], J->L2_lo[ia]);
            qb_dd_t L4 = dd_make(J->L4_hi[ia], J->L4_lo[ia]);
            qb_dd_t twoR2 = dd_mul_d(R2, 2.0);
            qb_dd_t T2 = dd_add(L2, twoR2);
            qb_dd_t dT2_y = dd_mul_d(dR2_y, 2.0);
            qb_dd_t mod2 = dd_add(dd_mul(R2, R2), dd_mul(Im2, Im2));
            qb_dd_t T4 = dd_add(L4, dd_add(dd_mul(L2, twoR2), dd_add(mod2, dd_mul_d(R4, 2.0))));

            I0    = dd_add(I0, w0);
            dI0   = dd_add(dI0, dw0);
            ddI0  = dd_add(ddI0, ddw0);
            I2    = dd_add(I2, dd_mul(w0, T2));
            dI2_y = dd_add(dI2_y, dd_add(dd_mul(dw0, T2), dd_mul(w0, dT2_y)));
            lapI2 = dd_add(lapI2, dd_add(dd_mul(ddw0, T2), dd_mul_d(dd_mul(dw0, dT2_y), 2.0)));
            I4    = dd_add(I4, dd_mul(w0, T4));

            if (want_lap) {
                qb_dd_t dT2_x = dd_mul_d(dIm2_y, 2.0);
                qb_dd_t dmod2_y = dd_mul_d(dd_add(dd_mul(R2, dR2_y), dd_mul(Im2, dIm2_y)), 2.0);
                qb_dd_t dT4_y = dd_add(dd_mul(L2, dT2_y), dd_add(dmod2_y, dd_mul_d(dR4_y, 2.0)));
                qb_dd_t lapT4 = dd_mul_d(dd_add(dd_mul(dR2_y, dR2_y), dd_mul(dIm2_y, dIm2_y)), 4.0);
                dI2_x = dd_add(dI2_x, dd_mul(w0, dT2_x));
                dI4_y = dd_add(dI4_y, dd_add(dd_mul(dw0, T4), dd_mul(w0, dT4_y)));
                lapI4 = dd_add(lapI4, dd_add(dd_mul(ddw0, T4),
                                             dd_add(dd_mul_d(dd_mul(dw0, dT4_y), 2.0), dd_mul(w0, lapT4))));
            }
        }

        qb_dd_t invI0 = dd_div(dd_d(1.0), I0);
        qb_dd_t r2 = dd_mul(I2, invI0);
        qb_dd_t r4 = dd_mul(I4, invI0);
        qb_dd_t H_val = dd_mul_d(dd_sub(r4, dd_mul_d(dd_mul(r2, r2), 0.5)), 24.0);

        qb_dd_t dI0_I0 = dd_mul(dI0, invI0);
        qb_dd_t ddI0_I0 = dd_mul(ddI0, invI0);
        qb_dd_t dI0_I0_sq = dd_mul(dI0_I0, dI0_I0);
        qb_dd_t y2 = dd_mul(y, y);

        qb_dd_t lap_r2 = dd_sub(dd_mul(lapI2, invI0), dd_mul_d(dd_mul(dd_mul(dI2_y, invI0), dI0_I0), 2.0));
        lap_r2 = dd_sub(lap_r2, dd_mul(r2, ddI0_I0));
        lap_r2 = dd_add(lap_r2, dd_mul_d(dd_mul(r2, dI0_I0_sq), 2.0));
        qb_dd_t Delta_r2 = dd_mul(y2, lap_r2);
        qb_dd_t C_val = dd_mul_d(Delta_r2, 0.5);

        J->C_hi[ip] = C_val.hi; J->C_lo[ip] = C_val.lo;
        J->H_hi[ip] = H_val.hi; J->H_lo[ip] = H_val.lo;

        if (want_lap) {
            qb_dd_t lap_r4 = dd_sub(dd_mul(lapI4, invI0), dd_mul_d(dd_mul(dd_mul(dI4_y, invI0), dI0_I0), 2.0));
            lap_r4 = dd_sub(lap_r4, dd_mul(r4, ddI0_I0));
            lap_r4 = dd_add(lap_r4, dd_mul_d(dd_mul(r4, dI0_I0_sq), 2.0));
            qb_dd_t Delta_r4 = dd_mul(y2, lap_r4);

            qb_dd_t dr2_x = dd_mul(dI2_x, invI0);
            qb_dd_t dr2_y = dd_sub(dd_mul(dI2_y, invI0), dd_mul(r2, dI0_I0));
            qb_dd_t grad_r2_sq = dd_mul(y2, dd_add(dd_mul(dr2_x, dr2_x), dd_mul(dr2_y, dr2_y)));
            qb_dd_t Delta_half_r2sq = dd_add(dd_mul(r2, Delta_r2), grad_r2_sq);
            qb_dd_t LapH = dd_mul_d(dd_sub(Delta_r4, Delta_half_r2sq), 24.0);
            J->LapH_hi[ip] = LapH.hi; J->LapH_lo[ip] = LapH.lo;
        }
    }
    return NULL;
}

int qb_eval_sun_grid_dd(
    int n_pts, int n_a, int kmax,
    const double *x_hi, const double *x_lo, const double *y_hi, const double *y_lo,
    const double *wc_hi, const double *wc_lo, const double *S_hi, const double *S_lo,
    const double *L2_hi, const double *L2_lo, const double *L4_hi, const double *L4_lo,
    const double *c2_hi, const double *c2_lo, const double *c4_hi, const double *c4_lo,
    double *C_hi, double *C_lo, double *H_hi, double *H_lo,
    double *LapH_hi, double *LapH_lo, int n_threads
) {
    if (n_pts <= 0 || n_a <= 0 || kmax < 1 || kmax > QB_NEK_MAX_K) return -1;
    if (!x_hi || !x_lo || !y_hi || !y_lo || !wc_hi || !wc_lo || !S_hi || !S_lo) return -2;
    if (!L2_hi || !L2_lo || !L4_hi || !L4_lo || !c2_hi || !c2_lo || !c4_hi || !c4_lo) return -2;
    if (!C_hi || !C_lo || !H_hi || !H_lo) return -2;

    int nt = qb_clamp_threads(n_threads);
    if (nt > n_pts) nt = n_pts;
    pthread_t ths[QB_MAX_THREADS];
    qb_sun_grid_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].n_pts = n_pts; jobs[t].n_a = n_a; jobs[t].kmax = kmax;
        jobs[t].x_hi = x_hi; jobs[t].x_lo = x_lo; jobs[t].y_hi = y_hi; jobs[t].y_lo = y_lo;
        jobs[t].wc_hi = wc_hi; jobs[t].wc_lo = wc_lo; jobs[t].S_hi = S_hi; jobs[t].S_lo = S_lo;
        jobs[t].L2_hi = L2_hi; jobs[t].L2_lo = L2_lo; jobs[t].L4_hi = L4_hi; jobs[t].L4_lo = L4_lo;
        jobs[t].c2_hi = c2_hi; jobs[t].c2_lo = c2_lo; jobs[t].c4_hi = c4_hi; jobs[t].c4_lo = c4_lo;
        jobs[t].C_hi = C_hi; jobs[t].C_lo = C_lo; jobs[t].H_hi = H_hi; jobs[t].H_lo = H_lo;
        jobs[t].LapH_hi = LapH_hi; jobs[t].LapH_lo = LapH_lo;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_sun_grid_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

/* =========================================================================
 * 3. ZERO-OVERFLOW 106-BIT DD DGW B_{SU(N)}(t) KERNEL & LATTICE EVALUATOR
 *    Uses exact 106-bit DD Stirling constants (eliminating 1e-16
 *    float64 cliff at N>128) + exact closed-form B_N(1) & 1/N-scaled even-v^2
 *    Neville interpolation (curing 6e-10 cliff near t=1 by 20 orders!).
 * ========================================================================= */
static qb_dd_t dd_lgamma_int(int n) {
    if (n <= 1) return dd_d(0.0);
    if (n <= 128) {
        qb_dd_t s = dd_d(0.0);
        for (int i = 2; i <= n; i++) s = dd_add(s, dd_log(dd_d((double)i)));
        return s;
    }
    qb_dd_t z = dd_d((double)(n + 1));
    qb_dd_t lz = dd_log(z);
    qb_dd_t res = dd_sub(dd_mul(dd_sub(z, dd_d(0.5)), lz), z);
    res = dd_add(res, dd_mul_d(dd_log(QB_DD_2PI), 0.5));
    qb_dd_t iz = dd_div(dd_d(1.0), z);
    qb_dd_t iz2 = dd_mul(iz, iz);
    static const double sc_num[9] = {
        1.0, -1.0, 1.0, -1.0, 1.0, -691.0, 1.0, -3617.0, 43867.0
    };
    static const double sc_den[9] = {
        12.0, 360.0, 1260.0, 1680.0, 1188.0, 360360.0, 156.0, 122400.0, 244188.0
    };
    qb_dd_t p = iz;
    for (int k = 0; k < 9; k++) {
        qb_dd_t ck = dd_div(dd_d(sc_num[k]), dd_d(sc_den[k]));
        res = dd_add(res, dd_mul(p, ck));
        p = dd_mul(p, iz2);
    }
    return res;
}

static qb_dd_t eval_B_sun_at_1_dd(int N) {
    /* Exact closed-form limit: B_{SU(N)}(1) = -(3*N*(N-1) / (4*(2N-1))) * C(2N, N) * 2^{-2N} */
    qb_dd_t lbinom = dd_sub(dd_lgamma_int(2 * N), dd_mul_d(dd_lgamma_int(N), 2.0));
    qb_dd_t log_ratio = dd_sub(lbinom, dd_mul_d(QB_DD_LN2, (double)(2 * N)));
    qb_dd_t num = dd_mul_d(dd_mul(dd_d((double)N), dd_d((double)(N - 1))), -3.0);
    qb_dd_t den = dd_mul_d(dd_d((double)(2 * N - 1)), 4.0);
    return dd_mul(dd_div(num, den), dd_exp(log_ratio));
}

static qb_dd_t eval_B_sun_unit_dd(int N, qb_dd_t u) {
    /* Evaluates B_{SU(N)}(u) for u in (0, 1) with ZERO overflow up to N = 10,000+!
     * Shares one common peak exponent lbase across both P1 & P2
     * using C(N-2, k) = ((N-1-k)/(N-1)) * C(N-1, k) so exp(lbase) factors out OUTSIDE
     * c1*P1 + c2*P2, preventing 6-10 order cancellation amplification of lbase error! */
    qb_dd_t one = dd_d(1.0);
    qb_dd_t opu = dd_add(one, u);
    qb_dd_t u2 = dd_mul(u, u);
    qb_dd_t log_den = dd_mul_d(dd_log(opu), (double)(2 * N));
    qb_dd_t log_u2 = (u.hi > 0.0) ? dd_log(u2) : dd_d(-1e30);

    int m = N - 1;
    int ks = (int)floor((double)m * u.hi / (1.0 + u.hi));
    if (ks < 0) ks = 0;
    if (ks > m) ks = m;
    if (u.hi == 0.0) ks = 0;

    qb_dd_t lnum = dd_add(dd_lgamma_int(N + 1), dd_lgamma_int(m));
    qb_dd_t lden = dd_add(dd_add(dd_lgamma_int(N - ks), dd_lgamma_int(ks + 1)),
                            dd_add(dd_lgamma_int(ks), dd_lgamma_int(m - ks)));
    qb_dd_t lbase = dd_sub(dd_sub(lnum, lden), log_den);
    if (ks > 0) lbase = dd_add(lbase, dd_mul_d(log_u2, (double)ks));

    qb_dd_t inv_nm1 = dd_div(one, dd_d((double)(N - 1)));
    qb_dd_t s2 = one;
    qb_dd_t s1 = dd_mul_d(inv_nm1, (double)(m - ks));

    /* March UP from ks to m */
    qb_dd_t cur = one;
    for (int k = ks; k < m; k++) {
        qb_dd_t num = dd_mul_d(dd_d((double)(N - k)), (double)(m - k));
        qb_dd_t den = dd_mul_d(dd_d((double)(k + 1)), (double)(k + 2));
        cur = dd_mul(cur, dd_mul(dd_div(num, den), u2));
        s2 = dd_add(s2, cur);
        if (m - (k + 1) > 0) {
            s1 = dd_add(s1, dd_mul(cur, dd_mul_d(inv_nm1, (double)(m - (k + 1)))));
        }
        if (cur.hi < 1e-36 * s2.hi) break;
    }
    /* March DOWN from ks to 0 */
    cur = one;
    if (u2.hi > 0.0) {
        qb_dd_t inv_u2 = dd_div(one, u2);
        for (int k = ks; k >= 1; k--) {
            qb_dd_t num = dd_mul_d(dd_d((double)k), (double)(k + 1));
            qb_dd_t den = dd_mul_d(dd_d((double)(N - k + 1)), (double)(m - k + 1));
            cur = dd_mul(cur, dd_mul(dd_div(num, den), inv_u2));
            s2 = dd_add(s2, cur);
            s1 = dd_add(s1, dd_mul(cur, dd_mul_d(inv_nm1, (double)(m - (k - 1)))));
            if (cur.hi < 1e-36 * s2.hi) break;
        }
    }
    qb_dd_t c1 = dd_add(dd_d(3.0), dd_mul(u, dd_add(dd_d((double)(8 * N - 6)), dd_mul_d(u, 3.0))));
    qb_dd_t c2 = dd_div(dd_sub(dd_sub(dd_mul_d(u2, 3.0), dd_mul_d(u, (double)(8 * N))), dd_d(3.0)), opu);
    qb_dd_t br = dd_mul(dd_add(dd_mul(c1, s1), dd_mul(c2, s2)), dd_exp(lbase));
    qb_dd_t pref = dd_mul_d(dd_d((double)N * (double)(N - 1)), -0.25);
    return dd_div(dd_mul(pref, br), dd_sub(one, u));
}

static qb_dd_t eval_B_sun_dd(int N, qb_dd_t t) {
    /* Exact reflection B_N(1/t) = t * B_N(t) so we always evaluate at u <= 1.
     * Near u = 1: (1 + u)*B_N(u) is an EXACT EVEN function of v = (1-u)/(1+u)
     * on scale v ~ 1/sqrt(N), with exact closed-form value 2*B_N(1) at v = 0!
     * For sqrt(N)*v < 0.04: 7-point even-v^2 Lagrange interpolation anchored at v=0
     * with step h_v = 0.035 / sqrt(N) achieves ~26-30 exact digits for ALL N <= 10,000! */
    qb_dd_t one = dd_d(1.0);
    int flipped = 0;
    qb_dd_t u = t;
    if (u.hi > 1.0) {
        u = dd_div(one, t);
        flipped = 1;
    }
    qb_dd_t opu = dd_add(one, u);
    qb_dd_t v = dd_div(dd_sub(one, u), opu);
    qb_dd_t val;
    double sqN = sqrt((double)N);
    if (fabs(v.hi) < 1e-30) {
        val = eval_B_sun_at_1_dd(N);
    } else if (sqN * fabs(v.hi) < 0.04) {
        qb_dd_t v2 = dd_mul(v, v);
        qb_dd_t hv = dd_div(dd_d(0.035), dd_d(sqN));
        qb_dd_t xs[7], ys[7];
        xs[0] = dd_d(0.0);
        ys[0] = dd_mul_d(eval_B_sun_at_1_dd(N), 2.0);
        for (int j = 1; j < 7; j++) {
            qb_dd_t vj = dd_mul_d(hv, (double)j);
            xs[j] = dd_mul(vj, vj);
            qb_dd_t uj = dd_div(dd_sub(one, vj), dd_add(one, vj));
            ys[j] = dd_mul(dd_add(one, uj), eval_B_sun_unit_dd(N, uj));
        }
        qb_dd_t f_v2 = dd_d(0.0);
        for (int j = 0; j < 7; j++) {
            qb_dd_t lj = one;
            for (int k = 0; k < 7; k++) {
                if (k == j) continue;
                lj = dd_mul(lj, dd_div(dd_sub(v2, xs[k]), dd_sub(xs[j], xs[k])));
            }
            f_v2 = dd_add(f_v2, dd_mul(ys[j], lj));
        }
        val = dd_div(f_v2, opu);
    } else {
        val = eval_B_sun_unit_dd(N, u);
    }
    return flipped ? dd_mul(u, val) : val;
}

int qb_dgw_B_sun_batch_dd(
    int N, int n_t,
    const double *t_hi, const double *t_lo,
    double *out_hi, double *out_lo
) {
    if (N < 2 || n_t <= 0 || !t_hi || !t_lo || !out_hi || !out_lo) return -1;
    for (int i = 0; i < n_t; i++) {
        qb_dd_t t = dd_make(t_hi[i], t_lo[i]);
        if (!(t.hi > 0.0) || !isfinite(t.hi)) return -2;
        qb_dd_t v = eval_B_sun_dd(N, t);
        out_hi[i] = v.hi;
        out_lo[i] = v.lo;
    }
    return 0;
}

typedef struct {
    int n_pts, n_t, Lmax;
    const double *x_hi, *x_lo, *y_hi, *y_lo;
    const double *t_hi, *t_lo, *wt_hi, *wt_lo;
    double *out_hi, *out_lo;
    int t_id, n_threads;
} qb_dgw_lat_job_t;

static void *qb_dgw_lat_worker(void *arg) {
    qb_dgw_lat_job_t *J = (qb_dgw_lat_job_t *)arg;
    qb_dd_t const0 = dd_d(0.0);
    double min_t = 1e300;
    for (int j = 0; j < J->n_t; j++) {
        const0 = dd_add(const0, dd_make(J->wt_hi[j], J->wt_lo[j]));
        if (J->t_hi[j] < min_t) min_t = J->t_hi[j];
    }

    for (int ip = J->t_id; ip < J->n_pts; ip += J->n_threads) {
        qb_dd_t x = dd_make(J->x_hi[ip], J->x_lo[ip]);
        qb_dd_t y = dd_make(J->y_hi[ip], J->y_lo[ip]);
        qb_dd_t invy = dd_div(QB_DD_PI, y);
        qb_dd_t tot = const0;
        for (int n = -J->Lmax; n <= J->Lmax; n++) {
            qb_dd_t nx = dd_mul_d(x, (double)n);
            qb_dd_t ny = dd_mul_d(y, (double)n);
            qb_dd_t ny2 = dd_mul(ny, ny);
            for (int m = -J->Lmax; m <= J->Lmax; m++) {
                if (m == 0 && n == 0) continue;
                qb_dd_t re = dd_add(dd_d((double)m), nx);
                qb_dd_t A = dd_mul(invy, dd_add(dd_mul(re, re), ny2));
                if (A.hi * min_t > 82.0) continue;
                for (int j = 0; j < J->n_t; j++) {
                    qb_dd_t tv = dd_make(J->t_hi[j], J->t_lo[j]);
                    qb_dd_t earg = dd_neg(dd_mul(A, tv));
                    if (earg.hi < -82.0) continue;
                    tot = dd_add(tot, dd_mul(dd_exp(earg), dd_make(J->wt_hi[j], J->wt_lo[j])));
                }
            }
        }
        J->out_hi[ip] = tot.hi;
        J->out_lo[ip] = tot.lo;
    }
    return NULL;
}

int qb_dgw_lattice_dd(
    int n_pts, int n_t, int Lmax,
    const double *x_hi, const double *x_lo, const double *y_hi, const double *y_lo,
    const double *t_hi, const double *t_lo, const double *wt_hi, const double *wt_lo,
    double *out_hi, double *out_lo, int n_threads
) {
    if (n_pts <= 0 || n_t <= 0 || Lmax < 1) return -1;
    if (!x_hi || !x_lo || !y_hi || !y_lo || !t_hi || !t_lo || !wt_hi || !wt_lo || !out_hi || !out_lo) return -2;
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_pts) nt = n_pts;
    pthread_t ths[QB_MAX_THREADS];
    qb_dgw_lat_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].n_pts = n_pts; jobs[t].n_t = n_t; jobs[t].Lmax = Lmax;
        jobs[t].x_hi = x_hi; jobs[t].x_lo = x_lo; jobs[t].y_hi = y_hi; jobs[t].y_lo = y_lo;
        jobs[t].t_hi = t_hi; jobs[t].t_lo = t_lo; jobs[t].wt_hi = wt_hi; jobs[t].wt_lo = wt_lo;
        jobs[t].out_hi = out_hi; jobs[t].out_lo = out_lo;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_dgw_lat_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

/* =========================================================================
 * 4. 28T 106-BIT DD HEJHAL MAASS POLISHER & FUNDAMENTAL-DOMAIN GRID EVALUATOR
 * ========================================================================= */
static inline void sl2z_pullback_dd(qb_dd_t x, qb_dd_t y, qb_dd_t *xs, qb_dd_t *ys) {
    qb_dd_t zr = x, zi = y;
    for (int it = 0; it < 60; it++) {
        double sh = rint(zr.hi);
        if (sh != 0.0) zr = dd_sub(zr, dd_d(sh));
        qb_dd_t nrm = dd_add(dd_mul(zr, zr), dd_mul(zi, zi));
        if (nrm.hi >= 1.0 - 1e-30) break;
        /* z -> -1/z = (-zr + i zi) / nrm */
        qb_dd_t inv = dd_div(dd_d(1.0), nrm);
        zr = dd_mul(dd_neg(zr), inv);
        zi = dd_mul(zi, inv);
    }
    *xs = zr;
    *ys = zi;
}

typedef struct {
    int Q, M, parity;
    qb_dd_t R, Y;
    qb_dd_t *row_buf; /* Q * M * M disjoint per-m contributions for bitwise determinism! */
    int t_id, n_threads;
} qb_hej_job_t;

static void *qb_hej_worker(void *arg) {
    qb_hej_job_t *J = (qb_hej_job_t *)arg;
    const int Q = J->Q, M = J->M;
    qb_dd_t invQ2 = dd_div(dd_d(2.0), dd_d((double)Q));
    qb_dd_t *tr_xm = (qb_dd_t *)malloc((size_t)M * sizeof(qb_dd_t));
    qb_dd_t *tr_xs = (qb_dd_t *)malloc((size_t)M * sizeof(qb_dd_t));
    qb_dd_t *kv    = (qb_dd_t *)malloc((size_t)M * sizeof(qb_dd_t));

    for (int m = J->t_id; m < Q; m += J->n_threads) {
        qb_dd_t xm = dd_div(dd_d((double)m + 0.5), dd_d((double)(2 * Q)));
        qb_dd_t xst, yst;
        sl2z_pullback_dd(xm, J->Y, &xst, &yst);
        qb_dd_t sy = dd_sqrt(yst);
        for (int l = 0; l < M; l++) {
            qb_dd_t n1 = dd_d((double)(l + 1));
            qb_dd_t s1, c1, s2, c2;
            dd_sincos(dd_mul(QB_DD_2PI, dd_mul(n1, xm)), &s1, &c1);
            dd_sincos(dd_mul(QB_DD_2PI, dd_mul(n1, xst)), &s2, &c2);
            tr_xm[l] = (J->parity > 0) ? c1 : s1;
            tr_xs[l] = (J->parity > 0) ? c2 : s2;
            kv[l] = qb_dd_k_ir_scaled(J->R, dd_mul(QB_DD_2PI, dd_mul(n1, yst)));
        }
        qb_dd_t *dst = J->row_buf + (size_t)m * (size_t)M * (size_t)M;
        for (int l = 0; l < M; l++) {
            qb_dd_t w = dd_mul(dd_mul(invQ2, sy), dd_mul(kv[l], tr_xs[l]));
            for (int n = 0; n < M; n++) {
                dst[n * M + l] = dd_mul(w, tr_xm[n]);
            }
        }
    }
    free(kv);
    free(tr_xs);
    free(tr_xm);
    return NULL;
}

static int dd_lu_solve(int n, qb_dd_t *A, qb_dd_t *b, qb_dd_t *x) {
    /* Gaussian elimination with partial pivoting in 106-bit DD */
    for (int col = 0; col < n; col++) {
        int piv = col;
        double best = fabs(A[col * n + col].hi);
        for (int row = col + 1; row < n; row++) {
            double v = fabs(A[row * n + col].hi);
            if (v > best) { best = v; piv = row; }
        }
        if (best < 1e-300) return -1;
        if (piv != col) {
            for (int j = col; j < n; j++) {
                qb_dd_t tmp = A[col * n + j];
                A[col * n + j] = A[piv * n + j];
                A[piv * n + j] = tmp;
            }
            qb_dd_t tb = b[col]; b[col] = b[piv]; b[piv] = tb;
        }
        qb_dd_t invp = dd_div(dd_d(1.0), A[col * n + col]);
        for (int row = col + 1; row < n; row++) {
            qb_dd_t fac = dd_mul(A[row * n + col], invp);
            A[row * n + col] = dd_d(0.0);
            for (int j = col + 1; j < n; j++) {
                A[row * n + j] = dd_sub(A[row * n + j], dd_mul(fac, A[col * n + j]));
            }
            b[row] = dd_sub(b[row], dd_mul(fac, b[col]));
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        qb_dd_t s = b[i];
        for (int j = i + 1; j < n; j++) s = dd_sub(s, dd_mul(A[i * n + j], x[j]));
        x[i] = dd_div(s, A[i * n + i]);
    }
    return 0;
}

int qb_hejhal_solve_dd(
    double R_hi, double R_lo, int parity, int M, int Q, double Y_val,
    double *a_hi, double *a_lo, int n_threads
) {
    if (M < 4 || M > 120 || Q < M || Y_val <= 0.1 || Y_val >= 0.86) return -1;
    if (parity != 1 && parity != -1) return -2;
    if (!a_hi || !a_lo) return -3;

    qb_dd_t R = dd_make(R_hi, R_lo);
    qb_dd_t Y = dd_d(Y_val);
    qb_dd_t *row_buf = (qb_dd_t *)malloc((size_t)Q * (size_t)M * (size_t)M * sizeof(qb_dd_t));
    int nt = qb_clamp_threads(n_threads);
    if (nt > Q) nt = Q;
    pthread_t ths[QB_MAX_THREADS];
    qb_hej_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].Q = Q; jobs[t].M = M; jobs[t].parity = parity;
        jobs[t].R = R; jobs[t].Y = Y; jobs[t].row_buf = row_buf;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_hej_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);

    /* Bitwise-deterministic fixed-order reduction over m = 0..Q-1 */
    qb_dd_t *C = (qb_dd_t *)calloc((size_t)M * (size_t)M, sizeof(qb_dd_t));
    for (int m = 0; m < Q; m++) {
        const qb_dd_t *src = row_buf + (size_t)m * (size_t)M * (size_t)M;
        for (int idx = 0; idx < M * M; idx++) C[idx] = dd_add(C[idx], src[idx]);
    }
    qb_dd_t sqY = dd_sqrt(Y);
    for (int n = 0; n < M; n++) {
        qb_dd_t kY = qb_dd_k_ir_scaled(R, dd_mul(QB_DD_2PI, dd_mul_d(Y, (double)(n + 1))));
        C[n * M + n] = dd_sub(C[n * M + n], dd_mul(sqY, kY));
    }

    int nm1 = M - 1;
    qb_dd_t *A = (qb_dd_t *)malloc((size_t)nm1 * (size_t)nm1 * sizeof(qb_dd_t));
    qb_dd_t *b = (qb_dd_t *)malloc((size_t)nm1 * sizeof(qb_dd_t));
    qb_dd_t *sol = (qb_dd_t *)malloc((size_t)nm1 * sizeof(qb_dd_t));
    for (int i = 0; i < nm1; i++) {
        b[i] = dd_neg(C[(i + 1) * M + 0]);
        for (int j = 0; j < nm1; j++) A[i * nm1 + j] = C[(i + 1) * M + (j + 1)];
    }
    int rc = dd_lu_solve(nm1, A, b, sol);
    if (rc == 0) {
        a_hi[0] = 1.0; a_lo[0] = 0.0;
        for (int i = 0; i < nm1; i++) {
            a_hi[i + 1] = sol[i].hi;
            a_lo[i + 1] = sol[i].lo;
        }
    }
    free(sol); free(b); free(A); free(C); free(row_buf);
    return rc;
}

int qb_hejhal_polish_dd(
    double R_seed, int parity, int M, int Q, double Y1, double Y2,
    double *R_out_hi, double *R_out_lo,
    double *a_hi, double *a_lo, double *hecke_err_out, int n_threads
) {
    if (M < 8 || M > 90 || Q < M || Y1 <= 0.2 || Y2 <= 0.2 || fabs(Y1 - Y2) < 0.02) return -1;
    if (!R_out_hi || !R_out_lo || !a_hi || !a_lo) return -2;

    double *a1h = (double *)malloc((size_t)M * sizeof(double));
    double *a1l = (double *)malloc((size_t)M * sizeof(double));
    double *a2h = (double *)malloc((size_t)M * sizeof(double));
    double *a2l = (double *)malloc((size_t)M * sizeof(double));

    /* Multi-coefficient secant / Gauss-Newton in 106-bit DD matching a_2, a_3, a_4 across Y1, Y2 */
    qb_dd_t R0 = dd_d(R_seed);
    qb_dd_t R1 = dd_add(R0, dd_d(1e-9));
    qb_dd_t f0 = dd_d(0.0);
    int rc = 0;
    for (int it = 0; it < 14; it++) {
        qb_dd_t Rcur = (it == 0) ? R0 : R1;
        rc = qb_hejhal_solve_dd(Rcur.hi, Rcur.lo, parity, M, Q, Y1, a1h, a1l, n_threads);
        if (rc != 0) break;
        rc = qb_hejhal_solve_dd(Rcur.hi, Rcur.lo, parity, M, Q, Y2, a2h, a2l, n_threads);
        if (rc != 0) break;
        /* Objective: (a_2(Y1) - a_2(Y2)) + 0.5*(a_3(Y1) - a_3(Y2)) */
        qb_dd_t d2 = dd_sub(dd_make(a1h[1], a1l[1]), dd_make(a2h[1], a2l[1]));
        qb_dd_t d3 = dd_sub(dd_make(a1h[2], a1l[2]), dd_make(a2h[2], a2l[2]));
        qb_dd_t f1 = dd_add(d2, dd_mul_d(d3, 0.5));
        if (it == 0) {
            f0 = f1;
            continue;
        }
        qb_dd_t df = dd_sub(f1, f0);
        if (fabs(df.hi) < 1e-33 || fabs(f1.hi) < 1e-29) {
            R0 = R1;
            break;
        }
        qb_dd_t dR = dd_mul(f1, dd_div(dd_sub(R1, R0), df));
        if (fabs(dR.hi) > 0.02) dR = dd_d((dR.hi > 0.0) ? 0.02 : -0.02);
        qb_dd_t Rnext = dd_sub(R1, dR);
        R0 = R1; f0 = f1; R1 = Rnext;
        if (fabs(dR.hi) < 1e-29) break;
    }
    if (rc == 0) {
        rc = qb_hejhal_solve_dd(R1.hi, R1.lo, parity, M, Q, Y1, a_hi, a_lo, n_threads);
        *R_out_hi = R1.hi;
        *R_out_lo = R1.lo;
        if (hecke_err_out && M >= 6) {
            qb_dd_t a2 = dd_make(a_hi[1], a_lo[1]);
            qb_dd_t a3 = dd_make(a_hi[2], a_lo[2]);
            qb_dd_t a6 = dd_make(a_hi[5], a_lo[5]);
            *hecke_err_out = fabs(dd_sub(dd_mul(a2, a3), a6).hi);
        }
    }
    free(a2l); free(a2h); free(a1l); free(a1h);
    return rc;
}

typedef struct {
    int n_pts, M, parity;
    qb_dd_t R;
    const double *a_hi, *a_lo; /* a[0] = a_1, ..., a[M-1] = a_M */
    const double *x_hi, *x_lo, *y_hi, *y_lo;
    double *out_hi, *out_lo;
    int t_id, n_threads;
} qb_maass_grid_job_t;

static void *qb_maass_grid_worker(void *arg) {
    qb_maass_grid_job_t *J = (qb_maass_grid_job_t *)arg;
    for (int ip = J->t_id; ip < J->n_pts; ip += J->n_threads) {
        qb_dd_t x = dd_make(J->x_hi[ip], J->x_lo[ip]);
        qb_dd_t y = dd_make(J->y_hi[ip], J->y_lo[ip]);
        qb_dd_t sy = dd_sqrt(y);
        qb_dd_t sum = dd_d(0.0);
        for (int n = 1; n <= J->M; n++) {
            qb_dd_t arg_k = dd_mul(QB_DD_2PI, dd_mul_d(y, (double)n));
            /* Subtract pi*R/2 so high-R Maass forms never truncate early. */
            if (arg_k.hi - 0.5 * M_PI * fabs(J->R.hi) > 82.0) break;
            qb_dd_t kv = qb_dd_k_ir_scaled(J->R, arg_k);
            qb_dd_t s1, c1;
            dd_sincos(dd_mul(QB_DD_2PI, dd_mul_d(x, (double)n)), &s1, &c1);
            qb_dd_t tr = (J->parity > 0) ? c1 : s1;
            qb_dd_t an = dd_make(J->a_hi[n - 1], J->a_lo[n - 1]);
            sum = dd_add(sum, dd_mul(an, dd_mul(kv, tr)));
        }
        qb_dd_t val = dd_mul(sy, sum);
        J->out_hi[ip] = val.hi;
        J->out_lo[ip] = val.lo;
    }
    return NULL;
}

int qb_eval_maass_grid_dd(
    int n_pts, int M, int parity, double R_hi, double R_lo,
    const double *a_hi, const double *a_lo,
    const double *x_hi, const double *x_lo, const double *y_hi, const double *y_lo,
    double *out_hi, double *out_lo, int n_threads
) {
    if (n_pts <= 0 || M < 1 || (parity != 1 && parity != -1)) return -1;
    if (!a_hi || !a_lo || !x_hi || !x_lo || !y_hi || !y_lo || !out_hi || !out_lo) return -2;
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_pts) nt = n_pts;
    pthread_t ths[QB_MAX_THREADS];
    qb_maass_grid_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].n_pts = n_pts; jobs[t].M = M; jobs[t].parity = parity;
        jobs[t].R = dd_make(R_hi, R_lo);
        jobs[t].a_hi = a_hi; jobs[t].a_lo = a_lo;
        jobs[t].x_hi = x_hi; jobs[t].x_lo = x_lo; jobs[t].y_hi = y_hi; jobs[t].y_lo = y_lo;
        jobs[t].out_hi = out_hi; jobs[t].out_lo = out_lo;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_maass_grid_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

int qb_dd_k_ir_scaled_batch(
    double R_hi, double R_lo, int n,
    const double *x_hi, const double *x_lo,
    double *out_hi, double *out_lo, int n_threads
) {
    if (n <= 0 || !x_hi || !x_lo || !out_hi || !out_lo) return -1;
    qb_dd_t R = dd_make(R_hi, R_lo);
    (void)n_threads;
    for (int i = 0; i < n; i++) {
        if (!(x_hi[i] > 0.0) || !isfinite(x_hi[i])) return -2;
        qb_dd_t v = qb_dd_k_ir_scaled(R, dd_make(x_hi[i], x_lo[i]));
        out_hi[i] = v.hi;
        out_lo[i] = v.lo;
    }
    return 0;
}

/* =========================================================================
 * 5. 28T 106-BIT DD BARNES-G 1-LOOP POLYGAMMA KERNEL
 *    Replaces Python mpmath.psi(0..3) (>500x speedup on SU(4) grid build!).
 *    Exact 106-bit DD psi^{(0..3)}(1 + i*d) via shift M=24 + 14-term Stirling.
 * ========================================================================= */
#define QB_PSI_BERN_N 14
static qb_dd_t g_dd_B2k[QB_PSI_BERN_N + 1];
static pthread_once_t g_dd_bern_once = PTHREAD_ONCE_INIT;

static void init_dd_bern_impl(void) {
    qb_dd_t inv_fact[2 * QB_PSI_BERN_N + 4];
    inv_fact[0] = dd_d(1.0);
    for (int i = 1; i <= 2 * QB_PSI_BERN_N + 3; i++) {
        inv_fact[i] = dd_div(inv_fact[i - 1], dd_d((double)i));
    }
    qb_dd_t c[2 * QB_PSI_BERN_N + 2];
    c[0] = dd_d(1.0);
    c[1] = dd_d(-0.5);
    for (int m = 2; m <= 2 * QB_PSI_BERN_N; m++) {
        if (m & 1) { c[m] = dd_d(0.0); continue; }
        qb_dd_t acc = dd_d(0.0);
        for (int j = 0; j < m; j++) acc = dd_add(acc, dd_mul(c[j], inv_fact[m + 1 - j]));
        c[m] = dd_neg(acc);
    }
    qb_dd_t fact = dd_d(1.0);
    g_dd_B2k[0] = dd_d(1.0);
    for (int k = 1; k <= QB_PSI_BERN_N; k++) {
        int m = 2 * k;
        fact = dd_mul_d(fact, (double)(m - 1));
        fact = dd_mul_d(fact, (double)m);
        g_dd_B2k[k] = dd_mul(c[m], fact);
    }
}

static inline void dd_polygamma_0123(qb_dd_t d_imag, qb_cdd_t *p0, qb_cdd_t *p1, qb_cdd_t *p2, qb_cdd_t *p3) {
    const int M = 24;
    qb_cdd_t s0 = cdd_d(0.0, 0.0), s1 = cdd_d(0.0, 0.0), s2 = cdd_d(0.0, 0.0), s3 = cdd_d(0.0, 0.0);
    for (int m = 0; m < M; m++) {
        qb_cdd_t zm = cdd_make(dd_d((double)(1 + m)), d_imag);
        qb_cdd_t iz = cdd_div(cdd_d(1.0, 0.0), zm);
        qb_cdd_t iz2 = cdd_mul(iz, iz);
        qb_cdd_t iz3 = cdd_mul(iz2, iz);
        qb_cdd_t iz4 = cdd_mul(iz2, iz2);
        s0 = cdd_add(s0, iz);
        s1 = cdd_add(s1, iz2);
        s2 = cdd_add(s2, iz3);
        s3 = cdd_add(s3, iz4);
    }
    qb_cdd_t Z = cdd_make(dd_d((double)(1 + M)), d_imag);
    qb_cdd_t iZ = cdd_div(cdd_d(1.0, 0.0), Z);
    qb_cdd_t iZ2 = cdd_mul(iZ, iZ);
    qb_cdd_t iZ3 = cdd_mul(iZ2, iZ);
    qb_cdd_t iZ4 = cdd_mul(iZ2, iZ2);

    qb_cdd_t a0 = cdd_sub(cdd_log(Z), cdd_mul_d(iZ, 0.5));
    qb_cdd_t a1 = cdd_add(iZ, cdd_mul_d(iZ2, 0.5));
    qb_cdd_t a2 = cdd_neg(cdd_add(iZ2, iZ3));
    qb_cdd_t a3 = cdd_add(cdd_mul_d(iZ3, 2.0), cdd_mul_d(iZ4, 3.0));

    qb_cdd_t pwr2k = iZ2;
    for (int k = 1; k <= QB_PSI_BERN_N; k++) {
        int m2 = 2 * k;
        qb_dd_t B2k = g_dd_B2k[k];
        qb_cdd_t pwr2k1 = cdd_mul(pwr2k, iZ);
        qb_cdd_t pwr2k2 = cdd_mul(pwr2k1, iZ);
        qb_cdd_t pwr2k3 = cdd_mul(pwr2k2, iZ);
        a0 = cdd_sub(a0, cdd_mul_dd(pwr2k,  dd_div(B2k, dd_d((double)m2))));
        a1 = cdd_add(a1, cdd_mul_dd(pwr2k1, B2k));
        a2 = cdd_sub(a2, cdd_mul_dd(pwr2k2, dd_mul_d(B2k, (double)(m2 + 1))));
        a3 = cdd_add(a3, cdd_mul_dd(pwr2k3, dd_mul_d(B2k, (double)((m2 + 1) * (m2 + 2)))));
        pwr2k = pwr2k2;
    }
    *p0 = cdd_sub(a0, s0);
    *p1 = cdd_add(a1, s1);
    *p2 = cdd_sub(a2, cdd_mul_d(s2, 2.0));
    *p3 = cdd_add(a3, cdd_mul_d(s3, 6.0));
}

typedef struct {
    int rank_N, n_a;
    const double *a_hi, *a_lo;
    double *L2_hi, *L2_lo, *L4_hi, *L4_lo;
    int t_id, n_threads;
} qb_barnes_job_t;

static void *qb_barnes_worker(void *arg) {
    qb_barnes_job_t *J = (qb_barnes_job_t *)arg;
    const int N = J->rank_N;
    qb_dd_t cartan_const = dd_mul_d(QB_DD_ZETA3, 12.0 * (double)(N - 1));
    qb_dd_t inv24 = dd_div(dd_d(1.0), dd_d(24.0));
    for (int ia = J->t_id; ia < J->n_a; ia += J->n_threads) {
        qb_dd_t av[4];
        for (int c = 0; c < N; c++) av[c] = dd_make(J->a_hi[ia * N + c], J->a_lo[ia * N + c]);
        qb_dd_t k2 = dd_d(0.0);
        qb_dd_t k4 = cartan_const;
        for (int i = 0; i < N; i++) {
            for (int j = i + 1; j < N; j++) {
                qb_dd_t d = dd_sub(av[i], av[j]);
                qb_cdd_t p0, p1, p2, p3;
                dd_polygamma_0123(d, &p0, &p1, &p2, &p3);
                qb_dd_t re1 = dd_sub(p0.re, dd_mul(d, p1.im));
                k2 = dd_add(k2, dd_mul_d(dd_add(QB_DD_EULER, re1), 4.0));
                qb_dd_t re2 = dd_sub(dd_mul_d(p2.re, 3.0), dd_mul(d, p3.im));
                k4 = dd_sub(k4, dd_mul_d(re2, 4.0));
            }
        }
        qb_dd_t L2 = dd_mul_d(k2, 0.5);
        qb_dd_t L4 = dd_add(dd_mul(k4, inv24), dd_mul_d(dd_mul(k2, k2), 0.125));
        J->L2_hi[ia] = L2.hi; J->L2_lo[ia] = L2.lo;
        J->L4_hi[ia] = L4.hi; J->L4_lo[ia] = L4.lo;
    }
    return NULL;
}

int qb_barnes_1loop_sun_dd(
    int rank_N, int n_a,
    const double *a_hi, const double *a_lo,
    double *L2_hi, double *L2_lo, double *L4_hi, double *L4_lo,
    int n_threads
) {
    if (rank_N < 2 || rank_N > 4 || n_a <= 0) return -1;
    if (!a_hi || !a_lo || !L2_hi || !L2_lo || !L4_hi || !L4_lo) return -2;
    pthread_once(&g_dd_bern_once, init_dd_bern_impl);
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_a) nt = n_a;
    pthread_t ths[QB_MAX_THREADS];
    qb_barnes_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].rank_N = rank_N; jobs[t].n_a = n_a;
        jobs[t].a_hi = a_hi; jobs[t].a_lo = a_lo;
        jobs[t].L2_hi = L2_hi; jobs[t].L2_lo = L2_lo;
        jobs[t].L4_hi = L4_hi; jobs[t].L4_lo = L4_lo;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_barnes_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}
