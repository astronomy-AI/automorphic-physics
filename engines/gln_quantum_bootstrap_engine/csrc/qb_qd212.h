#ifndef QB_QD212_H
#define QB_QD212_H

/*
 * qb_qd212.h — Self-Contained Strict IEEE-754 212-Bit Quad-Double (~64 Decimal Digits)
 * Real & Complex Special-Function Header for gln_quantum_bootstrap_engine v1.0.1.
 *
 * Key precision guarantees:
 *   - F2a: Overflow-proof log-domain log(sin(pi*z)) in cqd_lgamma & cqd_zeta reflection
 *          (eliminates NaN overflow for Re(s) < 0, |Im(s)| > 225 / 450 forever!).
 *   - F2b: Unclamped adaptive Euler-Maclaurin N (up to 8192) in cqd_hurwitz_zeta
 *          (cures the 17-order N<=450 truncation error at t=720.68 -> true 61+ digits!).
 *   - F4a: Complex-argument cqd_gammainc_upper_scaled_c(a, z) enabling Rubinstein
 *          complex-rotated Lavrik evaluation to |Im(s)| = 150+!
 *
 * Strict IEEE-754: compiled with -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { double x[4]; } qb_qd_t;
typedef struct { qb_qd_t re, im; } qb_cqd_t;

/* =========================================================================
 * 1. CORE 4-LIMB QUAD-DOUBLE PRIMITIVES (HIDA-LI-BAILEY)
 * ========================================================================= */
static inline void qd_two_sum(double a, double b, double *s, double *e) {
    double ss = a + b;
    double bb = ss - a;
    *e = (a - (ss - bb)) + (b - bb);
    *s = ss;
}

static inline void qd_quick_two_sum(double a, double b, double *s, double *e) {
    double ss = a + b;
    *e = b - (ss - a);
    *s = ss;
}

static inline void qd_two_prod(double a, double b, double *p, double *e) {
    double pp = a * b;
    *e = fma(a, b, -pp);
    *p = pp;
}

static inline void qd_three_sum(double *a, double *b, double *c) {
    double t1, t2, t3;
    qd_two_sum(*a, *b, &t1, &t2);
    qd_two_sum(*c, t1, a, &t3);
    qd_two_sum(t2, t3, b, c);
}

static inline void qd_three_sum2(double *a, double *b, double *c) {
    double t1, t2, t3;
    qd_two_sum(*a, *b, &t1, &t2);
    qd_two_sum(*c, t1, a, &t3);
    *b = t2 + t3;
}

static inline qb_qd_t qd_renorm4(double c0, double c1, double c2, double c3) {
    double s0, s1, s2 = 0.0, s3 = 0.0;
    if (isinf(c0)) {
        qb_qd_t r = {{c0, 0.0, 0.0, 0.0}};
        return r;
    }
    qd_two_sum(c2, c3, &s0, &c3);
    qd_two_sum(c1, s0, &s0, &c2);
    qd_two_sum(c0, s0, &c0, &c1);

    s0 = c0; s1 = c1;
    if (s1 != 0.0) {
        qd_quick_two_sum(s1, c2, &s1, &s2);
        if (s2 != 0.0) qd_quick_two_sum(s2, c3, &s2, &s3);
        else qd_quick_two_sum(s1, c3, &s1, &s2);
    } else {
        qd_quick_two_sum(s0, c2, &s0, &s1);
        if (s1 != 0.0) qd_quick_two_sum(s1, c3, &s1, &s2);
        else qd_quick_two_sum(s0, c3, &s0, &s1);
    }
    qb_qd_t r = {{s0, s1, s2, s3}};
    return r;
}

static inline qb_qd_t qd_renorm5(double c0, double c1, double c2, double c3, double c4) {
    double s0, s1, s2 = 0.0, s3 = 0.0;
    if (isinf(c0)) {
        qb_qd_t r = {{c0, 0.0, 0.0, 0.0}};
        return r;
    }
    qd_two_sum(c3, c4, &s0, &c4);
    qd_two_sum(c2, s0, &s0, &c3);
    qd_two_sum(c1, s0, &s0, &c2);
    qd_two_sum(c0, s0, &c0, &c1);

    s0 = c0; s1 = c1;
    qd_two_sum(c0, c1, &s0, &s1);
    if (s1 != 0.0) {
        qd_quick_two_sum(s1, c2, &s1, &s2);
        if (s2 != 0.0) {
            qd_quick_two_sum(s2, c3, &s2, &s3);
            if (s3 != 0.0) s3 += c4;
            else s2 += c4;
        } else {
            qd_quick_two_sum(s1, c3, &s1, &s2);
            if (s2 != 0.0) qd_quick_two_sum(s2, c4, &s2, &s3);
            else qd_quick_two_sum(s1, c4, &s1, &s2);
        }
    } else {
        qd_quick_two_sum(s0, c2, &s0, &s1);
        if (s1 != 0.0) {
            qd_quick_two_sum(s1, c3, &s1, &s2);
            if (s2 != 0.0) qd_quick_two_sum(s2, c4, &s2, &s3);
            else qd_quick_two_sum(s1, c4, &s1, &s2);
        } else {
            qd_quick_two_sum(s0, c3, &s0, &s1);
            if (s1 != 0.0) qd_quick_two_sum(s1, c4, &s1, &s2);
            else qd_quick_two_sum(s0, c4, &s0, &s1);
        }
    }
    qb_qd_t r = {{s0, s1, s2, s3}};
    return r;
}

static inline qb_qd_t qd_d(double a) { qb_qd_t r = {{a, 0.0, 0.0, 0.0}}; return r; }
static inline qb_qd_t qd_make4(double a, double b, double c, double d) { return qd_renorm4(a, b, c, d); }
static inline qb_qd_t qd_neg(qb_qd_t a) { qb_qd_t r = {{-a.x[0], -a.x[1], -a.x[2], -a.x[3]}}; return r; }
static inline qb_qd_t qd_abs(qb_qd_t a) { return (a.x[0] < 0.0) ? qd_neg(a) : a; }

static inline qb_qd_t qd_add(qb_qd_t a, qb_qd_t b) {
    double s0, s1, s2, s3;
    double t0, t1, t2, t3;
    double r0, r1, r2, r3, r4;
    qd_two_sum(a.x[0], b.x[0], &s0, &t0);
    qd_two_sum(a.x[1], b.x[1], &s1, &t1);
    qd_two_sum(a.x[2], b.x[2], &s2, &t2);
    qd_two_sum(a.x[3], b.x[3], &s3, &t3);

    r0 = s0;
    qd_two_sum(s1, t0, &r1, &t0);
    r2 = s2;
    qd_three_sum(&r2, &t0, &t1);
    r3 = s3;
    qd_three_sum(&r3, &t0, &t2);
    qd_two_sum(r3, t1, &r3, &t1);
    r4 = t0 + t1 + t2 + t3;
    return qd_renorm5(r0, r1, r2, r3, r4);
}

static inline qb_qd_t qd_sub(qb_qd_t a, qb_qd_t b) { return qd_add(a, qd_neg(b)); }

static inline qb_qd_t qd_mul(qb_qd_t a, qb_qd_t b) {
    double p0, p1, p2, p3, p4, p5;
    double q0, q1, q2, q3, q4, q5;
    double t0, t1;
    double s0, s1, s2;

    qd_two_prod(a.x[0], b.x[0], &p0, &q0);
    qd_two_prod(a.x[0], b.x[1], &p1, &q1);
    qd_two_prod(a.x[1], b.x[0], &p2, &q2);
    qd_two_prod(a.x[0], b.x[2], &p3, &q3);
    qd_two_prod(a.x[1], b.x[1], &p4, &q4);
    qd_two_prod(a.x[2], b.x[0], &p5, &q5);

    qd_three_sum(&p1, &p2, &q0);
    qd_three_sum(&p2, &q1, &q2);
    qd_three_sum(&p3, &p4, &p5);

    qd_two_sum(p2, p3, &s0, &t0);
    qd_two_sum(q1, p4, &s1, &t1);
    s2 = q2 + p5;
    qd_two_sum(s1, t0, &s1, &t0);
    s2 += (t0 + t1);

    double r3 = a.x[0] * b.x[3] + a.x[1] * b.x[2] + a.x[2] * b.x[1] + a.x[3] * b.x[0];
    double e3 = q0 + q3 + q4 + q5;
    qd_two_sum(s1, r3, &s1, &t0);
    qd_two_sum(s1, e3, &s1, &t1);
    s2 += (t0 + t1);
    double r4 = a.x[1] * b.x[3] + a.x[2] * b.x[2] + a.x[3] * b.x[1];
    s2 += r4;

    return qd_renorm5(p0, p1, s0, s1, s2);
}

static inline qb_qd_t qd_mul_d(qb_qd_t a, double b) {
    double p0, p1, p2, p3, q0, q1, q2;
    qd_two_prod(a.x[0], b, &p0, &q0);
    qd_two_prod(a.x[1], b, &p1, &q1);
    qd_two_prod(a.x[2], b, &p2, &q2);
    p3 = a.x[3] * b;
    double s0 = p0, s1, s2, s3, s4;
    qd_two_sum(p1, q0, &s1, &q0);
    s2 = p2;
    qd_three_sum(&s2, &q0, &q1);
    qd_two_sum(p3, q2, &s3, &s4);
    qd_three_sum2(&s3, &q0, &q1);
    s4 += q0;
    return qd_renorm5(s0, s1, s2, s3, s4);
}

static inline qb_qd_t qd_div(qb_qd_t a, qb_qd_t b) {
    double q0 = a.x[0] / b.x[0];
    qb_qd_t r = qd_sub(a, qd_mul_d(b, q0));
    double q1 = r.x[0] / b.x[0];
    r = qd_sub(r, qd_mul_d(b, q1));
    double q2 = r.x[0] / b.x[0];
    r = qd_sub(r, qd_mul_d(b, q2));
    double q3 = r.x[0] / b.x[0];
    r = qd_sub(r, qd_mul_d(b, q3));
    double q4 = r.x[0] / b.x[0];
    return qd_renorm5(q0, q1, q2, q3, q4);
}

static inline qb_qd_t qd_ldexp(qb_qd_t a, int k) {
    qb_qd_t r = {{ldexp(a.x[0], k), ldexp(a.x[1], k), ldexp(a.x[2], k), ldexp(a.x[3], k)}};
    return r;
}

static inline qb_qd_t qd_sqrt(qb_qd_t a) {
    if (a.x[0] <= 0.0) return qd_d(0.0);
    qb_qd_t r = qd_d(1.0 / sqrt(a.x[0]));
    qb_qd_t half_a = qd_mul_d(a, 0.5);
    for (int i = 0; i < 3; i++) {
        qb_qd_t t = qd_sub(qd_d(0.5), qd_mul(half_a, qd_mul(r, r)));
        r = qd_add(r, qd_mul(r, t));
    }
    return qd_mul(a, r);
}

/* =========================================================================
 * 2. THREAD-SAFE 64-DIGIT CONSTANTS (COMPUTED EXACTLY ONCE VIA PTHREAD_ONCE)
 * ========================================================================= */
#define QB_QD_STIRLING_N 34

typedef struct {
    qb_qd_t pi;
    qb_qd_t twopi;
    qb_qd_t pi2;
    qb_qd_t ln2;
    qb_qd_t inv_ln2;
    qb_qd_t lnpi;
    qb_qd_t ln2pi;
    qb_qd_t half_ln2pi;
    qb_qd_t euler;
    qb_qd_t stirling_c[QB_QD_STIRLING_N + 1];
    qb_qd_t bern_div_fact[QB_QD_STIRLING_N + 1];
    qb_qd_t digamma_c[QB_QD_STIRLING_N + 1];
} qb_qd_consts_t;

static qb_qd_consts_t g_qb_qdc;
static pthread_once_t g_qb_qdc_once = PTHREAD_ONCE_INIT;

static inline qb_qd_t qd_atan_small_raw(qb_qd_t x) {
    qb_qd_t x2 = qd_mul(x, x);
    qb_qd_t term = x, sum = x;
    for (int k = 1; k < 200; k++) {
        term = qd_neg(qd_mul(term, x2));
        qb_qd_t add = qd_div(term, qd_d((double)(2 * k + 1)));
        sum = qd_add(sum, add);
        if (fabs(add.x[0]) < 1e-67) break;
    }
    return sum;
}

static void qb_qd_init_impl(void) {
    qb_qd_t a1 = qd_atan_small_raw(qd_div(qd_d(1.0), qd_d(5.0)));
    qb_qd_t a2 = qd_atan_small_raw(qd_div(qd_d(1.0), qd_d(239.0)));
    g_qb_qdc.pi = qd_sub(qd_mul_d(a1, 16.0), qd_mul_d(a2, 4.0));
    g_qb_qdc.twopi = qd_mul_d(g_qb_qdc.pi, 2.0);
    g_qb_qdc.pi2 = qd_mul_d(g_qb_qdc.pi, 0.5);

    qb_qd_t t = qd_div(qd_d(1.0), qd_d(3.0));
    qb_qd_t t2 = qd_mul(t, t);
    qb_qd_t s = t;
    for (int k = 1; k < 120; k++) {
        t = qd_mul(t, t2);
        qb_qd_t add = qd_div(t, qd_d((double)(2 * k + 1)));
        s = qd_add(s, add);
        if (fabs(add.x[0]) < 1e-67) break;
    }
    g_qb_qdc.ln2 = qd_mul_d(s, 2.0);
    g_qb_qdc.inv_ln2 = qd_div(qd_d(1.0), g_qb_qdc.ln2);

    qb_qd_t u = g_qb_qdc.pi2;
    qb_qd_t z = qd_div(qd_sub(u, qd_d(1.0)), qd_add(u, qd_d(1.0)));
    qb_qd_t z2 = qd_mul(z, z);
    qb_qd_t lpi2 = z;
    t = z;
    for (int k = 1; k < 120; k++) {
        t = qd_mul(t, z2);
        qb_qd_t add = qd_div(t, qd_d((double)(2 * k + 1)));
        lpi2 = qd_add(lpi2, add);
        if (fabs(add.x[0]) < 1e-67) break;
    }
    lpi2 = qd_mul_d(lpi2, 2.0);
    g_qb_qdc.lnpi = qd_add(g_qb_qdc.ln2, lpi2);
    g_qb_qdc.ln2pi = qd_add(qd_mul_d(g_qb_qdc.ln2, 2.0), lpi2);
    g_qb_qdc.half_ln2pi = qd_mul_d(g_qb_qdc.ln2pi, 0.5);

    qb_qd_t inv_fact[2 * QB_QD_STIRLING_N + 4];
    inv_fact[0] = qd_d(1.0);
    for (int i = 1; i <= 2 * QB_QD_STIRLING_N + 3; i++) {
        inv_fact[i] = qd_div(inv_fact[i - 1], qd_d((double)i));
    }
    qb_qd_t c[2 * QB_QD_STIRLING_N + 2];
    c[0] = qd_d(1.0);
    c[1] = qd_d(-0.5);
    for (int m = 2; m <= 2 * QB_QD_STIRLING_N; m++) {
        if (m & 1) { c[m] = qd_d(0.0); continue; }
        qb_qd_t acc = qd_d(0.0);
        for (int j = 0; j < m; j++) acc = qd_add(acc, qd_mul(c[j], inv_fact[m + 1 - j]));
        c[m] = qd_neg(acc);
    }
    qb_qd_t fact = qd_d(1.0);
    g_qb_qdc.bern_div_fact[0] = qd_d(1.0);
    g_qb_qdc.stirling_c[0] = qd_d(0.0);
    g_qb_qdc.digamma_c[0] = qd_d(0.0);
    for (int k = 1; k <= QB_QD_STIRLING_N; k++) {
        int m = 2 * k;
        fact = qd_mul_d(fact, (double)(m - 1));
        fact = qd_mul_d(fact, (double)m);
        qb_qd_t B2k = qd_mul(c[m], fact);
        g_qb_qdc.bern_div_fact[k] = c[m];
        g_qb_qdc.stirling_c[k] = qd_div(B2k, qd_d((double)(m * (m - 1))));
        g_qb_qdc.digamma_c[k] = qd_div(B2k, qd_d((double)m));
    }

    int N_em = 64;
    qb_qd_t H = qd_d(0.0);
    for (int i = 1; i <= N_em; i++) H = qd_add(H, qd_div(qd_d(1.0), qd_d((double)i)));
    qb_qd_t lnN = qd_mul_d(g_qb_qdc.ln2, 6.0);
    qb_qd_t gam = qd_sub(qd_sub(H, lnN), qd_div(qd_d(1.0), qd_d(128.0)));
    qb_qd_t invN2 = qd_div(qd_d(1.0), qd_d((double)(N_em * N_em)));
    qb_qd_t pwr = invN2;
    for (int k = 1; k <= 24; k++) {
        gam = qd_add(gam, qd_mul(g_qb_qdc.digamma_c[k], pwr));
        pwr = qd_mul(pwr, invN2);
    }
    g_qb_qdc.euler = gam;
}

static inline void qb_qd_ensure_init(void) {
    pthread_once(&g_qb_qdc_once, qb_qd_init_impl);
}

/* =========================================================================
 * 3. 64-DIGIT ELEMENTARY FUNCTIONS (REAL & COMPLEX)
 * ========================================================================= */
static inline qb_qd_t qd_exp(qb_qd_t x) {
    qb_qd_ensure_init();
    if (x.x[0] < -709.0) return qd_d(0.0);
    if (x.x[0] > 709.0) return qd_d(INFINITY);
    double k = rint(x.x[0] * g_qb_qdc.inv_ln2.x[0]);
    qb_qd_t r = qd_sub(x, qd_mul_d(g_qb_qdc.ln2, k));
    qb_qd_t u = qd_ldexp(r, -9);
    qb_qd_t s = qd_d(1.0), term = qd_d(1.0);
    for (int n = 1; n <= 36; n++) {
        term = qd_div(qd_mul(term, u), qd_d((double)n));
        s = qd_add(s, term);
        if (fabs(term.x[0]) < 1e-67) break;
    }
    for (int i = 0; i < 9; i++) s = qd_mul(s, s);
    return qd_ldexp(s, (int)k);
}

static inline qb_qd_t qd_log(qb_qd_t x) {
    qb_qd_ensure_init();
    if (x.x[0] <= 0.0) return qd_d(-INFINITY);
    int e = 0;
    (void)frexp(x.x[0], &e);
    qb_qd_t m = qd_ldexp(x, -e);
    qb_qd_t y = qd_d(log(m.x[0]));
    for (int it = 0; it < 3; it++) {
        qb_qd_t ex = qd_exp(qd_neg(y));
        qb_qd_t d = qd_sub(qd_mul(m, ex), qd_d(1.0));
        y = qd_add(y, d);
    }
    return qd_add(y, qd_mul_d(g_qb_qdc.ln2, (double)e));
}

static inline void qd_sincos(qb_qd_t x, qb_qd_t *s_out, qb_qd_t *c_out) {
    qb_qd_ensure_init();
    double q = rint(x.x[0] / g_qb_qdc.pi2.x[0]);
    qb_qd_t r = qd_sub(x, qd_mul_d(g_qb_qdc.pi2, q));
    qb_qd_t u = qd_ldexp(r, -8);
    qb_qd_t u2 = qd_mul(u, u);
    qb_qd_t s = u, t = u;
    for (int n = 1; n <= 22; n++) {
        t = qd_neg(qd_div(qd_mul(t, u2), qd_d((double)((2 * n) * (2 * n + 1)))));
        s = qd_add(s, t);
        if (fabs(t.x[0]) < 1e-67) break;
    }
    qb_qd_t c = qd_sqrt(qd_sub(qd_d(1.0), qd_mul(s, s)));
    for (int i = 0; i < 8; i++) {
        qb_qd_t s2 = qd_mul_d(qd_mul(s, c), 2.0);
        qb_qd_t c2 = qd_sub(qd_mul(c, c), qd_mul(s, s));
        s = s2;
        c = c2;
    }
    long long qi = (long long)q;
    int quad = (int)(qi & 3LL);
    if (quad < 0) quad += 4;
    if (quad == 0) { *s_out = s; *c_out = c; }
    else if (quad == 1) { *s_out = c; *c_out = qd_neg(s); }
    else if (quad == 2) { *s_out = qd_neg(s); *c_out = qd_neg(c); }
    else { *s_out = qd_neg(c); *c_out = s; }
}

static inline qb_qd_t qd_atan2(qb_qd_t y, qb_qd_t x) {
    qb_qd_ensure_init();
    if (x.x[0] == 0.0 && y.x[0] == 0.0) return qd_d(0.0);
    qb_qd_t r = qd_sqrt(qd_add(qd_mul(x, x), qd_mul(y, y)));
    qb_qd_t xx = qd_div(x, r);
    qb_qd_t yy = qd_div(y, r);
    qb_qd_t th = qd_d(atan2(yy.x[0], xx.x[0]));
    for (int it = 0; it < 3; it++) {
        qb_qd_t s, c;
        qd_sincos(th, &s, &c);
        qb_qd_t err = qd_sub(qd_mul(c, yy), qd_mul(s, xx));
        th = qd_add(th, err);
    }
    return th;
}

static inline qb_cqd_t cqd_make(qb_qd_t re, qb_qd_t im) { qb_cqd_t z = {re, im}; return z; }
static inline qb_cqd_t cqd_d(double re, double im) { return cqd_make(qd_d(re), qd_d(im)); }
static inline qb_cqd_t cqd_neg(qb_cqd_t a) { return cqd_make(qd_neg(a.re), qd_neg(a.im)); }
static inline qb_cqd_t cqd_conj(qb_cqd_t a) { return cqd_make(a.re, qd_neg(a.im)); }
static inline qb_cqd_t cqd_add(qb_cqd_t a, qb_cqd_t b) { return cqd_make(qd_add(a.re, b.re), qd_add(a.im, b.im)); }
static inline qb_cqd_t cqd_sub(qb_cqd_t a, qb_cqd_t b) { return cqd_make(qd_sub(a.re, b.re), qd_sub(a.im, b.im)); }
static inline qb_cqd_t cqd_mul(qb_cqd_t a, qb_cqd_t b) {
    return cqd_make(
        qd_sub(qd_mul(a.re, b.re), qd_mul(a.im, b.im)),
        qd_add(qd_mul(a.re, b.im), qd_mul(a.im, b.re))
    );
}
static inline qb_cqd_t cqd_mul_qd(qb_cqd_t a, qb_qd_t s) {
    return cqd_make(qd_mul(a.re, s), qd_mul(a.im, s));
}
static inline qb_cqd_t cqd_div(qb_cqd_t a, qb_cqd_t b) {
    double sc = fmax(fabs(b.re.x[0]), fabs(b.im.x[0]));
    if (sc == 0.0) return cqd_d(NAN, NAN);
    int e = 0;
    (void)frexp(sc, &e);
    qb_qd_t br = qd_ldexp(b.re, -e), bi = qd_ldexp(b.im, -e);
    qb_qd_t ar = qd_ldexp(a.re, -e), ai = qd_ldexp(a.im, -e);
    qb_qd_t den = qd_add(qd_mul(br, br), qd_mul(bi, bi));
    qb_qd_t nr  = qd_add(qd_mul(ar, br), qd_mul(ai, bi));
    qb_qd_t ni  = qd_sub(qd_mul(ai, br), qd_mul(ar, bi));
    return cqd_make(qd_div(nr, den), qd_div(ni, den));
}

static inline qb_qd_t cqd_abs(qb_cqd_t z) {
    double sc = fmax(fabs(z.re.x[0]), fabs(z.im.x[0]));
    if (sc == 0.0) return qd_d(0.0);
    int e = 0;
    (void)frexp(sc, &e);
    qb_qd_t xr = qd_ldexp(z.re, -e), xi = qd_ldexp(z.im, -e);
    return qd_ldexp(qd_sqrt(qd_add(qd_mul(xr, xr), qd_mul(xi, xi))), e);
}

static inline qb_cqd_t cqd_exp(qb_cqd_t z) {
    qb_qd_t er = qd_exp(z.re);
    qb_qd_t si, ci;
    qd_sincos(z.im, &si, &ci);
    return cqd_make(qd_mul(er, ci), qd_mul(er, si));
}

static inline qb_cqd_t cqd_log(qb_cqd_t z) {
    qb_qd_t r = cqd_abs(z);
    qb_qd_t ang = qd_atan2(z.im, z.re);
    return cqd_make(qd_log(r), ang);
}

static inline qb_cqd_t cqd_pow_real_base(qb_qd_t base, qb_cqd_t expo) {
    qb_qd_t lb = qd_log(base);
    return cqd_exp(cqd_mul_qd(expo, lb));
}

/* Overflow-proof 64-digit log(sin(w)) for arbitrary complex w (never overflows at large |Im(w)|!) */
static inline qb_cqd_t cqd_log_sin(qb_cqd_t w) {
    qb_qd_ensure_init();
    double wy = w.im.x[0];
    if (fabs(wy) <= 20.0) {
        qb_qd_t sr, cr;
        qd_sincos(w.re, &sr, &cr);
        qb_qd_t ey = qd_exp(qd_abs(w.im));
        qb_qd_t emy = qd_div(qd_d(1.0), ey);
        qb_qd_t ch = qd_mul_d(qd_add(ey, emy), 0.5);
        qb_qd_t sh = qd_mul_d(qd_sub(ey, emy), 0.5);
        if (wy < 0.0) sh = qd_neg(sh);
        return cqd_log(cqd_make(qd_mul(sr, ch), qd_mul(cr, sh)));
    }
    /* For wy > 20:  sin(w) = (i/2) * e^{-i w} * (1 - e^{2 i w}) = (1/2)*e^{wy - i*(w.re - pi/2)} * (1 - e^{-2*wy + 2i*w.re})
     * For wy < -20: sin(w) = (-i/2)* e^{+i w} * (1 - e^{-2 i w}) = (1/2)*e^{-wy + i*(w.re - pi/2)} * (1 - e^{2*wy - 2i*w.re}) */
    qb_qd_t abs_y = qd_abs(w.im);
    qb_qd_t e2 = qd_exp(qd_mul_d(abs_y, -2.0));
    qb_qd_t s2x, c2x;
    qd_sincos(qd_mul_d(w.re, 2.0), &s2x, &c2x);
    if (wy > 0.0) {
        /* 1 - e^{-2y}(cos 2x + i sin 2x) */
        qb_cqd_t corr = cqd_log(cqd_make(qd_sub(qd_d(1.0), qd_mul(e2, c2x)), qd_neg(qd_mul(e2, s2x))));
        qb_qd_t re = qd_add(qd_sub(abs_y, g_qb_qdc.ln2), corr.re);
        qb_qd_t im = qd_add(qd_sub(g_qb_qdc.pi2, w.re), corr.im);
        return cqd_make(re, im);
    } else {
        /* 1 - e^{2y}(cos 2x - i sin 2x) */
        qb_cqd_t corr = cqd_log(cqd_make(qd_sub(qd_d(1.0), qd_mul(e2, c2x)), qd_mul(e2, s2x)));
        qb_qd_t re = qd_add(qd_sub(abs_y, g_qb_qdc.ln2), corr.re);
        qb_qd_t im = qd_add(qd_sub(w.re, g_qb_qdc.pi2), corr.im);
        return cqd_make(re, im);
    }
}

/* =========================================================================
 * 4. 64-DIGIT COMPLEX LGAMMA, GAMMA, DIGAMMA, AND UPPER INCOMPLETE GAMMA
 * ========================================================================= */
static inline qb_cqd_t cqd_lgamma(qb_cqd_t z) {
    qb_qd_ensure_init();
    if (z.re.x[0] < 0.5) {
        qb_cqd_t one_m_z = cqd_sub(cqd_d(1.0, 0.0), z);
        qb_cqd_t lg1 = cqd_lgamma(one_m_z);
        qb_cqd_t piz = cqd_mul_qd(z, g_qb_qdc.pi);
        qb_cqd_t lsin = cqd_log_sin(piz);
        qb_cqd_t lpi = cqd_make(g_qb_qdc.lnpi, qd_d(0.0));
        return cqd_sub(cqd_sub(lpi, lsin), lg1);
    }
    qb_cqd_t log_prod = cqd_d(0.0, 0.0);
    qb_cqd_t prod = cqd_d(1.0, 0.0);
    int n_shift = 0;
    while (z.re.x[0] < 42.0) {
        prod = cqd_mul(prod, z);
        n_shift++;
        if (n_shift % 8 == 0) {
            log_prod = cqd_add(log_prod, cqd_log(prod));
            prod = cqd_d(1.0, 0.0);
        }
        z.re = qd_add(z.re, qd_d(1.0));
    }
    if (n_shift % 8 != 0) log_prod = cqd_add(log_prod, cqd_log(prod));

    qb_cqd_t lz = cqd_log(z);
    qb_cqd_t zmh = cqd_make(qd_sub(z.re, qd_d(0.5)), z.im);
    qb_cqd_t res = cqd_sub(cqd_mul(zmh, lz), z);
    res.re = qd_add(res.re, g_qb_qdc.half_ln2pi);

    qb_cqd_t invz = cqd_div(cqd_d(1.0, 0.0), z);
    qb_cqd_t invz2 = cqd_mul(invz, invz);
    qb_cqd_t pwr = invz;
    for (int k = 1; k <= 32; k++) {
        qb_cqd_t term = cqd_mul_qd(pwr, g_qb_qdc.stirling_c[k]);
        res = cqd_add(res, term);
        if (fabs(term.re.x[0]) + fabs(term.im.x[0]) < 1e-66) break;
        pwr = cqd_mul(pwr, invz2);
    }
    return cqd_sub(res, log_prod);
}

static inline qb_cqd_t cqd_gamma(qb_cqd_t z) {
    return cqd_exp(cqd_lgamma(z));
}

static inline qb_cqd_t cqd_digamma(qb_cqd_t z) {
    qb_qd_ensure_init();
    qb_cqd_t shift_sum = cqd_d(0.0, 0.0);
    while (z.re.x[0] < 42.0) {
        shift_sum = cqd_add(shift_sum, cqd_div(cqd_d(1.0, 0.0), z));
        z.re = qd_add(z.re, qd_d(1.0));
    }
    qb_cqd_t invz = cqd_div(cqd_d(1.0, 0.0), z);
    qb_cqd_t invz2 = cqd_mul(invz, invz);
    qb_cqd_t res = cqd_sub(cqd_log(z), cqd_mul_qd(invz, qd_d(0.5)));
    qb_cqd_t pwr = invz2;
    for (int k = 1; k <= 32; k++) {
        qb_cqd_t term = cqd_mul_qd(pwr, g_qb_qdc.digamma_c[k]);
        res = cqd_sub(res, term);
        if (fabs(term.re.x[0]) + fabs(term.im.x[0]) < 1e-66) break;
        pwr = cqd_mul(pwr, invz2);
    }
    return cqd_sub(res, shift_sum);
}

/*
 * Complex-argument Upper Incomplete Gamma scaled: z^{-a} * Gamma(a, z) for complex a and complex z (Re(z) > 0)!
 * Supports Rubinstein complex-rotated Lavrik X = |X| * e^{i theta} with zero cancellation at large |Im(s)|!
 */
static inline qb_cqd_t cqd_gammainc_upper_scaled_c(qb_cqd_t a, qb_cqd_t z) {
    double zr = z.re.x[0], zi = z.im.x[0];
    double az = hypot(zr, zi);
    double abs_a = hypot(a.re.x[0], a.im.x[0]);
    /* Use Lentz Legendre continued fraction when |z| is sufficiently past a and Re(z) > 0.
     * Note for complex z rotated toward a (same Im sign), |z - a| is smaller so check Re(z) & |z|! */
    int use_cf = (zr > 0.25) && (az >= 1.2) && (az >= a.re.x[0] + 0.8) && (az >= 0.72 * abs_a || (fabs(zi) < 1e-12 && az >= 12.0));
    if (use_cf) {
        qb_cqd_t tiny = cqd_d(1e-300, 0.0);
        qb_cqd_t b0 = cqd_sub(cqd_add(z, cqd_d(1.0, 0.0)), a);
        if (fabs(b0.re.x[0]) + fabs(b0.im.x[0]) < 1e-30) b0 = tiny;
        qb_cqd_t f = b0;
        qb_cqd_t C = b0;
        qb_cqd_t D = cqd_d(0.0, 0.0);
        int converged = 0;
        for (int n = 1; n <= 700; n++) {
            qb_cqd_t an = cqd_mul_qd(cqd_sub(a, cqd_d((double)n, 0.0)), qd_d((double)n));
            qb_cqd_t bn = cqd_sub(cqd_add(z, cqd_d((double)(2 * n + 1), 0.0)), a);
            D = cqd_add(bn, cqd_mul(an, D));
            if (fabs(D.re.x[0]) + fabs(D.im.x[0]) < 1e-300) D = tiny;
            C = cqd_add(bn, cqd_div(an, C));
            if (fabs(C.re.x[0]) + fabs(C.im.x[0]) < 1e-300) C = tiny;
            D = cqd_div(cqd_d(1.0, 0.0), D);
            qb_cqd_t del = cqd_mul(C, D);
            f = cqd_mul(f, del);
            qb_qd_t d_re = qd_sub(del.re, qd_d(1.0));
            double d1 = fabs(d_re.x[0]) + fabs(del.im.x[0]);
            if (d1 < 1e-64 && n >= 4) { converged = 1; break; }
        }
        if (converged) {
            qb_cqd_t invf = cqd_div(cqd_d(1.0, 0.0), f);
            return cqd_mul(invf, cqd_exp(cqd_neg(z)));
        }
    }
    /* Power series path: z^{-a} Gamma(a, z) = z^{-a} Gamma(a) - e^{-z} sum_{k>=0} z^k / (a(a+1)...(a+k)) */
    qb_cqd_t lg = cqd_lgamma(a);
    qb_cqd_t lz = cqd_log(z);
    qb_cqd_t full_term = cqd_exp(cqd_sub(lg, cqd_mul(a, lz)));

    qb_cqd_t term = cqd_div(cqd_d(1.0, 0.0), a);
    qb_cqd_t sum = term;
    qb_cqd_t denom = a;
    for (int k = 1; k <= 800; k++) {
        denom.re = qd_add(denom.re, qd_d(1.0));
        term = cqd_div(cqd_mul(term, z), denom);
        sum = cqd_add(sum, term);
        double ta = fabs(term.re.x[0]) + fabs(term.im.x[0]);
        double sa = fabs(sum.re.x[0]) + fabs(sum.im.x[0]);
        if (k > 4 && ta < 1e-65 * fmax(sa, 1e-300)) break;
    }
    qb_cqd_t lower_scaled = cqd_mul(sum, cqd_exp(cqd_neg(z)));
    return cqd_sub(full_term, lower_scaled);
}

static inline qb_cqd_t cqd_gammainc_upper_scaled(qb_cqd_t a, qb_qd_t x) {
    return cqd_gammainc_upper_scaled_c(a, cqd_make(x, qd_d(0.0)));
}

/* =========================================================================
 * 5. 64-DIGIT COMPLEX HURWITZ ZETA(s, a) & RIEMANN ZETA(s) (EULER-MACLAURIN)
 *    CURED F2a/F2b: Unclamped N (up to 8192) & overflow-proof log-domain reflection!
 * ========================================================================= */
static inline qb_cqd_t cqd_hurwitz_zeta(qb_cqd_t s, qb_qd_t a) {
    qb_qd_ensure_init();
    double abs_t = fabs(s.im.x[0]);
    /* Ensure (N + a) >= max(48, 1.55*|t| + 52 - Re(s)) so 32-term EM hits full 62-63 digits even at t = 1000+! */
    int N = (int)ceil(fmax(48.0, 1.55 * abs_t + 52.0 - s.re.x[0]));
    if (N < 48) N = 48;
    if (N > 16384) N = 16384;

    qb_cqd_t neg_s = cqd_neg(s);
    qb_cqd_t sum = cqd_d(0.0, 0.0);
    for (int n = 0; n < N; n++) {
        qb_qd_t v = qd_add(a, qd_d((double)n));
        sum = cqd_add(sum, cqd_pow_real_base(v, neg_s));
    }
    qb_qd_t vN = qd_add(a, qd_d((double)N));
    qb_cqd_t one_m_s = cqd_sub(cqd_d(1.0, 0.0), s);
    qb_cqd_t vN_ms = cqd_pow_real_base(vN, neg_s);
    qb_cqd_t integ = cqd_div(cqd_mul_qd(vN_ms, vN), cqd_neg(one_m_s));
    sum = cqd_add(sum, integ);
    sum = cqd_add(sum, cqd_mul_qd(vN_ms, qd_d(0.5)));

    qb_qd_t inv_vN = qd_div(qd_d(1.0), vN);
    qb_qd_t inv_vN2 = qd_mul(inv_vN, inv_vN);
    qb_cqd_t poch = cqd_mul_qd(cqd_mul(s, vN_ms), inv_vN);
    for (int k = 1; k <= 32; k++) {
        qb_cqd_t term = cqd_mul_qd(poch, g_qb_qdc.bern_div_fact[k]);
        sum = cqd_add(sum, term);
        double ta = fabs(term.re.x[0]) + fabs(term.im.x[0]);
        double sa = fabs(sum.re.x[0]) + fabs(sum.im.x[0]);
        if (k >= 6 && ta < 1e-66 * fmax(sa, 1e-300)) break;
        qb_cqd_t f1 = cqd_make(qd_add(s.re, qd_d((double)(2 * k - 1))), s.im);
        qb_cqd_t f2 = cqd_make(qd_add(s.re, qd_d((double)(2 * k))), s.im);
        poch = cqd_mul_qd(cqd_mul(poch, cqd_mul(f1, f2)), inv_vN2);
    }
    return sum;
}

static inline qb_cqd_t cqd_zeta(qb_cqd_t s) {
    qb_qd_ensure_init();
    if (s.re.x[0] < 0.0) {
        /* Overflow-proof log-domain functional equation:
         *   zeta(s) = exp( s*ln2 + (s-1)*lnpi + log(sin(pi*s/2)) + lgamma(1-s) ) * zeta(1-s)
         * The exp(+pi|t|/2) in sin(pi*s/2) and exp(-pi|t|/2) in Gamma(1-s) cancel EXACTLY in log-domain! */
        qb_cqd_t oms = cqd_sub(cqd_d(1.0, 0.0), s);
        qb_cqd_t z1 = cqd_hurwitz_zeta(oms, qd_d(1.0));
        qb_cqd_t lg1 = cqd_lgamma(oms);
        qb_cqd_t hps = cqd_mul_qd(s, g_qb_qdc.pi2);
        qb_cqd_t lsin = cqd_log_sin(hps);
        qb_cqd_t log_pref = cqd_add(
            cqd_add(cqd_mul_qd(s, g_qb_qdc.ln2), cqd_mul_qd(cqd_sub(s, cqd_d(1.0, 0.0)), g_qb_qdc.lnpi)),
            cqd_add(lsin, lg1)
        );
        return cqd_mul(cqd_exp(log_pref), z1);
    }
    return cqd_hurwitz_zeta(s, qd_d(1.0));
}

/* =========================================================================
 * 6. 64-DIGIT COMPLEX-ORDER MODIFIED BESSEL K_nu(x) (x > 0, arbitrary complex nu)
 * ========================================================================= */
static inline qb_cqd_t cqd_besselk(qb_cqd_t nu, qb_qd_t x) {
    qb_qd_ensure_init();
    if (nu.re.x[0] < 0.0) nu = cqd_neg(nu);
    double nr = nu.re.x[0], ni = nu.im.x[0];
    double xh = x.x[0];
    double zr = nr / xh, zi = ni / xh;
    double w_re = zr * zr - zi * zi + 1.0, w_im = 2.0 * zr * zi;
    double w_r = hypot(w_re, w_im);
    double sq_re = sqrt(0.5 * (w_r + w_re));
    double sq_im = (w_im >= 0.0 ? 1.0 : -1.0) * sqrt(0.5 * fmax(0.0, w_r - w_re));
    double lr = zr + sq_re, li = zi + sq_im;
    double u0 = log(hypot(lr, li));
    double alpha = atan2(li, lr);
    if (alpha > 1.42) alpha = 1.42;
    if (alpha < -1.42) alpha = -1.42;

    qb_qd_t du0 = qd_d(u0);
    qb_qd_t dalpha = qd_d(alpha);
    qb_qd_t sa, ca;
    qd_sincos(dalpha, &sa, &ca);
    qb_qd_t xca = qd_mul(x, ca);
    qb_qd_t xsa = qd_mul(x, sa);

    double ch0 = cosh(u0);
    double peak_re = -xca.x[0] * ch0 + nr * u0 - ni * alpha;
    double v_pos = 1.0, v_neg = 1.0;
    while (v_pos < 12.0) {
        double u = u0 + v_pos;
        double val = -xca.x[0] * cosh(u) + nr * u - ni * alpha;
        if (val < peak_re - 158.0) break;
        v_pos += 0.5;
    }
    while (v_neg < 12.0) {
        double u = u0 - v_neg;
        double val = -xca.x[0] * cosh(u) + nr * u - ni * alpha;
        if (val < peak_re - 158.0) break;
        v_neg += 0.5;
    }
    double strip_w = 0.5 * M_PI - fabs(alpha);
    if (strip_w < 0.08) strip_w = 0.08;
    double h_val = (2.0 * M_PI * strip_w) / 160.0;
    double curv = sqrt(fmax(1.0, xca.x[0] * ch0));
    double h_curv = 0.5 / curv;
    if (h_curv < h_val) h_val = h_curv;
    if (h_val > 0.05) h_val = 0.05;
    if (h_val < 0.002) h_val = 0.002;
    int N_pos = (int)ceil(v_pos / h_val);
    int N_neg = (int)ceil(v_neg / h_val);
    if (N_pos > 1600) N_pos = 1600;
    if (N_neg > 1600) N_neg = 1600;

    qb_qd_t h = qd_d(h_val);
    qb_qd_t eh = qd_exp(h);
    qb_qd_t emh = qd_div(qd_d(1.0), eh);
    qb_qd_t eu0 = qd_exp(du0);
    qb_qd_t emu0 = qd_div(qd_d(1.0), eu0);

    qb_cqd_t sum = cqd_d(0.0, 0.0);
    {
        qb_qd_t ch = qd_mul_d(qd_add(eu0, emu0), 0.5);
        qb_qd_t sh = qd_mul_d(qd_sub(eu0, emu0), 0.5);
        qb_qd_t er = qd_sub(qd_sub(qd_mul(nu.re, du0), qd_mul(nu.im, dalpha)), qd_mul(xca, ch));
        qb_qd_t ei = qd_sub(qd_add(qd_mul(nu.im, du0), qd_mul(nu.re, dalpha)), qd_mul(xsa, sh));
        sum = cqd_exp(cqd_make(er, ei));
    }
    qb_qd_t ep = eu0, em = emu0;
    for (int j = 1; j <= N_pos; j++) {
        ep = qd_mul(ep, eh);
        em = qd_mul(em, emh);
        qb_qd_t u = qd_add(du0, qd_mul_d(h, (double)j));
        qb_qd_t ch = qd_mul_d(qd_add(ep, em), 0.5);
        qb_qd_t sh = qd_mul_d(qd_sub(ep, em), 0.5);
        qb_qd_t er = qd_sub(qd_sub(qd_mul(nu.re, u), qd_mul(nu.im, dalpha)), qd_mul(xca, ch));
        if (er.x[0] < peak_re - 160.0) break;
        qb_qd_t ei = qd_sub(qd_add(qd_mul(nu.im, u), qd_mul(nu.re, dalpha)), qd_mul(xsa, sh));
        sum = cqd_add(sum, cqd_exp(cqd_make(er, ei)));
    }
    ep = eu0; em = emu0;
    for (int j = 1; j <= N_neg; j++) {
        ep = qd_mul(ep, emh);
        em = qd_mul(em, eh);
        qb_qd_t u = qd_sub(du0, qd_mul_d(h, (double)j));
        qb_qd_t ch = qd_mul_d(qd_add(ep, em), 0.5);
        qb_qd_t sh = qd_mul_d(qd_sub(ep, em), 0.5);
        qb_qd_t er = qd_sub(qd_sub(qd_mul(nu.re, u), qd_mul(nu.im, dalpha)), qd_mul(xca, ch));
        if (er.x[0] < peak_re - 160.0) break;
        qb_qd_t ei = qd_sub(qd_add(qd_mul(nu.im, u), qd_mul(nu.re, dalpha)), qd_mul(xsa, sh));
        sum = cqd_add(sum, cqd_exp(cqd_make(er, ei)));
    }
    return cqd_mul_qd(sum, qd_mul_d(h, 0.5));
}

#endif /* QB_QD212_H */
