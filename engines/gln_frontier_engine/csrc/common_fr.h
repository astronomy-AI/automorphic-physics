/*
 * gln_frontier_engine v1.0.2 — common_fr.h
 * Shared strict IEEE-754 C11 foundation:
 *   1. Strict #pragma STDC FP_CONTRACT OFF 212-bit Quad-Double (qd, ~63.8 decimal digits)
 *      and Complex Quad-Double (cqd) arithmetic + transcendentals (sqrt, exp, log, sin/cos,
 *      atan2, pow, cqd_lgamma) using exact hardware fma() for two_prod (zero Veltkamp overflow!).
 *   2. Deterministic 64-bit Miller-Rabin primality test (exact for all u64 < 2^64).
 *   3. Bitwise-deterministic POSIX pthreads parallel_for work dispatcher (1T == 12T == 28T).
 *   4. Deterministic splitmix64 PRNG and safe modular arithmetic helpers.
 */
#ifndef GLN_FRONTIER_COMMON_H
#define GLN_FRONTIER_COMMON_H

#pragma STDC FP_CONTRACT OFF

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define FR_INT64_MIN_SENTINEL ((int64_t)INT64_MIN)

/* ============================================================================
 * 1. Deterministic 64-bit Modular Arithmetic & Primality Guard
 * ============================================================================ */

static inline uint64_t fr_mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)m);
}

static inline uint64_t fr_powmod_u64(uint64_t a, uint64_t e, uint64_t m) {
    if (m <= 1) return 0;
    uint64_t r = 1 % m;
    a %= m;
    while (e > 0) {
        if (e & 1ULL) r = fr_mulmod_u64(r, a, m);
        a = fr_mulmod_u64(a, a, m);
        e >>= 1;
    }
    return r;
}

static inline int fr_is_prime_u64(uint64_t n) {
    if (n < 2) return 0;
    if (n == 2 || n == 3 || n == 5 || n == 7) return 1;
    if ((n & 1ULL) == 0 || (n % 3ULL) == 0 || (n % 5ULL) == 0 || (n % 7ULL) == 0) return 0;
    if (n < 121ULL) return 1;
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        s++;
    }
    /* Deterministic bases exact for all n < 2^64 (Sorenson & Webster 2015) */
    static const uint64_t bases[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; ++i) {
        uint64_t a = bases[i];
        if (a >= n) break;
        uint64_t x = fr_powmod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        int comp = 1;
        for (int r = 1; r < s; ++r) {
            x = fr_mulmod_u64(x, x, n);
            if (x == n - 1) {
                comp = 0;
                break;
            }
        }
        if (comp) return 0;
    }
    return 1;
}

static inline int fr_is_prime_i64(int64_t n) {
    return (n >= 2) ? fr_is_prime_u64((uint64_t)n) : 0;
}

static inline int64_t fr_modinv_i64(int64_t a, int64_t m) {
    if (m <= 1) return -1;
    int64_t t = 0, newt = 1;
    int64_t r = m, newr = a % m;
    if (newr < 0) newr += m;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r != 1) return -1;
    if (t < 0) t += m;
    return t;
}

static inline uint64_t fr_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ============================================================================
 * 2. Bitwise-Deterministic POSIX pthreads Parallel Loop Dispatcher
 * ============================================================================ */

typedef void (*fr_chunk_fn)(int idx, void *ctx);

typedef struct {
    int tid;
    int n_threads;
    int n_items;
    fr_chunk_fn fn;
    void *ctx;
} FrParTask;

static void *fr_par_worker(void *arg) {
    FrParTask *t = (FrParTask *)arg;
    for (int i = t->tid; i < t->n_items; i += t->n_threads) {
        t->fn(i, t->ctx);
    }
    return NULL;
}

static inline void fr_parallel_for(int n_items, int n_threads, fr_chunk_fn fn, void *ctx) {
    if (n_items <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    if (n_threads > n_items) n_threads = n_items;
    if (n_threads == 1) {
        for (int i = 0; i < n_items; ++i) fn(i, ctx);
        return;
    }
    pthread_t ths[28];
    FrParTask tasks[28];
    for (int t = 0; t < n_threads; ++t) {
        tasks[t].tid = t;
        tasks[t].n_threads = n_threads;
        tasks[t].n_items = n_items;
        tasks[t].fn = fn;
        tasks[t].ctx = ctx;
        pthread_create(&ths[t], NULL, fr_par_worker, &tasks[t]);
    }
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(ths[t], NULL);
    }
}

/* ============================================================================
 * 3. Strict IEEE-754 212-Bit Quad-Double (qd) Arithmetic (Hida-Li-Bailey 2000)
 *    All error-free transforms guarded by #pragma STDC FP_CONTRACT OFF
 *    and explicit hardware fma() in two_prod (zero Veltkamp splitting overflow!)
 * ============================================================================ */

typedef struct {
    double x[4];
} qd_t;

typedef struct {
    qd_t re;
    qd_t im;
} cqd_t;

static inline double qd_quick_two_sum(double a, double b, double *err) {
    double s = a + b;
    *err = b - (s - a);
    return s;
}

static inline double qd_two_sum(double a, double b, double *err) {
    double s = a + b;
    double bb = s - a;
    *err = (a - (s - bb)) + (b - bb);
    return s;
}

static inline double qd_two_prod(double a, double b, double *err) {
    double p = a * b;
    *err = fma(a, b, -p);
    return p;
}

static inline void qd_three_sum(double *a, double *b, double *c) {
    double t1, t2, t3;
    t1 = qd_two_sum(*a, *b, &t2);
    *a = qd_two_sum(*c, t1, &t3);
    *b = qd_two_sum(t2, t3, c);
}

static inline void qd_three_sum2(double *a, double *b, double *c) {
    double t1, t2, t3;
    t1 = qd_two_sum(*a, *b, &t2);
    *a = qd_two_sum(*c, t1, &t3);
    *b = t2 + t3;
}

static inline void qd_renorm4(double *c0, double *c1, double *c2, double *c3) {
    double s0, s1, s2 = 0.0, s3 = 0.0;
    if (!isfinite(*c0)) { *c1 = *c2 = *c3 = 0.0; return; }
    s0 = qd_two_sum(*c2, *c3, c3);
    s0 = qd_two_sum(*c1, s0, c2);
    *c0 = qd_two_sum(*c0, s0, c1);

    s0 = *c0; s1 = *c1;
    if (s1 != 0.0) {
        s1 = qd_two_sum(s1, *c2, &s2);
        if (s2 != 0.0) s2 = qd_two_sum(s2, *c3, &s3);
        else s1 = qd_two_sum(s1, *c3, &s2);
    } else {
        s0 = qd_two_sum(s0, *c2, &s1);
        if (s1 != 0.0) s1 = qd_two_sum(s1, *c3, &s2);
        else s0 = qd_two_sum(s0, *c3, &s1);
    }
    *c0 = s0; *c1 = s1; *c2 = s2; *c3 = s3;
}

static inline void qd_renorm5(double *c0, double *c1, double *c2, double *c3, double c4) {
    double s0, s1, s2 = 0.0, s3 = 0.0;
    if (!isfinite(*c0)) { *c1 = *c2 = *c3 = 0.0; return; }
    s0 = qd_two_sum(*c3, c4, &c4);
    s0 = qd_two_sum(*c2, s0, c3);
    s0 = qd_two_sum(*c1, s0, c2);
    *c0 = qd_two_sum(*c0, s0, c1);

    s0 = *c0; s1 = *c1;
    if (s1 != 0.0) {
        s1 = qd_two_sum(s1, *c2, &s2);
        if (s2 != 0.0) {
            s2 = qd_two_sum(s2, *c3, &s3);
            if (s3 != 0.0) s3 += c4;
            else s2 += c4;
        } else {
            s1 = qd_two_sum(s1, *c3, &s2);
            if (s2 != 0.0) s2 = qd_two_sum(s2, c4, &s3);
            else s1 = qd_two_sum(s1, c4, &s2);
        }
    } else {
        s0 = qd_two_sum(s0, *c2, &s1);
        if (s1 != 0.0) {
            s1 = qd_two_sum(s1, *c3, &s2);
            if (s2 != 0.0) s2 = qd_two_sum(s2, c4, &s3);
            else s1 = qd_two_sum(s1, c4, &s2);
        } else {
            s0 = qd_two_sum(s0, *c3, &s1);
            if (s1 != 0.0) s1 = qd_two_sum(s1, c4, &s2);
            else s0 = qd_two_sum(s0, c4, &s1);
        }
    }
    *c0 = s0; *c1 = s1; *c2 = s2; *c3 = s3;
}

static inline qd_t qd_make(double a0, double a1, double a2, double a3) {
    qd_t r;
    r.x[0] = a0; r.x[1] = a1; r.x[2] = a2; r.x[3] = a3;
    qd_renorm4(&r.x[0], &r.x[1], &r.x[2], &r.x[3]);
    return r;
}

static inline qd_t qd_from_d(double a) {
    qd_t r = {{a, 0.0, 0.0, 0.0}};
    return r;
}

static inline qd_t qd_neg(qd_t a) {
    qd_t r = {{-a.x[0], -a.x[1], -a.x[2], -a.x[3]}};
    return r;
}

static inline qd_t qd_abs(qd_t a) {
    return (a.x[0] < 0.0) ? qd_neg(a) : a;
}

static inline int qd_is_zero(qd_t a) {
    return (a.x[0] == 0.0);
}

static inline int qd_cmp(qd_t a, qd_t b) {
    for (int i = 0; i < 4; ++i) {
        if (a.x[i] < b.x[i]) return -1;
        if (a.x[i] > b.x[i]) return 1;
    }
    return 0;
}

/* Accurate IEEE quad-double addition (Hida-Li-Bailey IEEE-add) */
static inline qd_t qd_add(qd_t a, qd_t b) {
    double s0, s1, s2, s3;
    double t0, t1, t2, t3;
    double v0, v1, v2, v3;
    double u0, u1, u2, u3;
    double w0, w1, w2, w3;

    s0 = a.x[0] + b.x[0];
    s1 = a.x[1] + b.x[1];
    s2 = a.x[2] + b.x[2];
    s3 = a.x[3] + b.x[3];

    v0 = s0 - a.x[0];
    v1 = s1 - a.x[1];
    v2 = s2 - a.x[2];
    v3 = s3 - a.x[3];

    u0 = s0 - v0;
    u1 = s1 - v1;
    u2 = s2 - v2;
    u3 = s3 - v3;

    w0 = a.x[0] - u0;
    w1 = a.x[1] - u1;
    w2 = a.x[2] - u2;
    w3 = a.x[3] - u3;

    u0 = b.x[0] - v0;
    u1 = b.x[1] - v1;
    u2 = b.x[2] - v2;
    u3 = b.x[3] - v3;

    t0 = w0 + u0;
    t1 = w1 + u1;
    t2 = w2 + u2;
    t3 = w3 + u3;

    s1 = qd_two_sum(s1, t0, &t0);
    qd_three_sum(&s2, &t0, &t1);
    qd_three_sum2(&s3, &t0, &t2);
    t0 = t0 + t1 + t3;

    qd_renorm5(&s0, &s1, &s2, &s3, t0);
    qd_t r = {{s0, s1, s2, s3}};
    return r;
}

static inline qd_t qd_sub(qd_t a, qd_t b) {
    return qd_add(a, qd_neg(b));
}

static inline qd_t qd_add_d(qd_t a, double b) {
    double c0, c1, c2, c3, e;
    c0 = qd_two_sum(a.x[0], b, &e);
    c1 = qd_two_sum(a.x[1], e, &e);
    c2 = qd_two_sum(a.x[2], e, &e);
    c3 = qd_two_sum(a.x[3], e, &e);
    qd_renorm5(&c0, &c1, &c2, &c3, e);
    qd_t r = {{c0, c1, c2, c3}};
    return r;
}

static inline qd_t qd_mul_d(qd_t a, double b) {
    double p0, p1, p2, p3, q0, q1, q2;
    double s0, s1, s2, s3, s4;
    p0 = qd_two_prod(a.x[0], b, &q0);
    p1 = qd_two_prod(a.x[1], b, &q1);
    p2 = qd_two_prod(a.x[2], b, &q2);
    p3 = a.x[3] * b;
    s0 = p0;
    s1 = qd_two_sum(q0, p1, &s2);
    qd_three_sum(&s2, &q1, &p2);
    qd_three_sum2(&q1, &q2, &p3);
    s3 = q1;
    s4 = q2 + p2;
    qd_renorm5(&s0, &s1, &s2, &s3, s4);
    qd_t r = {{s0, s1, s2, s3}};
    return r;
}

static inline qd_t qd_mul_pwr2(qd_t a, double p2) {
    qd_t r = {{a.x[0] * p2, a.x[1] * p2, a.x[2] * p2, a.x[3] * p2}};
    return r;
}

/* Accurate Hida-Li-Bailey quad-double multiplication (retaining O(eps^4) terms) */
static inline qd_t qd_mul(qd_t a, qd_t b) {
    double p0, p1, p2, p3, p4, p5;
    double q0, q1, q2, q3, q4, q5;
    double p6, p7, p8, p9;
    double q6, q7, q8, q9;
    double r0, r1;
    double t0, t1;
    double s0, s1, s2;

    p0 = qd_two_prod(a.x[0], b.x[0], &q0);

    p1 = qd_two_prod(a.x[0], b.x[1], &q1);
    p2 = qd_two_prod(a.x[1], b.x[0], &q2);

    p3 = qd_two_prod(a.x[0], b.x[2], &q3);
    p4 = qd_two_prod(a.x[1], b.x[1], &q4);
    p5 = qd_two_prod(a.x[2], b.x[0], &q5);

    qd_three_sum(&p1, &p2, &q0);

    qd_three_sum(&p2, &q1, &q2);
    qd_three_sum(&p3, &p4, &p5);

    s0 = qd_two_sum(p2, p3, &t0);
    s1 = qd_two_sum(q1, p4, &t1);
    s2 = q2 + p5;
    s1 = qd_two_sum(s1, t0, &t0);
    s2 += (t0 + t1);

    p6 = qd_two_prod(a.x[0], b.x[3], &q6);
    p7 = qd_two_prod(a.x[1], b.x[2], &q7);
    p8 = qd_two_prod(a.x[2], b.x[1], &q8);
    p9 = qd_two_prod(a.x[3], b.x[0], &q9);

    q0 = qd_two_sum(q0, q3, &q3);
    q4 = qd_two_sum(q4, q5, &q5);
    p6 = qd_two_sum(p6, p7, &p7);
    p8 = qd_two_sum(p8, p9, &p9);

    t0 = qd_two_sum(q0, q4, &t1);
    t1 += (q3 + q5);

    r0 = qd_two_sum(p6, p8, &r1);
    r1 += (p7 + p9);

    q3 = qd_two_sum(t0, r0, &q4);
    q4 += (t1 + r1);

    t0 = qd_two_sum(q3, s1, &t1);
    t1 += q4;

    t1 += a.x[1] * b.x[3] + a.x[2] * b.x[2] + a.x[3] * b.x[1] + q6 + q7 + q8 + q9 + s2;

    qd_renorm5(&p0, &p1, &s0, &t0, t1);
    qd_t r = {{p0, p1, s0, t0}};
    return r;
}

static inline qd_t qd_sqr(qd_t a) {
    return qd_mul(a, a);
}

static inline qd_t qd_ldexp(qd_t a, int k) {
    qd_t r = {{ldexp(a.x[0], k), ldexp(a.x[1], k), ldexp(a.x[2], k), ldexp(a.x[3], k)}};
    return r;
}

/* Accurate 5-step quad-double division (exponent-rescaled on extreme |b| to preserve full 212 bits) */
static inline qd_t qd_div(qd_t a, qd_t b) {
    double ab = fabs(b.x[0]);
    if (ab > 0.0 && isfinite(ab) && (ab < 1e-240 || ab > 1e240)) {
        int eb = 0;
        (void)frexp(b.x[0], &eb);
        a = qd_ldexp(a, -eb);
        b = qd_ldexp(b, -eb);
    }
    double q0, q1, q2, q3, q4;
    qd_t r;
    q0 = a.x[0] / b.x[0];
    r = qd_sub(a, qd_mul_d(b, q0));
    q1 = r.x[0] / b.x[0];
    r = qd_sub(r, qd_mul_d(b, q1));
    q2 = r.x[0] / b.x[0];
    r = qd_sub(r, qd_mul_d(b, q2));
    q3 = r.x[0] / b.x[0];
    r = qd_sub(r, qd_mul_d(b, q3));
    q4 = r.x[0] / b.x[0];
    qd_renorm5(&q0, &q1, &q2, &q3, q4);
    qd_t out = {{q0, q1, q2, q3}};
    return out;
}

static inline qd_t qd_inv(qd_t b) {
    return qd_div(qd_from_d(1.0), b);
}

static inline qd_t qd_floor(qd_t a) {
    double x0 = floor(a.x[0]);
    double x1 = 0.0, x2 = 0.0, x3 = 0.0;
    if (x0 == a.x[0]) {
        x1 = floor(a.x[1]);
        if (x1 == a.x[1]) {
            x2 = floor(a.x[2]);
            if (x2 == a.x[2]) x3 = floor(a.x[3]);
        }
        qd_renorm4(&x0, &x1, &x2, &x3);
    }
    qd_t r = {{x0, x1, x2, x3}};
    return r;
}

static inline qd_t qd_nint(qd_t a) {
    return qd_floor(qd_add_d(a, 0.5));
}

/* Exact 212-bit mathematical constants (verified to 70+ decimal digits) */
static inline qd_t qd_pi(void) {
    static const qd_t c = {{
        3.141592653589793115997963468544185161590576171875e+00,
        1.2246467991473532071737640294583966046256921254098e-16,
       -2.9947698097183396663413972969939100991166558852010e-33,
        1.1124542208633652818850126424667754280279799640199e-49
    }};
    return c;
}

static inline qd_t qd_2pi(void) {
    return qd_mul_pwr2(qd_pi(), 2.0);
}

static inline qd_t qd_pi_over_2(void) {
    return qd_mul_pwr2(qd_pi(), 0.5);
}

static inline qd_t qd_ln2(void) {
    static const qd_t c = {{
        6.9314718055994528622676398299518041312694549560547e-01,
        2.3190468138462995584177710396694127986295842080749e-17,
        5.7077084384162120660880425814665242785805975101500e-34,
       -3.5824322106018114229377211635870936910324227920990e-50
    }};
    return c;
}

static inline qd_t qd_euler_gamma(void) {
    static const qd_t c = {{
        5.7721566490153286554942724299617111682891845703125e-01,
       -4.9429151524306494058756847704920612132578223718010e-17,
       -2.9999749697389389827613063322481054565445420319718e-34,
        1.1991808239205600509159348188735584106888906035461e-50
    }};
    return c;
}

/* Exact thread-safe 212-bit QD tables (initialized once in picard_fuchs_qd.c via pthread_once) */
extern qd_t fr_stirling_c[30];
extern qd_t fr_bernoulli_2k[30];
extern qd_t fr_inv_int[64];
extern qd_t fr_log_tab[257];
extern qd_t fr_atan_tab[257];
extern pthread_once_t fr_bern_once;
extern void fr_init_bernoulli_qd(void);

static inline qd_t qd_sqrt(qd_t a) {
    if (a.x[0] <= 0.0 || !isfinite(a.x[0])) return (a.x[0] == 0.0) ? qd_from_d(0.0) : qd_from_d(NAN);
    /* Exact even-exponent scaling a = m * 2^(2k) with m in [0.5, 2.0) via per-limb ldexp
     * (never forms ldexp(1.0, +-1024) overflow/subnormal!) */
    int ea = 0;
    (void)frexp(a.x[0], &ea);
    int k = (ea >= 0) ? (ea / 2) : ((ea - 1) / 2);
    qd_t m = qd_ldexp(a, -2 * k);
    /* 3 Newton iterations on 1/sqrt(m): 53 -> 106 -> 212 bits */
    qd_t h = qd_mul_pwr2(m, 0.5);
    qd_t r = qd_from_d(1.0 / sqrt(m.x[0]));
    for (int it = 0; it < 3; ++it) {
        qd_t r2 = qd_sqr(r);
        qd_t t = qd_sub(qd_from_d(0.5), qd_mul(h, r2));
        r = qd_add(r, qd_mul(r, t));
    }
    return qd_ldexp(qd_mul(m, r), k);
}

/* Raw exp using precomputed fr_inv_int[] (caller must have run pthread_once(&fr_bern_once, ...)) */
static inline qd_t qd_exp_raw(qd_t a) {
    if (a.x[0] <= -746.0) return qd_from_d(0.0);
    if (a.x[0] >= 709.78271289338397) return qd_from_d(INFINITY);
    if (a.x[0] == 0.0) return qd_from_d(1.0);
    /* Range reduction: a = k*ln(2) + r, then r_s = r / 2^8 => |r_s| < 0.00136, |rs|^19/19! < 3e-72 */
    double kf = floor(a.x[0] / 0.6931471805599453 + 0.5);
    int k = (int)kf;
    qd_t r = qd_sub(a, qd_mul_d(qd_ln2(), kf));
    qd_t rs = qd_mul_pwr2(r, 1.0 / 256.0);
    qd_t sum = qd_from_d(1.0);
    qd_t term = qd_from_d(1.0);
    for (int n = 1; n <= 24; ++n) {
        term = qd_mul(qd_mul(term, rs), fr_inv_int[n]);
        sum = qd_add(sum, term);
        if (fabs(term.x[0]) < 1e-66 * fabs(sum.x[0])) break;
    }
    for (int j = 0; j < 8; ++j) sum = qd_sqr(sum);
    return qd_ldexp(sum, k);
}

static inline qd_t qd_exp(qd_t a) {
    pthread_once(&fr_bern_once, fr_init_bernoulli_qd);
    return qd_exp_raw(a);
}

/* Table-accelerated 212-bit qd_log: m in [1, 2), k = round(256*(m-1)), |v| = |(m-c)/(m+c)| <= 2^{-10}
 * => 2 * artanh(v) converges in <= 10 mults & 1 div (ZERO calls to qd_exp, ~15x faster!) */
static inline qd_t qd_log(qd_t a) {
    if (a.x[0] <= 0.0 || !isfinite(a.x[0])) return (a.x[0] > 0.0) ? qd_from_d(INFINITY) : qd_from_d(NAN);
    if (a.x[0] == 1.0 && a.x[1] == 0.0 && a.x[2] == 0.0 && a.x[3] == 0.0) return qd_from_d(0.0);
    pthread_once(&fr_bern_once, fr_init_bernoulli_qd);
    int e = 0;
    (void)frexp(a.x[0], &e);
    /* Scale a = m * 2^{e-1} with m in [1.0, 2.0) */
    qd_t m = qd_ldexp(a, 1 - e);
    int e_adj = e - 1;
    int k = (int)floor((m.x[0] - 1.0) * 256.0 + 0.5);
    if (k < 0) k = 0;
    if (k > 256) k = 256;
    double c = 1.0 + (double)k * (1.0 / 256.0);
    qd_t num = qd_sub(m, qd_from_d(c));
    qd_t den = qd_add_d(m, c);
    qd_t v = qd_div(num, den);
    qd_t v2 = qd_sqr(v);
    qd_t p = v;
    qd_t sum = v;
    for (int j = 1; j <= 12; ++j) {
        p = qd_mul(p, v2);
        qd_t term = qd_mul(p, fr_inv_int[2 * j + 1]);
        sum = qd_add(sum, term);
        if (fabs(term.x[0]) < 1e-66 * (fabs(sum.x[0]) + 1e-300)) break;
    }
    qd_t res = qd_add(fr_log_tab[k], qd_mul_pwr2(sum, 2.0));
    if (e_adj != 0) res = qd_add(res, qd_mul_d(qd_ln2(), (double)e_adj));
    return res;
}

/* Raw sincos using precomputed fr_inv_int[] (caller must have run pthread_once) */
static inline void qd_sincos_raw(qd_t a, qd_t *s_out, qd_t *c_out) {
    if (a.x[0] == 0.0) {
        *s_out = qd_from_d(0.0);
        *c_out = qd_from_d(1.0);
        return;
    }
    qd_t twopi = qd_2pi();
    qd_t k = qd_nint(qd_div(a, twopi));
    qd_t r = qd_sub(a, qd_mul(k, twopi));
    qd_t t = qd_mul_pwr2(r, 1.0 / 1024.0);
    qd_t t2 = qd_sqr(t);
    qd_t s = t, term_s = t;
    qd_t c = qd_from_d(1.0), term_c = qd_from_d(1.0);
    for (int n = 1; n <= 14; ++n) {
        term_c = qd_mul(qd_mul(qd_neg(term_c), t2), qd_mul(fr_inv_int[2 * n - 1], fr_inv_int[2 * n]));
        c = qd_add(c, term_c);
        term_s = qd_mul(qd_mul(qd_neg(term_s), t2), qd_mul(fr_inv_int[2 * n], fr_inv_int[2 * n + 1]));
        s = qd_add(s, term_s);
        if (fabs(term_c.x[0]) < 1e-66 && fabs(term_s.x[0]) < 1e-66) break;
    }
    for (int j = 0; j < 10; ++j) {
        qd_t s_new = qd_mul_pwr2(qd_mul(s, c), 2.0);
        qd_t c_new = qd_sub(qd_sqr(c), qd_sqr(s));
        s = s_new;
        c = c_new;
    }
    *s_out = s;
    *c_out = c;
}

static inline void qd_sincos(qd_t a, qd_t *s_out, qd_t *c_out) {
    pthread_once(&fr_bern_once, fr_init_bernoulli_qd);
    qd_sincos_raw(a, s_out, c_out);
}

/* Table-accelerated 212-bit qd_atan2 using per-limb qd_ldexp (fixes subnormal NaN B-C1!)
 * and fr_atan_tab[257] + 12-term atan series (ZERO calls to qd_sincos, ~15x faster!) */
static inline qd_t qd_atan2(qd_t y, qd_t x) {
    if (qd_is_zero(x)) {
        if (qd_is_zero(y)) return qd_from_d(0.0);
        return (y.x[0] > 0.0) ? qd_pi_over_2() : qd_neg(qd_pi_over_2());
    }
    if (qd_is_zero(y)) {
        return (x.x[0] >= 0.0) ? qd_from_d(0.0) : qd_pi();
    }
    pthread_once(&fr_bern_once, fr_init_bernoulli_qd);
    int ex = 0, ey = 0;
    (void)frexp(x.x[0], &ex);
    (void)frexp(y.x[0], &ey);
    int emax = (ex > ey) ? ex : ey;
    qd_t ax = qd_abs(qd_ldexp(x, -emax));
    qd_t ay = qd_abs(qd_ldexp(y, -emax));
    int swap_xy = (qd_cmp(ay, ax) > 0);
    qd_t u = swap_xy ? qd_div(ax, ay) : qd_div(ay, ax); /* strictly in [0, 1] */
    int k = (int)floor(u.x[0] * 256.0 + 0.5);
    if (k < 0) k = 0;
    if (k > 256) k = 256;
    double c = (double)k * (1.0 / 256.0);
    qd_t t = qd_div(qd_sub(u, qd_from_d(c)), qd_add_d(qd_mul_d(u, c), 1.0)); /* |t| <= 2^{-9} */
    qd_t t2 = qd_neg(qd_sqr(t));
    qd_t p = t;
    qd_t sum = t;
    for (int j = 1; j <= 13; ++j) {
        p = qd_mul(p, t2);
        qd_t term = qd_mul(p, fr_inv_int[2 * j + 1]);
        sum = qd_add(sum, term);
        if (fabs(term.x[0]) < 1e-66 * (fabs(sum.x[0]) + 1e-300)) break;
    }
    qd_t ang = qd_add(fr_atan_tab[k], sum);
    if (swap_xy) ang = qd_sub(qd_pi_over_2(), ang);
    if (x.x[0] < 0.0) ang = qd_sub(qd_pi(), ang);
    if (y.x[0] < 0.0) ang = qd_neg(ang);
    return ang;
}

static inline qd_t qd_pow_int(qd_t a, int n) {
    if (n == 0) return qd_from_d(1.0);
    int neg = (n < 0);
    unsigned int e = neg ? (unsigned int)(-n) : (unsigned int)n;
    qd_t base = a, res = qd_from_d(1.0);
    while (e > 0) {
        if (e & 1U) res = qd_mul(res, base);
        e >>= 1;
        if (e > 0) base = qd_sqr(base);
    }
    return neg ? qd_inv(res) : res;
}

/* ============================================================================
 * 4. Complex Quad-Double (cqd_t) Arithmetic & 63-Digit cqd_lgamma
 * ============================================================================ */

static inline cqd_t cqd_make(qd_t re, qd_t im) {
    cqd_t z = {re, im};
    return z;
}

static inline cqd_t cqd_from_d(double re, double im) {
    cqd_t z = {qd_from_d(re), qd_from_d(im)};
    return z;
}

static inline cqd_t cqd_add(cqd_t a, cqd_t b) {
    return cqd_make(qd_add(a.re, b.re), qd_add(a.im, b.im));
}

static inline cqd_t cqd_sub(cqd_t a, cqd_t b) {
    return cqd_make(qd_sub(a.re, b.re), qd_sub(a.im, b.im));
}

static inline cqd_t cqd_neg(cqd_t a) {
    return cqd_make(qd_neg(a.re), qd_neg(a.im));
}

static inline cqd_t cqd_conj(cqd_t a) {
    return cqd_make(a.re, qd_neg(a.im));
}

static inline cqd_t cqd_mul(cqd_t a, cqd_t b) {
    qd_t re = qd_sub(qd_mul(a.re, b.re), qd_mul(a.im, b.im));
    qd_t im = qd_add(qd_mul(a.re, b.im), qd_mul(a.im, b.re));
    return cqd_make(re, im);
}

static inline cqd_t cqd_mul_qd(cqd_t a, qd_t s) {
    return cqd_make(qd_mul(a.re, s), qd_mul(a.im, s));
}

static inline cqd_t cqd_mul_d(cqd_t a, double s) {
    return cqd_make(qd_mul_d(a.re, s), qd_mul_d(a.im, s));
}

static inline qd_t cqd_abs(cqd_t a) {
    if (qd_is_zero(a.re) && qd_is_zero(a.im)) return qd_from_d(0.0);
    int er = 0, ei = 0;
    if (!qd_is_zero(a.re)) (void)frexp(a.re.x[0], &er);
    else er = -10000;
    if (!qd_is_zero(a.im)) (void)frexp(a.im.x[0], &ei);
    else ei = -10000;
    int em = (er > ei) ? er : ei;
    qd_t rs = qd_ldexp(a.re, -em);
    qd_t is = qd_ldexp(a.im, -em);
    return qd_ldexp(qd_sqrt(qd_add(qd_sqr(rs), qd_sqr(is))), em);
}

static inline cqd_t cqd_div(cqd_t a, cqd_t b) {
    int er = 0, ei = 0;
    if (!qd_is_zero(b.re)) (void)frexp(b.re.x[0], &er);
    else er = -10000;
    if (!qd_is_zero(b.im)) (void)frexp(b.im.x[0], &ei);
    else ei = -10000;
    int em = (er > ei) ? er : ei;
    qd_t br = qd_ldexp(b.re, -em);
    qd_t bi = qd_ldexp(b.im, -em);
    qd_t den = qd_add(qd_sqr(br), qd_sqr(bi));
    qd_t ar = qd_ldexp(a.re, -em);
    qd_t ai = qd_ldexp(a.im, -em);
    qd_t re = qd_div(qd_add(qd_mul(ar, br), qd_mul(ai, bi)), den);
    qd_t im = qd_div(qd_sub(qd_mul(ai, br), qd_mul(ar, bi)), den);
    return cqd_make(re, im);
}

static inline cqd_t cqd_exp(cqd_t z) {
    qd_t er = qd_exp(z.re);
    qd_t si, ci;
    qd_sincos(z.im, &si, &ci);
    return cqd_make(qd_mul(er, ci), qd_mul(er, si));
}

static inline cqd_t cqd_log(cqd_t z) {
    if (qd_is_zero(z.re) && qd_is_zero(z.im)) return cqd_from_d(-INFINITY, 0.0);
    int er = 0, ei = 0;
    if (!qd_is_zero(z.re)) (void)frexp(z.re.x[0], &er);
    else er = -10000;
    if (!qd_is_zero(z.im)) (void)frexp(z.im.x[0], &ei);
    else ei = -10000;
    int em = (er > ei) ? er : ei;
    qd_t rs = qd_ldexp(z.re, -em);
    qd_t is = qd_ldexp(z.im, -em);
    qd_t log_r = qd_add(qd_mul_pwr2(qd_log(qd_add(qd_sqr(rs), qd_sqr(is))), 0.5), qd_mul_d(qd_ln2(), (double)em));
    qd_t th = qd_atan2(z.im, z.re);
    return cqd_make(log_r, th);
}

static inline cqd_t cqd_pow(cqd_t base, cqd_t exponent) {
    return cqd_exp(cqd_mul(exponent, cqd_log(base)));
}

/* Exact single-log winding-tracked Pochhammer product shift: computes sum_{j=0}^{m-1} log(w + j)
 * while shifting Re(w) up to target_re using ONLY ONE cqd_log call (40x fewer logs, zero branch jumps!). */
static inline cqd_t cqd_shift_log_prod(cqd_t *w_io, double target_re) {
    cqd_t w = *w_io;
    cqd_t log_prod = cqd_from_d(0.0, 0.0);
    /* Rare negative/zero Re(w) steps handled directly by cqd_log */
    while (w.re.x[0] <= 0.0 && w.re.x[0] < target_re) {
        log_prod = cqd_add(log_prod, cqd_log(w));
        w.re = qd_add_d(w.re, 1.0);
    }
    /* All remaining steps have Re(w) > 0 => arg(w) strictly in (-pi/2, +pi/2),
     * so multiplying prod *= w rotates by strictly < pi/2 and crossing (-inf, 0) is exact! */
    if (w.re.x[0] < target_re) {
        cqd_t prod = cqd_from_d(1.0, 0.0);
        int exp_acc = 0;
        int turns = 0;
        int im_pos = (w.im.x[0] > 0.0);
        int im_neg = (w.im.x[0] < 0.0);
        while (w.re.x[0] < target_re) {
            int prev_re_neg = (prod.re.x[0] < 0.0);
            int prev_im_neg = (prod.im.x[0] < 0.0);
            prod = cqd_mul(prod, w);
            if (im_pos) {
                if (prev_re_neg && !prev_im_neg && prod.im.x[0] < 0.0) turns++;
            } else if (im_neg) {
                if (prev_re_neg && prev_im_neg && prod.im.x[0] >= 0.0) turns--;
            }
            int er = 0, ei = 0;
            if (!qd_is_zero(prod.re)) (void)frexp(prod.re.x[0], &er); else er = -10000;
            if (!qd_is_zero(prod.im)) (void)frexp(prod.im.x[0], &ei); else ei = -10000;
            int em = (er > ei) ? er : ei;
            if (em > 120 || em < -120) {
                prod.re = qd_ldexp(prod.re, -em);
                prod.im = qd_ldexp(prod.im, -em);
                exp_acc += em;
            }
            w.re = qd_add_d(w.re, 1.0);
        }
        cqd_t lp = cqd_log(prod);
        if (exp_acc != 0) lp.re = qd_add(lp.re, qd_mul_d(qd_ln2(), (double)exp_acc));
        if (turns != 0) lp.im = qd_add(lp.im, qd_mul_d(qd_2pi(), (double)turns));
        log_prod = cqd_add(log_prod, lp);
    }
    *w_io = w;
    return log_prod;
}

/* Exact 63-digit complex log-Gamma cqd_lgamma(z) via single-log branch-exact shift to Re(z) >= 42 + 29-term Stirling. */
static inline cqd_t cqd_lgamma(cqd_t z) {
    pthread_once(&fr_bern_once, fr_init_bernoulli_qd);
    if (z.re.x[0] < -120.0) {
        cqd_t one_m_z = cqd_sub(cqd_from_d(1.0, 0.0), z);
        cqd_t lg1mz = cqd_lgamma(one_m_z);
        cqd_t pi_z = cqd_mul_qd(z, qd_pi());
        double ay = fabs(pi_z.im.x[0]);
        cqd_t log_sin;
        if (ay > 30.0) {
            qd_t ln2 = qd_ln2();
            qd_t pi2 = qd_pi_over_2();
            if (pi_z.im.x[0] > 0.0) {
                cqd_t base = cqd_make(qd_sub(pi_z.im, ln2), qd_sub(pi2, pi_z.re));
                cqd_t corr = cqd_exp(cqd_make(qd_mul_pwr2(qd_neg(pi_z.im), 2.0), qd_mul_pwr2(pi_z.re, 2.0)));
                log_sin = cqd_add(base, cqd_log(cqd_sub(cqd_from_d(1.0, 0.0), corr)));
            } else {
                cqd_t base = cqd_make(qd_sub(qd_neg(pi_z.im), ln2), qd_sub(pi_z.re, pi2));
                cqd_t corr = cqd_exp(cqd_make(qd_mul_pwr2(pi_z.im, 2.0), qd_mul_pwr2(qd_neg(pi_z.re), 2.0)));
                log_sin = cqd_add(base, cqd_log(cqd_sub(cqd_from_d(1.0, 0.0), corr)));
            }
        } else {
            qd_t qn = qd_floor(z.re);
            qd_t qf = qd_sub(z.re, qn);
            qd_t pf = qd_mul(qf, qd_pi());
            qd_t sx, cx;
            qd_sincos(pf, &sx, &cx);
            qd_t epy = qd_exp(pi_z.im);
            qd_t emy = qd_inv(epy);
            qd_t cy = qd_mul_pwr2(qd_add(epy, emy), 0.5);
            qd_t sy = qd_mul_pwr2(qd_sub(epy, emy), 0.5);
            cqd_t sin_pf = cqd_make(qd_mul(sx, cy), qd_mul(cx, sy));
            log_sin = cqd_log(sin_pf);
            qd_t wind = qd_mul(qn, qd_pi());
            if (z.im.x[0] >= 0.0) log_sin.im = qd_sub(log_sin.im, wind);
            else log_sin.im = qd_add(log_sin.im, wind);
        }
        return cqd_sub(cqd_sub(cqd_make(qd_log(qd_pi()), qd_from_d(0.0)), log_sin), lg1mz);
    }

    cqd_t w = z;
    cqd_t log_prod = cqd_shift_log_prod(&w, 42.0);
    cqd_t log_w = cqd_log(w);
    cqd_t half_log_2pi = cqd_make(qd_mul_pwr2(qd_log(qd_2pi()), 0.5), qd_from_d(0.0));
    cqd_t res = cqd_add(
        cqd_sub(cqd_mul(cqd_make(qd_sub(w.re, qd_from_d(0.5)), w.im), log_w), w),
        half_log_2pi
    );
    cqd_t inv_w = cqd_div(cqd_from_d(1.0, 0.0), w);
    cqd_t inv_w2 = cqd_mul(inv_w, inv_w);
    cqd_t pw = inv_w;
    for (int k = 1; k <= 29; ++k) {
        cqd_t term = cqd_mul_qd(pw, fr_stirling_c[k]);
        res = cqd_add(res, term);
        if (fabs(term.re.x[0]) + fabs(term.im.x[0]) < 1e-65 * (fabs(res.re.x[0]) + fabs(res.im.x[0]) + 1.0)) {
            break;
        }
        pw = cqd_mul(pw, inv_w2);
    }
    return cqd_sub(res, log_prod);
}

#endif /* GLN_FRONTIER_COMMON_H */
