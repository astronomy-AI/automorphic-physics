#ifndef QB_COMMON_H
#define QB_COMMON_H

/*
 * qb_common.h — Strict IEEE-754 106-bit Double-Double (dd_t / cdd_t),
 * 64/128-bit modular arithmetic with deterministic Miller-Rabin primality check,
 * and deterministic SplitMix64 RNG for gln_quantum_bootstrap_engine v1.0.1.
 *
 * Compiled with: -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define QB_MAX_THREADS 32

static inline int qb_clamp_threads(int n_threads) {
    if (n_threads < 1) return 1;
    if (n_threads > QB_MAX_THREADS) return QB_MAX_THREADS;
    return n_threads;
}

/* =========================================================================
 * 1. DETERMINISTIC SPLITMIX64, 128-BIT MODULAR ARITHMETIC, & MILLER-RABIN
 * ========================================================================= */
static inline uint64_t qb_splitmix64(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static inline double qb_u01_open(uint64_t *state) {
    /* Strict (0, 1) uniform double with 53-bit resolution */
    uint64_t r = qb_splitmix64(state) >> 11;
    return ((double)r + 0.5) * (1.0 / 9007199254740992.0);
}

static inline uint64_t qb_mod_add(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return (s >= p || s < a) ? (s - p) : s;
}

static inline uint64_t qb_mod_sub(uint64_t a, uint64_t b, uint64_t p) {
    return (a >= b) ? (a - b) : (a + (p - b));
}

static inline uint64_t qb_mod_mul(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)p);
}

static inline uint64_t qb_mod_pow(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t res = 1 % p;
    a %= p;
    while (e > 0) {
        if (e & 1ULL) res = qb_mod_mul(res, a, p);
        a = qb_mod_mul(a, a, p);
        e >>= 1;
    }
    return res;
}

static inline int qb_is_prime_u64(uint64_t n) {
    /* Deterministic 64-bit Miller-Rabin primality test (exact for all n < 2^64). */
    if (n < 2) return 0;
    static const uint64_t small_p[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; i++) {
        if (n == small_p[i]) return 1;
        if (n % small_p[i] == 0) return 0;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) { d >>= 1; s++; }
    for (int i = 0; i < 12; i++) {
        uint64_t a = small_p[i];
        if (a >= n) continue;
        uint64_t x = qb_mod_pow(a, d, n);
        if (x == 1 || x == n - 1) continue;
        int composite = 1;
        for (int r = 1; r < s; r++) {
            x = qb_mod_mul(x, x, n);
            if (x == n - 1) { composite = 0; break; }
        }
        if (composite) return 0;
    }
    return 1;
}

static inline uint64_t qb_mod_inv(uint64_t a, uint64_t p) {
    /* Extended Euclidean inverse mod prime p < 2^62 (assumes 0 < a < p). */
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)p, newr = (int64_t)(a % p);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (t < 0) t += (int64_t)p;
    return (uint64_t)t;
}

/* =========================================================================
 * 2. STRICT 106-BIT DEKKER DOUBLE-DOUBLE (dd_t / cdd_t)
 * ========================================================================= */
typedef struct { double hi, lo; } qb_dd_t;
typedef struct { qb_dd_t re, im; } qb_cdd_t;

static inline qb_dd_t dd_make(double hi, double lo) { qb_dd_t r = {hi, lo}; return r; }
static inline qb_dd_t dd_d(double x) { qb_dd_t r = {x, 0.0}; return r; }

static inline qb_dd_t dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return dd_make(s, e);
}

static inline qb_dd_t dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return dd_make(s, e);
}

static inline qb_dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    return dd_make(p, e);
}

static inline qb_dd_t dd_neg(qb_dd_t a) { return dd_make(-a.hi, -a.lo); }

static inline qb_dd_t dd_abs(qb_dd_t a) {
    return (a.hi < 0.0) ? dd_neg(a) : a;
}

static inline qb_dd_t dd_add(qb_dd_t a, qb_dd_t b) {
    qb_dd_t s = dd_two_sum(a.hi, b.hi);
    qb_dd_t t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline qb_dd_t dd_sub(qb_dd_t a, qb_dd_t b) {
    return dd_add(a, dd_neg(b));
}

static inline qb_dd_t dd_mul(qb_dd_t a, qb_dd_t b) {
    qb_dd_t p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline qb_dd_t dd_mul_d(qb_dd_t a, double b) {
    qb_dd_t p = dd_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline qb_dd_t dd_div(qb_dd_t a, qb_dd_t b) {
    double q1 = a.hi / b.hi;
    qb_dd_t r = dd_sub(a, dd_mul_d(b, q1));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul_d(b, q2));
    double q3 = r.hi / b.hi;
    return dd_add(dd_quick_two_sum(q1, q2), dd_d(q3));
}

static inline qb_dd_t dd_sqrt(qb_dd_t a) {
    if (a.hi <= 0.0) return dd_d(0.0);
    double x = 1.0 / sqrt(a.hi);
    double ax = a.hi * x;
    qb_dd_t r = dd_sub(a, dd_two_prod(ax, ax));
    return dd_quick_two_sum(ax, r.hi * (x * 0.5));
}

static const qb_dd_t QB_DD_PI      = {3.141592653589793115997963468544185161590576171875,   1.22464679914735320717376402945839660462569212467758e-16};
static const qb_dd_t QB_DD_2PI     = {6.28318530717958623199592693708837032318115234375,    2.44929359829470641434752805891679320925138424935516e-16};
static const qb_dd_t QB_DD_PI2     = {1.5707963267948965579989817342720925807952880859375,  6.1232339957367660358688201472919830231284606233879e-17};
static const qb_dd_t QB_DD_LN2     = {0.69314718055994528622676398299518041312694549560547, 2.319046813846299558417771005344545865456632314348e-17};
static const qb_dd_t QB_DD_INV_LN2 = {1.44269504088896338700465094007086008787155151367188, 2.035527374093103269389825838460949326095154872347e-17};
static const qb_dd_t QB_DD_EULER   = {0.5772156649015328655494272425130475312471389770507812, -4.942915152430644867993805570415e-18};
static const qb_dd_t QB_DD_ZETA3   = {1.202056903159594236640828057716134935617446899414062,   4.875891010379531804101164768723e-17};

static inline qb_dd_t dd_exp(qb_dd_t x) {
    if (x.hi < -709.0) return dd_d(0.0);
    if (x.hi > 709.0) return dd_d(INFINITY);
    double k = rint(x.hi * QB_DD_INV_LN2.hi);
    qb_dd_t r = dd_sub(x, dd_mul_d(QB_DD_LN2, k));
    qb_dd_t u = dd_mul_d(r, 1.0 / 64.0);
    qb_dd_t s = dd_d(1.0), term = dd_d(1.0);
    for (int n = 1; n <= 16; n++) {
        term = dd_div(dd_mul(term, u), dd_d((double)n));
        s = dd_add(s, term);
        if (fabs(term.hi) < 1e-34) break;
    }
    for (int i = 0; i < 6; i++) s = dd_mul(s, s);
    return dd_make(ldexp(s.hi, (int)k), ldexp(s.lo, (int)k));
}

static inline qb_dd_t dd_log(qb_dd_t x) {
    if (x.hi <= 0.0) return dd_d(-INFINITY);
    qb_dd_t y = dd_d(log(x.hi));
    for (int it = 0; it < 2; it++) {
        qb_dd_t ex = dd_exp(dd_neg(y));
        qb_dd_t delta = dd_sub(dd_mul(x, ex), dd_d(1.0));
        y = dd_add(y, delta);
    }
    return y;
}

static inline void dd_sincos(qb_dd_t x, qb_dd_t *s_out, qb_dd_t *c_out) {
    double q = rint(x.hi / QB_DD_PI2.hi);
    qb_dd_t r = dd_sub(x, dd_mul_d(QB_DD_PI2, q));
    qb_dd_t u = dd_mul_d(r, 1.0 / 16.0);
    qb_dd_t u2 = dd_mul(u, u);
    qb_dd_t s = u, t = u;
    for (int n = 1; n <= 12; n++) {
        t = dd_neg(dd_div(dd_mul(t, u2), dd_d((double)((2 * n) * (2 * n + 1)))));
        s = dd_add(s, t);
        if (fabs(t.hi) < 1e-34) break;
    }
    qb_dd_t c = dd_sqrt(dd_sub(dd_d(1.0), dd_mul(s, s)));
    for (int i = 0; i < 4; i++) {
        qb_dd_t s2 = dd_mul_d(dd_mul(s, c), 2.0);
        qb_dd_t c2 = dd_sub(dd_mul(c, c), dd_mul(s, s));
        s = s2;
        c = c2;
    }
    long long qi = (long long)q;
    int quad = (int)(qi & 3LL);
    if (quad < 0) quad += 4;
    if (quad == 0) { *s_out = s; *c_out = c; }
    else if (quad == 1) { *s_out = c; *c_out = dd_neg(s); }
    else if (quad == 2) { *s_out = dd_neg(s); *c_out = dd_neg(c); }
    else { *s_out = dd_neg(c); *c_out = s; }
}

static inline qb_dd_t dd_atan2(qb_dd_t y, qb_dd_t x) {
    if (x.hi == 0.0 && y.hi == 0.0) return dd_d(0.0);
    qb_dd_t r = dd_sqrt(dd_add(dd_mul(x, x), dd_mul(y, y)));
    qb_dd_t xx = dd_div(x, r);
    qb_dd_t yy = dd_div(y, r);
    qb_dd_t th = dd_d(atan2(yy.hi, xx.hi));
    for (int it = 0; it < 2; it++) {
        qb_dd_t s, c;
        dd_sincos(th, &s, &c);
        th = dd_add(th, dd_sub(dd_mul(c, yy), dd_mul(s, xx)));
    }
    return th;
}

static inline qb_cdd_t cdd_make(qb_dd_t re, qb_dd_t im) { qb_cdd_t z = {re, im}; return z; }
static inline qb_cdd_t cdd_d(double re, double im) { return cdd_make(dd_d(re), dd_d(im)); }
static inline qb_cdd_t cdd_neg(qb_cdd_t a) { return cdd_make(dd_neg(a.re), dd_neg(a.im)); }
static inline qb_cdd_t cdd_conj(qb_cdd_t a) { return cdd_make(a.re, dd_neg(a.im)); }
static inline qb_cdd_t cdd_add(qb_cdd_t a, qb_cdd_t b) { return cdd_make(dd_add(a.re, b.re), dd_add(a.im, b.im)); }
static inline qb_cdd_t cdd_sub(qb_cdd_t a, qb_cdd_t b) { return cdd_make(dd_sub(a.re, b.re), dd_sub(a.im, b.im)); }
static inline qb_cdd_t cdd_mul(qb_cdd_t a, qb_cdd_t b) {
    return cdd_make(
        dd_sub(dd_mul(a.re, b.re), dd_mul(a.im, b.im)),
        dd_add(dd_mul(a.re, b.im), dd_mul(a.im, b.re))
    );
}
static inline qb_cdd_t cdd_mul_d(qb_cdd_t a, double s) {
    return cdd_make(dd_mul_d(a.re, s), dd_mul_d(a.im, s));
}
static inline qb_cdd_t cdd_mul_dd(qb_cdd_t a, qb_dd_t s) {
    return cdd_make(dd_mul(a.re, s), dd_mul(a.im, s));
}
static inline qb_cdd_t cdd_div(qb_cdd_t a, qb_cdd_t b) {
    qb_dd_t den = dd_add(dd_mul(b.re, b.re), dd_mul(b.im, b.im));
    qb_dd_t nr  = dd_add(dd_mul(a.re, b.re), dd_mul(a.im, b.im));
    qb_dd_t ni  = dd_sub(dd_mul(a.im, b.re), dd_mul(a.re, b.im));
    return cdd_make(dd_div(nr, den), dd_div(ni, den));
}
static inline qb_cdd_t cdd_log(qb_cdd_t z) {
    qb_dd_t r = dd_sqrt(dd_add(dd_mul(z.re, z.re), dd_mul(z.im, z.im)));
    return cdd_make(dd_log(r), dd_atan2(z.im, z.re));
}

/* Shifted-contour 106-bit DD modified Bessel e^{pi R / 2} K_{iR}(x) (x > 0, R >= 0) */
static inline qb_dd_t qb_dd_k_ir_scaled(qb_dd_t R, qb_dd_t x) {
    if (x.hi <= 0.0) return dd_d(0.0);
    double r_hi = fabs(R.hi);
    double x_hi = x.hi;
    double alpha;
    if (r_hi < 1e-12) {
        alpha = 0.0;
    } else {
        double ca_target = (r_hi > x_hi) ? (1.6 / (x_hi + 2.0)) : (0.75 * x_hi / (x_hi + r_hi));
        if (ca_target > 0.92) ca_target = 0.92;
        if (ca_target < 0.06) ca_target = 0.06;
        alpha = acos(ca_target);
        if (alpha > 1.50) alpha = 1.50;
    }
    qb_dd_t dd_alpha = dd_d(alpha);
    qb_dd_t sa, ca;
    dd_sincos(dd_alpha, &sa, &ca);
    qb_dd_t xca = dd_mul(x, ca);
    qb_dd_t xsa = dd_mul(x, sa);
    qb_dd_t shift = dd_mul(dd_sub(QB_DD_PI2, dd_alpha), dd_abs(R));

    double target_ch = (shift.hi + 92.0) / fmax(xca.hi, 1e-12);
    double u_max = (target_ch > 1.0) ? acosh(target_ch) : 1.0;
    if (u_max < 1.5) u_max = 1.5;
    if (u_max > 12.0) u_max = 12.0;

    double strip_w = fmin(0.5 * M_PI - alpha, (alpha > 0.01 ? alpha : 0.5 * M_PI));
    if (strip_w < 0.05) strip_w = 0.05;
    double h_est = (M_PI * strip_w) / 86.0;
    if (r_hi > 1.0) {
        double h_osc = 0.35 / (r_hi + xsa.hi + 1.0);
        if (h_osc < h_est) h_est = h_osc;
    }
    if (h_est > 0.04) h_est = 0.04;
    if (h_est < 0.0012) h_est = 0.0012;
    int N = (int)ceil(u_max / h_est);
    if (N < 80) N = 80;
    if (N > 3200) N = 3200;

    qb_dd_t h = dd_div(dd_d(u_max), dd_d((double)N));
    qb_dd_t eh = dd_exp(h);
    qb_dd_t emh = dd_div(dd_d(1.0), eh);

    qb_dd_t e0 = dd_exp(dd_sub(shift, xca));
    qb_dd_t sum = dd_mul_d(e0, 0.5);
    qb_dd_t ep = dd_d(1.0), em = dd_d(1.0);
    qb_dd_t absR = dd_abs(R);

    for (int j = 1; j <= N; j++) {
        ep = dd_mul(ep, eh);
        em = dd_mul(em, emh);
        qb_dd_t ch = dd_mul_d(dd_add(ep, em), 0.5);
        qb_dd_t sh = dd_mul_d(dd_sub(ep, em), 0.5);
        qb_dd_t expo = dd_sub(shift, dd_mul(xca, ch));
        if (expo.hi < -150.0) break;
        qb_dd_t amp = dd_exp(expo);
        qb_dd_t u = dd_mul_d(h, (double)j);
        qb_dd_t ph = dd_sub(dd_mul(absR, u), dd_mul(xsa, sh));
        qb_dd_t sp, cp;
        dd_sincos(ph, &sp, &cp);
        sum = dd_add(sum, dd_mul(amp, cp));
    }
    return dd_mul(sum, h);
}

#endif /* QB_COMMON_H */
