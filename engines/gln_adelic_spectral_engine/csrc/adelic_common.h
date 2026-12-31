/*
 * adelic_common.h — Strict IEEE-754 C11 shared utilities for gln_adelic_spectral_engine (gln_adelic_spectral_engine).
 * Compile with: -O3 -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
 */
#ifndef ADELIC_COMMON_H
#define ADELIC_COMMON_H

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

static inline int adelic_clamp_threads(int n_threads, int n_items) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    if (n_items > 0 && n_threads > n_items) n_threads = n_items;
    return n_threads;
}

/* =========================================================================
 * 106-bit Double-Double Arithmetic (exact under -fno-fast-math -ffp-contract=off)
 * ========================================================================= */
typedef struct {
    double hi;
    double lo;
} dd_t;

static inline dd_t dd_make(double x) {
    dd_t r = {x, 0.0};
    return r;
}

static inline dd_t dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    dd_t r = {s, e};
    return r;
}

static inline dd_t dd_two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    double e = (a - (s - bb)) + (b - bb);
    dd_t r = {s, e};
    return r;
}

static inline void dd_split(double a, double *hi, double *lo) {
    /* Veltkamp split: 2^27 + 1 = 134217729.0 */
    const double splitter = 134217729.0;
    double t = splitter * a;
    double h = t - (t - a);
    *hi = h;
    *lo = a - h;
}

static inline dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double a_hi, a_lo, b_hi, b_lo;
    dd_split(a, &a_hi, &a_lo);
    dd_split(b, &b_hi, &b_lo);
    double e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    dd_t r = {p, e};
    return r;
}

static inline dd_t dd_add(dd_t a, dd_t b) {
    dd_t s = dd_two_sum(a.hi, b.hi);
    dd_t t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline dd_t dd_sub(dd_t a, dd_t b) {
    dd_t nb = {-b.hi, -b.lo};
    return dd_add(a, nb);
}

static inline dd_t dd_mul(dd_t a, dd_t b) {
    dd_t p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd_t dd_div(dd_t a, dd_t b) {
    double q1 = a.hi / b.hi;
    dd_t r = dd_sub(a, dd_mul(dd_make(q1), b));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul(dd_make(q2), b));
    double q3 = r.hi / b.hi;
    dd_t s = dd_quick_two_sum(q1, q2);
    return dd_add(s, dd_make(q3));
}

static inline dd_t dd_sqrt(dd_t a) {
    if (a.hi <= 0.0) return dd_make(0.0);
    double x = 1.0 / sqrt(a.hi);
    dd_t ax = dd_make(a.hi * x);
    /* One Newton refinement in dd */
    dd_t sq = dd_mul(ax, ax);
    dd_t diff = dd_sub(a, sq);
    dd_t corr = dd_make(diff.hi * (0.5 * x));
    dd_t y = dd_add(ax, corr);
    /* Second refinement for full 106-bit accuracy */
    dd_t diff2 = dd_sub(a, dd_mul(y, y));
    return dd_add(y, dd_div(diff2, dd_add(y, y)));
}

static inline dd_t dd_exp(dd_t x) {
    /* Range reduction x = k * ln(2) + r, |r| <= ln(2)/2; precomputed 1/n! avoids dd_div! */
    static const dd_t INV_FACT[10] = {
        {1.0, 0.0},
        {1.0, 0.0},
        {5.00000000000000000000e-01,  0.00000000000000000000e+00},
        {1.66666666666666657415e-01,  9.25185853854297065848e-18},
        {4.16666666666666643537e-02,  2.31296463463574266462e-18},
        {8.33333333333333321769e-03,  1.15648231731787138050e-19},
        {1.38888888888888894189e-03, -5.30054395437357706161e-20},
        {1.98412698412698412529e-04,  1.72095582934207053362e-22},
        {2.48015873015873015661e-05,  2.15119478667758816702e-23},
        {2.75573192239858925107e-06, -1.85839327404647208420e-22}
    };
    const dd_t LN2 = {6.93147180559945309417e-01, 2.31904681384629955842e-17};
    if (x.hi <= -709.0) return dd_make(0.0);
    if (x.hi >= 709.0) return dd_make(INFINITY);
    int k = (int)floor(x.hi / LN2.hi + 0.5);
    dd_t r = dd_sub(x, dd_mul(dd_make((double)k), LN2));
    /* Scale by 2^-6 = 1/64 so |s| <= 0.00542 => s^9/9! < 1.1e-26 (full 106-bit in 9 terms!) */
    dd_t s = {r.hi * 0.015625, r.lo * 0.015625};
    dd_t sum = INV_FACT[9];
    for (int n = 8; n >= 0; --n) {
        sum = dd_add(dd_mul(sum, s), INV_FACT[n]);
    }
    for (int i = 0; i < 6; ++i) sum = dd_mul(sum, sum);
    double scale = ldexp(1.0, k);
    dd_t out = {sum.hi * scale, sum.lo * scale};
    return out;
}

static inline dd_t dd_log(dd_t a) {
    if (a.hi <= 0.0) return dd_make(-INFINITY);
    if (!isfinite(a.hi)) return a;
    const dd_t LN2 = {6.93147180559945309417e-01, 2.31904681384629955842e-17};
    /* Exponent-scaled frexp reduction avoids dd_exp overflow/underflow near 1e+-308! */
    int exp_k = 0;
    double m_hi = frexp(a.hi, &exp_k);
    dd_t m = {m_hi, ldexp(a.lo, -exp_k)};
    /* Single Newton step on m in [0.5, 1.0): 53-bit -> 106-bit quadratically */
    dd_t x = dd_make(log(m.hi));
    dd_t nx = {-x.hi, -x.lo};
    dd_t e = dd_exp(nx);
    dd_t delta = dd_sub(dd_mul(m, e), dd_make(1.0));
    dd_t lm = dd_add(x, delta);
    if (exp_k == 0) return lm;
    return dd_add(lm, dd_mul(dd_make((double)exp_k), LN2));
}

/* =========================================================================
 * 128-bit Safe Modular Arithmetic & Exact Deterministic Miller-Rabin
 * ========================================================================= */
static inline uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)mod);
}

static inline uint64_t powmod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mulmod_u64(res, base, mod);
        base = mulmod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t invmod_u64(uint64_t a, uint64_t mod) {
    /* Extended Euclidean algorithm on signed 128-bit / 64-bit */
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)mod, newr = (int64_t)(a % mod);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0; /* not invertible */
    if (t < 0) t += (int64_t)mod;
    return (uint64_t)t;
}

static inline int is_prime_u64(uint64_t n) {
    if (n < 2) return 0;
    static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; ++i) {
        if (n == small[i]) return 1;
        if (n % small[i] == 0) return 0;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) { d >>= 1; ++s; }
    static const uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (int i = 0; i < 7; ++i) {
        uint64_t a = bases[i] % n;
        if (a == 0) continue;
        uint64_t x = powmod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        int comp = 1;
        for (int r = 1; r < s; ++r) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1) { comp = 0; break; }
        }
        if (comp) return 0;
    }
    return 1;
}

static inline int64_t gcd_i64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

#endif /* ADELIC_COMMON_H */
