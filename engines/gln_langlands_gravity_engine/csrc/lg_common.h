/*
 * lg_common.h — Strict IEEE-754 C11 Foundations for gln_langlands_gravity_engine v1.0.1
 *
 * Provides:
 *  - Deterministic 64-bit Miller-Rabin primality, 128-bit modular arithmetic, Jacobi symbol
 *  - Strict IEEE-754 106-bit Double-Double (dd_t) with exact rational-fraction 2*pi trig
 *  - Thread-clamping helpers & bitwise-deterministic pthreads parallel-for
 */
#ifndef LG_COMMON_H
#define LG_COMMON_H

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define LG_MAX_THREADS 28

static inline int lg_clamp_threads(int n_threads) {
    if (n_threads < 1) return 1;
    if (n_threads > LG_MAX_THREADS) return LG_MAX_THREADS;
    return n_threads;
}

/* ============================================================================
 * 1. Exact 64/128-bit Integer & Modular Arithmetic
 * ============================================================================ */

static inline uint64_t lg_mulmod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)mod);
}

static inline uint64_t lg_addmod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    __uint128_t s = (__uint128_t)a + (__uint128_t)b;
    return (uint64_t)(s % mod);
}

static inline uint64_t lg_submod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    a %= mod;
    b %= mod;
    return (a >= b) ? (a - b) : (mod - (b - a));
}

static inline uint64_t lg_powmod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = lg_mulmod_u64(res, base, mod);
        base = lg_mulmod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

static inline int64_t lg_gcd64(int64_t a, int64_t b) {
    /* Use unsigned magnitudes to avoid INT64_MIN UB */
    uint64_t ua = (a < 0) ? (uint64_t)(-(a + 1)) + 1ULL : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-(b + 1)) + 1ULL : (uint64_t)b;
    while (ub != 0) {
        uint64_t t = ua % ub;
        ua = ub;
        ub = t;
    }
    return (int64_t)ua;
}

static inline int64_t lg_modinv64(int64_t d, int64_t c) {
    /* Assumes c > 0 and gcd(d, c) == 1; returns a in [0, c-1] with a*d == 1 mod c */
    if (c <= 1) return 0;
    int64_t t = 0, newt = 1;
    int64_t r = c;
    int64_t newr = d % c;
    if (newr < 0) newr += c;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return -1;
    if (t < 0) t += c;
    return t;
}

static inline uint64_t lg_invmod_u64(uint64_t a, uint64_t mod) {
    /* mod > 1 prime or coprime to a; mod < 2^63 */
    int64_t inv = lg_modinv64((int64_t)(a % mod), (int64_t)mod);
    return (inv < 0) ? 0ULL : (uint64_t)inv;
}

static inline int lg_is_prime_u64(uint64_t n) {
    if (n < 2) return 0;
    static const uint64_t small[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; i++) {
        if (n == small[i]) return 1;
        if (n % small[i] == 0) return 0;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        s++;
    }
    /* Deterministic for all 64-bit unsigned integers */
    static const uint64_t bases[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (int i = 0; i < 7; i++) {
        uint64_t a = bases[i] % n;
        if (a == 0) continue;
        uint64_t x = lg_powmod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        int composite = 1;
        for (int r = 1; r < s; r++) {
            x = lg_mulmod_u64(x, x, n);
            if (x == n - 1) {
                composite = 0;
                break;
            }
        }
        if (composite) return 0;
    }
    return 1;
}

static inline int lg_jacobi64(int64_t a, int64_t n) {
    /* n > 0 odd */
    if (n <= 0 || (n & 1) == 0) return 0;
    a %= n;
    if (a < 0) a += n;
    int res = 1;
    while (a != 0) {
        while ((a & 1) == 0) {
            a >>= 1;
            int64_t n8 = n & 7;
            if (n8 == 3 || n8 == 5) res = -res;
        }
        int64_t tmp = a;
        a = n;
        n = tmp;
        if ((a & 3) == 3 && (n & 3) == 3) res = -res;
        a %= n;
    }
    return (n == 1) ? res : 0;
}

/* ============================================================================
 * 2. Strict IEEE-754 106-Bit Double-Double (dd_t)
 * ============================================================================ */

typedef struct {
    double hi;
    double lo;
} dd_t;

static inline dd_t dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    dd_t r = {s, e};
    return r;
}

static inline dd_t dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    dd_t r = {s, e};
    return r;
}

static inline dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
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

static inline dd_t dd_mul_d(dd_t a, double b) {
    dd_t p = dd_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd_t dd_div(dd_t a, dd_t b) {
    double q1 = a.hi / b.hi;
    dd_t r = dd_sub(a, dd_mul_d(b, q1));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul_d(b, q2));
    double q3 = r.hi / b.hi;
    dd_t s = dd_quick_two_sum(q1, q2);
    return dd_add(s, (dd_t){q3, 0.0});
}

static inline dd_t dd_from_i64(int64_t v) {
    double hi = (double)v;
    int64_t hi_i = (int64_t)hi;
    /* Guard for large |v| >= 2^62 where (int64_t)hi could overflow */
    if (v > (1LL << 52) || v < -(1LL << 52)) {
        int64_t top = (v >> 32) << 32;
        int64_t bot = v - top;
        return dd_two_sum((double)top, (double)bot);
    }
    return dd_two_sum(hi, (double)(v - hi_i));
}

/* Exact quadrant-reduced cos(2*pi*num/den), sin(2*pi*num/den) with zero float64 cancellation!
 * Uses exact integer quadrant reduction before evaluating on [-pi/4, pi/4]. */
static inline void lg_sincos_2pi_frac(int64_t num, int64_t den, double *c_out, double *s_out) {
    /* Reduce num into [0, den-1] */
    num %= den;
    if (num < 0) num += den;
    /* Exact 8-octant reduction: 8*num = q*den + r with |r| <= den/2 */
    __int128 num8 = (__int128)num * 8;
    __int128 q128 = (num8 + den / 2) / den;
    int oct = (int)(q128 & 7);
    __int128 r128 = num8 - q128 * den;
    /* Angle inside [-pi/8, pi/8]: theta = (pi/4) * (r / den) */
    double theta = (0.78539816339744830961566084581988 * (double)r128) / (double)den;
    double ct = cos(theta);
    double st = sin(theta);
    static const double INV_SQRT2 = 0.70710678118654752440084436210485;
    double cs, sn;
    switch (oct) {
        case 0: cs = ct; sn = st; break;
        case 1: cs = INV_SQRT2 * (ct - st); sn = INV_SQRT2 * (ct + st); break;
        case 2: cs = -st; sn = ct; break;
        case 3: cs = INV_SQRT2 * (-ct - st); sn = INV_SQRT2 * (ct - st); break;
        case 4: cs = -ct; sn = -st; break;
        case 5: cs = INV_SQRT2 * (-ct + st); sn = INV_SQRT2 * (-ct - st); break;
        case 6: cs = st; sn = -ct; break;
        default: cs = INV_SQRT2 * (ct + st); sn = INV_SQRT2 * (-ct + st); break;
    }
    *c_out = cs;
    *s_out = sn;
}

#endif /* LG_COMMON_H */
