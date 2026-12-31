/*
 * gln_spectral_arithmetic_engine v1.0.2 — common_sa.h
 * Shared strict IEEE-754 C11 infrastructure:
 *   - Deterministic POSIX pthreads parallel-for (1T == 12T == 28T bitwise)
 *   - Exact 64-bit deterministic Miller-Rabin primality guard
 *   - Zero-division 62-bit Montgomery modular arithmetic & 1D NTT
 *   - Strict IEEE-754 106-bit Double-Double (DD) & precomputed-twiddle Radix-4/2 FFT
 *
 * Build flags: -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
 */
#ifndef GLN_SA_COMMON_H
#define GLN_SA_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <pthread.h>

#ifndef M_PI
#define M_PI 3.1415926535897932384626433832795028841971693993751
#endif

/* ============================================================================
 * 1. Deterministic POSIX pthreads Parallel-For
 * ============================================================================ */
typedef void (*sa_work_fn)(int start, int end, int tid, void *ctx);

typedef struct {
    int start;
    int end;
    int tid;
    sa_work_fn fn;
    void *ctx;
} sa_pfor_arg_t;

static void *sa_pfor_entry(void *varg) {
    sa_pfor_arg_t *a = (sa_pfor_arg_t *)varg;
    if (a->start < a->end) {
        a->fn(a->start, a->end, a->tid, a->ctx);
    }
    return NULL;
}

static inline void sa_parallel_for(int n, int n_threads, sa_work_fn fn, void *ctx) {
    if (n <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    if (n_threads > n) n_threads = n;
    if (n_threads == 1) {
        fn(0, n, 0, ctx);
        return;
    }
    pthread_t th[28];
    sa_pfor_arg_t args[28];
    int base = n / n_threads;
    int rem  = n % n_threads;
    int cur  = 0;
    for (int t = 0; t < n_threads; ++t) {
        int len = base + (t < rem ? 1 : 0);
        args[t].start = cur;
        args[t].end   = cur + len;
        args[t].tid   = t;
        args[t].fn    = fn;
        args[t].ctx   = ctx;
        cur += len;
        pthread_create(&th[t], NULL, sa_pfor_entry, &args[t]);
    }
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(th[t], NULL);
    }
}

/* Cyclic strided parallel-for (ideal for sorted prime arrays with O(p^2 log p) skew; 100% bitwise deterministic!) */
typedef void (*sa_cyclic_fn)(int tid, int stride, int n, void *ctx);

typedef struct {
    int tid;
    int stride;
    int n;
    sa_cyclic_fn fn;
    void *ctx;
} sa_pcyc_arg_t;

static void *sa_pcyc_entry(void *varg) {
    sa_pcyc_arg_t *a = (sa_pcyc_arg_t *)varg;
    a->fn(a->tid, a->stride, a->n, a->ctx);
    return NULL;
}

static inline void sa_parallel_for_cyclic(int n, int n_threads, sa_cyclic_fn fn, void *ctx) {
    if (n <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    if (n_threads > n) n_threads = n;
    if (n_threads == 1) {
        fn(0, 1, n, ctx);
        return;
    }
    pthread_t th[28];
    sa_pcyc_arg_t args[28];
    for (int t = 0; t < n_threads; ++t) {
        args[t].tid = t;
        args[t].stride = n_threads;
        args[t].n = n;
        args[t].fn = fn;
        args[t].ctx = ctx;
        pthread_create(&th[t], NULL, sa_pcyc_entry, &args[t]);
    }
    for (int t = 0; t < n_threads; ++t) {
        pthread_join(th[t], NULL);
    }
}

/* ============================================================================
 * 2. 62-bit Modular & Zero-Division Montgomery Arithmetic + Primality Guard
 * ============================================================================ */
static inline uint64_t sa_addmod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    uint64_t s = a + b;
    return (s >= mod) ? (s - mod) : s;
}

static inline uint64_t sa_submod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    return (a >= b) ? (a - b) : (a + mod - b);
}

static inline uint64_t sa_mulmod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)mod);
}

static inline uint64_t sa_powmod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    if (mod == 1ULL) return 0ULL;
    uint64_t res = 1ULL;
    uint64_t b = base % mod;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = sa_mulmod_u64(res, b, mod);
        b = sa_mulmod_u64(b, b, mod);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t sa_invmod_u64(uint64_t a, uint64_t mod) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)mod, newr = (int64_t)(a % mod);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r != 1) return 0ULL;
    return (t < 0) ? (uint64_t)(t + (int64_t)mod) : (uint64_t)t;
}

static inline uint64_t sa_mont_ninv(uint64_t mod) {
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; ++i) inv *= 2ULL - mod * inv;
    return 0ULL - inv;
}

static inline uint64_t sa_mont_R(uint64_t mod) {
    return (uint64_t)((((__uint128_t)1) << 64) % (__uint128_t)mod);
}

static inline uint64_t sa_mont_R2(uint64_t mod) {
    uint64_t R = sa_mont_R(mod);
    return sa_mulmod_u64(R, R, mod);
}

/* Zero-division Montgomery multiply: returns a * b * 2^{-64} mod `mod` (a, b < mod < 2^62) */
static inline uint64_t sa_mont_mul(uint64_t a, uint64_t b, uint64_t mod, uint64_t ninv) {
    __uint128_t t = (__uint128_t)a * (__uint128_t)b;
    uint64_t m = (uint64_t)t * ninv;
    uint64_t u = (uint64_t)((t + (__uint128_t)m * (__uint128_t)mod) >> 64);
    return (u >= mod) ? (u - mod) : u;
}

static inline int sa_is_prime_u64(uint64_t n) {
    if (n < 2ULL) return 0;
    static const uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (size_t i = 0; i < sizeof(small) / sizeof(small[0]); ++i) {
        if (n == small[i]) return 1;
        if (n % small[i] == 0ULL) return 0;
    }
    uint64_t d = n - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) { d >>= 1; s++; }
    static const uint64_t bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (size_t i = 0; i < sizeof(bases) / sizeof(bases[0]); ++i) {
        uint64_t a = bases[i] % n;
        if (a == 0ULL) continue;
        uint64_t x = sa_powmod_u64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) continue;
        int comp = 1;
        for (int r = 1; r < s; ++r) {
            x = sa_mulmod_u64(x, x, n);
            if (x == n - 1ULL) { comp = 0; break; }
        }
        if (comp) return 0;
    }
    return 1;
}

static inline int64_t sa_gcd_i64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { int64_t t = a % b; a = b; b = t; }
    return a;
}

static inline int sa_isqrt_i64(int64_t x) {
    if (x <= 0) return 0;
    int64_t r = (int64_t)sqrt((double)x);
    while ((r + 1) * (r + 1) <= x) r++;
    while (r * r > x) r--;
    return (int)r;
}

static inline size_t sa_next_pow2(size_t n) {
    size_t v = 1;
    while (v < n) v <<= 1;
    return v;
}

/* ============================================================================
 * 3. Fast 62-bit Montgomery 1D NTT (Precomputed Twiddle Array)
 * ============================================================================ */
static inline void sa_ntt_1d_mont(uint64_t *a, size_t n, uint64_t mod, uint64_t prim_root, int invert) {
    if (n <= 1) return;
    uint64_t ninv = sa_mont_ninv(mod);
    uint64_t R_m  = sa_mont_R(mod);
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { uint64_t tmp = a[i]; a[i] = a[j]; a[j] = tmp; }
    }
    uint64_t *tw = (uint64_t *)malloc((n >> 1) * sizeof(uint64_t));
    if (!tw) abort();
    for (size_t len = 2; len <= n; len <<= 1) {
        size_t half = len >> 1;
        uint64_t wlen = sa_powmod_u64(prim_root, (mod - 1ULL) / (uint64_t)len, mod);
        if (invert) wlen = sa_powmod_u64(wlen, mod - 2ULL, mod);
        uint64_t wlen_m = sa_mulmod_u64(wlen, R_m, mod);
        tw[0] = R_m;
        for (size_t j = 1; j < half; ++j) {
            tw[j] = sa_mont_mul(tw[j - 1], wlen_m, mod, ninv);
        }
        for (size_t i = 0; i < n; i += len) {
            for (size_t j = 0; j < half; ++j) {
                uint64_t u = a[i + j];
                uint64_t v = sa_mont_mul(a[i + j + half], tw[j], mod, ninv);
                a[i + j]        = sa_addmod_u64(u, v, mod);
                a[i + j + half] = sa_submod_u64(u, v, mod);
            }
        }
    }
    free(tw);
    if (invert) {
        uint64_t inv_n = sa_powmod_u64((uint64_t)n, mod - 2ULL, mod);
        uint64_t inv_n_m = sa_mulmod_u64(inv_n, R_m, mod);
        for (size_t i = 0; i < n; ++i) a[i] = sa_mont_mul(a[i], inv_n_m, mod, ninv);
    }
}

/* ============================================================================
 * 4. Strict IEEE-754 106-bit Double-Double (DD) & Precomputed-Twiddle Radix-4/2 FFT
 * ============================================================================ */
typedef struct { double hi; double lo; } sa_dd;
typedef struct { sa_dd re; sa_dd im; } sa_cdd;

static const sa_dd SA_DD_PI = {
    3.141592653589793115997963468544185161590576171875,
    1.22464679914735320717376402945839660462569212467758e-16
};

static inline sa_dd sa_dd_make(double a) { sa_dd r = {a, 0.0}; return r; }

static inline sa_dd sa_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    sa_dd r = {s, e};
    return r;
}

static inline sa_dd sa_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    sa_dd r = {s, e};
    return r;
}

static inline sa_dd sa_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    sa_dd r = {p, e};
    return r;
}

static inline sa_dd sa_dd_add(sa_dd a, sa_dd b) {
    sa_dd s = sa_two_sum(a.hi, b.hi);
    sa_dd t = sa_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = sa_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return sa_quick_two_sum(s.hi, s.lo);
}

static inline sa_dd sa_dd_sub(sa_dd a, sa_dd b) {
    sa_dd nb = {-b.hi, -b.lo};
    return sa_dd_add(a, nb);
}

static inline sa_dd sa_dd_neg(sa_dd a) {
    sa_dd r = {-a.hi, -a.lo};
    return r;
}

static inline sa_dd sa_dd_mul(sa_dd a, sa_dd b) {
    sa_dd p = sa_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return sa_quick_two_sum(p.hi, p.lo);
}

static inline sa_dd sa_dd_mul_d(sa_dd a, double b) {
    sa_dd p = sa_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return sa_quick_two_sum(p.hi, p.lo);
}

static inline sa_dd sa_dd_div(sa_dd a, sa_dd b) {
    double q1 = a.hi / b.hi;
    sa_dd r = sa_dd_sub(a, sa_dd_mul_d(b, q1));
    double q2 = r.hi / b.hi;
    r = sa_dd_sub(r, sa_dd_mul_d(b, q2));
    double q3 = r.hi / b.hi;
    sa_dd out = sa_quick_two_sum(q1, q2);
    return sa_dd_add(out, sa_dd_make(q3));
}

static inline sa_cdd sa_cdd_mul(sa_cdd a, sa_cdd b) {
    sa_cdd r;
    r.re = sa_dd_sub(sa_dd_mul(a.re, b.re), sa_dd_mul(a.im, b.im));
    r.im = sa_dd_add(sa_dd_mul(a.re, b.im), sa_dd_mul(a.im, b.re));
    return r;
}

static inline void sa_dd_sincos_small(sa_dd x, sa_dd *s_out, sa_dd *c_out) {
    sa_dd x2 = sa_dd_mul(x, x);
    sa_dd c = sa_dd_make(1.0);
    sa_dd s = x;
    sa_dd tc = sa_dd_make(1.0);
    sa_dd ts = x;
    for (int k = 1; k <= 16; ++k) {
        double d1 = (double)(2 * k - 1);
        double d2 = (double)(2 * k);
        tc = sa_dd_neg(sa_dd_div(sa_dd_mul(tc, x2), sa_dd_mul_d(sa_dd_make(d1), d2)));
        c = sa_dd_add(c, tc);
        double d3 = (double)(2 * k + 1);
        ts = sa_dd_neg(sa_dd_div(sa_dd_mul(ts, x2), sa_dd_mul_d(sa_dd_make(d2), d3)));
        s = sa_dd_add(s, ts);
        if (fabs(tc.hi) < 1e-34 && fabs(ts.hi) < 1e-34) break;
    }
    *s_out = s;
    *c_out = c;
}

static inline void sa_dd_sincos_rational(int64_t num, int64_t den, sa_dd *s_out, sa_dd *c_out) {
    num %= den;
    if (num < 0) num += den;
    int64_t q8 = (16 * num + den) / (2 * den);
    int64_t rnum = 8 * num - q8 * den;
    int64_t rden = 4 * den;
    sa_dd x = sa_dd_div(sa_dd_mul_d(SA_DD_PI, (double)rnum), sa_dd_make((double)rden));
    sa_dd sr, cr;
    sa_dd_sincos_small(x, &sr, &cr);
    static const sa_dd invs2 = {
        0.70710678118654757273731092936941422522068023681640625,
        -4.833646656726456725533128031637082610142514454555e-17
    };
    sa_dd s, c;
    switch (q8 & 7) {
        case 0: s = sr; c = cr; break;
        case 1: s = sa_dd_mul(sa_dd_add(cr, sr), invs2); c = sa_dd_mul(sa_dd_sub(cr, sr), invs2); break;
        case 2: s = cr; c = sa_dd_neg(sr); break;
        case 3: s = sa_dd_mul(sa_dd_sub(cr, sr), invs2); c = sa_dd_neg(sa_dd_mul(sa_dd_add(cr, sr), invs2)); break;
        case 4: s = sa_dd_neg(sr); c = sa_dd_neg(cr); break;
        case 5: s = sa_dd_neg(sa_dd_mul(sa_dd_add(cr, sr), invs2)); c = sa_dd_neg(sa_dd_mul(sa_dd_sub(cr, sr), invs2)); break;
        case 6: s = sa_dd_neg(cr); c = sr; break;
        default: s = sa_dd_neg(sa_dd_mul(sa_dd_sub(cr, sr), invs2)); c = sa_dd_mul(sa_dd_add(cr, sr), invs2); break;
    }
    *s_out = s;
    *c_out = c;
}

/* Precomputed flat twiddle table for 106-bit DD Radix-4/2 FFT (length n power of 2):
 * Stores W_n^k = exp(-2*pi*i*k/n) for k = 0 .. n/2 - 1 (computed ONCE, reused across all stages & inverse!). */
typedef struct {
    size_t n;
    sa_cdd *w; /* length n/2 */
} sa_dd_fft_plan;

static inline void sa_dd_fft_plan_init(sa_dd_fft_plan *plan, size_t n) {
    plan->n = n;
    size_t half = n >> 1;
    if (half == 0) { plan->w = NULL; return; }
    plan->w = (sa_cdd *)malloc(half * sizeof(sa_cdd));
    if (!plan->w) abort();
    /* Compute exact first octant k = 0 .. n/8, mirror rest by exact sign/swap symmetries! */
    plan->w[0].re = sa_dd_make(1.0);
    plan->w[0].im = sa_dd_make(0.0);
    if (half == 1) return;
    size_t q4 = n >> 2;
    size_t q8 = n >> 3;
    if (n <= 8) {
        for (size_t k = 1; k < half; ++k) {
            sa_dd s, c;
            sa_dd_sincos_rational(-(int64_t)k, (int64_t)n, &s, &c);
            plan->w[k].re = c;
            plan->w[k].im = s;
        }
        return;
    }
    sa_dd ws, wc;
    sa_dd_sincos_rational(-1, (int64_t)n, &ws, &wc);
    for (size_t k = 1; k <= q8; ++k) {
        if ((k & 31) == 0 || q8 <= 64) {
            sa_dd s, c;
            sa_dd_sincos_rational(-(int64_t)k, (int64_t)n, &s, &c);
            plan->w[k].re = c;
            plan->w[k].im = s;
        } else {
            plan->w[k].re = sa_dd_sub(sa_dd_mul(plan->w[k - 1].re, wc), sa_dd_mul(plan->w[k - 1].im, ws));
            plan->w[k].im = sa_dd_add(sa_dd_mul(plan->w[k - 1].re, ws), sa_dd_mul(plan->w[k - 1].im, wc));
        }
    }
    /* Mirror octant [0..q8] -> [q8+1..q4]: exp(-i*(pi/2 - theta)) = -sin(theta) - i*cos(theta) = (-im, -re) */
    for (size_t k = q8 + 1; k < q4; ++k) {
        sa_cdd ref = plan->w[q4 - k];
        plan->w[k].re = sa_dd_neg(ref.im);
        plan->w[k].im = sa_dd_neg(ref.re);
    }
    plan->w[q4].re = sa_dd_make(0.0);
    plan->w[q4].im = sa_dd_make(-1.0);
    /* Mirror [1..q4-1] -> [q4+1..half-1]: exp(-i*(pi/2 + theta)) = -i * exp(-i*theta) = (im, -re) */
    for (size_t k = 1; k < q4; ++k) {
        sa_cdd ref = plan->w[k];
        plan->w[q4 + k].re = ref.im;
        plan->w[q4 + k].im = sa_dd_neg(ref.re);
    }
}

static inline void sa_dd_fft_plan_free(sa_dd_fft_plan *plan) {
    free(plan->w);
    plan->w = NULL;
    plan->n = 0;
}

/* Precomputed-twiddle Radix-4 + Radix-2 106-bit DD FFT (invert=0 forward, invert=1 inverse with 1/n scale) */
static inline void sa_dd_fft_exec(sa_cdd *a, const sa_dd_fft_plan *plan, int invert) {
    size_t n = plan->n;
    if (n <= 1) return;
    /* For inverse FFT, conjugate input, run forward FFT, conjugate & scale by 1/n -> zero branch in butterfly! */
    if (invert) {
        for (size_t i = 0; i < n; ++i) a[i].im = sa_dd_neg(a[i].im);
    }
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { sa_cdd tmp = a[i]; a[i] = a[j]; a[j] = tmp; }
    }
    /* Stage 1 (len=2): pure additions/subtractions (zero multiplies!) */
    for (size_t i = 0; i < n; i += 2) {
        sa_cdd u = a[i], v = a[i + 1];
        a[i].re     = sa_dd_add(u.re, v.re);
        a[i].im     = sa_dd_add(u.im, v.im);
        a[i + 1].re = sa_dd_sub(u.re, v.re);
        a[i + 1].im = sa_dd_sub(u.im, v.im);
    }
    size_t len = 2;
    /* Count remaining stages; if odd number of stages left, run one radix-2 stage (len=4) or finish with radix-4! */
    size_t rem_stages = 0;
    for (size_t t = 4; t <= n; t <<= 1) rem_stages++;
    if (rem_stages & 1) {
        /* Run len = 4 with trivial twiddles {1, -i} (ZERO complex multiplies!) */
        for (size_t i = 0; i < n; i += 4) {
            sa_cdd u0 = a[i],     v0 = a[i + 2];
            sa_cdd u1 = a[i + 1], v1 = a[i + 3];
            /* v1 * (-i) = (v1.im, -v1.re) */
            sa_dd t1_re = v1.im;
            sa_dd t1_im = sa_dd_neg(v1.re);
            a[i].re     = sa_dd_add(u0.re, v0.re); a[i].im     = sa_dd_add(u0.im, v0.im);
            a[i + 2].re = sa_dd_sub(u0.re, v0.re); a[i + 2].im = sa_dd_sub(u0.im, v0.im);
            a[i + 1].re = sa_dd_add(u1.re, t1_re); a[i + 1].im = sa_dd_add(u1.im, t1_im);
            a[i + 3].re = sa_dd_sub(u1.re, t1_re); a[i + 3].im = sa_dd_sub(u1.im, t1_im);
        }
        len = 4;
    }
    /* Radix-4 stages (25% fewer complex multiplies + 2x fewer memory passes!) */
    const sa_cdd *W = plan->w;
    for (size_t step4 = len << 2; step4 <= n; step4 <<= 2) {
        size_t q = step4 >> 2;
        size_t stride = n / step4;
        for (size_t i = 0; i < n; i += step4) {
            /* j = 0: all twiddles = 1 (note bit-reversed DIT swaps sub-blocks 1 <-> 2!) */
            {
                sa_cdd x0 = a[i], x2 = a[i + q], x1 = a[i + 2 * q], x3 = a[i + 3 * q];
                sa_dd a0r = sa_dd_add(x0.re, x2.re), a0i = sa_dd_add(x0.im, x2.im);
                sa_dd a1r = sa_dd_sub(x0.re, x2.re), a1i = sa_dd_sub(x0.im, x2.im);
                sa_dd a2r = sa_dd_add(x1.re, x3.re), a2i = sa_dd_add(x1.im, x3.im);
                sa_dd a3r = sa_dd_sub(x1.re, x3.re), a3i = sa_dd_sub(x1.im, x3.im);
                /* -i * a3 = (a3i, -a3r) */
                a[i].re         = sa_dd_add(a0r, a2r); a[i].im         = sa_dd_add(a0i, a2i);
                a[i + 2 * q].re = sa_dd_sub(a0r, a2r); a[i + 2 * q].im = sa_dd_sub(a0i, a2i);
                a[i + q].re     = sa_dd_add(a1r, a3i); a[i + q].im     = sa_dd_sub(a1i, a3r);
                a[i + 3 * q].re = sa_dd_sub(a1r, a3i); a[i + 3 * q].im = sa_dd_add(a1i, a3r);
            }
            for (size_t j = 1; j < q; ++j) {
                sa_cdd w1 = W[j * stride];
                sa_cdd w2 = W[2 * j * stride];
                /* w3 = W[3*j*stride]: note 3*j*stride may >= n/2 when j >= n/(6*stride) => use -W[3*j*stride - n/2]! */
                size_t idx3 = 3 * j * stride;
                sa_cdd w3;
                if (idx3 < (n >> 1)) {
                    w3 = W[idx3];
                } else {
                    sa_cdd tmp3 = W[idx3 - (n >> 1)];
                    w3.re = sa_dd_neg(tmp3.re);
                    w3.im = sa_dd_neg(tmp3.im);
                }
                sa_cdd x0 = a[i + j];
                sa_cdd x2 = sa_cdd_mul(a[i + j + q], w2);
                sa_cdd x1 = sa_cdd_mul(a[i + j + 2 * q], w1);
                sa_cdd x3 = sa_cdd_mul(a[i + j + 3 * q], w3);
                sa_dd a0r = sa_dd_add(x0.re, x2.re), a0i = sa_dd_add(x0.im, x2.im);
                sa_dd a1r = sa_dd_sub(x0.re, x2.re), a1i = sa_dd_sub(x0.im, x2.im);
                sa_dd a2r = sa_dd_add(x1.re, x3.re), a2i = sa_dd_add(x1.im, x3.im);
                sa_dd a3r = sa_dd_sub(x1.re, x3.re), a3i = sa_dd_sub(x1.im, x3.im);
                a[i + j].re         = sa_dd_add(a0r, a2r); a[i + j].im         = sa_dd_add(a0i, a2i);
                a[i + j + 2 * q].re = sa_dd_sub(a0r, a2r); a[i + j + 2 * q].im = sa_dd_sub(a0i, a2i);
                a[i + j + q].re     = sa_dd_add(a1r, a3i); a[i + j + q].im     = sa_dd_sub(a1i, a3r);
                a[i + j + 3 * q].re = sa_dd_sub(a1r, a3i); a[i + j + 3 * q].im = sa_dd_add(a1i, a3r);
            }
        }
    }
    if (invert) {
        double inv_n = 1.0 / (double)n;
        for (size_t i = 0; i < n; ++i) {
            a[i].re.hi *= inv_n; a[i].re.lo *= inv_n;
            a[i].im.hi = -a[i].im.hi * inv_n;
            a[i].im.lo = -a[i].im.lo * inv_n;
        }
    }
}

/* UB-free conversion of an integral IEEE-754 double to signed 128-bit integer (returns 0 on overflow/non-finite) */
static inline int sa_double_int_to_i128(double d, __int128 *out) {
    if (!isfinite(d)) return 0;
    if (d == 0.0) { *out = 0; return 1; }
    int neg = (d < 0.0);
    double ad = fabs(d);
    if (ad < 4503599627370496.0) { /* < 2^52 */
        int64_t iv = (int64_t)ad;
        *out = neg ? -(__int128)iv : (__int128)iv;
        return 1;
    }
    int exp = 0;
    double m = frexp(ad, &exp);
    /* Require ad < 2^126 so sum of hi + lo fits comfortably in signed 128-bit without touching INT64_MIN sentinel */
    if (exp > 126) return 0;
    uint64_t mant = (uint64_t)llround(ldexp(m, 53));
    int sh = exp - 53;
    __uint128_t mag = (sh >= 0) ? (((__uint128_t)mant) << sh) : (((__uint128_t)mant) >> (-sh));
    *out = neg ? -(__int128)mag : (__int128)mag;
    return 1;
}

/* UB-free conversion of 106-bit DD to signed 128-bit integer (hi, lo) + rounding residual.
 * Returns sentinel (INT64_MIN, 0) and *err_out = NAN if non-finite or |x| >= 2^126 (overflow-safe!). */
static inline void sa_dd_round_i128(sa_dd x, int64_t *hi_out, uint64_t *lo_out, double *err_out) {
    if (!isfinite(x.hi) || !isfinite(x.lo)) {
        *hi_out = INT64_MIN; *lo_out = 0ULL; *err_out = NAN; return;
    }
    double h_int = nearbyint(x.hi);
    sa_dd rem = sa_dd_sub(x, sa_dd_make(h_int));
    double l_int = nearbyint(rem.hi);
    sa_dd err = sa_dd_sub(rem, sa_dd_make(l_int));
    __int128 vh = 0, vl = 0;
    if (!sa_double_int_to_i128(h_int, &vh) || !sa_double_int_to_i128(l_int, &vl)) {
        *hi_out = INT64_MIN; *lo_out = 0ULL; *err_out = NAN; return;
    }
    /* Guard against signed 128-bit overflow or sentinel collision (INT64_MIN << 64) */
    __int128 lim = ((__int128)1 << 126);
    if (vh > lim || vh < -lim) {
        *hi_out = INT64_MIN; *lo_out = 0ULL; *err_out = NAN; return;
    }
    __int128 val = vh + vl;
    *err_out = fabs(err.hi);
    __uint128_t uval = (__uint128_t)val;
    *hi_out = (int64_t)(uval >> 64);
    *lo_out = (uint64_t)uval;
}

#endif /* GLN_SA_COMMON_H */
