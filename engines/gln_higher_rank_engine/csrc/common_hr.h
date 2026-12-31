/*
 * common_hr.h — Strict IEEE-754 C11 Core Primitives for gln_higher_rank_engine (gln_higher_rank_engine)
 *
 * Provides:
 *   - 62-bit Montgomery modular arithmetic (zero __udivti3 in hot NTT/field loops)
 *   - 8 verified 62-bit NTT-friendly primes P_k = c_k * 2^50 + 1 < 2^62 (> 10^147 CRT range)
 *   - Safe modular arithmetic & 128-bit power/inverse utilities
 *   - Deterministic static-partition POSIX pthread runner (bitwise 1T == 12T == 28T)
 *   - Index-keyed deterministic PCG64 + Box-Muller for Haar Sato-Tate sampling
 */

#ifndef GLN_HR_COMMON_H
#define GLN_HR_COMMON_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>

#define HR_MAX_THREADS 28
#define HR_DEFAULT_THREADS 12
#define HR_THREAD_STACK_BYTES (8u * 1024u * 1024u)

/* -------------------------------------------------------------------------
 * 8 verified 62-bit NTT primes P = c * 2^50 + 1 < 2^62 (supports NTT <= 2^50)
 * Each prime gives ~18.37 decimal digits; 8 primes give > 10^147 exact range.
 * ------------------------------------------------------------------------- */
#define HR_NUM_NTT_PRIMES 8

static const uint64_t HR_NTT_PRIMES[HR_NUM_NTT_PRIMES] = {
    2308094809027379201ULL,
    2375648803437936641ULL,
    2384656002692677633ULL,
    2391411402133733377ULL,
    2394789101854261249ULL,
    2406048100922687489ULL,
    2411677600456900609ULL,
    2422936599525326849ULL
};

static const uint64_t HR_NTT_ROOTS[HR_NUM_NTT_PRIMES] = {
    3ULL, 3ULL, 5ULL, 5ULL, 19ULL, 3ULL, 29ULL, 3ULL
};

/* -------------------------------------------------------------------------
 * Basic exact modular arithmetic (64-bit safe via __int128 / __uint128_t)
 * ------------------------------------------------------------------------- */
static inline int64_t hr_modp_s64(int64_t a, int64_t p) {
    int64_t r = a % p;
    return r < 0 ? r + p : r;
}

static inline uint64_t hr_add_u64(uint64_t a, uint64_t b, uint64_t p) {
    uint64_t s = a + b;
    return s >= p ? s - p : s;
}

static inline uint64_t hr_sub_u64(uint64_t a, uint64_t b, uint64_t p) {
    return a >= b ? (a - b) : (a + p - b);
}

static inline uint64_t hr_mul_u64(uint64_t a, uint64_t b, uint64_t p) {
    return (uint64_t)(((__uint128_t)a * (__uint128_t)b) % (__uint128_t)p);
}

static inline uint64_t hr_pow_u64(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1ULL;
    a %= p;
    while (e > 0ULL) {
        if (e & 1ULL) r = hr_mul_u64(r, a, p);
        a = hr_mul_u64(a, a, p);
        e >>= 1;
    }
    return r;
}

static inline int64_t hr_pow_s64(int64_t a, int64_t e, int64_t p) {
    if (p <= 1) return 0;
    uint64_t ua = (uint64_t)hr_modp_s64(a, p);
    return (int64_t)hr_pow_u64(ua, (uint64_t)e, (uint64_t)p);
}

static inline int64_t hr_inv_s64(int64_t a, int64_t p) {
    int64_t ua = hr_modp_s64(a, p);
    if (ua == 0) return 0;
    return hr_pow_s64(ua, p - 2, p);
}

static inline uint64_t hr_gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline int64_t hr_isqrt_s64(int64_t x) {
    if (x <= 0) return 0;
    int64_t r = (int64_t)sqrt((double)x);
    while ((__int128)(r + 1) * (r + 1) <= (__int128)x) r++;
    while ((__int128)r * r > (__int128)x) r--;
    return r;
}

/* Exact deterministic 64-bit Miller-Rabin primality test (valid for all n < 2^64). */
static inline int hr_is_prime_s64(int64_t n) {
    if (n < 2) return 0;
    if (n == 2 || n == 3 || n == 5 || n == 7) return 1;
    if ((n & 1) == 0 || (n % 3) == 0 || (n % 5) == 0) return 0;
    uint64_t un = (uint64_t)n;
    uint64_t d = un - 1ULL;
    int s = 0;
    while ((d & 1ULL) == 0ULL) { d >>= 1; s++; }
    static const uint64_t bases[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; i++) {
        uint64_t a = bases[i];
        if (a >= un) break;
        uint64_t x = hr_pow_u64(a, d, un);
        if (x == 1ULL || x == un - 1ULL) continue;
        int comp = 1;
        for (int r = 1; r < s; r++) {
            x = hr_mul_u64(x, x, un);
            if (x == un - 1ULL) { comp = 0; break; }
        }
        if (comp) return 0;
    }
    return 1;
}

/* -------------------------------------------------------------------------
 * 62-bit Montgomery Arithmetic (valid for any odd P < 2^62)
 *   R = 2^64, pinv = -P^{-1} mod 2^64, r2 = R^2 mod P
 *   mont_mul(a, b) = a * b * R^{-1} mod P in ~4 cycles on ARM64!
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t P;
    uint64_t pinv;
    uint64_t r1; /* R mod P = 1 in Montgomery form */
    uint64_t r2; /* R^2 mod P */
} HRMontCtx;

static inline HRMontCtx hr_mont_init(uint64_t P) {
    HRMontCtx ctx;
    ctx.P = P;
    /* Newton-Raphson for P^{-1} mod 2^64 (6 steps gives 64 bits) */
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; i++) {
        inv = inv * (2ULL - P * inv);
    }
    ctx.pinv = 0ULL - inv; /* -P^{-1} mod 2^64 */
    __uint128_t R = ((__uint128_t)1ULL << 64);
    ctx.r1 = (uint64_t)(R % P);
    ctx.r2 = (uint64_t)(((__uint128_t)ctx.r1 * (__uint128_t)ctx.r1) % P);
    return ctx;
}

static inline uint64_t hr_mont_mul(uint64_t a, uint64_t b, const HRMontCtx *ctx) {
    __uint128_t t = (__uint128_t)a * (__uint128_t)b;
    uint64_t m = (uint64_t)t * ctx->pinv;
    uint64_t u = (uint64_t)((t + (__uint128_t)m * (__uint128_t)ctx->P) >> 64);
    return u >= ctx->P ? (u - ctx->P) : u;
}

static inline uint64_t hr_mont_to(uint64_t x, const HRMontCtx *ctx) {
    return hr_mont_mul(x % ctx->P, ctx->r2, ctx);
}

static inline uint64_t hr_mont_from(uint64_t xm, const HRMontCtx *ctx) {
    return hr_mont_mul(xm, 1ULL, ctx);
}

static inline uint64_t hr_mont_pow(uint64_t am, uint64_t e, const HRMontCtx *ctx) {
    uint64_t r = ctx->r1;
    while (e > 0ULL) {
        if (e & 1ULL) r = hr_mont_mul(r, am, ctx);
        am = hr_mont_mul(am, am, ctx);
        e >>= 1;
    }
    return r;
}

/* -------------------------------------------------------------------------
 * Deterministic Static-Partition POSIX Thread Pool Helper
 * Guarantees exact bitwise 1T == 12T == 28T determinism whenever each item
 * writes strictly to its own disjoint output slot(s).
 * ------------------------------------------------------------------------- */
typedef void (*HRRangeFn)(int64_t start, int64_t end, int tid, void *ctx);

typedef struct {
    HRRangeFn fn;
    int64_t start;
    int64_t end;
    int tid;
    void *ctx;
} HRWorkerArg;

static void *hr_pthread_entry(void *raw) {
    HRWorkerArg *a = (HRWorkerArg *)raw;
    if (a->start < a->end) {
        a->fn(a->start, a->end, a->tid, a->ctx);
    }
    return NULL;
}

static inline int hr_clamp_threads(int n_threads, int64_t n_items) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > HR_MAX_THREADS) n_threads = HR_MAX_THREADS;
    if (n_items <= 1) return 1;
    if ((int64_t)n_threads > n_items) n_threads = (int)n_items;
    return n_threads;
}

static inline void hr_parallel_for(int64_t n_items, int n_threads, HRRangeFn fn, void *ctx) {
    if (n_items <= 0) return;
    int nt = hr_clamp_threads(n_threads, n_items);
    if (nt <= 1) {
        fn(0, n_items, 0, ctx);
        return;
    }
    pthread_t th[HR_MAX_THREADS];
    HRWorkerArg args[HR_MAX_THREADS];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, HR_THREAD_STACK_BYTES);

    int64_t base = n_items / nt;
    int64_t rem = n_items % nt;
    int64_t cur = 0;
    for (int t = 0; t < nt; t++) {
        int64_t chunk = base + (t < rem ? 1 : 0);
        args[t].fn = fn;
        args[t].start = cur;
        args[t].end = cur + chunk;
        args[t].tid = t;
        args[t].ctx = ctx;
        cur += chunk;
    }
    for (int t = 1; t < nt; t++) {
        pthread_create(&th[t], &attr, hr_pthread_entry, &args[t]);
    }
    fn(args[0].start, args[0].end, 0, ctx);
    for (int t = 1; t < nt; t++) {
        pthread_join(th[t], NULL);
    }
    pthread_attr_destroy(&attr);
}

/* Round-robin strided worker for heavy uneven workloads (e.g. prime sweeps)
 * Still 100% bitwise deterministic because item i writes ONLY to slot i! */
typedef void (*HRItemFn)(int64_t idx, int tid, void *ctx);

typedef struct {
    HRItemFn fn;
    int64_t n_items;
    int nt;
    int tid;
    void *ctx;
} HRStrideArg;

static void *hr_stride_entry(void *raw) {
    HRStrideArg *a = (HRStrideArg *)raw;
    for (int64_t i = a->tid; i < a->n_items; i += a->nt) {
        a->fn(i, a->tid, a->ctx);
    }
    return NULL;
}

static inline void hr_parallel_strided(int64_t n_items, int n_threads, HRItemFn fn, void *ctx) {
    if (n_items <= 0) return;
    int nt = hr_clamp_threads(n_threads, n_items);
    if (nt <= 1) {
        for (int64_t i = 0; i < n_items; i++) fn(i, 0, ctx);
        return;
    }
    pthread_t th[HR_MAX_THREADS];
    HRStrideArg args[HR_MAX_THREADS];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, HR_THREAD_STACK_BYTES);
    for (int t = 0; t < nt; t++) {
        args[t].fn = fn;
        args[t].n_items = n_items;
        args[t].nt = nt;
        args[t].tid = t;
        args[t].ctx = ctx;
    }
    for (int t = 1; t < nt; t++) {
        pthread_create(&th[t], &attr, hr_stride_entry, &args[t]);
    }
    for (int64_t i = 0; i < n_items; i += nt) fn(i, 0, ctx);
    for (int t = 1; t < nt; t++) {
        pthread_join(th[t], NULL);
    }
    pthread_attr_destroy(&attr);
}

/* -------------------------------------------------------------------------
 * Index-keyed SplitMix64 / PCG64 deterministic PRNG (zero thread-order dep.)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t state;
    uint64_t inc;
} HRRng;

static inline uint64_t hr_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t hr_pcg32(HRRng *rng) {
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + rng->inc;
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

static inline void hr_rng_seed(HRRng *rng, uint64_t base_seed, uint64_t stream_id) {
    uint64_t s0 = hr_splitmix64(base_seed ^ hr_splitmix64(stream_id + 1ULL));
    uint64_t s1 = hr_splitmix64(s0 ^ 0xd1b54a32d192ed03ULL);
    rng->state = 0ULL;
    rng->inc = (s1 << 1u) | 1ULL;
    (void)hr_pcg32(rng);
    rng->state += s0;
    (void)hr_pcg32(rng);
}

static inline double hr_rng_uniform01(HRRng *rng) {
    /* 53-bit uniform in (0, 1) strictly avoiding exact 0 for log() */
    uint64_t hi = (uint64_t)hr_pcg32(rng);
    uint64_t lo = (uint64_t)hr_pcg32(rng);
    uint64_t u53 = ((hi << 21) ^ (lo >> 11)) & ((1ULL << 53) - 1ULL);
    return ((double)u53 + 0.5) * (1.0 / 9007199254740992.0);
}

static inline void hr_rng_normal2(HRRng *rng, double *z0, double *z1) {
    double u1 = hr_rng_uniform01(rng);
    double u2 = hr_rng_uniform01(rng);
    double r = sqrt(-2.0 * log(u1));
    double ang = 6.283185307179586476925286766559 * u2;
    *z0 = r * cos(ang);
    *z1 = r * sin(ang);
}

#endif /* GLN_HR_COMMON_H */
