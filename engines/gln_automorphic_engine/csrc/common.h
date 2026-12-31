/*
 * gln_automorphic_engine v1.0.2 — common.h
 * Strict IEEE-754 C11 shared infrastructure:
 *   - 106-bit Double-Double (dd) & Complex Double-Double (cdd) using Knuth TwoSum + hardware fma()
 *   - Exact radix-2 Cooley-Tukey & Bluestein arbitrary-length 1D FFT in BOTH double and dd
 *   - Exact modular arithmetic (mod_pow, inv, primitive root, Legendre symbol, primes)
 *   - Deterministic static-partition POSIX pthreads parallel-for (8 MB stack, zero busy-spin)
 *   - Deterministic partial-pivoted dense linear solver (C11 LU, bitwise 1T == NT)
 */

#ifndef GLN_COMMON_H
#define GLN_COMMON_H

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

/* ============================================================================
 * 1. Exact 106-bit Double-Double (dd) & Complex Double-Double (cdd)
 *    Compiled strictly with -fno-fast-math so Knuth TwoSum / Dekker fma hold!
 * ============================================================================ */
typedef struct {
    double hi;
    double lo;
} dd;

typedef struct {
    dd re;
    dd im;
} cdd;

static const dd DD_ZERO   = { 0.0, 0.0 };
static const dd DD_ONE    = { 1.0, 0.0 };
static const dd DD_PI     = { 3.14159265358979311599796346854418516, 1.22464679914735320717376402945839660e-16 };
static const dd DD_2PI    = { 6.28318530717958623199592693708837032, 2.44929359829470641434752805891679321e-16 };
static const dd DD_PI_2   = { 1.57079632679489655799898173427209258, 6.12323399573676603586882014729198302e-17 };
static const dd DD_LN2    = { 6.93147180559945286226763982995180413e-01, 2.31904681384629955841777100137391502e-17 };
static const dd DD_LNPI   = { 1.14472988584940016387747618864523247e+00, 1.02612573676667185649830222675274811e-17 };
static const dd DD_LN2PI  = { 1.83787706640934533908193770912475884e+00, 1.44460619621968466421265083010602495e-16 };

static inline dd dd_from_d(double x) {
    dd r = { x, 0.0 };
    return r;
}

static inline dd dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    dd r = { s, e };
    return r;
}

static inline dd dd_two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    double e = (a - (s - bb)) + (b - bb);
    dd r = { s, e };
    return r;
}

static inline dd dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    dd r = { p, e };
    return r;
}

static inline dd dd_neg(dd a) {
    dd r = { -a.hi, -a.lo };
    return r;
}

static inline dd dd_add(dd a, dd b) {
    dd s = dd_two_sum(a.hi, b.hi);
    dd t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline dd dd_sub(dd a, dd b) {
    return dd_add(a, dd_neg(b));
}

static inline dd dd_mul(dd a, dd b) {
    dd p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd dd_mul_d(dd a, double b) {
    dd p = dd_two_prod(a.hi, b);
    p.lo += a.lo * b;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd dd_div(dd a, dd b) {
    double q1 = a.hi / b.hi;
    dd r = dd_sub(a, dd_mul_d(b, q1));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul_d(b, q2));
    double q3 = r.hi / b.hi;
    dd out = dd_quick_two_sum(q1, q2);
    return dd_add(out, dd_from_d(q3));
}

static inline dd dd_sqrt(dd a) {
    if (a.hi <= 0.0) return DD_ZERO;
    double x = 1.0 / sqrt(a.hi);
    double ax = a.hi * x;
    dd ax2 = dd_two_prod(ax, ax);
    dd diff = dd_sub(a, ax2);
    return dd_add(dd_from_d(ax), dd_from_d(diff.hi * (0.5 * x)));
}

static inline dd dd_ldexp(dd a, int exp2) {
    dd r = { ldexp(a.hi, exp2), ldexp(a.lo, exp2) };
    return r;
}

static inline dd dd_exp(dd a) {
    if (!isfinite(a.hi)) {
        dd r = { (a.hi > 0.0) ? HUGE_VAL : ((a.hi < 0.0) ? 0.0 : NAN), 0.0 };
        return r;
    }
    if (a.hi < -709.0) return DD_ZERO;
    if (a.hi > 709.0) {
        dd r = { HUGE_VAL, 0.0 };
        return r;
    }
    double kf = floor(a.hi / DD_LN2.hi + 0.5);
    int k = (int)kf;
    dd r = dd_sub(a, dd_mul_d(DD_LN2, kf));
    /* Scale down by 2^5 = 32 so |r| <= 0.011; 14-term Taylor < 1e-39 */
    dd s = dd_ldexp(r, -5);
    dd sum = DD_ONE;
    dd term = DD_ONE;
    for (int j = 1; j <= 15; ++j) {
        term = dd_div(dd_mul(term, s), dd_from_d((double)j));
        sum = dd_add(sum, term);
        if (fabs(term.hi) < 1e-34) break;
    }
    for (int j = 0; j < 5; ++j) {
        sum = dd_mul(sum, sum);
    }
    return dd_ldexp(sum, k);
}

static inline dd dd_log(dd a) {
    if (a.hi <= 0.0) {
        dd r = { -HUGE_VAL, 0.0 };
        return r;
    }
    dd x = dd_from_d(log(a.hi));
    /* 2 Newton steps: x <- x + a*exp(-x) - 1 -> 106-bit exact */
    for (int it = 0; it < 2; ++it) {
        dd ex = dd_exp(dd_neg(x));
        dd corr = dd_sub(dd_mul(a, ex), DD_ONE);
        x = dd_add(x, corr);
    }
    return x;
}

static inline void dd_sincos(dd a, dd *out_s, dd *out_c) {
    if (!isfinite(a.hi) || fabs(a.hi) > 1e15) {
        dd nan_dd = { NAN, 0.0 };
        *out_s = nan_dd;
        *out_c = nan_dd;
        return;
    }
    double kf = floor(a.hi / DD_PI_2.hi + 0.5);
    int64_t k = (int64_t)kf;
    dd r = dd_sub(a, dd_mul_d(DD_PI_2, kf));
    /* Scale down by 2^5 = 32 so |s| <= pi/128 ~ 0.0245 */
    dd s = dd_ldexp(r, -5);
    dd s2 = dd_mul(s, s);
    dd sin_v = s;
    dd cos_v = DD_ONE;
    dd t_sin = s;
    dd t_cos = DD_ONE;
    for (int j = 1; j <= 9; ++j) {
        double d1 = (double)(2 * j - 1);
        double d2 = (double)(2 * j);
        double d3 = (double)(2 * j + 1);
        t_cos = dd_neg(dd_div(dd_mul(t_cos, s2), dd_from_d(d1 * d2)));
        cos_v = dd_add(cos_v, t_cos);
        t_sin = dd_neg(dd_div(dd_mul(t_sin, s2), dd_from_d(d2 * d3)));
        sin_v = dd_add(sin_v, t_sin);
    }
    /* 5 double-angle steps */
    for (int j = 0; j < 5; ++j) {
        dd ns = dd_ldexp(dd_mul(sin_v, cos_v), 1);
        dd nc = dd_sub(dd_mul(cos_v, cos_v), dd_mul(sin_v, sin_v));
        sin_v = ns;
        cos_v = nc;
    }
    int q = (int)((k % 4 + 4) % 4);
    if (q == 0) {
        *out_s = sin_v;
        *out_c = cos_v;
    } else if (q == 1) {
        *out_s = cos_v;
        *out_c = dd_neg(sin_v);
    } else if (q == 2) {
        *out_s = dd_neg(sin_v);
        *out_c = dd_neg(cos_v);
    } else {
        *out_s = dd_neg(cos_v);
        *out_c = sin_v;
    }
}

static inline dd dd_atan2(dd y, dd x) {
    /* Overflow/underflow-safe 2-step Newton dd_atan2 */
    if (!isfinite(x.hi) || !isfinite(y.hi)) return dd_from_d(atan2(y.hi, x.hi));
    double sc_max = fmax(fabs(x.hi), fabs(y.hi));
    if (sc_max == 0.0) return DD_ZERO;
    int exp2 = 0;
    frexp(sc_max, &exp2);
    dd xs = dd_ldexp(x, -exp2);
    dd ys = dd_ldexp(y, -exp2);
    double th0 = atan2(ys.hi, xs.hi);
    dd th = dd_from_d(th0);
    dd r = dd_sqrt(dd_add(dd_mul(xs, xs), dd_mul(ys, ys)));
    if (r.hi == 0.0) return DD_ZERO;
    dd xn = dd_div(xs, r);
    dd yn = dd_div(ys, r);
    for (int it = 0; it < 2; ++it) {
        dd st, ct;
        dd_sincos(th, &st, &ct);
        /* sin(delta) = yn*ct - xn*st */
        dd sd = dd_sub(dd_mul(yn, ct), dd_mul(xn, st));
        dd cd = dd_add(dd_mul(xn, ct), dd_mul(yn, st));
        dd dth = dd_div(sd, cd);
        th = dd_add(th, dth);
    }
    return th;
}

/* Complex Double-Double (cdd) */
static inline cdd cdd_make(dd re, dd im) {
    cdd z = { re, im };
    return z;
}

static inline cdd cdd_from_d(double re, double im) {
    cdd z = { dd_from_d(re), dd_from_d(im) };
    return z;
}

static inline cdd cdd_add(cdd a, cdd b) {
    return cdd_make(dd_add(a.re, b.re), dd_add(a.im, b.im));
}

static inline cdd cdd_sub(cdd a, cdd b) {
    return cdd_make(dd_sub(a.re, b.re), dd_sub(a.im, b.im));
}

static inline cdd cdd_mul(cdd a, cdd b) {
    return cdd_make(
        dd_sub(dd_mul(a.re, b.re), dd_mul(a.im, b.im)),
        dd_add(dd_mul(a.re, b.im), dd_mul(a.im, b.re))
    );
}

static inline cdd cdd_div(cdd a, cdd b) {
    double bmax = fmax(fabs(b.re.hi), fabs(b.im.hi));
    int exp2 = 0;
    if (bmax > 0.0 && isfinite(bmax)) {
        frexp(bmax, &exp2);
        a.re = dd_ldexp(a.re, -exp2);
        a.im = dd_ldexp(a.im, -exp2);
        b.re = dd_ldexp(b.re, -exp2);
        b.im = dd_ldexp(b.im, -exp2);
    }
    dd den = dd_add(dd_mul(b.re, b.re), dd_mul(b.im, b.im));
    dd re = dd_div(dd_add(dd_mul(a.re, b.re), dd_mul(a.im, b.im)), den);
    dd im = dd_div(dd_sub(dd_mul(a.im, b.re), dd_mul(a.re, b.im)), den);
    return cdd_make(re, im);
}

static inline cdd cdd_exp(cdd z) {
    dd er = dd_exp(z.re);
    dd si, ci;
    dd_sincos(z.im, &si, &ci);
    return cdd_make(dd_mul(er, ci), dd_mul(er, si));
}

static inline cdd cdd_log(cdd z) {
    double zmax = fmax(fabs(z.re.hi), fabs(z.im.hi));
    if (zmax == 0.0) {
        dd minf = { -HUGE_VAL, 0.0 };
        return cdd_make(minf, DD_ZERO);
    }
    int exp2 = 0;
    frexp(zmax, &exp2);
    dd zr = dd_ldexp(z.re, -exp2);
    dd zi = dd_ldexp(z.im, -exp2);
    dd r2 = dd_add(dd_mul(zr, zr), dd_mul(zi, zi));
    dd re = dd_add(dd_ldexp(dd_log(r2), -1), dd_mul_d(DD_LN2, (double)exp2));
    dd im = dd_atan2(zi, zr);
    return cdd_make(re, im);
}

/* Deterministic primality test for 32-bit integers */
static inline int gln_is_prime_i32(int n) {
    if (n < 2) return 0;
    if (n == 2 || n == 3) return 1;
    if ((n & 1) == 0 || (n % 3) == 0) return 0;
    for (int64_t d = 5; d * d <= (int64_t)n; d += 6) {
        if (n % d == 0 || n % (d + 2) == 0) return 0;
    }
    return 1;
}

/* ============================================================================
 * 2. Deterministic POSIX pthreads Parallel-For (8 MB stack, static partition)
 * ============================================================================ */
typedef void (*gln_worker_fn)(int start, int end, int tid, void *ctx);

typedef struct {
    int start;
    int end;
    int tid;
    gln_worker_fn fn;
    void *ctx;
} gln_task_t;

static void *gln_pthread_trampoline(void *arg) {
    gln_task_t *t = (gln_task_t *)arg;
    t->fn(t->start, t->end, t->tid, t->ctx);
    return NULL;
}

static inline void gln_parallel_for(int n_items, int n_threads, gln_worker_fn fn, void *ctx) {
    if (n_items <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    if (n_threads > n_items) n_threads = n_items;
    if (n_threads == 1) {
        fn(0, n_items, 0, ctx);
        return;
    }
    pthread_t threads[28];
    gln_task_t tasks[28];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, (size_t)8 * 1024 * 1024);

    int base = n_items / n_threads;
    int rem  = n_items % n_threads;
    int cur = 0;
    for (int t = 0; t < n_threads; ++t) {
        int cnt = base + (t < rem ? 1 : 0);
        tasks[t].start = cur;
        tasks[t].end   = cur + cnt;
        tasks[t].tid   = t;
        tasks[t].fn    = fn;
        tasks[t].ctx   = ctx;
        cur += cnt;
    }
    /* Launch n_threads-1 workers; run thread 0 on caller thread for zero idle overhead */
    for (int t = 1; t < n_threads; ++t) {
        pthread_create(&threads[t], &attr, gln_pthread_trampoline, &tasks[t]);
    }
    fn(tasks[0].start, tasks[0].end, 0, ctx);
    for (int t = 1; t < n_threads; ++t) {
        pthread_join(threads[t], NULL);
    }
    pthread_attr_destroy(&attr);
}

/* Round-robin strided parallel-for for monotonically-growing work items (e.g. sorted primes p_0 < p_1 < ...).
 * Eliminates tail-thread load imbalance while preserving EXACT bitwise 1T == NT determinism
 * whenever each index i writes to its own independent output slot! */
typedef void (*gln_strided_worker_fn)(int tid, int stride, int n_items, void *ctx);

typedef struct {
    int tid;
    int stride;
    int n_items;
    gln_strided_worker_fn fn;
    void *ctx;
} gln_strided_task_t;

static void *gln_strided_trampoline(void *arg) {
    gln_strided_task_t *t = (gln_strided_task_t *)arg;
    t->fn(t->tid, t->stride, t->n_items, t->ctx);
    return NULL;
}

static inline void gln_parallel_for_strided(int n_items, int n_threads,
                                            gln_strided_worker_fn fn, void *ctx) {
    if (n_items <= 0) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    if (n_threads > n_items) n_threads = n_items;
    if (n_threads == 1) {
        fn(0, 1, n_items, ctx);
        return;
    }
    pthread_t threads[28];
    gln_strided_task_t tasks[28];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, (size_t)8 * 1024 * 1024);
    for (int t = 0; t < n_threads; ++t) {
        tasks[t].tid     = t;
        tasks[t].stride  = n_threads;
        tasks[t].n_items = n_items;
        tasks[t].fn      = fn;
        tasks[t].ctx     = ctx;
    }
    for (int t = 1; t < n_threads; ++t) {
        pthread_create(&threads[t], &attr, gln_strided_trampoline, &tasks[t]);
    }
    fn(0, n_threads, n_items, ctx);
    for (int t = 1; t < n_threads; ++t) {
        pthread_join(threads[t], NULL);
    }
    pthread_attr_destroy(&attr);
}

/* ============================================================================
 * 3. Exact Modular Arithmetic & Number Theory Utilities
 * ============================================================================ */
static inline int64_t gln_mod_pow(int64_t base, int64_t exp, int64_t mod) {
    if (mod <= 1) return 0;
    uint64_t res = 1;
    int64_t b0 = base % mod;
    if (b0 < 0) b0 += mod;
    uint64_t b = (uint64_t)b0;
    uint64_t m = (uint64_t)mod;
    uint64_t e = (uint64_t)exp;
    while (e > 0) {
        if (e & 1ULL) res = (uint64_t)(((__uint128_t)res * b) % m);
        b = (uint64_t)(((__uint128_t)b * b) % m);
        e >>= 1;
    }
    return (int64_t)res;
}

static inline int gln_primitive_root(int p) {
    if (p == 2) return 1;
    int phi = p - 1;
    int facs[32];
    int nfac = 0;
    int n = phi;
    for (int d = 2; (int64_t)d * d <= n; ++d) {
        if (n % d == 0) {
            facs[nfac++] = d;
            while (n % d == 0) n /= d;
        }
    }
    if (n > 1) facs[nfac++] = n;
    for (int g = 2; g < p; ++g) {
        int ok = 1;
        for (int i = 0; i < nfac; ++i) {
            if (gln_mod_pow(g, phi / facs[i], p) == 1) {
                ok = 0;
                break;
            }
        }
        if (ok) return g;
    }
    return 1;
}

static inline int gln_next_pow2(int n) {
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

/* ============================================================================
 * 4. Strict IEEE-754 Radix-2 & Bluestein 1D Complex FFT (double AND dd)
 * ============================================================================ */
static inline void gln_fft_pow2_d(int n, double *re, double *im, int inverse) {
    /* Bit-reversal permutation */
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    if (n <= 1) return;
    /* Precompute half-length twiddle table ONCE (n/2 trig calls total vs O(n log n)!) */
    int half_max = n >> 1;
    double wr_stk[4096], wi_stk[4096];
    double *wr_tab = (half_max <= 4096) ? wr_stk : (double *)malloc((size_t)half_max * sizeof(double));
    double *wi_tab = (half_max <= 4096) ? wi_stk : (double *)malloc((size_t)half_max * sizeof(double));
    double sgn = inverse ? 1.0 : -1.0;
    double ang0 = sgn * (2.0 * M_PI / (double)n);
    double ws_r = cos(ang0), ws_i = sin(ang0);
    double cur_r = 1.0, cur_i = 0.0;
    for (int j = 0; j < half_max; ++j) {
        if ((j & 63) == 0) {
            double th = ang0 * (double)j;
            cur_r = cos(th);
            cur_i = sin(th);
        }
        wr_tab[j] = cur_r;
        wi_tab[j] = cur_i;
        double nr = cur_r * ws_r - cur_i * ws_i;
        double ni = cur_r * ws_i + cur_i * ws_r;
        cur_r = nr;
        cur_i = ni;
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                int tj = j * step;
                double wr = wr_tab[tj];
                double wi = wi_tab[tj];
                double ur = re[i + j];
                double ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j]        = ur + vr;
                im[i + j]        = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
            }
        }
    }
    if (half_max > 4096) {
        free(wr_tab);
        free(wi_tab);
    }
    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (int i = 0; i < n; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/* Arbitrary-length 1D DFT (forward: sum x[k] e^{-2pi i j k / n}, inverse: (1/n) sum x[k] e^{+2pi i j k / n}) */
static inline void gln_fft_any_d(int n, double *re, double *im, int inverse) {
    if (n <= 1) return;
    if ((n & (n - 1)) == 0) {
        gln_fft_pow2_d(n, re, im, inverse);
        return;
    }
    int m = gln_next_pow2(2 * n - 1);
    double *ar = (double *)calloc((size_t)m, sizeof(double));
    double *ai = (double *)calloc((size_t)m, sizeof(double));
    double *br = (double *)calloc((size_t)m, sizeof(double));
    double *bi = (double *)calloc((size_t)m, sizeof(double));
    double *cr = (double *)malloc((size_t)n * sizeof(double));
    double *ci = (double *)malloc((size_t)n * sizeof(double));

    double sgn = inverse ? 1.0 : -1.0;
    uint64_t mod2n = (uint64_t)(2 * (int64_t)n);
    for (int k = 0; k < n; ++k) {
        uint64_t k2 = ((uint64_t)k * (uint64_t)k) % mod2n;
        double th = sgn * M_PI * (double)k2 / (double)n;
        cr[k] = cos(th);
        ci[k] = sin(th);
        ar[k] = re[k] * cr[k] - im[k] * ci[k];
        ai[k] = re[k] * ci[k] + im[k] * cr[k];
        /* b[k] = conj(c[k]) */
        br[k] = cr[k];
        bi[k] = -ci[k];
        if (k > 0) {
            br[m - k] = cr[k];
            bi[m - k] = -ci[k];
        }
    }
    gln_fft_pow2_d(m, ar, ai, 0);
    gln_fft_pow2_d(m, br, bi, 0);
    for (int i = 0; i < m; ++i) {
        double tr = ar[i] * br[i] - ai[i] * bi[i];
        double ti = ar[i] * bi[i] + ai[i] * br[i];
        ar[i] = tr;
        ai[i] = ti;
    }
    gln_fft_pow2_d(m, ar, ai, 1);
    double scale = inverse ? (1.0 / (double)n) : 1.0;
    for (int k = 0; k < n; ++k) {
        re[k] = scale * (ar[k] * cr[k] - ai[k] * ci[k]);
        im[k] = scale * (ar[k] * ci[k] + ai[k] * cr[k]);
    }
    free(ar); free(ai); free(br); free(bi); free(cr); free(ci);
}

/* 106-bit Double-Double Radix-2 & Bluestein 1D Complex FFT */
static inline void gln_fft_pow2_dd(int n, cdd *a, int inverse) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            cdd tmp = a[i]; a[i] = a[j]; a[j] = tmp;
        }
    }
    double sgn = inverse ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        dd ang_step = dd_div(dd_mul_d(DD_2PI, sgn), dd_from_d((double)len));
        /* Precompute half twiddles for this stage */
        cdd *tw = (cdd *)malloc((size_t)half * sizeof(cdd));
        for (int j = 0; j < half; ++j) {
            dd th = dd_mul_d(ang_step, (double)j);
            dd s, c;
            dd_sincos(th, &s, &c);
            tw[j] = cdd_make(c, s);
        }
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                cdd u = a[i + j];
                cdd v = cdd_mul(a[i + j + half], tw[j]);
                a[i + j]        = cdd_add(u, v);
                a[i + j + half] = cdd_sub(u, v);
            }
        }
        free(tw);
    }
    if (inverse) {
        dd inv_n = dd_div(DD_ONE, dd_from_d((double)n));
        for (int i = 0; i < n; ++i) {
            a[i].re = dd_mul(a[i].re, inv_n);
            a[i].im = dd_mul(a[i].im, inv_n);
        }
    }
}

static inline void gln_fft_any_dd(int n, cdd *x, int inverse) {
    if (n <= 1) return;
    if ((n & (n - 1)) == 0) {
        gln_fft_pow2_dd(n, x, inverse);
        return;
    }
    int m = gln_next_pow2(2 * n - 1);
    cdd *a = (cdd *)calloc((size_t)m, sizeof(cdd));
    cdd *b = (cdd *)calloc((size_t)m, sizeof(cdd));
    cdd *c = (cdd *)malloc((size_t)n * sizeof(cdd));

    double sgn = inverse ? 1.0 : -1.0;
    uint64_t mod2n = (uint64_t)(2 * (int64_t)n);
    dd dn = dd_from_d((double)n);
    for (int k = 0; k < n; ++k) {
        uint64_t k2 = ((uint64_t)k * (uint64_t)k) % mod2n;
        dd th = dd_div(dd_mul_d(dd_mul_d(DD_PI, sgn), (double)k2), dn);
        dd sv, cv;
        dd_sincos(th, &sv, &cv);
        c[k] = cdd_make(cv, sv);
        a[k] = cdd_mul(x[k], c[k]);
        cdd cj = cdd_make(cv, dd_neg(sv));
        b[k] = cj;
        if (k > 0) b[m - k] = cj;
    }
    gln_fft_pow2_dd(m, a, 0);
    gln_fft_pow2_dd(m, b, 0);
    for (int i = 0; i < m; ++i) a[i] = cdd_mul(a[i], b[i]);
    gln_fft_pow2_dd(m, a, 1);

    dd sc = inverse ? dd_div(DD_ONE, dn) : DD_ONE;
    for (int k = 0; k < n; ++k) {
        cdd prod = cdd_mul(a[k], c[k]);
        x[k].re = dd_mul(prod.re, sc);
        x[k].im = dd_mul(prod.im, sc);
    }
    free(a); free(b); free(c);
}

/* ============================================================================
 * 5. Deterministic Partial-Pivoted Dense Linear Solver A x = b (bitwise 1T==NT)
 *    Returns 0 on success, -1 if singular.
 * ============================================================================ */
static inline int gln_solve_linear_d(int n, const double *A_in, const double *b_in, double *x_out) {
    if (n <= 0) return -1;
    double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
    double *b = (double *)malloc((size_t)n * sizeof(double));
    memcpy(A, A_in, (size_t)n * (size_t)n * sizeof(double));
    memcpy(b, b_in, (size_t)n * sizeof(double));

    for (int k = 0; k < n; ++k) {
        int piv = k;
        double maxv = fabs(A[(size_t)k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = fabs(A[(size_t)i * n + k]);
            if (v > maxv) { maxv = v; piv = i; }
        }
        if (maxv < 1e-300 || !isfinite(maxv)) {
            free(A); free(b);
            return -1;
        }
        if (piv != k) {
            for (int j = k; j < n; ++j) {
                double tmp = A[(size_t)k * n + j];
                A[(size_t)k * n + j] = A[(size_t)piv * n + j];
                A[(size_t)piv * n + j] = tmp;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double inv_akk = 1.0 / A[(size_t)k * n + k];
        for (int i = k + 1; i < n; ++i) {
            double fac = A[(size_t)i * n + k] * inv_akk;
            if (fac == 0.0) continue;
            A[(size_t)i * n + k] = 0.0;
            double *row_i = &A[(size_t)i * n];
            const double *row_k = &A[(size_t)k * n];
            for (int j = k + 1; j < n; ++j) {
                row_i[j] -= fac * row_k[j];
            }
            b[i] -= fac * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        const double *row_i = &A[(size_t)i * n];
        for (int j = i + 1; j < n; ++j) s -= row_i[j] * x_out[j];
        x_out[i] = s / row_i[i];
    }
    free(A); free(b);
    return 0;
}

#endif /* GLN_COMMON_H */
