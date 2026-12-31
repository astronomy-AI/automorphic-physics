/*
 * lg_metaplectic_kl.c — Pillar 3 C11 Core for gln_langlands_gravity_engine v1.0.1
 *
 * Metaplectic & Weil-Representation AdS_2/Z_c Kloosterman-Rademacher Engine:
 *  - 28T bitwise-deterministic O(c log c) Quadratic Gauss-Sum Weil Kloosterman K_c^{(m)}
 *    for arbitrary index m >= 1 (level N = 4m), exact 8-octant phase reduction & Kahan summation
 *  - 28T bitwise-deterministic Dedekind-eta^r multiplier Kloosterman (r in Z, incl. M_24 r=3,
 *    1/Delta r=24, and general 5-CHL eta^a(tau)*eta^b(N*tau) twisted Kloosterman sums)
 *  - 28T bitwise-deterministic classical SL_2(Z) Kloosterman S(m, n; c)
 *  - Overflow-safe log-scaled modified Bessel I_nu(x) (arbitrary real nu >= 0, x in (0, 1e6])
 *  - 106-bit DD compensated Rademacher sharp & smooth-shell summatory engine
 *
 * Strictly IEEE-754 compliant (-fno-fast-math -ffp-contract=off), 0 UB, bitwise 1T==12T==28T.
 */
#include "lg_common.h"

/* ============================================================================
 * 1. Exact O(log c) Quadratic Gauss Sum G(A, B; c) & Weil Multiplier M^{-1}
 * ============================================================================ */

static inline void gauss_odd(int64_t A, int64_t B, int64_t c, double *re, double *im) {
    if (c == 1) {
        *re = 1.0; *im = 0.0;
        return;
    }
    int64_t Am = A % c;
    if (Am < 0) Am += c;
    int64_t A2 = (2 * Am) % c;
    int64_t inv2A = lg_modinv64(A2, c);
    int64_t Bm = (-B) % c;
    if (Bm < 0) Bm += c;
    int64_t r0 = (int64_t)(((__int128)Bm * inv2A) % c);
    int64_t ph = (int64_t)(((-(__int128)Am * r0 % c) * r0) % c);
    if (ph < 0) ph += c;
    double cp, sp;
    lg_sincos_2pi_frac(ph, c, &cp, &sp);
    int j = lg_jacobi64(Am, c);
    double mag = (double)j * sqrt((double)c);
    if ((c & 3) == 1) {
        *re = mag * cp;
        *im = mag * sp;
    } else {
        *re = -mag * sp;
        *im = mag * cp;
    }
}

static inline void gauss_2pow(int64_t A, int64_t B, int e, double *re, double *im) {
    if (e == 1) {
        *re = (((A + B) & 1) == 0) ? 2.0 : 0.0;
        *im = 0.0;
        return;
    }
    if ((B & 1) != 0) {
        *re = 0.0; *im = 0.0;
        return;
    }
    int64_t c = ((int64_t)1) << e;
    int64_t b = B >> 1;
    int64_t Am = A & (c - 1);
    int64_t invA = lg_modinv64(Am, c);
    int64_t bm = b & (c - 1);
    int64_t ph = (int64_t)(((-(__int128)bm * bm % c) * invA) % c);
    if (ph < 0) ph += c;
    double cp, sp;
    lg_sincos_2pi_frac(ph, c, &cp, &sp);

    double g0r, g0i;
    if ((e & 1) == 0) {
        double sc = (double)(((int64_t)1) << (e >> 1));
        g0r = sc;
        g0i = ((Am & 3) == 1) ? sc : -sc;
    } else {
        double sc = (double)(((int64_t)1) << ((e + 1) >> 1));
        double c8, s8;
        lg_sincos_2pi_frac(Am & 7, 8, &c8, &s8);
        g0r = sc * c8;
        g0i = sc * s8;
    }
    *re = cp * g0r - sp * g0i;
    *im = cp * g0i + sp * g0r;
}

static inline void gauss_general(int64_t A, int64_t B, int64_t c, double *re, double *im) {
    int64_t g = lg_gcd64(A, c);
    if (B % g != 0) {
        *re = 0.0; *im = 0.0;
        return;
    }
    A /= g; B /= g; c /= g;
    if (c == 1) {
        *re = (double)g; *im = 0.0;
        return;
    }
    int e = 0;
    int64_t c_odd = c;
    while ((c_odd & 1) == 0) {
        c_odd >>= 1;
        e++;
    }
    double r1, i1, r2, i2;
    if (e == 0) {
        gauss_odd(A, B, c_odd, &r1, &i1);
        *re = (double)g * r1; *im = (double)g * i1;
        return;
    }
    if (c_odd == 1) {
        gauss_2pow(A, B, e, &r1, &i1);
        *re = (double)g * r1; *im = (double)g * i1;
        return;
    }
    int64_t p2 = ((int64_t)1) << e;
    int64_t A_even = (int64_t)(((__int128)A * c_odd) & (p2 - 1));
    int64_t A_odd = (int64_t)(((__int128)A * (p2 % c_odd)) % c_odd);
    gauss_2pow(A_even, B, e, &r1, &i1);
    gauss_odd(A_odd, B, c_odd, &r2, &i2);
    *re = (double)g * (r1 * r2 - i1 * i2);
    *im = (double)g * (r1 * i2 + i1 * r2);
}

static void kl_weil_one(int64_t m_idx, int64_t n_num, int64_t m_num, int64_t c,
                        int64_t nu, int64_t mu, double *out_re, double *out_im) {
    /* Fused O(c log c) Weil Kloosterman: combines p0 = (a*mu^2 - 2*mu*nu + d*nu^2)/(4*m*c)
     * with ph = (n_num*d + m_num*a)/(4*m*c) into ONE single exact trig call per d,
     * and pulls fac * (1 - i) = e^{-i pi/4} / sqrt(2*m*c) outside the loop! */
    int64_t mod4mc = 4 * m_idx * c;
    int64_t c_a = (int64_t)((((__int128)mu * mu + (__int128)m_num) % mod4mc + mod4mc) % mod4mc);
    int64_t c_d = (int64_t)((((__int128)nu * nu + (__int128)n_num) % mod4mc + mod4mc) % mod4mc);
    int64_t c_0 = (int64_t)(((-2 * (__int128)mu * nu) % mod4mc + mod4mc) % mod4mc);
    int64_t m_mod_c = m_idx % c;
    int64_t mu_mod_c = ((mu % c) + c) % c;
    int64_t nu_mod_c = ((nu % c) + c) % c;
    /* Kahan compensated summation for high-c accuracy */
    double tr = 0.0, cr_comp = 0.0;
    double ti = 0.0, ci_comp = 0.0;
    for (int64_t d = 0; d < c; d++) {
        if (c > 1 && lg_gcd64(d, c) != 1) continue;
        int64_t a = (c == 1) ? 0 : lg_modinv64(d, c);
        int64_t A = (int64_t)(((__int128)a * m_mod_c) % c);
        int64_t B = (int64_t)((((__int128)a * mu_mod_c - nu_mod_c) % c + c) % c);
        double gr, gi;
        gauss_general(A, B, c, &gr, &gi);
        if (gr == 0.0 && gi == 0.0) continue;
        __int128 ph = ((__int128)a * c_a + (__int128)d * c_d + (__int128)c_0) % mod4mc;
        int64_t arg = (int64_t)ph;
        if (arg < 0) arg += mod4mc;
        double cp, sp;
        lg_sincos_2pi_frac(arg, mod4mc, &cp, &sp);
        double dr = cp * gr - sp * gi;
        double di = cp * gi + sp * gr;
        double yr = dr - cr_comp; double tr2 = tr + yr; cr_comp = (tr2 - tr) - yr; tr = tr2;
        double yi = di - ci_comp; double ti2 = ti + yi; ci_comp = (ti2 - ti) - yi; ti = ti2;
    }
    double fac = 1.0 / (2.0 * sqrt((double)m_idx * (double)c));
    *out_re = fac * (tr + ti);
    *out_im = fac * (ti - tr);
}

/* ============================================================================
 * 2. Dedekind Sum & General eta^r / M_24 / Classical Kloosterman Sums
 * ============================================================================ */

static inline int64_t dedekind_12ks(int64_t h, int64_t k) {
    int64_t hs[64], ks[64];
    int depth = 0;
    h %= k;
    if (h < 0) h += k;
    while (h > 0 && k > 1) {
        hs[depth] = h;
        ks[depth] = k;
        depth++;
        int64_t nh = k % h;
        k = h;
        h = nh;
    }
    int64_t S = 0;
    for (int i = depth - 1; i >= 0; i--) {
        int64_t hi = hs[i], ki = ks[i];
        __int128 num = (__int128)hi * hi + (__int128)ki * ki + 1
                     - 3 * (__int128)hi * ki - (__int128)ki * S;
        S = (int64_t)(num / hi);
    }
    return S;
}

int64_t lg_dedekind_12ks(int64_t h, int64_t k) {
    if (k <= 0 || lg_gcd64(h, k) != 1) return INT64_MIN;
    return dedekind_12ks(h, k);
}

/* Exact eta^r multiplier Kloosterman sum:
 *   K_c^{(eta^r)}(n_num, m_num) = sum_{gcd(d,c)=1} v_{eta^r}(a,b,c,d) * exp(2*pi*i*(m_num*a + n_num*d)/(24*c))
 * where v_{eta^r}(a,b,c,d) = exp(2*pi*i * r*(a + d - 12*c*s(d,c))/(24*c)) * exp(-pi*i*r/4).
 * Here we return the un-rotated sum WITHOUT the global c-independent exp(-pi*i*r/4) factor,
 * matching standard Rademacher notation (for M_24: r=3, m_num=-3, n_num=24*n-3 -> exact real sum!). */
static void kl_eta_power_one(int64_t r_pow, int64_t n_num, int64_t m_num, int64_t c,
                             double *out_re, double *out_im) {
    if (c == 1) {
        *out_re = 1.0; *out_im = 0.0;
        return;
    }
    int64_t mod24c = 24 * c;
    double tr = 0.0, cr_c = 0.0;
    double ti = 0.0, ci_c = 0.0;
    for (int64_t d = 1; d < c; d++) {
        if (lg_gcd64(d, c) != 1) continue;
        int64_t a = lg_modinv64(d, c);
        int64_t S = dedekind_12ks(d, c);
        __int128 num = (__int128)r_pow * ((__int128)a + d - S) + (__int128)m_num * a + (__int128)n_num * d;
        int64_t arg = (int64_t)(num % mod24c);
        if (arg < 0) arg += mod24c;
        double cs, sn;
        lg_sincos_2pi_frac(arg, mod24c, &cs, &sn);
        double yr = cs - cr_c; double tr2 = tr + yr; cr_c = (tr2 - tr) - yr; tr = tr2;
        double yi = sn - ci_c; double ti2 = ti + yi; ci_c = (ti2 - ti) - yi; ti = ti2;
    }
    *out_re = tr;
    *out_im = ti;
}

/* Fast M_24 exact real Kloosterman sum (r=3, m_num=-3, n_num=24*n-3): a cancels identically! */
static double kl_m24_fast_one(int64_t n, int64_t c) {
    if (c == 1) return 1.0;
    int64_t mod8c = 8 * c;
    double tr = 0.0, cr_c = 0.0;
    for (int64_t d = 1; d < c; d++) {
        if (lg_gcd64(d, c) != 1) continue;
        int64_t S = dedekind_12ks(d, c);
        __int128 num = (__int128)(8 * n) * d - (__int128)S;
        int64_t arg = (int64_t)(num % mod8c);
        if (arg < 0) arg += mod8c;
        double cs, sn;
        lg_sincos_2pi_frac(arg, mod8c, &cs, &sn);
        (void)sn;
        double yr = cs - cr_c; double tr2 = tr + yr; cr_c = (tr2 - tr) - yr; tr = tr2;
    }
    return tr;
}

/* Classical SL_2(Z) Kloosterman sum S(m, n; c) */
static double kl_classical_one(int64_t m, int64_t n, int64_t c) {
    if (c == 1) return 1.0;
    double tr = 0.0, cr_c = 0.0;
    for (int64_t d = 1; d < c; d++) {
        if (lg_gcd64(d, c) != 1) continue;
        int64_t a = lg_modinv64(d, c);
        __int128 num = (__int128)m * a + (__int128)n * d;
        int64_t arg = (int64_t)(num % c);
        if (arg < 0) arg += c;
        double cs, sn;
        lg_sincos_2pi_frac(arg, c, &cs, &sn);
        (void)sn;
        double yr = cs - cr_c; double tr2 = tr + yr; cr_c = (tr2 - tr) - yr; tr = tr2;
    }
    return tr;
}

/* Parallel cyclic-strided dispatcher (disjoint c slots -> 100% bitwise 1T==12T==28T!) */
typedef struct {
    int mode; /* 0 = weil, 1 = eta_power, 2 = m24_fast, 3 = classical */
    int64_t p1, p2, p3, p4, p5;
    int64_t c_start, c_end;
    int tid, n_threads;
    double *out_re;
    double *out_im;
} KlBatchTask;

static void *kl_batch_worker(void *arg) {
    KlBatchTask *t = (KlBatchTask *)arg;
    /* Cyclic striding balances O(c) work automatically across all 28 threads with zero scheduling skew! */
    for (int64_t c = t->c_start + t->tid; c <= t->c_end; c += t->n_threads) {
        int64_t idx = c - t->c_start;
        double re = 0.0, im = 0.0;
        if (t->mode == 0) {
            kl_weil_one(t->p1, t->p2, t->p3, c, t->p4, t->p5, &re, &im);
            t->out_re[idx] = re;
            t->out_im[idx] = im;
        } else if (t->mode == 1) {
            kl_eta_power_one(t->p1, t->p2, t->p3, c, &re, &im);
            t->out_re[idx] = re;
            t->out_im[idx] = im;
        } else if (t->mode == 2) {
            t->out_re[idx] = kl_m24_fast_one(t->p1, c);
        } else {
            t->out_re[idx] = kl_classical_one(t->p1, t->p2, c);
        }
    }
    return NULL;
}

static int run_kl_batch(int mode, int64_t p1, int64_t p2, int64_t p3, int64_t p4, int64_t p5,
                        int64_t c_start, int64_t c_end, int n_threads,
                        double *out_re, double *out_im) {
    if (c_start < 1 || c_end < c_start) return -1;
    int64_t count = c_end - c_start + 1;
    int nt = lg_clamp_threads(n_threads);
    if (count < nt) nt = (int)count;
    pthread_t th[LG_MAX_THREADS];
    KlBatchTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (KlBatchTask){mode, p1, p2, p3, p4, p5, c_start, c_end, i, nt, out_re, out_im};
    }
    if (nt == 1) {
        kl_batch_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, kl_batch_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    return 0;
}

int lg_kl_weil_batch(int64_t m_idx, int64_t n_num, int64_t m_num, int64_t nu, int64_t mu,
                       int64_t c_start, int64_t c_end, int n_threads,
                       double *out_re, double *out_im) {
    if (m_idx < 1 || c_start < 1 || c_end < c_start) return -1;
    /* Overflow guard on 4 * m_idx * c_end */
    if ((__int128)4 * m_idx * c_end > (__int128)(INT64_MAX / 2)) return -2;
    return run_kl_batch(0, m_idx, n_num, m_num, nu, mu, c_start, c_end, n_threads, out_re, out_im);
}

int lg_kl_eta_power_batch(int64_t r_pow, int64_t n_num, int64_t m_num,
                            int64_t c_start, int64_t c_end, int n_threads,
                            double *out_re, double *out_im) {
    if (c_start < 1 || c_end < c_start) return -1;
    if ((__int128)24 * c_end > (__int128)(INT64_MAX / 2)) return -2;
    return run_kl_batch(1, r_pow, n_num, m_num, 0, 0, c_start, c_end, n_threads, out_re, out_im);
}

int lg_kl_m24_batch(int64_t n, int64_t c_start, int64_t c_end, int n_threads, double *out_re) {
    if (c_start < 1 || c_end < c_start) return -1;
    if ((__int128)8 * c_end > (__int128)(INT64_MAX / 2)) return -2;
    return run_kl_batch(2, n, 0, 0, 0, 0, c_start, c_end, n_threads, out_re, NULL);
}

int lg_kl_classical_batch(int64_t m, int64_t n, int64_t c_start, int64_t c_end, int n_threads, double *out_re) {
    if (c_start < 1 || c_end < c_start) return -1;
    return run_kl_batch(3, m, n, 0, 0, 0, c_start, c_end, n_threads, out_re, NULL);
}

/* ============================================================================
 * 3. Overflow-Safe Log-Scaled Modified Bessel I_nu(x) (arbitrary nu >= 0, x > 0)
 * ============================================================================ */

static void bessel_i_scaled_one(double nu, double x, double *log_I, double *scaled_I) {
    /* Computes log(I_nu(x)) and e^{-x} * I_nu(x) without overflow for x in (0, 1e6], nu >= 0.
     * - For x <= 40 + 2*nu: exact power series in log-space (all terms strictly positive -> ZERO cancellation!)
     * - For x > 40 + 2*nu: Hankel asymptotic expansion e^{-x} I_nu(x) ~ (2*pi*x)^{-1/2} sum (-1)^k a_k(nu) / x^k
     *   Wait: for x >= 40 + 2*nu, optimal truncation reaches < 1e-16 relative error!
     *   To be 100% bulletproof across moderate nu (e.g. nu=13, x=60), use power series up to x <= 80 + 4*nu
     *   (evaluating in log-space around the peak term k* ~ 0.5*(sqrt(nu^2 + x^2) - nu) so ZERO overflow!). */
    if (x <= 0.0) {
        *log_I = (nu == 0.0) ? 0.0 : -INFINITY;
        *scaled_I = (nu == 0.0) ? 1.0 : 0.0;
        return;
    }
    if (x > 90.0 + 4.0 * nu && x > 40.0 * (nu * nu + 1.0) / 40.0) {
        /* Hankel asymptotic: exact for large x >> nu^2 */
        double mu = 4.0 * nu * nu;
        double sum = 1.0;
        double term = 1.0;
        double prev_abs = 1.0;
        for (int k = 1; k <= 40; k++) {
            double dk = (double)k;
            double num = mu - (2.0 * dk - 1.0) * (2.0 * dk - 1.0);
            term *= -num / (8.0 * dk * x);
            double at = fabs(term);
            if (at > prev_abs) break;
            sum += term;
            prev_abs = at;
            if (at < 1e-17 * fabs(sum)) break;
        }
        double pref = 1.0 / sqrt(2.0 * M_PI * x);
        double sc = pref * sum;
        *scaled_I = sc;
        *log_I = x + log(sc);
        return;
    }
    /* Exact log-centered positive power series:
     *   I_nu(x) = sum_{k=0}^inf (x/2)^{nu + 2k} / (k! * Gamma(nu + k + 1))
     * Peak index k0 = floor(0.5 * (sqrt(nu^2 + x^2) - nu)) */
    double k0_d = floor(0.5 * (sqrt(nu * nu + x * x) - nu));
    int k0 = (k0_d > 0.0) ? (int)k0_d : 0;
    double lxh = log(0.5 * x);
    double log_t0 = (nu + 2.0 * (double)k0) * lxh - lgamma((double)k0 + 1.0) - lgamma(nu + (double)k0 + 1.0);
    double x2_4 = 0.25 * x * x;
    double sum = 1.0;
    /* Upward from k0 */
    double t = 1.0;
    for (int k = k0 + 1; k <= k0 + 4000; k++) {
        t *= x2_4 / ((double)k * (nu + (double)k));
        sum += t;
        if (t < 1e-17 * sum) break;
    }
    /* Downward from k0 */
    t = 1.0;
    for (int k = k0; k >= 1; k--) {
        t *= ((double)k * (nu + (double)k)) / x2_4;
        sum += t;
        if (t < 1e-17 * sum) break;
    }
    double lI = log_t0 + log(sum);
    *log_I = lI;
    *scaled_I = exp(lI - x);
}

typedef struct {
    int n, tid, n_threads;
    const double *nu_arr;
    const double *x_arr;
    double *log_I_out;
    double *scaled_I_out;
} BesTask;

static void *bes_worker(void *arg) {
    BesTask *t = (BesTask *)arg;
    for (int i = t->tid; i < t->n; i += t->n_threads) {
        double lI = 0.0, sI = 0.0;
        bessel_i_scaled_one(t->nu_arr[i], t->x_arr[i], &lI, &sI);
        if (t->log_I_out) t->log_I_out[i] = lI;
        if (t->scaled_I_out) t->scaled_I_out[i] = sI;
    }
    return NULL;
}

int lg_bessel_i_scaled_vec(int n, const double *nu_arr, const double *x_arr, int n_threads,
                             double *log_I_out, double *scaled_I_out) {
    if (n < 1) return -1;
    for (int i = 0; i < n; i++) {
        if (nu_arr[i] < 0.0 || x_arr[i] < 0.0 || !isfinite(nu_arr[i]) || !isfinite(x_arr[i])) return -2;
    }
    int nt = lg_clamp_threads(n_threads);
    if (nt > n) nt = n;
    pthread_t th[LG_MAX_THREADS];
    BesTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (BesTask){n, i, nt, nu_arr, x_arr, log_I_out, scaled_I_out};
    }
    if (nt == 1) {
        bes_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, bes_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    return 0;
}

/* 106-bit DD compensated Rademacher cumulative summatory:
 * Given K_re[0..C-1], K_im[0..C-1] (for c=1..C), prefactor * c^{-1} * K_c * I_nu(arg_num / c)
 * Evaluates exact prefix sums at checkpoint list cp_list[0..n_cp-1] (strictly deterministic). */
int lg_rademacher_cumulative_dd(
    int C, const double *K_re, const double *K_im,
    double prefactor, double nu, double arg_num,
    int smooth_mode, /* 0 = sharp, 1 = cosine taper 0.5*(1+cos(pi*c/C)), 2 = Riesz (1 - c/C) */
    int n_cp, const int *cp_list,
    double *out_re, double *out_im, double *out_weil_abs
) {
    if (C < 1 || nu < 0.0 || arg_num < 0.0 || n_cp < 1) return -1;
    dd_t sum_r = {0.0, 0.0};
    dd_t sum_i = {0.0, 0.0};
    dd_t sum_w = {0.0, 0.0};
    int cp_idx = 0;
    for (int c = 1; c <= C && cp_idx < n_cp; c++) {
        double x = arg_num / (double)c;
        double lI = 0.0, sI = 0.0;
        bessel_i_scaled_one(nu, x, &lI, &sI);
        /* Guard against double overflow of exp(lI) when arg_num / c > 705. */
        if (lI > 705.0) return -3;
        double iv = exp(lI);
        double w = 1.0;
        if (smooth_mode == 1) {
            w = 0.5 * (1.0 + cos(M_PI * (double)c / (double)C));
        } else if (smooth_mode == 2) {
            w = 1.0 - (double)c / (double)C;
        }
        double fac = prefactor * w * iv / (double)c;
        double kr = K_re[c - 1];
        double ki = K_im ? K_im[c - 1] : 0.0;
        sum_r = dd_add(sum_r, dd_two_prod(fac, kr));
        sum_i = dd_add(sum_i, dd_two_prod(fac, ki));
        sum_w = dd_add(sum_w, dd_two_prod(fabs(fac), hypot(kr, ki)));
        while (cp_idx < n_cp && cp_list[cp_idx] == c) {
            out_re[cp_idx] = sum_r.hi + sum_r.lo;
            if (out_im) out_im[cp_idx] = sum_i.hi + sum_i.lo;
            if (out_weil_abs) out_weil_abs[cp_idx] = sum_w.hi + sum_w.lo;
            cp_idx++;
        }
    }
    return 0;
}
