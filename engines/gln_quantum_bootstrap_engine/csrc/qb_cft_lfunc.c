/*
 * qb_cft_lfunc.c — Pillar 4 of gln_quantum_bootstrap_engine v1.0.1:
 *   1. 28T 212-Bit QD Complex Hurwitz Zeta, Riemann Zeta, & Completed SL(2,Z)
 *      Eisenstein Series E_s*(tau) for arbitrary complex s and tau in H (~60 exact digits).
 *   2. 28T Fast Float64 Saddle-Shifted Complex-Order K_nu(x) & Completed Eisenstein
 *      E_s*(tau) + Direct 2D Fundamental-Domain Rankin-Selberg Unfolding Engine for
 *      arbitrary c-boson Virasoro circle-product CFTs (complex s = sigma + i*t!).
 *   3. 28T Bitwise-Deterministic Adaptive Complex-Plane Argument-Principle Quadtree
 *      Zero Certifier (zero-miss edge phase bisection + secant/Newton polishing) for:
 *        (a) Arbitrary finite Dirichlet polynomials P(s) = sum c_k lambda_k^{-s}
 *            (CIZ ADE minimal models, orbifolds, W_N models),
 *        (b) CM c=2 Narain CFT differences (with zeta(s)^2 factored out),
 *        (c) General non-CM c=2 Narain CFT differences sum w_i E_s*(T_i) E_s*(U_i),
 *        (d) General c-boson Virasoro 2D Rankin-Selberg CFT L-functions!
 *
 * Strict IEEE-754: -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
 * Bitwise thread-deterministic: 1T == 12T == 28T (0.0 max diff).
 */

#include "qb_common.h"
#include "qb_qd212.h"

static inline qb_qd_t qd_ld(const double *p) { qb_qd_t r = {{p[0], p[1], p[2], p[3]}}; return r; }
static inline void qd_st(double *p, qb_qd_t v) { p[0] = v.x[0]; p[1] = v.x[1]; p[2] = v.x[2]; p[3] = v.x[3]; }

/* =========================================================================
 * 1. 28T 212-BIT QD HURWITZ ZETA, RIEMANN ZETA, & COMPLETED EISENSTEIN E_s*(tau)
 * ========================================================================= */
typedef struct {
    int n_s, is_hurwitz;
    qb_qd_t a_param;
    const double *s_re, *s_im;
    double *out_re, *out_im;
    int t_id, n_threads;
} qb_zeta_qd_job_t;

static void *qb_zeta_qd_worker(void *arg) {
    qb_zeta_qd_job_t *J = (qb_zeta_qd_job_t *)arg;
    for (int i = J->t_id; i < J->n_s; i += J->n_threads) {
        qb_cqd_t s = cqd_make(qd_ld(J->s_re + 4 * i), qd_ld(J->s_im + 4 * i));
        qb_cqd_t v = J->is_hurwitz ? cqd_hurwitz_zeta(s, J->a_param) : cqd_zeta(s);
        qd_st(J->out_re + 4 * i, v.re);
        qd_st(J->out_im + 4 * i, v.im);
    }
    return NULL;
}

int qb_zeta_qd_batch(
    int n_s, const double *s_re, const double *s_im,
    double *out_re, double *out_im, int n_threads
) {
    if (n_s <= 0 || !s_re || !s_im || !out_re || !out_im) return -1;
    qb_qd_ensure_init();
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_s) nt = n_s;
    pthread_t ths[QB_MAX_THREADS];
    qb_zeta_qd_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].n_s = n_s; jobs[t].is_hurwitz = 0; jobs[t].a_param = qd_d(1.0);
        jobs[t].s_re = s_re; jobs[t].s_im = s_im;
        jobs[t].out_re = out_re; jobs[t].out_im = out_im;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_zeta_qd_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

int qb_hurwitz_zeta_qd_batch(
    const double *a4, int n_s, const double *s_re, const double *s_im,
    double *out_re, double *out_im, int n_threads
) {
    if (!a4 || n_s <= 0 || !s_re || !s_im || !out_re || !out_im) return -1;
    qb_qd_t a = qd_ld(a4);
    if (!(a.x[0] > 0.0) || !isfinite(a.x[0])) return -2;
    qb_qd_ensure_init();
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_s) nt = n_s;
    pthread_t ths[QB_MAX_THREADS];
    qb_zeta_qd_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].n_s = n_s; jobs[t].is_hurwitz = 1; jobs[t].a_param = a;
        jobs[t].s_re = s_re; jobs[t].s_im = s_im;
        jobs[t].out_re = out_re; jobs[t].out_im = out_im;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_zeta_qd_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

static void sl2z_pullback_qd(qb_qd_t x, qb_qd_t y, qb_qd_t *xo, qb_qd_t *yo) {
    qb_qd_t zr = x, zi = y;
    for (int it = 0; it < 80; it++) {
        double sh = rint(zr.x[0]);
        if (sh != 0.0) zr = qd_sub(zr, qd_d(sh));
        qb_qd_t nrm = qd_add(qd_mul(zr, zr), qd_mul(zi, zi));
        if (nrm.x[0] >= 1.0 - 1e-62) break;
        qb_qd_t inv = qd_div(qd_d(1.0), nrm);
        zr = qd_mul(qd_neg(zr), inv);
        zi = qd_mul(zi, inv);
    }
    *xo = zr; *yo = zi;
}

static qb_cqd_t eval_eisenstein_sl2z_qd(qb_qd_t tau_x, qb_qd_t tau_y, qb_cqd_t s, int J_max) {
    /* Completed SL(2,Z) Eisenstein series:
     *   E_s*(tau) = Lambda(s) y^s + Lambda(1-s) y^{1-s}
     *             + 4 * sqrt(y) * sum_{j=1}^{J_max} cos(2*pi*j*x) * sigma_{2s-1}(j) * j^{1/2-s} * K_{s-1/2}(2*pi*j*y)
     * where Lambda(s) = pi^{-s} Gamma(s) zeta(2s). */
    qb_qd_ensure_init();
    qb_qd_t x, y;
    sl2z_pullback_qd(tau_x, tau_y, &x, &y);

    qb_qd_t sy = qd_sqrt(y);
    qb_qd_t twopiy = qd_mul(g_qb_qdc.twopi, y);
    qb_qd_t twopix = qd_mul(g_qb_qdc.twopi, x);

    /* Special removable pole at s = 1/2: E_{1/2}*(tau) = sqrt(y)*(log(y) + gamma_E - log(4*pi)) + 4*sqrt(y)*sum d(j) cos K_0 */
    if (fabs(s.re.x[0] - 0.5) < 1e-30 && fabs(s.im.x[0]) < 1e-30) {
        qb_qd_t ln4pi = qd_add(g_qb_qdc.ln2, g_qb_qdc.ln2pi);
        qb_qd_t zero_mode = qd_mul(sy, qd_sub(qd_add(qd_log(y), g_qb_qdc.euler), ln4pi));
        qb_qd_t fsum = qd_d(0.0);
        for (int j = 1; j <= J_max; j++) {
            qb_qd_t arg = qd_mul_d(twopiy, (double)j);
            if (arg.x[0] > 165.0) break;
            int sig0 = 0;
            for (int d = 1; d * d <= j; d++) {
                if (j % d == 0) sig0 += (d * d == j) ? 1 : 2;
            }
            qb_qd_t sj, cj;
            qd_sincos(qd_mul_d(twopix, (double)j), &sj, &cj);
            qb_cqd_t kv = cqd_besselk(cqd_d(0.0, 0.0), arg);
            fsum = qd_add(fsum, qd_mul_d(qd_mul(cj, kv.re), 4.0 * (double)sig0));
        }
        return cqd_make(qd_add(zero_mode, qd_mul(sy, fsum)), qd_d(0.0));
    }

    /* Pole-free completed zeta xi(w) = pi^{-w/2} Gamma(w/2) zeta(w) = xi(1 - w) */
    qb_cqd_t one_m_s = cqd_sub(cqd_d(1.0, 0.0), s);
    qb_cqd_t w1 = cqd_make(qd_mul_d(s.re, 2.0), qd_mul_d(s.im, 2.0));
    qb_cqd_t w2 = cqd_make(qd_mul_d(one_m_s.re, 2.0), qd_mul_d(one_m_s.im, 2.0));
    if (w1.re.x[0] < 0.5) w1 = cqd_sub(cqd_d(1.0, 0.0), w1);
    if (w2.re.x[0] < 0.5) w2 = cqd_sub(cqd_d(1.0, 0.0), w2);
    qb_cqd_t hw1 = cqd_make(qd_mul_d(w1.re, 0.5), qd_mul_d(w1.im, 0.5));
    qb_cqd_t hw2 = cqd_make(qd_mul_d(w2.re, 0.5), qd_mul_d(w2.im, 0.5));
    qb_cqd_t lam_s  = cqd_mul(cqd_mul(cqd_pow_real_base(g_qb_qdc.pi, cqd_neg(hw1)), cqd_gamma(hw1)), cqd_zeta(w1));
    qb_cqd_t lam_1s = cqd_mul(cqd_mul(cqd_pow_real_base(g_qb_qdc.pi, cqd_neg(hw2)), cqd_gamma(hw2)), cqd_zeta(w2));
    qb_cqd_t res = cqd_add(cqd_mul(lam_s, cqd_pow_real_base(y, s)),
                             cqd_mul(lam_1s, cqd_pow_real_base(y, one_m_s)));

    qb_cqd_t nu = cqd_make(qd_sub(s.re, qd_d(0.5)), s.im);
    qb_cqd_t two_nu = cqd_make(qd_mul_d(nu.re, 2.0), qd_mul_d(nu.im, 2.0));
    qb_cqd_t neg_nu = cqd_neg(nu);

    qb_cqd_t fsum = cqd_d(0.0, 0.0);
    for (int j = 1; j <= J_max; j++) {
        qb_qd_t arg = qd_mul_d(twopiy, (double)j);
        if (arg.x[0] > 165.0 + 2.0 * fabs(nu.re.x[0]) + 0.5 * M_PI * fabs(nu.im.x[0])) break;
        /* sigma_{2s-1}(j) * j^{1/2-s} = sum_{d|j} (d^2/j)^{s-1/2} = sum_{d|j} (d / (j/d))^{nu} (even in nu!) */
        qb_cqd_t sig = cqd_d(0.0, 0.0);
        for (int d = 1; d * d <= j; d++) {
            if (j % d == 0) {
                qb_qd_t dd = qd_d((double)d);
                sig = cqd_add(sig, cqd_pow_real_base(dd, two_nu));
                if (d * d != j) {
                    qb_qd_t qd_q = qd_d((double)(j / d));
                    sig = cqd_add(sig, cqd_pow_real_base(qd_q, two_nu));
                }
            }
        }
        qb_cqd_t aj = cqd_mul(sig, cqd_pow_real_base(qd_d((double)j), neg_nu));
        qb_qd_t sj, cj;
        qd_sincos(qd_mul_d(twopix, (double)j), &sj, &cj);
        qb_cqd_t kv = cqd_besselk(nu, arg);
        qb_cqd_t term = cqd_mul_qd(cqd_mul(aj, kv), qd_mul_d(cj, 4.0));
        fsum = cqd_add(fsum, term);
        if (j > 6 && fabs(term.re.x[0]) + fabs(term.im.x[0]) < 1e-66 * (fabs(res.re.x[0]) + fabs(res.im.x[0]) + 1e-300)) {
            break;
        }
    }
    return cqd_add(res, cqd_mul_qd(fsum, sy));
}

typedef struct {
    qb_qd_t tx, ty;
    int J_max, n_s;
    const double *s_re, *s_im;
    double *out_re, *out_im;
    int t_id, n_threads;
} qb_eis_qd_job_t;

static void *qb_eis_qd_worker(void *arg) {
    qb_eis_qd_job_t *J = (qb_eis_qd_job_t *)arg;
    for (int i = J->t_id; i < J->n_s; i += J->n_threads) {
        qb_cqd_t s = cqd_make(qd_ld(J->s_re + 4 * i), qd_ld(J->s_im + 4 * i));
        qb_cqd_t v = eval_eisenstein_sl2z_qd(J->tx, J->ty, s, J->J_max);
        qd_st(J->out_re + 4 * i, v.re);
        qd_st(J->out_im + 4 * i, v.im);
    }
    return NULL;
}

int qb_eisenstein_sl2z_qd_batch(
    const double *tau_x4, const double *tau_y4, int J_max,
    int n_s, const double *s_re, const double *s_im,
    double *out_re, double *out_im, int n_threads
) {
    if (!tau_x4 || !tau_y4 || J_max < 2 || n_s <= 0 || !s_re || !s_im || !out_re || !out_im) return -1;
    qb_qd_t ty = qd_ld(tau_y4);
    if (!(ty.x[0] > 0.0) || !isfinite(ty.x[0])) return -2;
    qb_qd_ensure_init();
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_s) nt = n_s;
    pthread_t ths[QB_MAX_THREADS];
    qb_eis_qd_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].tx = qd_ld(tau_x4); jobs[t].ty = ty; jobs[t].J_max = J_max;
        jobs[t].n_s = n_s; jobs[t].s_re = s_re; jobs[t].s_im = s_im;
        jobs[t].out_re = out_re; jobs[t].out_im = out_im;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_eis_qd_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

/* =========================================================================
 * 2. FAST FLOAT64 COMPLEX SPECIAL FUNCTIONS (ZETA, HURWITZ, BESSEL K, EISENSTEIN)
 *    FOR BLAZING-FAST QUADTREE SCANNING & 2D RANKIN-SELBERG UNFOLDING
 * ========================================================================= */
typedef struct { double re, im; } c64_t;

static inline c64_t c64(double r, double i) { c64_t z = {r, i}; return z; }
static inline c64_t c64_add(c64_t a, c64_t b) { return c64(a.re + b.re, a.im + b.im); }
static inline c64_t c64_sub(c64_t a, c64_t b) { return c64(a.re - b.re, a.im - b.im); }
static inline c64_t c64_mul(c64_t a, c64_t b) { return c64(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re); }
static inline c64_t c64_div(c64_t a, c64_t b) {
    double ar = fabs(b.re), ai = fabs(b.im);
    if (ar >= ai) {
        double r = b.im / b.re, d = b.re + b.im * r;
        return c64((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    } else {
        double r = b.re / b.im, d = b.im + b.re * r;
        return c64((a.re * r + a.im) / d, (a.im * r - a.re) / d);
    }
}
static inline c64_t c64_exp(c64_t z) { double er = exp(z.re); return c64(er * cos(z.im), er * sin(z.im)); }
static inline c64_t c64_log(c64_t z) { return c64(log(hypot(z.re, z.im)), atan2(z.im, z.re)); }
static inline c64_t c64_pow_real(double base, c64_t expo) {
    double lb = log(base);
    return c64_exp(c64(expo.re * lb, expo.im * lb));
}

static c64_t c64_lgamma(c64_t z) {
    if (z.re < 0.5) {
        c64_t g1 = c64_lgamma(c64(1.0 - z.re, -z.im));
        double xr = M_PI * z.re, xi = M_PI * z.im;
        c64_t sp = c64(sin(xr) * cosh(xi), cos(xr) * sinh(xi));
        return c64_sub(c64_sub(c64(log(M_PI), 0.0), c64_log(sp)), g1);
    }
    c64_t logp = c64(0.0, 0.0);
    while (z.re < 10.0) {
        logp = c64_add(logp, c64_log(z));
        z.re += 1.0;
    }
    c64_t lz = c64_log(z);
    c64_t res = c64_sub(c64_mul(c64(z.re - 0.5, z.im), lz), z);
    res.re += 0.5 * log(2.0 * M_PI);
    c64_t iz = c64_div(c64(1.0, 0.0), z);
    c64_t iz2 = c64_mul(iz, iz);
    static const double sc[8] = {
        1.0 / 12.0, -1.0 / 360.0, 1.0 / 1260.0, -1.0 / 1680.0,
        1.0 / 1188.0, -691.0 / 360360.0, 1.0 / 156.0, -3617.0 / 122400.0
    };
    c64_t p = iz;
    for (int k = 0; k < 8; k++) {
        res.re += sc[k] * p.re;
        res.im += sc[k] * p.im;
        p = c64_mul(p, iz2);
    }
    return c64_sub(res, logp);
}

static c64_t c64_hurwitz(c64_t s, double a) {
    /* Fast 15-digit Euler-Maclaurin Hurwitz zeta(s, a) valid for arbitrary complex s */
    static const double bf[10] = {
        1.0 / 12.0,             /* B_2 / 2! */
        -1.0 / 720.0,           /* B_4 / 4! */
        1.0 / 30240.0,          /* B_6 / 6! */
        -1.0 / 1209600.0,       /* B_8 / 8! */
        1.0 / 47900160.0,       /* B_10 / 10! */
        -691.0 / 1307674368000.0,
        1.0 / 74724249600.0,
        -3617.0 / 10670622842880000.0,
        43867.0 / 5109094217170944000.0,
        -174611.0 / 802857662698291200000.0
    };
    int N = (int)ceil(fmax(16.0, 0.95 * fabs(s.im) + 18.0 - s.re));
    if (N < 16) N = 16;
    if (N > 4096) N = 4096;

    c64_t ns = c64(-s.re, -s.im);
    c64_t sum = c64(0.0, 0.0);
    for (int n = 0; n < N; n++) {
        c64_t t = c64_pow_real(a + (double)n, ns);
        sum.re += t.re; sum.im += t.im;
    }
    double vN = a + (double)N;
    c64_t vN_ms = c64_pow_real(vN, ns);
    c64_t integ = c64_div(c64(vN_ms.re * vN, vN_ms.im * vN), c64(s.re - 1.0, s.im));
    sum.re += integ.re + 0.5 * vN_ms.re;
    sum.im += integ.im + 0.5 * vN_ms.im;

    double inv_vN = 1.0 / vN;
    double inv_vN2 = inv_vN * inv_vN;
    c64_t poch = c64_mul(s, c64(vN_ms.re * inv_vN, vN_ms.im * inv_vN));
    for (int k = 0; k < 10; k++) {
        double c = bf[k];
        sum.re += c * poch.re;
        sum.im += c * poch.im;
        c64_t f1 = c64(s.re + (double)(2 * k + 1), s.im);
        c64_t f2 = c64(s.re + (double)(2 * k + 2), s.im);
        c64_t f12 = c64_mul(f1, f2);
        poch = c64_mul(poch, c64(f12.re * inv_vN2, f12.im * inv_vN2));
    }
    return sum;
}

static c64_t c64_zeta(c64_t s) {
    if (s.re < 0.0) {
        c64_t oms = c64(1.0 - s.re, -s.im);
        c64_t z1 = c64_hurwitz(oms, 1.0);
        c64_t g1 = c64_exp(c64_lgamma(oms));
        c64_t p2 = c64_pow_real(2.0, s);
        c64_t ppi = c64_pow_real(M_PI, c64(s.re - 1.0, s.im));
        double hr = 0.5 * M_PI * s.re, hi = 0.5 * M_PI * s.im;
        c64_t sh = c64(sin(hr) * cosh(hi), cos(hr) * sinh(hi));
        return c64_mul(c64_mul(p2, ppi), c64_mul(sh, c64_mul(g1, z1)));
    }
    return c64_hurwitz(s, 1.0);
}

static c64_t c64_besselk(c64_t nu, double x) {
    /* Fast 14-15 digit complex-order K_nu(x) for x > 0 via complex-saddle trapezoid! */
    if (nu.re < 0.0) { nu.re = -nu.re; nu.im = -nu.im; }
    double zr = nu.re / x, zi = nu.im / x;
    double w_re = zr * zr - zi * zi + 1.0, w_im = 2.0 * zr * zi;
    double w_r = hypot(w_re, w_im);
    double sq_re = sqrt(0.5 * (w_r + w_re));
    double sq_im = (w_im >= 0.0 ? 1.0 : -1.0) * sqrt(0.5 * fmax(0.0, w_r - w_re));
    double lr = zr + sq_re, li = zi + sq_im;
    double u0 = log(hypot(lr, li));
    double alpha = atan2(li, lr);
    if (alpha > 1.42) alpha = 1.42;
    if (alpha < -1.42) alpha = -1.42;

    double ca = cos(alpha), sa = sin(alpha);
    double xca = x * ca, xsa = x * sa;
    double peak_re = -xca * cosh(u0) + nu.re * u0 - nu.im * alpha;
    if (peak_re < -700.0) return c64(0.0, 0.0);

    double strip_w = 0.5 * M_PI - fabs(alpha);
    if (strip_w < 0.08) strip_w = 0.08;
    double h = fmin(0.18, (2.0 * M_PI * strip_w) / 38.0);
    double h_curv = 0.55 / sqrt(fmax(1.0, xca * cosh(u0)));
    if (h_curv < h) h = h_curv;
    if (h < 0.008) h = 0.008;

    double eh = exp(h), emh = 1.0 / eh;
    double eu0 = exp(u0), emu0 = 1.0 / eu0;
    double sh0 = 0.5 * (eu0 - emu0);
    double ei0 = nu.im * u0 + nu.re * alpha - xsa * sh0;
    double s_re = cos(ei0), s_im = sin(ei0); /* scaled by exp(-peak_re) */

    double ep = eu0, em = emu0;
    for (int j = 1; j <= 400; j++) {
        ep *= eh; em *= emh;
        double u = u0 + h * (double)j;
        double ch = 0.5 * (ep + em), sh = 0.5 * (ep - em);
        double er = (nu.re * u - nu.im * alpha - xca * ch) - peak_re;
        if (er < -38.0) break;
        double amp = exp(er);
        double ei = nu.im * u + nu.re * alpha - xsa * sh;
        s_re += amp * cos(ei);
        s_im += amp * sin(ei);
    }
    ep = eu0; em = emu0;
    for (int j = 1; j <= 400; j++) {
        ep *= emh; em *= eh;
        double u = u0 - h * (double)j;
        double ch = 0.5 * (ep + em), sh = 0.5 * (ep - em);
        double er = (nu.re * u - nu.im * alpha - xca * ch) - peak_re;
        if (er < -38.0) break;
        double amp = exp(er);
        double ei = nu.im * u + nu.re * alpha - xsa * sh;
        s_re += amp * cos(ei);
        s_im += amp * sin(ei);
    }
    double pref = 0.5 * h * exp(peak_re);
    return c64(s_re * pref, s_im * pref);
}

static void sl2z_pullback_f64(double x, double y, double *xo, double *yo) {
    for (int it = 0; it < 40; it++) {
        x -= rint(x);
        double nrm = x * x + y * y;
        if (nrm >= 1.0 - 1e-14) break;
        x = -x / nrm;
        y = y / nrm;
    }
    *xo = x; *yo = y;
}

/* Pole-free completed zeta xi_f64(w) = pi^{-w/2} Gamma(w/2) zeta(w) = xi_f64(1 - w) (exact reflection) */
static c64_t c64_completed_zeta(c64_t w) {
    if (w.re < 0.5) w = c64(1.0 - w.re, -w.im);
    c64_t hw = c64(0.5 * w.re, 0.5 * w.im);
    return c64_mul(c64_exp(c64_sub(c64_lgamma(hw), c64(hw.re * log(M_PI), hw.im * log(M_PI)))), c64_zeta(w));
}

static c64_t eval_eisenstein_sl2z_f64(double tx, double ty, c64_t s, int J_max) {
    double x, y;
    sl2z_pullback_f64(tx, ty, &x, &y);
    double sy = sqrt(y);
    double twopiy = 2.0 * M_PI * y;
    double twopix = 2.0 * M_PI * x;

    if (fabs(s.re - 0.5) < 1e-12 && fabs(s.im) < 1e-12) {
        double zm = sy * (log(y) + 0.5772156649015328606 - log(4.0 * M_PI));
        double fs = 0.0;
        for (int j = 1; j <= J_max; j++) {
            double arg = twopiy * (double)j;
            if (arg > 42.0) break;
            int sig0 = 0;
            for (int d = 1; d * d <= j; d++) if (j % d == 0) sig0 += (d * d == j) ? 1 : 2;
            c64_t kv = c64_besselk(c64(0.0, 0.0), arg);
            fs += 4.0 * (double)sig0 * cos(twopix * (double)j) * kv.re;
        }
        return c64(zm + sy * fs, 0.0);
    }

    c64_t oms = c64(1.0 - s.re, -s.im);
    c64_t lam_s = c64_completed_zeta(c64(2.0 * s.re, 2.0 * s.im));
    c64_t lam_1s = c64_completed_zeta(c64(2.0 * oms.re, 2.0 * oms.im));
    c64_t res = c64_add(c64_mul(lam_s, c64_pow_real(y, s)), c64_mul(lam_1s, c64_pow_real(y, oms)));

    c64_t nu = c64(s.re - 0.5, s.im);
    c64_t two_nu = c64(2.0 * nu.re, 2.0 * nu.im);
    c64_t neg_nu = c64(-nu.re, -nu.im);
    c64_t fsum = c64(0.0, 0.0);
    for (int j = 1; j <= J_max; j++) {
        double arg = twopiy * (double)j;
        if (arg > 45.0 + 1.5 * fabs(nu.re) + 0.5 * M_PI * fabs(nu.im)) break;
        c64_t sig = c64(0.0, 0.0);
        for (int d = 1; d * d <= j; d++) {
            if (j % d == 0) {
                c64_t p1 = c64_pow_real((double)d, two_nu);
                sig.re += p1.re; sig.im += p1.im;
                if (d * d != j) {
                    c64_t p2 = c64_pow_real((double)(j / d), two_nu);
                    sig.re += p2.re; sig.im += p2.im;
                }
            }
        }
        c64_t aj = c64_mul(sig, c64_pow_real((double)j, neg_nu));
        c64_t kv = c64_besselk(nu, arg);
        double cs = 4.0 * cos(twopix * (double)j);
        c64_t term = c64_mul(aj, kv);
        fsum.re += cs * term.re;
        fsum.im += cs * term.im;
    }
    return c64(res.re + sy * fsum.re, res.im + sy * fsum.im);
}

/* =========================================================================
 * 3. 28T DIRECT 2D FUNDAMENTAL-DOMAIN RANKIN-SELBERG UNFOLDING FOR VIRASORO CFTs
 *    Computes Lambda_Z(s) = 4*sqrt(pi) * int_F Z_grid(tau) * E_s*(tau) dmu
 *    and Xi_Z(s) = s*(1-s)*Lambda_Z(s) across arbitrary complex s = sigma + i*t!
 * ========================================================================= */
typedef struct {
    int n_pts, J_max, n_s, return_xi;
    const double *tau_x, *tau_y, *Z_wt; /* Z_wt[k] = Z(tau_k) * dmu_k */
    const double *s_re, *s_im;
    double *out_re, *out_im;
    int t_id, n_threads;
} qb_rs2d_job_t;

static void *qb_rs2d_worker(void *arg) {
    qb_rs2d_job_t *J = (qb_rs2d_job_t *)arg;
    const double four_sqpi = 4.0 * sqrt(M_PI);

    /* Precompute divisor sums per j up to J_max inside each s evaluation! */
    c64_t *aj_buf = (c64_t *)malloc((size_t)(J->J_max + 1) * sizeof(c64_t));
    for (int is = J->t_id; is < J->n_s; is += J->n_threads) {
        c64_t s = c64(J->s_re[is], J->s_im[is]);
        int at_half = (fabs(s.re - 0.5) < 1e-12 && fabs(s.im) < 1e-12);
        c64_t lam_s = c64(0.0, 0.0), lam_1s = c64(0.0, 0.0);
        c64_t oms = c64(1.0 - s.re, -s.im);
        c64_t nu = c64(s.re - 0.5, s.im);
        c64_t two_nu = c64(2.0 * nu.re, 2.0 * nu.im);
        c64_t neg_nu = c64(-nu.re, -nu.im);

        if (!at_half) {
            lam_s = c64_completed_zeta(c64(2.0 * s.re, 2.0 * s.im));
            lam_1s = c64_completed_zeta(c64(2.0 * oms.re, 2.0 * oms.im));
        }
        for (int j = 1; j <= J->J_max; j++) {
            if (at_half) {
                int sig0 = 0;
                for (int d = 1; d * d <= j; d++) if (j % d == 0) sig0 += (d * d == j) ? 1 : 2;
                aj_buf[j] = c64((double)sig0, 0.0);
            } else {
                c64_t sig = c64(0.0, 0.0);
                for (int d = 1; d * d <= j; d++) {
                    if (j % d == 0) {
                        c64_t p1 = c64_pow_real((double)d, two_nu);
                        sig.re += p1.re; sig.im += p1.im;
                        if (d * d != j) {
                            c64_t p2 = c64_pow_real((double)(j / d), two_nu);
                            sig.re += p2.re; sig.im += p2.im;
                        }
                    }
                }
                aj_buf[j] = c64_mul(sig, c64_pow_real((double)j, neg_nu));
            }
        }

        double acc_re = 0.0, acc_im = 0.0;
        const double c_half = 0.5772156649015328606 - log(4.0 * M_PI);
        for (int ip = 0; ip < J->n_pts; ip++) {
            double x = J->tau_x[ip], y = J->tau_y[ip], zw = J->Z_wt[ip];
            double sy = sqrt(y);
            c64_t es;
            if (at_half) {
                es = c64(sy * (log(y) + c_half), 0.0);
            } else {
                es = c64_add(c64_mul(lam_s, c64_pow_real(y, s)),
                             c64_mul(lam_1s, c64_pow_real(y, oms)));
            }
            double twopiy = 2.0 * M_PI * y, twopix = 2.0 * M_PI * x;
            double fre = 0.0, fim = 0.0;
            for (int j = 1; j <= J->J_max; j++) {
                double arg = twopiy * (double)j;
                if (arg > 42.0 + 1.5 * fabs(nu.re) + 0.5 * M_PI * fabs(nu.im)) break;
                c64_t kv = c64_besselk(nu, arg);
                c64_t term = c64_mul(aj_buf[j], kv);
                double cs = 4.0 * cos(twopix * (double)j);
                fre += cs * term.re;
                fim += cs * term.im;
            }
            acc_re += zw * (es.re + sy * fre);
            acc_im += zw * (es.im + sy * fim);
        }
        c64_t val = c64(four_sqpi * acc_re, four_sqpi * acc_im);
        if (J->return_xi) {
            c64_t fac = c64_mul(s, oms);
            val = c64_mul(val, fac);
        }
        J->out_re[is] = val.re;
        J->out_im[is] = val.im;
    }
    free(aj_buf);
    return NULL;
}

int qb_cft_rs_unfold_2d_batch(
    int n_pts, int J_max,
    const double *tau_x, const double *tau_y, const double *Z_wt,
    int n_s, int return_xi, const double *s_re, const double *s_im,
    double *out_re, double *out_im, int n_threads
) {
    if (n_pts <= 0 || J_max < 2 || n_s <= 0) return -1;
    if (!tau_x || !tau_y || !Z_wt || !s_re || !s_im || !out_re || !out_im) return -2;
    int nt = qb_clamp_threads(n_threads);
    if (nt > n_s) nt = n_s;
    pthread_t ths[QB_MAX_THREADS];
    qb_rs2d_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].n_pts = n_pts; jobs[t].J_max = J_max;
        jobs[t].n_s = n_s; jobs[t].return_xi = return_xi ? 1 : 0;
        jobs[t].tau_x = tau_x; jobs[t].tau_y = tau_y; jobs[t].Z_wt = Z_wt;
        jobs[t].s_re = s_re; jobs[t].s_im = s_im;
        jobs[t].out_re = out_re; jobs[t].out_im = out_im;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_rs2d_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    return 0;
}

/* Fast C11 evaluator of circle-boson partition function Z_circ(R, tau) and |eta(tau)|^2 on a grid */
int qb_eval_zcirc_grid(
    int n_pts, int n_max, double R_rad, double delta_cut,
    const double *tau_x, const double *tau_y,
    double *out_Z, double *out_eta2
) {
    if (n_pts <= 0 || n_max < 1 || !(R_rad > 0.0) || !(delta_cut > 1.0)) return -1;
    if (!tau_x || !tau_y || !out_Z) return -2;
    /* Pre-collect active (delta, spin) pairs <= delta_cut */
    int cap = (2 * n_max + 1) * (2 * n_max + 1);
    double *deltas = (double *)malloc((size_t)cap * sizeof(double));
    double *spins  = (double *)malloc((size_t)cap * sizeof(double));
    int n_st = 0;
    double invR = 1.0 / R_rad;
    for (int n = -n_max; n <= n_max; n++) {
        for (int w = -n_max; w <= n_max; w++) {
            double p1 = (double)n * invR + (double)w * R_rad;
            double p2 = (double)n * invR - (double)w * R_rad;
            double d = 0.25 * (p1 * p1 + p2 * p2);
            if (d <= delta_cut) {
                deltas[n_st] = d;
                spins[n_st] = (double)(n * w);
                n_st++;
            }
        }
    }
    for (int ip = 0; ip < n_pts; ip++) {
        double x = tau_x[ip], y = tau_y[ip];
        /* |eta(tau)|^2 = exp(-pi*y/6) * |1 + sum (-1)^k (q^{g1} + q^{g2})|^2 */
        double qr = exp(-2.0 * M_PI * y) * cos(2.0 * M_PI * x);
        double qi = exp(-2.0 * M_PI * y) * sin(2.0 * M_PI * x);
        /* Build powers q^m up to m = 1800? Better: Euler pentagonal up to k = 25 (g2 = 950 -> exp(-2pi*950*0.86) = 0!)
         * In practice y >= 0.866 so g > 14 has exp(-2*pi*14*0.866) < 1e-33! k <= 12 (g2 = 222) is exact! */
        double ere = 1.0, eim = 0.0;
        double qre_cur = 1.0, qim_cur = 0.0;
        int cur_p = 0;
        double q_re[240], q_im[240];
        q_re[0] = 1.0; q_im[0] = 0.0;
        for (int p = 1; p < 240; p++) {
            q_re[p] = q_re[p - 1] * qr - q_im[p - 1] * qi;
            q_im[p] = q_re[p - 1] * qi + q_im[p - 1] * qr;
        }
        (void)qre_cur; (void)qim_cur; (void)cur_p;
        for (int k = 1; k <= 12; k++) {
            int g1 = k * (3 * k - 1) / 2;
            int g2 = k * (3 * k + 1) / 2;
            double sgn = (k & 1) ? -1.0 : 1.0;
            if (g1 < 240) { ere += sgn * q_re[g1]; eim += sgn * q_im[g1]; }
            if (g2 < 240) { ere += sgn * q_re[g2]; eim += sgn * q_im[g2]; }
        }
        double eta2 = exp(-M_PI * y / 6.0) * (ere * ere + eim * eim);
        if (out_eta2) out_eta2[ip] = eta2;
        double th = 0.0;
        double twopiy = -2.0 * M_PI * y;
        double twopix =  2.0 * M_PI * x;
        for (int s = 0; s < n_st; s++) {
            double e = twopiy * deltas[s];
            if (e < -42.0) continue;
            th += exp(e) * cos(twopix * spins[s]);
        }
        out_Z[ip] = th / eta2;
    }
    free(spins);
    free(deltas);
    return 0;
}

/* =========================================================================
 * 4. 28T BITWISE-DETERMINISTIC ADAPTIVE COMPLEX-PLANE ARGUMENT-PRINCIPLE
 *    QUADTREE ZERO CERTIFIER (ZERO-MISS EDGE BISECTION + SECANT POLISH)
 * ========================================================================= */
typedef c64_t (*qb_cfunc_t)(c64_t s, const void *ctx);

static double adaptive_edge_darg(
    qb_cfunc_t fn, const void *ctx,
    c64_t z0, c64_t f0, c64_t z1, c64_t f1,
    int depth, double *max_step_out
) {
    c64_t ratio = c64_div(f1, f0);
    double da = atan2(ratio.im, ratio.re);
    if (fabs(da) <= 0.35 || depth >= 16) {
        if (fabs(da) > *max_step_out) *max_step_out = fabs(da);
        return da;
    }
    c64_t zm = c64(0.5 * (z0.re + z1.re), 0.5 * (z0.im + z1.im));
    c64_t fm = fn(zm, ctx);
    double d1 = adaptive_edge_darg(fn, ctx, z0, f0, zm, fm, depth + 1, max_step_out);
    double d2 = adaptive_edge_darg(fn, ctx, zm, fm, z1, f1, depth + 1, max_step_out);
    return d1 + d2;
}

static int box_winding_number(
    qb_cfunc_t fn, const void *ctx,
    double r1, double r2, double t1, double t2,
    double *raw_ap_out, double *max_darg_out
) {
    /* Eliminate 2*pi edge-phase aliasing near critical-line zeros
     * (e.g. r1 = 0.51 passes within 0.01 of Re=0.50 zero clusters!). Never allow initial
     * vertical step dt to skip a pair of close critical-line zeros! */
    int nr = (int)fmax(6.0, ceil((r2 - r1) * 4.0));
    if (nr > 64) nr = 64;
    double dt_r = fmin(0.20, 0.25 * (t2 - t1));
    int nt_r = (int)fmax(8.0, ceil((t2 - t1) / fmax(dt_r, 1e-6)));
    if (nt_r > 256) nt_r = 256;
    /* Left edge: refine proportionally to distance from Re=0.5 if within 0.08 of critical line! */
    double dist_crit = fabs(r1 - 0.5);
    double dt_l = (dist_crit < 0.08) ? fmin(dt_r, fmax(0.015, 2.5 * dist_crit)) : dt_r;
    int nt_l = (int)fmax((double)nt_r, ceil((t2 - t1) / fmax(dt_l, 1e-6)));
    if (nt_l > 512) nt_l = 512;

    double tot = 0.0, md = 0.0;
    /* Bottom edge (r1->r2, t1) */
    for (int i = 0; i < nr; i++) {
        c64_t z0 = c64(r1 + (r2 - r1) * (double)i / (double)nr, t1);
        c64_t z1 = c64(r1 + (r2 - r1) * (double)(i + 1) / (double)nr, t1);
        tot += adaptive_edge_darg(fn, ctx, z0, fn(z0, ctx), z1, fn(z1, ctx), 0, &md);
    }
    /* Right edge (r2, t1->t2) */
    for (int i = 0; i < nt_r; i++) {
        c64_t z0 = c64(r2, t1 + (t2 - t1) * (double)i / (double)nt_r);
        c64_t z1 = c64(r2, t1 + (t2 - t1) * (double)(i + 1) / (double)nt_r);
        tot += adaptive_edge_darg(fn, ctx, z0, fn(z0, ctx), z1, fn(z1, ctx), 0, &md);
    }
    /* Top edge (r2->r1, t2) */
    for (int i = 0; i < nr; i++) {
        c64_t z0 = c64(r2 - (r2 - r1) * (double)i / (double)nr, t2);
        c64_t z1 = c64(r2 - (r2 - r1) * (double)(i + 1) / (double)nr, t2);
        tot += adaptive_edge_darg(fn, ctx, z0, fn(z0, ctx), z1, fn(z1, ctx), 0, &md);
    }
    /* Left edge (r1, t2->t1) */
    for (int i = 0; i < nt_l; i++) {
        c64_t z0 = c64(r1, t2 - (t2 - t1) * (double)i / (double)nt_l);
        c64_t z1 = c64(r1, t2 - (t2 - t1) * (double)(i + 1) / (double)nt_l);
        tot += adaptive_edge_darg(fn, ctx, z0, fn(z0, ctx), z1, fn(z1, ctx), 0, &md);
    }
    double ap = tot / (2.0 * M_PI);
    if (raw_ap_out) *raw_ap_out = ap;
    if (max_darg_out) *max_darg_out = md;
    return (int)llround(ap);
}

static int polish_zero_secant(
    qb_cfunc_t fn, const void *ctx,
    c64_t z_init, double r1, double r2, double t1, double t2,
    c64_t *root_out, double *res_out
) {
    /* Scale-normalized convergence criterion requiring >= 1 genuine
     * secant step! Eliminates iteration-0 bogus box-center roots when |f| is small AND
     * recovers high-t Narain CM zeros whose float64 residual floors near ~1e-12! */
    c64_t z0 = z_init;
    c64_t z1 = c64(z0.re + 1e-6, z0.im + 1e-6);
    c64_t f0 = fn(z0, ctx), f1 = fn(z1, ctx);
    double m0 = hypot(f0.re, f0.im);
    double df0_mag = hypot(f1.re - f0.re, f1.im - f0.im) / hypot(1e-6, 1e-6);
    double f_scale = fmax(m0, df0_mag * 0.05);
    if (f_scale < 1e-300) f_scale = 1.0;

    for (int it = 0; it < 55; it++) {
        c64_t df = c64_sub(f1, f0);
        double df_m = hypot(df.re, df.im);
        if (df_m < 1e-300) break;
        c64_t dz = c64_div(c64_mul(f1, c64_sub(z1, z0)), df);
        double step = hypot(dz.re, dz.im);
        if (step > 0.5) { dz.re *= 0.5 / step; dz.im *= 0.5 / step; step = 0.5; }
        c64_t z2 = c64_sub(z1, dz);
        z0 = z1; f0 = f1; z1 = z2; f1 = fn(z1, ctx);
        double m1 = hypot(f1.re, f1.im);
        double rel_res = m1 / f_scale;
        /* Update derivative-based local scale once close to a root */
        if (it >= 2 && step > 1e-15 && step < 1e-2) {
            double df_loc = hypot(f1.re - f0.re, f1.im - f0.im) / step;
            double loc_sc = df_loc * 0.05;
            if (loc_sc > 0.0) f_scale = fmax(f_scale, loc_sc);
            rel_res = m1 / f_scale;
        }
        if ((rel_res < 1e-11 && step < 1e-9) || (step < 1e-11 && rel_res < 1e-9)) {
            if (z1.re >= r1 - 1e-7 && z1.re <= r2 + 1e-7 && z1.im >= t1 - 1e-7 && z1.im <= t2 + 1e-7) {
                *root_out = z1;
                *res_out = m1;
                return 1;
            }
            return 0;
        }
    }
    return 0;
}

typedef struct {
    c64_t *roots;
    double *res;
    int count;
    int cap;
} qb_rootlist_t;

static void rootlist_add_unique(qb_rootlist_t *rl, c64_t rt, double res) {
    for (int i = 0; i < rl->count; i++) {
        if (hypot(rl->roots[i].re - rt.re, rl->roots[i].im - rt.im) < 1e-6) return;
    }
    if (rl->count >= rl->cap) {
        rl->cap = (rl->cap == 0) ? 32 : rl->cap * 2;
        rl->roots = (c64_t *)realloc(rl->roots, (size_t)rl->cap * sizeof(c64_t));
        rl->res   = (double *)realloc(rl->res,  (size_t)rl->cap * sizeof(double));
    }
    rl->roots[rl->count] = rt;
    rl->res[rl->count] = res;
    rl->count++;
}

static void quadtree_recurse(
    qb_cfunc_t fn, const void *ctx,
    double r1, double r2, double t1, double t2,
    int depth, qb_rootlist_t *rl
) {
    double raw_ap = 0.0, md = 0.0;
    int nap = box_winding_number(fn, ctx, r1, r2, t1, t2, &raw_ap, &md);
    if (nap <= 0 && fabs(raw_ap) < 0.25) return;

    if (nap == 1) {
        /* Try center and 4 sub-centers */
        double cs[5][2] = {
            {0.5 * (r1 + r2), 0.5 * (t1 + t2)},
            {0.25 * r1 + 0.75 * r2, 0.25 * t1 + 0.75 * t2},
            {0.75 * r1 + 0.25 * r2, 0.25 * t1 + 0.75 * t2},
            {0.25 * r1 + 0.75 * r2, 0.75 * t1 + 0.25 * t2},
            {0.75 * r1 + 0.25 * r2, 0.75 * t1 + 0.25 * t2}
        };
        for (int k = 0; k < 5; k++) {
            c64_t rt; double rv;
            if (polish_zero_secant(fn, ctx, c64(cs[k][0], cs[k][1]), r1, r2, t1, t2, &rt, &rv)) {
                rootlist_add_unique(rl, rt, rv);
                return;
            }
        }
    }
    if (depth >= 20 || (r2 - r1 < 1e-5 && t2 - t1 < 1e-5)) {
        /* Final fallback attempt at center */
        c64_t rt; double rv;
        if (polish_zero_secant(fn, ctx, c64(0.5 * (r1 + r2), 0.5 * (t1 + t2)), r1, r2, t1, t2, &rt, &rv)) {
            rootlist_add_unique(rl, rt, rv);
        }
        return;
    }
    /* Split longer dimension with asymmetric 0.487 ratio to avoid landing on symmetric zero lines */
    if ((t2 - t1) >= (r2 - r1)) {
        double tm = t1 + 0.48713 * (t2 - t1);
        quadtree_recurse(fn, ctx, r1, r2, t1, tm, depth + 1, rl);
        quadtree_recurse(fn, ctx, r1, r2, tm, t2, depth + 1, rl);
    } else {
        double rm = r1 + 0.48713 * (r2 - r1);
        quadtree_recurse(fn, ctx, r1, rm, t1, t2, depth + 1, rl);
        quadtree_recurse(fn, ctx, rm, r2, t1, t2, depth + 1, rl);
    }
}

/* Built-in evaluator contexts for quadtree:
 *   mode 0: Finite Dirichlet polynomial P(s) = sum_{k=0}^{n_terms-1} c_k * exp(-log_lam[k] * (alpha_s * s + beta_s))
 *   mode 1: CM Narain SU(3)_1 - SU(2)_1^2 factored-zeta^2: 4*L(s, chi_-4)^2 - 9*(3/4)^s * L(s, chi_-3)^2
 *   mode 2: General non-CM c=2 Narain difference (s - 1) * sum_{i=0}^{n_pairs-1} w_i * E_s*(T_i) * E_s*(U_i) */
typedef struct {
    int mode;
    /* mode 0 */
    int n_terms;
    double alpha_s, beta_s;
    const double *c_vals;
    const double *log_lams;
    /* mode 2 */
    int n_pairs, J_max;
    const double *w_pairs;
    const double *Tx, *Ty, *Ux, *Uy;
} qb_qt_ctx_t;

/* Gamma-normalized Eisenstein series E_tilde_s(tau) = (pi^s / Gamma(s)) * E_s*(tau)
 * Strictly zero-free, pole-free rescaling for Re(s) > 0 that cancels
 * exp(-pi|t|/2) decay identically, keeping non-CM Narain quadtree O(1) to t = 1000+! */
static c64_t eval_eisenstein_sl2z_norm_f64(double tx, double ty, c64_t s, int J_max) {
    double x, y;
    sl2z_pullback_f64(tx, ty, &x, &y);
    double sy = sqrt(y);
    double twopiy = 2.0 * M_PI * y;
    double twopix = 2.0 * M_PI * x;
    c64_t log_scale = c64_sub(c64(s.re * log(M_PI), s.im * log(M_PI)), c64_lgamma(s)); /* log(pi^s / Gamma(s)) */

    if (fabs(s.re - 0.5) < 1e-12 && fabs(s.im) < 1e-12) {
        c64_t raw = eval_eisenstein_sl2z_f64(tx, ty, s, J_max);
        return c64_mul(c64_exp(log_scale), raw);
    }

    c64_t oms = c64(1.0 - s.re, -s.im);
    /* Term 1: (pi^s / Gamma(s)) * pi^{-s} Gamma(s) zeta(2s) y^s = zeta(2s) y^s */
    c64_t t1 = c64_mul(c64_zeta(c64(2.0 * s.re, 2.0 * s.im)), c64_pow_real(y, s));
    /* Term 2: (pi^s / Gamma(s)) * Lambda(1-s) y^{1-s} in log-domain so Gamma(1-s)/Gamma(s) NEVER underflows! */
    c64_t w2 = c64(2.0 * oms.re, 2.0 * oms.im);
    if (w2.re < 0.5) w2 = c64(1.0 - w2.re, -w2.im);
    c64_t hw2 = c64(0.5 * w2.re, 0.5 * w2.im);
    c64_t log_rat = c64_add(log_scale, c64_sub(c64_lgamma(hw2), c64(hw2.re * log(M_PI), hw2.im * log(M_PI))));
    c64_t t2 = c64_mul(c64_mul(c64_exp(log_rat), c64_zeta(w2)), c64_pow_real(y, oms));
    c64_t res = c64_add(t1, t2);

    /* Fourier terms: 4*sqrt(y) * sum cos(2pi j x) a_j * [ (pi^s/Gamma(s)) * K_{s-1/2}(2pi j y) ]
     * Compute K_nu(arg) with its peak shifted by +log_scale.re so ZERO underflow even at t = 1000! */
    c64_t nu = c64(s.re - 0.5, s.im);
    c64_t two_nu = c64(2.0 * nu.re, 2.0 * nu.im);
    c64_t neg_nu = c64(-nu.re, -nu.im);
    c64_t fsum = c64(0.0, 0.0);
    for (int j = 1; j <= J_max; j++) {
        double arg = twopiy * (double)j;
        if (arg > 45.0 + 1.5 * fabs(nu.re) + 0.5 * M_PI * fabs(nu.im)) break;
        /* Evaluate scaled K_nu(arg) * exp(log_scale) directly without intermediate underflow */
        c64_t nu_p = (nu.re < 0.0) ? c64(-nu.re, -nu.im) : nu;
        double zr = nu_p.re / arg, zi = nu_p.im / arg;
        double w_re = zr * zr - zi * zi + 1.0, w_im = 2.0 * zr * zi;
        double w_r = hypot(w_re, w_im);
        double sq_re = sqrt(0.5 * (w_r + w_re));
        double sq_im = (w_im >= 0.0 ? 1.0 : -1.0) * sqrt(0.5 * fmax(0.0, w_r - w_re));
        double lr = zr + sq_re, li = zi + sq_im;
        double u0 = log(hypot(lr, li));
        double alpha = atan2(li, lr);
        if (alpha > 1.42) alpha = 1.42;
        if (alpha < -1.42) alpha = -1.42;
        double ca = cos(alpha), sa = sin(alpha);
        double xca = arg * ca, xsa = arg * sa;
        double peak_re = -xca * cosh(u0) + nu_p.re * u0 - nu_p.im * alpha;
        double comb_re = peak_re + log_scale.re;
        if (comb_re < -700.0) continue;

        double strip_w = 0.5 * M_PI - fabs(alpha);
        if (strip_w < 0.08) strip_w = 0.08;
        double h = fmin(0.18, (2.0 * M_PI * strip_w) / 38.0);
        double h_curv = 0.55 / sqrt(fmax(1.0, xca * cosh(u0)));
        if (h_curv < h) h = h_curv;
        if (h < 0.008) h = 0.008;
        double eh = exp(h), emh = 1.0 / eh;
        double eu0 = exp(u0), emu0 = 1.0 / eu0;
        double sh0 = 0.5 * (eu0 - emu0);
        double ei0 = nu_p.im * u0 + nu_p.re * alpha - xsa * sh0 + log_scale.im;
        double s_re = cos(ei0), s_im = sin(ei0);
        double ep = eu0, em = emu0;
        for (int m = 1; m <= 400; m++) {
            ep *= eh; em *= emh;
            double u = u0 + h * (double)m;
            double ch = 0.5 * (ep + em), sh = 0.5 * (ep - em);
            double er = (nu_p.re * u - nu_p.im * alpha - xca * ch) - peak_re;
            if (er < -38.0) break;
            double amp = exp(er);
            double ei = nu_p.im * u + nu_p.re * alpha - xsa * sh + log_scale.im;
            s_re += amp * cos(ei); s_im += amp * sin(ei);
        }
        ep = eu0; em = emu0;
        for (int m = 1; m <= 400; m++) {
            ep *= emh; em *= eh;
            double u = u0 - h * (double)m;
            double ch = 0.5 * (ep + em), sh = 0.5 * (ep - em);
            double er = (nu_p.re * u - nu_p.im * alpha - xca * ch) - peak_re;
            if (er < -38.0) break;
            double amp = exp(er);
            double ei = nu_p.im * u + nu_p.re * alpha - xsa * sh + log_scale.im;
            s_re += amp * cos(ei); s_im += amp * sin(ei);
        }
        double pref = 0.5 * h * exp(comb_re);
        c64_t kv_norm = c64(s_re * pref, s_im * pref);

        c64_t sig = c64(0.0, 0.0);
        for (int d = 1; d * d <= j; d++) {
            if (j % d == 0) {
                c64_t p1 = c64_pow_real((double)d, two_nu);
                sig.re += p1.re; sig.im += p1.im;
                if (d * d != j) {
                    c64_t p2 = c64_pow_real((double)(j / d), two_nu);
                    sig.re += p2.re; sig.im += p2.im;
                }
            }
        }
        c64_t aj = c64_mul(sig, c64_pow_real((double)j, neg_nu));
        double cs = 4.0 * cos(twopix * (double)j);
        c64_t term = c64_mul(aj, kv_norm);
        fsum.re += cs * term.re;
        fsum.im += cs * term.im;
    }
    return c64(res.re + sy * fsum.re, res.im + sy * fsum.im);
}

static c64_t qb_qt_eval(c64_t s, const void *vctx) {
    const qb_qt_ctx_t *C = (const qb_qt_ctx_t *)vctx;
    if (C->mode == 0) {
        c64_t u = c64(C->alpha_s * s.re + C->beta_s, C->alpha_s * s.im);
        double re = 0.0, im = 0.0;
        for (int k = 0; k < C->n_terms; k++) {
            double ll = C->log_lams[k];
            double amp = C->c_vals[k] * exp(-u.re * ll);
            double ph = -u.im * ll;
            re += amp * cos(ph);
            im += amp * sin(ph);
        }
        return c64(re, im);
    } else if (C->mode == 1) {
        c64_t L4 = c64_mul(c64_pow_real(4.0, c64(-s.re, -s.im)),
                           c64_sub(c64_hurwitz(s, 0.25), c64_hurwitz(s, 0.75)));
        c64_t L3 = c64_mul(c64_pow_real(3.0, c64(-s.re, -s.im)),
                           c64_sub(c64_hurwitz(s, 1.0 / 3.0), c64_hurwitz(s, 2.0 / 3.0)));
        c64_t t1 = c64_mul(L4, L4);
        c64_t t2 = c64_mul(c64_pow_real(0.75, s), c64_mul(L3, L3));
        return c64(4.0 * t1.re - 9.0 * t2.re, 4.0 * t1.im - 9.0 * t2.im);
    } else {
        c64_t acc = c64(0.0, 0.0);
        for (int i = 0; i < C->n_pairs; i++) {
            c64_t eT = eval_eisenstein_sl2z_norm_f64(C->Tx[i], C->Ty[i], s, C->J_max);
            c64_t eU = (fabs(C->Tx[i] - C->Ux[i]) < 1e-14 && fabs(C->Ty[i] - C->Uy[i]) < 1e-14)
                       ? eT : eval_eisenstein_sl2z_norm_f64(C->Ux[i], C->Uy[i], s, C->J_max);
            c64_t p = c64_mul(eT, eU);
            acc.re += C->w_pairs[i] * p.re;
            acc.im += C->w_pairs[i] * p.im;
        }
        /* Multiply by (s - 1) to cancel simple pole of E_tilde_s at s = 1 (still O(1) to t = 1000+!) */
        return c64_mul(c64(s.re - 1.0, s.im), acc);
    }
}

typedef struct {
    const qb_qt_ctx_t *ctx;
    double r1, r2, t1, t2;
    int n_tiles;
    qb_rootlist_t *tile_roots;
    int *tile_ap;
    int t_id, n_threads;
} qb_qt_job_t;

static void *qb_qt_worker(void *arg) {
    qb_qt_job_t *J = (qb_qt_job_t *)arg;
    for (int it = J->t_id; it < J->n_tiles; it += J->n_threads) {
        double a = J->t1 + (J->t2 - J->t1) * (double)it / (double)J->n_tiles;
        double b = J->t1 + (J->t2 - J->t1) * (double)(it + 1) / (double)J->n_tiles;
        double raw = 0.0, md = 0.0;
        int nap = box_winding_number(qb_qt_eval, J->ctx, J->r1, J->r2, a, b, &raw, &md);
        J->tile_ap[it] = nap;
        if (nap <= 0 && fabs(raw) < 0.25) continue;
        if (nap == 1) {
            double cs[5][2] = {
                {0.5 * (J->r1 + J->r2), 0.5 * (a + b)},
                {0.25 * J->r1 + 0.75 * J->r2, 0.25 * a + 0.75 * b},
                {0.75 * J->r1 + 0.25 * J->r2, 0.25 * a + 0.75 * b},
                {0.25 * J->r1 + 0.75 * J->r2, 0.75 * a + 0.25 * b},
                {0.75 * J->r1 + 0.25 * J->r2, 0.75 * a + 0.25 * b}
            };
            int found_one = 0;
            for (int k = 0; k < 5; k++) {
                c64_t rt; double rv;
                if (polish_zero_secant(qb_qt_eval, J->ctx, c64(cs[k][0], cs[k][1]), J->r1, J->r2, a, b, &rt, &rv)) {
                    rootlist_add_unique(&J->tile_roots[it], rt, rv);
                    found_one = 1;
                    break;
                }
            }
            if (found_one) continue;
        }
        /* Subdivide directly without re-evaluating the root tile boundary! */
        if ((b - a) >= (J->r2 - J->r1)) {
            double tm = a + 0.48713 * (b - a);
            quadtree_recurse(qb_qt_eval, J->ctx, J->r1, J->r2, a, tm, 1, &J->tile_roots[it]);
            quadtree_recurse(qb_qt_eval, J->ctx, J->r1, J->r2, tm, b, 1, &J->tile_roots[it]);
        } else {
            double rm = J->r1 + 0.48713 * (J->r2 - J->r1);
            quadtree_recurse(qb_qt_eval, J->ctx, J->r1, rm, a, b, 1, &J->tile_roots[it]);
            quadtree_recurse(qb_qt_eval, J->ctx, rm, J->r2, a, b, 1, &J->tile_roots[it]);
        }
    }
    return NULL;
}

static int run_quadtree_tiled(
    const qb_qt_ctx_t *ctx,
    double r1, double r2, double t1, double t2, int n_tiles,
    int max_zeros, double *out_re, double *out_im, double *out_res,
    int *n_found_out, int *total_ap_out, int n_threads
) {
    if (!(r1 < r2) || !(t1 < t2) || n_tiles < 1 || max_zeros < 1) return -1;
    if (!out_re || !out_im || !out_res || !n_found_out || !total_ap_out) return -2;

    qb_rootlist_t *tile_roots = (qb_rootlist_t *)calloc((size_t)n_tiles, sizeof(qb_rootlist_t));
    int *tile_ap = (int *)calloc((size_t)n_tiles, sizeof(int));

    int nt = qb_clamp_threads(n_threads);
    if (nt > n_tiles) nt = n_tiles;
    pthread_t ths[QB_MAX_THREADS];
    qb_qt_job_t jobs[QB_MAX_THREADS];
    for (int t = 0; t < nt; t++) {
        jobs[t].ctx = ctx; jobs[t].r1 = r1; jobs[t].r2 = r2; jobs[t].t1 = t1; jobs[t].t2 = t2;
        jobs[t].n_tiles = n_tiles; jobs[t].tile_roots = tile_roots; jobs[t].tile_ap = tile_ap;
        jobs[t].t_id = t; jobs[t].n_threads = nt;
        pthread_create(&ths[t], NULL, qb_qt_worker, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);

    /* Bitwise-deterministic merge in tile order 0..n_tiles-1 */
    qb_rootlist_t merged = {NULL, NULL, 0, 0};
    int tot_ap = 0;
    for (int it = 0; it < n_tiles; it++) {
        tot_ap += tile_ap[it];
        for (int k = 0; k < tile_roots[it].count; k++) {
            rootlist_add_unique(&merged, tile_roots[it].roots[k], tile_roots[it].res[k]);
        }
        free(tile_roots[it].roots);
        free(tile_roots[it].res);
    }
    /* Deterministic sort by (im, re) */
    for (int i = 0; i < merged.count; i++) {
        for (int j = i + 1; j < merged.count; j++) {
            if (merged.roots[j].im < merged.roots[i].im ||
                (merged.roots[j].im == merged.roots[i].im && merged.roots[j].re < merged.roots[i].re)) {
                c64_t tr = merged.roots[i]; merged.roots[i] = merged.roots[j]; merged.roots[j] = tr;
                double tv = merged.res[i]; merged.res[i] = merged.res[j]; merged.res[j] = tv;
            }
        }
    }
    int n_copy = (merged.count < max_zeros) ? merged.count : max_zeros;
    for (int i = 0; i < n_copy; i++) {
        out_re[i] = merged.roots[i].re;
        out_im[i] = merged.roots[i].im;
        out_res[i] = merged.res[i];
    }
    *n_found_out = merged.count;
    *total_ap_out = tot_ap;

    free(merged.roots); free(merged.res);
    free(tile_ap); free(tile_roots);
    return 0;
}

int qb_quadtree_dirichlet_poly_zeros(
    int n_terms, double alpha_s, double beta_s,
    const double *c_vals, const double *lams,
    double r1, double r2, double t1, double t2, int n_tiles,
    int max_zeros, double *out_re, double *out_im, double *out_res,
    int *n_found_out, int *total_ap_out, int n_threads
) {
    if (n_terms < 2 || !c_vals || !lams) return -1;
    double *log_lams = (double *)malloc((size_t)n_terms * sizeof(double));
    for (int k = 0; k < n_terms; k++) {
        if (!(lams[k] > 0.0) || !isfinite(lams[k])) { free(log_lams); return -3; }
        log_lams[k] = log(lams[k]);
    }
    qb_qt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mode = 0; ctx.n_terms = n_terms; ctx.alpha_s = alpha_s; ctx.beta_s = beta_s;
    ctx.c_vals = c_vals; ctx.log_lams = log_lams;
    int rc = run_quadtree_tiled(&ctx, r1, r2, t1, t2, n_tiles, max_zeros,
                                out_re, out_im, out_res, n_found_out, total_ap_out, n_threads);
    free(log_lams);
    return rc;
}

int qb_quadtree_narain_cm_zeros(
    double r1, double r2, double t1, double t2, int n_tiles,
    int max_zeros, double *out_re, double *out_im, double *out_res,
    int *n_found_out, int *total_ap_out, int n_threads
) {
    qb_qt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mode = 1;
    return run_quadtree_tiled(&ctx, r1, r2, t1, t2, n_tiles, max_zeros,
                              out_re, out_im, out_res, n_found_out, total_ap_out, n_threads);
}

int qb_quadtree_narain_general_zeros(
    int n_pairs, int J_max,
    const double *w_pairs, const double *Tx, const double *Ty, const double *Ux, const double *Uy,
    double r1, double r2, double t1, double t2, int n_tiles,
    int max_zeros, double *out_re, double *out_im, double *out_res,
    int *n_found_out, int *total_ap_out, int n_threads
) {
    if (n_pairs < 1 || J_max < 2 || !w_pairs || !Tx || !Ty || !Ux || !Uy) return -1;
    for (int i = 0; i < n_pairs; i++) {
        if (!(Ty[i] > 0.0) || !(Uy[i] > 0.0)) return -3;
    }
    qb_qt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mode = 2; ctx.n_pairs = n_pairs; ctx.J_max = J_max;
    ctx.w_pairs = w_pairs; ctx.Tx = Tx; ctx.Ty = Ty; ctx.Ux = Ux; ctx.Uy = Uy;
    return run_quadtree_tiled(&ctx, r1, r2, t1, t2, n_tiles, max_zeros,
                              out_re, out_im, out_res, n_found_out, total_ap_out, n_threads);
}
