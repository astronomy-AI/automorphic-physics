/*
 * lg_nondual_maass.c — Pillar 1 C11 Core for gln_langlands_gravity_engine v1.0.1
 *
 * Higher-Rank Non-Self-Dual & Non-Algebraic Automorphic L-Functions & Twisted-AFE Bootstrap:
 *  - Arbitrary degree d = 1..16 smooth-adaptive Rubinstein Mellin-Barnes kernels f1, f2
 *  - Parallel batch evaluation of L(s), Hardy Z(s), and X-split FE checks (deg 1..16)
 *  - Exact multiplicative Dirichlet series & analytic Jacobian for GL(3), Sp(4), GL(4)
 *  - 28T bitwise-deterministic Levenberg-Marquardt / Gauss-Newton twisted-AFE bootstrap solver
 *    with exact zero-shrinkage per-prime ridge & analytic covariance errors
 *
 * Strictly IEEE-754 compliant (-fno-fast-math -ffp-contract=off), 0 UB, bitwise 1T==12T==28T.
 */
#include "lg_common.h"
#include <Accelerate/Accelerate.h>
#include <complex.h>

typedef struct {
    double re;
    double im;
} c128_t;

static inline c128_t c128_add(c128_t a, c128_t b) { return (c128_t){a.re + b.re, a.im + b.im}; }
static inline c128_t c128_sub(c128_t a, c128_t b) { return (c128_t){a.re - b.re, a.im - b.im}; }
static inline c128_t c128_mul(c128_t a, c128_t b) {
    return (c128_t){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static inline c128_t c128_conj(c128_t a) { return (c128_t){a.re, -a.im}; }
static inline c128_t c128_div(c128_t a, c128_t b) {
    double ar = fabs(b.re), ai = fabs(b.im);
    if (ar >= ai) {
        double r = b.im / b.re;
        double d = b.re + b.im * r;
        return (c128_t){(a.re + a.im * r) / d, (a.im - a.re * r) / d};
    } else {
        double r = b.re / b.im;
        double d = b.im + b.re * r;
        return (c128_t){(a.re * r + a.im) / d, (a.im * r - a.re) / d};
    }
}
static inline c128_t c128_exp(c128_t z) {
    double e = exp(z.re);
    return (c128_t){e * cos(z.im), e * sin(z.im)};
}
static inline c128_t c128_log(c128_t z) {
    return (c128_t){0.5 * log(z.re * z.re + z.im * z.im), atan2(z.im, z.re)};
}

/* 15-16 digit complex log(Gamma(z)) via Godfrey/Lanczos (g = 7, 9-term) + reflection */
static c128_t c128_lgamma(c128_t z) {
    static const double p[9] = {
        0.99999999999980993227684700473478,
        676.520368121885098567009190444019,
        -1259.13921672240287047156078755283,
        771.3234287776530788486528258894,
        -176.61502916214059906584551354,
        12.507343278686904814458936853,
        -0.13857109526572011689554707,
        9.984369578019570859563e-6,
        1.50563273514931155834e-7
    };
    if (z.re < 0.5) {
        /* log(Gamma(z)) = log(pi) - log(sin(pi*z)) - log(Gamma(1 - z)) */
        c128_t one_m_z = {1.0 - z.re, -z.im};
        c128_t lg1 = c128_lgamma(one_m_z);
        /* Compute log(sin(pi*z)) without overflow for large |Im(z)| */
        double px = M_PI * z.re;
        double py = M_PI * z.im;
        c128_t lsin;
        if (fabs(py) > 20.0) {
            /* sin(px + i*py) = (e^{i px - py} - e^{-i px + py}) / (2i) */
            double sgn = (py > 0.0) ? 1.0 : -1.0;
            double apy = fabs(py);
            /* Main term: (1/2) * exp(apy) * exp(i*(sgn*(-px + pi/2))) */
            double re_part = apy - log(2.0);
            double im_part = (py > 0.0) ? (-px + 0.5 * M_PI) : (px - 0.5 * M_PI);
            /* Correction: 1 - exp(-2*apy +/- 2i*px) */
            double em = exp(-2.0 * apy);
            double ang = (py > 0.0) ? (2.0 * px) : (-2.0 * px);
            c128_t corr = {1.0 - em * cos(ang), -em * sin(ang)};
            c128_t lc = c128_log(corr);
            lsin.re = re_part + lc.re;
            lsin.im = im_part + lc.im;
            (void)sgn;
        } else {
            c128_t sz = {sin(px) * cosh(py), cos(px) * sinh(py)};
            lsin = c128_log(sz);
        }
        return (c128_t){log(M_PI) - lsin.re - lg1.re, -lsin.im - lg1.im};
    }
    c128_t zm1 = {z.re - 1.0, z.im};
    c128_t x = {p[0], 0.0};
    for (int i = 1; i < 9; i++) {
        c128_t den = {zm1.re + (double)i, zm1.im};
        c128_t inv = c128_div((c128_t){p[i], 0.0}, den);
        x.re += inv.re;
        x.im += inv.im;
    }
    c128_t t = {zm1.re + 7.5, zm1.im};
    c128_t lt = c128_log(t);
    c128_t lx = c128_log(x);
    c128_t zh = {zm1.re + 0.5, zm1.im};
    c128_t prod = c128_mul(zh, lt);
    /* 0.5 * log(2*pi) = 0.91893853320467274178032973640562 */
    return (c128_t){
        0.91893853320467274178032973640562 + prod.re - t.re + lx.re,
        prod.im - t.im + lx.im
    };
}

static inline c128_t log_gamma_R_sum(c128_t z, int deg, const double *mus_re, const double *mus_im) {
    static const double LOG_PI = 1.14472988584940017414342735135306;
    c128_t acc = {0.0, 0.0};
    for (int j = 0; j < deg; j++) {
        c128_t w = {0.5 * (z.re + mus_re[j]), 0.5 * (z.im + mus_im[j])};
        c128_t lg = c128_lgamma(w);
        acc.re += lg.re - w.re * LOG_PI;
        acc.im += lg.im - w.im * LOG_PI;
    }
    return acc;
}

/* ============================================================================
 * 1. Smooth Pure-Exponential Rubinstein Mellin-Barnes Batch Kernel (deg 1..16)
 * ============================================================================ */

static void compute_rubinstein_f12_one(
    int deg,
    const double *mus_re, const double *mus_im,
    const double *musd_re, const double *musd_im,
    c128_t s, double Q, int N,
    double b, double theta, double nu, double U, int n_pts,
    const double *log_n,
    double *f1_re, double *f1_im,
    double *f2_re, double *f2_im
) {
    c128_t lg_ref = log_gamma_R_sum(s, deg, mus_re, mus_im);
    c128_t one_m_s = {1.0 - s.re, -s.im};
    double du = (n_pts > 1) ? (2.0 * U / (double)(n_pts - 1)) : 0.0;
    double scale = du / (2.0 * M_PI);
    /* Q is the arithmetic conductor N_cond: Lambda(s) = Q^{s/2} Gamma_R(s) L(s), so (sqrt(Q))^z = exp(0.5*log(Q)*z) */
    double logQ_half = 0.5 * log(Q);

    double *w1r = (double *)malloc((size_t)n_pts * sizeof(double));
    double *w1i = (double *)malloc((size_t)n_pts * sizeof(double));
    double *w2r = (double *)malloc((size_t)n_pts * sizeof(double));
    double *w2i = (double *)malloc((size_t)n_pts * sizeof(double));
    double *u_arr = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!w1r || !w1i || !w2r || !w2i || !u_arr) {
        free(w1r); free(w1i); free(w2r); free(w2i); free(u_arr);
        return;
    }

    for (int k = 0; k < n_pts; k++) {
        double u = -U + du * (double)k;
        u_arr[k] = u;
        c128_t z = {nu, u};
        c128_t sz = {s.re + z.re, s.im + z.im};
        c128_t omsz = {one_m_s.re + z.re, one_m_s.im + z.im};
        c128_t lg1 = log_gamma_R_sum(sz, deg, mus_re, mus_im);
        c128_t lg2 = log_gamma_R_sum(omsz, deg, musd_re, musd_im);
        /* shift * z = (b + i*theta)*(nu + i*u) */
        c128_t shz = {b * nu - theta * u, b * u + theta * nu};
        c128_t e1 = c128_exp((c128_t){lg1.re - lg_ref.re + shz.re, lg1.im - lg_ref.im + shz.im});
        c128_t e2 = c128_exp((c128_t){lg2.re - lg_ref.re - shz.re, lg2.im - lg_ref.im - shz.im});
        /* Multiply by (scale / z) * exp(z * 0.5 * logQ) -- fold Q^{z/2} into weights so per-n is just n^{-z}! */
        c128_t qz = c128_exp((c128_t){nu * logQ_half, u * logQ_half});
        c128_t inv_z = c128_div((c128_t){scale, 0.0}, z);
        c128_t fac = c128_mul(inv_z, qz);
        c128_t c1 = c128_mul(e1, fac);
        c128_t c2 = c128_mul(e2, fac);
        /* Trapezoidal endpoint weight 0.5 */
        if (k == 0 || k == n_pts - 1) {
            c1.re *= 0.5; c1.im *= 0.5;
            c2.re *= 0.5; c2.im *= 0.5;
        }
        w1r[k] = c1.re; w1i[k] = c1.im;
        w2r[k] = c2.re; w2i[k] = c2.im;
    }

    /* For each n = 1..N: n^{-nu - i u} = exp(-nu*log_n) * (cos(u*log_n) - i*sin(u*log_n))
     * Use recurrence in u (uniform spacing du!) -> ZERO cos/sin calls in inner loop!! */
    for (int n = 0; n < N; n++) {
        double ln = log_n[n];
        double decay = exp(-nu * ln);
        double dtheta = -du * ln;
        double cd = cos(dtheta), sd = sin(dtheta);
        double ang0 = U * ln; /* -(-U)*ln = +U*ln */
        double er = cos(ang0), ei = sin(ang0);
        double s1r = 0.0, s1i = 0.0, s2r = 0.0, s2i = 0.0;
        for (int k = 0; k < n_pts; k++) {
            /* w * (er + i*ei) */
            s1r += w1r[k] * er - w1i[k] * ei;
            s1i += w1r[k] * ei + w1i[k] * er;
            s2r += w2r[k] * er - w2i[k] * ei;
            s2i += w2r[k] * ei + w2i[k] * er;
            /* Periodic exact trig refresh every 64 steps to prevent recurrence drift! */
            if (((k + 1) & 63) == 0 && (k + 1) < n_pts) {
                double ang = -u_arr[k + 1] * ln;
                er = cos(ang);
                ei = sin(ang);
            } else {
                double ner = er * cd - ei * sd;
                double nei = er * sd + ei * cd;
                er = ner;
                ei = nei;
            }
        }
        f1_re[n] = s1r * decay;
        f1_im[n] = s1i * decay;
        f2_re[n] = s2r * decay;
        f2_im[n] = s2i * decay;
    }

    free(w1r); free(w1i); free(w2r); free(w2i); free(u_arr);
}

typedef struct {
    int deg, N, n_eq, tid, n_threads;
    const double *mus_re, *mus_im, *musd_re, *musd_im;
    const double *s_re, *s_im, *Q_arr, *b_arr, *theta_arr, *nu_arr, *U_arr;
    const int *npts_arr;
    const double *log_n;
    double *out_f1_re, *out_f1_im, *out_f2_re, *out_f2_im;
} RubF12Task;

static void *rub_f12_worker(void *arg) {
    RubF12Task *t = (RubF12Task *)arg;
    for (int e = t->tid; e < t->n_eq; e += t->n_threads) {
        size_t off = (size_t)e * (size_t)t->N;
        compute_rubinstein_f12_one(
            t->deg,
            t->mus_re + (size_t)e * (size_t)t->deg,
            t->mus_im + (size_t)e * (size_t)t->deg,
            t->musd_re + (size_t)e * (size_t)t->deg,
            t->musd_im + (size_t)e * (size_t)t->deg,
            (c128_t){t->s_re[e], t->s_im[e]},
            t->Q_arr[e], t->N,
            t->b_arr[e], t->theta_arr[e], t->nu_arr[e], t->U_arr[e], t->npts_arr[e],
            t->log_n,
            t->out_f1_re + off, t->out_f1_im + off,
            t->out_f2_re + off, t->out_f2_im + off
        );
    }
    return NULL;
}

int lg_rubinstein_f12_batch(
    int deg, int N, int n_eq,
    const double *mus_re, const double *mus_im,
    const double *musd_re, const double *musd_im,
    const double *s_re, const double *s_im,
    const double *Q_arr, const double *b_arr, const double *theta_arr,
    const double *nu_arr, const double *U_arr, const int *npts_arr,
    int n_threads,
    double *out_f1_re, double *out_f1_im,
    double *out_f2_re, double *out_f2_im
) {
    if (deg < 1 || deg > 16 || N < 1 || n_eq < 1) return -1;
    for (int e = 0; e < n_eq; e++) {
        if (!(Q_arr[e] > 0.0) || !(nu_arr[e] > 0.0) || !(U_arr[e] > 0.0) || npts_arr[e] < 16) return -2;
    }
    double *log_n = (double *)malloc((size_t)N * sizeof(double));
    if (!log_n) return -3;
    for (int n = 0; n < N; n++) log_n[n] = log((double)(n + 1));

    int nt = lg_clamp_threads(n_threads);
    if (nt > n_eq) nt = n_eq;
    pthread_t th[LG_MAX_THREADS];
    RubF12Task tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (RubF12Task){
            deg, N, n_eq, i, nt,
            mus_re, mus_im, musd_re, musd_im,
            s_re, s_im, Q_arr, b_arr, theta_arr, nu_arr, U_arr, npts_arr,
            log_n, out_f1_re, out_f1_im, out_f2_re, out_f2_im
        };
    }
    if (nt == 1) {
        rub_f12_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, rub_f12_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    free(log_n);
    return 0;
}

/* ============================================================================
 * 2. Parallel Smooth-Adaptive Rubinstein L(s) & Hardy Z(t) Evaluator (deg 1..16)
 * ============================================================================ */

typedef struct {
    int deg, N, n_s, tid, n_threads;
    const double *mus_re, *mus_im, *musd_re, *musd_im;
    double Q, eps_re, eps_im;
    const double *an_re, *an_im;
    const double *s_re, *s_im;
    double b_shift, theta_scale, t_scale, nu, U;
    int n_pts, theta_mode; /* 0 = smooth adaptive tanh, 1 = fixed theta_scale */
    const double *log_n;
    double *out_L_re, *out_L_im, *out_Z_re, *out_Z_im;
} RubEvalLTask;

static void *rub_eval_L_worker(void *arg) {
    RubEvalLTask *t = (RubEvalLTask *)arg;
    double *f1r = (double *)malloc((size_t)t->N * sizeof(double));
    double *f1i = (double *)malloc((size_t)t->N * sizeof(double));
    double *f2r = (double *)malloc((size_t)t->N * sizeof(double));
    double *f2i = (double *)malloc((size_t)t->N * sizeof(double));
    if (!f1r || !f1i || !f2r || !f2i) {
        free(f1r); free(f1i); free(f2r); free(f2i);
        return NULL;
    }
    c128_t eps = {t->eps_re, t->eps_im};
    double eps_ang = atan2(t->eps_im, t->eps_re);
    c128_t eps_mhalf = {cos(-0.5 * eps_ang), sin(-0.5 * eps_ang)};
    double logQ = log(t->Q);

    for (int idx = t->tid; idx < t->n_s; idx += t->n_threads) {
        c128_t s = {t->s_re[idx], t->s_im[idx]};
        double theta;
        if (t->theta_mode == 0) {
            theta = -t->theta_scale * (0.25 * M_PI * (double)t->deg) * tanh(s.im / t->t_scale);
        } else {
            theta = t->theta_scale;
        }
        compute_rubinstein_f12_one(
            t->deg, t->mus_re, t->mus_im, t->musd_re, t->musd_im,
            s, t->Q, t->N, t->b_shift, theta, t->nu, t->U, t->n_pts,
            t->log_n, f1r, f1i, f2r, f2i
        );
        /* S1 = sum a_n n^{-s} f1(s,n); S2 = sum conj(a_n) n^{-(1-s)} f2(1-s,n) */
        double s1r = 0.0, s1i = 0.0, s2r = 0.0, s2i = 0.0;
        double om_sr = 1.0 - s.re, om_si = -s.im;
        for (int n = 0; n < t->N; n++) {
            double ln = t->log_n[n];
            /* n^{-s} */
            double d1 = exp(-s.re * ln);
            double ang1 = -s.im * ln;
            c128_t n1 = {d1 * cos(ang1), d1 * sin(ang1)};
            /* n^{-(1-s)} */
            double d2 = exp(-om_sr * ln);
            double ang2 = -om_si * ln;
            c128_t n2 = {d2 * cos(ang2), d2 * sin(ang2)};
            c128_t a = {t->an_re[n], t->an_im[n]};
            c128_t ac = {t->an_re[n], -t->an_im[n]};
            c128_t t1 = c128_mul(c128_mul(a, n1), (c128_t){f1r[n], f1i[n]});
            c128_t t2 = c128_mul(c128_mul(ac, n2), (c128_t){f2r[n], f2i[n]});
            s1r += t1.re; s1i += t1.im;
            s2r += t2.re; s2i += t2.im;
        }
        /* Q^{1/2 - s} * eps * S2 */
        c128_t qfac = c128_exp((c128_t){(0.5 - s.re) * logQ, -s.im * logQ});
        c128_t term2 = c128_mul(c128_mul(eps, qfac), (c128_t){s2r, s2i});
        c128_t Lval = {s1r + term2.re, s1i + term2.im};
        t->out_L_re[idx] = Lval.re;
        t->out_L_im[idx] = Lval.im;

        if (t->out_Z_re && t->out_Z_im) {
            /* Hardy Z(t) = eps^{-1/2} * exp(i * (Im(log Gamma_R(s)) + 0.5*t*log(Q))) * L(s) */
            c128_t lgr = log_gamma_R_sum(s, t->deg, t->mus_re, t->mus_im);
            double phi = lgr.im + 0.5 * s.im * logQ;
            c128_t rot = c128_mul(eps_mhalf, (c128_t){cos(phi), sin(phi)});
            c128_t Zval = c128_mul(rot, Lval);
            t->out_Z_re[idx] = Zval.re;
            t->out_Z_im[idx] = Zval.im;
        }
    }

    free(f1r); free(f1i); free(f2r); free(f2i);
    return NULL;
}

int lg_rubinstein_eval_L_batch(
    int deg, int N, int n_s,
    const double *mus_re, const double *mus_im,
    const double *musd_re, const double *musd_im,
    double Q, double eps_re, double eps_im,
    const double *an_re, const double *an_im,
    const double *s_re, const double *s_im,
    double b_shift, double theta_scale, double t_scale,
    double nu, double U, int n_pts, int theta_mode,
    int n_threads,
    double *out_L_re, double *out_L_im,
    double *out_Z_re, double *out_Z_im
) {
    if (deg < 1 || deg > 16 || N < 1 || n_s < 1 || !(Q > 0.0) || !(nu > 0.0) || !(U > 0.0) || n_pts < 16) return -1;
    if (theta_mode == 0 && !(t_scale > 0.0)) return -2;
    double *log_n = (double *)malloc((size_t)N * sizeof(double));
    if (!log_n) return -3;
    for (int n = 0; n < N; n++) log_n[n] = log((double)(n + 1));

    int nt = lg_clamp_threads(n_threads);
    if (nt > n_s) nt = n_s;
    pthread_t th[LG_MAX_THREADS];
    RubEvalLTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (RubEvalLTask){
            deg, N, n_s, i, nt,
            mus_re, mus_im, musd_re, musd_im,
            Q, eps_re, eps_im, an_re, an_im, s_re, s_im,
            b_shift, theta_scale, t_scale, nu, U, n_pts, theta_mode,
            log_n, out_L_re, out_L_im, out_Z_re, out_Z_im
        };
    }
    if (nt == 1) {
        rub_eval_L_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, rub_eval_L_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    free(log_n);
    return 0;
}

/* ============================================================================
 * 3. Exact Multiplicative Dirichlet Series + Analytic Jacobian (GL3, Sp4, GL4)
 * ============================================================================
 * mode == 0: GL(3) non-self-dual: (1 - a_p X + conj(a_p) X^2 - X^3)^{-1}
 *            params: [Re a_{p_0}, Im a_{p_0}, ..., Re a_{p_{n_pa-1}}, Im a_{p_{n_pa-1}}] (2*n_pa params)
 * mode == 1: Sp(4) self-dual: (1 - a_p X + b_p X^2 - a_p X^3 + X^4)^{-1}
 *            params: [a_{p_0}..a_{p_{n_pa-1}}, b_{p_0}..b_{p_{n_pb-1}}] (n_pa + n_pb params)
 * mode == 2: GL(4) non-self-dual: (1 - a_p X + b_p X^2 - conj(a_p) X^3 + X^4)^{-1}
 *            params: [Re a_{p_0}, Im a_{p_0}.. (2*n_pa), b_{p_0}..b_{p_{n_pb-1}}] (2*n_pa + n_pb params)
 */
static int build_dirichlet_and_jac(
    int mode, int N, int n_pa, int n_pb,
    const int *primes, const double *params,
    double *a_re, double *a_im,
    double *dA_re, double *dA_im /* shape (n_params, N) row-major! */
) {
    int n_params = (mode == 0) ? (2 * n_pa) : ((mode == 1) ? (n_pa + n_pb) : (2 * n_pa + n_pb));
    double *ar = (double *)calloc((size_t)(N + 1), sizeof(double));
    double *ai = (double *)calloc((size_t)(N + 1), sizeof(double));
    double *old_r = (double *)malloc((size_t)(N + 1) * sizeof(double));
    double *old_i = (double *)malloc((size_t)(N + 1) * sizeof(double));
    if (!ar || !ai || !old_r || !old_i) {
        free(ar); free(ai); free(old_r); free(old_i);
        return -1;
    }
    ar[1] = 1.0;

    /* Per-prime power & derivative tables (max power <= 20 since 2^20 > 1e6) */
    enum { MAXK = 24 };
    double *pk_r = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *pk_i = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *dx_r = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *dx_i = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *dy_r = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *dy_i = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *db_r = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    double *db_i = (double *)calloc((size_t)n_pa * MAXK, sizeof(double));
    int *klen = (int *)calloc((size_t)n_pa, sizeof(int));
    if (!pk_r || !pk_i || !dx_r || !dx_i || !dy_r || !dy_i || !db_r || !db_i || !klen) {
        free(ar); free(ai); free(old_r); free(old_i);
        free(pk_r); free(pk_i); free(dx_r); free(dx_i);
        free(dy_r); free(dy_i); free(db_r); free(db_i); free(klen);
        return -2;
    }

    for (int j = 0; j < n_pa; j++) {
        int p = primes[j];
        if (p > N) break;
        c128_t ap = {0.0, 0.0};
        double bp = 0.0;
        if (mode == 0) {
            ap.re = params[2 * j];
            ap.im = params[2 * j + 1];
        } else if (mode == 1) {
            ap.re = params[j];
            bp = (j < n_pb) ? params[n_pa + j] : 0.0;
        } else {
            ap.re = params[2 * j];
            ap.im = params[2 * j + 1];
            bp = (j < n_pb) ? params[2 * n_pa + j] : 0.0;
        }
        size_t base = (size_t)j * MAXK;
        pk_r[base + 0] = 1.0; pk_i[base + 0] = 0.0;
        pk_r[base + 1] = ap.re; pk_i[base + 1] = ap.im;
        dx_r[base + 1] = 1.0; dx_i[base + 1] = 0.0;
        dy_r[base + 1] = 0.0; dy_i[base + 1] = (mode == 1) ? 0.0 : 1.0;

        int k = 2;
        int64_t pk = (int64_t)p * (int64_t)p;
        while (pk <= N && k < MAXK) {
            c128_t v1 = {pk_r[base + k - 1], pk_i[base + k - 1]};
            c128_t v2 = {pk_r[base + k - 2], pk_i[base + k - 2]};
            c128_t v3 = (k >= 3) ? (c128_t){pk_r[base + k - 3], pk_i[base + k - 3]} : (c128_t){0.0, 0.0};
            c128_t v4 = (k >= 4) ? (c128_t){pk_r[base + k - 4], pk_i[base + k - 4]} : (c128_t){0.0, 0.0};

            c128_t dx1 = {dx_r[base + k - 1], dx_i[base + k - 1]};
            c128_t dx2 = {dx_r[base + k - 2], dx_i[base + k - 2]};
            c128_t dx3 = (k >= 3) ? (c128_t){dx_r[base + k - 3], dx_i[base + k - 3]} : (c128_t){0.0, 0.0};
            c128_t dx4 = (k >= 4) ? (c128_t){dx_r[base + k - 4], dx_i[base + k - 4]} : (c128_t){0.0, 0.0};

            c128_t dy1 = {dy_r[base + k - 1], dy_i[base + k - 1]};
            c128_t dy2 = {dy_r[base + k - 2], dy_i[base + k - 2]};
            c128_t dy3 = (k >= 3) ? (c128_t){dy_r[base + k - 3], dy_i[base + k - 3]} : (c128_t){0.0, 0.0};
            c128_t dy4 = (k >= 4) ? (c128_t){dy_r[base + k - 4], dy_i[base + k - 4]} : (c128_t){0.0, 0.0};

            c128_t db1 = {db_r[base + k - 1], db_i[base + k - 1]};
            c128_t db2 = {db_r[base + k - 2], db_i[base + k - 2]};
            c128_t db3 = (k >= 3) ? (c128_t){db_r[base + k - 3], db_i[base + k - 3]} : (c128_t){0.0, 0.0};
            c128_t db4 = (k >= 4) ? (c128_t){db_r[base + k - 4], db_i[base + k - 4]} : (c128_t){0.0, 0.0};

            c128_t apc = c128_conj(ap);
            if (mode == 0) {
                /* a_{p^k} = ap*v1 - conj(ap)*v2 + v3 */
                c128_t val = c128_add(c128_sub(c128_mul(ap, v1), c128_mul(apc, v2)), v3);
                c128_t dvx = c128_add(c128_sub(c128_add(v1, c128_mul(ap, dx1)), c128_add(v2, c128_mul(apc, dx2))), dx3);
                c128_t dvy = c128_add(
                    c128_sub(
                        c128_add((c128_t){-v1.im, v1.re}, c128_mul(ap, dy1)),
                        c128_add((c128_t){v2.im, -v2.re}, c128_mul(apc, dy2))
                    ),
                    dy3
                );
                pk_r[base + k] = val.re; pk_i[base + k] = val.im;
                dx_r[base + k] = dvx.re; dx_i[base + k] = dvx.im;
                dy_r[base + k] = dvy.re; dy_i[base + k] = dvy.im;
            } else if (mode == 1) {
                /* a_{p^k} = ap*v1 - bp*v2 + ap*v3 - v4 (strictly real) */
                double val = ap.re * v1.re - bp * v2.re + ap.re * v3.re - v4.re;
                double dvx = v1.re + ap.re * dx1.re - bp * dx2.re + v3.re + ap.re * dx3.re - dx4.re;
                double dvb = ap.re * db1.re - v2.re - bp * db2.re + ap.re * db3.re - db4.re;
                pk_r[base + k] = val;
                dx_r[base + k] = dvx;
                db_r[base + k] = dvb;
            } else {
                /* GL(4): a_{p^k} = ap*v1 - bp*v2 + conj(ap)*v3 - v4 */
                c128_t val = c128_sub(
                    c128_add(
                        c128_sub(c128_mul(ap, v1), (c128_t){bp * v2.re, bp * v2.im}),
                        c128_mul(apc, v3)
                    ),
                    v4
                );
                c128_t dvx = c128_sub(
                    c128_add(
                        c128_sub(c128_add(v1, c128_mul(ap, dx1)), (c128_t){bp * dx2.re, bp * dx2.im}),
                        c128_add(v3, c128_mul(apc, dx3))
                    ),
                    dx4
                );
                c128_t dvy = c128_sub(
                    c128_add(
                        c128_sub(c128_add((c128_t){-v1.im, v1.re}, c128_mul(ap, dy1)), (c128_t){bp * dy2.re, bp * dy2.im}),
                        c128_add((c128_t){v3.im, -v3.re}, c128_mul(apc, dy3))
                    ),
                    dy4
                );
                c128_t dvb = c128_sub(
                    c128_add(
                        c128_sub(c128_mul(ap, db1), c128_add(v2, (c128_t){bp * db2.re, bp * db2.im})),
                        c128_mul(apc, db3)
                    ),
                    db4
                );
                pk_r[base + k] = val.re; pk_i[base + k] = val.im;
                dx_r[base + k] = dvx.re; dx_i[base + k] = dvx.im;
                dy_r[base + k] = dvy.re; dy_i[base + k] = dvy.im;
                db_r[base + k] = dvb.re; db_i[base + k] = dvb.im;
            }
            k++;
            pk *= p;
        }
        klen[j] = k;

        memcpy(old_r, ar, (size_t)(N + 1) * sizeof(double));
        memcpy(old_i, ai, (size_t)(N + 1) * sizeof(double));
        pk = p;
        for (int e = 1; e < k; e++) {
            double vr = pk_r[base + e], vi = pk_i[base + e];
            int lim = (int)(N / pk);
            for (int m = 1; m <= lim; m++) {
                if (m % p != 0 && (old_r[m] != 0.0 || old_i[m] != 0.0)) {
                    int idx = m * (int)pk;
                    ar[idx] = old_r[m] * vr - old_i[m] * vi;
                    ai[idx] = old_r[m] * vi + old_i[m] * vr;
                }
            }
            pk *= p;
        }
    }

    for (int n = 0; n < N; n++) {
        a_re[n] = ar[n + 1];
        a_im[n] = ai[n + 1];
    }

    if (dA_re && dA_im) {
        memset(dA_re, 0, (size_t)n_params * (size_t)N * sizeof(double));
        memset(dA_im, 0, (size_t)n_params * (size_t)N * sizeof(double));
        for (int j = 0; j < n_pa; j++) {
            int p = primes[j];
            if (p > N || klen[j] == 0) continue;
            size_t base = (size_t)j * MAXK;
            int64_t pk = p;
            for (int e = 1; e < klen[j]; e++) {
                int lim = (int)(N / pk);
                double xr = dx_r[base + e], xi = dx_i[base + e];
                double yr = dy_r[base + e], yi = dy_i[base + e];
                double br = db_r[base + e], bi = db_i[base + e];
                int row_x = (mode == 1) ? j : (2 * j);
                int row_y = (mode == 1) ? -1 : (2 * j + 1);
                int row_b = (mode == 0 || j >= n_pb) ? -1 : ((mode == 1) ? (n_pa + j) : (2 * n_pa + j));
                for (int m = 1; m <= lim; m++) {
                    if (m % p == 0) continue;
                    double amr = ar[m], ami = ai[m];
                    if (amr == 0.0 && ami == 0.0) continue;
                    int idx = m * (int)pk - 1;
                    dA_re[(size_t)row_x * (size_t)N + (size_t)idx] = amr * xr - ami * xi;
                    dA_im[(size_t)row_x * (size_t)N + (size_t)idx] = amr * xi + ami * xr;
                    if (row_y >= 0) {
                        dA_re[(size_t)row_y * (size_t)N + (size_t)idx] = amr * yr - ami * yi;
                        dA_im[(size_t)row_y * (size_t)N + (size_t)idx] = amr * yi + ami * yr;
                    }
                    if (row_b >= 0) {
                        dA_re[(size_t)row_b * (size_t)N + (size_t)idx] = amr * br - ami * bi;
                        dA_im[(size_t)row_b * (size_t)N + (size_t)idx] = amr * bi + ami * br;
                    }
                }
                pk *= p;
            }
        }
    }

    free(ar); free(ai); free(old_r); free(old_i);
    free(pk_r); free(pk_i); free(dx_r); free(dx_i);
    free(dy_r); free(dy_i); free(db_r); free(db_i); free(klen);
    return 0;
}

int lg_build_higher_rank_dirichlet(
    int mode, int N, int n_pa, int n_pb,
    const int *primes, const double *params,
    double *a_re, double *a_im,
    double *dA_re, double *dA_im
) {
    if (mode < 0 || mode > 2 || N < 1 || n_pa < 1 || n_pb < 0 || n_pb > n_pa) return -1;
    return build_dirichlet_and_jac(mode, N, n_pa, n_pb, primes, params, a_re, a_im, dA_re, dA_im);
}

/* ============================================================================
 * 4. 28T Bitwise-Deterministic C11 Levenberg-Marquardt Twisted-AFE Bootstrap
 * ============================================================================
 * Residual vector for equation e = 0..n_eq-1 (complex -> 2 real rows):
 *   R_e = sum_{n=0}^{N-1} [ K1[e, n] * a[n] + K2[e, n] * conj(a[n]) ]
 * Jacobian column c = 0..n_params-1:
 *   dR_e / d(param_c) = sum_{n=0}^{N-1} [ K1[e, n] * dA[c, n] + K2[e, n] * conj(dA[c, n]) ]
 * All parallel reductions iterate in strict fixed index order -> bitwise 1T==12T==28T!
 */

typedef struct {
    int n_eq, N, n_params, tid, n_threads;
    const double *K1r, *K1i, *K2r, *K2i;
    const double *ar, *ai, *dAr, *dAi;
    double *res_real; /* length 2*n_eq */
    double *J_real;   /* shape (2*n_eq, n_params) row-major */
} EvalRJTask;

static void *eval_rj_worker(void *arg) {
    EvalRJTask *t = (EvalRJTask *)arg;
    int N = t->N, np = t->n_params;
    for (int e = t->tid; e < t->n_eq; e += t->n_threads) {
        const double *k1r = t->K1r + (size_t)e * (size_t)N;
        const double *k1i = t->K1i + (size_t)e * (size_t)N;
        const double *k2r = t->K2r + (size_t)e * (size_t)N;
        const double *k2i = t->K2i + (size_t)e * (size_t)N;
        double rr = 0.0, ri = 0.0;
        for (int n = 0; n < N; n++) {
            double a_r = t->ar[n], a_i = t->ai[n];
            /* K1 * a + K2 * conj(a) */
            rr += (k1r[n] + k2r[n]) * a_r + (-k1i[n] + k2i[n]) * a_i;
            ri += (k1i[n] + k2i[n]) * a_r + (k1r[n] - k2r[n]) * a_i;
        }
        t->res_real[2 * e] = rr;
        t->res_real[2 * e + 1] = ri;

        if (t->J_real && t->dAr && t->dAi) {
            double *Jr = t->J_real + (size_t)(2 * e) * (size_t)np;
            double *Ji = t->J_real + (size_t)(2 * e + 1) * (size_t)np;
            for (int c = 0; c < np; c++) {
                const double *dr = t->dAr + (size_t)c * (size_t)N;
                const double *di = t->dAi + (size_t)c * (size_t)N;
                double jr = 0.0, ji = 0.0;
                for (int n = 0; n < N; n++) {
                    double d_r = dr[n], d_i = di[n];
                    if (d_r == 0.0 && d_i == 0.0) continue;
                    jr += (k1r[n] + k2r[n]) * d_r + (-k1i[n] + k2i[n]) * d_i;
                    ji += (k1i[n] + k2i[n]) * d_r + (k1r[n] - k2r[n]) * d_i;
                }
                Jr[c] = jr;
                Ji[c] = ji;
            }
        }
    }
    return NULL;
}

typedef struct {
    int n_rows, n_params, tid, n_threads;
    const double *J_real, *res_real;
    double *H_mat; /* n_params x n_params */
    double *g_vec; /* n_params */
} NormalEqTask;

static void *normal_eq_worker(void *arg) {
    NormalEqTask *t = (NormalEqTask *)arg;
    int nr = t->n_rows, np = t->n_params;
    for (int i = t->tid; i < np; i += t->n_threads) {
        double gi = 0.0;
        for (int r = 0; r < nr; r++) {
            gi += t->J_real[(size_t)r * (size_t)np + (size_t)i] * t->res_real[r];
        }
        t->g_vec[i] = gi;
        for (int j = i; j < np; j++) {
            double s = 0.0;
            for (int r = 0; r < nr; r++) {
                s += t->J_real[(size_t)r * (size_t)np + (size_t)i] *
                     t->J_real[(size_t)r * (size_t)np + (size_t)j];
            }
            t->H_mat[(size_t)i * (size_t)np + (size_t)j] = s;
            t->H_mat[(size_t)j * (size_t)np + (size_t)i] = s;
        }
    }
    return NULL;
}

/* Deterministic in-C Cholesky solver for SPD matrix A (n x n) + inverse diagonal for sigma_p */
static int cholesky_factor(int n, const double *A, double *L) {
    memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[(size_t)i * (size_t)n + (size_t)j];
            for (int k = 0; k < j; k++) {
                s -= L[(size_t)i * (size_t)n + (size_t)k] * L[(size_t)j * (size_t)n + (size_t)k];
            }
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) return -1;
                L[(size_t)i * (size_t)n + (size_t)i] = sqrt(s);
            } else {
                L[(size_t)i * (size_t)n + (size_t)j] = s / L[(size_t)j * (size_t)n + (size_t)j];
            }
        }
    }
    return 0;
}

static void cholesky_solve(int n, const double *L, const double *b, double *x) {
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[(size_t)i * (size_t)n + (size_t)k] * x[k];
        x[i] = s / L[(size_t)i * (size_t)n + (size_t)i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = x[i];
        for (int k = i + 1; k < n; k++) s -= L[(size_t)k * (size_t)n + (size_t)i] * x[k];
        x[i] = s / L[(size_t)i * (size_t)n + (size_t)i];
    }
}

int lg_twisted_afe_lm_solve(
    int mode, int N, int n_pa, int n_pb, int n_eq,
    const int *primes,
    const double *K1_re, const double *K1_im,
    const double *K2_re, const double *K2_im,
    const double *ridge, /* per-parameter L2 ridge (0.0 for zero-shrinkage certified primes!) */
    int max_iter, double ftol, int n_threads,
    double *params_io,      /* in: initial guess, out: converged params */
    double *out_res_real,   /* length 2*n_eq */
    double *out_sigma,      /* length n_params: estimated per-param std error */
    int *out_iters
) {
    if (mode < 0 || mode > 2 || N < 1 || n_pa < 1 || n_pb < 0 || n_pb > n_pa || n_eq < 1 || max_iter < 1) return -1;
    int np = (mode == 0) ? (2 * n_pa) : ((mode == 1) ? (n_pa + n_pb) : (2 * n_pa + n_pb));
    int nr = 2 * n_eq;
    int nt = lg_clamp_threads(n_threads);

    double *ar = (double *)malloc((size_t)N * sizeof(double));
    double *ai = (double *)malloc((size_t)N * sizeof(double));
    double *dAr = (double *)malloc((size_t)np * (size_t)N * sizeof(double));
    double *dAi = (double *)malloc((size_t)np * (size_t)N * sizeof(double));
    double *J_real = (double *)malloc((size_t)nr * (size_t)np * sizeof(double));
    double *res_cur = (double *)malloc((size_t)nr * sizeof(double));
    double *res_try = (double *)malloc((size_t)nr * sizeof(double));
    double *H = (double *)malloc((size_t)np * (size_t)np * sizeof(double));
    double *Hd = (double *)malloc((size_t)np * (size_t)np * sizeof(double));
    double *L = (double *)malloc((size_t)np * (size_t)np * sizeof(double));
    double *g = (double *)malloc((size_t)np * sizeof(double));
    double *step = (double *)malloc((size_t)np * sizeof(double));
    double *p_try = (double *)malloc((size_t)np * sizeof(double));
    if (!ar || !ai || !dAr || !dAi || !J_real || !res_cur || !res_try || !H || !Hd || !L || !g || !step || !p_try) {
        free(ar); free(ai); free(dAr); free(dAi); free(J_real); free(res_cur); free(res_try);
        free(H); free(Hd); free(L); free(g); free(step); free(p_try);
        return -2;
    }

    double lam = 1e-6;
    int it_done = 0;

    /* Helper macro-like dispatch for RJ */
    for (int it = 0; it < max_iter; it++) {
        it_done = it + 1;
        build_dirichlet_and_jac(mode, N, n_pa, n_pb, primes, params_io, ar, ai, dAr, dAi);

        int nt_e = (nt > n_eq) ? n_eq : nt;
        pthread_t th[LG_MAX_THREADS];
        EvalRJTask rjk[LG_MAX_THREADS];
        for (int i = 0; i < nt_e; i++) {
            rjk[i] = (EvalRJTask){n_eq, N, np, i, nt_e, K1_re, K1_im, K2_re, K2_im, ar, ai, dAr, dAi, res_cur, J_real};
        }
        if (nt_e == 1) {
            eval_rj_worker(&rjk[0]);
        } else {
            for (int i = 0; i < nt_e; i++) pthread_create(&th[i], NULL, eval_rj_worker, &rjk[i]);
            for (int i = 0; i < nt_e; i++) pthread_join(th[i], NULL);
        }

        double cost = 0.0;
        for (int r = 0; r < nr; r++) cost += res_cur[r] * res_cur[r];
        for (int i = 0; i < np; i++) {
            double ri = ridge ? ridge[i] : 0.0;
            cost += (ri * ri) * params_io[i] * params_io[i];
        }
        cost *= 0.5;

        int nt_p = (nt > np) ? np : nt;
        NormalEqTask nk[LG_MAX_THREADS];
        for (int i = 0; i < nt_p; i++) {
            nk[i] = (NormalEqTask){nr, np, i, nt_p, J_real, res_cur, H, g};
        }
        if (nt_p == 1) {
            normal_eq_worker(&nk[0]);
        } else {
            for (int i = 0; i < nt_p; i++) pthread_create(&th[i], NULL, normal_eq_worker, &nk[i]);
            for (int i = 0; i < nt_p; i++) pthread_join(th[i], NULL);
        }
        /* Add exact ridge contribution */
        for (int i = 0; i < np; i++) {
            double ri = ridge ? ridge[i] : 0.0;
            double r2 = ri * ri;
            H[(size_t)i * (size_t)np + (size_t)i] += r2;
            g[i] += r2 * params_io[i];
        }

        int accepted = 0;
        double new_cost = cost;
        for (int trial = 0; trial < 14; trial++) {
            memcpy(Hd, H, (size_t)np * (size_t)np * sizeof(double));
            for (int i = 0; i < np; i++) {
                double d = H[(size_t)i * (size_t)np + (size_t)i];
                double damp = lam * (d > 1e-12 ? d : 1e-12) + 1e-15;
                Hd[(size_t)i * (size_t)np + (size_t)i] += damp;
            }
            if (cholesky_factor(np, Hd, L) != 0) {
                lam *= 10.0;
                continue;
            }
            double ng_neg[1];
            (void)ng_neg;
            for (int i = 0; i < np; i++) step[i] = -g[i];
            cholesky_solve(np, L, step, step);
            for (int i = 0; i < np; i++) p_try[i] = params_io[i] + step[i];

            build_dirichlet_and_jac(mode, N, n_pa, n_pb, primes, p_try, ar, ai, NULL, NULL);
            for (int i = 0; i < nt_e; i++) {
                rjk[i] = (EvalRJTask){n_eq, N, np, i, nt_e, K1_re, K1_im, K2_re, K2_im, ar, ai, NULL, NULL, res_try, NULL};
            }
            if (nt_e == 1) {
                eval_rj_worker(&rjk[0]);
            } else {
                for (int i = 0; i < nt_e; i++) pthread_create(&th[i], NULL, eval_rj_worker, &rjk[i]);
                for (int i = 0; i < nt_e; i++) pthread_join(th[i], NULL);
            }
            new_cost = 0.0;
            for (int r = 0; r < nr; r++) new_cost += res_try[r] * res_try[r];
            for (int i = 0; i < np; i++) {
                double ri = ridge ? ridge[i] : 0.0;
                new_cost += (ri * ri) * p_try[i] * p_try[i];
            }
            new_cost *= 0.5;
            if (new_cost < cost) {
                memcpy(params_io, p_try, (size_t)np * sizeof(double));
                memcpy(res_cur, res_try, (size_t)nr * sizeof(double));
                lam = (lam * 0.3 > 1e-13) ? (lam * 0.3) : 1e-13;
                accepted = 1;
                break;
            }
            lam *= 5.0;
        }
        if (!accepted) break;
        double rel_dec = (cost - new_cost) / (cost > 1e-30 ? cost : 1e-30);
        double max_step = 0.0;
        for (int i = 0; i < np; i++) {
            if (fabs(step[i]) > max_step) max_step = fabs(step[i]);
        }
        if (rel_dec < ftol && max_step < 1e-11) break;
    }

    /* Final exact residual & covariance at converged params */
    build_dirichlet_and_jac(mode, N, n_pa, n_pb, primes, params_io, ar, ai, dAr, dAi);
    {
        int nt_e = (nt > n_eq) ? n_eq : nt;
        pthread_t th[LG_MAX_THREADS];
        EvalRJTask rjk[LG_MAX_THREADS];
        for (int i = 0; i < nt_e; i++) {
            rjk[i] = (EvalRJTask){n_eq, N, np, i, nt_e, K1_re, K1_im, K2_re, K2_im, ar, ai, dAr, dAi, res_cur, J_real};
        }
        if (nt_e == 1) {
            eval_rj_worker(&rjk[0]);
        } else {
            for (int i = 0; i < nt_e; i++) pthread_create(&th[i], NULL, eval_rj_worker, &rjk[i]);
            for (int i = 0; i < nt_e; i++) pthread_join(th[i], NULL);
        }
        int nt_p = (nt > np) ? np : nt;
        NormalEqTask nk[LG_MAX_THREADS];
        for (int i = 0; i < nt_p; i++) {
            nk[i] = (NormalEqTask){nr, np, i, nt_p, J_real, res_cur, H, g};
        }
        if (nt_p == 1) {
            normal_eq_worker(&nk[0]);
        } else {
            for (int i = 0; i < nt_p; i++) pthread_create(&th[i], NULL, normal_eq_worker, &nk[i]);
            for (int i = 0; i < nt_p; i++) pthread_join(th[i], NULL);
        }
    }
    if (out_res_real) memcpy(out_res_real, res_cur, (size_t)nr * sizeof(double));
    if (out_iters) *out_iters = it_done;
    if (out_sigma) {
        double rss = 0.0;
        for (int r = 0; r < nr; r++) rss += res_cur[r] * res_cur[r];
        double dof = (nr > np) ? (double)(nr - np) : 1.0;
        double s2 = rss / dof;
        for (int i = 0; i < np; i++) {
            double ri = ridge ? ridge[i] : 0.0;
            H[(size_t)i * (size_t)np + (size_t)i] += ri * ri + 1e-18;
        }
        if (cholesky_factor(np, H, L) == 0) {
            double *ei = (double *)calloc((size_t)np, sizeof(double));
            double *sol = (double *)malloc((size_t)np * sizeof(double));
            if (ei && sol) {
                for (int i = 0; i < np; i++) {
                    ei[i] = 1.0;
                    cholesky_solve(np, L, ei, sol);
                    ei[i] = 0.0;
                    out_sigma[i] = (sol[i] > 0.0) ? sqrt(s2 * sol[i]) : 1e9;
                }
            }
            free(ei);
            free(sol);
        } else {
            for (int i = 0; i < np; i++) out_sigma[i] = 1e9;
        }
    }

    free(ar); free(ai); free(dAr); free(dAi); free(J_real); free(res_cur); free(res_try);
    free(H); free(Hd); free(L); free(g); free(step); free(p_try);
    return 0;
}
