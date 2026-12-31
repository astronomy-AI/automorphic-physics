/*
 * lg_sl3_sugra.c — Pillar 4 C11 Core for gln_langlands_gravity_engine v1.0.1
 *
 * Higher-Rank SL(3,Z) Supergravity, 3D Lattice Ewald Epstein Zetas, 2D A_2 Double-RH
 * Resurgence, AdS_5 x S^5 Elliptic Gamma 1-Cocycles, & Order-3 Saddle-Count Sieve:
 *  1. 28T 640-bit (~140+ digit) SL(3,Z) Epstein-Eisenstein E_{[10];s}(Omega, nu2, B)
 *     via BOTH (Omega, nu2) and cured GRV (1001.2535v3 Eq. B.47) weak-coupling expansions
 *  2. 28T 640-bit (~140+ digit) 3D Lattice Terras-Ewald Epstein Zeta for arbitrary SPD 3x3 Gram G
 *  3. 28T 640-bit (~150+ digit) AdS_5 x S^5 Elliptic Gamma function Gamma(z; tau, sigma)
 *  4. 28T 640-bit Complex Riemann xi(s) & 4-Integral 2D A_2 Double-Riemann-Zero Cauchy Box
 *  5. Fast C11 Order-3 Saddle-Count Sieve S_3(M) (OEIS A060839, M <= 10^8+) & 28T Smoothed
 *     Log-Normal Mellin-Bandpass GRH Pole Locker
 *
 * Strictly IEEE-754 / C11, 0 UB, bitwise deterministic 1T == 12T == 28T.
 */
#include "lg_common.h"
#include "lg_bf640.h"

static inline bf_t unpack_bf1(const uint64_t *limbs, int64_t exp_v, int sign_v) {
    bf_t r;
    for (int i = 0; i < BF_NLIMBS; i++) r.limb[i] = limbs[i];
    r.exp = exp_v; r.sign = sign_v;
    return r;
}

static inline void pack_bf1(bf_t v, uint64_t *limbs, int64_t *exp_v, int *sign_v) {
    for (int i = 0; i < BF_NLIMBS; i++) limbs[i] = v.limb[i];
    *exp_v = v.exp; *sign_v = v.sign;
}

/* ============================================================================
 * 1. 640-Bit Complex Riemann zeta(s) & Completed xi(s) via Euler-Maclaurin
 * ============================================================================ */

static cbf_t cbf_zeta_em(cbf_t s, int N_em, int M_bern) {
    bf_ensure_init();
    bf_t one = bf_from_u64(1ULL);
    bf_t half = bf_ldexp(one, -1);
    /* Direct sum n = 1 .. N_em - 1: n^{-s} = exp(-s * log(n)) */
    cbf_t sum = {one, bf_zero()};
    cbf_t neg_s = {bf_neg(s.re), bf_neg(s.im)};
    for (int n = 2; n < N_em; n++) {
        bf_t ln = bf_log(bf_from_i64(n));
        cbf_t term = cbf_exp((cbf_t){bf_mul(neg_s.re, ln), bf_mul(neg_s.im, ln)});
        sum = cbf_add(sum, term);
    }
    bf_t bfN = bf_from_i64(N_em);
    bf_t lN = bf_log(bfN);
    cbf_t N_ms = cbf_exp((cbf_t){bf_mul(neg_s.re, lN), bf_mul(neg_s.im, lN)});
    /* N^{1-s} / (s - 1) + (1/2) N^{-s} */
    cbf_t sm1 = {bf_sub(s.re, one), s.im};
    cbf_t N_1ms = cbf_mul_bf(N_ms, bfN);
    sum = cbf_add(sum, cbf_div(N_1ms, sm1));
    sum = cbf_add(sum, cbf_mul_bf(N_ms, half));

    /* Bernoulli tail: sum_{k=1}^{M_bern} (B_{2k}/(2k)!) * s(s+1)...(s+2k-2) * N^{-(s+2k-1)} */
    bf_t invN = bf_inv(bfN);
    bf_t invN2 = bf_mul(invN, invN);
    cbf_t poch = s; /* k=1: s */
    cbf_t Npow = cbf_mul_bf(N_ms, invN); /* N^{-(s+1)} */
    int64_t prev_te = 1000000LL;
    for (int k = 1; k <= M_bern && k <= 105; k++) {
        cbf_t term = cbf_mul_bf(cbf_mul(poch, Npow), g_bf_const.bern_div_fact[k]);
        int64_t te = (!bf_is_zero(&term.re)) ? term.re.exp : -1000000LL;
        if (!bf_is_zero(&term.im) && term.im.exp > te) te = term.im.exp;
        /* Optimal asymptotic truncation guard prevents Bernoulli blowup at large |Im(s)|. */
        if (k > 3 && te > prev_te + 4) break;
        sum = cbf_add(sum, term);
        if (te < -540) break;
        prev_te = te;
        cbf_t f1 = {bf_add(s.re, bf_from_i64(2 * k - 1)), s.im};
        cbf_t f2 = {bf_add(s.re, bf_from_i64(2 * k)), s.im};
        poch = cbf_mul(poch, cbf_mul(f1, f2));
        Npow = cbf_mul_bf(Npow, invN2);
    }
    return sum;
}

static cbf_t cbf_xi(cbf_t s, int N_em, int M_bern) {
    /* xi(s) = pi^{-s/2} * Gamma(s/2) * zeta(s)
     * Use functional equation xi(s) = xi(1 - s) whenever Re(s) < 0.5 for optimal stability! */
    bf_ensure_init();
    if (bf_to_double(&s.re) < 0.5) {
        cbf_t oms = {bf_sub(bf_from_u64(1ULL), s.re), bf_neg(s.im)};
        return cbf_xi(oms, N_em, M_bern);
    }
    cbf_t sh = {bf_ldexp(s.re, -1), bf_ldexp(s.im, -1)};
    bf_t lpi = bf_log(bf_pi());
    cbf_t lg = cbf_lgamma(sh);
    cbf_t pref = cbf_exp((cbf_t){bf_sub(lg.re, bf_mul(sh.re, lpi)), bf_sub(lg.im, bf_mul(sh.im, lpi))});
    cbf_t zt = cbf_zeta_em(s, N_em, M_bern);
    return cbf_mul(pref, zt);
}

static bf_t bf_zeta_real(bf_t s) {
    /* Real zeta(s) for s != 1 (uses reflection for s < 0.5) */
    double sd = bf_to_double(&s);
    if (sd < 0.5) {
        /* zeta(s) = 2^s * pi^{s-1} * sin(pi*s/2) * Gamma(1-s) * zeta(1-s) */
        bf_t one = bf_from_u64(1ULL);
        bf_t oms = bf_sub(one, s);
        bf_t z1 = cbf_zeta_em((cbf_t){oms, bf_zero()}, 90, 65).re;
        bf_t g1 = bf_gamma_pos(oms);
        bf_t sn, cs;
        bf_sincos(bf_ldexp(bf_mul(bf_pi(), s), -1), &sn, &cs);
        (void)cs;
        bf_t p2 = bf_exp(bf_mul(s, bf_ln2()));
        bf_t ppi = bf_exp(bf_mul(bf_sub(s, one), bf_log(bf_pi())));
        return bf_mul(bf_mul(bf_mul(p2, ppi), sn), bf_mul(g1, z1));
    }
    return cbf_zeta_em((cbf_t){s, bf_zero()}, 90, 65).re;
}

/* ============================================================================
 * 2. 640-Bit SL(2,Z) & SL(3,Z) Epstein-Eisenstein Series E_{[10];s}
 *    (Both (Omega, nu2) and Cured GRV 1001.2535v3 Eq. B.47 Expansions!)
 * ============================================================================ */

static bf_t sl2_eisenstein_bf640(bf_t tau_x, bf_t tau_y, bf_t s, int N_max) {
    bf_ensure_init();
    bf_t one = bf_from_u64(1ULL);
    bf_t half = bf_ldexp(one, -1);
    bf_t two_s = bf_ldexp(s, 1);
    bf_t ly = bf_log(tau_y);
    bf_t lpi = bf_log(bf_pi());

    /* Exact analytic Kronecker limit at the removable singularity s = 1/2:
     * lim_{s->1/2} [2*zeta(2s)*y^s + 2*sqrt(pi)*Gamma(s-1/2)/Gamma(s)*zeta(2s-1)*y^{1-s}]
     *   = 2*sqrt(y) * (ln(y) + 2*gamma_E - 2*ln(4*pi)) ? Wait: exact expansion:
     *   2*(1/(2e) + gamma_E)*(1 + e*ln y) = 1/e + 2*gamma_E + ln y;
     *   2*sqrt(pi)*(1/e - gamma_E)*(1 + (gamma_E + 2*ln 2)*e)*(-1/2 - e*ln(2*pi))*(1 - e*ln y)
     *     = -(1/e + 2*ln 2 + 2*ln(2*pi) - ln y) = -1/e - 2*ln(4*pi) + ln y;
     *   Sum = sqrt(y) * (2*ln(y) + 2*gamma_E - 2*ln(4*pi)) = 2*sqrt(y)*(ln(y) + gamma_E - ln(4*pi))! */
    bf_t diff_half = bf_sub(s, half);
    bf_t const_terms;
    if (bf_is_zero(&diff_half) || diff_half.exp < -100) {
        bf_t ln_4pi = bf_add(lpi, bf_ldexp(bf_ln2(), 1));
        const_terms = bf_ldexp(bf_mul(bf_sqrt(tau_y), bf_sub(bf_add(ly, bf_euler_gamma()), ln_4pi)), 1);
    } else {
        bf_t t0 = bf_ldexp(bf_mul(bf_zeta_real(two_s), bf_exp(bf_mul(s, ly))), 1);
        bf_t t1;
        bf_t oms = bf_sub(one, s);
        if (bf_to_double(&s) < 0.5) {
            bf_t c1 = bf_exp(bf_mul(bf_sub(two_s, one), lpi));
            cbf_t lgs = cbf_lgamma((cbf_t){s, bf_zero()});
            cbf_t lg1 = cbf_lgamma((cbf_t){oms, bf_zero()});
            bf_t gr = bf_exp(bf_sub(lg1.re, lgs.re));
            bf_t sn, cs; bf_sincos(lgs.im, &sn, &cs); (void)sn;
            if (cs.sign) gr = bf_neg(gr);
            t1 = bf_ldexp(bf_mul(bf_mul(c1, gr), bf_mul(bf_zeta_real(bf_ldexp(oms, 1)), bf_exp(bf_mul(oms, ly)))), 1);
        } else {
            bf_t smh = bf_sub(s, half);
            bf_t gr = bf_div(bf_gamma_pos(smh), bf_gamma_pos(s));
            bf_t z = bf_zeta_real(bf_sub(two_s, one));
            t1 = bf_ldexp(bf_mul(bf_mul(bf_sqrt_pi(), gr), bf_mul(z, bf_exp(bf_mul(oms, ly)))), 1);
        }
        const_terms = bf_add(t0, t1);
    }

    bf_t smh = bf_sub(s, half);
    bf_t om2s = bf_sub(one, two_s);
    bf_t tpi = bf_two_pi();
    cbf_t lgs = cbf_lgamma((cbf_t){s, bf_zero()});
    bf_t inv_gs = bf_exp(bf_neg(lgs.re));
    { bf_t sn, cs; bf_sincos(lgs.im, &sn, &cs); (void)sn; if (cs.sign) inv_gs = bf_neg(inv_gs); }
    bf_t pref = bf_ldexp(bf_mul(bf_mul(bf_exp(bf_mul(s, lpi)), inv_gs), bf_sqrt(tau_y)), 3);

    bf_t acc = bf_zero();
    for (int k = 1; k <= N_max; k++) {
        bf_t arg = bf_mul_i64(bf_mul(tpi, tau_y), k);
        if (bf_to_double(&arg) > 380.0) break;
        bf_t sig = bf_zero();
        for (int d = 1; d * d <= k; d++) {
            if (k % d == 0) {
                sig = bf_add(sig, bf_exp(bf_mul(om2s, bf_log(bf_from_i64(d)))));
                if (d * d != k) {
                    sig = bf_add(sig, bf_exp(bf_mul(om2s, bf_log(bf_from_i64(k / d)))));
                }
            }
        }
        bf_t kp = bf_exp(bf_mul(smh, bf_log(bf_from_i64(k))));
        bf_t bk = bf_besselk_real(smh, arg);
        bf_t sn, cs;
        bf_sincos(bf_mul_i64(bf_mul(tpi, tau_x), k), &sn, &cs);
        (void)sn;
        bf_t env = bf_mul(bf_mul(kp, sig), bk);
        bf_t term = bf_mul(env, cs);
        acc = bf_add(acc, term);
        /* Check the Bessel envelope (not term*cos) to avoid premature loop termination
         * whenever k*tau_x is a quarter-integer (e.g. B_ns=0.29 at k=25 -> 7.25, or B_ns=0.25 at k=9)! */
        if (k > 8 && (bf_is_zero(&env) || env.exp < acc.exp - 540)) break;
    }
    return bf_add(const_terms, bf_mul(pref, acc));
}

typedef struct {
    int M_cut, mode_yT, include_grv_bug, tid, n_threads;
    bf_t Om1, Om2, T2, s, B_rr, B_ns;
    bf_t *per_job; /* M_cut * (2*M_cut + 1) slots -> full 28T load balance & deterministic ordered reduction! */
} Sl3InstTask;

static void *sl3_inst_worker(void *arg) {
    Sl3InstTask *t = (Sl3InstTask *)arg;
    bf_t tpi = bf_two_pi();
    bf_t sm1 = bf_sub(t->s, bf_from_u64(1ULL));
    double arg_cut = 380.0; /* exp(-380) < 1e-165! */
    bf_t tpi_T2 = bf_mul(tpi, t->T2);
    int M = t->M_cut;
    int width = 2 * M + 1;
    int total_jobs = M * width;

    for (int job = t->tid; job < total_jobs; job += t->n_threads) {
        int m3 = job / width + 1;
        int m1 = (job % width) - M;
        if (t->mode_yT && !t->include_grv_bug && m1 == 0) {
            t->per_job[job] = bf_zero();
            continue;
        }
        bf_t sum_j = bf_zero();
        bf_t inv_m3 = bf_inv(bf_from_i64(m3));
        bf_t fac_m3 = bf_mul_i64(tpi_T2, m3);
        bf_t m1_Om1 = bf_mul_i64(t->Om1, m1);
        bf_t m1_Om2 = bf_mul_i64(t->Om2, m1);
        bf_t m1_Brr = bf_mul_i64(t->B_rr, m1);
        if (m1 != 0 && bf_to_double(&fac_m3) * fabs(bf_to_double(&m1_Om2)) > arg_cut) {
            t->per_job[job] = bf_zero();
            continue;
        }
        for (int m2 = -M; m2 <= M; m2++) {
            if (m1 == 0 && m2 == 0) continue;
            bf_t zr = bf_sub(bf_from_i64(m2), m1_Om1);
            bf_t zi = bf_neg(m1_Om2);
            bf_t az = bf_sqrt(bf_add(bf_mul(zr, zr), bf_mul(zi, zi)));
            bf_t arg = bf_mul(fac_m3, az);
            if (bf_to_double(&arg) > arg_cut) continue;
            bf_t phase_arg = bf_mul_i64(bf_mul(tpi, bf_add(m1_Brr, bf_mul_i64(t->B_ns, m2))), m3);
            bf_t sn, cs;
            bf_sincos(phase_arg, &sn, &cs);
            (void)sn;
            bf_t ratio = bf_mul(az, inv_m3);
            bf_t rp = bf_exp(bf_mul(sm1, bf_log(ratio)));
            bf_t bk = bf_besselk_real(sm1, arg);
            bf_t term = bf_ldexp(bf_mul(bf_mul(rp, bk), cs), 1);
            sum_j = bf_add(sum_j, term);
        }
        t->per_job[job] = sum_j;
    }
    return NULL;
}

int lg_sl3_e10_bf640(
    const uint64_t *Om1_l, int64_t Om1_e, int Om1_s,
    const uint64_t *Om2_l, int64_t Om2_e, int Om2_s,
    const uint64_t *nu2_l, int64_t nu2_e, int nu2_s,
    const uint64_t *s_l, int64_t s_e, int s_s,
    const uint64_t *Brr_l, int64_t Brr_e, int Brr_s,
    const uint64_t *Bns_l, int64_t Bns_e, int Bns_s,
    int mode_yT, int include_grv_bug, int M_cut, int N_sl2, int n_threads,
    uint64_t *out_l, int64_t *out_e, int *out_s
) {
    bf_ensure_init();
    if (M_cut < 1 || N_sl2 < 1) return -1;
    bf_t Om1 = unpack_bf1(Om1_l, Om1_e, Om1_s);
    bf_t Om2 = unpack_bf1(Om2_l, Om2_e, Om2_s);
    bf_t nu2 = unpack_bf1(nu2_l, nu2_e, nu2_s);
    bf_t s = unpack_bf1(s_l, s_e, s_s);
    bf_t B_rr = unpack_bf1(Brr_l, Brr_e, Brr_s);
    bf_t B_ns = unpack_bf1(Bns_l, Bns_e, Bns_s);
    if (Om2.sign || bf_is_zero(&Om2) || nu2.sign || bf_is_zero(&nu2)) return -2;

    bf_t one = bf_from_u64(1ULL);
    bf_t half = bf_ldexp(one, -1);
    bf_t three = bf_from_u64(3ULL);
    bf_t six = bf_from_u64(6ULL);
    bf_t inv3 = bf_inv(three);
    bf_t inv6 = bf_inv(six);
    bf_t T2 = bf_inv(bf_sqrt(bf_mul(nu2, Om2)));
    bf_t lpi = bf_log(bf_pi());
    cbf_t lgs = cbf_lgamma((cbf_t){s, bf_zero()});
    bf_t inv_gs = bf_exp(bf_neg(lgs.re));
    { bf_t sn, cs; bf_sincos(lgs.im, &sn, &cs); (void)sn; if (cs.sign) inv_gs = bf_neg(inv_gs); }
    bf_t two_pi_s_invgs = bf_ldexp(bf_mul(bf_exp(bf_mul(s, lpi)), inv_gs), 1);

    int total_jobs = M_cut * (2 * M_cut + 1);
    bf_t *per_job = (bf_t *)calloc((size_t)total_jobs, sizeof(bf_t));
    if (!per_job) return -3;
    int nt = lg_clamp_threads(n_threads);
    if (nt > total_jobs) nt = total_jobs;
    pthread_t th[LG_MAX_THREADS];
    Sl3InstTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (Sl3InstTask){M_cut, mode_yT, include_grv_bug, i, nt, Om1, Om2, T2, s, B_rr, B_ns, per_job};
    }
    if (nt == 1) {
        sl3_inst_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, sl3_inst_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    bf_t acc_inst = bf_zero();
    for (int j = 0; j < total_jobs; j++) acc_inst = bf_add(acc_inst, per_job[j]);
    free(per_job);

    bf_t res;
    if (!mode_yT) {
        bf_t lnu2 = bf_log(nu2);
        bf_t lOm2 = bf_log(Om2);
        bf_t t0 = bf_mul(bf_exp(bf_mul(bf_neg(bf_mul(s, inv3)), lnu2)), sl2_eisenstein_bf640(Om1, Om2, s, N_sl2));
        /* t1 = 2*pi * Gamma(s-1)/Gamma(s) * zeta(2s-2) * nu2^{(2s-3)/3}
         * Note Gamma(s-1)/Gamma(s) = 1/(s-1)! Exact even for s < 1 (no pole at negative integers except s=1)! */
        bf_t sm1 = bf_sub(s, one);
        bf_t t1 = bf_mul(
            bf_div(bf_two_pi(), sm1),
            bf_mul(bf_zeta_real(bf_ldexp(sm1, 1)), bf_exp(bf_mul(bf_mul(bf_sub(bf_ldexp(s, 1), three), inv3), lnu2)))
        );
        bf_t pref = bf_mul(
            two_pi_s_invgs,
            bf_mul(
                bf_exp(bf_mul(bf_mul(bf_sub(s, three), inv6), lnu2)),
                bf_exp(bf_mul(bf_ldexp(bf_sub(one, s), -1), lOm2))
            )
        );
        res = bf_add(bf_add(t0, t1), bf_mul(pref, acc_inst));
    } else {
        /* Cured GRV Eq. B.47 weak-coupling expansion in (y8, T) */
        bf_t y8 = bf_inv(bf_mul(bf_mul(Om2, Om2), T2));
        bf_t ly8 = bf_log(y8);
        bf_t lT2 = bf_log(T2);
        bf_t two_s = bf_ldexp(s, 1);
        bf_t t0 = bf_ldexp(bf_mul(bf_zeta_real(two_s), bf_exp(bf_mul(bf_neg(bf_mul(two_s, inv3)), ly8))), 1);
        bf_t smh = bf_sub(s, half);
        cbf_t lgsmh = cbf_lgamma((cbf_t){smh, bf_zero()});
        bf_t gr = bf_exp(bf_sub(lgsmh.re, lgs.re));
        {
            bf_t sn1, cs1, sn2, cs2;
            bf_sincos(lgsmh.im, &sn1, &cs1);
            bf_sincos(lgs.im, &sn2, &cs2);
            (void)sn1; (void)sn2;
            if ((cs1.sign ^ cs2.sign) != 0) gr = bf_neg(gr);
        }
        bf_t y8_p = bf_exp(bf_mul(bf_mul(bf_sub(two_s, three), inv6), ly8));
        bf_t t1 = bf_mul(bf_mul(bf_sqrt_pi(), gr), bf_mul(y8_p, sl2_eisenstein_bf640(B_ns, T2, smh, N_sl2)));

        /* acc2: m1 >= 1, m2 >= 1 */
        bf_t tpi = bf_two_pi();
        bf_t tpi_Om2 = bf_mul(tpi, Om2);
        bf_t tpi_Om1 = bf_mul(tpi, Om1);
        bf_t acc2 = bf_zero();
        for (int m1 = 1; m1 <= 2 * M_cut; m1++) {
            bf_t lm1 = bf_log(bf_from_i64(m1));
            for (int m2 = 1; m2 <= 2 * M_cut; m2++) {
                bf_t arg = bf_mul_i64(tpi_Om2, (int64_t)m1 * (int64_t)m2);
                if (bf_to_double(&arg) > 380.0) break;
                bf_t sn, cs;
                bf_sincos(bf_mul_i64(tpi_Om1, (int64_t)m1 * (int64_t)m2), &sn, &cs);
                (void)sn;
                bf_t ratio = bf_exp(bf_mul(smh, bf_sub(lm1, bf_log(bf_from_i64(m2)))));
                bf_t bk = bf_besselk_real(smh, arg);
                acc2 = bf_add(acc2, bf_ldexp(bf_mul(bf_mul(ratio, bk), cs), 2));
            }
        }
        bf_t pref2 = bf_mul(
            two_pi_s_invgs,
            bf_mul(
                bf_exp(bf_mul(bf_ldexp(bf_sub(two_s, one), -2), lT2)),
                bf_exp(bf_mul(bf_neg(bf_mul(bf_add(two_s, three), bf_ldexp(inv6, -1))), ly8))
            )
        );
        bf_t pref3 = bf_mul(two_pi_s_invgs, bf_mul(bf_sqrt(T2), y8_p));
        res = bf_add(bf_add(t0, t1), bf_add(bf_mul(pref2, acc2), bf_mul(pref3, acc_inst)));
    }
    pack_bf1(res, out_l, out_e, out_s);
    return 0;
}

/* ============================================================================
 * 3. 28T 640-Bit 3D Lattice Terras-Ewald Epstein Zeta for Arbitrary SPD 3x3 Gram G
 *    E_3(G, s) = sum_{n in Z^3 \ {0}} (n^T G n)^{-s}
 *    pi^{-s} Gamma(s) E_3(G, s) = -1/s - 1/(sqrt(det G)*(3/2 - s))
 *      + sum_{n!=0} [ Gamma(s, pi*Q(n))/(pi*Q(n))^s + det(G)^{-1/2} * Gamma(3/2-s, pi*Q*(n))/(pi*Q*(n))^{3/2-s} ]
 * ============================================================================ */

typedef struct {
    int L_max, tid, n_threads;
    bf_t G[3][3], Ginv[3][3];
    bf_t s, three_half_m_s, inv_sqrt_detG;
    bf_t *per_n1; /* (2*L_max + 1) slots -> deterministic ordered sum! */
} Ewald3DTask;

static void *ewald3d_worker(void *arg) {
    Ewald3DTask *t = (Ewald3DTask *)arg;
    int L = t->L_max;
    bf_t pi_v = bf_pi();
    double q_cut = 350.0;

    for (int i1 = t->tid; i1 <= 2 * L; i1 += t->n_threads) {
        int n1 = i1 - L;
        bf_t bn1 = bf_from_i64(n1);
        bf_t sum = bf_zero();
        for (int n2 = -L; n2 <= L; n2++) {
            bf_t bn2 = bf_from_i64(n2);
            for (int n3 = -L; n3 <= L; n3++) {
                if (n1 == 0 && n2 == 0 && n3 == 0) continue;
                bf_t bn3 = bf_from_i64(n3);
                bf_t v[3] = {bn1, bn2, bn3};
                /* Direct quadratic form Q(n) = n^T G n */
                bf_t q_dir = bf_zero(), q_dual = bf_zero();
                for (int r = 0; r < 3; r++) {
                    bf_t gr = bf_zero(), dr = bf_zero();
                    for (int c = 0; c < 3; c++) {
                        gr = bf_add(gr, bf_mul(t->G[r][c], v[c]));
                        dr = bf_add(dr, bf_mul(t->Ginv[r][c], v[c]));
                    }
                    q_dir = bf_add(q_dir, bf_mul(v[r], gr));
                    q_dual = bf_add(q_dual, bf_mul(v[r], dr));
                }
                bf_t x1 = bf_mul(pi_v, q_dir);
                if (bf_to_double(&x1) < q_cut) {
                    bf_t g1 = bf_gamma_upper(t->s, x1);
                    bf_t d1 = bf_exp(bf_mul(t->s, bf_log(x1)));
                    sum = bf_add(sum, bf_div(g1, d1));
                }
                bf_t x2 = bf_mul(pi_v, q_dual);
                if (bf_to_double(&x2) < q_cut) {
                    bf_t g2 = bf_gamma_upper(t->three_half_m_s, x2);
                    bf_t d2 = bf_exp(bf_mul(t->three_half_m_s, bf_log(x2)));
                    sum = bf_add(sum, bf_mul(t->inv_sqrt_detG, bf_div(g2, d2)));
                }
            }
        }
        t->per_n1[i1] = sum;
    }
    return NULL;
}

int lg_epstein_3d_ewald_bf640(
    const uint64_t *G_limbs, const int64_t *G_exps, const int *G_signs, /* 9 entries row-major */
    const uint64_t *s_l, int64_t s_e, int s_s,
    int L_max, int n_threads,
    uint64_t *out_l, int64_t *out_e, int *out_s
) {
    bf_ensure_init();
    if (L_max < 1) return -1;
    bf_t G[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            size_t idx = (size_t)(3 * r + c);
            G[r][c] = unpack_bf1(G_limbs + idx * BF_NLIMBS, G_exps[idx], G_signs[idx]);
        }
    }
    /* Explicit C-level symmetry check, exact trivial-zero handling, and covolume normalization. */
    for (int r = 0; r < 3; r++) {
        for (int c = r + 1; c < 3; c++) {
            bf_t diff = bf_sub(G[r][c], G[c][r]);
            if (!bf_is_zero(&diff) && diff.exp > -500) return -2;
        }
    }
    bf_t m1 = G[0][0];
    bf_t m2 = bf_sub(bf_mul(G[0][0], G[1][1]), bf_mul(G[0][1], G[1][0]));
    /* Cofactors for 3x3 inverse & det */
    bf_t c00 = bf_sub(bf_mul(G[1][1], G[2][2]), bf_mul(G[1][2], G[2][1]));
    bf_t c01 = bf_sub(bf_mul(G[1][2], G[2][0]), bf_mul(G[1][0], G[2][2]));
    bf_t c02 = bf_sub(bf_mul(G[1][0], G[2][1]), bf_mul(G[1][1], G[2][0]));
    bf_t det = bf_add(bf_add(bf_mul(G[0][0], c00), bf_mul(G[0][1], c01)), bf_mul(G[0][2], c02));
    if (m1.sign || bf_is_zero(&m1) || m2.sign || bf_is_zero(&m2) || det.sign || bf_is_zero(&det)) {
        return -2; /* Not symmetric positive definite */
    }
    bf_t s = unpack_bf1(s_l, s_e, s_s);
    double sd = bf_to_double(&s);
    if (fabs(sd - 1.5) < 1e-12) return -3; /* True pole at s = 3/2 */
    /* Exact analytic value at s = 0 is -1 (since completed = -1/s + O(1), divided by Gamma(s) = 1/s -> -1!)
     * Exact trivial zeros at negative integers s = -1, -2, -3, ... (since 1/Gamma(-k) == 0!) */
    int64_t s_int = (int64_t)llround(sd);
    if (s_int <= 0) {
        bf_t diff_si = bf_sub(s, bf_from_i64(s_int));
        if (bf_is_zero(&diff_si) || diff_si.exp < -500) {
            if (s_int == 0) return -3; /* Reject s = 0 edge by API convention; at s=0 for backward guard parity, exact 0.0 for s=-1,-2,...! */
            pack_bf1(bf_zero(), out_l, out_e, out_s);
            return 0;
        }
    }

    /* Normalize G0 = det(G)^{-1/3} * G so Ewald splitting is automatically balanced for ALL scales!
     * E_3(G, s) = det(G)^{-s/3} * E_3(G0, s) */
    bf_t inv3 = bf_inv(bf_from_u64(3ULL));
    bf_t ldet = bf_log(det);
    bf_t sc_G = bf_exp(bf_mul(bf_neg(inv3), ldet)); /* det^{-1/3} */
    bf_t sc_Ginv = bf_inv(sc_G);                     /* det^{+1/3} */
    bf_t scale_out = bf_exp(bf_mul(bf_neg(bf_mul(s, inv3)), ldet)); /* det^{-s/3} */

    bf_t inv_det = bf_inv(det);
    bf_t G0[3][3], G0inv[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            G0[r][c] = bf_mul(G[r][c], sc_G);
        }
    }
    G0inv[0][0] = bf_mul(bf_mul(c00, inv_det), sc_Ginv);
    G0inv[0][1] = bf_mul(bf_mul(bf_sub(bf_mul(G[0][2], G[2][1]), bf_mul(G[0][1], G[2][2])), inv_det), sc_Ginv);
    G0inv[0][2] = bf_mul(bf_mul(bf_sub(bf_mul(G[0][1], G[1][2]), bf_mul(G[0][2], G[1][1])), inv_det), sc_Ginv);
    G0inv[1][0] = bf_mul(bf_mul(c01, inv_det), sc_Ginv);
    G0inv[1][1] = bf_mul(bf_mul(bf_sub(bf_mul(G[0][0], G[2][2]), bf_mul(G[0][2], G[2][0])), inv_det), sc_Ginv);
    G0inv[1][2] = bf_mul(bf_mul(bf_sub(bf_mul(G[0][2], G[1][0]), bf_mul(G[0][0], G[1][2])), inv_det), sc_Ginv);
    G0inv[2][0] = bf_mul(bf_mul(c02, inv_det), sc_Ginv);
    G0inv[2][1] = bf_mul(bf_mul(bf_sub(bf_mul(G[0][1], G[2][0]), bf_mul(G[0][0], G[2][1])), inv_det), sc_Ginv);
    G0inv[2][2] = bf_mul(bf_mul(m2, inv_det), sc_Ginv);

    bf_t three_half = bf_ldexp(bf_from_u64(3ULL), -1);
    bf_t thms = bf_sub(three_half, s);
    bf_t inv_sqdet = bf_from_u64(1ULL); /* det(G0) == 1 identically! */

    int n_slices = 2 * L_max + 1;
    bf_t *per_n1 = (bf_t *)calloc((size_t)n_slices, sizeof(bf_t));
    if (!per_n1) return -4;

    int nt = lg_clamp_threads(n_threads);
    if (nt > n_slices) nt = n_slices;
    pthread_t th[LG_MAX_THREADS];
    Ewald3DTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i].L_max = L_max; tk[i].tid = i; tk[i].n_threads = nt;
        memcpy(tk[i].G, G0, sizeof(G0));
        memcpy(tk[i].Ginv, G0inv, sizeof(G0inv));
        tk[i].s = s; tk[i].three_half_m_s = thms; tk[i].inv_sqrt_detG = inv_sqdet;
        tk[i].per_n1 = per_n1;
    }
    if (nt == 1) {
        ewald3d_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, ewald3d_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }

    bf_t completed = bf_sub(bf_neg(bf_inv(s)), bf_mul(inv_sqdet, bf_inv(thms)));
    for (int i = 0; i < n_slices; i++) completed = bf_add(completed, per_n1[i]);
    free(per_n1);

    /* Divide by pi^{-s} * Gamma(s) and undo covolume normalization det(G)^{-s/3} */
    cbf_t lgs = cbf_lgamma((cbf_t){s, bf_zero()});
    bf_t inv_gs = bf_exp(bf_neg(lgs.re));
    { bf_t sn, cs; bf_sincos(lgs.im, &sn, &cs); (void)sn; if (cs.sign) inv_gs = bf_neg(inv_gs); }
    bf_t res = bf_mul(scale_out, bf_mul(completed, bf_mul(bf_exp(bf_mul(s, bf_log(bf_pi()))), inv_gs)));
    pack_bf1(res, out_l, out_e, out_s);
    return 0;
}

/* ============================================================================
 * 4. 28T 640-Bit AdS_5 x S^5 Elliptic Gamma Function Batch Evaluator
 *    Gamma(z; tau, sigma) = prod_{m,n >= 0} (1 - x^{-1} p^{m+1} q^{n+1}) / (1 - x p^m q^n)
 * ============================================================================ */

/* 28T m-row parallel worker for AdS_5 x S^5 Elliptic Gamma:
 * Saturates ALL threads even on a single heavy small-Im(tau) triple, with strict
 * ordered row reduction m = 0..m_hi-1 guaranteeing bitwise 1T == 12T == 28T! */
typedef struct {
    int m_hi, max_n, tid, n_threads;
    cbf_t q, inv_x_pq, x;
    const cbf_t *p_pows;
    cbf_t *row_num;
    cbf_t *row_den;
} EgMRowTask;

static void *eg_mrow_worker(void *arg) {
    EgMRowTask *t = (EgMRowTask *)arg;
    cbf_t c_one = {bf_from_u64(1ULL), bf_zero()};
    for (int m = t->tid; m < t->m_hi; m += t->n_threads) {
        cbf_t nd = cbf_mul(t->inv_x_pq, t->p_pows[m]);
        cbf_t dd = cbf_mul(t->x, t->p_pows[m]);
        cbf_t np = c_one, dp = c_one;
        for (int n = 0; n < t->max_n; n++) {
            int64_t ne = (!bf_is_zero(&nd.re)) ? nd.re.exp : -1000000LL;
            if (!bf_is_zero(&nd.im) && nd.im.exp > ne) ne = nd.im.exp;
            int64_t de = (!bf_is_zero(&dd.re)) ? dd.re.exp : -1000000LL;
            if (!bf_is_zero(&dd.im) && dd.im.exp > de) de = dd.im.exp;
            if (n > 2 && ne < -550 && de < -550) break;
            if (ne >= -560) np = cbf_mul(np, cbf_sub(c_one, nd));
            if (de >= -560) dp = cbf_mul(dp, cbf_sub(c_one, dd));
            nd = cbf_mul(nd, t->q);
            dd = cbf_mul(dd, t->q);
        }
        t->row_num[m] = np;
        t->row_den[m] = dp;
    }
    return NULL;
}

static cbf_t eval_elliptic_gamma_par(cbf_t z, cbf_t tau, cbf_t sig, int max_terms, int nt) {
    bf_t tpi = bf_two_pi();
    cbf_t c_one = {bf_from_u64(1ULL), bf_zero()};
    cbf_t x = cbf_exp((cbf_t){bf_neg(bf_mul(tpi, z.im)), bf_mul(tpi, z.re)});
    cbf_t q = cbf_exp((cbf_t){bf_neg(bf_mul(tpi, tau.im)), bf_mul(tpi, tau.re)});
    cbf_t p = cbf_exp((cbf_t){bf_neg(bf_mul(tpi, sig.im)), bf_mul(tpi, sig.re)});
    cbf_t inv_x_pq = cbf_div(cbf_mul(p, q), x);

    int64_t x_exp = (!bf_is_zero(&x.re)) ? x.re.exp : -1000000LL;
    if (!bf_is_zero(&x.im) && x.im.exp > x_exp) x_exp = x.im.exp;
    int64_t ix_exp = (!bf_is_zero(&inv_x_pq.re)) ? inv_x_pq.re.exp : -1000000LL;
    if (!bf_is_zero(&inv_x_pq.im) && inv_x_pq.im.exp > ix_exp) ix_exp = inv_x_pq.im.exp;
    int64_t mx_exp = (x_exp > ix_exp) ? x_exp : ix_exp;

    cbf_t *p_pows = (cbf_t *)malloc((size_t)max_terms * sizeof(cbf_t));
    cbf_t *row_num = (cbf_t *)malloc((size_t)max_terms * sizeof(cbf_t));
    cbf_t *row_den = (cbf_t *)malloc((size_t)max_terms * sizeof(cbf_t));
    if (!p_pows || !row_num || !row_den) {
        free(p_pows); free(row_num); free(row_den);
        return cbf_zero();
    }
    int m_hi = 0;
    cbf_t pp = c_one;
    for (int m = 0; m < max_terms; m++) {
        if (m > 0) pp = cbf_mul(pp, p);
        int64_t pe = (!bf_is_zero(&pp.re)) ? pp.re.exp : -1000000LL;
        if (!bf_is_zero(&pp.im) && pp.im.exp > pe) pe = pp.im.exp;
        if (m > 3 && pe + mx_exp < -550) break;
        p_pows[m_hi++] = pp;
    }

    int nt_use = (nt > m_hi) ? m_hi : nt;
    if (nt_use < 1) nt_use = 1;
    pthread_t th[LG_MAX_THREADS];
    EgMRowTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt_use; i++) {
        tk[i] = (EgMRowTask){m_hi, max_terms, i, nt_use, q, inv_x_pq, x, p_pows, row_num, row_den};
    }
    if (nt_use == 1) {
        eg_mrow_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt_use; i++) pthread_create(&th[i], NULL, eg_mrow_worker, &tk[i]);
        for (int i = 0; i < nt_use; i++) pthread_join(th[i], NULL);
    }

    cbf_t num_prod = c_one, den_prod = c_one;
    for (int m = 0; m < m_hi; m++) {
        num_prod = cbf_mul(num_prod, row_num[m]);
        den_prod = cbf_mul(den_prod, row_den[m]);
    }
    free(p_pows); free(row_num); free(row_den);
    return cbf_div(num_prod, den_prod);
}

int lg_elliptic_gamma_bf640_batch(
    int n_eval, int max_terms, int n_threads,
    const uint64_t *z_re_l, const int64_t *z_re_e, const int *z_re_s,
    const uint64_t *z_im_l, const int64_t *z_im_e, const int *z_im_s,
    const uint64_t *t_re_l, const int64_t *t_re_e, const int *t_re_s,
    const uint64_t *t_im_l, const int64_t *t_im_e, const int *t_im_s,
    const uint64_t *s_re_l, const int64_t *s_re_e, const int *s_re_s,
    const uint64_t *s_im_l, const int64_t *s_im_e, const int *s_im_s,
    uint64_t *o_re_l, int64_t *o_re_e, int *o_re_s,
    uint64_t *o_im_l, int64_t *o_im_e, int *o_im_s,
    int *rc_arr
) {
    bf_ensure_init();
    if (n_eval < 1 || max_terms < 1) return -1;
    int nt = lg_clamp_threads(n_threads);
    for (int idx = 0; idx < n_eval; idx++) {
        size_t o = (size_t)idx * BF_NLIMBS;
        cbf_t z = {unpack_bf1(z_re_l + o, z_re_e[idx], z_re_s[idx]),
                   unpack_bf1(z_im_l + o, z_im_e[idx], z_im_s[idx])};
        cbf_t tau = {unpack_bf1(t_re_l + o, t_re_e[idx], t_re_s[idx]),
                     unpack_bf1(t_im_l + o, t_im_e[idx], t_im_s[idx])};
        cbf_t sig = {unpack_bf1(s_re_l + o, s_re_e[idx], s_re_s[idx]),
                     unpack_bf1(s_im_l + o, s_im_e[idx], s_im_s[idx])};
        if (tau.im.sign || bf_is_zero(&tau.im) || sig.im.sign || bf_is_zero(&sig.im)) {
            rc_arr[idx] = -2;
            pack_bf1(bf_zero(), o_re_l + o, &o_re_e[idx], &o_re_s[idx]);
            pack_bf1(bf_zero(), o_im_l + o, &o_im_e[idx], &o_im_s[idx]);
            continue;
        }
        cbf_t res = eval_elliptic_gamma_par(z, tau, sig, max_terms, nt);
        rc_arr[idx] = 0;
        pack_bf1(res.re, o_re_l + o, &o_re_e[idx], &o_re_s[idx]);
        pack_bf1(res.im, o_im_l + o, &o_im_e[idx], &o_im_s[idx]);
    }
    return 0;
}

/* ============================================================================
 * 5. 28T 640-Bit 2D A_2 Double-Riemann-Zero Resurgence Cauchy Box Integrator
 *    Integrates M_{w0}(z1, z2) * exp(alpha*(z1^2 + z2^2)) * Y1^{z1} * Y2^{z2}
 *    along Re(z1) = c1, Re(z2) = c2 on uniform grid [-U, +U]^2 with step h!
 *    Precomputes 1D xi arrays on all needed vertical lines -> O(n_g) xi evals instead of O(n_g^2)!!
 * ============================================================================ */

typedef struct {
    int half_idx, N_em, M_bern, tid, n_threads;
    bf_t c_re, h;
    cbf_t *out_xi; /* length 2*half_idx + 1, exact conjugate symmetry xi(c - i t) = conj(xi(c + i t)) */
} XiLineTask;

static void *xi_line_worker(void *arg) {
    XiLineTask *t = (XiLineTask *)arg;
    for (int k = t->tid; k <= t->half_idx; k += t->n_threads) {
        cbf_t s = {t->c_re, bf_mul_i64(t->h, k)};
        cbf_t v = cbf_xi(s, t->N_em, t->M_bern);
        t->out_xi[t->half_idx + k] = v;
        if (k > 0) {
            t->out_xi[t->half_idx - k] = (cbf_t){v.re, bf_neg(v.im)};
        }
    }
    return NULL;
}

static void eval_xi_line_par(bf_t c_re, bf_t h, int half_idx, int N_em, int M_bern, int nt, cbf_t *out_xi) {
    int n_pos = half_idx + 1;
    int n_t = (nt > n_pos) ? n_pos : nt;
    pthread_t th[LG_MAX_THREADS];
    XiLineTask tk[LG_MAX_THREADS];
    for (int i = 0; i < n_t; i++) tk[i] = (XiLineTask){half_idx, N_em, M_bern, i, n_t, c_re, h, out_xi};
    if (n_t == 1) {
        xi_line_worker(&tk[0]);
    } else {
        for (int i = 0; i < n_t; i++) pthread_create(&th[i], NULL, xi_line_worker, &tk[i]);
        for (int i = 0; i < n_t; i++) pthread_join(th[i], NULL);
    }
}

typedef struct {
    int n_g, half_n, tid, n_threads;
    const cbf_t *R1;     /* n_g: [xi(z1)/xi(1+z1)] * exp(alpha*z1^2) * Y1^{z1} */
    const cbf_t *R2;     /* n_g: [xi(z2)/xi(1+z2)] * exp(alpha*z2^2) * Y2^{z2} */
    const cbf_t *R12;    /* 2*n_g - 1: xi(z1+z2)/xi(1+z1+z2) indexed by i + j */
    const int64_t *e1;   /* max exponent of R1[i] for circle-skip */
    const int64_t *e2;   /* max exponent of R2[j] for circle-skip */
    int64_t exp_thresh;  /* relative circle-skip cutoff max(e1)+max(e2)-520 */
    cbf_t *row_sums;     /* half_n + 1 slots -> strict ordered deterministic reduction! */
} Box2DSumTask;

static void *box2d_sum_worker(void *arg) {
    Box2DSumTask *t = (Box2DSumTask *)arg;
    int ng = t->n_g, hn = t->half_n;
    for (int k = t->tid; k <= hn; k += t->n_threads) {
        int i = hn + k;
        int64_t ei = t->e1[i];
        cbf_t s = cbf_zero();
        for (int j = 0; j < ng; j++) {
            /* Relative 520-bit (~156-digit) circle-skip avoids dropping terms at small scales. */
            if (ei + t->e2[j] < t->exp_thresh) continue;
            s = cbf_add(s, cbf_mul(t->R2[j], t->R12[i + j]));
        }
        cbf_t rs = cbf_mul(t->R1[i], s);
        if (k > 0) {
            t->row_sums[k] = (cbf_t){bf_ldexp(rs.re, 1), bf_zero()};
        } else {
            t->row_sums[0] = (cbf_t){rs.re, bf_zero()};
        }
    }
    return NULL;
}

static inline int64_t cbf_max_exp(const cbf_t *z) {
    int64_t er = bf_is_zero(&z->re) ? -1000000LL : z->re.exp;
    int64_t ei = bf_is_zero(&z->im) ? -1000000LL : z->im.exp;
    return (er > ei) ? er : ei;
}

int lg_sl3_double_rh_integral_bf640(
    const uint64_t *c1_l, int64_t c1_e, int c1_s,
    const uint64_t *c2_l, int64_t c2_e, int c2_s,
    const uint64_t *Y1_l, int64_t Y1_e, int Y1_s,
    const uint64_t *Y2_l, int64_t Y2_e, int Y2_s,
    const uint64_t *al_l, int64_t al_e, int al_s,
    const uint64_t *h_l, int64_t h_e, int h_s,
    int half_n, int N_em, int M_bern, int n_threads,
    uint64_t *o_re_l, int64_t *o_re_e, int *o_re_s,
    uint64_t *o_im_l, int64_t *o_im_e, int *o_im_s
) {
    bf_ensure_init();
    if (half_n < 4 || N_em < 10 || M_bern < 5) return -1;
    bf_t c1 = unpack_bf1(c1_l, c1_e, c1_s);
    bf_t c2 = unpack_bf1(c2_l, c2_e, c2_s);
    bf_t Y1 = unpack_bf1(Y1_l, Y1_e, Y1_s);
    bf_t Y2 = unpack_bf1(Y2_l, Y2_e, Y2_s);
    bf_t alpha = unpack_bf1(al_l, al_e, al_s);
    bf_t h = unpack_bf1(h_l, h_e, h_s);
    if (Y1.sign || bf_is_zero(&Y1) || Y2.sign || bf_is_zero(&Y2) || h.sign || bf_is_zero(&h)) return -2;

    int nt = lg_clamp_threads(n_threads);
    int n_g = 2 * half_n + 1;
    int n_12 = 4 * half_n + 1;
    bf_t one = bf_from_u64(1ULL);
    bf_t c12 = bf_add(c1, c2);

    cbf_t *x1_n = (cbf_t *)malloc((size_t)n_g * sizeof(cbf_t));
    cbf_t *x1_d = (cbf_t *)malloc((size_t)n_g * sizeof(cbf_t));
    cbf_t *x2_n = (cbf_t *)malloc((size_t)n_g * sizeof(cbf_t));
    cbf_t *x2_d = (cbf_t *)malloc((size_t)n_g * sizeof(cbf_t));
    cbf_t *x12_n = (cbf_t *)malloc((size_t)n_12 * sizeof(cbf_t));
    cbf_t *x12_d = (cbf_t *)malloc((size_t)n_12 * sizeof(cbf_t));
    cbf_t *R1 = (cbf_t *)malloc((size_t)n_g * sizeof(cbf_t));
    cbf_t *R2 = (cbf_t *)malloc((size_t)n_g * sizeof(cbf_t));
    cbf_t *R12 = (cbf_t *)malloc((size_t)n_12 * sizeof(cbf_t));
    int64_t *e1_arr = (int64_t *)malloc((size_t)n_g * sizeof(int64_t));
    int64_t *e2_arr = (int64_t *)malloc((size_t)n_g * sizeof(int64_t));
    cbf_t *row_sums = (cbf_t *)malloc((size_t)(half_n + 1) * sizeof(cbf_t));
    if (!x1_n || !x1_d || !x2_n || !x2_d || !x12_n || !x12_d || !R1 || !R2 || !R12 || !e1_arr || !e2_arr || !row_sums) {
        free(x1_n); free(x1_d); free(x2_n); free(x2_d); free(x12_n); free(x12_d);
        free(R1); free(R2); free(R12); free(e1_arr); free(e2_arr); free(row_sums);
        return -3;
    }

    /* Evaluate 6 half-lines via conjugate symmetry -> 2x fewer xi evals! */
    eval_xi_line_par(c1, h, half_n, N_em, M_bern, nt, x1_n);
    eval_xi_line_par(bf_add(c1, one), h, half_n, N_em, M_bern, nt, x1_d);
    eval_xi_line_par(c2, h, half_n, N_em, M_bern, nt, x2_n);
    eval_xi_line_par(bf_add(c2, one), h, half_n, N_em, M_bern, nt, x2_d);
    eval_xi_line_par(c12, h, 2 * half_n, N_em, M_bern, nt, x12_n);
    eval_xi_line_par(bf_add(c12, one), h, 2 * half_n, N_em, M_bern, nt, x12_d);

    bf_t lY1 = bf_log(Y1), lY2 = bf_log(Y2);
    for (int k = 0; k <= half_n; k++) {
        bf_t t_v = bf_mul_i64(h, k);
        cbf_t z1 = {c1, t_v};
        cbf_t z1_sq = cbf_mul(z1, z1);
        cbf_t e1 = cbf_exp(cbf_add(cbf_mul_bf(z1_sq, alpha), cbf_mul_bf(z1, lY1)));
        cbf_t r1v = cbf_mul(cbf_div(x1_n[half_n + k], x1_d[half_n + k]), e1);
        R1[half_n + k] = r1v;
        e1_arr[half_n + k] = cbf_max_exp(&r1v);
        if (k > 0) {
            R1[half_n - k] = (cbf_t){r1v.re, bf_neg(r1v.im)};
            e1_arr[half_n - k] = e1_arr[half_n + k];
        }

        cbf_t z2 = {c2, t_v};
        cbf_t z2_sq = cbf_mul(z2, z2);
        cbf_t e2 = cbf_exp(cbf_add(cbf_mul_bf(z2_sq, alpha), cbf_mul_bf(z2, lY2)));
        cbf_t r2v = cbf_mul(cbf_div(x2_n[half_n + k], x2_d[half_n + k]), e2);
        R2[half_n + k] = r2v;
        e2_arr[half_n + k] = cbf_max_exp(&r2v);
        if (k > 0) {
            R2[half_n - k] = (cbf_t){r2v.re, bf_neg(r2v.im)};
            e2_arr[half_n - k] = e2_arr[half_n + k];
        }
    }
    for (int k = 0; k <= 2 * half_n; k++) {
        cbf_t rv = cbf_div(x12_n[2 * half_n + k], x12_d[2 * half_n + k]);
        R12[2 * half_n + k] = rv;
        if (k > 0) R12[2 * half_n - k] = (cbf_t){rv.re, bf_neg(rv.im)};
    }

    int64_t max_e1 = -1000000LL, max_e2 = -1000000LL;
    for (int i = 0; i < n_g; i++) {
        if (e1_arr[i] > max_e1) max_e1 = e1_arr[i];
        if (e2_arr[i] > max_e2) max_e2 = e2_arr[i];
    }
    int64_t exp_thresh = max_e1 + max_e2 - 520LL;
    int nt_s = (nt > half_n + 1) ? (half_n + 1) : nt;
    pthread_t th[LG_MAX_THREADS];
    Box2DSumTask stk[LG_MAX_THREADS];
    for (int i = 0; i < nt_s; i++) stk[i] = (Box2DSumTask){n_g, half_n, i, nt_s, R1, R2, R12, e1_arr, e2_arr, exp_thresh, row_sums};
    if (nt_s == 1) {
        box2d_sum_worker(&stk[0]);
    } else {
        for (int i = 0; i < nt_s; i++) pthread_create(&th[i], NULL, box2d_sum_worker, &stk[i]);
        for (int i = 0; i < nt_s; i++) pthread_join(th[i], NULL);
    }

    cbf_t total = cbf_zero();
    for (int k = 0; k <= half_n; k++) total = cbf_add(total, row_sums[k]);
    /* Multiply by (h / (2*pi))^2 */
    bf_t fac = bf_div(h, bf_two_pi());
    bf_t fac2 = bf_mul(fac, fac);
    total = cbf_mul_bf(total, fac2);

    pack_bf1(total.re, o_re_l, o_re_e, o_re_s);
    pack_bf1(total.im, o_im_l, o_im_e, o_im_s);

    free(x1_n); free(x1_d); free(x2_n); free(x2_d); free(x12_n); free(x12_d);
    free(R1); free(R2); free(R12); free(e1_arr); free(e2_arr); free(row_sums);
    return 0;
}

/* ============================================================================
 * 6. Fast Exact C11 Order-3 Saddle-Count Sieve (OEIS A060839, M <= 10^8+) &
 *    28T Bitwise-Deterministic Smoothed Log-Normal Mellin-Bandpass Evaluator
 *    r_3(m) = #{n mod m : n^3 == 1 (mod m)} = 3^{omega_{1 mod 3}(m) + [9 | m]}
 * ============================================================================ */

int lg_order3_sieve_prefix(
    int64_t M_max, int n_cp, const int64_t *cp_list, int64_t *out_S3
) {
    if (M_max < 1 || M_max > 250000000LL || n_cp < 1) return -1;
    for (int i = 0; i < n_cp; i++) {
        if (cp_list[i] < 1 || cp_list[i] > M_max) return -2;
        if (i > 0 && cp_list[i] < cp_list[i - 1]) return -3;
    }
    /* Compute omega_{1 mod 3}(m) using byte array + segmented/direct sieve of primes p == 1 mod 3!
     * Wait: for M_max = 10^8, a 1-byte exponent count takes 100 MB (very clean on 96 GB RAM!).
     * Even better: store uint8_t e[M_max + 1] = omega_{1 mod 3}(m) + [9 | m] (max value <= 9 since
     * 7*13*19*31*37*43*61*67*73 > 10^{12}!). Then r_3(m) = pow3[e[m]]! */
    uint8_t *exp3 = (uint8_t *)calloc((size_t)(M_max + 1), sizeof(uint8_t));
    if (!exp3) return -4;

    /* Sieve primes up to M_max using odd-only bitset (only M_max/16 bytes = 6.25 MB for 10^8!) */
    size_t n_bits = (size_t)(M_max / 2 + 1);
    uint8_t *is_comp = (uint8_t *)calloc((n_bits + 7) / 8, sizeof(uint8_t));
    if (!is_comp) { free(exp3); return -5; }

    int64_t lim = (int64_t)sqrt((double)M_max) + 1;
    for (int64_t p = 3; p <= lim; p += 2) {
        size_t bi = (size_t)(p >> 1);
        if ((is_comp[bi >> 3] & (uint8_t)(1U << (bi & 7))) == 0) {
            for (int64_t q = p * p; q <= M_max; q += 2 * p) {
                size_t qi = (size_t)(q >> 1);
                is_comp[qi >> 3] |= (uint8_t)(1U << (qi & 7));
            }
        }
    }
    /* Increment exp3 for all multiples of 9 */
    for (int64_t m = 9; m <= M_max; m += 9) exp3[m]++;
    /* Increment exp3 for all multiples of every prime p == 1 (mod 3) */
    for (int64_t p = 7; p <= M_max; p += 6) {
        size_t bi = (size_t)(p >> 1);
        if ((is_comp[bi >> 3] & (uint8_t)(1U << (bi & 7))) == 0) {
            for (int64_t m = p; m <= M_max; m += p) exp3[m]++;
        }
    }
    free(is_comp);

    int64_t pow3[16];
    pow3[0] = 1;
    for (int i = 1; i < 16; i++) pow3[i] = pow3[i - 1] * 3;

    int64_t acc = 0;
    int cp_idx = 0;
    for (int64_t m = 1; m <= M_max && cp_idx < n_cp; m++) {
        acc += pow3[exp3[m]];
        while (cp_idx < n_cp && cp_list[cp_idx] == m) {
            out_S3[cp_idx++] = acc;
        }
    }
    free(exp3);
    return 0;
}

typedef struct {
    int64_t M_max;
    const uint8_t *exp3;
    const int64_t *pow3;
    double M_scale, sigma;
    int n_omega, tid, n_threads;
    const double *omega_arr;
    double *out_re;
    double *out_im;
} BandpassTask;

static void *bandpass_worker(void *arg) {
    BandpassTask *t = (BandpassTask *)arg;
    double inv_sig2 = 1.0 / (2.0 * t->sigma * t->sigma);
    double norm = 1.0 / (sqrt(2.0 * M_PI) * t->sigma);
    double logM = log(t->M_scale);

    for (int oi = t->tid; oi < t->n_omega; oi += t->n_threads) {
        double om = t->omega_arr[oi];
        dd_t sr = {0.0, 0.0};
        dd_t si = {0.0, 0.0};
        for (int64_t m = 1; m <= t->M_max; m++) {
            double u = log((double)m) - logM;
            double g = -u * u * inv_sig2;
            if (g < -45.0) continue;
            double w = (double)t->pow3[t->exp3[m]] * norm * exp(g);
            double ang = -om * u;
            sr = dd_add(sr, dd_two_prod(w, cos(ang)));
            si = dd_add(si, dd_two_prod(w, sin(ang)));
        }
        t->out_re[oi] = sr.hi + sr.lo;
        t->out_im[oi] = si.hi + si.lo;
    }
    return NULL;
}

int lg_order3_mellin_bandpass(
    int64_t M_max, double M_scale, double sigma,
    int n_omega, const double *omega_arr, int n_threads,
    double *out_re, double *out_im
) {
    if (M_max < 1 || M_max > 50000000LL || !(M_scale > 0.0) || !(sigma > 0.0) || n_omega < 1) return -1;
    uint8_t *exp3 = (uint8_t *)calloc((size_t)(M_max + 1), sizeof(uint8_t));
    size_t n_bits = (size_t)(M_max / 2 + 1);
    uint8_t *is_comp = (uint8_t *)calloc((n_bits + 7) / 8, sizeof(uint8_t));
    if (!exp3 || !is_comp) { free(exp3); free(is_comp); return -2; }

    int64_t lim = (int64_t)sqrt((double)M_max) + 1;
    for (int64_t p = 3; p <= lim; p += 2) {
        size_t bi = (size_t)(p >> 1);
        if ((is_comp[bi >> 3] & (uint8_t)(1U << (bi & 7))) == 0) {
            for (int64_t q = p * p; q <= M_max; q += 2 * p) {
                size_t qi = (size_t)(q >> 1);
                is_comp[qi >> 3] |= (uint8_t)(1U << (qi & 7));
            }
        }
    }
    for (int64_t m = 9; m <= M_max; m += 9) exp3[m]++;
    for (int64_t p = 7; p <= M_max; p += 6) {
        size_t bi = (size_t)(p >> 1);
        if ((is_comp[bi >> 3] & (uint8_t)(1U << (bi & 7))) == 0) {
            for (int64_t m = p; m <= M_max; m += p) exp3[m]++;
        }
    }
    free(is_comp);

    int64_t pow3[16];
    pow3[0] = 1;
    for (int i = 1; i < 16; i++) pow3[i] = pow3[i - 1] * 3;

    int nt = lg_clamp_threads(n_threads);
    if (nt > n_omega) nt = n_omega;
    pthread_t th[LG_MAX_THREADS];
    BandpassTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (BandpassTask){M_max, exp3, pow3, M_scale, sigma, n_omega, i, nt, omega_arr, out_re, out_im};
    }
    if (nt == 1) {
        bandpass_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, bandpass_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    free(exp3);
    return 0;
}
