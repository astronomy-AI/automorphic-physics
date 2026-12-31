/*
 * lg_mock_jacobi.c — Pillar 2 C11 Core for gln_langlands_gravity_engine v1.0.1
 *
 * Exact 4D Quantum Black-Hole Mock-Modular, Jacobi, & CHL / 1/Phi_10 Engine:
 *  1. 28T C11 61-bit CRT O(m^2) Holomorphic-Quotient Recurrence for 1/Phi_10 & all 5 CHL Z_N
 *     models (N = 1, 2, 3, 5, 7) with exact zero-remainder division & p_CHL partition locks
 *  2. 28T C11 Modular Eichler-Zagier J_{2,m}^{weak} CRT linear solver (for W_m & DMZ K_m)
 *     and arbitrary-dimension Skoruppa-Zagier J_{2,m}^{cusp} nullspace + expansion (d >= 1!)
 *  3. 28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Cap Quadrature & Parseval FFT
 *     Regularized Petersson Projector supporting arbitrary multi-dimensional / irrational
 *     Hecke eigenforms (e.g. m = 37, 43, 53, 61, 67 Q(sqrt(5))!) with exact all-k theta factors
 *
 * Strictly IEEE-754 / C11, 0 UB, bitwise deterministic 1T == 12T == 28T.
 */
#include "lg_common.h"
#include "lg_bf640.h"

/* ============================================================================
 * 1. Fast Dense Modular Jacobi Polynomial Arithmetic (mod p < 2^61)
 *    A Jacobi series F(q, y) up to q^{n_max} and |r| <= R_max is stored in
 *    a dense 2D array data[n * stride + (r + R_max)] with active [rlo[n], rhi[n]].
 * ============================================================================ */

typedef struct {
    int n_max;
    int R_max;
    int stride; /* 2*R_max + 1 */
    uint64_t *data;
    int *rlo;
    int *rhi;
} jac_mod_t;

static int jac_init(jac_mod_t *J, int n_max, int R_max) {
    J->n_max = n_max;
    J->R_max = R_max;
    J->stride = 2 * R_max + 1;
    J->data = (uint64_t *)calloc((size_t)(n_max + 1) * (size_t)J->stride, sizeof(uint64_t));
    J->rlo = (int *)malloc((size_t)(n_max + 1) * sizeof(int));
    J->rhi = (int *)malloc((size_t)(n_max + 1) * sizeof(int));
    if (!J->data || !J->rlo || !J->rhi) {
        free(J->data); free(J->rlo); free(J->rhi);
        J->data = NULL; J->rlo = NULL; J->rhi = NULL;
        return -1;
    }
    for (int n = 0; n <= n_max; n++) {
        J->rlo[n] = 1;
        J->rhi[n] = 0;
    }
    return 0;
}

static void jac_free(jac_mod_t *J) {
    free(J->data); free(J->rlo); free(J->rhi);
    J->data = NULL; J->rlo = NULL; J->rhi = NULL;
}

static inline void jac_set(jac_mod_t *J, int n, int r, uint64_t val) {
    if (n < 0 || n > J->n_max || r < -J->R_max || r > J->R_max) return;
    J->data[(size_t)n * (size_t)J->stride + (size_t)(r + J->R_max)] = val;
    if (val != 0ULL) {
        if (J->rlo[n] > J->rhi[n]) {
            J->rlo[n] = r; J->rhi[n] = r;
        } else {
            if (r < J->rlo[n]) J->rlo[n] = r;
            if (r > J->rhi[n]) J->rhi[n] = r;
        }
    }
}

static inline uint64_t jac_get(const jac_mod_t *J, int n, int r) {
    if (n < 0 || n > J->n_max || r < -J->R_max || r > J->R_max) return 0ULL;
    return J->data[(size_t)n * (size_t)J->stride + (size_t)(r + J->R_max)];
}

static void jac_tighten(jac_mod_t *J) {
    for (int n = 0; n <= J->n_max; n++) {
        int lo = J->rlo[n], hi = J->rhi[n];
        if (lo > hi) continue;
        uint64_t *row = J->data + (size_t)n * (size_t)J->stride;
        while (lo <= hi && row[lo + J->R_max] == 0ULL) lo++;
        while (hi >= lo && row[hi + J->R_max] == 0ULL) hi--;
        if (lo > hi) { J->rlo[n] = 1; J->rhi[n] = 0; }
        else { J->rlo[n] = lo; J->rhi[n] = hi; }
    }
}

static void mul_q_mod_u64(const uint64_t *a, const uint64_t *b, uint64_t *out, int n_max, uint64_t mod) {
    for (int i = 0; i <= n_max; i++) out[i] = 0ULL;
    for (int i = 0; i <= n_max; i++) {
        uint64_t ai = a[i];
        if (ai == 0ULL) continue;
        for (int j = 0; j <= n_max - i; j++) {
            uint64_t bj = b[j];
            if (bj == 0ULL) continue;
            __uint128_t prod = (__uint128_t)ai * (__uint128_t)bj;
            out[i + j] = (uint64_t)(((__uint128_t)out[i + j] + prod) % mod);
        }
    }
}

static void jac_mul_mod(const jac_mod_t *A, const jac_mod_t *B, jac_mod_t *C, uint64_t mod) {
    int nm = C->n_max;
    memset(C->data, 0, (size_t)(nm + 1) * (size_t)C->stride * sizeof(uint64_t));
    for (int n = 0; n <= nm; n++) { C->rlo[n] = 1; C->rhi[n] = 0; }
    for (int i = 0; i <= nm; i++) {
        if (A->rlo[i] > A->rhi[i]) continue;
        const uint64_t *ra = A->data + (size_t)i * (size_t)A->stride;
        for (int j = 0; j <= nm - i; j++) {
            if (B->rlo[j] > B->rhi[j]) continue;
            const uint64_t *rb = B->data + (size_t)j * (size_t)B->stride;
            uint64_t *rc = C->data + (size_t)(i + j) * (size_t)C->stride;
            int nlo = A->rlo[i] + B->rlo[j];
            int nhi = A->rhi[i] + B->rhi[j];
            if (nlo < -C->R_max) nlo = -C->R_max;
            if (nhi > C->R_max) nhi = C->R_max;
            if (C->rlo[i + j] > C->rhi[i + j]) {
                C->rlo[i + j] = nlo; C->rhi[i + j] = nhi;
            } else {
                if (nlo < C->rlo[i + j]) C->rlo[i + j] = nlo;
                if (nhi > C->rhi[i + j]) C->rhi[i + j] = nhi;
            }
            for (int r1 = A->rlo[i]; r1 <= A->rhi[i]; r1++) {
                uint64_t v1 = ra[r1 + A->R_max];
                if (v1 == 0ULL) continue;
                for (int r2 = B->rlo[j]; r2 <= B->rhi[j]; r2++) {
                    int r = r1 + r2;
                    if (r < -C->R_max || r > C->R_max) continue;
                    uint64_t v2 = rb[r2 + B->R_max];
                    if (v2 == 0ULL) continue;
                    rc[r + C->R_max] = (uint64_t)(((__uint128_t)rc[r + C->R_max] + (__uint128_t)v1 * (__uint128_t)v2) % mod);
                }
            }
        }
    }
    jac_tighten(C);
}

static void jac_mul_scalar_q_mod(const uint64_t *f, const jac_mod_t *B, jac_mod_t *C, uint64_t mod) {
    int nm = C->n_max;
    memset(C->data, 0, (size_t)(nm + 1) * (size_t)C->stride * sizeof(uint64_t));
    for (int n = 0; n <= nm; n++) { C->rlo[n] = 1; C->rhi[n] = 0; }
    for (int i = 0; i <= nm; i++) {
        uint64_t fi = f[i];
        if (fi == 0ULL) continue;
        for (int j = 0; j <= nm - i; j++) {
            if (B->rlo[j] > B->rhi[j]) continue;
            const uint64_t *rb = B->data + (size_t)j * (size_t)B->stride;
            uint64_t *rc = C->data + (size_t)(i + j) * (size_t)C->stride;
            int nlo = B->rlo[j], nhi = B->rhi[j];
            if (C->rlo[i + j] > C->rhi[i + j]) { C->rlo[i + j] = nlo; C->rhi[i + j] = nhi; }
            else {
                if (nlo < C->rlo[i + j]) C->rlo[i + j] = nlo;
                if (nhi > C->rhi[i + j]) C->rhi[i + j] = nhi;
            }
            for (int r = nlo; r <= nhi; r++) {
                uint64_t v = rb[r + B->R_max];
                if (v == 0ULL) continue;
                rc[r + C->R_max] = (uint64_t)(((__uint128_t)rc[r + C->R_max] + (__uint128_t)fi * (__uint128_t)v) % mod);
            }
        }
    }
    jac_tighten(C);
}

/* ============================================================================
 * 2. 28T C11 5-CHL Z_N & 1/Phi_10 O(m^2) Holomorphic-Quotient Recurrence (mod p)
 * ============================================================================ */

static int legendre_m7_c(int a) {
    int r = a % 7;
    if (r < 0) r += 7;
    if (r == 0) return 0;
    return (r == 1 || r == 2 || r == 4) ? 1 : -1;
}

static int chl_recurrence_one_prime(
    int N_chl, int m_max, int q_max, uint64_t mod,
    int n_targets, const int *m_targets,
    int compute_delta_psiF,
    int *out_lock_ok,
    /* If compute_delta_psiF == 0: out_psi_mod stores Psi[m+1] for each target m in dense (q_max x stride_out)
     * If compute_delta_psiF == 1: out_tc_mod stores Delta*psi_m^F(r_can, n) for each target m in (m_target+1) x q_max! */
    int stride_out, int R_out,
    uint64_t *out_buf,
    uint64_t *out_pchl_m1 /* length m_max + 2: p_CHL^{(N)}(0..m_max+1) mod p */
) {
    int k_wt = 24 / (N_chl + 1) - 2;
    int d_max = 4 * q_max * (m_max + 2);
    int n_phi1 = d_max / 4 + 2;

    uint64_t *sig1 = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    uint64_t *P = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    uint64_t *p_chl = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    uint64_t *ClogP = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    uint64_t *ClogC = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    uint64_t *c1 = (uint64_t *)calloc((size_t)(4 * n_phi1 + 4), sizeof(uint64_t));
    if (!sig1 || !P || !p_chl || !ClogP || !ClogC || !c1) {
        free(sig1); free(P); free(p_chl); free(ClogP); free(ClogC); free(c1);
        return -1;
    }

    for (int d = 1; d <= n_phi1; d++) {
        for (int mm = d; mm <= n_phi1; mm += d) {
            sig1[mm] = (sig1[mm] + (uint64_t)d) % mod;
        }
    }
    int aP = (N_chl == 1) ? 18 : (k_wt - 4);
    int bP = (N_chl == 1) ? 0 : (k_wt + 2);
    int aC = (N_chl == 1) ? -24 : -(k_wt + 2);
    int bC = (N_chl == 1) ? 0 : -(k_wt + 2);

    for (int n = 1; n <= n_phi1; n++) {
        int64_t vp = (int64_t)aP * (int64_t)sig1[n];
        int64_t vc = (int64_t)aC * (int64_t)sig1[n];
        if (n % N_chl == 0) {
            vp += (int64_t)bP * (int64_t)N_chl * (int64_t)sig1[n / N_chl];
            vc += (int64_t)bC * (int64_t)N_chl * (int64_t)sig1[n / N_chl];
        }
        int64_t vp_m = vp % (int64_t)mod; if (vp_m < 0) vp_m += (int64_t)mod;
        int64_t vc_m = vc % (int64_t)mod; if (vc_m < 0) vc_m += (int64_t)mod;
        ClogP[n] = (uint64_t)vp_m;
        ClogC[n] = (uint64_t)vc_m;
    }
    P[0] = 1ULL; p_chl[0] = 1ULL;
    for (int n = 1; n <= n_phi1; n++) {
        uint64_t sp = 0ULL, sc = 0ULL;
        for (int j = 1; j <= n; j++) {
            sp = (uint64_t)(((__uint128_t)sp + (__uint128_t)ClogP[j] * P[n - j]) % mod);
            sc = (uint64_t)(((__uint128_t)sc + (__uint128_t)ClogC[j] * p_chl[n - j]) % mod);
        }
        uint64_t invn = lg_invmod_u64((uint64_t)n, mod);
        P[n] = lg_mulmod_u64((mod - sp) % mod, invn, mod);
        p_chl[n] = lg_mulmod_u64((mod - sc) % mod, invn, mod);
    }
    if (out_pchl_m1) {
        for (int i = 0; i <= m_max + 1; i++) out_pchl_m1[i] = p_chl[i];
    }

    uint64_t *A0 = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    uint64_t *A1 = (uint64_t *)calloc((size_t)(n_phi1 + 1), sizeof(uint64_t));
    if (!A0 || !A1) {
        free(sig1); free(P); free(p_chl); free(ClogP); free(ClogC); free(c1); free(A0); free(A1);
        return -2;
    }
    for (int a = 0; a * (a + 1) <= n_phi1; a++) {
        A0[a * (a + 1)] = (A0[a * (a + 1)] + mod - 2ULL) % mod;
    }
    A1[0] = 1ULL;
    for (int a = 1; a * a <= n_phi1; a++) {
        A1[a * a] = (A1[a * a] + 2ULL) % mod;
    }
    for (int n = 1; n <= n_phi1; n++) {
        uint64_t s0 = 0ULL, s1 = 0ULL;
        for (int j = 0; j < n; j++) {
            if (A0[n - 1 - j]) s0 = (uint64_t)(((__uint128_t)s0 + (__uint128_t)P[j] * A0[n - 1 - j]) % mod);
            if (A1[n - 1 - j]) s1 = (uint64_t)(((__uint128_t)s1 + (__uint128_t)P[j] * A1[n - 1 - j]) % mod);
        }
        c1[4 * n] = s0;
        c1[4 * n - 1] = s1;
    }
    free(A0); free(A1); free(sig1); free(P); free(ClogP); free(ClogC);

    /* Max |r| across g_m (1..m_max+2) and Psi_k (0..m_max+1) at q^{q_max-1}:
     * For g_m: r^2 <= 4*q_max*m => R_g = isqrt(4*q_max*(m_max+2)) + 2.
     * For Psi_k: at q^n, |r| <= k + isqrt(4*q_max*k) + ... -> conservatively R_psi = (m_max + 2) + (int)sqrt(4.0*q_max*(m_max+2)) + 4.
     * Wait: check Psi_{m+1}(tau, z) = phi_{10,1} * psi_m has index m+1, and at q^n,
     * g_j has index j-1 and |r| <= (j-1) + isqrt(4*(j-1)*n) ? Actually phi_{k,j} has 4*j*(n+1) - r^2 > 0
     * so |r| <= isqrt(4*j*(n+1)), and dividing by (y-2+y^-1) reduces max |r| by 1!
     * In Psi_k = -sum g_{j+1} * Psi_{k-j}, max |r| <= sum r_max(g_{j+1}) <= k + isqrt(4*k*n) + 2*q_max!
     * Wait: for g_2 = phi_{10,2}/phi_{10,1} at q^0, r in {-1, 0, +1}, so (g_2)^k has |r| <= k at q^0!
     * At q^n, |r| <= k + 2*n + isqrt(4*k*n) + 4. Use R_psi = (m_max + 2) + 2*q_max + (int)sqrt(4.0*(m_max+2)*q_max) + 6! */
    int R_psi = (m_max + 2) + 2 * q_max + (int)sqrt(4.0 * (double)(m_max + 2) * (double)q_max) + 8;

    /* Precompute phi1[n] for n = 1..q_max */
    int R_phi1 = (int)sqrt(4.0 * (double)q_max) + 3;
    jac_mod_t phi1;
    if (jac_init(&phi1, q_max, R_phi1) != 0) { free(c1); free(p_chl); return -3; }
    for (int n = 1; n <= q_max; n++) {
        int rmax = (int)sqrt(4.0 * (double)n) + 1;
        for (int r = -rmax; r <= rmax; r++) {
            int D = 4 * n - r * r;
            if (D > 0 && c1[D] != 0ULL) jac_set(&phi1, n, r, c1[D]);
        }
    }

    /* Build g_forms[1..m_max+2] */
    int n_g = m_max + 3;
    jac_mod_t *g_forms = (jac_mod_t *)calloc((size_t)n_g, sizeof(jac_mod_t));
    if (!g_forms) { jac_free(&phi1); free(c1); free(p_chl); return -4; }
    int lock_ok = 1;

    uint64_t *rhs_row = (uint64_t *)malloc((size_t)(2 * R_psi + 1) * sizeof(uint64_t));
    if (!rhs_row) { free(g_forms); jac_free(&phi1); free(c1); free(p_chl); return -5; }

    for (int m = 1; m <= m_max + 2; m++) {
        int Rg = (int)sqrt(4.0 * (double)q_max * (double)m) + 3;
        if (jac_init(&g_forms[m], q_max - 1, Rg) != 0) { lock_ok = 0; break; }
        for (int n = 0; n < q_max; n++) {
            /* Compute phim[n+1] into rhs_row[r + R_psi] */
            int rmax = (int)sqrt(4.0 * (double)(n + 1) * (double)m) + 2;
            int r_lo = -rmax, r_hi = rmax;
            /* Check if subtracted terms widen range */
            for (int j = 1; j <= n; j++) {
                if (phi1.rlo[j + 1] <= phi1.rhi[j + 1] && g_forms[m].rlo[n - j] <= g_forms[m].rhi[n - j]) {
                    int lo2 = phi1.rlo[j + 1] + g_forms[m].rlo[n - j];
                    int hi2 = phi1.rhi[j + 1] + g_forms[m].rhi[n - j];
                    if (lo2 < r_lo) r_lo = lo2;
                    if (hi2 > r_hi) r_hi = hi2;
                }
            }
            for (int r = r_lo; r <= r_hi; r++) rhs_row[r + R_psi] = 0ULL;

            for (int r = -rmax; r <= rmax; r++) {
                int64_t g = lg_gcd64(lg_gcd64(n + 1, llabs((int64_t)r)), m);
                uint64_t val = 0ULL;
                for (int64_t a = 1; a <= g; a++) {
                    if (g % a != 0) continue;
                    if (N_chl > 1 && lg_gcd64(a, N_chl) != 1) continue;
                    int64_t D = 4 * ((int64_t)(n + 1) * (int64_t)m) / (a * a) - (r / a) * (r / a);
                    if (D > 0) {
                        uint64_t ak = lg_powmod_u64((uint64_t)a, (uint64_t)(k_wt - 1), mod);
                        uint64_t term = lg_mulmod_u64(ak, c1[D], mod);
                        int chi = (N_chl == 7) ? legendre_m7_c((int)a) : 1;
                        if (chi == 1) val = (val + term) % mod;
                        else if (chi == -1) val = (val + mod - term) % mod;
                    }
                }
                rhs_row[r + R_psi] = val;
            }
            /* Subtract sum_{j=1..n} phi1[j+1] * g_forms[m][n-j] */
            for (int j = 1; j <= n; j++) {
                if (phi1.rlo[j + 1] > phi1.rhi[j + 1] || g_forms[m].rlo[n - j] > g_forms[m].rhi[n - j]) continue;
                const uint64_t *p1r = phi1.data + (size_t)(j + 1) * (size_t)phi1.stride;
                const uint64_t *gmr = g_forms[m].data + (size_t)(n - j) * (size_t)g_forms[m].stride;
                for (int r1 = phi1.rlo[j + 1]; r1 <= phi1.rhi[j + 1]; r1++) {
                    uint64_t v1 = p1r[r1 + phi1.R_max];
                    if (v1 == 0ULL) continue;
                    for (int r2 = g_forms[m].rlo[n - j]; r2 <= g_forms[m].rhi[n - j]; r2++) {
                        uint64_t v2 = gmr[r2 + g_forms[m].R_max];
                        if (v2 == 0ULL) continue;
                        uint64_t prod = lg_mulmod_u64(v1, v2, mod);
                        rhs_row[r1 + r2 + R_psi] = (rhs_row[r1 + r2 + R_psi] + mod - prod) % mod;
                    }
                }
            }
            /* Exact division by (y - 2 + y^{-1}) mod p */
            while (r_lo <= r_hi && rhs_row[r_lo + R_psi] == 0ULL) r_lo++;
            while (r_hi >= r_lo && rhs_row[r_hi + R_psi] == 0ULL) r_hi--;
            if (r_lo <= r_hi) {
                for (int r = r_hi; r >= r_lo + 2; r--) {
                    uint64_t c = rhs_row[r + R_psi];
                    if (c != 0ULL) {
                        jac_set(&g_forms[m], n, r - 1, c);
                        rhs_row[r + R_psi] = 0ULL;
                        rhs_row[r - 1 + R_psi] = (rhs_row[r - 1 + R_psi] + 2ULL * c) % mod;
                        rhs_row[r - 2 + R_psi] = (rhs_row[r - 2 + R_psi] + mod - c) % mod;
                    }
                }
                if (rhs_row[r_lo + R_psi] != 0ULL || (r_lo + 1 <= r_hi && rhs_row[r_lo + 1 + R_psi] != 0ULL)) {
                    lock_ok = 0;
                }
            }
        }
        jac_tighten(&g_forms[m]);
    }

    /* Run exact O(m^2) recurrence Psi[0..m_max+1] */
    int n_psi = m_max + 2;
    jac_mod_t *Psi = (jac_mod_t *)calloc((size_t)n_psi, sizeof(jac_mod_t));
    if (!Psi) lock_ok = 0;

    if (lock_ok) {
        jac_init(&Psi[0], q_max - 1, R_psi);
        jac_set(&Psi[0], 0, 0, 1ULL);
        for (int idx = 1; idx <= m_max + 1 && lock_ok; idx++) {
            if (jac_init(&Psi[idx], q_max - 1, R_psi) != 0) { lock_ok = 0; break; }
            for (int n = 0; n < q_max; n++) {
                uint64_t *dst = Psi[idx].data + (size_t)n * (size_t)Psi[idx].stride;
                int clo = 1, chi = 0;
                for (int j = 1; j <= idx; j++) {
                    const jac_mod_t *gj = &g_forms[j + 1];
                    const jac_mod_t *Pp = &Psi[idx - j];
                    for (int a = 0; a <= n; a++) {
                        if (gj->rlo[a] > gj->rhi[a] || Pp->rlo[n - a] > Pp->rhi[n - a]) continue;
                        const uint64_t *rg = gj->data + (size_t)a * (size_t)gj->stride;
                        const uint64_t *rp = Pp->data + (size_t)(n - a) * (size_t)Pp->stride;
                        int lo2 = gj->rlo[a] + Pp->rlo[n - a];
                        int hi2 = gj->rhi[a] + Pp->rhi[n - a];
                        if (clo > chi) { clo = lo2; chi = hi2; }
                        else { if (lo2 < clo) clo = lo2; if (hi2 > chi) chi = hi2; }
                        for (int r1 = gj->rlo[a]; r1 <= gj->rhi[a]; r1++) {
                            uint64_t v1 = rg[r1 + gj->R_max];
                            if (v1 == 0ULL) continue;
                            for (int r2 = Pp->rlo[n - a]; r2 <= Pp->rhi[n - a]; r2++) {
                                uint64_t v2 = rp[r2 + Pp->R_max];
                                if (v2 == 0ULL) continue;
                                uint64_t prod = lg_mulmod_u64(v1, v2, mod);
                                int rr = r1 + r2 + R_psi;
                                dst[rr] = (dst[rr] + mod - prod) % mod;
                            }
                        }
                    }
                }
                Psi[idx].rlo[n] = clo;
                Psi[idx].rhi[n] = chi;
            }
            jac_tighten(&Psi[idx]);
            /* Zero-parameter p_CHL partition lock! */
            for (int n = 0; n < q_max; n++) {
                uint64_t s = 0ULL;
                if (Psi[idx].rlo[n] <= Psi[idx].rhi[n]) {
                    const uint64_t *row = Psi[idx].data + (size_t)n * (size_t)Psi[idx].stride;
                    for (int r = Psi[idx].rlo[n]; r <= Psi[idx].rhi[n]; r++) {
                        s = (s + row[r + R_psi]) % mod;
                    }
                }
                uint64_t exp_v = (n == 0) ? p_chl[idx] : 0ULL;
                if (s != exp_v) lock_ok = 0;
            }
        }
    }

    /* Extract requested outputs */
    if (lock_ok && !compute_delta_psiF && out_buf) {
        for (int ti = 0; ti < n_targets; ti++) {
            int m = m_targets[ti];
            const jac_mod_t *Pm = &Psi[m + 1];
            uint64_t *dst = out_buf + (size_t)ti * (size_t)q_max * (size_t)stride_out;
            for (int n = 0; n < q_max; n++) {
                if (Pm->rlo[n] > Pm->rhi[n]) continue;
                const uint64_t *row = Pm->data + (size_t)n * (size_t)Pm->stride;
                for (int r = Pm->rlo[n]; r <= Pm->rhi[n]; r++) {
                    if (r >= -R_out && r <= R_out) {
                        dst[(size_t)n * (size_t)stride_out + (size_t)(r + R_out)] = row[r + Pm->R_max];
                    }
                }
            }
        }
    } else if (lock_ok && compute_delta_psiF && out_buf) {
        /* Build invP = prod_{n=1}^{q_max-1} (1-q^n)^4 / ((1-q^n y)^2 (1-q^n y^-1)^2) mod p */
        int R_invP = 2 * q_max + 4;
        jac_mod_t invP, tmpP;
        jac_init(&invP, q_max - 1, R_invP);
        jac_init(&tmpP, q_max - 1, R_invP);
        jac_set(&invP, 0, 0, 1ULL);
        for (int n = 1; n < q_max; n++) {
            for (int rep = 0; rep < 4; rep++) {
                memcpy(tmpP.data, invP.data, (size_t)q_max * (size_t)invP.stride * sizeof(uint64_t));
                memcpy(tmpP.rlo, invP.rlo, (size_t)q_max * sizeof(int));
                memcpy(tmpP.rhi, invP.rhi, (size_t)q_max * sizeof(int));
                for (int q = 0; q + n < q_max; q++) {
                    if (invP.rlo[q] > invP.rhi[q]) continue;
                    for (int r = invP.rlo[q]; r <= invP.rhi[q]; r++) {
                        uint64_t v = jac_get(&invP, q, r);
                        if (!v) continue;
                        uint64_t cur = jac_get(&tmpP, q + n, r);
                        jac_set(&tmpP, q + n, r, (cur + mod - v) % mod);
                    }
                }
                jac_tighten(&tmpP);
                jac_mod_t sw = invP; invP = tmpP; tmpP = sw;
            }
            const int dys[4] = {1, 1, -1, -1};
            for (int d_i = 0; d_i < 4; d_i++) {
                int dy = dys[d_i];
                memcpy(tmpP.data, invP.data, (size_t)q_max * (size_t)invP.stride * sizeof(uint64_t));
                memcpy(tmpP.rlo, invP.rlo, (size_t)q_max * sizeof(int));
                memcpy(tmpP.rhi, invP.rhi, (size_t)q_max * sizeof(int));
                for (int q = 0; q < q_max; q++) {
                    if (invP.rlo[q] > invP.rhi[q]) continue;
                    for (int r = invP.rlo[q]; r <= invP.rhi[q]; r++) {
                        uint64_t v = jac_get(&invP, q, r);
                        if (!v) continue;
                        for (int k = 1; q + k * n < q_max; k++) {
                            int nr = r + k * dy;
                            if (nr >= -R_invP && nr <= R_invP) {
                                uint64_t cur = jac_get(&tmpP, q + k * n, nr);
                                jac_set(&tmpP, q + k * n, nr, (cur + v) % mod);
                            }
                        }
                    }
                }
                jac_tighten(&tmpP);
                jac_mod_t sw = invP; invP = tmpP; tmpP = sw;
            }
        }
        jac_free(&tmpP);

        /* For each target m, compute Qm = Psi[m+1] * invP, subtract p_chl[m+1] * A_{2,m}, and extract
         * canonical Delta*psi_m^F[r, n] for 0 <= r <= m, 0 <= n < q_max!
         * Note: output slice per target has fixed stride (m_max + 1) * q_max! */
        int R_Q = R_psi + R_invP;
        jac_mod_t Qm;
        jac_init(&Qm, q_max - 1, R_Q);
        for (int ti = 0; ti < n_targets; ti++) {
            int m = m_targets[ti];
            jac_mul_mod(&Psi[m + 1], &invP, &Qm, mod);
            uint64_t pm1 = p_chl[m + 1];
            uint64_t *dst = out_buf + (size_t)ti * (size_t)(m_max + 1) * (size_t)q_max;
            /* Precompute A2m(n, L) for L >= 0 */
            int L_max_all = (int)sqrt(4.0 * (double)m * (double)(q_max - 1) + (double)m * (double)m) + 6;
            uint64_t *A2m = (uint64_t *)calloc((size_t)q_max * (size_t)(L_max_all + 1), sizeof(uint64_t));
            if (!A2m) { lock_ok = 0; break; }
            for (int L = 1; L <= L_max_all; L++) A2m[L] = (uint64_t)L % mod;
            for (int s = 1; m * s * s + s < q_max; s++) {
                for (int k = 1; m * s * s + k * s < q_max; k++) {
                    int n_idx = m * s * s + k * s;
                    int L_idx = 2 * m * s + k;
                    if (L_idx <= L_max_all) {
                        A2m[(size_t)n_idx * (size_t)(L_max_all + 1) + (size_t)L_idx] =
                            (A2m[(size_t)n_idx * (size_t)(L_max_all + 1) + (size_t)L_idx] + (uint64_t)k) % mod;
                    }
                }
            }
            /* Extract canonical (r, n) for 0 <= r <= m, 0 <= n < q_max:
             * Note L = r (in [0, m]) has D = 4*m*n - r^2, r_can = r!
             * Also cross-check L = 2*m - r (if L <= L_phys) has same D at shifted n! */
            for (int n = 0; n < q_max; n++) {
                const uint64_t *rowQ = Qm.data + (size_t)n * (size_t)Qm.stride;
                int qlo = Qm.rlo[n], qhi = Qm.rhi[n];
                for (int r = 0; r <= m; r++) {
                    uint64_t acc = 0ULL;
                    if (qlo <= qhi) {
                        int lim = (r - 1 < qhi) ? (r - 1) : qhi;
                        for (int rr = qlo; rr <= lim; rr++) {
                            uint64_t c = rowQ[rr + Qm.R_max];
                            if (c == 0ULL) continue;
                            uint64_t diff = (uint64_t)(r - rr) % mod;
                            acc = (uint64_t)(((__uint128_t)acc + (__uint128_t)diff * c) % mod);
                        }
                    }
                    uint64_t a2v = A2m[(size_t)n * (size_t)(L_max_all + 1) + (size_t)r];
                    uint64_t sub = lg_mulmod_u64(pm1, a2v, mod);
                    dst[(size_t)r * (size_t)q_max + (size_t)n] = (acc + mod - sub) % mod;
                }
            }
            free(A2m);
        }
        jac_free(&Qm);
        jac_free(&invP);
    }

    *out_lock_ok = lock_ok;
    free(rhs_row);
    if (Psi) {
        for (int i = 0; i < n_psi; i++) jac_free(&Psi[i]);
        free(Psi);
    }
    for (int i = 0; i < n_g; i++) jac_free(&g_forms[i]);
    free(g_forms);
    jac_free(&phi1);
    free(c1);
    free(p_chl);
    return lock_ok ? 0 : -10;
}

typedef struct {
    int N_chl, m_max, q_max, n_primes, n_targets, compute_delta_psiF;
    int stride_out, R_out, tid, n_threads;
    const uint64_t *primes;
    const int *m_targets;
    int *out_lock_ok;
    uint64_t *out_buf;
    uint64_t *out_pchl;
} ChlTask;

static void *chl_worker(void *arg) {
    ChlTask *t = (ChlTask *)arg;
    size_t per_p_buf = t->compute_delta_psiF
        ? (size_t)t->n_targets * (size_t)(t->m_max + 1) * (size_t)t->q_max
        : (size_t)t->n_targets * (size_t)t->q_max * (size_t)t->stride_out;
    for (int pi = t->tid; pi < t->n_primes; pi += t->n_threads) {
        chl_recurrence_one_prime(
            t->N_chl, t->m_max, t->q_max, t->primes[pi],
            t->n_targets, t->m_targets, t->compute_delta_psiF,
            &t->out_lock_ok[pi],
            t->stride_out, t->R_out,
            t->out_buf ? (t->out_buf + (size_t)pi * per_p_buf) : NULL,
            t->out_pchl ? (t->out_pchl + (size_t)pi * (size_t)(t->m_max + 2)) : NULL
        );
    }
    return NULL;
}

int lg_chl_phi_inv_mod_batch(
    int N_chl, int m_max, int q_max,
    int n_primes, const uint64_t *primes,
    int n_targets, const int *m_targets,
    int compute_delta_psiF,
    int R_out, int n_threads,
    int *out_lock_ok,
    uint64_t *out_buf,
    uint64_t *out_pchl
) {
    if (!(N_chl == 1 || N_chl == 2 || N_chl == 3 || N_chl == 5 || N_chl == 7)) return -1;
    if (m_max < 0 || q_max < 1 || n_primes < 1 || n_targets < 1) return -2;
    for (int ti = 0; ti < n_targets; ti++) {
        if (m_targets[ti] < 0 || m_targets[ti] > m_max) return -3;
    }
    for (int pi = 0; pi < n_primes; pi++) {
        if (primes[pi] < 1000003ULL || !lg_is_prime_u64(primes[pi])) return -4;
    }
    int stride_out = 2 * R_out + 1;
    int nt = lg_clamp_threads(n_threads);
    if (nt > n_primes) nt = n_primes;
    pthread_t th[LG_MAX_THREADS];
    ChlTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (ChlTask){
            N_chl, m_max, q_max, n_primes, n_targets, compute_delta_psiF,
            stride_out, R_out, i, nt, primes, m_targets, out_lock_ok, out_buf, out_pchl
        };
    }
    if (nt == 1) {
        chl_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, chl_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    return 0;
}

/* ============================================================================
 * 3. 28T C11 Modular Eichler-Zagier J_{2,m}^{weak} CRT Solver &
 *    Skoruppa-Zagier J_{2,m}^{cusp} Nullspace + Deep Expansion (d >= 1)
 * ============================================================================ */

static int build_ez_generators_mod(
    int n_max, int R_max, uint64_t mod,
    uint64_t *E4, uint64_t *E6, jac_mod_t *A, jac_mod_t *B
) {
    uint64_t *sig1 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    uint64_t *sig3 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    uint64_t *sig5 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    uint64_t *E2 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    uint64_t *P6 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    if (!sig1 || !sig3 || !sig5 || !E2 || !P6) {
        free(sig1); free(sig3); free(sig5); free(E2); free(P6);
        return -1;
    }
    for (int d = 1; d <= n_max; d++) {
        uint64_t ud = (uint64_t)d % mod;
        uint64_t d2 = lg_mulmod_u64(ud, ud, mod);
        uint64_t d3 = lg_mulmod_u64(d2, ud, mod);
        uint64_t d5 = lg_mulmod_u64(d3, d2, mod);
        for (int mm = d; mm <= n_max; mm += d) {
            sig1[mm] = (sig1[mm] + ud) % mod;
            sig3[mm] = (sig3[mm] + d3) % mod;
            sig5[mm] = (sig5[mm] + d5) % mod;
        }
    }
    E2[0] = 1ULL; E4[0] = 1ULL; E6[0] = 1ULL; P6[0] = 1ULL;
    for (int n = 1; n <= n_max; n++) {
        E2[n] = (mod - lg_mulmod_u64(24ULL, sig1[n], mod)) % mod;
        E4[n] = lg_mulmod_u64(240ULL, sig3[n], mod);
        E6[n] = (mod - lg_mulmod_u64(504ULL, sig5[n], mod)) % mod;
        uint64_t s = 0ULL;
        for (int j = 1; j <= n; j++) {
            uint64_t t = lg_mulmod_u64(6ULL, sig1[j], mod);
            s = (uint64_t)(((__uint128_t)s + (__uint128_t)t * P6[n - j]) % mod);
        }
        P6[n] = lg_mulmod_u64(s, lg_invmod_u64((uint64_t)n, mod), mod);
    }

    if (jac_init(A, n_max, R_max) != 0 || jac_init(B, n_max, R_max) != 0) {
        free(sig1); free(sig3); free(sig5); free(E2); free(P6);
        return -2;
    }
    /* th_terms: k*(k+1)/2 <= n_max */
    int max_t = 2 * ((int)sqrt(2.0 * (double)n_max) + 4);
    int *tq = (int *)malloc((size_t)max_t * sizeof(int));
    int *tr = (int *)malloc((size_t)max_t * sizeof(int));
    int *ts = (int *)malloc((size_t)max_t * sizeof(int));
    int nt = 0;
    for (int k = 0; k * (k + 1) / 2 <= n_max; k++) {
        int sgn = (k % 2 == 0) ? 1 : -1;
        int qe = k * (k + 1) / 2;
        tq[nt] = qe; tr[nt] = 2 * k + 1; ts[nt] = sgn; nt++;
        tq[nt] = qe; tr[nt] = -(2 * k + 1); ts[nt] = -sgn; nt++;
    }
    jac_mod_t th2;
    jac_init(&th2, n_max, R_max);
    for (int i = 0; i < nt; i++) {
        for (int j = 0; j < nt; j++) {
            int qn = tq[i] + tq[j];
            if (qn <= n_max) {
                int r = (tr[i] + tr[j]) / 2;
                int v = ts[i] * ts[j];
                uint64_t cur = jac_get(&th2, qn, r);
                uint64_t add = (v > 0) ? 1ULL : (mod - 1ULL);
                jac_set(&th2, qn, r, (cur + add) % mod);
            }
        }
    }
    jac_tighten(&th2);
    jac_mul_scalar_q_mod(P6, &th2, A, mod);
    jac_free(&th2);
    free(tq); free(tr); free(ts);

    /* B = -(24*n - 6*r^2)*A - 5*E2*A */
    for (int n = 0; n <= n_max; n++) {
        if (A->rlo[n] <= A->rhi[n]) {
            for (int r = A->rlo[n]; r <= A->rhi[n]; r++) {
                uint64_t v = jac_get(A, n, r);
                if (!v) continue;
                int64_t fac = -(24LL * n - 6LL * (int64_t)r * (int64_t)r);
                int64_t fm = fac % (int64_t)mod; if (fm < 0) fm += (int64_t)mod;
                uint64_t cur = jac_get(B, n, r);
                jac_set(B, n, r, (cur + lg_mulmod_u64((uint64_t)fm, v, mod)) % mod);
            }
        }
        for (int j = 0; j <= n; j++) {
            uint64_t e2j = E2[j];
            if (!e2j || A->rlo[n - j] > A->rhi[n - j]) continue;
            uint64_t m5e2 = (mod - lg_mulmod_u64(5ULL, e2j, mod)) % mod;
            for (int r = A->rlo[n - j]; r <= A->rhi[n - j]; r++) {
                uint64_t v = jac_get(A, n - j, r);
                if (!v) continue;
                uint64_t cur = jac_get(B, n, r);
                jac_set(B, n, r, (cur + lg_mulmod_u64(m5e2, v, mod)) % mod);
            }
        }
    }
    jac_tighten(B);
    free(sig1); free(sig3); free(sig5); free(E2); free(P6);
    return 0;
}

static int ez_count_basis(int m, int *meta_j, int *meta_a, int *meta_b) {
    int cnt = 0;
    for (int j = 1; j <= m; j++) {
        int wt = 2 + 2 * j;
        for (int b_e = 0; b_e <= wt / 6; b_e++) {
            int rem = wt - 6 * b_e;
            if (rem % 4 == 0) {
                if (meta_j) meta_j[cnt] = j;
                if (meta_a) meta_a[cnt] = rem / 4;
                if (meta_b) meta_b[cnt] = b_e;
                cnt++;
            }
        }
    }
    return cnt;
}

/* Build weak basis evaluated ONLY at requested (n_eq[i], r_eq[i]) constraints -> M[n_eq x ncols] mod p */
static int ez_assemble_weak_matrix_mod(
    int m, int n_max, uint64_t mod,
    int n_eq, const int *eq_n, const int *eq_r,
    int ncols, uint64_t *M_out
) {
    int R_max = m + (int)sqrt(4.0 * (double)m * (double)n_max) + 6;
    uint64_t *E4 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    uint64_t *E6 = (uint64_t *)calloc((size_t)(n_max + 1), sizeof(uint64_t));
    jac_mod_t A, B;
    if (build_ez_generators_mod(n_max, R_max, mod, E4, E6, &A, &B) != 0) {
        free(E4); free(E6); return -1;
    }

    jac_mod_t *powA = (jac_mod_t *)calloc((size_t)(m + 1), sizeof(jac_mod_t));
    jac_mod_t *powB = (jac_mod_t *)calloc((size_t)(m + 1), sizeof(jac_mod_t));
    jac_init(&powA[0], n_max, R_max); jac_set(&powA[0], 0, 0, 1ULL);
    jac_init(&powB[0], n_max, R_max); jac_set(&powB[0], 0, 0, 1ULL);
    for (int j = 1; j <= m; j++) {
        jac_init(&powA[j], n_max, R_max);
        jac_init(&powB[j], n_max, R_max);
        jac_mul_mod(&powA[j - 1], &A, &powA[j], mod);
        jac_mul_mod(&powB[j - 1], &B, &powB[j], mod);
    }

    int max_a = (2 * m + 2) / 4 + 1;
    int max_b = (2 * m + 2) / 6 + 1;
    uint64_t *pE4 = (uint64_t *)calloc((size_t)(max_a + 1) * (size_t)(n_max + 1), sizeof(uint64_t));
    uint64_t *pE6 = (uint64_t *)calloc((size_t)(max_b + 1) * (size_t)(n_max + 1), sizeof(uint64_t));
    pE4[0] = 1ULL; pE6[0] = 1ULL;
    for (int a = 1; a <= max_a; a++) {
        mul_q_mod_u64(pE4 + (size_t)(a - 1) * (size_t)(n_max + 1), E4, pE4 + (size_t)a * (size_t)(n_max + 1), n_max, mod);
    }
    for (int b = 1; b <= max_b; b++) {
        mul_q_mod_u64(pE6 + (size_t)(b - 1) * (size_t)(n_max + 1), E6, pE6 + (size_t)b * (size_t)(n_max + 1), n_max, mod);
    }

    jac_mod_t AJBM, basis_el;
    jac_init(&AJBM, n_max, R_max);
    jac_init(&basis_el, n_max, R_max);
    uint64_t *fq = (uint64_t *)malloc((size_t)(n_max + 1) * sizeof(uint64_t));

    int col = 0;
    for (int j = 1; j <= m; j++) {
        int wt = 2 + 2 * j;
        jac_mul_mod(&powA[j], &powB[m - j], &AJBM, mod);
        for (int b_e = 0; b_e <= wt / 6; b_e++) {
            int rem = wt - 6 * b_e;
            if (rem % 4 == 0) {
                int a_e = rem / 4;
                mul_q_mod_u64(pE4 + (size_t)a_e * (size_t)(n_max + 1),
                              pE6 + (size_t)b_e * (size_t)(n_max + 1), fq, n_max, mod);
                jac_mul_scalar_q_mod(fq, &AJBM, &basis_el, mod);
                for (int e = 0; e < n_eq; e++) {
                    M_out[(size_t)e * (size_t)ncols + (size_t)col] = jac_get(&basis_el, eq_n[e], eq_r[e]);
                }
                col++;
            }
        }
    }

    free(fq);
    jac_free(&AJBM); jac_free(&basis_el);
    free(pE4); free(pE6);
    for (int j = 0; j <= m; j++) { jac_free(&powA[j]); jac_free(&powB[j]); }
    free(powA); free(powB);
    jac_free(&A); jac_free(&B);
    free(E4); free(E6);
    return (col == ncols) ? 0 : -2;
}

/* Dense modular linear solve M * x = rhs (nrows >= ncols) with inconsistency check */
static int solve_dense_mod_u64(int nrows, int ncols, uint64_t *M, uint64_t *rhs, uint64_t mod, uint64_t *sol_out) {
    int r_piv = 0;
    for (int c = 0; c < ncols; c++) {
        int piv = -1;
        for (int i = r_piv; i < nrows; i++) {
            if (M[(size_t)i * (size_t)ncols + (size_t)c] != 0ULL) { piv = i; break; }
        }
        if (piv == -1) return -1; /* rank deficient */
        if (piv != r_piv) {
            uint64_t *r1 = M + (size_t)r_piv * (size_t)ncols;
            uint64_t *r2 = M + (size_t)piv * (size_t)ncols;
            for (int j = c; j < ncols; j++) { uint64_t t = r1[j]; r1[j] = r2[j]; r2[j] = t; }
            uint64_t tb = rhs[r_piv]; rhs[r_piv] = rhs[piv]; rhs[piv] = tb;
        }
        uint64_t *rp = M + (size_t)r_piv * (size_t)ncols;
        uint64_t inv = lg_invmod_u64(rp[c], mod);
        for (int j = c; j < ncols; j++) rp[j] = lg_mulmod_u64(rp[j], inv, mod);
        rhs[r_piv] = lg_mulmod_u64(rhs[r_piv], inv, mod);

        for (int i = 0; i < nrows; i++) {
            if (i == r_piv) continue;
            uint64_t *ri = M + (size_t)i * (size_t)ncols;
            uint64_t fac = ri[c];
            if (fac == 0ULL) continue;
            uint64_t mfac = mod - fac;
            for (int j = c; j < ncols; j++) {
                if (rp[j] != 0ULL) {
                    ri[j] = (uint64_t)(((__uint128_t)ri[j] + (__uint128_t)mfac * rp[j]) % mod);
                }
            }
            rhs[i] = (uint64_t)(((__uint128_t)rhs[i] + (__uint128_t)mfac * rhs[r_piv]) % mod);
        }
        r_piv++;
    }
    for (int i = r_piv; i < nrows; i++) {
        if (rhs[i] % mod != 0ULL) return -2; /* inconsistent */
    }
    for (int c = 0; c < ncols; c++) sol_out[c] = rhs[c];
    return 0;
}

typedef struct {
    int m, n_max, n_eq, ncols, n_primes, tid, n_threads;
    const uint64_t *primes;
    const int *eq_n, *eq_r;
    const uint64_t *rhs_all; /* n_primes x n_eq */
    uint64_t *sol_all;       /* n_primes x ncols */
    int *rc_all;             /* n_primes */
} EzSolveTask;

static void *ez_solve_worker(void *arg) {
    EzSolveTask *t = (EzSolveTask *)arg;
    uint64_t *M = (uint64_t *)malloc((size_t)t->n_eq * (size_t)t->ncols * sizeof(uint64_t));
    uint64_t *rhs = (uint64_t *)malloc((size_t)t->n_eq * sizeof(uint64_t));
    if (!M || !rhs) { free(M); free(rhs); return NULL; }
    for (int pi = t->tid; pi < t->n_primes; pi += t->n_threads) {
        uint64_t mod = t->primes[pi];
        int rc = ez_assemble_weak_matrix_mod(t->m, t->n_max, mod, t->n_eq, t->eq_n, t->eq_r, t->ncols, M);
        if (rc == 0) {
            memcpy(rhs, t->rhs_all + (size_t)pi * (size_t)t->n_eq, (size_t)t->n_eq * sizeof(uint64_t));
            rc = solve_dense_mod_u64(t->n_eq, t->ncols, M, rhs, mod, t->sol_all + (size_t)pi * (size_t)t->ncols);
        }
        t->rc_all[pi] = rc;
    }
    free(M); free(rhs);
    return NULL;
}

int lg_ez_weak_solve_crt_batch(
    int m, int n_max, int n_eq,
    const int *eq_n, const int *eq_r,
    int n_primes, const uint64_t *primes,
    const uint64_t *rhs_all,
    int n_threads,
    uint64_t *sol_all,
    int *rc_all
) {
    if (m < 1 || n_max < 0 || n_eq < 1 || n_primes < 1) return -1;
    for (int pi = 0; pi < n_primes; pi++) {
        if (primes[pi] < 1000003ULL || !lg_is_prime_u64(primes[pi])) return -2;
    }
    int ncols = ez_count_basis(m, NULL, NULL, NULL);
    if (n_eq < ncols) return -3;
    int nt = lg_clamp_threads(n_threads);
    if (nt > n_primes) nt = n_primes;
    pthread_t th[LG_MAX_THREADS];
    EzSolveTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (EzSolveTask){m, n_max, n_eq, ncols, n_primes, i, nt, primes, eq_n, eq_r, rhs_all, sol_all, rc_all};
    }
    if (nt == 1) {
        ez_solve_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, ez_solve_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }
    return ncols;
}

/* Exact Skoruppa-Zagier J_{2,m}^{cusp} nullspace + deep q^{n_out} expansion mod p (handles ANY dim >= 0!) */
int lg_ez_cusp_basis_mod(
    int m, int n_out, uint64_t mod,
    int max_dim,
    int *out_dim,
    int *out_D_max,
    uint64_t *out_cD_mod /* shape (max_dim, 4*m*n_out + 1) */
) {
    if (m < 1 || n_out < m / 4 + 1 || max_dim < 1 || mod < 1000003ULL || !lg_is_prime_u64(mod)) return -1;
    int n_req = m / 4;
    int ncols = ez_count_basis(m, NULL, NULL, NULL);
    int *meta_j = (int *)malloc((size_t)ncols * sizeof(int));
    int *meta_a = (int *)malloc((size_t)ncols * sizeof(int));
    int *meta_b = (int *)malloc((size_t)ncols * sizeof(int));
    ez_count_basis(m, meta_j, meta_a, meta_b);

    /* Collect all D = 4*m*n - r^2 <= 0 constraints for 0 <= r <= m, 0 <= n <= n_req */
    int max_eq = (m + 1) * (n_req + 1);
    int *eq_n = (int *)malloc((size_t)max_eq * sizeof(int));
    int *eq_r = (int *)malloc((size_t)max_eq * sizeof(int));
    int n_eq = 0;
    for (int r = 0; r <= m; r++) {
        for (int n = 0; n <= n_req; n++) {
            if (4 * m * n - r * r <= 0) {
                eq_n[n_eq] = n;
                eq_r[n_eq] = r;
                n_eq++;
            }
        }
    }

    uint64_t *M = (uint64_t *)calloc((size_t)n_eq * (size_t)ncols, sizeof(uint64_t));
    if (ez_assemble_weak_matrix_mod(m, n_req, mod, n_eq, eq_n, eq_r, ncols, M) != 0) {
        free(M); free(eq_n); free(eq_r); free(meta_j); free(meta_a); free(meta_b);
        return -2;
    }

    /* Full RREF to find nullspace basis */
    int *piv_cols = (int *)malloc((size_t)ncols * sizeof(int));
    int *is_piv = (int *)calloc((size_t)ncols, sizeof(int));
    int r_piv = 0;
    for (int c = 0; c < ncols && r_piv < n_eq; c++) {
        int piv = -1;
        for (int i = r_piv; i < n_eq; i++) {
            if (M[(size_t)i * (size_t)ncols + (size_t)c] != 0ULL) { piv = i; break; }
        }
        if (piv == -1) continue;
        if (piv != r_piv) {
            uint64_t *r1 = M + (size_t)r_piv * (size_t)ncols;
            uint64_t *r2 = M + (size_t)piv * (size_t)ncols;
            for (int j = c; j < ncols; j++) { uint64_t t = r1[j]; r1[j] = r2[j]; r2[j] = t; }
        }
        uint64_t *rp = M + (size_t)r_piv * (size_t)ncols;
        uint64_t inv = lg_invmod_u64(rp[c], mod);
        for (int j = c; j < ncols; j++) rp[j] = lg_mulmod_u64(rp[j], inv, mod);
        for (int i = 0; i < n_eq; i++) {
            if (i == r_piv) continue;
            uint64_t *ri = M + (size_t)i * (size_t)ncols;
            uint64_t fac = ri[c];
            if (fac == 0ULL) continue;
            uint64_t mfac = mod - fac;
            for (int j = c; j < ncols; j++) {
                if (rp[j] != 0ULL) ri[j] = (uint64_t)(((__uint128_t)ri[j] + (__uint128_t)mfac * rp[j]) % mod);
            }
        }
        piv_cols[r_piv] = c;
        is_piv[c] = 1;
        r_piv++;
    }

    int dim = ncols - r_piv;
    *out_dim = dim;
    int D_max = 4 * m * n_out;
    *out_D_max = D_max;
    if (dim == 0) {
        free(M); free(eq_n); free(eq_r); free(meta_j); free(meta_a); free(meta_b);
        free(piv_cols); free(is_piv);
        return 0;
    }
    if (dim > max_dim) {
        free(M); free(eq_n); free(eq_r); free(meta_j); free(meta_a); free(meta_b);
        free(piv_cols); free(is_piv);
        return -3;
    }

    int *free_cols = (int *)malloc((size_t)dim * sizeof(int));
    int fc = 0;
    for (int c = 0; c < ncols; c++) {
        if (!is_piv[c]) free_cols[fc++] = c;
    }

    /* Expand all dim basis vectors out to q^{n_out} using ONE build of powA, powB, pE4, pE6! */
    int R_out = m + (int)sqrt(4.0 * (double)m * (double)n_out) + 6;
    uint64_t *E4 = (uint64_t *)calloc((size_t)(n_out + 1), sizeof(uint64_t));
    uint64_t *E6 = (uint64_t *)calloc((size_t)(n_out + 1), sizeof(uint64_t));
    jac_mod_t A, B;
    build_ez_generators_mod(n_out, R_out, mod, E4, E6, &A, &B);
    jac_mod_t *powA = (jac_mod_t *)calloc((size_t)(m + 1), sizeof(jac_mod_t));
    jac_mod_t *powB = (jac_mod_t *)calloc((size_t)(m + 1), sizeof(jac_mod_t));
    jac_init(&powA[0], n_out, R_out); jac_set(&powA[0], 0, 0, 1ULL);
    jac_init(&powB[0], n_out, R_out); jac_set(&powB[0], 0, 0, 1ULL);
    for (int j = 1; j <= m; j++) {
        jac_init(&powA[j], n_out, R_out);
        jac_init(&powB[j], n_out, R_out);
        jac_mul_mod(&powA[j - 1], &A, &powA[j], mod);
        jac_mul_mod(&powB[j - 1], &B, &powB[j], mod);
    }
    int max_a = (2 * m + 2) / 4 + 1;
    int max_b = (2 * m + 2) / 6 + 1;
    uint64_t *pE4 = (uint64_t *)calloc((size_t)(max_a + 1) * (size_t)(n_out + 1), sizeof(uint64_t));
    uint64_t *pE6 = (uint64_t *)calloc((size_t)(max_b + 1) * (size_t)(n_out + 1), sizeof(uint64_t));
    pE4[0] = 1ULL; pE6[0] = 1ULL;
    for (int a = 1; a <= max_a; a++) {
        mul_q_mod_u64(pE4 + (size_t)(a - 1) * (size_t)(n_out + 1), E4, pE4 + (size_t)a * (size_t)(n_out + 1), n_out, mod);
    }
    for (int b = 1; b <= max_b; b++) {
        mul_q_mod_u64(pE6 + (size_t)(b - 1) * (size_t)(n_out + 1), E6, pE6 + (size_t)b * (size_t)(n_out + 1), n_out, mod);
    }

    uint64_t *vec = (uint64_t *)calloc((size_t)ncols, sizeof(uint64_t));
    uint64_t *fj = (uint64_t *)malloc((size_t)(n_out + 1) * sizeof(uint64_t));
    uint64_t *prodq = (uint64_t *)malloc((size_t)(n_out + 1) * sizeof(uint64_t));
    jac_mod_t AJBM, contrib, phi_q;
    jac_init(&AJBM, n_out, R_out);
    jac_init(&contrib, n_out, R_out);
    jac_init(&phi_q, n_out, R_out);

    int rc = 0;
    for (int d_i = 0; d_i < dim; d_i++) {
        memset(vec, 0, (size_t)ncols * sizeof(uint64_t));
        int fcol = free_cols[d_i];
        vec[fcol] = 1ULL;
        for (int idx = 0; idx < r_piv; idx++) {
            uint64_t v = M[(size_t)idx * (size_t)ncols + (size_t)fcol];
            vec[piv_cols[idx]] = (v == 0ULL) ? 0ULL : (mod - v);
        }
        memset(phi_q.data, 0, (size_t)(n_out + 1) * (size_t)phi_q.stride * sizeof(uint64_t));
        for (int n = 0; n <= n_out; n++) { phi_q.rlo[n] = 1; phi_q.rhi[n] = 0; }
        for (int j = 1; j <= m; j++) {
            memset(fj, 0, (size_t)(n_out + 1) * sizeof(uint64_t));
            int any = 0;
            for (int ci = 0; ci < ncols; ci++) {
                if (meta_j[ci] == j && vec[ci] != 0ULL) {
                    any = 1;
                    mul_q_mod_u64(pE4 + (size_t)meta_a[ci] * (size_t)(n_out + 1),
                                  pE6 + (size_t)meta_b[ci] * (size_t)(n_out + 1), prodq, n_out, mod);
                    for (int n = 0; n <= n_out; n++) {
                        fj[n] = (uint64_t)(((__uint128_t)fj[n] + (__uint128_t)vec[ci] * prodq[n]) % mod);
                    }
                }
            }
            if (!any) continue;
            jac_mul_mod(&powA[j], &powB[m - j], &AJBM, mod);
            jac_mul_scalar_q_mod(fj, &AJBM, &contrib, mod);
            for (int n = 0; n <= n_out; n++) {
                if (contrib.rlo[n] > contrib.rhi[n]) continue;
                for (int r = contrib.rlo[n]; r <= contrib.rhi[n]; r++) {
                    uint64_t v = jac_get(&contrib, n, r);
                    if (v) jac_set(&phi_q, n, r, (jac_get(&phi_q, n, r) + v) % mod);
                }
            }
        }
        jac_tighten(&phi_q);
        uint64_t *dst = out_cD_mod + (size_t)d_i * (size_t)(D_max + 1);
        memset(dst, 0, (size_t)(D_max + 1) * sizeof(uint64_t));
        uint8_t *seen = (uint8_t *)calloc((size_t)(D_max + 1), sizeof(uint8_t));
        for (int n = 0; n <= n_out; n++) {
            if (phi_q.rlo[n] > phi_q.rhi[n]) continue;
            for (int r = phi_q.rlo[n]; r <= phi_q.rhi[n]; r++) {
                uint64_t v = jac_get(&phi_q, n, r);
                int D = 4 * m * n - r * r;
                if (D <= 0) {
                    if (v != 0ULL) rc = -4;
                } else if (D <= D_max) {
                    if (seen[D]) {
                        if (dst[D] != v) rc = -5;
                    } else {
                        seen[D] = 1;
                        dst[D] = v;
                    }
                }
            }
        }
        free(seen);
    }

    jac_free(&AJBM); jac_free(&contrib); jac_free(&phi_q);
    free(vec); free(fj); free(prodq);
    free(pE4); free(pE6);
    for (int j = 0; j <= m; j++) { jac_free(&powA[j]); jac_free(&powB[j]); }
    free(powA); free(powB);
    jac_free(&A); jac_free(&B);
    free(E4); free(E6);
    free(free_cols); free(piv_cols); free(is_piv);
    free(M); free(eq_n); free(eq_r); free(meta_j); free(meta_a); free(meta_b);
    return rc;
}

/* ============================================================================
 * 4. 28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Cap Quadrature &
 *    Parseval FFT Regularized Petersson Projector (Arbitrary n_cusp >= 1!)
 * ============================================================================ */

/* Pack/unpack helper between Python arrays (limbs[10], exp, sign) and bf_t */
static inline bf_t unpack_bf_at(const uint64_t *limbs, const int64_t *exps, const int *signs, size_t idx) {
    bf_t r;
    const uint64_t *src = limbs + idx * BF_NLIMBS;
    for (int i = 0; i < BF_NLIMBS; i++) r.limb[i] = src[i];
    r.exp = exps[idx];
    r.sign = signs[idx];
    return r;
}

static inline void pack_bf_at(bf_t v, uint64_t *limbs, int64_t *exps, int *signs, size_t idx) {
    uint64_t *dst = limbs + idx * BF_NLIMBS;
    for (int i = 0; i < BF_NLIMBS; i++) dst[i] = v.limb[i];
    exps[idx] = v.exp;
    signs[idx] = v.sign;
}

typedef struct {
    int m, nmax, max_a, max_b;
    bf_t *E4_c;     /* nmax+1 */
    bf_t *E6_c;     /* nmax+1 */
    bf_t *A_cos;    /* (m+1)*(nmax+1) */
    bf_t *B_cos;    /* (m+1)*(nmax+1) */
    bf_t *W_dct;    /* (m+1)*(m+1) */
    /* Grouped W_m coefficients by j = 1..m */
    int *j_offsets; /* m+2 */
    int *w_a;       /* n_basis */
    int *w_b;       /* n_basis */
    bf_t *w_c;      /* n_basis */
} dct_ctx_t;

static int dct_ctx_init(
    dct_ctx_t *ctx, int m, int nmax,
    int n_basis, const int *meta_j, const int *meta_a, const int *meta_b,
    const uint64_t *w_limbs, const int64_t *w_exps, const int *w_signs
) {
    bf_ensure_init();
    memset(ctx, 0, sizeof(*ctx));
    ctx->m = m;
    ctx->nmax = nmax;
    ctx->E4_c = (bf_t *)malloc((size_t)(nmax + 1) * sizeof(bf_t));
    ctx->E6_c = (bf_t *)malloc((size_t)(nmax + 1) * sizeof(bf_t));
    ctx->A_cos = (bf_t *)calloc((size_t)(m + 1) * (size_t)(nmax + 1), sizeof(bf_t));
    ctx->B_cos = (bf_t *)calloc((size_t)(m + 1) * (size_t)(nmax + 1), sizeof(bf_t));
    ctx->W_dct = (bf_t *)calloc((size_t)(m + 1) * (size_t)(m + 1), sizeof(bf_t));
    ctx->j_offsets = (int *)calloc((size_t)(m + 2), sizeof(int));
    ctx->w_a = (int *)malloc((size_t)n_basis * sizeof(int));
    ctx->w_b = (int *)malloc((size_t)n_basis * sizeof(int));
    ctx->w_c = (bf_t *)malloc((size_t)n_basis * sizeof(bf_t));
    if (!ctx->E4_c || !ctx->E6_c || !ctx->A_cos || !ctx->B_cos || !ctx->W_dct ||
        !ctx->j_offsets || !ctx->w_a || !ctx->w_b || !ctx->w_c) {
        return -1;
    }

    /* Exact integer E2, E4, E6, P6, A_int, B_int up to nmax (nmax <= 40 => fits easily in bf_t!) */
    bf_t *sig1 = (bf_t *)calloc((size_t)(nmax + 1), sizeof(bf_t));
    bf_t *sig3 = (bf_t *)calloc((size_t)(nmax + 1), sizeof(bf_t));
    bf_t *sig5 = (bf_t *)calloc((size_t)(nmax + 1), sizeof(bf_t));
    bf_t *E2_c = (bf_t *)calloc((size_t)(nmax + 1), sizeof(bf_t));
    bf_t *P6 = (bf_t *)calloc((size_t)(nmax + 1), sizeof(bf_t));
    for (int d = 1; d <= nmax; d++) {
        bf_t bd = bf_from_i64(d);
        bf_t bd2 = bf_mul(bd, bd);
        bf_t bd3 = bf_mul(bd2, bd);
        bf_t bd5 = bf_mul(bd3, bd2);
        for (int mm = d; mm <= nmax; mm += d) {
            sig1[mm] = bf_add(sig1[mm], bd);
            sig3[mm] = bf_add(sig3[mm], bd3);
            sig5[mm] = bf_add(sig5[mm], bd5);
        }
    }
    bf_t one = bf_from_u64(1ULL);
    ctx->E4_c[0] = one; ctx->E6_c[0] = one; E2_c[0] = one; P6[0] = one;
    for (int n = 1; n <= nmax; n++) {
        E2_c[n] = bf_mul_i64(sig1[n], -24);
        ctx->E4_c[n] = bf_mul_i64(sig3[n], 240);
        ctx->E6_c[n] = bf_mul_i64(sig5[n], -504);
        bf_t s = bf_zero();
        for (int j = 1; j <= n; j++) {
            s = bf_add(s, bf_mul(bf_mul_i64(sig1[j], 6), P6[n - j]));
        }
        P6[n] = bf_div(s, bf_from_i64(n));
    }

    int R_ab = (int)sqrt(4.0 * (double)nmax + 1.0) + 4;
    int st_ab = 2 * R_ab + 1;
    bf_t *th2 = (bf_t *)calloc((size_t)(nmax + 1) * (size_t)st_ab, sizeof(bf_t));
    bf_t *A_int = (bf_t *)calloc((size_t)(nmax + 1) * (size_t)st_ab, sizeof(bf_t));
    bf_t *B_int = (bf_t *)calloc((size_t)(nmax + 1) * (size_t)st_ab, sizeof(bf_t));
    int max_t = 2 * ((int)sqrt(2.0 * (double)nmax) + 4);
    int *tq = (int *)malloc((size_t)max_t * sizeof(int));
    int *tr = (int *)malloc((size_t)max_t * sizeof(int));
    int *ts = (int *)malloc((size_t)max_t * sizeof(int));
    int nt = 0;
    for (int k = 0; k * (k + 1) / 2 <= nmax; k++) {
        int sgn = (k % 2 == 0) ? 1 : -1;
        int qe = k * (k + 1) / 2;
        tq[nt] = qe; tr[nt] = 2 * k + 1; ts[nt] = sgn; nt++;
        tq[nt] = qe; tr[nt] = -(2 * k + 1); ts[nt] = -sgn; nt++;
    }
    for (int i = 0; i < nt; i++) {
        for (int j = 0; j < nt; j++) {
            int qn = tq[i] + tq[j];
            if (qn <= nmax) {
                int r = (tr[i] + tr[j]) / 2;
                int v = ts[i] * ts[j];
                bf_t *cell = &th2[(size_t)qn * (size_t)st_ab + (size_t)(r + R_ab)];
                *cell = bf_add(*cell, bf_from_i64(v));
            }
        }
    }
    for (int qn = 0; qn <= nmax; qn++) {
        for (int r = -R_ab; r <= R_ab; r++) {
            bf_t v = th2[(size_t)qn * (size_t)st_ab + (size_t)(r + R_ab)];
            if (bf_is_zero(&v)) continue;
            for (int j = 0; j <= nmax - qn; j++) {
                bf_t *cell = &A_int[(size_t)(qn + j) * (size_t)st_ab + (size_t)(r + R_ab)];
                *cell = bf_add(*cell, bf_mul(v, P6[j]));
            }
        }
    }
    for (int n = 0; n <= nmax; n++) {
        for (int r = -R_ab; r <= R_ab; r++) {
            bf_t v = A_int[(size_t)n * (size_t)st_ab + (size_t)(r + R_ab)];
            if (!bf_is_zero(&v)) {
                bf_t *cell = &B_int[(size_t)n * (size_t)st_ab + (size_t)(r + R_ab)];
                *cell = bf_sub(*cell, bf_mul_i64(v, 24LL * n - 6LL * (int64_t)r * (int64_t)r));
            }
        }
        for (int j = 0; j <= n; j++) {
            bf_t m5e2 = bf_mul_i64(E2_c[j], -5);
            for (int r = -R_ab; r <= R_ab; r++) {
                bf_t v = A_int[(size_t)(n - j) * (size_t)st_ab + (size_t)(r + R_ab)];
                if (bf_is_zero(&v)) continue;
                bf_t *cell = &B_int[(size_t)n * (size_t)st_ab + (size_t)(r + R_ab)];
                *cell = bf_add(*cell, bf_mul(m5e2, v));
            }
        }
    }

    /* Precompute cos(pi * r * j / m) at uniform DCT-I nodes z_j = j/(2m) */
    bf_t pi_div_m = bf_div(bf_pi(), bf_from_i64(m));
    bf_t inv_m = bf_inv(bf_from_i64(m));
    bf_t half_inv_m = bf_ldexp(inv_m, -1);

    for (int j = 1; j <= m; j++) {
        for (int r = -R_ab; r <= R_ab; r++) {
            bf_t ang = bf_mul_i64(pi_div_m, (int64_t)r * (int64_t)j);
            bf_t sv, cv;
            bf_sincos(ang, &sv, &cv);
            (void)sv;
            for (int n = 0; n <= nmax; n++) {
                bf_t va = A_int[(size_t)n * (size_t)st_ab + (size_t)(r + R_ab)];
                if (!bf_is_zero(&va)) {
                    bf_t *dst = &ctx->A_cos[(size_t)j * (size_t)(nmax + 1) + (size_t)n];
                    *dst = bf_add(*dst, bf_mul(va, cv));
                }
                bf_t vb = B_int[(size_t)n * (size_t)st_ab + (size_t)(r + R_ab)];
                if (!bf_is_zero(&vb)) {
                    bf_t *dst = &ctx->B_cos[(size_t)j * (size_t)(nmax + 1) + (size_t)n];
                    *dst = bf_add(*dst, bf_mul(vb, cv));
                }
            }
        }
    }
    for (int r = 0; r <= m; r++) {
        for (int j = 1; j <= m; j++) {
            bf_t ang = bf_mul_i64(pi_div_m, (int64_t)r * (int64_t)j);
            bf_t sv, cv;
            bf_sincos(ang, &sv, &cv);
            (void)sv;
            bf_t w = (j == m) ? half_inv_m : inv_m;
            ctx->W_dct[(size_t)r * (size_t)(m + 1) + (size_t)j] = bf_mul(w, cv);
        }
    }

    /* Group W_m basis coefficients by j = 1..m */
    int *counts = (int *)calloc((size_t)(m + 2), sizeof(int));
    int ma = 0, mb = 0;
    for (int i = 0; i < n_basis; i++) {
        counts[meta_j[i]]++;
        if (meta_a[i] > ma) ma = meta_a[i];
        if (meta_b[i] > mb) mb = meta_b[i];
    }
    ctx->max_a = ma;
    ctx->max_b = mb;
    ctx->j_offsets[1] = 0;
    for (int j = 1; j <= m; j++) ctx->j_offsets[j + 1] = ctx->j_offsets[j] + counts[j];
    int *cursor = (int *)malloc((size_t)(m + 2) * sizeof(int));
    memcpy(cursor, ctx->j_offsets, (size_t)(m + 2) * sizeof(int));
    for (int i = 0; i < n_basis; i++) {
        int j = meta_j[i];
        int pos = cursor[j]++;
        ctx->w_a[pos] = meta_a[i];
        ctx->w_b[pos] = meta_b[i];
        ctx->w_c[pos] = unpack_bf_at(w_limbs, w_exps, w_signs, (size_t)i);
    }

    free(counts); free(cursor);
    free(tq); free(tr); free(ts);
    free(th2); free(A_int); free(B_int);
    free(sig1); free(sig3); free(sig5); free(E2_c); free(P6);
    return 0;
}

static void dct_ctx_free(dct_ctx_t *ctx) {
    free(ctx->E4_c); free(ctx->E6_c); free(ctx->A_cos); free(ctx->B_cos);
    free(ctx->W_dct); free(ctx->j_offsets); free(ctx->w_a); free(ctx->w_b); free(ctx->w_c);
}

/* Evaluate W_res[0..m] at tau = (x, y) in 640-bit arithmetic with EXACT ALL-k theta-factor inversion! */
static void eval_W_res_at_tau_bf640(
    const dct_ctx_t *ctx, bf_t x, bf_t y,
    cbf_t *q_pows, /* scratch: length max(nmax, m) + 1 */
    cbf_t *pE4,    /* scratch: max_a + 1 */
    cbf_t *pE6,    /* scratch: max_b + 1 */
    cbf_t *fj,     /* scratch: m + 1 */
    cbf_t *pA,     /* scratch: m + 1 */
    cbf_t *pB,     /* scratch: m + 1 */
    cbf_t *W_vals, /* scratch: m + 1 */
    cbf_t *W_res   /* output: m + 1 */
) {
    int m = ctx->m, nmax = ctx->nmax;
    /* q = exp(2*pi*i*(x + i*y)) = exp(-2*pi*y + i*(2*pi*x)) */
    bf_t tpi = bf_two_pi();
    cbf_t expo = {bf_neg(bf_mul(tpi, y)), bf_mul(tpi, x)};
    cbf_t q = cbf_exp(expo);
    bf_t one = bf_from_u64(1ULL);
    int qp_len = (nmax > m) ? nmax : m;
    q_pows[0] = cbf_from_bf(one, bf_zero());
    for (int n = 1; n <= qp_len; n++) q_pows[n] = cbf_mul(q_pows[n - 1], q);

    cbf_t E4 = cbf_zero(), E6 = cbf_zero();
    for (int n = 0; n <= nmax; n++) {
        E4 = cbf_add(E4, cbf_mul_bf(q_pows[n], ctx->E4_c[n]));
        E6 = cbf_add(E6, cbf_mul_bf(q_pows[n], ctx->E6_c[n]));
    }
    pE4[0] = cbf_from_bf(one, bf_zero());
    for (int a = 1; a <= ctx->max_a; a++) pE4[a] = cbf_mul(pE4[a - 1], E4);
    pE6[0] = cbf_from_bf(one, bf_zero());
    for (int b = 1; b <= ctx->max_b; b++) pE6[b] = cbf_mul(pE6[b - 1], E6);

    for (int j = 1; j <= m; j++) {
        cbf_t s = cbf_zero();
        for (int p = ctx->j_offsets[j]; p < ctx->j_offsets[j + 1]; p++) {
            cbf_t mon = cbf_mul(pE4[ctx->w_a[p]], pE6[ctx->w_b[p]]);
            s = cbf_add(s, cbf_mul_bf(mon, ctx->w_c[p]));
        }
        fj[j] = s;
    }

    for (int j = 1; j <= m; j++) {
        const bf_t *Ac = ctx->A_cos + (size_t)j * (size_t)(nmax + 1);
        const bf_t *Bc = ctx->B_cos + (size_t)j * (size_t)(nmax + 1);
        cbf_t Av = cbf_zero(), Bv = cbf_zero();
        for (int n = 0; n <= nmax; n++) {
            Av = cbf_add(Av, cbf_mul_bf(q_pows[n], Ac[n]));
            Bv = cbf_add(Bv, cbf_mul_bf(q_pows[n], Bc[n]));
        }
        pA[0] = cbf_from_bf(one, bf_zero());
        pB[0] = cbf_from_bf(one, bf_zero());
        for (int k = 1; k <= m; k++) {
            pA[k] = cbf_mul(pA[k - 1], Av);
            pB[k] = cbf_mul(pB[k - 1], Bv);
        }
        cbf_t wv = cbf_zero();
        for (int k = 1; k <= m; k++) {
            wv = cbf_add(wv, cbf_mul(fj[k], cbf_mul(pA[k], pB[m - k])));
        }
        W_vals[j] = wv;
    }

    /* Exact orthogonal DCT-I + ALL-k theta-factor division (exact for EVERY m >= 1!) */
    for (int r = 0; r <= m; r++) {
        const bf_t *Wd = ctx->W_dct + (size_t)r * (size_t)(m + 1);
        cbf_t s_dct = cbf_zero();
        for (int j = 1; j <= m; j++) {
            s_dct = cbf_add(s_dct, cbf_mul_bf(W_vals[j], Wd[j]));
        }
        cbf_t th_fac;
        if (r == 0) {
            /* 1 + 2 * sum_{k>=1, m*k^2 <= nmax} q^{m*k^2} */
            th_fac = cbf_from_bf(one, bf_zero());
            for (int k = 1; m * k * k <= nmax; k++) {
                cbf_t q2 = {bf_ldexp(q_pows[m * k * k].re, 1), bf_ldexp(q_pows[m * k * k].im, 1)};
                th_fac = cbf_add(th_fac, q2);
            }
        } else if (r == m) {
            /* 2 * sum_{k>=0, k*(k+1)*m <= nmax} q^{k*(k+1)*m} */
            th_fac = cbf_from_bf(bf_from_u64(2ULL), bf_zero());
            for (int k = 1; k * (k + 1) * m <= nmax; k++) {
                cbf_t q2 = {bf_ldexp(q_pows[k * (k + 1) * m].re, 1), bf_ldexp(q_pows[k * (k + 1) * m].im, 1)};
                th_fac = cbf_add(th_fac, q2);
            }
        } else {
            /* sum_{k in Z, m*k^2 + r*k <= nmax} q^{m*k^2 + r*k} */
            th_fac = cbf_from_bf(one, bf_zero());
            for (int k = 1; ; k++) {
                int ep = m * k * k + r * k;
                int em = m * k * k - r * k;
                if (em > nmax && ep > nmax) break;
                if (ep <= nmax) th_fac = cbf_add(th_fac, q_pows[ep]);
                if (em <= nmax) th_fac = cbf_add(th_fac, q_pows[em]);
            }
        }
        W_res[r] = cbf_div(s_dct, th_fac);
    }
}

typedef struct {
    const dct_ctx_t *ctx;
    int n_pts, n_cusp, tid, n_threads;
    const uint64_t *pt_x_limbs, *pt_y_limbs;
    const int64_t *pt_x_exps, *pt_y_exps;
    const int *pt_x_signs, *pt_y_signs;
    /* Cusp eigenform sparse table grouped by r = 0..m */
    const int *r_offsets; /* m + 2 */
    const int *c_D;       /* total_terms */
    const bf_t *c_vals;   /* n_cusp * total_terms (cusp-major? No: term-major [term * n_cusp + a]) */
    /* Per-point disjoint output buffers -> strict deterministic ordered sum after join! */
    bf_t *pt_wg;          /* n_pts * n_cusp */
    bf_t *pt_gg;          /* n_pts * n_cusp * n_cusp */
} CapTask;

static void *cap_worker(void *arg) {
    CapTask *t = (CapTask *)arg;
    const dct_ctx_t *ctx = t->ctx;
    int m = ctx->m, nmax = ctx->nmax, nc = t->n_cusp;
    int qp_len = (nmax > m) ? nmax : m;
    cbf_t *q_pows = (cbf_t *)malloc((size_t)(qp_len + 1) * sizeof(cbf_t));
    cbf_t *pE4 = (cbf_t *)malloc((size_t)(ctx->max_a + 1) * sizeof(cbf_t));
    cbf_t *pE6 = (cbf_t *)malloc((size_t)(ctx->max_b + 1) * sizeof(cbf_t));
    cbf_t *fj = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *pA = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *pB = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *W_vals = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *W_res = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *q_rem = (cbf_t *)malloc((size_t)(4 * m) * sizeof(cbf_t));
    cbf_t *gr = (cbf_t *)malloc((size_t)nc * sizeof(cbf_t));
    bf_t *inv_q_r2 = NULL;
    (void)inv_q_r2;

    bf_t tpi = bf_two_pi();
    bf_t inv_4m = bf_inv(bf_from_i64(4LL * m));
    bf_t one = bf_from_u64(1ULL);

    for (int pt = t->tid; pt < t->n_pts; pt += t->n_threads) {
        bf_t x = unpack_bf_at(t->pt_x_limbs, t->pt_x_exps, t->pt_x_signs, (size_t)pt);
        bf_t y = unpack_bf_at(t->pt_y_limbs, t->pt_y_exps, t->pt_y_signs, (size_t)pt);
        eval_W_res_at_tau_bf640(ctx, x, y, q_pows, pE4, pE6, fj, pA, pB, W_vals, W_res);

        /* q_frac = exp(2*pi*i*tau / (4m)) */
        cbf_t qf_exp = {bf_neg(bf_mul(bf_mul(tpi, y), inv_4m)), bf_mul(bf_mul(tpi, x), inv_4m)};
        cbf_t q_frac = cbf_exp(qf_exp);
        q_rem[0] = cbf_from_bf(one, bf_zero());
        for (int k = 1; k < 4 * m; k++) q_rem[k] = cbf_mul(q_rem[k - 1], q_frac);

        bf_t *dst_wg = t->pt_wg + (size_t)pt * (size_t)nc;
        bf_t *dst_gg = t->pt_gg + (size_t)pt * (size_t)nc * (size_t)nc;
        for (int a = 0; a < nc; a++) dst_wg[a] = bf_zero();
        for (int ab = 0; ab < nc * nc; ab++) dst_gg[ab] = bf_zero();

        for (int r = 0; r <= m; r++) {
            /* wr = W_res[r] * exp(-2*pi*i*tau * r^2 / (4m)) = W_res[r] * q_frac^{-r^2} */
            bf_t r2_4m = bf_mul(bf_from_i64((int64_t)r * (int64_t)r), inv_4m);
            cbf_t sh_exp = {bf_mul(bf_mul(tpi, y), r2_4m), bf_neg(bf_mul(bf_mul(tpi, x), r2_4m))};
            cbf_t wr = cbf_mul(W_res[r], cbf_exp(sh_exp));

            for (int a = 0; a < nc; a++) gr[a] = cbf_zero();
            for (int ti = t->r_offsets[r]; ti < t->r_offsets[r + 1]; ti++) {
                int D = t->c_D[ti];
                int qn = D / (4 * m);
                if (qn <= nmax) {
                    cbf_t qD = cbf_mul(q_pows[qn], q_rem[D - 4 * m * qn]);
                    const bf_t *cv = t->c_vals + (size_t)ti * (size_t)nc;
                    for (int a = 0; a < nc; a++) {
                        if (!bf_is_zero(&cv[a])) {
                            gr[a] = cbf_add(gr[a], cbf_mul_bf(qD, cv[a]));
                        }
                    }
                }
            }
            int mult = (r == 0 || r == m) ? 1 : 2;
            for (int a = 0; a < nc; a++) {
                /* Re(wr * conj(gr[a])) = wr.re*gr.re + wr.im*gr.im */
                bf_t dot = bf_add(bf_mul(wr.re, gr[a].re), bf_mul(wr.im, gr[a].im));
                if (mult == 2) dot = bf_ldexp(dot, 1);
                dst_wg[a] = bf_add(dst_wg[a], dot);
                for (int b = a; b < nc; b++) {
                    bf_t gdot = bf_add(bf_mul(gr[a].re, gr[b].re), bf_mul(gr[a].im, gr[b].im));
                    if (mult == 2) gdot = bf_ldexp(gdot, 1);
                    dst_gg[(size_t)a * (size_t)nc + (size_t)b] = bf_add(dst_gg[(size_t)a * (size_t)nc + (size_t)b], gdot);
                }
            }
        }
        for (int a = 0; a < nc; a++) {
            for (int b = 0; b < a; b++) {
                dst_gg[(size_t)a * (size_t)nc + (size_t)b] = dst_gg[(size_t)b * (size_t)nc + (size_t)a];
            }
        }
    }

    free(q_pows); free(pE4); free(pE6); free(fj); free(pA); free(pB);
    free(W_vals); free(W_res); free(q_rem); free(gr);
    return NULL;
}

int lg_dct_petersson_cap_bf640(
    int m, int nmax,
    int n_basis, const int *meta_j, const int *meta_a, const int *meta_b,
    const uint64_t *w_limbs, const int64_t *w_exps, const int *w_signs,
    int n_cusp, const int *r_offsets, const int *c_D,
    const uint64_t *c_limbs, const int64_t *c_exps, const int *c_signs,
    int n_pts,
    const uint64_t *pt_x_limbs, const int64_t *pt_x_exps, const int *pt_x_signs,
    const uint64_t *pt_y_limbs, const int64_t *pt_y_exps, const int *pt_y_signs,
    const uint64_t *pt_w_limbs, const int64_t *pt_w_exps, const int *pt_w_signs,
    int n_threads,
    uint64_t *out_wg_limbs, int64_t *out_wg_exps, int *out_wg_signs,
    uint64_t *out_gg_limbs, int64_t *out_gg_exps, int *out_gg_signs
) {
    if (m < 1 || nmax < 1 || n_basis < 1 || n_cusp < 1 || n_pts < 1) return -1;
    dct_ctx_t ctx;
    if (dct_ctx_init(&ctx, m, nmax, n_basis, meta_j, meta_a, meta_b, w_limbs, w_exps, w_signs) != 0) {
        dct_ctx_free(&ctx);
        return -2;
    }
    int tot_terms = r_offsets[m + 1];
    bf_t *c_vals = (bf_t *)malloc((size_t)tot_terms * (size_t)n_cusp * sizeof(bf_t));
    bf_t *pt_wg = (bf_t *)malloc((size_t)n_pts * (size_t)n_cusp * sizeof(bf_t));
    bf_t *pt_gg = (bf_t *)malloc((size_t)n_pts * (size_t)n_cusp * (size_t)n_cusp * sizeof(bf_t));
    if (!c_vals || !pt_wg || !pt_gg) {
        free(c_vals); free(pt_wg); free(pt_gg); dct_ctx_free(&ctx);
        return -3;
    }
    for (int i = 0; i < tot_terms * n_cusp; i++) {
        c_vals[i] = unpack_bf_at(c_limbs, c_exps, c_signs, (size_t)i);
    }

    int nt = lg_clamp_threads(n_threads);
    if (nt > n_pts) nt = n_pts;
    pthread_t th[LG_MAX_THREADS];
    CapTask tk[LG_MAX_THREADS];
    for (int i = 0; i < nt; i++) {
        tk[i] = (CapTask){
            &ctx, n_pts, n_cusp, i, nt,
            pt_x_limbs, pt_y_limbs, pt_x_exps, pt_y_exps, pt_x_signs, pt_y_signs,
            r_offsets, c_D, c_vals, pt_wg, pt_gg
        };
    }
    if (nt == 1) {
        cap_worker(&tk[0]);
    } else {
        for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, cap_worker, &tk[i]);
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    }

    /* Strict deterministic weighted reduction over pt = 0..n_pts-1 -> bitwise 1T == 12T == 28T! */
    bf_t *tot_wg = (bf_t *)calloc((size_t)n_cusp, sizeof(bf_t));
    bf_t *tot_gg = (bf_t *)calloc((size_t)n_cusp * (size_t)n_cusp, sizeof(bf_t));
    for (int pt = 0; pt < n_pts; pt++) {
        bf_t wt = unpack_bf_at(pt_w_limbs, pt_w_exps, pt_w_signs, (size_t)pt);
        const bf_t *swg = pt_wg + (size_t)pt * (size_t)n_cusp;
        const bf_t *sgg = pt_gg + (size_t)pt * (size_t)n_cusp * (size_t)n_cusp;
        for (int a = 0; a < n_cusp; a++) {
            tot_wg[a] = bf_add(tot_wg[a], bf_mul(wt, swg[a]));
        }
        for (int ab = 0; ab < n_cusp * n_cusp; ab++) {
            tot_gg[ab] = bf_add(tot_gg[ab], bf_mul(wt, sgg[ab]));
        }
    }
    for (int a = 0; a < n_cusp; a++) {
        pack_bf_at(tot_wg[a], out_wg_limbs, out_wg_exps, out_wg_signs, (size_t)a);
    }
    for (int ab = 0; ab < n_cusp * n_cusp; ab++) {
        pack_bf_at(tot_gg[ab], out_gg_limbs, out_gg_exps, out_gg_signs, (size_t)ab);
    }

    free(tot_wg); free(tot_gg);
    free(c_vals); free(pt_wg); free(pt_gg);
    dct_ctx_free(&ctx);
    return 0;
}

/* 28T 640-Bit Horizontal FFT Evaluation for Exact Parseval Tail Extraction */
typedef struct {
    const dct_ctx_t *ctx;
    int N_fft, tid, n_threads;
    bf_t y_fft;
    cbf_t *grid_W; /* N_fft * (m + 1) */
} FftTask;

static void *fft_eval_worker(void *arg) {
    FftTask *t = (FftTask *)arg;
    const dct_ctx_t *ctx = t->ctx;
    int m = ctx->m, nmax = ctx->nmax;
    int qp_len = (nmax > m) ? nmax : m;
    cbf_t *q_pows = (cbf_t *)malloc((size_t)(qp_len + 1) * sizeof(cbf_t));
    cbf_t *pE4 = (cbf_t *)malloc((size_t)(ctx->max_a + 1) * sizeof(cbf_t));
    cbf_t *pE6 = (cbf_t *)malloc((size_t)(ctx->max_b + 1) * sizeof(cbf_t));
    cbf_t *fj = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *pA = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *pB = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    cbf_t *W_vals = (cbf_t *)malloc((size_t)(m + 1) * sizeof(cbf_t));
    bf_t inv_N = bf_inv(bf_from_i64(t->N_fft));

    for (int k = t->tid; k < t->N_fft; k += t->n_threads) {
        bf_t x = bf_mul_i64(inv_N, k);
        eval_W_res_at_tau_bf640(
            ctx, x, t->y_fft, q_pows, pE4, pE6, fj, pA, pB, W_vals,
            t->grid_W + (size_t)k * (size_t)(m + 1)
        );
    }
    free(q_pows); free(pE4); free(pE6); free(fj); free(pA); free(pB); free(W_vals);
    return NULL;
}

typedef struct {
    int m, n_out_max, N_fft, tid, n_threads;
    bf_t y_fft;
    const cbf_t *grid_W;
    bf_t *out_cW; /* (m + 1) * (n_out_max + 1) real Fourier coefficients c_W(r, n) */
} DftTask;

static void *dft_extract_worker(void *arg) {
    DftTask *t = (DftTask *)arg;
    int m = t->m, N = t->N_fft, n_out = t->n_out_max;
    bf_t tpi = bf_two_pi();
    bf_t inv_N = bf_inv(bf_from_i64(N));
    bf_t tpi_div_N = bf_mul(tpi, inv_N);

    for (int r = t->tid; r <= m; r += t->n_threads) {
        for (int n = 0; n <= n_out; n++) {
            /* c_W(r, n) = exp(2*pi*n*y_fft) * (1/N) * Re(sum_{k=0}^{N-1} W_res[r](k/N + i*y) * exp(-2*pi*i*n*k/N)) */
            bf_t acc = bf_zero();
            for (int k = 0; k < N; k++) {
                bf_t ang = bf_mul_i64(tpi_div_N, (int64_t)n * (int64_t)k);
                bf_t sn, cs;
                bf_sincos(ang, &sn, &cs);
                cbf_t w = t->grid_W[(size_t)k * (size_t)(m + 1) + (size_t)r];
                /* Re(w * (cs - i*sn)) = w.re*cs + w.im*sn */
                acc = bf_add(acc, bf_add(bf_mul(w.re, cs), bf_mul(w.im, sn)));
            }
            bf_t scale = bf_mul(inv_N, bf_exp(bf_mul_i64(bf_mul(tpi, t->y_fft), n)));
            t->out_cW[(size_t)r * (size_t)(n_out + 1) + (size_t)n] = bf_mul(acc, scale);
        }
    }
    return NULL;
}

int lg_dct_parseval_fft_bf640(
    int m, int nmax, int n_out_max, int N_fft,
    const uint64_t *y_limbs, int64_t y_exp, int y_sign,
    int n_basis, const int *meta_j, const int *meta_a, const int *meta_b,
    const uint64_t *w_limbs, const int64_t *w_exps, const int *w_signs,
    int n_threads,
    uint64_t *out_cW_limbs, int64_t *out_cW_exps, int *out_cW_signs
) {
    if (m < 1 || nmax < 1 || n_out_max < 0 || N_fft < 2 * n_out_max + 2 || n_basis < 1) return -1;
    dct_ctx_t ctx;
    if (dct_ctx_init(&ctx, m, nmax, n_basis, meta_j, meta_a, meta_b, w_limbs, w_exps, w_signs) != 0) {
        dct_ctx_free(&ctx);
        return -2;
    }
    bf_t y_fft;
    for (int i = 0; i < BF_NLIMBS; i++) y_fft.limb[i] = y_limbs[i];
    y_fft.exp = y_exp; y_fft.sign = y_sign;
    if (y_fft.sign || bf_is_zero(&y_fft)) { dct_ctx_free(&ctx); return -3; }

    cbf_t *grid_W = (cbf_t *)malloc((size_t)N_fft * (size_t)(m + 1) * sizeof(cbf_t));
    bf_t *cW = (bf_t *)malloc((size_t)(m + 1) * (size_t)(n_out_max + 1) * sizeof(bf_t));
    if (!grid_W || !cW) { free(grid_W); free(cW); dct_ctx_free(&ctx); return -4; }

    int nt = lg_clamp_threads(n_threads);
    int nt1 = (nt > N_fft) ? N_fft : nt;
    pthread_t th[LG_MAX_THREADS];
    FftTask ftk[LG_MAX_THREADS];
    for (int i = 0; i < nt1; i++) ftk[i] = (FftTask){&ctx, N_fft, i, nt1, y_fft, grid_W};
    if (nt1 == 1) {
        fft_eval_worker(&ftk[0]);
    } else {
        for (int i = 0; i < nt1; i++) pthread_create(&th[i], NULL, fft_eval_worker, &ftk[i]);
        for (int i = 0; i < nt1; i++) pthread_join(th[i], NULL);
    }

    int nt2 = (nt > m + 1) ? (m + 1) : nt;
    DftTask dtk[LG_MAX_THREADS];
    for (int i = 0; i < nt2; i++) dtk[i] = (DftTask){m, n_out_max, N_fft, i, nt2, y_fft, grid_W, cW};
    if (nt2 == 1) {
        dft_extract_worker(&dtk[0]);
    } else {
        for (int i = 0; i < nt2; i++) pthread_create(&th[i], NULL, dft_extract_worker, &dtk[i]);
        for (int i = 0; i < nt2; i++) pthread_join(th[i], NULL);
    }

    size_t total = (size_t)(m + 1) * (size_t)(n_out_max + 1);
    for (size_t i = 0; i < total; i++) {
        pack_bf_at(cW[i], out_cW_limbs, out_cW_exps, out_cW_signs, i);
    }

    free(grid_W); free(cW);
    dct_ctx_free(&ctx);
    return 0;
}
