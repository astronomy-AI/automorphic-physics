/*
 * adelic_galois_artin.c — Pillar 4 C11 Engine:
 *   - 28T Bitwise-Deterministic 128-bit-Safe F_p[x] Distinct-Degree Factorization (DDF)
 *     for arbitrary monic polynomials f(x) in Z[x] of degree d <= 16
 *   - Exact F_{p^d} Frobenius Vandermonde Discriminant-Sign Classifier (d = 3, 5, 7, 11, 13):
 *     canonically splits conjugate odd-prime cycles (A_5 5A/5B, PSL_2(F_7) 7A/7B!)
 *   - Fast C11 Complex Multiplicative Dirichlet Series Builder (deg 1..12, self-dual & non-self-dual)
 */
#include "adelic_common.h"

#define ADELIC_MAX_POLY_DEG 16

typedef struct {
    int deg;
    uint64_t c[ADELIC_MAX_POLY_DEG + 1]; /* ascending: c[0] + c[1]*x + ... + c[deg]*x^deg */
} PolyFp;

static inline void poly_norm(PolyFp *a) {
    while (a->deg > 0 && a->c[a->deg] == 0) a->deg--;
}

static inline int poly_is_zero(const PolyFp *a) {
    return (a->deg == 0 && a->c[0] == 0);
}

static void poly_rem(const PolyFp *a, const PolyFp *b, PolyFp *r, uint64_t p) {
    *r = *a;
    poly_norm(r);
    if (poly_is_zero(b)) return;
    uint64_t inv_lc = (b->c[b->deg] == 1) ? 1ULL : invmod_u64(b->c[b->deg], p);
    while (!poly_is_zero(r) && r->deg >= b->deg) {
        int shift = r->deg - b->deg;
        uint64_t fac = mulmod_u64(r->c[r->deg], inv_lc, p);
        for (int i = 0; i <= b->deg; ++i) {
            uint64_t sub = mulmod_u64(fac, b->c[i], p);
            uint64_t cur = r->c[i + shift];
            r->c[i + shift] = (cur >= sub) ? (cur - sub) : (cur + p - sub);
        }
        poly_norm(r);
    }
}

static void poly_div_exact(const PolyFp *a, const PolyFp *b, PolyFp *q, uint64_t p) {
    PolyFp r = *a;
    poly_norm(&r);
    memset(q, 0, sizeof(*q));
    if (r.deg < b->deg) { q->deg = 0; return; }
    q->deg = r.deg - b->deg;
    uint64_t inv_lc = (b->c[b->deg] == 1) ? 1ULL : invmod_u64(b->c[b->deg], p);
    while (!poly_is_zero(&r) && r.deg >= b->deg) {
        int shift = r.deg - b->deg;
        uint64_t fac = mulmod_u64(r.c[r.deg], inv_lc, p);
        q->c[shift] = fac;
        for (int i = 0; i <= b->deg; ++i) {
            uint64_t sub = mulmod_u64(fac, b->c[i], p);
            uint64_t cur = r.c[i + shift];
            r.c[i + shift] = (cur >= sub) ? (cur - sub) : (cur + p - sub);
        }
        poly_norm(&r);
    }
    poly_norm(q);
}

static void poly_gcd(const PolyFp *a_in, const PolyFp *b_in, PolyFp *g, uint64_t p) {
    PolyFp a = *a_in, b = *b_in, r;
    poly_norm(&a); poly_norm(&b);
    while (!poly_is_zero(&b)) {
        poly_rem(&a, &b, &r, p);
        a = b;
        b = r;
    }
    /* Make monic */
    if (!poly_is_zero(&a) && a.c[a.deg] != 1) {
        uint64_t inv = invmod_u64(a.c[a.deg], p);
        for (int i = 0; i <= a.deg; ++i) a.c[i] = mulmod_u64(a.c[i], inv, p);
    }
    *g = a;
}

static void poly_mul_mod(const PolyFp *a, const PolyFp *b, const PolyFp *modp, PolyFp *out, uint64_t p) {
    uint64_t tmp[2 * ADELIC_MAX_POLY_DEG + 2];
    int dm = modp->deg;
    int maxd = a->deg + b->deg;
    int clear_len = (maxd + 1 > dm) ? (maxd + 1) : dm;
    memset(tmp, 0, (size_t)clear_len * sizeof(uint64_t));
    for (int i = 0; i <= a->deg; ++i) {
        uint64_t ai = a->c[i];
        if (!ai) continue;
        for (int j = 0; j <= b->deg; ++j) {
            uint64_t bj = b->c[j];
            if (!bj) continue;
            uint64_t prod = mulmod_u64(ai, bj, p);
            uint64_t sum = tmp[i + j] + prod;
            tmp[i + j] = (sum >= p) ? (sum - p) : sum;
        }
    }
    /* Reduce mod monic modp (modp->c[dm] == 1) */
    uint64_t inv_lc = (modp->c[dm] == 1) ? 1ULL : invmod_u64(modp->c[dm], p);
    for (int k = maxd; k >= dm; --k) {
        uint64_t ck = tmp[k];
        if (!ck) continue;
        uint64_t fac = (inv_lc == 1ULL) ? ck : mulmod_u64(ck, inv_lc, p);
        for (int j = 0; j < dm; ++j) {
            uint64_t sub = mulmod_u64(fac, modp->c[j], p);
            uint64_t cur = tmp[k - dm + j];
            tmp[k - dm + j] = (cur >= sub) ? (cur - sub) : (cur + p - sub);
        }
        tmp[k] = 0;
    }
    memset(out, 0, sizeof(*out));
    out->deg = (dm > 0) ? (dm - 1) : 0;
    for (int i = 0; i <= out->deg; ++i) out->c[i] = tmp[i];
    poly_norm(out);
}

static void poly_pow_mod(const PolyFp *base, uint64_t exp, const PolyFp *modp, PolyFp *out, uint64_t p) {
    PolyFp res, b;
    memset(&res, 0, sizeof(res));
    res.deg = 0; res.c[0] = 1;
    b = *base;
    PolyFp tmp;
    while (exp > 0) {
        if (exp & 1ULL) {
            poly_mul_mod(&res, &b, modp, &tmp, p);
            res = tmp;
        }
        exp >>= 1;
        if (exp > 0) {
            poly_mul_mod(&b, &b, modp, &tmp, p);
            b = tmp;
        }
    }
    *out = res;
}

/* =========================================================================
 * Export 1: 28T C11 Galois Frobenius Cycle-Type & F_{p^d} Vandermonde Classifier
 * For each prime p in primes[0..n_primes-1]:
 *   - status_out[ip]:
 *       0 = unramified (squarefree mod p)
 *      -1 = ramified (gcd(f, f') != 1 mod p)
 *      -2 = invalid prime (p < 2 or composite)
 *   - n_fac_out[ip]: number of irreducible factors mod p
 *   - degs_out[ip * 16 + j]: sorted DESCENDING degrees of irreducible factors (0-padded)
 *   - vand_sign_out[ip]:
 *       If f is irreducible of odd prime degree d in {3,5,7,11,13} AND D_sqrt_mod_p > 0:
 *         +1 if delta_p == +D_sqrt (mod p)
 *         -1 if delta_p == -D_sqrt (mod p)
 *         -2 if Vandermonde fails consistency check
 *       Else 0.
 * ========================================================================= */
/* =========================================================================
 * Exact 2-Adic (Z/4Z)[x]/(f) Frobenius-Hensel Vandermonde Discriminant-Sign
 * Splitter for Characteristic p = 2.
 * Because +D == -D (mod 2), F_{2^d} Vandermonde cannot split 5A/5B or 7A/7B;
 * lifting sigma(alpha) = alpha^2 - f(alpha^2) * (f'(alpha^2))^{-1} (mod 4)
 * recovers exact delta_2 in {1, 3} (mod 4) vs signed D_sqrt (mod 4).
 * ========================================================================= */
static void z4_mul_mod(int d, const uint8_t *a, const uint8_t *b, const uint8_t *f4, uint8_t *out, uint8_t mod) {
    uint8_t tmp[2 * ADELIC_MAX_POLY_DEG + 2];
    memset(tmp, 0, (size_t)(2 * d) * sizeof(uint8_t));
    for (int i = 0; i < d; ++i) {
        if (!a[i]) continue;
        for (int j = 0; j < d; ++j) {
            tmp[i + j] = (uint8_t)((tmp[i + j] + a[i] * b[j]) % mod);
        }
    }
    for (int k = 2 * d - 1; k >= d; --k) {
        uint8_t ck = tmp[k] % mod;
        if (!ck) continue;
        for (int j = 0; j < d; ++j) {
            int val = (int)tmp[k - d + j] - (int)(ck * f4[j]);
            val %= (int)mod;
            if (val < 0) val += (int)mod;
            tmp[k - d + j] = (uint8_t)val;
        }
        tmp[k] = 0;
    }
    for (int i = 0; i < d; ++i) out[i] = tmp[i] % mod;
}

static void z4_eval_f(int d, const uint8_t *f4, const uint8_t *x_elem, uint8_t *out, uint8_t mod) {
    uint8_t acc[ADELIC_MAX_POLY_DEG], nxt[ADELIC_MAX_POLY_DEG];
    memset(acc, 0, (size_t)d);
    acc[0] = f4[d] % mod;
    for (int k = d - 1; k >= 0; --k) {
        z4_mul_mod(d, acc, x_elem, f4, nxt, mod);
        nxt[0] = (uint8_t)((nxt[0] + f4[k]) % mod);
        memcpy(acc, nxt, (size_t)d);
    }
    memcpy(out, acc, (size_t)d);
}

static void z4_eval_fp_mod2(int d, const uint8_t *f4, const uint8_t *x_elem, uint8_t *out) {
    uint8_t acc[ADELIC_MAX_POLY_DEG], nxt[ADELIC_MAX_POLY_DEG];
    memset(acc, 0, (size_t)d);
    acc[0] = (uint8_t)((d & 1) ? (f4[d] & 1) : 0);
    for (int k = d - 1; k >= 1; --k) {
        z4_mul_mod(d, acc, x_elem, f4, nxt, 2);
        if (k & 1) nxt[0] = (uint8_t)((nxt[0] + (f4[k] & 1)) & 1);
        memcpy(acc, nxt, (size_t)d);
    }
    memcpy(out, acc, (size_t)d);
}

static void f2_inv_mod(int d, const uint8_t *a_in, const uint8_t *f4, uint8_t *out) {
    uint8_t res[ADELIC_MAX_POLY_DEG], base[ADELIC_MAX_POLY_DEG], tmp[ADELIC_MAX_POLY_DEG];
    memset(res, 0, (size_t)d);
    res[0] = 1;
    for (int i = 0; i < d; ++i) base[i] = a_in[i] & 1;
    uint64_t exp = (1ULL << d) - 2ULL;
    while (exp > 0) {
        if (exp & 1ULL) {
            z4_mul_mod(d, res, base, f4, tmp, 2);
            memcpy(res, tmp, (size_t)d);
        }
        exp >>= 1;
        if (exp > 0) {
            z4_mul_mod(d, base, base, f4, tmp, 2);
            memcpy(base, tmp, (size_t)d);
        }
    }
    memcpy(out, res, (size_t)d);
}

static int8_t vandermonde_sign_mod4(int d, const int64_t *f_coeffs, int64_t dm_i64) {
    int64_t dm_m4_s = dm_i64 % 4;
    if (dm_m4_s < 0) dm_m4_s += 4;
    uint8_t dm_m4 = (uint8_t)dm_m4_s;
    if ((dm_m4 & 1) == 0) return 0; /* 2 | D_sqrt */

    /* Normalize monic mod 4 */
    uint8_t f4[ADELIC_MAX_POLY_DEG + 1];
    int64_t lc = f_coeffs[d] % 4;
    if (lc < 0) lc += 4;
    if ((lc & 1) == 0) return -2;
    uint8_t inv_lc = (uint8_t)lc; /* in (Z/4Z)*, 1^-1=1 and 3^-1=3 */
    for (int i = 0; i <= d; ++i) {
        int64_t r = f_coeffs[i] % 4;
        if (r < 0) r += 4;
        f4[i] = (uint8_t)((r * inv_lc) & 3);
    }

    uint8_t roots[ADELIC_MAX_POLY_DEG][ADELIC_MAX_POLY_DEG];
    memset(roots, 0, sizeof(roots));
    roots[0][1] = 1; /* alpha = x */

    uint8_t r2[ADELIC_MAX_POLY_DEG], fr2[ADELIC_MAX_POLY_DEG], fpr2[ADELIC_MAX_POLY_DEG];
    uint8_t inv_fp[ADELIC_MAX_POLY_DEG], corr[ADELIC_MAX_POLY_DEG];
    for (int k = 1; k < d; ++k) {
        z4_mul_mod(d, roots[k - 1], roots[k - 1], f4, r2, 4);
        z4_eval_f(d, f4, r2, fr2, 4);
        z4_eval_fp_mod2(d, f4, r2, fpr2);
        f2_inv_mod(d, fpr2, f4, inv_fp);
        z4_mul_mod(d, fr2, inv_fp, f4, corr, 4);
        for (int i = 0; i < d; ++i) {
            roots[k][i] = (uint8_t)((r2[i] + 4 - corr[i]) & 3);
        }
    }

    uint8_t prod[ADELIC_MAX_POLY_DEG], diff[ADELIC_MAX_POLY_DEG], tmp[ADELIC_MAX_POLY_DEG];
    memset(prod, 0, (size_t)d);
    prod[0] = 1;
    for (int i = 0; i < d; ++i) {
        for (int j = i + 1; j < d; ++j) {
            for (int m = 0; m < d; ++m) {
                diff[m] = (uint8_t)((roots[i][m] + 4 - roots[j][m]) & 3);
            }
            z4_mul_mod(d, prod, diff, f4, tmp, 4);
            memcpy(prod, tmp, (size_t)d);
        }
    }
    for (int m = 1; m < d; ++m) {
        if (prod[m] != 0) return -2;
    }
    if (prod[0] == dm_m4) return +1;
    if (prod[0] == (uint8_t)((4 - dm_m4) & 3)) return -1;
    return -2;
}

typedef struct {
    int tid;
    int n_threads;
    int deg;
    const int64_t *f_coeffs; /* deg + 1 ascending */
    int n_primes;
    const int64_t *primes;
    const int64_t *D_mod_p;  /* optional n_primes array of sqrt(disc(f)) mod p, or NULL */
    int check_primality;
    int8_t *status_out;
    uint8_t *n_fac_out;
    uint8_t *degs_out;       /* n_primes x 16 */
    int8_t *vand_sign_out;
} GaloisTask;

static void *galois_worker(void *arg) {
    GaloisTask *tk = (GaloisTask *)arg;
    const int d = tk->deg;
    const int is_odd_prime_deg = (d == 3 || d == 5 || d == 7 || d == 11 || d == 13);

    for (int ip = tk->tid; ip < tk->n_primes; ip += tk->n_threads) {
        int64_t p_i64 = tk->primes[ip];
        uint8_t *drow = tk->degs_out + (size_t)ip * 16;
        memset(drow, 0, 16);
        tk->n_fac_out[ip] = 0;
        tk->vand_sign_out[ip] = 0;

        if (p_i64 < 2 || (tk->check_primality && !is_prime_u64((uint64_t)p_i64))) {
            tk->status_out[ip] = -2;
            continue;
        }
        uint64_t p = (uint64_t)p_i64;

        /* Reduce f(x) mod p */
        PolyFp f, fp;
        memset(&f, 0, sizeof(f));
        memset(&fp, 0, sizeof(fp));
        f.deg = d;
        for (int i = 0; i <= d; ++i) {
            int64_t r = tk->f_coeffs[i] % p_i64;
            if (r < 0) r += p_i64;
            f.c[i] = (uint64_t)r;
        }
        poly_norm(&f);
        if (f.deg != d || f.c[d] == 0) {
            tk->status_out[ip] = -1;
            continue;
        }
        if (f.c[d] != 1) {
            uint64_t inv = invmod_u64(f.c[d], p);
            for (int i = 0; i <= d; ++i) f.c[i] = mulmod_u64(f.c[i], inv, p);
        }

        /* Formal derivative f'(x) mod p */
        fp.deg = (d > 0) ? (d - 1) : 0;
        for (int i = 1; i <= d; ++i) {
            fp.c[i - 1] = mulmod_u64((uint64_t)i % p, f.c[i], p);
        }
        poly_norm(&fp);

        /* Check squarefree: gcd(f, f') == 1 */
        PolyFp g;
        poly_gcd(&f, &fp, &g, p);
        if (g.deg > 0 || poly_is_zero(&fp)) {
            tk->status_out[ip] = -1;
            continue;
        }

        tk->status_out[ip] = 0;
        /* Distinct-degree factorization */
        PolyFp f_rem = f;
        PolyFp h, x_poly, h_minus_x, xp_saved;
        memset(&x_poly, 0, sizeof(x_poly));
        x_poly.deg = 1; x_poly.c[1] = 1;
        h = x_poly;
        int have_xp = 0;
        int nf = 0;
        uint8_t flist[16];

        for (int k = 1; 2 * k <= f_rem.deg; ++k) {
            PolyFp h_next;
            poly_pow_mod(&h, p, &f_rem, &h_next, p);
            h = h_next;
            if (k == 1 && f_rem.deg == d) {
                xp_saved = h;
                have_xp = 1;
            }
            /* h_minus_x = h - x mod p */
            h_minus_x = h;
            if (h_minus_x.deg < 1) h_minus_x.deg = 1;
            h_minus_x.c[1] = (h_minus_x.c[1] >= 1) ? (h_minus_x.c[1] - 1) : (p - 1);
            poly_norm(&h_minus_x);

            poly_gcd(&f_rem, &h_minus_x, &g, p);
            if (g.deg > 0) {
                int mult = g.deg / k;
                for (int m = 0; m < mult; ++m) flist[nf++] = (uint8_t)k;
                PolyFp q;
                poly_div_exact(&f_rem, &g, &q, p);
                f_rem = q;
                if (f_rem.deg > 0) {
                    PolyFp hr;
                    poly_rem(&h, &f_rem, &hr, p);
                    h = hr;
                }
            }
        }
        if (f_rem.deg > 0) {
            flist[nf++] = (uint8_t)f_rem.deg;
        }

        /* Sort flist descending */
        for (int i = 0; i < nf; ++i) {
            for (int j = i + 1; j < nf; ++j) {
                if (flist[j] > flist[i]) {
                    uint8_t tmp = flist[i]; flist[i] = flist[j]; flist[j] = tmp;
                }
            }
            drow[i] = flist[i];
        }
        tk->n_fac_out[ip] = (uint8_t)nf;

        /* If irreducible of odd prime degree d and D_mod_p provided, compute exact Vandermonde sign */
        if (nf == 1 && flist[0] == (uint8_t)d && is_odd_prime_deg && tk->D_mod_p != NULL) {
            int64_t dm_i64 = tk->D_mod_p[ip];
            if (p == 2ULL) {
                if (dm_i64 != 0) {
                    tk->vand_sign_out[ip] = vandermonde_sign_mod4(d, tk->f_coeffs, dm_i64);
                }
            } else if (dm_i64 != 0) {
                int64_t dm_rem = dm_i64 % p_i64;
                if (dm_rem < 0) dm_rem += p_i64;
                if (dm_rem > 0) {
                    uint64_t dm = (uint64_t)dm_rem;
                    PolyFp roots[ADELIC_MAX_POLY_DEG];
                    roots[0] = x_poly;
                    if (have_xp) {
                        roots[1] = xp_saved;
                    } else {
                        poly_pow_mod(&x_poly, p, &f, &roots[1], p);
                    }
                    for (int k = 2; k < d; ++k) {
                        poly_pow_mod(&roots[k - 1], p, &f, &roots[k], p);
                    }
                    PolyFp prod, diff, tmp;
                    memset(&prod, 0, sizeof(prod));
                    prod.deg = 0; prod.c[0] = 1;
                    for (int i = 0; i < d; ++i) {
                        for (int j = i + 1; j < d; ++j) {
                            memset(&diff, 0, sizeof(diff));
                            int md = roots[i].deg > roots[j].deg ? roots[i].deg : roots[j].deg;
                            diff.deg = md;
                            for (int m = 0; m <= md; ++m) {
                                uint64_t a = (m <= roots[i].deg) ? roots[i].c[m] : 0;
                                uint64_t b = (m <= roots[j].deg) ? roots[j].c[m] : 0;
                                diff.c[m] = (a >= b) ? (a - b) : (a + p - b);
                            }
                            poly_norm(&diff);
                            poly_mul_mod(&prod, &diff, &f, &tmp, p);
                            prod = tmp;
                        }
                    }
                    if (prod.deg != 0) {
                        tk->vand_sign_out[ip] = -2; /* should lie in F_p */
                    } else if (prod.c[0] == dm) {
                        tk->vand_sign_out[ip] = +1;
                    } else if (prod.c[0] == (p - dm) % p) {
                        tk->vand_sign_out[ip] = -1;
                    } else {
                        tk->vand_sign_out[ip] = -2;
                    }
                }
            }
        }
    }
    return NULL;
}

int adelic_galois_frobenius_batch(
    int deg,
    const int64_t *f_coeffs, /* deg + 1 ascending */
    int n_primes,
    const int64_t *primes,
    const int64_t *D_mod_p,  /* optional n_primes array or NULL */
    int check_primality,
    int n_threads,
    int8_t *status_out,
    uint8_t *n_fac_out,
    uint8_t *degs_out,       /* n_primes x 16 */
    int8_t *vand_sign_out
) {
    if (deg < 1 || deg > ADELIC_MAX_POLY_DEG || n_primes <= 0) return -1;
    int nt = adelic_clamp_threads(n_threads, n_primes);
    pthread_t *ths = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
    GaloisTask *tks = (GaloisTask *)malloc((size_t)nt * sizeof(GaloisTask));
    if (!ths || !tks) { free(ths); free(tks); return -2; }

    for (int t = 0; t < nt; ++t) {
        tks[t].tid = t; tks[t].n_threads = nt;
        tks[t].deg = deg; tks[t].f_coeffs = f_coeffs;
        tks[t].n_primes = n_primes; tks[t].primes = primes;
        tks[t].D_mod_p = D_mod_p; tks[t].check_primality = check_primality;
        tks[t].status_out = status_out; tks[t].n_fac_out = n_fac_out;
        tks[t].degs_out = degs_out; tks[t].vand_sign_out = vand_sign_out;
        if (nt == 1) galois_worker(&tks[0]);
        else pthread_create(&ths[t], NULL, galois_worker, &tks[t]);
    }
    if (nt > 1) {
        for (int t = 0; t < nt; ++t) pthread_join(ths[t], NULL);
    }
    free(ths); free(tks);
    return 0;
}

/* =========================================================================
 * Export 2: Fast C11 Complex Multiplicative Dirichlet Series Builder
 * Given local Euler polynomials P_p(T) = 1 - e_1 T + e_2 T^2 - ... + (-1)^r e_r T^r
 * expands exact complex a_1..a_{N_max} via linear sieve / multiplicative propagation.
 * ========================================================================= */
int adelic_build_complex_dirichlet(
    int N_max,
    int n_primes,
    const int32_t *primes,
    int deg,
    const double *e_re, /* n_primes x deg */
    const double *e_im, /* n_primes x deg */
    double *a_re,       /* N_max (0-indexed: a[n-1] = a_n) */
    double *a_im        /* N_max */
) {
    if (N_max <= 0 || deg < 1 || deg > 12) return -1;
    memset(a_re, 0, (size_t)N_max * sizeof(double));
    memset(a_im, 0, (size_t)N_max * sizeof(double));
    a_re[0] = 1.0;

    /* Smallest prime factor table + seen-prime validator */
    int32_t *spf = (int32_t *)calloc((size_t)(N_max + 1), sizeof(int32_t));
    uint8_t *seen = (uint8_t *)calloc((size_t)(N_max + 1), 1);
    if (!spf || !seen) { free(spf); free(seen); return -2; }
    for (int i = 2; i <= N_max; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            if ((int64_t)i * i <= N_max) {
                for (int j = i * i; j <= N_max; j += i) {
                    if (spf[j] == 0) spf[j] = i;
                }
            }
        }
    }

    /* Validate primality and uniqueness for all primes <= N_max before filling */
    for (int ip = 0; ip < n_primes; ++ip) {
        int p = primes[ip];
        if (p < 2) { free(spf); free(seen); return -3; }
        if (p <= N_max) {
            if (spf[p] != p) { free(spf); free(seen); return -3; } /* composite! */
            if (seen[p]) { free(spf); free(seen); return -4; }     /* duplicate! */
            seen[p] = 1;
        } else if (!is_prime_u64((uint64_t)p)) {
            free(spf); free(seen); return -3;
        }
    }
    free(seen);

    /* Compute prime powers a_{p^k} via recurrence:
     * a_{p^k} = sum_{j=1}^{min(k, deg)} (-1)^{j-1} e_j * a_{p^{k-j}} */
    double seq_re[64], seq_im[64];
    for (int ip = 0; ip < n_primes; ++ip) {
        int p = primes[ip];
        if (p < 2 || p > N_max) continue;
        const double *er = e_re + (size_t)ip * (size_t)deg;
        const double *ei = e_im + (size_t)ip * (size_t)deg;
        seq_re[0] = 1.0; seq_im[0] = 0.0;
        int64_t pk = p;
        int k = 1;
        while (pk <= N_max && k < 64) {
            double sr = 0.0, si = 0.0;
            int jmax = k < deg ? k : deg;
            for (int j = 1; j <= jmax; ++j) {
                double sgn = (j & 1) ? 1.0 : -1.0;
                double xr = er[j - 1], xi = ei[j - 1];
                double yr = seq_re[k - j], yi = seq_im[k - j];
                sr += sgn * (xr * yr - xi * yi);
                si += sgn * (xr * yi + xi * yr);
            }
            seq_re[k] = sr; seq_im[k] = si;
            a_re[pk - 1] = sr; a_im[pk - 1] = si;
            pk *= p;
            ++k;
        }
    }

    /* Multiplicative propagation for composite n = p^k * m with gcd(p, m) == 1 */
    for (int n = 2; n <= N_max; ++n) {
        int p = spf[n];
        int pk = p;
        int m = n / p;
        while (m % p == 0) { pk *= p; m /= p; }
        if (m == 1) continue; /* prime power already filled */
        double xr = a_re[pk - 1], xi = a_im[pk - 1];
        double yr = a_re[m - 1],  yi = a_im[m - 1];
        a_re[n - 1] = xr * yr - xi * yi;
        a_im[n - 1] = xr * yi + xi * yr;
    }

    free(spf);
    return 0;
}
