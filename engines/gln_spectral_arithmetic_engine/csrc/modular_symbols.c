/*
 * gln_spectral_arithmetic_engine v1.0.2 — modular_symbols.c (Pillar 1)
 * Universal Exact Classical Modular Symbols S_k(Gamma_0(N), chi) & Hecke Engine:
 *   - Arbitrary level N >= 1, arbitrary weight k >= 2 (even & odd!)
 *   - Arbitrary Dirichlet Nebentypus chi : (Z/NZ)^* -> F_P^* (trivial, quadratic, or cyclotomic!)
 *   - Exact Stein-Merel 2-term (S), 3-term (T), and star-involution (I) quotient mod 62-bit prime P
 *   - Exact boundary map delta -> cuspidal subspace S_k(Gamma_0(N), chi)
 *   - 28T bitwise-deterministic (1T == 12T == 28T) C11 Heilbronn-Merel Hecke operators T_p
 *     and fast parallel eigenvector eigenvalue extraction a_p(f) across thousands of primes!
 */
#include "common_sa.h"

/* Build P^1(Z/NZ) canonical reps + flat N*N lookup tables (p1_idx, p1_chi) with Nebentypus chi.
 * chi_table[u] (length N) holds chi(u) mod P for gcd(u, N) == 1 (and 0 otherwise).
 * Returns n_p1 (>= 1), or -1 on error. */
int sa_ms_build_p1(
    int N,
    uint64_t mod,
    const uint64_t *chi_table,
    int *reps_c,
    int *reps_d,
    int *p1_idx,
    uint64_t *p1_chi
) {
    if (N < 1 || !chi_table || !reps_c || !reps_d || !p1_idx || !p1_chi) return -1;
    int N2 = N * N;
    for (int i = 0; i < N2; ++i) {
        p1_idx[i] = -1;
        p1_chi[i] = 0ULL;
    }
    int *units = (int *)malloc((size_t)N * sizeof(int));
    if (!units) return -1;
    int n_u = 0;
    for (int u = 1; u <= N; ++u) {
        int um = u % N;
        if (sa_gcd_i64(um, N) == 1) units[n_u++] = um;
    }
    int n_p1 = 0;
    for (int c = 0; c < N; ++c) {
        for (int d = 0; d < N; ++d) {
            if (p1_idx[c * N + d] >= 0) continue;
            if (sa_gcd_i64(sa_gcd_i64(c, d), N) != 1) continue;
            int idx = n_p1++;
            reps_c[idx] = c;
            reps_d[idx] = d;
            for (int ui = 0; ui < n_u; ++ui) {
                int u = units[ui];
                int uc = (int)(((int64_t)u * c) % N);
                int ud = (int)(((int64_t)u * d) % N);
                p1_idx[uc * N + ud] = idx;
                p1_chi[uc * N + ud] = chi_table[u] % mod;
            }
        }
    }
    free(units);
    return n_p1;
}

/* Compute (k-1) x (k-1) polynomial action matrix M[j * w + i] = coeff of X^j Y^{m-j} in
 * (a X + b Y)^i (c X + d Y)^{m-i} mod `mod`, where m = k - 2, w = k - 1.
 * Note: matches Stein's right action (P | g)(X, Y) = P(aX + bY, cX + dY). */
static void poly_act_mat_mod(int m, int64_t a, int64_t b, int64_t c, int64_t d,
                             uint64_t mod, uint64_t ninv, uint64_t R_m, uint64_t R2_m,
                             uint64_t *out) {
    int w = m + 1;
    uint64_t am = sa_mont_mul((uint64_t)((a % (int64_t)mod + (int64_t)mod) % (int64_t)mod), R2_m, mod, ninv);
    uint64_t bm = sa_mont_mul((uint64_t)((b % (int64_t)mod + (int64_t)mod) % (int64_t)mod), R2_m, mod, ninv);
    uint64_t cm = sa_mont_mul((uint64_t)((c % (int64_t)mod + (int64_t)mod) % (int64_t)mod), R2_m, mod, ninv);
    uint64_t dm = sa_mont_mul((uint64_t)((d % (int64_t)mod + (int64_t)mod) % (int64_t)mod), R2_m, mod, ninv);

    /* Build powers P_ab[i][r] = coeff of X^r Y^{i-r} in (aX+bY)^i, and P_cd[j][s] in (cX+dY)^j (in Montgomery form) */
    uint64_t *pab = (uint64_t *)calloc((size_t)w * (size_t)w, sizeof(uint64_t));
    uint64_t *pcd = (uint64_t *)calloc((size_t)w * (size_t)w, sizeof(uint64_t));
    if (!pab || !pcd) abort();
    pab[0] = R_m;
    pcd[0] = R_m;
    for (int i = 1; i <= m; ++i) {
        for (int r = 0; r <= i; ++r) {
            uint64_t v1 = (r > 0) ? sa_mont_mul(pab[(i - 1) * w + (r - 1)], am, mod, ninv) : 0ULL;
            uint64_t v2 = (r < i) ? sa_mont_mul(pab[(i - 1) * w + r], bm, mod, ninv) : 0ULL;
            pab[i * w + r] = sa_addmod_u64(v1, v2, mod);
            uint64_t u1 = (r > 0) ? sa_mont_mul(pcd[(i - 1) * w + (r - 1)], cm, mod, ninv) : 0ULL;
            uint64_t u2 = (r < i) ? sa_mont_mul(pcd[(i - 1) * w + r], dm, mod, ninv) : 0ULL;
            pcd[i * w + r] = sa_addmod_u64(u1, u2, mod);
        }
    }
    memset(out, 0, (size_t)w * (size_t)w * sizeof(uint64_t));
    for (int i = 0; i <= m; ++i) {
        int mi = m - i;
        for (int r = 0; r <= i; ++r) {
            uint64_t pr = pab[i * w + r];
            if (!pr) continue;
            for (int s = 0; s <= mi; ++s) {
                uint64_t ps = pcd[mi * w + s];
                if (!ps) continue;
                int j = r + s;
                uint64_t prod = sa_mont_mul(pr, ps, mod, ninv); /* still in Mont form */
                out[j * w + i] = sa_addmod_u64(out[j * w + i], prod, mod);
            }
        }
    }
    /* Convert out from Montgomery form back to standard mod `mod` */
    for (int k = 0; k < w * w; ++k) {
        out[k] = sa_mont_mul(out[k], 1ULL, mod, ninv);
    }
    free(pab);
    free(pcd);
}

/* Sparse row structure for ultra-fast Manin relation elimination mod 62-bit prime P */
typedef struct {
    int *cols;
    uint64_t *vals;
    int len;
    int cap;
} ms_srow_t;

static void srow_free(ms_srow_t *r) {
    free(r->cols);
    free(r->vals);
    r->cols = NULL; r->vals = NULL; r->len = 0; r->cap = 0;
}

/* Build quotient M_k(Gamma_0(N), chi)^{sign} mod P in C11:
 *   sign = +1 (plus space), -1 (minus space), 0 (full space without I-relation).
 * Writes free_cols[0..dim-1], proj[n_sym * dim] (row-major: symbol idx -> dim coords mod P).
 * Returns dim (>= 0), or -1 on error. */
int sa_ms_build_quotient(
    int N,
    int k,
    int sign,
    uint64_t mod,
    int n_p1,
    const int *reps_c,
    const int *reps_d,
    const int *p1_idx,
    const uint64_t *p1_chi,
    int *free_cols_out,
    uint64_t *proj_out
) {
    if (N < 1 || k < 2 || n_p1 < 1 || !sa_is_prime_u64(mod)) return -1;
    int m = k - 2;
    int w = k - 1;
    int n_sym = w * n_p1;
    uint64_t ninv = sa_mont_ninv(mod);
    uint64_t R_m  = sa_mont_R(mod);
    uint64_t R2_m = sa_mont_R2(mod);

    uint64_t *pS  = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    uint64_t *pT  = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    uint64_t *pT2 = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    uint64_t *pI  = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    if (!pS || !pT || !pT2 || !pI) abort();

    poly_act_mat_mod(m,  0, -1,  1,  0, mod, ninv, R_m, R2_m, pS);
    poly_act_mat_mod(m,  0, -1,  1, -1, mod, ninv, R_m, R2_m, pT);
    poly_act_mat_mod(m, -1,  1, -1,  0, mod, ninv, R_m, R2_m, pT2);
    poly_act_mat_mod(m, -1,  0,  0,  1, mod, ninv, R_m, R2_m, pI);

    ms_srow_t *pivots = (ms_srow_t *)calloc((size_t)n_sym, sizeof(ms_srow_t));
    uint64_t *acc = (uint64_t *)calloc((size_t)n_sym, sizeof(uint64_t));
    int *touched = (int *)malloc((size_t)n_sym * sizeof(int));
    uint8_t *in_t = (uint8_t *)calloc((size_t)n_sym, sizeof(uint8_t));
    if (!pivots || !acc || !touched || !in_t) abort();

    /* Helper macro to add a dense-touched row into sparse Gaussian elimination (pivots indexed by min col) */
    int n_t = 0;
    #define ADD_TERM(col, val_u) do { \
        uint64_t _v = (val_u) % mod; \
        if (_v) { \
            if (!in_t[(col)]) { in_t[(col)] = 1; touched[n_t++] = (col); } \
            acc[(col)] = sa_addmod_u64(acc[(col)], _v, mod); \
        } \
    } while (0)

    /* Flush current row in acc/touched into pivots */
    #define FLUSH_ROW() do { \
        while (n_t > 0) { \
            int c0 = n_sym; \
            int nz = 0; \
            for (int _q = 0; _q < n_t; ++_q) { \
                int _col = touched[_q]; \
                if (acc[_col] != 0ULL) { \
                    touched[nz++] = _col; \
                    if (_col < c0) c0 = _col; \
                } else { \
                    in_t[_col] = 0; \
                } \
            } \
            n_t = nz; \
            if (n_t == 0) break; \
            if (pivots[c0].len > 0) { \
                uint64_t fac = acc[c0]; \
                uint64_t fac_m = sa_mont_mul(fac, R2_m, mod, ninv); \
                const ms_srow_t *pr = &pivots[c0]; \
                for (int _q = 0; _q < pr->len; ++_q) { \
                    int _pc = pr->cols[_q]; \
                    uint64_t _sub = sa_mont_mul(fac_m, pr->vals[_q], mod, ninv); \
                    if (!in_t[_pc]) { in_t[_pc] = 1; touched[n_t++] = _pc; } \
                    acc[_pc] = sa_submod_u64(acc[_pc], _sub, mod); \
                } \
            } else { \
                uint64_t inv = sa_invmod_u64(acc[c0], mod); \
                uint64_t inv_m = sa_mont_mul(inv, R2_m, mod, ninv); \
                pivots[c0].len = n_t; \
                pivots[c0].cap = n_t; \
                pivots[c0].cols = (int *)malloc((size_t)n_t * sizeof(int)); \
                pivots[c0].vals = (uint64_t *)malloc((size_t)n_t * sizeof(uint64_t)); \
                if (!pivots[c0].cols || !pivots[c0].vals) abort(); \
                for (int _q = 0; _q < n_t; ++_q) { \
                    int _col = touched[_q]; \
                    pivots[c0].cols[_q] = _col; \
                    pivots[c0].vals[_q] = sa_mont_mul(acc[_col], inv_m, mod, ninv); \
                    acc[_col] = 0ULL; \
                    in_t[_col] = 0; \
                } \
                n_t = 0; \
                break; \
            } \
        } \
    } while (0)

    for (int u = 0; u < n_p1; ++u) {
        int c = reps_c[u], d = reps_d[u];
        int cS = d % N, dS = (N - (c % N)) % N;
        int uS = p1_idx[cS * N + dS];
        uint64_t chiS = p1_chi[cS * N + dS];

        int cT = d % N, dT = (2 * N - c - d) % N;
        int uT = p1_idx[cT * N + dT];
        uint64_t chiT = p1_chi[cT * N + dT];

        int cT2 = (2 * N - c - d) % N, dT2 = c % N;
        int uT2 = p1_idx[cT2 * N + dT2];
        uint64_t chiT2 = p1_chi[cT2 * N + dT2];

        int cI = (N - (c % N)) % N, dI = d % N;
        int uI = p1_idx[cI * N + dI];
        uint64_t chiI = p1_chi[cI * N + dI];

        for (int i = 0; i < w; ++i) {
            int idx0 = u * w + i;
            /* 1) S-relation: x + x|S = 0 */
            ADD_TERM(idx0, 1ULL);
            for (int j = 0; j < w; ++j) {
                uint64_t co = pS[j * w + i];
                if (co) ADD_TERM(uS * w + j, sa_mulmod_u64(co, chiS, mod));
            }
            FLUSH_ROW();

            /* 2) T-relation: x + x|T + x|T^2 = 0 */
            ADD_TERM(idx0, 1ULL);
            for (int j = 0; j < w; ++j) {
                uint64_t co1 = pT[j * w + i];
                if (co1) ADD_TERM(uT * w + j, sa_mulmod_u64(co1, chiT, mod));
                uint64_t co2 = pT2[j * w + i];
                if (co2) ADD_TERM(uT2 * w + j, sa_mulmod_u64(co2, chiT2, mod));
            }
            FLUSH_ROW();

            /* 3) Star-involution relation: x - sign * (x|I) = 0 (when sign != 0) */
            if (sign != 0) {
                ADD_TERM(idx0, 1ULL);
                for (int j = 0; j < w; ++j) {
                    uint64_t co = pI[j * w + i];
                    if (co) {
                        uint64_t v = sa_mulmod_u64(co, chiI, mod);
                        if (sign > 0) v = (v == 0ULL) ? 0ULL : (mod - v);
                        ADD_TERM(uI * w + j, v);
                    }
                }
                FLUSH_ROW();
            }
        }
    }

    #undef ADD_TERM
    #undef FLUSH_ROW

    int dim = 0;
    for (int col = 0; col < n_sym; ++col) {
        if (pivots[col].len == 0) {
            free_cols_out[dim++] = col;
        }
    }
    if (dim > 0) {
        memset(proj_out, 0, (size_t)n_sym * (size_t)dim * sizeof(uint64_t));
        for (int fi = 0; fi < dim; ++fi) {
            proj_out[(size_t)free_cols_out[fi] * (size_t)dim + (size_t)fi] = 1ULL;
        }
        /* Back-substitute from c0 = n_sym - 1 down to 0 */
        for (int c0 = n_sym - 1; c0 >= 0; --c0) {
            if (pivots[c0].len == 0) continue;
            uint64_t *dst = &proj_out[(size_t)c0 * (size_t)dim];
            const ms_srow_t *pr = &pivots[c0];
            for (int q = 0; q < pr->len; ++q) {
                int pc = pr->cols[q];
                if (pc == c0) continue;
                uint64_t pv_m = sa_mont_mul(pr->vals[q], R2_m, mod, ninv);
                const uint64_t *src = &proj_out[(size_t)pc * (size_t)dim];
                for (int j = 0; j < dim; ++j) {
                    if (src[j]) {
                        uint64_t sub = sa_mont_mul(pv_m, src[j], mod, ninv);
                        dst[j] = sa_submod_u64(dst[j], sub, mod);
                    }
                }
            }
        }
    }

    for (int col = 0; col < n_sym; ++col) srow_free(&pivots[col]);
    free(pivots); free(acc); free(touched); free(in_t);
    free(pS); free(pT); free(pT2); free(pI);
    return dim;
}

/* Generate Heilbronn-Merel matrices of determinant p into dynamic flat array (4*count ints). */
static int generate_heilbronn_merel(int p, int **mats_out) {
    int cap = 16 * p + 64;
    int *mats = (int *)malloc((size_t)cap * 4 * sizeof(int));
    if (!mats) abort();
    int cnt = 0;
    #define PUSH_MAT(A, B, C, D) do { \
        if (cnt >= cap) { \
            cap *= 2; \
            mats = (int *)realloc(mats, (size_t)cap * 4 * sizeof(int)); \
            if (!mats) abort(); \
        } \
        mats[4 * cnt + 0] = (A); mats[4 * cnt + 1] = (B); \
        mats[4 * cnt + 2] = (C); mats[4 * cnt + 3] = (D); \
        cnt++; \
    } while (0)

    /* a in {1, p}, d = p/a, c in [0, d-1] */
    PUSH_MAT(p, 0, 0, 1);
    for (int c = 0; c < p; ++c) PUSH_MAT(1, 0, c, p);
    for (int b = 1; b < p; ++b) {
        PUSH_MAT(p, b, 0, 1);
        for (int s = 1; s < p; ++s) {
            int rem = p - b * s;
            if (rem <= 0) break;
            for (int r = 1; r * r <= rem; ++r) {
                if (rem % r == 0) {
                    int d1 = rem / r;
                    int c1 = d1 - s;
                    if (c1 >= 1) PUSH_MAT(b + r, b, c1, d1);
                    int r2 = rem / r;
                    if (r2 != r) {
                        int d2 = rem / r2;
                        int c2 = d2 - s;
                        if (c2 >= 1) PUSH_MAT(b + r2, b, c2, d2);
                    }
                }
            }
        }
    }
    #undef PUSH_MAT
    *mats_out = mats;
    return cnt;
}

/* Compute dense dim x dim Hecke matrix T_p mod P (parallelized across columns fi = 0..dim-1, bitwise 1T==nT!) */
typedef struct {
    int N;
    int m;
    int w;
    int dim;
    uint64_t mod;
    uint64_t ninv;
    uint64_t R_m;
    uint64_t R2_m;
    int n_mats;
    const int *mats;
    const uint64_t *poly_mats; /* n_mats * w * w (standard mod P) */
    const int *reps_c;
    const int *reps_d;
    const int *p1_idx;
    const uint64_t *p1_chi;
    const int *free_cols;
    const uint64_t *proj;
    uint64_t *H_out; /* dim x dim, column fi written at H_out[r * dim + fi] */
} ms_hecke_mat_ctx_t;

static void ms_hecke_mat_worker(int start, int end, int tid, void *vctx) {
    (void)tid;
    ms_hecke_mat_ctx_t *c = (ms_hecke_mat_ctx_t *)vctx;
    int N = c->N, w = c->w, dim = c->dim;
    uint64_t mod = c->mod, ninv = c->ninv, R2_m = c->R2_m;
    uint64_t *acc = (uint64_t *)malloc((size_t)dim * sizeof(uint64_t));
    if (!acc) abort();

    for (int fi = start; fi < end; ++fi) {
        int fc = c->free_cols[fi];
        int u_idx = fc / w;
        int i_sym = fc % w;
        int c0 = c->reps_c[u_idx];
        int d0 = c->reps_d[u_idx];
        memset(acc, 0, (size_t)dim * sizeof(uint64_t));

        for (int mi = 0; mi < c->n_mats; ++mi) {
            int ma = c->mats[4 * mi + 0];
            int mb = c->mats[4 * mi + 1];
            int mc = c->mats[4 * mi + 2];
            int md = c->mats[4 * mi + 3];
            int nc = (int)(((int64_t)c0 * ma + (int64_t)d0 * mc) % N);
            int nd = (int)(((int64_t)c0 * mb + (int64_t)d0 * md) % N);
            int nu = c->p1_idx[nc * N + nd];
            uint64_t nchi = c->p1_chi[nc * N + nd];
            const uint64_t *pm = &c->poly_mats[(size_t)mi * (size_t)w * (size_t)w];
            size_t base_sym = (size_t)nu * (size_t)w;
            for (int j = 0; j < w; ++j) {
                uint64_t co = pm[j * w + i_sym];
                if (!co) continue;
                uint64_t coeff = sa_mulmod_u64(co, nchi, mod);
                if (!coeff) continue;
                uint64_t coeff_m = sa_mont_mul(coeff, R2_m, mod, ninv);
                const uint64_t *prow = &c->proj[(base_sym + (size_t)j) * (size_t)dim];
                for (int r = 0; r < dim; ++r) {
                    if (prow[r]) {
                        acc[r] = sa_addmod_u64(acc[r], sa_mont_mul(coeff_m, prow[r], mod, ninv), mod);
                    }
                }
            }
        }
        for (int r = 0; r < dim; ++r) {
            c->H_out[(size_t)r * (size_t)dim + (size_t)fi] = acc[r];
        }
    }
    free(acc);
}

int sa_ms_hecke_matrix(
    int N,
    int k,
    int p,
    uint64_t mod,
    int dim,
    const int *reps_c,
    const int *reps_d,
    const int *p1_idx,
    const uint64_t *p1_chi,
    const int *free_cols,
    const uint64_t *proj,
    uint64_t *H_out,
    int n_threads
) {
    if (p < 2 || !sa_is_prime_u64((uint64_t)p) || (N % p == 0) || dim <= 0) return -1;
    int m = k - 2, w = k - 1;
    uint64_t ninv = sa_mont_ninv(mod);
    uint64_t R_m  = sa_mont_R(mod);
    uint64_t R2_m = sa_mont_R2(mod);

    int *mats = NULL;
    int n_mats = generate_heilbronn_merel(p, &mats);
    uint64_t *poly_mats = (uint64_t *)malloc((size_t)n_mats * (size_t)w * (size_t)w * sizeof(uint64_t));
    if (!poly_mats) abort();
    for (int mi = 0; mi < n_mats; ++mi) {
        poly_act_mat_mod(m, mats[4*mi], mats[4*mi+1], mats[4*mi+2], mats[4*mi+3],
                         mod, ninv, R_m, R2_m, &poly_mats[(size_t)mi * (size_t)w * (size_t)w]);
    }
    ms_hecke_mat_ctx_t ctx = {
        N, m, w, dim, mod, ninv, R_m, R2_m, n_mats, mats, poly_mats,
        reps_c, reps_d, p1_idx, p1_chi, free_cols, proj, H_out
    };
    sa_parallel_for(dim, n_threads, ms_hecke_mat_worker, &ctx);
    free(mats);
    free(poly_mats);
    return 0;
}

/* Ultra-fast parallel multi-prime eigenvalue / eigenvector-projection evaluator!
 * Given a batch of `n_vecs` vectors (e.g. basis of a Galois-irreducible eigenspace of degree d,
 * or d=1 rational eigenvector!) specified via:
 *   - Sparse nonzero entries of right vectors v_b (stored as nz_c[0..n_nz-1], nz_d, nz_i, nz_v[b, idx])
 *   - Dual projection rows w_row[b, sym_idx] (the piv_i rows of `proj`!)
 * Computes for EVERY prime p in primes[0..n_primes-1] (in parallel across primes, 1T == nT bitwise!)
 * the d x d projected matrix A_p[b_out, b_in] = <w_{b_out}, T_p v_{b_in}> mod P!
 * For rational newforms (d=1), a_p = A_p[0,0] * inv(v[piv_i]) mod P!
 * For degree-d irrational newforms, A_p * V_piv^{-1} gives the EXACT d x d action of T_p on K_f (trace, charpoly, embeddings)! */
typedef struct {
    int N;
    int m;
    int w;
    int n_p1;
    uint64_t mod;
    uint64_t ninv;
    uint64_t R_m;
    uint64_t R2_m;
    int n_vecs;
    int n_dual;
    int n_nz;
    const int *nz_c;
    const int *nz_d;
    const int *nz_i;
    const uint64_t *nz_vals;   /* n_vecs * n_nz (row-major) */
    const uint64_t *dual_rows; /* n_dual * (n_p1 * w) (row-major) */
    const int *p1_idx;
    const uint64_t *p1_chi;
    int n_primes;
    const int *primes;
    uint64_t *out_mats; /* n_primes * n_dual * n_vecs */
} ms_eigen_batch_ctx_t;

static void ms_eigen_batch_worker(int tid, int stride, int n_total, void *vctx) {
    ms_eigen_batch_ctx_t *c = (ms_eigen_batch_ctx_t *)vctx;
    int N = c->N, m = c->m, w = c->w;
    int n_sym = c->n_p1 * w;
    int n_vecs = c->n_vecs, n_dual = c->n_dual, n_nz = c->n_nz;
    uint64_t mod = c->mod, ninv = c->ninv, R_m = c->R_m, R2_m = c->R2_m;

    uint64_t *pm = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    /* sym_acc[j * n_dual + bd] accumulates dual_rows[bd, nu*w + j] weighted by poly*chi per nz entry */
    uint64_t *loc = (uint64_t *)malloc((size_t)n_dual * (size_t)n_vecs * sizeof(uint64_t));
    uint64_t *d_sum = (uint64_t *)malloc((size_t)n_dual * sizeof(uint64_t));
    if (!pm || !loc || !d_sum) abort();

    for (int pi = tid; pi < n_total; pi += stride) {
        int p = c->primes[pi];
        uint64_t *dst = &c->out_mats[(size_t)pi * (size_t)n_dual * (size_t)n_vecs];
        if (p < 2 || !sa_is_prime_u64((uint64_t)p) || (N % p == 0)) {
            for (int q = 0; q < n_dual * n_vecs; ++q) dst[q] = UINT64_MAX;
            continue;
        }
        int *mats = NULL;
        int n_mats = generate_heilbronn_merel(p, &mats);
        memset(loc, 0, (size_t)n_dual * (size_t)n_vecs * sizeof(uint64_t));

        /* Precompute polynomial matrices for all Heilbronn matrices of prime p once per prime! */
        uint64_t *all_pm = (uint64_t *)malloc((size_t)n_mats * (size_t)w * (size_t)w * sizeof(uint64_t));
        if (!all_pm) abort();
        for (int mi = 0; mi < n_mats; ++mi) {
            poly_act_mat_mod(m, mats[4*mi], mats[4*mi+1], mats[4*mi+2], mats[4*mi+3],
                             mod, ninv, R_m, R2_m, &all_pm[(size_t)mi * (size_t)w * (size_t)w]);
        }

        for (int zi = 0; zi < n_nz; ++zi) {
            int c0 = c->nz_c[zi];
            int d0 = c->nz_d[zi];
            int i_sym = c->nz_i[zi];
            memset(d_sum, 0, (size_t)n_dual * sizeof(uint64_t));

            for (int mi = 0; mi < n_mats; ++mi) {
                int nc = (int)(((int64_t)c0 * mats[4*mi] + (int64_t)d0 * mats[4*mi+2]) % N);
                int nd = (int)(((int64_t)c0 * mats[4*mi+1] + (int64_t)d0 * mats[4*mi+3]) % N);
                int nu = c->p1_idx[nc * N + nd];
                uint64_t nchi = c->p1_chi[nc * N + nd];
                const uint64_t *pmi = &all_pm[(size_t)mi * (size_t)w * (size_t)w];
                size_t base = (size_t)nu * (size_t)w;
                for (int j = 0; j < w; ++j) {
                    uint64_t co = pmi[j * w + i_sym];
                    if (!co) continue;
                    uint64_t cf = sa_mulmod_u64(co, nchi, mod);
                    if (!cf) continue;
                    uint64_t cf_m = sa_mont_mul(cf, R2_m, mod, ninv);
                    size_t sym = base + (size_t)j;
                    for (int bd = 0; bd < n_dual; ++bd) {
                        uint64_t wv = c->dual_rows[(size_t)bd * (size_t)n_sym + sym];
                        if (wv) {
                            d_sum[bd] = sa_addmod_u64(d_sum[bd], sa_mont_mul(cf_m, wv, mod, ninv), mod);
                        }
                    }
                }
            }
            for (int bv = 0; bv < n_vecs; ++bv) {
                uint64_t vv = c->nz_vals[(size_t)bv * (size_t)n_nz + (size_t)zi];
                if (!vv) continue;
                uint64_t vv_m = sa_mont_mul(vv, R2_m, mod, ninv);
                for (int bd = 0; bd < n_dual; ++bd) {
                    if (d_sum[bd]) {
                        size_t pos = (size_t)bd * (size_t)n_vecs + (size_t)bv;
                        loc[pos] = sa_addmod_u64(loc[pos], sa_mont_mul(vv_m, d_sum[bd], mod, ninv), mod);
                    }
                }
            }
        }
        memcpy(dst, loc, (size_t)n_dual * (size_t)n_vecs * sizeof(uint64_t));
        free(all_pm);
        free(mats);
    }
    free(pm);
    free(loc);
    free(d_sum);
}

int sa_ms_eigen_primes_batch(
    int N,
    int k,
    uint64_t mod,
    int n_p1,
    int n_vecs,
    int n_dual,
    int n_nz,
    const int *nz_c,
    const int *nz_d,
    const int *nz_i,
    const uint64_t *nz_vals,
    const uint64_t *dual_rows,
    const int *p1_idx,
    const uint64_t *p1_chi,
    int n_primes,
    const int *primes,
    uint64_t *out_mats,
    int n_threads
) {
    if (N < 1 || k < 2 || n_p1 < 1 || n_vecs < 1 || n_dual < 1 || n_primes < 1) return -1;
    uint64_t ninv = sa_mont_ninv(mod);
    uint64_t R_m  = sa_mont_R(mod);
    uint64_t R2_m = sa_mont_R2(mod);
    ms_eigen_batch_ctx_t ctx = {
        N, k - 2, k - 1, n_p1, mod, ninv, R_m, R2_m,
        n_vecs, n_dual, n_nz, nz_c, nz_d, nz_i, nz_vals, dual_rows,
        p1_idx, p1_chi, n_primes, primes, out_mats
    };
    sa_parallel_for_cyclic(n_primes, n_threads, ms_eigen_batch_worker, &ctx);
    return 0;
}

/* Exact continued-fraction expansion of modular symbol P(X,Y) * {a/c, b/d} into Manin symbols!
 * Uses Euclidean algorithm on (a/c) and (b/d) -> converts ANY {r1, r2} into a sum of unimodular paths
 * g_t * {0, inf}, giving 100% exact Atkin-Lehner W_Q for ALL Q || N and ALL weights k >= 2! */
static void add_unimodular_path(
    int64_t p_num, int64_t q_den, int sign_path,
    int N, int m, int w, int dim, uint64_t mod, uint64_t ninv, uint64_t R_m, uint64_t R2_m,
    const uint64_t *P_vec, /* length w: coeffs of P(X, Y) in standard mod P */
    const int *p1_idx, const uint64_t *p1_chi, const uint64_t *proj,
    uint64_t *acc_dim
) {
    /* Express {0, p_num / q_den} as sum of unimodular symbols {p_{i-1}/q_{i-1}, p_i/q_i} via convergents! */
    if (q_den == 0) return; /* {0, inf} = -({inf, 0}) handled directly if needed */
    int64_t g = sa_gcd_i64(p_num, q_den);
    p_num /= g; q_den /= g;
    if (q_den < 0) { p_num = -p_num; q_den = -q_den; }

    /* Build continued fraction convergents starting from p_{-1}/q_{-1} = 1/0 (inf), p_0/q_0 = floor/1 */
    int64_t ps[128], qs[128];
    int len = 0;
    /* Standard path {inf, p_num/q_den}: we want {0, p_num/q_den} = {0, inf} + {inf, p_num/q_den}.
     * Better: build convergents of p_num/q_den: p_{-2}=0, q_{-2}=1; p_{-1}=1, q_{-1}=0.
     * Then successive pairs (p_{j-1}/q_{j-1}, p_j/q_j) satisfy p_{j-1}*q_j - p_j*q_{j-1} = (-1)^j,
     * and start at p_{-2}/q_{-2} = 0/1 and end at p_num/q_den! */
    ps[0] = 0; qs[0] = 1;
    ps[1] = 1; qs[1] = 0;
    len = 2;
    int64_t num = p_num, den = q_den;
    while (den != 0 && len < 126) {
        int64_t a_cf = num / den;
        int64_t rem = num - a_cf * den;
        if (rem < 0) { a_cf -= 1; rem += den; }
        ps[len] = a_cf * ps[len - 1] + ps[len - 2];
        qs[len] = a_cf * qs[len - 1] + qs[len - 2];
        len++;
        num = den;
        den = rem;
    }
    uint64_t *pm = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    if (!pm) abort();
    /* Sum over unimodular steps j = 1 .. len-1: {ps[j-1]/qs[j-1], ps[j]/qs[j]}
     * Note for j=1: {0/1, 1/0} = {0, inf}.
     * Let det_j = ps[j-1]*qs[j] - ps[j]*qs[j-1] = (-1)^j.
     * Wait: M = [[ps[j], ps[j-1]], [qs[j], qs[j-1]]] maps {0, inf} -> {ps[j-1]/qs[j-1], ps[j]/qs[j]}
     * and has det(M) = ps[j]*qs[j-1] - ps[j-1]*qs[j] = -det_j = (-1)^{j+1}!
     * If det(M) == -1, negate col 0 -> M_sl2 = [[-ps[j], ps[j-1]], [-qs[j], qs[j-1]]] still maps {0,inf} -> same cusps, det=+1! */
    for (int j = 1; j < len; ++j) {
        int64_t ma = ps[j], mb = ps[j - 1], mc = qs[j], md = qs[j - 1];
        int64_t det = ma * md - mb * mc;
        if (det == -1) { ma = -ma; mc = -mc; }
        /* Now M_sl2 = [[ma, mb], [mc, md]] in SL_2(Z) maps {0, inf} -> {ps[j-1]/qs[j-1], ps[j]/qs[j]}.
         * The modular symbol P(X, Y) {M_sl2(0), M_sl2(inf)} = [(P | M_sl2), (mc mod N, md mod N)]!
         * WAIT: check right action: (P | g) g^{-1} {g(0), g(inf)} -> in Manin correspondence (Stein Prop 8.3):
         *   [Q, g] := g * (Q {0, inf}) = (Q | g^{-1}) {g(0), g(inf)}!
         *   Therefore P {g(0), g(inf)} = [P | g, g]!! YES! Because (P | g) | g^{-1} = P! */
        int cm = (int)((mc % N + N) % N);
        int dm = (int)((md % N + N) % N);
        int nu = p1_idx[cm * N + dm];
        uint64_t nchi = p1_chi[cm * N + dm];
        if (sign_path < 0 && nchi != 0ULL) nchi = mod - nchi;
        poly_act_mat_mod(m, ma, mb, mc, md, mod, ninv, R_m, R2_m, pm);
        size_t base = (size_t)nu * (size_t)w;
        for (int r = 0; r < w; ++r) {
            uint64_t q_r = 0ULL;
            for (int ii = 0; ii < w; ++ii) {
                if (P_vec[ii] && pm[r * w + ii]) {
                    q_r = sa_addmod_u64(q_r, sa_mulmod_u64(pm[r * w + ii], P_vec[ii], mod), mod);
                }
            }
            if (!q_r) continue;
            uint64_t cf = sa_mulmod_u64(q_r, nchi, mod);
            if (!cf) continue;
            uint64_t cf_m = sa_mont_mul(cf, R2_m, mod, ninv);
            const uint64_t *prow = &proj[(base + (size_t)r) * (size_t)dim];
            for (int d_i = 0; d_i < dim; ++d_i) {
                if (prow[d_i]) {
                    acc_dim[d_i] = sa_addmod_u64(acc_dim[d_i], sa_mont_mul(cf_m, prow[d_i], mod, ninv), mod);
                }
            }
        }
    }
    free(pm);
}

/* Exact Atkin-Lehner W_Q matrix (for Q || N) via unimodular continued fractions! */
int sa_ms_atkin_lehner_exact(
    int N,
    int k,
    int Q,
    uint64_t mod,
    int dim,
    const int *reps_c,
    const int *reps_d,
    const int *p1_idx,
    const uint64_t *p1_chi,
    const int *free_cols,
    const uint64_t *proj,
    uint64_t *W_out
) {
    if (Q < 1 || N % Q != 0 || sa_gcd_i64(Q, N / Q) != 1 || dim <= 0) return -1;
    int M_div = N / Q;
    /* Choose W_Q = [[Q*x, y], [N*z, Q*w]] with det = Q (x=1, z=1) */
    int64_t w_al = (M_div == 1) ? 1 : (int64_t)sa_invmod_u64((uint64_t)Q, (uint64_t)M_div);
    int64_t y_al = (Q * w_al - 1) / M_div;
    int64_t Wa = Q, Wb = y_al, Wc = N, Wd = Q * w_al;
    if (Wa * Wd - Wb * Wc != (int64_t)Q) return -2;
    /* Adjugate W_Q^* = [[Wd, -Wb], [-Wc, Wa]] satisfies W_Q * W_Q^* = Q * I */

    int m = k - 2, w = k - 1;
    uint64_t ninv = sa_mont_ninv(mod);
    uint64_t R_m  = sa_mont_R(mod);
    uint64_t R2_m = sa_mont_R2(mod);
    uint64_t *pm = (uint64_t *)malloc((size_t)w * (size_t)w * sizeof(uint64_t));
    uint64_t *P_vec = (uint64_t *)malloc((size_t)w * sizeof(uint64_t));
    uint64_t *acc = (uint64_t *)malloc((size_t)dim * sizeof(uint64_t));
    if (!pm || !P_vec || !acc) abort();

    memset(W_out, 0, (size_t)dim * (size_t)dim * sizeof(uint64_t));
    for (int fi = 0; fi < dim; ++fi) {
        int fc = free_cols[fi];
        int u_idx = fc / w;
        int i_sym = fc % w;
        int64_t c0 = reps_c[u_idx], d0 = reps_d[u_idx];
        /* Lift (c0, d0) mod N to g = [[a0, b0], [c0_l, d0_l]] in SL_2(Z) with (c0_l, d0_l) == (c0, d0) mod N! */
        int64_t cL = c0, dL = d0;
        while (sa_gcd_i64(cL, dL) != 1) dL += N;
        /* Extended gcd: a0*dL - b0*cL = 1 */
        int64_t x0 = 0, y0 = 0;
        {
            int64_t old_r = dL, r = cL;
            int64_t old_s = 1, s = 0;
            int64_t old_t = 0, t = 1;
            while (r != 0) {
                int64_t q = old_r / r;
                int64_t tmp = old_r - q * r; old_r = r; r = tmp;
                tmp = old_s - q * s; old_s = s; s = tmp;
                tmp = old_t - q * t; old_t = t; t = tmp;
            }
            if (old_r < 0) { old_s = -old_s; old_t = -old_t; }
            x0 = old_s; y0 = -old_t; /* x0*dL - y0*cL = 1 */
        }
        int64_t a0 = x0, b0 = y0;
        /* Manin symbol [X^i Y^{m-i}, g] = (X^i Y^{m-i} | g^{-1}) {g(0), g(inf)}.
         * Apply W_Q on the left: W_Q * (g * (X^i Y^{m-i} {0, inf})) = (X^i Y^{m-i} | (W_Q g)^*) {W_Q g(0), W_Q g(inf)}!
         * Compute M = W_Q * g: */
        int64_t Ma = Wa * a0 + Wb * cL;
        int64_t Mb = Wa * b0 + Wb * dL;
        int64_t Mc = Wc * a0 + Wd * cL;
        int64_t Md = Wc * b0 + Wd * dL;
        /* Adjugate M^* = [[Md, -Mb], [-Mc, Ma]] (det = Q): P(X,Y) = (X^i Y^{m-i}) | M^* */
        poly_act_mat_mod(m, Md, -Mb, -Mc, Ma, mod, ninv, R_m, R2_m, pm);
        for (int r = 0; r < w; ++r) P_vec[r] = pm[r * w + i_sym];

        /* {M(0), M(inf)} = {Mb/Md, Ma/Mc} = {0, Ma/Mc} - {0, Mb/Md}!
         * Note: if Mc == 0 (i.e. Ma/Mc = inf), {0, inf} = [P, I]! */
        memset(acc, 0, (size_t)dim * sizeof(uint64_t));
        if (Mc == 0) {
            /* + P {0, inf} = + [P, (0, 1)] */
            int nu = p1_idx[0 * N + (1 % N)];
            uint64_t nchi = p1_chi[0 * N + (1 % N)];
            size_t base = (size_t)nu * (size_t)w;
            for (int r = 0; r < w; ++r) {
                uint64_t cf = sa_mulmod_u64(P_vec[r], nchi, mod);
                if (!cf) continue;
                uint64_t cf_m = sa_mont_mul(cf, R2_m, mod, ninv);
                const uint64_t *prow = &proj[(base + (size_t)r) * (size_t)dim];
                for (int di = 0; di < dim; ++di)
                    if (prow[di]) acc[di] = sa_addmod_u64(acc[di], sa_mont_mul(cf_m, prow[di], mod, ninv), mod);
            }
        } else {
            add_unimodular_path(Ma, Mc, +1, N, m, w, dim, mod, ninv, R_m, R2_m, P_vec, p1_idx, p1_chi, proj, acc);
        }
        if (Md == 0) {
            int nu = p1_idx[0 * N + (1 % N)];
            uint64_t nchi = p1_chi[0 * N + (1 % N)];
            if (nchi) nchi = mod - nchi;
            size_t base = (size_t)nu * (size_t)w;
            for (int r = 0; r < w; ++r) {
                uint64_t cf = sa_mulmod_u64(P_vec[r], nchi, mod);
                if (!cf) continue;
                uint64_t cf_m = sa_mont_mul(cf, R2_m, mod, ninv);
                const uint64_t *prow = &proj[(base + (size_t)r) * (size_t)dim];
                for (int di = 0; di < dim; ++di)
                    if (prow[di]) acc[di] = sa_addmod_u64(acc[di], sa_mont_mul(cf_m, prow[di], mod, ninv), mod);
            }
        } else {
            add_unimodular_path(Mb, Md, -1, N, m, w, dim, mod, ninv, R_m, R2_m, P_vec, p1_idx, p1_chi, proj, acc);
        }
        for (int r = 0; r < dim; ++r) W_out[(size_t)r * (size_t)dim + (size_t)fi] = acc[r];
    }
    free(pm); free(P_vec); free(acc);
    return 0;
}
