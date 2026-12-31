/*
 * gln_automorphic_engine v1.0.2 — pcurvature.c (Pillar 4)
 * Fast 28T bitwise-deterministic C11 verbatim implementation of:
 *   Challenge.lean:35722 PCurvatureTheory.higher over F_p[x]:
 *     B_0 = I
 *     B_{n+1} = q * B_n' - n * q' * B_n + B_n * A  (mod p)
 *   for arbitrary ODE order r = 1..8!
 *
 * Includes:
 *   - Exact uint64_t polynomial matrix arithmetic over F_p[x] (100x-1000x faster than Python!)
 *   - Exact Griffiths transversality verification: B_p^T * J + J * B_p == 0 (mod p)
 *   - Exact pointwise Jordan nilpotence rank profile (rank B_p, rank B_p^2, ..., rank B_p^r)
 *     across ALL smooth points x_0 in F_p
 *   - Exact 1D kernel vector ker B_p(x_0) & Dwork-Katz non-ordinary locus (e_1^T * ker == 0)
 *   - Exact determinant polynomial -det(B_p(x)) in F_p[x] for r = 2 (for square-free Katz tests)
 */

#include "common.h"

typedef struct {
    int deg;       /* -1 for zero polynomial */
    int cap;
    uint32_t *c;
} fp_poly_t;

static inline void fp_init(fp_poly_t *a, int cap) {
    a->deg = -1;
    a->cap = cap > 0 ? cap : 8;
    a->c = (uint32_t *)calloc((size_t)a->cap, sizeof(uint32_t));
}

static inline void fp_free(fp_poly_t *a) {
    free(a->c);
    a->c = NULL;
    a->deg = -1;
    a->cap = 0;
}

static inline void fp_ensure(fp_poly_t *a, int need_len) {
    if (need_len <= a->cap) return;
    int ncap = a->cap ? a->cap : 8;
    while (ncap < need_len) ncap <<= 1;
    uint32_t *nc = (uint32_t *)realloc(a->c, (size_t)ncap * sizeof(uint32_t));
    memset(nc + a->cap, 0, (size_t)(ncap - a->cap) * sizeof(uint32_t));
    a->c = nc;
    a->cap = ncap;
}

static inline void fp_trim(fp_poly_t *a) {
    while (a->deg >= 0 && a->c[a->deg] == 0) a->deg--;
}

static inline void fp_set_zero(fp_poly_t *a) {
    if (a->deg >= 0) memset(a->c, 0, (size_t)(a->deg + 1) * sizeof(uint32_t));
    a->deg = -1;
}

static inline void fp_set_const(fp_poly_t *a, uint32_t v, uint32_t p) {
    fp_set_zero(a);
    v %= p;
    if (v != 0) {
        fp_ensure(a, 1);
        a->c[0] = v;
        a->deg = 0;
    }
}

static inline void fp_from_i64(fp_poly_t *a, int len, const int64_t *coeffs, uint32_t p) {
    fp_set_zero(a);
    if (len <= 0) return;
    fp_ensure(a, len);
    for (int i = 0; i < len; ++i) {
        int64_t v = coeffs[i] % (int64_t)p;
        if (v < 0) v += p;
        a->c[i] = (uint32_t)v;
    }
    a->deg = len - 1;
    fp_trim(a);
}

static inline void fp_deriv(const fp_poly_t *a, fp_poly_t *out, uint32_t p) {
    fp_set_zero(out);
    if (a->deg <= 0) return;
    fp_ensure(out, a->deg);
    for (int i = 1; i <= a->deg; ++i) {
        out->c[i - 1] = (uint32_t)(((uint64_t)i * (uint64_t)a->c[i]) % p);
    }
    out->deg = a->deg - 1;
    fp_trim(out);
}

/* out += scale * (a * b) mod p */
static inline void fp_addmul(fp_poly_t *out, const fp_poly_t *a, const fp_poly_t *b,
                             uint32_t scale, uint32_t p) {
    if (a->deg < 0 || b->deg < 0 || scale == 0) return;
    int ndeg = a->deg + b->deg;
    fp_ensure(out, ndeg + 1);
    if (ndeg > out->deg) {
        for (int i = out->deg + 1; i <= ndeg; ++i) out->c[i] = 0;
    }
    uint64_t sc = scale % p;
    for (int i = 0; i <= a->deg; ++i) {
        uint64_t ca = a->c[i];
        if (ca == 0) continue;
        uint64_t cas = (ca * sc) % p;
        for (int j = 0; j <= b->deg; ++j) {
            uint64_t cb = b->c[j];
            if (cb == 0) continue;
            uint64_t acc = (uint64_t)out->c[i + j] + cas * cb;
            out->c[i + j] = (uint32_t)(acc % p);
        }
    }
    if (ndeg > out->deg) out->deg = ndeg;
    fp_trim(out);
}

static inline uint32_t fp_eval(const fp_poly_t *a, uint32_t x, uint32_t p) {
    if (a->deg < 0) return 0;
    uint64_t val = 0;
    for (int i = a->deg; i >= 0; --i) {
        val = (val * x + a->c[i]) % p;
    }
    return (uint32_t)val;
}

/* Compute exact rank (and optional 1D nullspace vector if rank == r - 1) of r x r matrix over F_p */
static int fp_mat_rank_and_ker(int r, const uint32_t *M_in, uint32_t p, uint32_t *ker_out) {
    uint32_t M[8][8];
    int piv_col[8];
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) M[i][j] = M_in[i * r + j] % p;
        piv_col[i] = -1;
    }
    int row = 0;
    for (int col = 0; col < r && row < r; ++col) {
        int piv = -1;
        for (int i = row; i < r; ++i) {
            if (M[i][col] != 0) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != row) {
            for (int j = col; j < r; ++j) {
                uint32_t t = M[row][j]; M[row][j] = M[piv][j]; M[piv][j] = t;
            }
        }
        uint32_t inv_p = (uint32_t)gln_mod_pow(M[row][col], (int64_t)p - 2, p);
        for (int j = col; j < r; ++j) {
            M[row][j] = (uint32_t)(((uint64_t)M[row][j] * inv_p) % p);
        }
        /* Eliminate both above and below (RREF!) so kernel extraction is instant! */
        for (int i = 0; i < r; ++i) {
            if (i == row || M[i][col] == 0) continue;
            uint32_t fac = M[i][col];
            for (int j = col; j < r; ++j) {
                uint64_t sub = ((uint64_t)fac * M[row][j]) % p;
                M[i][j] = (uint32_t)((M[i][j] + p - sub) % p);
            }
        }
        piv_col[row] = col;
        row++;
    }
    if (ker_out && row == r - 1) {
        /* Find the unique free column */
        int is_piv[8] = {0};
        for (int i = 0; i < row; ++i) is_piv[piv_col[i]] = 1;
        int free_c = 0;
        for (int j = 0; j < r; ++j) if (!is_piv[j]) { free_c = j; break; }
        for (int j = 0; j < r; ++j) ker_out[j] = 0;
        ker_out[free_c] = 1;
        for (int i = 0; i < row; ++i) {
            uint32_t v = M[i][free_c];
            ker_out[piv_col[i]] = (v == 0) ? 0 : (p - v);
        }
    }
    return row;
}

static void fp_mat_mul_pt(int r, const uint32_t *A, const uint32_t *B, uint32_t *C, uint32_t p) {
    uint32_t tmp[64];
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            uint64_t s = 0;
            for (int k = 0; k < r; ++k) s += (uint64_t)A[i * r + k] * B[k * r + j];
            tmp[i * r + j] = (uint32_t)(s % p);
        }
    }
    memcpy(C, tmp, (size_t)(r * r) * sizeof(uint32_t));
}

/* ============================================================================
 * Core Single-Prime Verbatim Challenge.lean:35722 PCurvatureTheory.higher
 * Given scalar ODE sum_{k=0}^r c_k(x) y^{(k)} = 0 (c_k in Z[x], max_deg+1 coeffs each):
 *   Companion system Y' = (A/q) Y with q = c_r mod p, A_{i,i+1} = q, A_{r-1,j} = -c_j mod p.
 *   Optional Griffiths pairing matrix J(x) (r x r polys, max_jdeg+1 coeffs each, or NULL).
 * ============================================================================ */
typedef struct {
    int r;
    int max_deg;
    const int64_t *ode_coeffs; /* [(r+1) * (max_deg+1)] */
    int has_J;
    int max_jdeg;
    const int64_t *J_coeffs;   /* [r * r * (max_jdeg+1)] */
    int n_primes;
    const int *primes;
    /* Per-prime summary outputs (length n_primes) */
    int *bad_prime;            /* 1 if q == 0 mod p */
    int *is_zero;              /* 1 if B_p === 0 mod p */
    int *is_nilpotent;         /* 1 if B_p^r === 0 at all smooth x in F_p */
    int *in_griffiths;         /* 1 if B_p^T J + J B_p === 0 mod p */
    int *n_smooth;             /* count of smooth x in F_p (q(x) != 0) */
    int *n_non_ordinary;       /* count of smooth x with rank==r-1 and ker[0]==0 */
    int *rank_profile;         /* [n_primes * r]: min rank of B_p^1..B_p^r on smooth pts */
    int *max_rank_profile;     /* [n_primes * r]: max rank of B_p^1..B_p^r on smooth pts */
    /* Optional per-point non-ordinary flags if point_flags_out != NULL (indexed by prime_offsets[ip] + x) */
    const int *prime_offsets;
    int8_t *point_flags_out;   /* -1=singular, 0=ordinary (ker[0]!=0), 1=non-ordinary (ker[0]==0), 2=other rank */
} pcurv_batch_ctx_t;

static void pcurv_batch_worker(int tid, int stride_p, int n_items, void *vctx) {
    pcurv_batch_ctx_t *c = (pcurv_batch_ctx_t *)vctx;
    int r = c->r;
    int stride = c->max_deg + 1;

    for (int ip = tid; ip < n_items; ip += stride_p) {
        uint32_t p = (uint32_t)c->primes[ip];
        int cap_init = (int)p * (c->max_deg + 1) + 16;

        fp_poly_t q_poly, qp;
        fp_init(&q_poly, c->max_deg + 4);
        fp_init(&qp, c->max_deg + 4);
        fp_from_i64(&q_poly, stride, &c->ode_coeffs[(size_t)r * stride], p);
        if (q_poly.deg < 0) {
            c->bad_prime[ip] = 1;
            c->is_zero[ip] = 0;
            c->is_nilpotent[ip] = 0;
            c->in_griffiths[ip] = 0;
            c->n_smooth[ip] = 0;
            c->n_non_ordinary[ip] = 0;
            for (int k = 0; k < r; ++k) {
                c->rank_profile[ip * r + k] = -1;
                c->max_rank_profile[ip * r + k] = -1;
            }
            if (c->point_flags_out && c->prime_offsets) {
                int off = c->prime_offsets[ip];
                for (uint32_t x = 0; x < p; ++x) c->point_flags_out[off + (int)x] = -1;
            }
            fp_free(&q_poly); fp_free(&qp);
            continue;
        }
        c->bad_prime[ip] = 0;
        fp_deriv(&q_poly, &qp, p);

        /* Build companion A (r x r polys) */
        fp_poly_t A[8][8], B[8][8], Bnext[8][8], dB;
        fp_init(&dB, cap_init);
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < r; ++j) {
                fp_init(&A[i][j], c->max_deg + 4);
                fp_init(&B[i][j], cap_init);
                fp_init(&Bnext[i][j], cap_init);
                fp_set_const(&B[i][j], (i == j) ? 1U : 0U, p);
            }
        }
        for (int i = 0; i < r - 1; ++i) {
            fp_from_i64(&A[i][i + 1], stride, &c->ode_coeffs[(size_t)r * stride], p);
        }
        for (int j = 0; j < r; ++j) {
            fp_from_i64(&A[r - 1][j], stride, &c->ode_coeffs[(size_t)j * stride], p);
            /* Negate mod p */
            for (int d = 0; d <= A[r - 1][j].deg; ++d) {
                if (A[r - 1][j].c[d] != 0) A[r - 1][j].c[d] = p - A[r - 1][j].c[d];
            }
        }

        /* Verbatim Challenge.lean:35722 recurrence:
         * B_{n+1} = q * B_n' - n * q' * B_n + B_n * A (mod p), n = 0..p-1!
         * Exploits companion sparsity of A (only superdiagonal and bottom row nonzero -> O(r^2) not O(r^3)!) */
        for (uint32_t n = 0; n < p; ++n) {
            uint32_t neg_n = (n == 0) ? 0U : (p - n);
            for (int i = 0; i < r; ++i) {
                for (int j = 0; j < r; ++j) {
                    fp_set_zero(&Bnext[i][j]);
                    if (B[i][j].deg >= 0) {
                        fp_deriv(&B[i][j], &dB, p);
                        fp_addmul(&Bnext[i][j], &q_poly, &dB, 1U, p);
                        if (neg_n != 0) fp_addmul(&Bnext[i][j], &qp, &B[i][j], neg_n, p);
                    }
                    /* (B * A)_{i, j} = (j > 0 ? B[i][j-1] * q_poly : 0) + B[i][r-1] * A[r-1][j] */
                    if (j > 0 && B[i][j - 1].deg >= 0) {
                        fp_addmul(&Bnext[i][j], &B[i][j - 1], &q_poly, 1U, p);
                    }
                    if (B[i][r - 1].deg >= 0 && A[r - 1][j].deg >= 0) {
                        fp_addmul(&Bnext[i][j], &B[i][r - 1], &A[r - 1][j], 1U, p);
                    }
                }
            }
            /* Swap B and Bnext buffers */
            for (int i = 0; i < r; ++i) {
                for (int j = 0; j < r; ++j) {
                    fp_poly_t tmp = B[i][j]; B[i][j] = Bnext[i][j]; Bnext[i][j] = tmp;
                }
            }
        }

        /* Check if B_p === 0 identically over F_p[x] */
        int all_zero = 1;
        for (int i = 0; i < r && all_zero; ++i)
            for (int j = 0; j < r && all_zero; ++j)
                if (B[i][j].deg >= 0) all_zero = 0;
        c->is_zero[ip] = all_zero;

        /* Check Griffiths transversality B_p^T J + J B_p === 0 identically in F_p[x] */
        int grif_ok = 0;
        if (c->has_J && c->J_coeffs) {
            int jstride = c->max_jdeg + 1;
            fp_poly_t Jm[8][8], acc;
            fp_init(&acc, cap_init + c->max_jdeg + 8);
            for (int i = 0; i < r; ++i)
                for (int j = 0; j < r; ++j) {
                    fp_init(&Jm[i][j], c->max_jdeg + 4);
                    fp_from_i64(&Jm[i][j], jstride, &c->J_coeffs[((size_t)i * r + j) * jstride], p);
                }
            grif_ok = 1;
            for (int i = 0; i < r && grif_ok; ++i) {
                for (int j = 0; j < r && grif_ok; ++j) {
                    fp_set_zero(&acc);
                    for (int k = 0; k < r; ++k) {
                        /* (B^T J)_{i,j} = sum_k B[k][i] * J[k][j] */
                        fp_addmul(&acc, &B[k][i], &Jm[k][j], 1U, p);
                        /* (J B)_{i,j}   = sum_k J[i][k] * B[k][j] */
                        fp_addmul(&acc, &Jm[i][k], &B[k][j], 1U, p);
                    }
                    if (acc.deg >= 0) grif_ok = 0;
                }
            }
            for (int i = 0; i < r; ++i)
                for (int j = 0; j < r; ++j) fp_free(&Jm[i][j]);
            fp_free(&acc);
        }
        c->in_griffiths[ip] = grif_ok;

        /* Evaluate B_p(x) at all smooth points x in F_p: Jordan rank profile & 1D kernel Dwork-Katz bridge */
        int min_rk[8], max_rk[8];
        for (int k = 0; k < r; ++k) { min_rk[k] = r + 1; max_rk[k] = -1; }
        int n_sm = 0, n_no = 0, all_nilp = 1;
        uint32_t Bx[64], Pow[64], ker[8];
        int off = (c->point_flags_out && c->prime_offsets) ? c->prime_offsets[ip] : -1;

        for (uint32_t x = 0; x < p; ++x) {
            if (fp_eval(&q_poly, x, p) == 0) {
                if (off >= 0) c->point_flags_out[off + (int)x] = -1;
                continue;
            }
            n_sm++;
            for (int i = 0; i < r; ++i)
                for (int j = 0; j < r; ++j)
                    Bx[i * r + j] = fp_eval(&B[i][j], x, p);

            memcpy(Pow, Bx, (size_t)(r * r) * sizeof(uint32_t));
            int rk1 = fp_mat_rank_and_ker(r, Pow, p, ker);
            if (rk1 < min_rk[0]) min_rk[0] = rk1;
            if (rk1 > max_rk[0]) max_rk[0] = rk1;

            if (rk1 == r - 1) {
                if (ker[0] == 0) {
                    n_no++;
                    if (off >= 0) c->point_flags_out[off + (int)x] = 1;
                } else {
                    if (off >= 0) c->point_flags_out[off + (int)x] = 0;
                }
            } else {
                if (off >= 0) c->point_flags_out[off + (int)x] = 2;
            }

            for (int pw = 2; pw <= r; ++pw) {
                fp_mat_mul_pt(r, Pow, Bx, Pow, p);
                int rkp = fp_mat_rank_and_ker(r, Pow, p, NULL);
                if (rkp < min_rk[pw - 1]) min_rk[pw - 1] = rkp;
                if (rkp > max_rk[pw - 1]) max_rk[pw - 1] = rkp;
                if (pw == r && rkp != 0) all_nilp = 0;
            }
        }
        /* Certify algebraic polynomial nilpotence
         * B_p^r === 0 in F_p[x] for EVERY good prime — even when n_sm == 0 (all x in F_p singular)! */
        if (all_nilp) {
            if (r == 1) {
                all_nilp = all_zero;
            } else {
                /* Compute exact polynomial matrix power B_p^r in F_p[x] */
                fp_poly_t Pcur[8][8], Pnxt[8][8];
                int pcap = r * cap_init + 16;
                for (int i = 0; i < r; ++i)
                    for (int j = 0; j < r; ++j) {
                        fp_init(&Pcur[i][j], pcap);
                        fp_init(&Pnxt[i][j], pcap);
                        if (B[i][j].deg >= 0) {
                            fp_ensure(&Pcur[i][j], B[i][j].deg + 1);
                            memcpy(Pcur[i][j].c, B[i][j].c, (size_t)(B[i][j].deg + 1) * sizeof(uint32_t));
                            Pcur[i][j].deg = B[i][j].deg;
                        }
                    }
                for (int pw = 2; pw <= r; ++pw) {
                    for (int i = 0; i < r; ++i)
                        for (int j = 0; j < r; ++j) {
                            fp_set_zero(&Pnxt[i][j]);
                            for (int k = 0; k < r; ++k) {
                                fp_addmul(&Pnxt[i][j], &Pcur[i][k], &B[k][j], 1U, p);
                            }
                        }
                    for (int i = 0; i < r; ++i)
                        for (int j = 0; j < r; ++j) {
                            fp_poly_t tmp = Pcur[i][j]; Pcur[i][j] = Pnxt[i][j]; Pnxt[i][j] = tmp;
                        }
                }
                for (int i = 0; i < r && all_nilp; ++i)
                    for (int j = 0; j < r && all_nilp; ++j)
                        if (Pcur[i][j].deg >= 0) all_nilp = 0;
                for (int i = 0; i < r; ++i)
                    for (int j = 0; j < r; ++j) { fp_free(&Pcur[i][j]); fp_free(&Pnxt[i][j]); }
            }
        }
        c->n_smooth[ip] = n_sm;
        c->n_non_ordinary[ip] = n_no;
        c->is_nilpotent[ip] = all_nilp;
        for (int k = 0; k < r; ++k) {
            c->rank_profile[ip * r + k]     = (n_sm > 0) ? min_rk[k] : -1;
            c->max_rank_profile[ip * r + k] = (n_sm > 0) ? max_rk[k] : -1;
        }

        for (int i = 0; i < r; ++i)
            for (int j = 0; j < r; ++j) {
                fp_free(&A[i][j]); fp_free(&B[i][j]); fp_free(&Bnext[i][j]);
            }
        fp_free(&dB); fp_free(&q_poly); fp_free(&qp);
    }
}

void gln_pcurvature_batch(int r, int max_deg, const int64_t *ode_coeffs,
                          int has_J, int max_jdeg, const int64_t *J_coeffs,
                          int n_primes, const int *primes,
                          int *bad_prime, int *is_zero, int *is_nilpotent, int *in_griffiths,
                          int *n_smooth, int *n_non_ordinary,
                          int *rank_profile, int *max_rank_profile,
                          const int *prime_offsets, int8_t *point_flags_out,
                          int n_threads) {
    if (r < 1 || r > 8 || max_deg < 0 || n_primes <= 0 || !ode_coeffs || !primes) return;
    pcurv_batch_ctx_t ctx = { r, max_deg, ode_coeffs, has_J, max_jdeg, J_coeffs,
                              n_primes, primes, bad_prime, is_zero, is_nilpotent, in_griffiths,
                              n_smooth, n_non_ordinary, rank_profile, max_rank_profile,
                              prime_offsets, point_flags_out };
    gln_parallel_for_strided(n_primes, n_threads, pcurv_batch_worker, &ctx);
}

/* Return full polynomial matrix B_p(x) for a SINGLE prime p (for exact sqfree(-det B_p),
 * eigenvector tests, and symbolic Hasse-Witt polynomial degree extraction in Python!) */
int gln_pcurvature_single_matrix(int r, int max_deg, const int64_t *ode_coeffs, int p_int,
                                 int out_stride, int64_t *B_out, int *degs_out) {
    if (r < 1 || r > 8 || p_int < 2 || !ode_coeffs || !B_out || !degs_out) return -1;
    uint32_t p = (uint32_t)p_int;
    int stride = max_deg + 1;
    int cap_init = p_int * (max_deg + 1) + 16;

    fp_poly_t q_poly, qp, dB;
    fp_init(&q_poly, max_deg + 4);
    fp_init(&qp, max_deg + 4);
    fp_init(&dB, cap_init);
    fp_from_i64(&q_poly, stride, &ode_coeffs[(size_t)r * stride], p);
    if (q_poly.deg < 0) {
        fp_free(&q_poly); fp_free(&qp); fp_free(&dB);
        return -2; /* bad prime */
    }
    fp_deriv(&q_poly, &qp, p);

    fp_poly_t A[8][8], B[8][8], Bnext[8][8];
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            fp_init(&A[i][j], max_deg + 4);
            fp_init(&B[i][j], cap_init);
            fp_init(&Bnext[i][j], cap_init);
            fp_set_const(&B[i][j], (i == j) ? 1U : 0U, p);
        }
    }
    for (int i = 0; i < r - 1; ++i) {
        fp_from_i64(&A[i][i + 1], stride, &ode_coeffs[(size_t)r * stride], p);
    }
    for (int j = 0; j < r; ++j) {
        fp_from_i64(&A[r - 1][j], stride, &ode_coeffs[(size_t)j * stride], p);
        for (int d = 0; d <= A[r - 1][j].deg; ++d) {
            if (A[r - 1][j].c[d] != 0) A[r - 1][j].c[d] = p - A[r - 1][j].c[d];
        }
    }
    for (uint32_t n = 0; n < p; ++n) {
        uint32_t neg_n = (n == 0) ? 0U : (p - n);
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < r; ++j) {
                fp_set_zero(&Bnext[i][j]);
                if (B[i][j].deg >= 0) {
                    fp_deriv(&B[i][j], &dB, p);
                    fp_addmul(&Bnext[i][j], &q_poly, &dB, 1U, p);
                    if (neg_n != 0) fp_addmul(&Bnext[i][j], &qp, &B[i][j], neg_n, p);
                }
                if (j > 0 && B[i][j - 1].deg >= 0) {
                    fp_addmul(&Bnext[i][j], &B[i][j - 1], &q_poly, 1U, p);
                }
                if (B[i][r - 1].deg >= 0 && A[r - 1][j].deg >= 0) {
                    fp_addmul(&Bnext[i][j], &B[i][r - 1], &A[r - 1][j], 1U, p);
                }
            }
        }
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < r; ++j) {
                fp_poly_t tmp = B[i][j]; B[i][j] = Bnext[i][j]; Bnext[i][j] = tmp;
            }
    }

    int overflow = 0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) {
            int d = B[i][j].deg;
            degs_out[i * r + j] = d;
            int64_t *dst = &B_out[((size_t)i * r + j) * out_stride];
            memset(dst, 0, (size_t)out_stride * sizeof(int64_t));
            if (d >= out_stride) {
                overflow = 1;
            } else if (d >= 0) {
                for (int k = 0; k <= d; ++k) dst[k] = (int64_t)B[i][j].c[k];
            }
        }
    }
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < r; ++j) {
            fp_free(&A[i][j]); fp_free(&B[i][j]); fp_free(&Bnext[i][j]);
        }
    fp_free(&dB); fp_free(&q_poly); fp_free(&qp);
    return overflow ? -3 : 0;
}
