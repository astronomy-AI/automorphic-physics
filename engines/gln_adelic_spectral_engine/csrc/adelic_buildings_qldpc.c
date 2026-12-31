/*
 * adelic_buildings_qldpc.c — Pillar 2 C11 Engine:
 *   - Fast C11 Finite-Field Cayley/LSV 2D Ramanujan Complex Builder (PGL_3(F_q), PSL_3(F_q))
 *   - Commuting Normal-Matrix Full-Spectrum Solver (Accelerate dsyevd_ + zheevd_)
 *   - Exact Oriented 2D Simplicial Complex Boundary / Coboundary Builder &
 *     28T Bitwise-Deterministic Sparse CSR 1-Cochain Garland Hodge Laplacian Lanczos Solver
 *   - 64-bit Word-Packed C11 GF(2) Gaussian Elimination, CSS Orthogonality Check, &
 *     Bitwise-Deterministic Monte Carlo qLDPC Iterative Bit-Flip / SSF Syndrome Decoder
 */
#define ACCELERATE_NEW_LAPACK
#include <complex.h>
#include <Accelerate/Accelerate.h>
#include "adelic_common.h"

/* =========================================================================
 * Part A: Fast C11 Finite-Field 3x3 Projective Cayley BFS (PGL_3(F_q)/PSL_3(F_q))
 * ========================================================================= */
static inline void mat3_mul_fq(
    const uint8_t A[9], const uint8_t B[9], uint8_t C[9],
    int q, const uint8_t *add_tab, const uint8_t *mul_tab
) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            uint8_t s = 0;
            for (int k = 0; k < 3; ++k) {
                uint8_t pr = mul_tab[A[i * 3 + k] * q + B[k * 3 + j]];
                s = add_tab[s * q + pr];
            }
            C[i * 3 + j] = s;
        }
    }
}

static inline uint64_t pgl3_pack_key(
    const uint8_t M[9], int q, const uint8_t *mul_tab, const uint8_t *inv_tab
) {
    uint8_t inv = 0;
    for (int i = 0; i < 9; ++i) {
        if (M[i] != 0) { inv = inv_tab[M[i]]; break; }
    }
    uint64_t key = 0;
    for (int i = 0; i < 9; ++i) {
        uint8_t v = mul_tab[M[i] * q + inv];
        key = key * (uint64_t)q + (uint64_t)v;
    }
    return key + 1ULL; /* +1 so 0 means empty hash slot */
}

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/* Build Cayley directed adjacency list of G = <S1> in PGL_3(F_q).
 * Returns actual number of vertices N (<= max_verts), or negative on error/overflow.
 * Output: nbrs[u * deg + g] = index of u * S1[g].
 */
int adelic_build_pgl3_cayley(
    int q,
    const uint8_t *add_tab,  /* q x q */
    const uint8_t *mul_tab,  /* q x q */
    const uint8_t *inv_tab,  /* q */
    int deg,
    const uint8_t *gens,     /* deg x 9 */
    int max_verts,
    int32_t *nbrs            /* max_verts x deg */
) {
    if (q < 2 || q > 16 || deg <= 0 || max_verts <= 0) return -1;
    /* Hash table capacity = next power of 2 >= 2 * max_verts */
    size_t cap = 1024;
    while (cap < (size_t)max_verts * 2 + 16) cap <<= 1;
    size_t mask = cap - 1;

    uint64_t *ht_keys = (uint64_t *)calloc(cap, sizeof(uint64_t));
    int32_t *ht_vals = (int32_t *)malloc(cap * sizeof(int32_t));
    uint8_t *mats = (uint8_t *)malloc((size_t)max_verts * 9);
    if (!ht_keys || !ht_vals || !mats) {
        free(ht_keys); free(ht_vals); free(mats);
        return -2;
    }

    /* Seed identity matrix */
    uint8_t I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    memcpy(mats, I3, 9);
    uint64_t ikey = pgl3_pack_key(I3, q, mul_tab, inv_tab);
    size_t slot = (size_t)(hash_u64(ikey) & mask);
    ht_keys[slot] = ikey;
    ht_vals[slot] = 0;

    int n_verts = 1;
    int head = 0;
    uint8_t prod[9];

    while (head < n_verts) {
        const uint8_t *U = mats + (size_t)head * 9;
        int32_t *row = nbrs + (size_t)head * (size_t)deg;
        for (int g = 0; g < deg; ++g) {
            mat3_mul_fq(U, gens + (size_t)g * 9, prod, q, add_tab, mul_tab);
            uint64_t k = pgl3_pack_key(prod, q, mul_tab, inv_tab);
            size_t pos = (size_t)(hash_u64(k) & mask);
            int32_t vid = -1;
            while (ht_keys[pos] != 0) {
                if (ht_keys[pos] == k) { vid = ht_vals[pos]; break; }
                pos = (pos + 1) & mask;
            }
            if (vid < 0) {
                if (n_verts >= max_verts) {
                    free(ht_keys); free(ht_vals); free(mats);
                    return -3; /* exceeded max_verts */
                }
                vid = n_verts++;
                memcpy(mats + (size_t)vid * 9, prod, 9);
                ht_keys[pos] = k;
                ht_vals[pos] = vid;
            }
            row[g] = vid;
        }
        ++head;
    }

    free(ht_keys); free(ht_vals); free(mats);
    return n_verts;
}

/* =========================================================================
 * Part B: Exact 2D Simplicial Complex Edge & Triangle Extractor
 * Given directed A1 adjacency nbrs[N * deg] where S1 cap S1^{-1} = empty:
 *   Undirected edges are canonical pairs (min(u,v), max(u,v)) for each u -> v in A1.
 *   Note: Since S1 and S1^{-1} are disjoint, every undirected edge appears EXACTLY ONCE
 *   as a directed edge u -> v in A1! Total edges E = N * deg.
 *   Triangles are canonical triples (u < v < w) forming a directed 3-cycle in A1
 *   (or undirected 3-clique in A1 U A1^T).
 *   For LSV A_2 complexes, every triangle in the 2-skeleton is a directed 3-cycle
 *   u -> v -> w -> u in A1 (since type(u)+1 = type(v), type(v)+1 = type(w), type(w)+1 = type(u) mod 3)!
 * ========================================================================= */
int adelic_extract_2d_skeleton(
    int N, int deg,
    const int32_t *nbrs,       /* N x deg directed A1 edges */
    int32_t *edge_u,           /* N * deg */
    int32_t *edge_v,           /* N * deg */
    int max_tris,
    int32_t *tri_edges,        /* max_tris x 3 (edge indices) */
    int8_t *tri_signs          /* max_tris x 3 (+1 or -1 for oriented d_1!) */
) {
    if (N <= 0 || deg <= 0) return -1;
    size_t E = (size_t)N * (size_t)deg;

    /* Hash map from directed pair (u, v) -> edge index [0..E-1] */
    size_t cap = 1024;
    while (cap < E * 2 + 16) cap <<= 1;
    size_t mask = cap - 1;
    uint64_t *ht_k = (uint64_t *)calloc(cap, sizeof(uint64_t));
    int32_t *ht_v = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!ht_k || !ht_v) { free(ht_k); free(ht_v); return -2; }

    for (int u = 0; u < N; ++u) {
        for (int g = 0; g < deg; ++g) {
            int v = nbrs[(size_t)u * (size_t)deg + (size_t)g];
            if (v < 0 || v >= N) { free(ht_k); free(ht_v); return -3; }
            int32_t eid = (int32_t)((size_t)u * (size_t)deg + (size_t)g);
            /* Canonical undirected orientation: a = min(u,v), b = max(u,v) */
            int a = u < v ? u : v;
            int b = u < v ? v : u;
            edge_u[eid] = a;
            edge_v[eid] = b;
            /* Store directed (u, v) -> eid in hash table */
            uint64_t key = (((uint64_t)(uint32_t)u) << 32) | (uint64_t)(uint32_t)v;
            key += 1ULL;
            size_t pos = (size_t)(hash_u64(key) & mask);
            while (ht_k[pos] != 0) pos = (pos + 1) & mask;
            ht_k[pos] = key;
            ht_v[pos] = eid;
        }
    }

    /* Enumerate each directed 3-cycle u -> v -> w -> u with u < v and u < w (unique rep!) */
    int n_tris = 0;
    for (int u = 0; u < N; ++u) {
        const int32_t *nu = nbrs + (size_t)u * (size_t)deg;
        for (int g1 = 0; g1 < deg; ++g1) {
            int v = nu[g1];
            if (v <= u) continue;
            int32_t e_uv = (int32_t)((size_t)u * (size_t)deg + (size_t)g1);
            const int32_t *nv = nbrs + (size_t)v * (size_t)deg;
            for (int g2 = 0; g2 < deg; ++g2) {
                int w = nv[g2];
                if (w <= u || w == v) continue;
                /* Check if w -> u is a directed edge in A1 */
                uint64_t kwu = ((((uint64_t)(uint32_t)w) << 32) | (uint64_t)(uint32_t)u) + 1ULL;
                size_t pos = (size_t)(hash_u64(kwu) & mask);
                int32_t e_wu = -1;
                while (ht_k[pos] != 0) {
                    if (ht_k[pos] == kwu) { e_wu = ht_v[pos]; break; }
                    pos = (pos + 1) & mask;
                }
                if (e_wu >= 0) {
                    int32_t e_vw = (int32_t)((size_t)v * (size_t)deg + (size_t)g2);
                    if (n_tris < max_tris) {
                        /* Oriented boundary of triangle (u -> v -> w -> u):
                         *   d_1(u->v->w) = (u,v) + (v,w) + (w,u)
                         * With canonical edge orientation (min -> max):
                         *   edge (u,v): u < v => sign +1
                         *   edge (v,w): +1 if v < w else -1
                         *   edge (w,u): w > u => sign -1
                         * Verify d_1 * d_0 == 0:
                         *   d_0(f)[e=(a<b)] = f(b) - f(a).
                         *   sum_e sign(e) * (f(b_e) - f(a_e))
                         *   = (f(v) - f(u)) + (f(w) - f(v)) + (f(u) - f(w)) == 0 IDENTICALLY!
                         */
                        tri_edges[(size_t)n_tris * 3 + 0] = e_uv;
                        tri_edges[(size_t)n_tris * 3 + 1] = e_vw;
                        tri_edges[(size_t)n_tris * 3 + 2] = e_wu;
                        tri_signs[(size_t)n_tris * 3 + 0] = +1;
                        tri_signs[(size_t)n_tris * 3 + 1] = (v < w) ? +1 : -1;
                        tri_signs[(size_t)n_tris * 3 + 2] = -1;
                    }
                    ++n_tris;
                }
            }
        }
    }

    free(ht_k); free(ht_v);
    return n_tris;
}

/* =========================================================================
 * Part C: Exact Commuting Normal-Matrix Full-Spectrum Solver (A1 + A1^T + skew)
 * Computes ALL N exact complex eigenvalues of A1 where [A1, A1^T] == 0.
 * ========================================================================= */
int adelic_normal_full_spectrum(
    int N, int deg,
    const int32_t *nbrs, /* N x deg */
    double *eig_re,      /* N output */
    double *eig_im,      /* N output */
    double *comm_norm_out
) {
    if (N <= 0 || deg <= 0 || N > 12000) return -1;
    size_t NN = (size_t)N * (size_t)N;
    double *A_sym = (double *)calloc(NN, sizeof(double));
    if (!A_sym) return -2;

    /* Column-major for LAPACK: A[r + c*N] = A_{r,c} */
    for (int u = 0; u < N; ++u) {
        const int32_t *nu = nbrs + (size_t)u * (size_t)deg;
        for (int g = 0; g < deg; ++g) {
            int v = nu[g];
            if (v < 0 || v >= N) { free(A_sym); return -3; }
            A_sym[(size_t)u + (size_t)v * (size_t)N] += 1.0;
            A_sym[(size_t)v + (size_t)u * (size_t)N] += 1.0;
        }
    }

    /* Exact O(N * deg^2) sparse Frobenius commutator check ||A1 A1^T - A1^T A1||_F!
     * Exact sparse commutator check (rejects non-normal inputs instead of returning a stub).
     */
    {
        int32_t *in_deg = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        int32_t *in_off = (int32_t *)malloc((size_t)(N + 1) * sizeof(int32_t));
        int32_t *in_src = (int32_t *)malloc((size_t)N * (size_t)deg * sizeof(int32_t));
        int32_t *diff = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        int32_t *mark = (int32_t *)calloc((size_t)N, sizeof(int32_t));
        int32_t *touched = (int32_t *)malloc((size_t)N * sizeof(int32_t));
        if (!in_deg || !in_off || !in_src || !diff || !mark || !touched) {
            free(in_deg); free(in_off); free(in_src); free(diff); free(mark); free(touched);
            free(A_sym);
            return -2;
        }
        for (int u = 0; u < N; ++u) {
            const int32_t *nu = nbrs + (size_t)u * (size_t)deg;
            for (int g = 0; g < deg; ++g) in_deg[nu[g]]++;
        }
        in_off[0] = 0;
        for (int v = 0; v < N; ++v) in_off[v + 1] = in_off[v] + in_deg[v];
        memset(in_deg, 0, (size_t)N * sizeof(int32_t));
        for (int u = 0; u < N; ++u) {
            const int32_t *nu = nbrs + (size_t)u * (size_t)deg;
            for (int g = 0; g < deg; ++g) {
                int v = nu[g];
                in_src[in_off[v] + in_deg[v]++] = u;
            }
        }
        double comm_sq = 0.0;
        for (int u = 0; u < N; ++u) {
            int n_t = 0;
            const int32_t *nu = nbrs + (size_t)u * (size_t)deg;
            /* +(A1 * A1^T)[u, w]: u -> v and w -> v */
            for (int g = 0; g < deg; ++g) {
                int v = nu[g];
                for (int k = in_off[v]; k < in_off[v + 1]; ++k) {
                    int w = in_src[k];
                    if (mark[w] != u + 1) { mark[w] = u + 1; diff[w] = 0; touched[n_t++] = w; }
                    diff[w] += 1;
                }
            }
            /* -(A1^T * A1)[u, w]: v -> u and v -> w */
            for (int k = in_off[u]; k < in_off[u + 1]; ++k) {
                int v = in_src[k];
                const int32_t *nv = nbrs + (size_t)v * (size_t)deg;
                for (int g = 0; g < deg; ++g) {
                    int w = nv[g];
                    if (mark[w] != u + 1) { mark[w] = u + 1; diff[w] = 0; touched[n_t++] = w; }
                    diff[w] -= 1;
                }
            }
            for (int i_t = 0; i_t < n_t; ++i_t) {
                double d_val = (double)diff[touched[i_t]];
                comm_sq += d_val * d_val;
            }
        }
        free(in_deg); free(in_off); free(in_src); free(diff); free(mark); free(touched);
        double comm_norm = sqrt(comm_sq);
        if (comm_norm_out) *comm_norm_out = comm_norm;
        if (comm_norm > 1e-9) {
            free(A_sym);
            return -8; /* non-normal matrix rejected! */
        }
    }

    double *W = (double *)malloc((size_t)N * sizeof(double));
    if (!W) { free(A_sym); return -2; }

    /* Query LAPACK dsyevd_ workspace */
    char jobz = 'V', uplo = 'U';
    __LAPACK_int n_lp = (__LAPACK_int)N;
    __LAPACK_int lda = n_lp, info = 0;
    double wkopt = 0.0;
    __LAPACK_int iwkopt = 0;
    __LAPACK_int lwork = -1, liwork = -1;
    dsyevd_(&jobz, &uplo, &n_lp, A_sym, &lda, W, &wkopt, &lwork, &iwkopt, &liwork, &info);
    if (info != 0) { free(A_sym); free(W); return -4; }

    lwork = (__LAPACK_int)wkopt + 64;
    liwork = iwkopt + 64;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    __LAPACK_int *iwork = (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));
    if (!work || !iwork) { free(A_sym); free(W); free(work); free(iwork); return -2; }

    dsyevd_(&jobz, &uplo, &n_lp, A_sym, &lda, W, work, &lwork, iwork, &liwork, &info);
    free(work); free(iwork);
    if (info != 0) { free(A_sym); free(W); return -5; }

    /* Now A_sym holds column-major eigenvectors Q[:, j] (j = 0..N-1).
     * For each degenerate cluster [i0, i1) of W, project A_skew = 0.5*(A1 - A1^T):
     *   Y = A_skew @ Q_b  (computed sparsely in O(N * deg * m)!)
     *   S = Q_b^T @ Y     (m x m real skew-symmetric!)
     *   H = i * S         (m x m Hermitian -> zheevd_ gives exact real imaginary parts!)
     */
    int i = 0;
    /* Tighten cluster tol and compute exact per-eigenvector Rayleigh real parts via
     * zheevd_('V') so near-degenerate normal eigenvalues are never averaged. */
    const double tol = 1e-10 * (deg > 1 ? (double)deg : 1.0);
    while (i < N) {
        int j = i + 1;
        while (j < N && fabs(W[j] - W[i]) < tol) ++j;
        int m = j - i;

        if (m == 1) {
            eig_re[i] = 0.5 * W[i];
            eig_im[i] = 0.0;
            i = j;
            continue;
        }

        /* Compute Y = A_skew @ Q_b  (N x m column-major) sparsely! */
        double *Y = (double *)calloc((size_t)N * (size_t)m, sizeof(double));
        double *S = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
        if (!Y || !S) { free(Y); free(S); free(A_sym); free(W); return -2; }

        const double *Qb = A_sym + (size_t)i * (size_t)N;
        for (int col = 0; col < m; ++col) {
            const double *qc = Qb + (size_t)col * (size_t)N;
            double *yc = Y + (size_t)col * (size_t)N;
            for (int u = 0; u < N; ++u) {
                const int32_t *nu = nbrs + (size_t)u * (size_t)deg;
                double qu = qc[u];
                double acc = 0.0;
                for (int g = 0; g < deg; ++g) {
                    int v = nu[g];
                    acc += 0.5 * qc[v];
                    yc[v] -= 0.5 * qu;
                }
                yc[u] += acc;
            }
        }

        /* S = Qb^T @ Y  (m x m column-major) */
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    m, m, N, 1.0, Qb, N, Y, N, 0.0, S, m);
        free(Y);

        /* H = i * S_skew (Hermitian m x m: H_{r,c} = i * 0.5*(S_{r,c} - S_{c,r})) */
        __LAPACK_double_complex *H = (__LAPACK_double_complex *)calloc((size_t)m * (size_t)m, sizeof(__LAPACK_double_complex));
        double *Wim = (double *)malloc((size_t)m * sizeof(double));
        if (!H || !Wim) { free(H); free(Wim); free(S); free(A_sym); free(W); return -2; }
        for (int c = 0; c < m; ++c) {
            for (int r = 0; r < m; ++r) {
                double skew_rc = 0.5 * (S[(size_t)r + (size_t)c * (size_t)m] - S[(size_t)c + (size_t)r * (size_t)m]);
                H[(size_t)r + (size_t)c * (size_t)m] = skew_rc * I;
            }
        }
        free(S);

        char jobv = 'V', uplo_h = 'U';
        __LAPACK_int m_lp = (__LAPACK_int)m, ldh = m_lp, hinfo = 0;
        __LAPACK_double_complex zwk = 0.0;
        double rwk = 0.0;
        __LAPACK_int iwk = 0;
        __LAPACK_int lzw = -1, lrw = -1, liw = -1;
        zheevd_(&jobv, &uplo_h, &m_lp, H, &ldh, Wim, &zwk, &lzw, &rwk, &lrw, &iwk, &liw, &hinfo);
        lzw = (__LAPACK_int)creal(zwk) + 64;
        lrw = (__LAPACK_int)rwk + 64;
        liw = iwk + 64;
        __LAPACK_double_complex *zwork = (__LAPACK_double_complex *)malloc((size_t)lzw * sizeof(__LAPACK_double_complex));
        double *rwork = (double *)malloc((size_t)lrw * sizeof(double));
        __LAPACK_int *hiwork = (__LAPACK_int *)malloc((size_t)liw * sizeof(__LAPACK_int));
        if (!zwork || !rwork || !hiwork) {
            free(zwork); free(rwork); free(hiwork); free(H); free(Wim); free(A_sym); free(W);
            return -2;
        }
        zheevd_(&jobv, &uplo_h, &m_lp, H, &ldh, Wim, zwork, &lzw, rwork, &lrw, hiwork, &liw, &hinfo);
        free(zwork); free(rwork); free(hiwork);
        if (hinfo != 0) { free(H); free(Wim); free(A_sym); free(W); return -6; }

        for (int k = 0; k < m; ++k) {
            double re_k = 0.0;
            for (int r = 0; r < m; ++r) {
                __LAPACK_double_complex u_rk = H[(size_t)r + (size_t)k * (size_t)m];
                double ur = creal(u_rk), ui = cimag(u_rk);
                re_k += (ur * ur + ui * ui) * W[i + r];
            }
            eig_re[i + k] = 0.5 * re_k;
            eig_im[i + k] = Wim[k];
        }
        free(H);
        free(Wim);
        i = j;
    }

    free(A_sym);
    free(W);
    return 0;
}

/* =========================================================================
 * Part D: 28T Bitwise-Deterministic 1-Cochain Garland Hodge Laplacian Operator
 * Applies y = (d_1^T d_1 + alpha * d_0 d_0^T) x on E edges!
 * Uses CSR incidence lists (edge -> triangles) so EVERY edge row is computed
 * independently => 100.000% bitwise 1T == 12T == 28T!
 * ========================================================================= */
typedef struct {
    int tid;
    int n_threads;
    int E;
    int N;
    int T;
    double alpha;
    const int32_t *edge_u;
    const int32_t *edge_v;
    const int32_t *tri_edges; /* T x 3 */
    const int8_t *tri_signs;  /* T x 3 */
    const int32_t *v_off;     /* N + 1: incident edges per vertex */
    const int32_t *v_eid;     /* 2 * E */
    const int8_t *v_sgn;      /* 2 * E: +1 if v==edge_v, -1 if v==edge_u */
    const int32_t *e_off;     /* E + 1: incident triangles per edge */
    const int32_t *e_tid;     /* 3 * T */
    const int8_t *e_sgn;      /* 3 * T */
    const double *x;          /* E */
    double *div_v;            /* N: (d_0^T x)[v] */
    double *curl_t;           /* T: (d_1 x)[t] */
    double *y;                /* E */
} HodgeTask;

static void *hodge_stage1_v(void *arg) {
    HodgeTask *tk = (HodgeTask *)arg;
    for (int v = tk->tid; v < tk->N; v += tk->n_threads) {
        double s = 0.0;
        int i0 = tk->v_off[v], i1 = tk->v_off[v + 1];
        for (int i = i0; i < i1; ++i) {
            s += (double)tk->v_sgn[i] * tk->x[tk->v_eid[i]];
        }
        tk->div_v[v] = s;
    }
    return NULL;
}

static void *hodge_stage1_t(void *arg) {
    HodgeTask *tk = (HodgeTask *)arg;
    for (int t = tk->tid; t < tk->T; t += tk->n_threads) {
        const int32_t *te = tk->tri_edges + (size_t)t * 3;
        const int8_t *ts = tk->tri_signs + (size_t)t * 3;
        tk->curl_t[t] = (double)ts[0] * tk->x[te[0]]
                      + (double)ts[1] * tk->x[te[1]]
                      + (double)ts[2] * tk->x[te[2]];
    }
    return NULL;
}

static void *hodge_stage2_e(void *arg) {
    HodgeTask *tk = (HodgeTask *)arg;
    double alpha = tk->alpha;
    for (int e = tk->tid; e < tk->E; e += tk->n_threads) {
        double up = 0.0;
        int i0 = tk->e_off[e], i1 = tk->e_off[e + 1];
        for (int i = i0; i < i1; ++i) {
            up += (double)tk->e_sgn[i] * tk->curl_t[tk->e_tid[i]];
        }
        double down = tk->div_v[tk->edge_v[e]] - tk->div_v[tk->edge_u[e]];
        tk->y[e] = up + alpha * down;
    }
    return NULL;
}

static void run_hodge_matvec(
    int N, int E, int T, double alpha, int nt,
    const int32_t *edge_u, const int32_t *edge_v,
    const int32_t *tri_edges, const int8_t *tri_signs,
    const int32_t *v_off, const int32_t *v_eid, const int8_t *v_sgn,
    const int32_t *e_off, const int32_t *e_tid, const int8_t *e_sgn,
    const double *x, double *div_v, double *curl_t, double *y,
    pthread_t *ths, HodgeTask *tks
) {
    for (int t = 0; t < nt; ++t) {
        tks[t].tid = t; tks[t].n_threads = nt;
        tks[t].E = E; tks[t].N = N; tks[t].T = T; tks[t].alpha = alpha;
        tks[t].edge_u = edge_u; tks[t].edge_v = edge_v;
        tks[t].tri_edges = tri_edges; tks[t].tri_signs = tri_signs;
        tks[t].v_off = v_off; tks[t].v_eid = v_eid; tks[t].v_sgn = v_sgn;
        tks[t].e_off = e_off; tks[t].e_tid = e_tid; tks[t].e_sgn = e_sgn;
        tks[t].x = x; tks[t].div_v = div_v; tks[t].curl_t = curl_t; tks[t].y = y;
    }
    /* Stage 1a: div_v = d_0^T x */
    if (nt == 1) {
        hodge_stage1_v(&tks[0]);
        hodge_stage1_t(&tks[0]);
        hodge_stage2_e(&tks[0]);
    } else {
        for (int t = 0; t < nt; ++t) pthread_create(&ths[t], NULL, hodge_stage1_v, &tks[t]);
        for (int t = 0; t < nt; ++t) pthread_join(ths[t], NULL);
        for (int t = 0; t < nt; ++t) pthread_create(&ths[t], NULL, hodge_stage1_t, &tks[t]);
        for (int t = 0; t < nt; ++t) pthread_join(ths[t], NULL);
        for (int t = 0; t < nt; ++t) pthread_create(&ths[t], NULL, hodge_stage2_e, &tks[t]);
        for (int t = 0; t < nt; ++t) pthread_join(ths[t], NULL);
    }
}

/* Exact full-reorthogonalized Lanczos for lowest eigenvalues of
 *   H(alpha) = Delta_1^up + alpha * Delta_1^down
 * Because inner products are summed in strict sequential order 0..E-1 (tiny O(E) vs matvec)
 * and matvec is per-vertex/per-tri/per-edge independent, this is 100% BITWISE 1T == 12T == 28T!
 */
int adelic_hodge_delta1_lanczos_v2(
    int N, int E, int T,
    const int32_t *edge_u, const int32_t *edge_v,
    const int32_t *tri_edges, const int8_t *tri_signs,
    double alpha,
    int n_steps,
    int n_eigs_out,
    int n_threads,
    uint64_t seed,
    double *eigs_out,          /* n_eigs_out smallest eigenvalues */
    double *resid_out,         /* n_eigs_out Ritz residual norms ||H v - lam v|| */
    double *grad_norm_out      /* optional n_eigs_out ||d_0^T v_k||_2 (0 iff in ker d_0^T!) */
) {
    if (N <= 0 || E <= 0 || T < 0 || n_steps <= 0 || n_eigs_out <= 0 || n_eigs_out > n_steps) return -1;
    if (alpha < 0.0 || !isfinite(alpha)) return -1;
    if (n_steps > E) n_steps = E;

    /* Strict bounds validation to prevent out-of-bounds heap access */
    for (int e = 0; e < E; ++e) {
        if (edge_u[e] < 0 || edge_u[e] >= N || edge_v[e] < 0 || edge_v[e] >= N) return -8;
    }
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 3; ++c) {
            int ei = tri_edges[(size_t)t * 3 + c];
            if (ei < 0 || ei >= E) return -8;
        }
    }

    /* Build deterministic CSR incidence tables for vertices and edges */
    int32_t *v_deg = (int32_t *)calloc((size_t)N, sizeof(int32_t));
    int32_t *e_deg = (int32_t *)calloc((size_t)E, sizeof(int32_t));
    int32_t *v_off = (int32_t *)malloc((size_t)(N + 1) * sizeof(int32_t));
    int32_t *e_off = (int32_t *)malloc((size_t)(E + 1) * sizeof(int32_t));
    int32_t *v_eid = (int32_t *)malloc((size_t)(2 * E) * sizeof(int32_t));
    int8_t  *v_sgn = (int8_t  *)malloc((size_t)(2 * E) * sizeof(int8_t));
    int32_t *e_tid = (int32_t *)malloc((size_t)(3 * T + 1) * sizeof(int32_t));
    int8_t  *e_sgn = (int8_t  *)malloc((size_t)(3 * T + 1) * sizeof(int8_t));
    if (!v_deg || !e_deg || !v_off || !e_off || !v_eid || !v_sgn || !e_tid || !e_sgn) {
        free(v_deg); free(e_deg); free(v_off); free(e_off);
        free(v_eid); free(v_sgn); free(e_tid); free(e_sgn);
        return -2;
    }

    for (int e = 0; e < E; ++e) { v_deg[edge_u[e]]++; v_deg[edge_v[e]]++; }
    v_off[0] = 0;
    for (int v = 0; v < N; ++v) v_off[v + 1] = v_off[v] + v_deg[v];
    memset(v_deg, 0, (size_t)N * sizeof(int32_t));
    for (int e = 0; e < E; ++e) {
        int u = edge_u[e], v = edge_v[e];
        int pu = v_off[u] + v_deg[u]++;
        v_eid[pu] = e; v_sgn[pu] = -1;
        int pv = v_off[v] + v_deg[v]++;
        v_eid[pv] = e; v_sgn[pv] = +1;
    }

    for (int t = 0; t < T; ++t) {
        e_deg[tri_edges[(size_t)t * 3 + 0]]++;
        e_deg[tri_edges[(size_t)t * 3 + 1]]++;
        e_deg[tri_edges[(size_t)t * 3 + 2]]++;
    }
    e_off[0] = 0;
    for (int e = 0; e < E; ++e) e_off[e + 1] = e_off[e] + e_deg[e];
    memset(e_deg, 0, (size_t)E * sizeof(int32_t));
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 3; ++c) {
            int e = tri_edges[(size_t)t * 3 + c];
            int p = e_off[e] + e_deg[e]++;
            e_tid[p] = t;
            e_sgn[p] = tri_signs[(size_t)t * 3 + c];
        }
    }
    free(v_deg); free(e_deg);

    /* Allocate Lanczos basis V[n_steps][E] */
    double *V = (double *)malloc((size_t)n_steps * (size_t)E * sizeof(double));
    double *w = (double *)malloc((size_t)E * sizeof(double));
    double *div_v = (double *)malloc((size_t)N * sizeof(double));
    double *curl_t = (double *)malloc((size_t)(T + 1) * sizeof(double));
    double *a_diag = (double *)calloc((size_t)n_steps, sizeof(double));
    double *b_sub  = (double *)calloc((size_t)n_steps, sizeof(double));
    int nt = adelic_clamp_threads(n_threads, E);
    pthread_t *ths = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
    HodgeTask *tks = (HodgeTask *)malloc((size_t)nt * sizeof(HodgeTask));
    if (!V || !w || !div_v || !curl_t || !a_diag || !b_sub || !ths || !tks) {
        free(v_off); free(e_off); free(v_eid); free(v_sgn); free(e_tid); free(e_sgn);
        free(V); free(w); free(div_v); free(curl_t); free(a_diag); free(b_sub); free(ths); free(tks);
        return -2;
    }

    /* Deterministic splitmix64 starting vector */
    uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ULL;
    double nrm2 = 0.0;
    for (int e = 0; e < E; ++e) {
        st += 0x9e3779b97f4a7c15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        double val = ((double)(z >> 11) * (1.0 / 9007199254740992.0)) - 0.5;
        V[e] = val;
        nrm2 += val * val;
    }
    double inv_n = 1.0 / sqrt(nrm2);
    for (int e = 0; e < E; ++e) V[e] *= inv_n;

    int m_actual = 0;
    for (int j = 0; j < n_steps; ++j) {
        const double *vj = V + (size_t)j * (size_t)E;
        run_hodge_matvec(N, E, T, alpha, nt, edge_u, edge_v, tri_edges, tri_signs,
                         v_off, v_eid, v_sgn, e_off, e_tid, e_sgn,
                         vj, div_v, curl_t, w, ths, tks);
        if (j > 0) {
            const double *vprev = V + (size_t)(j - 1) * (size_t)E;
            double bp = b_sub[j - 1];
            for (int e = 0; e < E; ++e) w[e] -= bp * vprev[e];
        }
        double aj = 0.0;
        for (int e = 0; e < E; ++e) aj += vj[e] * w[e];
        a_diag[j] = aj;
        for (int e = 0; e < E; ++e) w[e] -= aj * vj[e];

        /* Two-pass modified Gram-Schmidt full reorthogonalization (guarantees zero ghost eigs!) */
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k <= j; ++k) {
                const double *vk = V + (size_t)k * (size_t)E;
                double dot = 0.0;
                for (int e = 0; e < E; ++e) dot += vk[e] * w[e];
                for (int e = 0; e < E; ++e) w[e] -= dot * vk[e];
            }
        }

        double bn2 = 0.0;
        for (int e = 0; e < E; ++e) bn2 += w[e] * w[e];
        double bj = sqrt(bn2);
        b_sub[j] = bj;
        m_actual = j + 1;
        if (bj < 1e-13) break;
        if (j + 1 < n_steps) {
            double *vnxt = V + (size_t)(j + 1) * (size_t)E;
            double ib = 1.0 / bj;
            for (int e = 0; e < E; ++e) vnxt[e] = w[e] * ib;
        }
    }

    /* Solve m_actual x m_actual symmetric tridiagonal eigenproblem via dstevd_ */
    double *Z = (double *)malloc((size_t)m_actual * (size_t)m_actual * sizeof(double));
    double *D_evals = (double *)malloc((size_t)m_actual * sizeof(double));
    double *E_sub = (double *)malloc((size_t)m_actual * sizeof(double));
    memcpy(D_evals, a_diag, (size_t)m_actual * sizeof(double));
    memcpy(E_sub, b_sub, (size_t)m_actual * sizeof(double));

    char jobz = 'V';
    __LAPACK_int m_lp = (__LAPACK_int)m_actual, ldz = m_lp, info = 0;
    double wkopt = 0.0;
    __LAPACK_int iwkopt = 0, lwork = -1, liwork = -1;
    dstevd_(&jobz, &m_lp, D_evals, E_sub, Z, &ldz, &wkopt, &lwork, &iwkopt, &liwork, &info);
    lwork = (__LAPACK_int)wkopt + 64;
    liwork = iwkopt + 64;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    __LAPACK_int *iwork = (__LAPACK_int *)malloc((size_t)liwork * sizeof(__LAPACK_int));
    dstevd_(&jobz, &m_lp, D_evals, E_sub, Z, &ldz, work, &lwork, iwork, &liwork, &info);
    free(work); free(iwork);

    double b_last = (m_actual > 0) ? b_sub[m_actual - 1] : 0.0;
    int k_ret = n_eigs_out < m_actual ? n_eigs_out : m_actual;
    for (int k = 0; k < k_ret; ++k) {
        eigs_out[k] = D_evals[k];
        /* Exact Lanczos Ritz residual bound: ||H y_k - lam_k y_k|| = b_{m-1} * |Z[m-1, k]| */
        resid_out[k] = b_last * fabs(Z[(size_t)(m_actual - 1) + (size_t)k * (size_t)m_actual]);
        if (grad_norm_out) {
            /* Reconstruct Ritz eigenvector y_k = sum_j Z[j, k] * V[j] in strict sequential j order
             * (bitwise deterministic!) and compute exact gradient norm ||d_0^T y_k||_2! */
            const double *zk = Z + (size_t)k * (size_t)m_actual;
            for (int e = 0; e < E; ++e) {
                double acc = 0.0;
                for (int j = 0; j < m_actual; ++j) acc += zk[j] * V[(size_t)j * (size_t)E + (size_t)e];
                w[e] = acc;
            }
            /* Compute div_v = d_0^T w using exact per-vertex CSR pass */
            double gn2 = 0.0;
            for (int v = 0; v < N; ++v) {
                double s = 0.0;
                for (int idx_e = v_off[v]; idx_e < v_off[v + 1]; ++idx_e) {
                    s += (double)v_sgn[idx_e] * w[v_eid[idx_e]];
                }
                gn2 += s * s;
            }
            grad_norm_out[k] = sqrt(gn2);
        }
    }

    free(Z); free(D_evals); free(E_sub);
    free(v_off); free(e_off); free(v_eid); free(v_sgn); free(e_tid); free(e_sgn);
    free(V); free(w); free(div_v); free(curl_t); free(a_diag); free(b_sub); free(ths); free(tks);
    return (info == 0) ? k_ret : -7;
}

int adelic_hodge_delta1_lanczos(
    int N, int E, int T,
    const int32_t *edge_u, const int32_t *edge_v,
    const int32_t *tri_edges, const int8_t *tri_signs,
    double alpha,
    int n_steps,
    int n_eigs_out,
    int n_threads,
    uint64_t seed,
    double *eigs_out,
    double *resid_out
) {
    return adelic_hodge_delta1_lanczos_v2(
        N, E, T, edge_u, edge_v, tri_edges, tri_signs,
        alpha, n_steps, n_eigs_out, n_threads, seed, eigs_out, resid_out, NULL
    );
}

/* =========================================================================
 * Part E: 64-Bit Word-Packed C11 GF(2) Gaussian Elimination & CSS qLDPC Engine
 * ========================================================================= */
int adelic_gf2_rank(int n_rows, int n_cols, const uint64_t *bits_in) {
    if (n_rows <= 0 || n_cols <= 0) return 0;
    int n_words = (n_cols + 63) / 64;
    uint64_t *M = (uint64_t *)malloc((size_t)n_rows * (size_t)n_words * sizeof(uint64_t));
    if (!M) return -1;
    memcpy(M, bits_in, (size_t)n_rows * (size_t)n_words * sizeof(uint64_t));

    int rank = 0;
    for (int col = 0; col < n_cols && rank < n_rows; ++col) {
        int widx = col >> 6;
        uint64_t mask = 1ULL << (col & 63);
        int piv = -1;
        for (int r = rank; r < n_rows; ++r) {
            if (M[(size_t)r * (size_t)n_words + (size_t)widx] & mask) {
                piv = r;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            uint64_t *ra = M + (size_t)rank * (size_t)n_words;
            uint64_t *rb = M + (size_t)piv * (size_t)n_words;
            for (int w = widx; w < n_words; ++w) {
                uint64_t tmp = ra[w]; ra[w] = rb[w]; rb[w] = tmp;
            }
        }
        const uint64_t *rp = M + (size_t)rank * (size_t)n_words;
        for (int r = rank + 1; r < n_rows; ++r) {
            uint64_t *rr = M + (size_t)r * (size_t)n_words;
            if (rr[widx] & mask) {
                for (int w = widx; w < n_words; ++w) rr[w] ^= rp[w];
            }
        }
        ++rank;
    }
    free(M);
    return rank;
}

/* Verify CSS commutativity H_X * H_Z^T == 0 (mod 2) using POPCNT on 64-bit words.
 * Returns number of violating (i, j) pairs (0 == valid CSS quantum code!).
 */
int64_t adelic_gf2_css_orthogonality_violations(
    int mx, int mz, int n_cols,
    const uint64_t *HX_bits,
    const uint64_t *HZ_bits
) {
    if (mx <= 0 || mz <= 0 || n_cols <= 0) return -1;
    int n_words = (n_cols + 63) / 64;
    int64_t viol = 0;
    for (int i = 0; i < mx; ++i) {
        const uint64_t *rx = HX_bits + (size_t)i * (size_t)n_words;
        for (int j = 0; j < mz; ++j) {
            const uint64_t *rz = HZ_bits + (size_t)j * (size_t)n_words;
            int parity = 0;
            for (int w = 0; w < n_words; ++w) {
                parity ^= __builtin_parityll(rx[w] & rz[w]);
            }
            if (parity) ++viol;
        }
    }
    return viol;
}

/* 28T Bitwise-Deterministic Parallel Bit-Flip Iterative Syndrome Decoder Benchmark
 * Evaluates frame error rate (FER) over n_trials independent deterministic RNG trials
 * on a sparse binary parity-check matrix H (given by row-CSR + col-CSR).
 * Each trial uses seed_i = base_seed + i * const => 100% BITWISE 1T == 12T == 28T!
 */
typedef struct {
    int tid;
    int n_threads;
    int m_checks;
    int n_bits;
    const int32_t *row_off;
    const int32_t *row_col;
    const int32_t *col_off;
    const int32_t *col_row;
    double p_err;
    int max_iters;
    int n_trials;
    uint64_t base_seed;
    uint8_t *trial_status; /* 0=exact zero residual, 1=nonzero logical residual, 2=syndrome fail */
} DecodeTask;

static inline uint64_t splitmix64_step(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void *decode_worker(void *arg) {
    DecodeTask *tk = (DecodeTask *)arg;
    int M = tk->m_checks, N = tk->n_bits;
    uint8_t *err = (uint8_t *)malloc((size_t)N);
    uint8_t *syn = (uint8_t *)malloc((size_t)M);
    int32_t *unsat_cnt = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!err || !syn || !unsat_cnt) { free(err); free(syn); free(unsat_cnt); return NULL; }

    uint64_t thresh = (uint64_t)(tk->p_err * (double)(1ULL << 53));

    for (int tr = tk->tid; tr < tk->n_trials; tr += tk->n_threads) {
        uint64_t rng = tk->base_seed ^ ((uint64_t)(tr + 1) * 0x9e3779b97f4a7c15ULL);
        for (int j = 0; j < N; ++j) {
            uint64_t r = splitmix64_step(&rng) >> 11;
            err[j] = (r < thresh) ? 1 : 0;
        }
        int n_syn = 0;
        for (int i = 0; i < M; ++i) {
            uint8_t s = 0;
            for (int k = tk->row_off[i]; k < tk->row_off[i + 1]; ++k) s ^= err[tk->row_col[k]];
            syn[i] = s;
            n_syn += (int)s;
        }

        for (int it = 0; it < tk->max_iters && n_syn > 0; ++it) {
            /* Parallel flip of all bits whose unsatisfied check count strictly exceeds satisfied count */
            int best_score = 0;
            int flipped = 0;
            for (int j = 0; j < N; ++j) {
                int c0 = tk->col_off[j], c1 = tk->col_off[j + 1];
                int deg_j = c1 - c0;
                int unsat = 0;
                for (int k = c0; k < c1; ++k) unsat += (int)syn[tk->col_row[k]];
                unsat_cnt[j] = unsat;
                int score = 2 * unsat - deg_j;
                if (score > best_score) best_score = score;
            }
            if (best_score <= 0) break;
            for (int j = 0; j < N; ++j) {
                int c0 = tk->col_off[j], c1 = tk->col_off[j + 1];
                int deg_j = c1 - c0;
                if (2 * unsat_cnt[j] - deg_j == best_score) {
                    err[j] ^= 1;
                    ++flipped;
                }
            }
            if (!flipped) break;
            n_syn = 0;
            for (int i = 0; i < M; ++i) {
                uint8_t s = 0;
                for (int k = tk->row_off[i]; k < tk->row_off[i + 1]; ++k) s ^= err[tk->row_col[k]];
                syn[i] = s;
                n_syn += (int)s;
            }
        }
        if (n_syn > 0) {
            tk->trial_status[tr] = 2; /* syndrome decoding failed */
        } else {
            int wt = 0;
            for (int j = 0; j < N; ++j) wt += (int)err[j];
            tk->trial_status[tr] = (wt == 0) ? 0 : 1; /* 0 = exact recovery, 1 = residual codeword */
        }
    }
    free(err); free(syn); free(unsat_cnt);
    return NULL;
}

static int validate_csr_bounds(
    int m_checks, int n_bits,
    const int32_t *row_off, const int32_t *row_col,
    const int32_t *col_off, const int32_t *col_row
) {
    if (row_off[0] != 0 || col_off[0] != 0) return -8;
    for (int i = 0; i < m_checks; ++i) {
        if (row_off[i + 1] < row_off[i]) return -8;
        for (int k = row_off[i]; k < row_off[i + 1]; ++k) {
            if (row_col[k] < 0 || row_col[k] >= n_bits) return -8;
        }
    }
    for (int j = 0; j < n_bits; ++j) {
        if (col_off[j + 1] < col_off[j]) return -8;
        for (int k = col_off[j]; k < col_off[j + 1]; ++k) {
            if (col_row[k] < 0 || col_row[k] >= m_checks) return -8;
        }
    }
    return 0;
}

int adelic_qldpc_bitflip_mc(
    int m_checks, int n_bits,
    const int32_t *row_off, const int32_t *row_col,
    const int32_t *col_off, const int32_t *col_row,
    double p_err, int max_iters, int n_trials,
    int n_threads, uint64_t base_seed,
    int32_t counts_out[3] /* [exact_zero, residual_codeword, syn_fail] */
) {
    if (m_checks <= 0 || n_bits <= 0 || n_trials <= 0 || max_iters < 0 || p_err < 0.0 || p_err > 1.0 || !isfinite(p_err)) return -1;
    if (validate_csr_bounds(m_checks, n_bits, row_off, row_col, col_off, col_row) != 0) return -8;
    uint8_t *status = (uint8_t *)calloc((size_t)n_trials, 1);
    int nt = adelic_clamp_threads(n_threads, n_trials);
    pthread_t *ths = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
    DecodeTask *tks = (DecodeTask *)malloc((size_t)nt * sizeof(DecodeTask));
    if (!status || !ths || !tks) { free(status); free(ths); free(tks); return -2; }

    for (int t = 0; t < nt; ++t) {
        tks[t].tid = t; tks[t].n_threads = nt;
        tks[t].m_checks = m_checks; tks[t].n_bits = n_bits;
        tks[t].row_off = row_off; tks[t].row_col = row_col;
        tks[t].col_off = col_off; tks[t].col_row = col_row;
        tks[t].p_err = p_err; tks[t].max_iters = max_iters;
        tks[t].n_trials = n_trials; tks[t].base_seed = base_seed;
        tks[t].trial_status = status;
        if (nt == 1) decode_worker(&tks[0]);
        else pthread_create(&ths[t], NULL, decode_worker, &tks[t]);
    }
    if (nt > 1) {
        for (int t = 0; t < nt; ++t) pthread_join(ths[t], NULL);
    }

    counts_out[0] = counts_out[1] = counts_out[2] = 0;
    for (int tr = 0; tr < n_trials; ++tr) counts_out[status[tr]]++;
    free(status); free(ths); free(tks);
    return 0;
}

/* =========================================================================
 * Part F: 28T Bitwise-Deterministic Native C11 True Quantum CSS
 * Logical-Error-Rate (LER) Bit-Flip Decoder.
 * Given H_check (CSR) and precomputed GF(2) RREF of dual stabilizer matrix H_dual,
 * classifies each trial into:
 *   0 = exact zero residual (success)
 *   1 = nonzero residual in Row(H_dual) (harmless stabilizer — quantum success)
 *   2 = nonzero residual in ker(H_check) \ Row(H_dual) (true logical error)
 *   3 = syndrome decoding failure (logical error)
 * ========================================================================= */
typedef struct {
    int tid;
    int n_threads;
    int m_checks;
    int n_bits;
    int n_words;
    const int32_t *row_off;
    const int32_t *row_col;
    const int32_t *col_off;
    const int32_t *col_row;
    int r_dual;
    const int32_t *dual_piv_cols;
    const uint64_t *dual_rref_bits; /* r_dual x n_words */
    double p_err;
    int max_iters;
    int n_trials;
    uint64_t base_seed;
    uint8_t *trial_status;
} CssDecodeTask;

static void *css_decode_worker(void *arg) {
    CssDecodeTask *tk = (CssDecodeTask *)arg;
    int M = tk->m_checks, N = tk->n_bits, nw = tk->n_words;
    uint8_t *err = (uint8_t *)malloc((size_t)N);
    uint8_t *syn = (uint8_t *)malloc((size_t)M);
    int32_t *unsat_cnt = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    uint64_t *ebits = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
    if (!err || !syn || !unsat_cnt || !ebits) {
        free(err); free(syn); free(unsat_cnt); free(ebits);
        return NULL;
    }

    uint64_t thresh = (uint64_t)(tk->p_err * (double)(1ULL << 53));

    for (int tr = tk->tid; tr < tk->n_trials; tr += tk->n_threads) {
        uint64_t rng = tk->base_seed ^ ((uint64_t)(tr + 1) * 0x9e3779b97f4a7c15ULL);
        for (int j = 0; j < N; ++j) {
            uint64_t r = splitmix64_step(&rng) >> 11;
            err[j] = (r < thresh) ? 1 : 0;
        }
        int n_syn = 0;
        for (int i = 0; i < M; ++i) {
            uint8_t s = 0;
            for (int k = tk->row_off[i]; k < tk->row_off[i + 1]; ++k) s ^= err[tk->row_col[k]];
            syn[i] = s;
            n_syn += (int)s;
        }

        for (int it = 0; it < tk->max_iters && n_syn > 0; ++it) {
            int best_score = 0;
            int flipped = 0;
            for (int j = 0; j < N; ++j) {
                int c0 = tk->col_off[j], c1 = tk->col_off[j + 1];
                int deg_j = c1 - c0;
                int unsat = 0;
                for (int k = c0; k < c1; ++k) unsat += (int)syn[tk->col_row[k]];
                unsat_cnt[j] = unsat;
                int score = 2 * unsat - deg_j;
                if (score > best_score) best_score = score;
            }
            if (best_score <= 0) break;
            for (int j = 0; j < N; ++j) {
                int c0 = tk->col_off[j], c1 = tk->col_off[j + 1];
                int deg_j = c1 - c0;
                if (2 * unsat_cnt[j] - deg_j == best_score) {
                    err[j] ^= 1;
                    ++flipped;
                }
            }
            if (!flipped) break;
            n_syn = 0;
            for (int i = 0; i < M; ++i) {
                uint8_t s = 0;
                for (int k = tk->row_off[i]; k < tk->row_off[i + 1]; ++k) s ^= err[tk->row_col[k]];
                syn[i] = s;
                n_syn += (int)s;
            }
        }
        if (n_syn > 0) {
            tk->trial_status[tr] = 3;
        } else {
            int wt = 0;
            for (int j = 0; j < N; ++j) wt += (int)err[j];
            if (wt == 0) {
                tk->trial_status[tr] = 0;
            } else {
                /* Pack residual error into 64-bit words and reduce mod Row(H_dual) */
                memset(ebits, 0, (size_t)nw * sizeof(uint64_t));
                for (int j = 0; j < N; ++j) {
                    if (err[j]) ebits[j >> 6] |= (1ULL << (j & 63));
                }
                for (int r = 0; r < tk->r_dual; ++r) {
                    int pcol = tk->dual_piv_cols[r];
                    if (ebits[pcol >> 6] & (1ULL << (pcol & 63))) {
                        const uint64_t *rrow = tk->dual_rref_bits + (size_t)r * (size_t)nw;
                        for (int w = 0; w < nw; ++w) ebits[w] ^= rrow[w];
                    }
                }
                uint64_t rem = 0;
                for (int w = 0; w < nw; ++w) rem |= ebits[w];
                tk->trial_status[tr] = (rem == 0ULL) ? 1 : 2;
            }
        }
    }
    free(err); free(syn); free(unsat_cnt); free(ebits);
    return NULL;
}

int adelic_qldpc_css_decode_mc(
    int m_checks, int n_bits,
    const int32_t *row_off, const int32_t *row_col,
    const int32_t *col_off, const int32_t *col_row,
    int r_dual, const int32_t *dual_piv_cols, const uint64_t *dual_rref_bits,
    double p_err, int max_iters, int n_trials,
    int n_threads, uint64_t base_seed,
    int32_t counts_out[4] /* [exact_zero, harmless_stabilizer, true_logical_err, syn_fail] */
) {
    if (m_checks <= 0 || n_bits <= 0 || r_dual < 0 || n_trials <= 0 || max_iters < 0 || p_err < 0.0 || p_err > 1.0 || !isfinite(p_err)) return -1;
    if (validate_csr_bounds(m_checks, n_bits, row_off, row_col, col_off, col_row) != 0) return -8;
    for (int r = 0; r < r_dual; ++r) {
        if (dual_piv_cols[r] < 0 || dual_piv_cols[r] >= n_bits) return -8;
    }
    int nw = (n_bits + 63) / 64;
    uint8_t *status = (uint8_t *)calloc((size_t)n_trials, 1);
    int nt = adelic_clamp_threads(n_threads, n_trials);
    pthread_t *ths = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
    CssDecodeTask *tks = (CssDecodeTask *)malloc((size_t)nt * sizeof(CssDecodeTask));
    if (!status || !ths || !tks) { free(status); free(ths); free(tks); return -2; }

    for (int t = 0; t < nt; ++t) {
        tks[t].tid = t; tks[t].n_threads = nt;
        tks[t].m_checks = m_checks; tks[t].n_bits = n_bits; tks[t].n_words = nw;
        tks[t].row_off = row_off; tks[t].row_col = row_col;
        tks[t].col_off = col_off; tks[t].col_row = col_row;
        tks[t].r_dual = r_dual; tks[t].dual_piv_cols = dual_piv_cols;
        tks[t].dual_rref_bits = dual_rref_bits;
        tks[t].p_err = p_err; tks[t].max_iters = max_iters;
        tks[t].n_trials = n_trials; tks[t].base_seed = base_seed;
        tks[t].trial_status = status;
        if (nt == 1) css_decode_worker(&tks[0]);
        else pthread_create(&ths[t], NULL, css_decode_worker, &tks[t]);
    }
    if (nt > 1) {
        for (int t = 0; t < nt; ++t) pthread_join(ths[t], NULL);
    }

    counts_out[0] = counts_out[1] = counts_out[2] = counts_out[3] = 0;
    for (int tr = 0; tr < n_trials; ++tr) counts_out[status[tr]]++;
    free(status); free(ths); free(tks);
    return 0;
}
