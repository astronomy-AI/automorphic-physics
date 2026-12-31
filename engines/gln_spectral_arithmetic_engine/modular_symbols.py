"""
gln_spectral_arithmetic_engine v1.0.2 — modular_symbols.py (Pillar 1)
Universal Exact Classical Modular Symbols S_k(Gamma_0(N), chi) & Hecke Eigenform Engine:
  - Arbitrary level N >= 1, arbitrary weight k >= 2 (even & odd!), arbitrary Dirichlet character chi
  - Exact Stein-Merel 2-term / 3-term / star-involution quotient & exact boundary map delta -> cuspidal S_k
  - Automatic Galois-irreducible Hecke decomposition (both rational Q and irrational number fields K_f!)
  - Multi-prime 62-bit CRT lifting & 28T bitwise-deterministic C11 Hecke eigenvalue extraction (p <= 5000+!)
"""
from __future__ import annotations

import ctypes
import math
from math import gcd
import numpy as np
import sympy as sp

from ._core import LIB, c_int, c_u64, ip, u64p, kronecker_symbol, primes_up_to, resolve_threads, validate_kronecker_conductor


def _pick_prime(preferred: int | None = None, order_div: int = 2) -> int:
    if preferred is not None:
        return int(preferred)
    if order_div <= 2:
        return 2305843009213693951  # 2^61 - 1 (Mersenne prime)
    cand = ((1 << 61) - 1) - (((1 << 61) - 2) % order_div)
    while cand > 10**9:
        if sp.isprime(cand):
            return int(cand)
        cand -= order_div
    raise RuntimeError(f"Could not find 61-bit prime == 1 mod {order_div}")


def _get_crt_primes(count: int, first_mod: int) -> list[int]:
    """Return `count` distinct 61-bit primes starting with `first_mod`."""
    out = [int(first_mod)]
    cand = (1 << 61) - 1
    while len(out) < count:
        if cand not in out and sp.isprime(cand):
            out.append(int(cand))
        cand -= 2
    return out


def _crt_combine(residues: list[int], moduli: list[int], signed: bool = True) -> int:
    """Exact Garner CRT combining residues mod distinct primes into signed (-M/2, M/2] or unsigned [0, M)."""
    val = int(residues[0]) % int(moduli[0])
    M = int(moduli[0])
    for r, p in zip(residues[1:], moduli[1:]):
        p_i = int(p)
        r_i = int(r) % p_i
        inv = pow(M % p_i, p_i - 2, p_i)
        t = ((r_i - val) % p_i) * inv % p_i
        val += t * M
        M *= p_i
    if signed and val > M // 2:
        val -= M
    return val


def make_kronecker_chi_table(N: int, chi_disc: int, mod: int) -> np.ndarray:
    """Build chi_table[u] = (chi_disc / u) mod P for u in 0..N-1 (with gcd(u, N) == 1)."""
    tbl = np.zeros(N, dtype=np.uint64)
    for u in range(N):
        if gcd(u, N) == 1:
            if chi_disc == 1:
                tbl[u] = 1
            else:
                v = kronecker_symbol(chi_disc, u)
                tbl[u] = 1 if v == 1 else ((mod - 1) if v == -1 else 0)
    return tbl


def _mod_rref_nullspace(M: np.ndarray, mod: int) -> np.ndarray:
    """Exact nullspace basis of (rows x cols) matrix M over F_mod; returns (cols x nullity) uint64."""
    A = [[int(x) % mod for x in row] for row in M]
    n_rows = len(A)
    n_cols = len(A[0]) if n_rows else 0
    piv_cols = []
    r = 0
    for c in range(n_cols):
        piv = None
        for i in range(r, n_rows):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], mod - 2, mod)
        row_r = [(v * inv) % mod for v in A[r]]
        A[r] = row_r
        for i in range(n_rows):
            if i != r and A[i][c] != 0:
                fac = A[i][c]
                ri = A[i]
                for j in range(c, n_cols):
                    if row_r[j]:
                        ri[j] = (ri[j] - fac * row_r[j]) % mod
        piv_cols.append(c)
        r += 1
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    nullity = len(free_cols)
    basis = np.zeros((n_cols, nullity), dtype=np.uint64)
    for fi, fc in enumerate(free_cols):
        basis[fc, fi] = 1
        for row_i, pc in enumerate(piv_cols):
            val = A[row_i][fc]
            if val:
                basis[pc, fi] = (mod - val) % mod
    return basis


def _mod_mat_inv(M: np.ndarray, mod: int) -> np.ndarray:
    """Exact inverse of square matrix M over F_mod."""
    n = M.shape[0]
    A = [[int(M[i, j]) % mod for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next((i for i in range(col, n) if A[i][col] != 0), None)
        if piv is None:
            raise ValueError("Matrix is singular mod P")
        A[col], A[piv] = A[piv], A[col]
        inv = pow(A[col][col], mod - 2, mod)
        rc = [(v * inv) % mod for v in A[col]]
        A[col] = rc
        for i in range(n):
            if i != col and A[i][col] != 0:
                fac = A[i][col]
                ri = A[i]
                for j in range(col, 2 * n):
                    if rc[j]:
                        ri[j] = (ri[j] - fac * rc[j]) % mod
    out = np.zeros((n, n), dtype=np.uint64)
    for i in range(n):
        for j in range(n):
            out[i, j] = A[i][n + j]
    return out


def _mod_mat_mul(A: np.ndarray, B: np.ndarray, mod: int) -> np.ndarray:
    r, k = A.shape
    _, c = B.shape
    out = np.zeros((r, c), dtype=np.uint64)
    for i in range(r):
        for j in range(c):
            s = 0
            for t in range(k):
                if A[i, t] and B[t, j]:
                    s = (s + int(A[i, t]) * int(B[t, j])) % mod
            out[i, j] = s
    return out


def _mod_charpoly(M: np.ndarray, mod: int) -> list[int]:
    """Exact characteristic polynomial det(x*I - M) mod P via Hessenberg reduction (returns coeffs [c_0, c_1, ..., c_n=1])."""
    n = M.shape[0]
    if n == 0:
        return [1]
    A = [[int(M[i, j]) % mod for j in range(n)] for i in range(n)]
    # Reduce to upper Hessenberg form over F_mod
    for k in range(n - 2):
        piv = next((i for i in range(k + 1, n) if A[i][k] != 0), None)
        if piv is None:
            continue
        if piv != k + 1:
            A[k + 1], A[piv] = A[piv], A[k + 1]
            for i in range(n):
                A[i][k + 1], A[i][piv] = A[i][piv], A[i][k + 1]
        inv = pow(A[k + 1][k], mod - 2, mod)
        for i in range(k + 2, n):
            if A[i][k] != 0:
                u = (A[i][k] * inv) % mod
                # Row i -= u * Row (k+1)
                for j in range(k, n):
                    A[i][j] = (A[i][j] - u * A[k + 1][j]) % mod
                # Col (k+1) += u * Col i
                for j in range(n):
                    A[j][k + 1] = (A[j][k + 1] + u * A[j][i]) % mod
    # Recurrence p_0 = 1, p_m(x) = (x - A[m-1][m-1]) p_{m-1}(x) - sum_{j=1}^{m-1} prod_{r=j}^{m-1} A[r][r-1] * A[j-1][m-1] * p_{j-1}(x)
    polys = [[1]]
    for m in range(1, n + 1):
        prev = polys[m - 1]
        # (x - A[m-1][m-1]) * prev
        pm = [0] * (m + 1)
        d = A[m - 1][m - 1]
        for j in range(m):
            pm[j + 1] = (pm[j + 1] + prev[j]) % mod
            pm[j] = (pm[j] - d * prev[j]) % mod
        prod_sub = 1
        for j in range(m - 1, 0, -1):
            prod_sub = (prod_sub * A[j][j - 1]) % mod
            if prod_sub == 0:
                break
            coeff = (prod_sub * A[j - 1][m - 1]) % mod
            if coeff:
                pj = polys[j - 1]
                for r in range(len(pj)):
                    pm[r] = (pm[r] - coeff * pj[r]) % mod
        polys.append(pm)
    return polys[n]


def _poly_eval_mat(coeffs: list[int], M: np.ndarray, mod: int) -> np.ndarray:
    """Evaluate polynomial sum c_j M^j mod P via Horner's method."""
    n = M.shape[0]
    res = np.zeros((n, n), dtype=np.uint64)
    for c in reversed(coeffs):
        res = _mod_mat_mul(res, M, mod)
        if c % mod:
            cv = c % mod
            for i in range(n):
                res[i, i] = (int(res[i, i]) + cv) % mod
    return res


def _center_lift(val: int, mod: int) -> int:
    v = int(val) % mod
    return v - mod if v > mod // 2 else v


def _lift_sl2z(c0: int, d0: int, N: int) -> tuple[int, int, int, int]:
    """Lift (c0, d0) mod N with gcd(c0, d0, N)=1 to [[a, b], [c, d]] in SL_2(Z)."""
    c, d = int(c0), int(d0)
    while gcd(c, d) != 1:
        d += N
    # Extended gcd: a*d - b*c = 1
    old_r, r = d, c
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_s, old_t = -old_s, -old_t
    return (old_s, -old_t, c, d)


def _canonical_cusp_gamma0N(
    a: int, c: int, N: int, chi_table: np.ndarray, k: int, sign: int, mod: int
) -> tuple[tuple[int, int, int], int] | None:
    """Exact oriented <Gamma_0(N), I>-equivalence class of cusp [(a, c)] in B_k(Gamma_0(N), chi)^{sign} (Stein Prop 8.15).
    Preserves oriented (-1)^m signs cleanly for BOTH even and odd weights k >= 2:
      1) gamma = [[x, y], [N*z, w]] in Gamma_0(N): [(a, c)] = chi(w)^{-1} * [(w^{-1} a mod g_c, w c' mod M)]
         (Note: gamma = -I has w = -1, sending (a, c) -> (-a, -c) with factor chi(-1)^{-1} = (-1)^k automatically!)
      2) Star-involution I = [[-1, 0], [0, 1]]: g_I = [[a, -b], [-c, d]] has g_I(inf) = (a, -c) = -(-a, c),
         so (-1)^m * [(a, -c)] = (-1)^{2m} [(-a, c)] = +[(-a, c)] => [(a, c)] = sign * [(-a, c)]!
    Returns (cusp_key, factor_mod_P) or None if any stabilizer forces the boundary symbol to vanish."""
    g0 = gcd(abs(a), abs(c))
    if g0 > 1:
        a //= g0
        c //= g0
    gc = gcd(abs(c), N)
    M = N // gc
    cp = (c // gc) % M if M > 1 else 0
    ap = a % gc if gc > 1 else 0

    i_shifts = [(1, 1)]
    if sign != 0:
        fac_I = 1 if sign == 1 else (mod - 1)
        i_shifts.append((-1, fac_I))

    best_key = None
    best_fac = 1
    for w in range(1, N + 1):
        wm = w % N
        if gcd(wm, N) != 1:
            continue
        inv_w = pow(wm, -1, N)
        chi_w = int(chi_table[wm])
        inv_chi_w = pow(chi_w, mod - 2, mod)
        for s_a, fac_s in i_shifts:
            an = (s_a * inv_w * ap) % gc if gc > 1 else 0
            cn = (wm * cp) % M if M > 1 else 0
            total_fac = (inv_chi_w * fac_s) % mod
            if an == ap and cn == cp:
                if total_fac != 1:
                    return None
            key = (gc, an, cn)
            if best_key is None or key < best_key:
                best_key = key
                best_fac = total_fac
    return best_key, best_fac


class ModularSymbolsSpace:
    """
    Universal exact classical modular symbols space M_k(Gamma_0(N), chi)^{sign} over F_P
    with exact cuspidal subspace S_k(Gamma_0(N), chi)^{sign}, Hecke operators T_p,
    Atkin-Lehner involutions W_Q, and automatic rational + irrational eigenform decomposition!
    """

    def __init__(
        self,
        N: int,
        k: int,
        chi_disc: int = 1,
        chi_table: np.ndarray | None = None,
        sign: int = 1,
        mod: int | None = None,
    ):
        if N < 1 or k < 2:
            raise ValueError(f"Require N >= 1 and k >= 2, got N={N}, k={k}")
        if sign not in (-1, 0, 1):
            raise ValueError(f"sign must be +1, -1, or 0, got {sign}")
        self.N = int(N)
        self.k = int(k)
        self.m = int(k - 2)
        self.w = int(k - 1)
        self.chi_disc = int(chi_disc)
        self.sign = int(sign)
        self.mod = _pick_prime(mod, order_div=2)
        self._custom_chi = chi_table is not None
        self._aux_cache: dict[int, ModularSymbolsSpace] = {self.mod: self}
        self._hp_cusp_cache: dict[int, np.ndarray] = {}

        if chi_table is not None:
            raw_list = [int(v) for v in chi_table]
            if len(raw_list) != self.N:
                raise ValueError(f"chi_table must have length N={self.N}, got {len(raw_list)}")
            # Reduce signed Python ints mod self.mod BEFORE uint64 conversion (fixes negative -1 -> 7 wraparound!)
            self.chi_table = np.array([v % self.mod for v in raw_list], dtype=np.uint64)
            # Validate chi_table is a genuine multiplicative homomorphism on (Z/NZ)^*
            units = [u for u in range(1, self.N + 1) if gcd(u, self.N) == 1]
            if self.N > 1:
                if int(self.chi_table[1 % self.N]) != 1:
                    raise ValueError(f"chi_table[1] must equal 1 mod P, got {int(self.chi_table[1 % self.N])}")
                # Check multiplicativity on generators/pairs (sample up to 64 units for speed)
                u_chk = units[:32]
                for u1 in u_chk:
                    v1 = int(self.chi_table[u1 % self.N])
                    if v1 == 0:
                        raise ValueError(f"chi_table[{u1 % self.N}] == 0 on unit coprime to N={self.N}")
                    for u2 in u_chk:
                        v2 = int(self.chi_table[u2 % self.N])
                        vp = int(self.chi_table[(u1 * u2) % self.N])
                        if (v1 * v2) % self.mod != vp:
                            raise ValueError(
                                f"chi_table is not multiplicative mod N={self.N}: "
                                f"chi({u1})*chi({u2}) != chi({(u1*u2)%self.N}) mod P"
                            )
        else:
            validate_kronecker_conductor(self.N, self.chi_disc)
            self.chi_table = make_kronecker_chi_table(self.N, self.chi_disc, self.mod)

        # Check parity compatibility: chi(-1) must equal (-1)^k
        chi_m1 = int(self.chi_table[(-1) % self.N])
        expected_m1 = 1 if (self.k % 2 == 0) else (self.mod - 1)
        if self.N > 1 and chi_m1 != expected_m1:
            raise ValueError(
                f"Parity mismatch: weight k={k} requires chi(-1)={(-1)**k}, "
                f"but chi_disc={chi_disc} has chi(-1)={1 if chi_m1 == 1 else -1}."
            )

        # 1. Build P^1(Z/NZ) + Nebentypus lookup tables in C11
        max_p1 = self.N * self.N
        reps_c = np.empty(max_p1, dtype=np.int32)
        reps_d = np.empty(max_p1, dtype=np.int32)
        p1_idx = np.empty(self.N * self.N, dtype=np.int32)
        p1_chi = np.empty(self.N * self.N, dtype=np.uint64)
        n_p1 = LIB.sa_ms_build_p1(
            self.N,
            c_u64(self.mod),
            self.chi_table.ctypes.data_as(u64p),
            reps_c.ctypes.data_as(ip),
            reps_d.ctypes.data_as(ip),
            p1_idx.ctypes.data_as(ip),
            p1_chi.ctypes.data_as(u64p),
        )
        if n_p1 < 1:
            raise RuntimeError("sa_ms_build_p1 failed")
        self.n_p1 = int(n_p1)
        self.reps_c = np.ascontiguousarray(reps_c[:n_p1], dtype=np.int32)
        self.reps_d = np.ascontiguousarray(reps_d[:n_p1], dtype=np.int32)
        self.p1_idx = np.ascontiguousarray(p1_idx, dtype=np.int32)
        self.p1_chi = np.ascontiguousarray(p1_chi, dtype=np.uint64)

        # 2. Build Manin-symbol quotient in C11
        n_sym = self.w * self.n_p1
        free_cols = np.empty(n_sym, dtype=np.int32)
        # Estimate upper bound for dim: n_sym is safe if small, otherwise query via two-pass?
        # Wait: allocate proj of size n_sym * (n_sym // 2 + 16) -> Wait: for N=256, k=4, n_sym=1152, dim~128!
        # Let's allocate exact worst-case cap: min(n_sym, n_sym // 2 + 64) for sign != 0!
        proj_buf = np.empty(n_sym * n_sym, dtype=np.uint64)
        dim = LIB.sa_ms_build_quotient(
            self.N,
            self.k,
            self.sign,
            c_u64(self.mod),
            self.n_p1,
            self.reps_c.ctypes.data_as(ip),
            self.reps_d.ctypes.data_as(ip),
            self.p1_idx.ctypes.data_as(ip),
            self.p1_chi.ctypes.data_as(u64p),
            free_cols.ctypes.data_as(ip),
            proj_buf.ctypes.data_as(u64p),
        )
        if dim < 0:
            raise RuntimeError("sa_ms_build_quotient failed")
        self.dim = int(dim)
        self.free_cols = np.ascontiguousarray(free_cols[:dim], dtype=np.int32)
        self.proj = np.ascontiguousarray(proj_buf[: n_sym * dim].reshape(n_sym, dim), dtype=np.uint64)

        # 3. Compute exact boundary map delta -> cuspidal subspace S_k(Gamma_0(N), chi)^{sign}
        self._cusp_basis = None
        self._cusp_pinv = None
        self._build_cuspidal_subspace()

    def _build_cuspidal_subspace(self) -> None:
        if self.dim == 0:
            self.dim_cusp = 0
            self._cusp_basis = np.zeros((0, 0), dtype=np.uint64)
            self._cusp_pinv = np.zeros((0, 0), dtype=np.uint64)
            return
        # Map each free basis symbol fc = u*w + i -> boundary delta([X^i Y^{m-i}, g_u])!
        # Recall Stein Prop 8.15:
        #   [X^i Y^{m-i}, g] = g * (X^i Y^{m-i} {0, inf}) -> boundary = g*(X^i Y^{m-i} {inf}) - g*(X^i Y^{m-i} {0})
        #   In B_k(Gamma_0(N), chi):
        #     X^i Y^{m-i} {inf} vanishes unless i == m (X^m {inf} -> [g(inf)] = [a/c])
        #     X^i Y^{m-i} {0}   vanishes unless i == 0 (Y^m {0}   -> [g(0)]   = [b/d] with (-1)^m? Check S: Y^m{0} = S*(X^m{inf}),
        #       wait: S = [[0,-1],[1,0]] acts on (X,Y) by (-Y, X), so S*(X^m{inf}) = (-Y)^m {0} = (-1)^m Y^m {0}!
        #       Actually for k=2 (m=0): delta([1, g]) = [g(inf)] - [g(0)].
        #       For k>2 (m>0): delta([X^m, g]) = +[g(inf)], delta([Y^m, g]) = -(-1)^m [g(0)]!
        #       Let's check sign consistency with S-relation x + x|S = 0:
        #         Take x = [X^m, g]. Then x|S = [(-Y)^m, gS] = (-1)^m [Y^m, gS].
        #         delta(x)   = +[g(inf)].
        #         delta(x|S) = (-1)^m * delta([Y^m, gS]) = (-1)^m * (-(-1)^m [gS(0)]) = -[g(inf)]!
        #         So delta(x + x|S) = [g(inf)] - [g(inf)] = 0 IDENTICALLY!!
        #       AND check T-relation x + x|T + x|T^2 = 0 (for m=0):
        #         delta([1,g] + [1,gT] + [1,gT^2]) = ([g(inf)]-[g(0)]) + ([g(0)]-[g(1)]) + ([g(1)]-[g(inf)]) = 0!!
        cusp_map: dict[tuple[int, int, int], int] = {}
        rows_bdy: list[dict[int, int]] = []
        mod = self.mod
        sgn_0 = mod - 1  # -1 mod P identically for all weights k >= 2 (oriented cusps!)

        for fi in range(self.dim):
            fc = int(self.free_cols[fi])
            u_idx = fc // self.w
            i_sym = fc % self.w
            entry: dict[int, int] = {}
            if i_sym == self.m or i_sym == 0:
                a, b, c, d = _lift_sl2z(int(self.reps_c[u_idx]), int(self.reps_d[u_idx]), self.N)
                if i_sym == self.m:
                    res = _canonical_cusp_gamma0N(a, c, self.N, self.chi_table, self.k, self.sign, mod)
                    if res is not None:
                        key, fac = res
                        cid = cusp_map.setdefault(key, len(cusp_map))
                        entry[cid] = (entry.get(cid, 0) + fac) % mod
                if i_sym == 0:
                    res = _canonical_cusp_gamma0N(b, d, self.N, self.chi_table, self.k, self.sign, mod)
                    if res is not None:
                        key, fac = res
                        cid = cusp_map.setdefault(key, len(cusp_map))
                        entry[cid] = (entry.get(cid, 0) + sgn_0 * fac) % mod
            rows_bdy.append(entry)

        n_cusps_bdy = len(cusp_map)
        if n_cusps_bdy == 0:
            self.dim_cusp = self.dim
            self._cusp_basis = np.eye(self.dim, dtype=np.uint64)
            self._cusp_pinv = np.eye(self.dim, dtype=np.uint64)
            return

        B = np.zeros((n_cusps_bdy, self.dim), dtype=np.uint64)
        for fi, ent in enumerate(rows_bdy):
            for cid, val in ent.items():
                B[cid, fi] = val % mod

        basis = _mod_rref_nullspace(B, mod)  # (dim x dim_cusp)
        self.dim_cusp = int(basis.shape[1])
        self._cusp_basis = np.ascontiguousarray(basis, dtype=np.uint64)

        # Build left inverse P_cusp (dim_cusp x dim) such that P_cusp * basis = I_{dim_cusp}!
        if self.dim_cusp > 0:
            # Find pivot rows of basis (the free_cols of B are literally identity rows in basis!)
            piv_rows = []
            for r in range(self.dim):
                if len(piv_rows) == self.dim_cusp:
                    break
                # Select linearly independent rows (since basis from rref_nullspace has identity on free_cols!)
                if int(np.count_nonzero(basis[r])) == 1 and int(basis[r, len(piv_rows)]) == 1:
                    piv_rows.append(r)
            if len(piv_rows) == self.dim_cusp:
                pinv = np.zeros((self.dim_cusp, self.dim), dtype=np.uint64)
                for j, pr in enumerate(piv_rows):
                    pinv[j, pr] = 1
                self._cusp_pinv = pinv
            else:
                # General fallback via row selection + inverse
                sel = []
                cur = []
                for r in range(self.dim):
                    cand = cur + [basis[r]]
                    if len(_mod_rref_nullspace(np.array(cand, dtype=np.uint64), mod)[0]) == self.dim_cusp - len(cand):
                        cur = cand
                        sel.append(r)
                        if len(sel) == self.dim_cusp:
                            break
                sub_inv = _mod_mat_inv(basis[sel, :], mod)
                pinv = np.zeros((self.dim_cusp, self.dim), dtype=np.uint64)
                for j, sr in enumerate(sel):
                    pinv[:, sr] = sub_inv[:, j]
                self._cusp_pinv = pinv
        else:
            self._cusp_pinv = np.zeros((0, self.dim), dtype=np.uint64)

    def hecke_matrix(self, p: int, cuspidal: bool = True, n_threads: int | None = None) -> np.ndarray:
        """Compute exact Hecke matrix T_p mod P on M_k (cuspidal=False) or S_k (cuspidal=True)."""
        nt = resolve_threads(n_threads)
        if self.dim == 0:
            return np.zeros((0, 0), dtype=np.uint64)
        H = np.empty((self.dim, self.dim), dtype=np.uint64)
        rc = LIB.sa_ms_hecke_matrix(
            self.N, self.k, int(p), c_u64(self.mod), self.dim,
            self.reps_c.ctypes.data_as(ip), self.reps_d.ctypes.data_as(ip),
            self.p1_idx.ctypes.data_as(ip), self.p1_chi.ctypes.data_as(u64p),
            self.free_cols.ctypes.data_as(ip), self.proj.ctypes.data_as(u64p),
            H.ctypes.data_as(u64p), nt,
        )
        if rc != 0:
            raise ValueError(f"sa_ms_hecke_matrix failed (rc={rc}) for N={self.N}, p={p}")
        if not cuspidal:
            return H
        if self.dim_cusp == 0:
            return np.zeros((0, 0), dtype=np.uint64)
        # Restrict H to S_k: H_cusp = pinv * H * basis
        HB = _mod_mat_mul(H, self._cusp_basis, self.mod)
        return _mod_mat_mul(self._cusp_pinv, HB, self.mod)

    def atkin_lehner_matrix(self, Q: int, cuspidal: bool = True) -> np.ndarray:
        """Compute exact unnormalized Atkin-Lehner matrix W_Q (W_Q^2 = chi_Q(-1)*chi_{N/Q}(Q)*Q^{k-2}*I)
        via continued fractions.
        Guards:
          - Requires Q || N (Q | N and gcd(Q, N/Q) == 1).
          - Requires chi_Q to be real (chi_Q^2 == 1), since W_Q maps M_k(N, chi_Q*chi_M) -> M_k(N, conj(chi_Q)*chi_M).
          - Requires sign == 0 whenever chi_Q(-1) == -1, because I * W_Q = chi_Q(-1) * W_Q * I maps M_k^+ <-> M_k^-!"""
        Q = int(Q)
        if Q < 1 or self.N % Q != 0 or gcd(Q, self.N // Q) != 1:
            raise ValueError(f"Atkin-Lehner W_Q requires Q || N (got N={self.N}, Q={Q})")
        M_div = self.N // Q
        # Verify chi_Q is real and check chi_Q(-1) compatibility with self.sign!
        if Q > 1 and self.N > 1:
            # Find u_Q == -1 mod Q, 1 mod M_div via CRT
            inv_M = pow(M_div % Q, -1, Q) if M_div > 1 else 1
            # For any u coprime to Q, lift u_Q = 1 + M_div * ((u - 1) * inv_M mod Q) mod N
            for u in range(1, Q):
                if gcd(u, Q) != 1:
                    continue
                uQ = (1 + M_div * (((u - 1) * inv_M) % Q)) % self.N
                cv = int(self.chi_table[uQ])
                if (cv * cv) % self.mod != 1:
                    raise ValueError(
                        f"W_{Q} is not an endomorphism of M_{self.k}(Gamma_0({self.N}), chi): "
                        f"local character chi_{Q} is non-real (chi_{Q}({u})^2 != 1), so W_{Q} maps to conj(chi_{Q})*chi_{M_div}."
                    )
            uQ_m1 = (1 + M_div * (((Q - 2) * inv_M) % Q)) % self.N
            chiQ_m1 = int(self.chi_table[uQ_m1])
            if self.sign != 0 and chiQ_m1 != 1:
                raise ValueError(
                    f"Atkin-Lehner W_{Q} anti-commutes with star involution I (chi_{Q}(-1) = -1, so W_{Q} maps M_k^+ <-> M_k^-). "
                    f"Construct ModularSymbolsSpace(N={self.N}, k={self.k}, chi_disc={self.chi_disc}, sign=0) to compute W_{Q}."
                )
        if self.dim == 0:
            return np.zeros((0, 0), dtype=np.uint64)
        W = np.empty((self.dim, self.dim), dtype=np.uint64)
        rc = LIB.sa_ms_atkin_lehner_exact(
            self.N, self.k, Q, c_u64(self.mod), self.dim,
            self.reps_c.ctypes.data_as(ip), self.reps_d.ctypes.data_as(ip),
            self.p1_idx.ctypes.data_as(ip), self.p1_chi.ctypes.data_as(u64p),
            self.free_cols.ctypes.data_as(ip), self.proj.ctypes.data_as(u64p),
            W.ctypes.data_as(u64p),
        )
        if rc != 0:
            raise ValueError(f"sa_ms_atkin_lehner_exact failed (rc={rc}) for N={self.N}, Q={Q}")
        if not cuspidal:
            return W
        if self.dim_cusp == 0:
            return np.zeros((0, 0), dtype=np.uint64)
        WB = _mod_mat_mul(W, self._cusp_basis, self.mod)
        return _mod_mat_mul(self._cusp_pinv, WB, self.mod)

    def _project_subspace_eigen_batch(
        self,
        V_full: np.ndarray,
        primes: list[int],
        n_threads: int | None = None,
    ) -> dict[int, np.ndarray]:
        """Fast C11 parallel projection of T_p onto a d-dimensional Hecke-invariant subspace V_full (dim x d).
        Returns {p: d x d exact matrix of T_p acting on V_full mod P}."""
        nt = resolve_threads(n_threads)
        d = V_full.shape[1]
        mod = self.mod

        # Pick d linearly independent pivot rows of V_full!
        piv_rows = []
        sub_rows = []
        for r in range(self.dim):
            cand = sub_rows + [V_full[r]]
            if len(_mod_rref_nullspace(np.array(cand, dtype=np.uint64), mod)[0]) == d - len(cand):
                sub_rows = cand
                piv_rows.append(r)
                if len(piv_rows) == d:
                    break
        if len(piv_rows) != d:
            raise ValueError("Subspace basis V_full is not full column rank")
        V_piv_inv = _mod_mat_inv(V_full[piv_rows, :], mod)  # d x d

        # Sparse nonzero coordinates across all d columns of V_full
        nz_mask = np.any(V_full != 0, axis=1)
        nz_fis = np.nonzero(nz_mask)[0]
        n_nz = len(nz_fis)
        nz_c = np.array([self.reps_c[int(self.free_cols[fi]) // self.w] for fi in nz_fis], dtype=np.int32)
        nz_d = np.array([self.reps_d[int(self.free_cols[fi]) // self.w] for fi in nz_fis], dtype=np.int32)
        nz_i = np.array([int(self.free_cols[fi]) % self.w for fi in nz_fis], dtype=np.int32)
        nz_vals = np.ascontiguousarray(V_full[nz_fis, :].T, dtype=np.uint64)  # d x n_nz

        # Dual rows: rows piv_rows of proj^T (i.e. proj[:, piv_r])
        dual_rows = np.ascontiguousarray(self.proj[:, piv_rows].T, dtype=np.uint64)  # d x n_sym

        p_arr = np.ascontiguousarray(primes, dtype=np.int32)
        out_mats = np.empty((len(primes), d, d), dtype=np.uint64)
        rc = LIB.sa_ms_eigen_primes_batch(
            self.N, self.k, c_u64(mod), self.n_p1, d, d, n_nz,
            nz_c.ctypes.data_as(ip), nz_d.ctypes.data_as(ip), nz_i.ctypes.data_as(ip),
            nz_vals.ctypes.data_as(u64p), dual_rows.ctypes.data_as(u64p),
            self.p1_idx.ctypes.data_as(ip), self.p1_chi.ctypes.data_as(u64p),
            len(primes), p_arr.ctypes.data_as(ip), out_mats.ctypes.data_as(u64p), nt,
        )
        if rc != 0:
            raise RuntimeError(f"sa_ms_eigen_primes_batch failed rc={rc}")

        result = {}
        sentinel = np.uint64((1 << 64) - 1)
        for pi, p in enumerate(primes):
            if out_mats[pi, 0, 0] == sentinel:
                continue
            # T_p * V_full = V_full * A_p => (T_p V_full)[piv] = V_full[piv] * A_p => A_p = V_piv_inv * out_mats[pi]
            result[int(p)] = _mod_mat_mul(V_piv_inv, out_mats[pi], mod)
        return result

    def _get_crt_spaces(self, n_primes: int) -> list[ModularSymbolsSpace]:
        if n_primes <= 1 or self._custom_chi:
            return [self]
        primes = _get_crt_primes(n_primes, self.mod)
        spaces = []
        for P in primes:
            if P not in self._aux_cache:
                self._aux_cache[P] = ModularSymbolsSpace(
                    self.N, self.k, chi_disc=self.chi_disc, sign=self.sign, mod=P
                )
            spaces.append(self._aux_cache[P])
        return spaces

    def _hecke_cusp_cached(self, p: int, nt: int) -> np.ndarray:
        if p not in self._hp_cusp_cache:
            self._hp_cusp_cache[p] = self.hecke_matrix(p, cuspidal=True, n_threads=nt)
        return self._hp_cusp_cache[p]

    def _restrict_hecke_on_block(self, B: np.ndarray, p: int, nt: int) -> np.ndarray:
        d = B.shape[1]
        mod = self.mod
        Hp = self._hecke_cusp_cached(p, nt)
        if d == self.dim_cusp and np.array_equal(B, np.eye(self.dim_cusp, dtype=np.uint64)):
            return Hp
        piv_rows = []
        sub_rows = []
        for r in range(self.dim_cusp):
            cand = sub_rows + [B[r]]
            if len(_mod_rref_nullspace(np.array(cand, dtype=np.uint64), mod)[0]) == d - len(cand):
                sub_rows = cand
                piv_rows.append(r)
                if len(piv_rows) == d:
                    break
        B_piv_inv = _mod_mat_inv(B[piv_rows, :], mod)
        HB = _mod_mat_mul(Hp, B, mod)
        return _mod_mat_mul(B_piv_inv, HB[piv_rows, :], mod)

    def _replay_history(self, history: list[tuple[int, list[int], int]], nt: int) -> np.ndarray:
        mod = self.mod
        B = np.eye(self.dim_cusp, dtype=np.uint64)
        for p_h, fac_asc_Z, mult_h in history:
            Hp_sub = self._restrict_hecke_on_block(B, p_h, nt)
            f_mod = [int(c) % mod for c in fac_asc_Z]
            FM = _poly_eval_mat(f_mod, Hp_sub, mod)
            FM_pow = FM
            for _ in range(mult_h - 1):
                FM_pow = _mod_mat_mul(FM_pow, FM, mod)
            ker = _mod_rref_nullspace(FM_pow, mod)
            B = _mod_mat_mul(B, ker, mod)
        return B

    def _left_eigenvector_batch_1d(
        self,
        known_ap: dict[int, int],
        primes: list[int],
        cuspidal: bool,
        nt: int,
    ) -> dict[int, int] | None:
        """Fast O(1)-symbol Left-Eigenvector path on M_k. Returns None if eigenspace is not uniquely 1D
        or (when cuspidal=True) if the functional vanishes on S_k (preventing Eisenstein leakage!)."""
        if not primes or not known_ap:
            return {} if not primes else None
        mod = self.mod
        rows_T = []
        for p, ap in known_ap.items():
            Hp_full = self.hecke_matrix(p, cuspidal=False, n_threads=nt)
            ap_m = int(ap) % mod
            HpT = Hp_full.T.copy()
            for r in range(self.dim):
                HpT[r, r] = (int(HpT[r, r]) - ap_m) % mod
                rows_T.append(HpT[r])
        ns_left = _mod_rref_nullspace(np.array(rows_T, dtype=np.uint64), mod)
        if ns_left.shape[1] != 1:
            return None
        w_vec = ns_left[:, 0]
        if cuspidal:
            if self.dim_cusp == 0:
                return None
            # Crucial cuspidal guard: w_vec MUST NOT vanish identically on S_k (otherwise it's an Eisenstein functional!)
            w_on_cusp = _mod_mat_mul(w_vec.reshape(1, self.dim), self._cusp_basis, mod)
            if not np.any(w_on_cusp != 0):
                return None
        fi_piv = next(r for r in range(self.dim) if int(w_vec[r]) != 0)
        inv_wpiv = pow(int(w_vec[fi_piv]), mod - 2, mod)
        w_sym = _mod_mat_mul(self.proj, w_vec.reshape(self.dim, 1), mod)[:, 0]
        dual_rows = np.ascontiguousarray(w_sym.reshape(1, -1), dtype=np.uint64)
        fc_piv = int(self.free_cols[fi_piv])
        nz_c = np.array([self.reps_c[fc_piv // self.w]], dtype=np.int32)
        nz_d = np.array([self.reps_d[fc_piv // self.w]], dtype=np.int32)
        nz_i = np.array([fc_piv % self.w], dtype=np.int32)
        nz_vals = np.array([[1]], dtype=np.uint64)
        p_arr = np.ascontiguousarray(primes, dtype=np.int32)
        out_mats = np.empty((len(primes), 1, 1), dtype=np.uint64)
        rc = LIB.sa_ms_eigen_primes_batch(
            self.N, self.k, c_u64(mod), self.n_p1, 1, 1, 1,
            nz_c.ctypes.data_as(ip), nz_d.ctypes.data_as(ip), nz_i.ctypes.data_as(ip),
            nz_vals.ctypes.data_as(u64p), dual_rows.ctypes.data_as(u64p),
            self.p1_idx.ctypes.data_as(ip), self.p1_chi.ctypes.data_as(u64p),
            len(primes), p_arr.ctypes.data_as(ip), out_mats.ctypes.data_as(u64p), nt,
        )
        if rc != 0:
            raise RuntimeError(f"sa_ms_eigen_primes_batch failed rc={rc}")
        sentinel = np.uint64((1 << 64) - 1)
        return {
            int(p): (int(out_mats[pi, 0, 0]) * inv_wpiv) % mod
            for pi, p in enumerate(primes)
            if out_mats[pi, 0, 0] != sentinel
        }

    def solve_known_eigenform_ap(
        self,
        known_ap: dict[int, int],
        primes: list[int],
        cuspidal: bool = True,
        n_threads: int | None = None,
    ) -> dict[int, int]:
        """Isolate a rational 1D eigenform matching known_ap = {p: a_p}, then compute exact a_p (with auto multi-prime CRT!)."""
        nt = resolve_threads(n_threads)
        if not primes:
            return {}
        p_max = max(primes)
        est_digits = 0.35 + 0.5 * (self.k - 1) * math.log10(max(p_max, 2))
        n_crt = 1 if est_digits < 16.5 else (int((est_digits + 3.5) // 18.0) + 1)
        spaces = self._get_crt_spaces(n_crt)

        per_space: list[dict[int, int]] = []
        for ms in spaces:
            mod = ms.mod
            # Fast O(1)-symbol Left-Eigenvector path (strictly verifies cuspidality when cuspidal=True!)
            fast_res = ms._left_eigenvector_batch_1d(known_ap, primes, cuspidal=cuspidal, nt=nt)
            if fast_res is not None:
                per_space.append(fast_res)
                continue

            # General right-eigenvector fallback on S_k (or M_k if cuspidal=False)
            rows = []
            d_sp = ms.dim_cusp if cuspidal else ms.dim
            if d_sp == 0:
                raise ValueError(f"N={ms.N}, k={ms.k}: target space has dimension 0")
            for p, ap in known_ap.items():
                Hp = ms._hecke_cusp_cached(p, nt) if cuspidal else ms.hecke_matrix(p, cuspidal=False, n_threads=nt)
                ap_m = int(ap) % mod
                for r in range(d_sp):
                    row = Hp[r].copy()
                    row[r] = (int(row[r]) - ap_m) % mod
                    rows.append(row)
            ns = _mod_rref_nullspace(np.array(rows, dtype=np.uint64), mod)
            if ns.shape[1] != 1:
                raise ValueError(f"N={ms.N}, k={ms.k}: expected 1D eigenspace, got {ns.shape[1]}")
            v_full = _mod_mat_mul(ms._cusp_basis, ns, mod) if cuspidal else ns
            mats = ms._project_subspace_eigen_batch(v_full, primes, n_threads=nt)
            per_space.append({p: int(M[0, 0]) for p, M in mats.items()})

        if len(spaces) == 1:
            return {p: _center_lift(v, self.mod) for p, v in per_space[0].items()}
        mods = [ms.mod for ms in spaces]
        return {
            p: _crt_combine([ps[p] for ps in per_space], mods, signed=True)
            for p in per_space[0]
        }

    def _crt_charpoly_on_block(
        self,
        B: np.ndarray,
        history: list[tuple[int, list[int], int]],
        p: int,
        nt: int,
    ) -> list[int]:
        """Exact integer charpoly [c_0, c_1, ..., c_d=1] of T_p on block (B, history) using auto multi-prime CRT!"""
        d = B.shape[1]
        est_digits = d * (0.35 + 0.5 * (self.k - 1) * math.log10(max(p, 2)) + 0.35)
        n_crt = 1 if est_digits < 16.5 else (int((est_digits + 3.5) // 18.0) + 1)
        spaces = self._get_crt_spaces(n_crt)
        if len(spaces) == 1:
            Hp_sub = self._restrict_hecke_on_block(B, p, nt)
            cp_mod = _mod_charpoly(Hp_sub, self.mod)
            return [_center_lift(c, self.mod) for c in cp_mod]
        cps = []
        mods = []
        for idx_s, ms in enumerate(spaces):
            B_m = B if idx_s == 0 else ms._replay_history(history, nt)
            Hp_sub = ms._restrict_hecke_on_block(B_m, p, nt)
            cps.append(_mod_charpoly(Hp_sub, ms.mod))
            mods.append(ms.mod)
        return [_crt_combine([cp[j] for cp in cps], mods, signed=True) for j in range(d + 1)]

    def decompose_cuspidal_eigenforms(
        self,
        split_primes: list[int] | None = None,
        ap_primes: list[int] | None = None,
        n_threads: int | None = None,
    ) -> list[dict]:
        """
        Automatic Galois-irreducible Hecke decomposition of S_k(Gamma_0(N), chi)^{sign}
        with ZERO prior `known_ap`!
        Splits into rational (degree 1) AND irrational (degree >= 2, e.g. Q(sqrt(D)), cubic, ...)
        Hecke-irreducible components using exact multi-prime CRT integer charpoly factorization!
        """
        nt = resolve_threads(n_threads)
        mod = self.mod
        if self.dim_cusp == 0:
            return []
        if split_primes is None:
            split_primes = [p for p in primes_up_to(80) if self.N % p != 0][:8]
        else:
            split_primes = [int(p) for p in split_primes if self.N % int(p) != 0]

        blocks: list[tuple[np.ndarray, list[tuple[int, list[int], int]]]] = [
            (np.eye(self.dim_cusp, dtype=np.uint64), [])
        ]
        x = sp.Symbol("x")

        for p in split_primes:
            if all(B.shape[1] == 1 for B, _ in blocks):
                break
            new_blocks = []
            for B, hist in blocks:
                d = B.shape[1]
                if d == 1:
                    new_blocks.append((B, hist))
                    continue
                cp_int = self._crt_charpoly_on_block(B, hist, p, nt)
                poly_Z = sp.Poly(list(reversed(cp_int)), x, domain="ZZ")
                facs = sp.factor_list(poly_Z)[1]
                if len(facs) == 1 and facs[0][1] == 1:
                    new_blocks.append((B, hist))
                    continue
                Hp_sub = self._restrict_hecke_on_block(B, p, nt)
                for fac_poly, mult in facs:
                    fac_asc_Z = [int(c) for c in reversed(fac_poly.all_coeffs())]
                    f_coeffs_mod = [c % mod for c in fac_asc_Z]
                    FM = _poly_eval_mat(f_coeffs_mod, Hp_sub, mod)
                    FM_pow = FM
                    for _ in range(mult - 1):
                        FM_pow = _mod_mat_mul(FM_pow, FM, mod)
                    ker = _mod_rref_nullspace(FM_pow, mod)
                    if ker.shape[1] > 0:
                        new_blocks.append((_mod_mat_mul(B, ker, mod), hist + [(p, fac_asc_Z, mult)]))
            blocks = new_blocks

        # Extract eigenform descriptors + optional multi-prime CRT batch a_p computation!
        out_forms = []
        target_ps = [int(p) for p in (ap_primes if ap_primes is not None else split_primes) if self.N % int(p) != 0]
        p_max = max(target_ps) if target_ps else 2

        for idx_b, (B, hist) in enumerate(blocks):
            d = int(B.shape[1])
            if d == 1:
                est_ap = 0.35 + 0.5 * (self.k - 1) * math.log10(max(p_max, 2))
                n_crt_ap = 1 if est_ap < 16.5 else (int((est_ap + 3.5) // 18.0) + 1)
                spaces = self._get_crt_spaces(n_crt_ap)
                # Extract exact small known_ap from cached split_primes to enable O(1)-symbol Left-Eigenvector fast path!
                seed_ap_small = {}
                if len(target_ps) >= 16:
                    for p_s in split_primes[:6]:
                        Hp_sub = self._restrict_hecke_on_block(B, p_s, nt)
                        if Hp_sub.shape == (1, 1):
                            seed_ap_small[p_s] = int(Hp_sub[0, 0])
                per_space = []
                for idx_s, ms in enumerate(spaces):
                    fast_res = None
                    if seed_ap_small and len(spaces) == 1:
                        fast_res = ms._left_eigenvector_batch_1d(seed_ap_small, target_ps, cuspidal=True, nt=nt)
                    elif seed_ap_small and idx_s == 0:
                        # Reconstruct exact integer seed_ap via CRT only when needed
                        seed_ap_int = {p_s: -self._crt_charpoly_on_block(B, hist, p_s, nt)[0] for p_s in list(seed_ap_small.keys())}
                        seed_ap_small = seed_ap_int
                        fast_res = ms._left_eigenvector_batch_1d(seed_ap_small, target_ps, cuspidal=True, nt=nt)
                    elif seed_ap_small:
                        fast_res = ms._left_eigenvector_batch_1d(seed_ap_small, target_ps, cuspidal=True, nt=nt)
                    if fast_res is not None:
                        per_space.append(fast_res)
                        continue
                    B_m = B if idx_s == 0 else ms._replay_history(hist, nt)
                    V_m = _mod_mat_mul(ms._cusp_basis, B_m, ms.mod)
                    mats_m = ms._project_subspace_eigen_batch(V_m, target_ps, n_threads=nt) if target_ps else {}
                    per_space.append({p: int(M[0, 0]) for p, M in mats_m.items()})
                if len(spaces) == 1:
                    ap_dict = {p: _center_lift(v, self.mod) for p, v in per_space[0].items()}
                else:
                    mods = [ms.mod for ms in spaces]
                    ap_dict = {
                        p: _crt_combine([ps[p] for ps in per_space], mods, signed=True)
                        for p in per_space[0]
                    }
                out_forms.append({
                    "index": idx_b,
                    "degree": 1,
                    "hecke_field": "Q",
                    "ap": ap_dict,
                    "basis_cusp": B,
                })
            else:
                # 1. Identify smallest generator prime whose exact CRT charpoly is irreducible of degree d.
                #    Cap search at first 12 primes: if a block splits/repeats on all 12 primes, it is an oldspace
                #    (prevents scanning all 666+ target_ps with full Hecke matrices on repeated oldspace blocks!).
                gen_p = None
                gen_minpoly = None
                for p_cand in sorted(set(split_primes + target_ps))[:12]:
                    cp_int = self._crt_charpoly_on_block(B, hist, p_cand, nt)
                    poly_Z = sp.Poly(list(reversed(cp_int)), x, domain="ZZ")
                    fl = sp.factor_list(poly_Z)[1]
                    if len(fl) == 1 and fl[0][1] == 1 and fl[0][0].degree() == d:
                        gen_p = p_cand
                        gen_minpoly = [int(c) for c in fl[0][0].all_coeffs()]
                        break

                quad_disc_sqfree = None
                disc_abs = 10
                if gen_minpoly is not None:
                    if d == 2:
                        a2, b2, c2 = gen_minpoly[0], gen_minpoly[1], gen_minpoly[2]
                        disc = b2 * b2 - 4 * a2 * c2
                        disc_abs = max(abs(disc), 10)
                        sqf = 1 if disc > 0 else -1
                        for pf, ef in sp.factorint(abs(disc)).items():
                            if ef % 2 == 1:
                                sqf *= int(pf)
                        quad_disc_sqfree = sqf
                    else:
                        disc_val = int(sp.Poly(gen_minpoly, x, domain="ZZ").discriminant())
                        disc_abs = max(abs(disc_val), 10)

                # 2. Estimate exact CRT prime count for BOTH charpolys AND Wang rational reconstruction!
                #    Include (d-1) * 0.5*(k-1)*log10(gen_p) Vandermonde numerator scaling + auto-retry if any prime misses Wang bound!
                d_cp = d * (0.35 + 0.5 * (self.k - 1) * math.log10(max(p_max, 2)) + 0.35)
                gen_p_scale = (d - 1) * 0.5 * (self.k - 1) * math.log10(max(gen_p or 2, 2))
                d_rat = 2.0 * (0.5 * (self.k - 1) * math.log10(max(p_max, 2)) + gen_p_scale + 0.5 * math.log10(disc_abs) + 3.5)
                req_digits = max(d_cp, d_rat) if gen_p is not None else d_cp
                n_crt_ap = 1 if req_digits < 16.5 else (int((req_digits + 4.0) // 18.0) + 1)

                eval_ps = sorted(set(target_ps + ([gen_p] if gen_p is not None else [])))
                for _crt_attempt in range(3):
                    spaces = self._get_crt_spaces(n_crt_ap)
                    mods = [ms.mod for ms in spaces]
                    M_prod = 1
                    for m_p in mods:
                        M_prod *= m_p

                    cp_per_space: list[dict[int, list[int]]] = []
                    cvec_per_space: list[dict[int, list[int]]] = []

                    for idx_s, ms in enumerate(spaces):
                        B_m = B if idx_s == 0 else ms._replay_history(hist, nt)
                        V_m = _mod_mat_mul(ms._cusp_basis, B_m, ms.mod)
                        mats_m = ms._project_subspace_eigen_batch(V_m, eval_ps, n_threads=nt) if eval_ps else {}
                        cp_m = {p: _mod_charpoly(mats_m[p], ms.mod) for p in target_ps if p in mats_m}
                        cp_per_space.append(cp_m)

                        cvec_m: dict[int, list[int]] = {}
                        if gen_p is not None and gen_p in mats_m:
                            G = mats_m[gen_p]
                            Pows = [np.eye(d, dtype=np.uint64)]
                            for _ in range(1, d):
                                Pows.append(_mod_mat_mul(Pows[-1], G, ms.mod))
                            cyc_inv = None
                            cyc_col = 0
                            for col_try in range(d):
                                C_try = np.zeros((d, d), dtype=np.uint64)
                                for j in range(d):
                                    C_try[:, j] = Pows[j][:, col_try]
                                try:
                                    cyc_inv = _mod_mat_inv(C_try, ms.mod)
                                    cyc_col = col_try
                                    break
                                except ValueError:
                                    continue
                            if cyc_inv is not None:
                                for p in target_ps:
                                    if p in mats_m:
                                        col_v = mats_m[p][:, cyc_col].reshape(d, 1)
                                        cv = _mod_mat_mul(cyc_inv, col_v, ms.mod)[:, 0]
                                        cvec_m[p] = [int(v) for v in cv]
                        cvec_per_space.append(cvec_m)

                    # Verify whether Wang rational reconstruction succeeded on ALL target_ps (retry with more CRT primes if not!)
                    if gen_minpoly is None or self._custom_chi or not all(len(cv) > 0 for cv in cvec_per_space):
                        break
                    all_rat_ok = True
                    for p in target_ps:
                        if not all(p in cv for cv in cvec_per_space):
                            continue
                        for j in range(d):
                            cj_M = (
                                cvec_per_space[0][p][j]
                                if len(spaces) == 1
                                else _crt_combine([cv[p][j] for cv in cvec_per_space], mods, signed=False)
                            )
                            if _rat_recon(cj_M, M_prod) is None:
                                all_rat_ok = False
                                break
                        if not all_rat_ok:
                            break
                    if all_rat_ok:
                        break
                    n_crt_ap = max(n_crt_ap + 2, int(n_crt_ap * 1.5))

                ap_traces = {}
                ap_charpolys = {}
                ap_algebraic = {}
                for p in target_ps:
                    if p not in cp_per_space[0]:
                        continue
                    if len(spaces) == 1:
                        cp_int = [_center_lift(c, self.mod) for c in cp_per_space[0][p]]
                    else:
                        cp_int = [
                            _crt_combine([cpm[p][j] for cpm in cp_per_space], mods, signed=True)
                            for j in range(d + 1)
                        ]
                    ap_traces[p] = -cp_int[d - 1]
                    ap_charpolys[p] = list(reversed(cp_int))

                embeddings = None
                if gen_minpoly is not None and all(len(cv) > 0 for cv in cvec_per_space):
                    import mpmath as mp
                    with mp.workdps(max(60, 18 * d)):
                        if d == 2:
                            a2, b2, c2 = mp.mpf(gen_minpoly[0]), mp.mpf(gen_minpoly[1]), mp.mpf(gen_minpoly[2])
                            sq = mp.sqrt(b2 * b2 - 4 * a2 * c2)
                            roots_mp = [(-b2 + sq) / (2 * a2), (-b2 - sq) / (2 * a2)]
                        else:
                            # Scale polynomial x = S * y so coefficients are O(1), preventing Durand-Kerner NoConvergence!
                            c0_abs = abs(mp.mpf(gen_minpoly[0]))
                            scale_s = mp.mpf(1)
                            for j_c in range(1, d + 1):
                                cj_abs = abs(mp.mpf(gen_minpoly[j_c]))
                                if cj_abs > 0:
                                    cand_s = (cj_abs / c0_abs) ** (mp.mpf(1) / mp.mpf(j_c))
                                    if cand_s > scale_s:
                                        scale_s = cand_s
                            scaled_coeffs = [
                                mp.mpf(gen_minpoly[j_c]) / (scale_s ** j_c)
                                for j_c in range(d + 1)
                            ]
                            y_roots = mp.polyroots(scaled_coeffs, maxsteps=500, extraprec=80)
                            roots_mp = [yr * scale_s for yr in y_roots]
                        roots_mp.sort(key=lambda r: (-float(mp.re(r)), -float(mp.im(r))))
                        embeddings = [{} for _ in range(d)]
                        for p in target_ps:
                            if not all(p in cv for cv in cvec_per_space):
                                continue
                            c_rat = []
                            for j in range(d):
                                cj_M = (
                                    cvec_per_space[0][p][j]
                                    if len(spaces) == 1
                                    else _crt_combine([cv[p][j] for cv in cvec_per_space], mods, signed=False)
                                )
                                c_rat.append(_rat_recon(cj_M, M_prod))
                            if all(cr is not None for cr in c_rat):
                                ap_algebraic[p] = c_rat
                                for ri, rt in enumerate(roots_mp):
                                    val_r = sum((mp.mpf(num) / mp.mpf(den)) * (rt ** j) for j, (num, den) in enumerate(c_rat))
                                    if abs(mp.im(val_r)) < mp.mpf("1e-20"):
                                        embeddings[ri][p] = float(mp.re(val_r))
                                    else:
                                        embeddings[ri][p] = complex(float(mp.re(val_r)), float(mp.im(val_r)))

                if gen_minpoly is not None:
                    field_desc = (
                        f"Q(sqrt({quad_disc_sqfree}))"
                        if quad_disc_sqfree is not None
                        else f"deg-{d} (minpoly T_{gen_p}: {gen_minpoly})"
                    )
                else:
                    # Repeated-factor oldspace (e.g. scalar T_p on 2D oldspace from lower level)
                    field_desc = f"oldspace/mult-{d}"
                out_forms.append({
                    "index": idx_b,
                    "degree": d,
                    "hecke_field": field_desc,
                    "quad_disc_sqfree": quad_disc_sqfree,
                    "generator_prime": gen_p,
                    "generator_minpoly": gen_minpoly,
                    "ap_traces": ap_traces,
                    "ap_charpolys": ap_charpolys,
                    "ap_algebraic": ap_algebraic,
                    "ap_embeddings": embeddings,
                    "basis_cusp": B,
                })
        return out_forms


def _rat_recon(a: int, m: int) -> tuple[int, int] | None:
    """Exact Wang rational reconstruction: find |n|, |d| <= isqrt(m/2) with n/d == a (mod m)."""
    a %= m
    if a == 0:
        return (0, 1)
    bound = math.isqrt(m // 2)
    r0, r1 = m, a
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if abs(t1) <= bound and gcd(r1, abs(t1)) == 1:
        if t1 < 0:
            return (-r1, -t1)
        return (r1, t1)
    return None


def solve_newform_ap(
    N: int,
    k: int,
    known_ap: dict[int, int],
    primes: list[int],
    chi_disc: int = 1,
    sign: int = 1,
    n_threads: int | None = None,
) -> dict[int, int]:
    """High-speed Stein-Merel newform a_p solver generalized to arbitrary weight k >= 2 and character chi."""
    ms = ModularSymbolsSpace(N=N, k=k, chi_disc=chi_disc, sign=sign)
    return ms.solve_known_eigenform_ap(known_ap=known_ap, primes=primes, cuspidal=True, n_threads=n_threads)
