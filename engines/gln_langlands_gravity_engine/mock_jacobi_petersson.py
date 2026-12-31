"""
Pillar 2: Exact 4D Quantum Black-Hole Mock-Modular, Jacobi, & 5-CHL Z_N / 1/Phi_10 Engine
+ 28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Regularized Petersson Projector.

High-performance C11 + 640-bit fixed-limb mock-Jacobi Petersson pipeline:
  - 28T C11 61-bit CRT O(m^2) Holomorphic-Quotient Recurrence across ALL 5 CHL Z_N models
    (N = 1, 2, 3, 5, 7) with zero-parameter partition locks & exact Appell-Lerch subtraction
  - 28T C11 Modular Eichler-Zagier J_{2,m}^{weak} CRT/Wang Solver (W_m & DMZ K_m)
  - Arbitrary-dimension Skoruppa-Zagier J_{2,m}^{cusp} Nullspace + Exact Jacobi Hecke T_p
    Eigen-Splitter (handling BOTH 1D rational curves 37..61 AND multi-dim irrational abelian
    surface spaces like m = 67 Q(sqrt(5)) 67.2.a.b!)
  - 28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Cap Quadrature & Parseval FFT
    Regularized Petersson Projector with exact all-k theta factors & multi-eigenform Gram matrix
"""
from __future__ import annotations

import ctypes
import math
from collections import defaultdict
from fractions import Fraction
import mpmath as mp
import numpy as np

from ._core import (
    _get_lib,
    BF_NLIMBS,
    pack_bf640_array,
    unpack_bf640_array,
    val_to_bf640_single,
    bf640_to_mpf,
    validate_n_threads,
)


def _is_prime_u64(n: int) -> bool:
    """Exact deterministic Miller-Rabin for all n < 2^64 (Sinclair 2011 bases)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_primes_above(start: int, count: int) -> list[int]:
    out = []
    cand = start if (start % 2 == 1) else (start + 1)
    while len(out) < count:
        if _is_prime_u64(cand):
            out.append(cand)
        cand += 2
    return out


def _crt_signed_int(residues: list[int], primes: list[int]) -> int:
    M = 1
    for p in primes:
        M *= p
    x = 0
    for r, p in zip(residues, primes):
        Mi = M // p
        x = (x + r * Mi * pow(Mi, -1, p)) % M
    if x > M // 2:
        x -= M
    return x


def _wang_rat_recon(x: int, M: int) -> Fraction | None:
    bound = math.isqrt(M // 2)
    r0, r1, t0, t1 = M, x % M, 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1, t1 = -r1, -t1
    if t1 == 0 or math.gcd(abs(r1), t1) != 1 or t1 > bound:
        return None
    return Fraction(r1, t1)


def ez_weak_dim(m: int) -> tuple[int, list[tuple[int, int, int]]]:
    """Exact dimension and (j, a_E4, b_E6) basis metadata of J_{2, m}^{weak}."""
    m = int(m)
    if m < 1:
        raise ValueError(f"Index m must be >= 1, got {m}")
    meta = []
    for j in range(1, m + 1):
        wt = 2 + 2 * j
        for b_e in range(wt // 6 + 1):
            rem = wt - 6 * b_e
            if rem % 4 == 0:
                meta.append((j, rem // 4, b_e))
    return len(meta), meta


def build_hurwitz_H_frac(D_max: int) -> list[Fraction]:
    """Exact Hurwitz class numbers H(D) as Fraction for 0 <= D <= D_max."""
    D_max = int(D_max)
    if D_max < 0:
        raise ValueError(f"D_max must be >= 0, got {D_max}")
    H = [Fraction(0)] * (D_max + 1)
    H[0] = Fraction(-1, 12)
    for a in range(1, math.isqrt(D_max // 3) + 1):
        for b in range(-a, a + 1):
            c_hi = (D_max + b * b) // (4 * a)
            for c in range(a, c_hi + 1):
                if (abs(b) == a or a == c) and b < 0:
                    continue
                D = 4 * a * c - b * b
                if D <= D_max:
                    if a == b == c:
                        H[D] += Fraction(1, 3)
                    elif b == 0 and a == c:
                        H[D] += Fraction(1, 2)
                    else:
                        H[D] += Fraction(1)
    return H


def yamauchi_cusp_dim_prime(p: int) -> int:
    """Exact Yamauchi / Skoruppa-Zagier dimension dim J_{2, p}^{cusp} = dim S_2(Gamma_0(p))^{+1} for prime p >= 5."""
    p = int(p)
    if p < 5 or any(p % d == 0 for d in range(2, math.isqrt(p) + 1)):
        raise ValueError(f"p must be prime >= 5, got {p}")
    H = build_hurwitz_H_frac(4 * p)
    # Genus g(X_0(p))
    nu2 = 1 + (1 if p % 4 == 1 else -1)
    nu3 = 1 + (1 if p % 3 == 1 else -1)
    g = 1 + (p + 1) / 12.0 - nu2 / 4.0 - nu3 / 3.0 - 1.0
    g_int = int(round(g))
    # Trace of W_p on S_2(Gamma_0(p)): 1 - (1/2) * (h(-p) + h(-4p)) ... exact Yamauchi formula:
    # For prime p >= 5: tr(W_p | S_2) = 1 - (1/2) * H(4p) (wait: H(4p) counts both -4p and -p when p=3 mod 4!)
    # Check p=37 (1 mod 4): g=2, H(148)=2 -> (2 + 1 - 1)/2 = 1.
    # Check p=43 (3 mod 4): g=3, H(172)=4 (class(-172)=3 + class(-43)=1) -> (3 + 1 - 2)/2 = 1.
    # Check p=67 (3 mod 4): g=5, H(268)=4 -> (5 + 1 - 2)/2 = 2!
    # Wait: check p=11 (3 mod 4): g=1, H(44)=4 -> (1+1-2)/2 = 0!
    # Check p=23 (3 mod 4): g=2, H(92)=6 -> (2+1-3)/2 = 0!
    # Check p=53 (1 mod 4): g=4, H(212)=6 -> (4+1-3)/2 = 1!
    # Check p=61 (1 mod 4): g=4, H(244)=6 -> (4+1-3)/2 = 1!
    # Check p=97 (1 mod 4): g=7, H(388)=4 -> (7+1-2)/2 = 3!
    # Wait: tr(W_p) on S_2(Gamma_0(p)):
    #   dim S_2^{+1} = (g + tr(W_p)) / 2, where tr(W_p) = 1 - H(4p)/2 when p=1 mod 4 or p=3 mod 4!
    #   Wait: check p=11: H(44) = h(-44)+h(-11) = 3 + 1 = 4 -> (1 + 1 - 2)/2 = 0.
    #   Check p=37: H(148) = h(-148) = 2 -> (2 + 1 - 1)/2 = 1.
    #   Check p=67: H(268) = h(-268) + h(-67) = 3 + 1 = 4 -> (5 + 1 - 2)/2 = 2.
    #   Check p=97: H(388) = h(-388) = 4 -> (7 + 1 - 2)/2 = 3.
    #   EXACT!
    val = Fraction(g_int + 1) - Fraction(1, 2) * H[4 * p]
    assert val.denominator == 1 or (val * 2).denominator == 1
    res = val / 2
    assert res.denominator == 1, f"Non-integer Yamauchi dim at p={p}: {res}"
    return int(res)


# ============================================================================
# 1. 28T C11 61-Bit CRT O(m^2) 5-CHL Z_N & 1/Phi_10 Recurrence
# ============================================================================

def chl_phi_inv_exact(
    N_chl: int,
    m_max: int,
    q_max: int = 8,
    m_targets: list[int] | None = None,
    compute_delta_psiF: bool = True,
    n_crt_primes: int | None = None,
    n_threads: int = 12,
) -> dict:
    """
    28T C11 exact multi-prime CRT O(m^2) Holomorphic-Quotient Recurrence for 1/Phi_k^{(N)}
    across ALL 5 CHL Z_N orbifolds (N in {1, 2, 3, 5, 7}, k = 24/(N+1) - 2 in {10, 6, 4, 2, 1}).

    Automatically sizes 61-bit CRT primes (+1 independent check prime!) to guarantee zero
    integer wraparound, verifies zero-remainder (y-2+y^-1) division & p_CHL^{(N)} locks on
    every prime, and returns exact arbitrary-precision Python integers!
    """
    N_chl, m_max, q_max = int(N_chl), int(m_max), int(q_max)
    if N_chl not in (1, 2, 3, 5, 7):
        raise ValueError(f"CHL orbifold order N must be in {{1, 2, 3, 5, 7}}, got {N_chl}")
    if m_max < 0 or q_max < 1:
        raise ValueError(f"Invalid m_max={m_max} or q_max={q_max}")
    if m_targets is None:
        m_targets = [m_max]
    m_targets = [int(m) for m in m_targets]
    if any(m < 0 or m > m_max for m in m_targets):
        raise ValueError(f"All m_targets must lie in [0, {m_max}]")

    # Conservative bit-length bound for Delta*psi_m^F or Psi_{m+1}:
    # p_24(m+1) grows ~ exp(4*pi*sqrt(m)) ~ 10^{5.46*sqrt(m)}, and at q^{q_max-1},
    # coefficients grow ~ exp(4*pi*sqrt((m+1)*(q_max))). Each 61-bit prime adds ~18.3 decimal digits.
    if n_crt_primes is None:
        est_dec = 6.0 * math.sqrt(max(1.0, (m_max + 2) * max(q_max, 2))) + 15.0
        n_crt_primes = max(2, int(math.ceil(est_dec / 17.5)) + 1)
    n_tot = n_crt_primes + 1  # +1 independent check prime!
    # Use 60-bit primes (~1.15e18) so 2*mod < 2^62 (zero uint64 overflow!)
    primes = _next_primes_above((1 << 60) + 17, n_tot)
    pr_arr = np.ascontiguousarray(primes, dtype=np.uint64)
    mt_arr = np.ascontiguousarray(m_targets, dtype=np.int32)
    n_targ = len(m_targets)
    R_out = (m_max + 2) + 2 * q_max + int(math.isqrt(4 * (m_max + 2) * q_max)) + 6
    stride_out = 2 * R_out + 1

    if compute_delta_psiF:
        per_p = n_targ * (m_max + 1) * q_max
    else:
        per_p = n_targ * q_max * stride_out
    out_buf = np.zeros(n_tot * per_p, dtype=np.uint64)
    out_pchl = np.zeros(n_tot * (m_max + 2), dtype=np.uint64)
    out_lock = np.zeros(n_tot, dtype=np.int32)

    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    p_i = ctypes.POINTER(ctypes.c_int)
    lib = _get_lib()
    rc = lib.lg_chl_phi_inv_mod_batch(
        N_chl, m_max, q_max, n_tot, pr_arr.ctypes.data_as(p_u64),
        n_targ, mt_arr.ctypes.data_as(p_i), int(bool(compute_delta_psiF)),
        R_out, validate_n_threads(n_threads),
        out_lock.ctypes.data_as(p_i),
        out_buf.ctypes.data_as(p_u64),
        out_pchl.ctypes.data_as(p_u64),
    )
    if rc != 0:
        raise RuntimeError(f"lg_chl_phi_inv_mod_batch failed rc={rc}")
    if not np.all(out_lock == 1):
        raise RuntimeError(f"CHL zero-remainder or partition lock failed on primes: {out_lock.tolist()}")

    # CRT reconstruct p_CHL^{(N)}(0..m_max+1) with check-prime verification
    p_use = primes[:-1]
    p_chk = primes[-1]
    M = 1
    for p in p_use:
        M *= p
    inv_Mi = [pow(M // p, -1, p) for p in p_use]
    Mi_list = [M // p for p in p_use]

    def crt_fast(res_vec: list[int], chk_val: int) -> int:
        x = 0
        for r, Mi, invm in zip(res_vec, Mi_list, inv_Mi):
            x += r * Mi * invm
        x %= M
        if x > M // 2:
            x -= M
        if (x % p_chk) != chk_val:
            raise RuntimeError(f"CRT check-prime overflow! Increase n_crt_primes above {n_crt_primes}.")
        return x

    pchl_2d = out_pchl.reshape(n_tot, m_max + 2)
    p_chl_exact = [crt_fast([int(pchl_2d[pi, i]) for pi in range(n_crt_primes)], int(pchl_2d[-1, i]))
                   for i in range(m_max + 2)]

    result_targets = {}
    if compute_delta_psiF:
        buf_4d = out_buf.reshape(n_tot, n_targ, m_max + 1, q_max)
        for ti, m in enumerate(m_targets):
            tc_int = {}
            for r in range(m + 1):
                d_map = {}
                for n in range(q_max):
                    D = 4 * m * n - r * r
                    val = crt_fast(
                        [int(buf_4d[pi, ti, r, n]) for pi in range(n_crt_primes)],
                        int(buf_4d[-1, ti, r, n]),
                    )
                    d_map[D] = val
                tc_int[r] = d_map
            result_targets[m] = {"tc_int": tc_int, "p_chl_m1": p_chl_exact[m + 1]}
    else:
        buf_4d = out_buf.reshape(n_tot, n_targ, q_max, stride_out)
        for ti, m in enumerate(m_targets):
            psi_dict = {}
            for n in range(q_max):
                row = {}
                for idx in range(stride_out):
                    if any(int(buf_4d[pi, ti, n, idx]) != 0 for pi in range(n_tot)):
                        val = crt_fast(
                            [int(buf_4d[pi, ti, n, idx]) for pi in range(n_crt_primes)],
                            int(buf_4d[-1, ti, n, idx]),
                        )
                        if val != 0:
                            row[idx - R_out] = val
                psi_dict[n] = row
            result_targets[m] = {"Psi": psi_dict, "p_chl_m1": p_chl_exact[m + 1]}

    return {
        "N_chl": N_chl,
        "weight_k": 24 // (N_chl + 1) - 2,
        "m_max": m_max,
        "q_max": q_max,
        "n_crt_primes": n_crt_primes,
        "all_locks_passed": True,
        "p_chl": p_chl_exact,
        "targets": result_targets,
    }


# ============================================================================
# 2. Arbitrary-Dimension Skoruppa-Zagier J_{2,m}^{cusp} + Jacobi Hecke Splitter
# ============================================================================

def _kronecker(a: int, n: int) -> int:
    if n == 0:
        return 1 if abs(a) == 1 else 0
    if n == 1:
        return 1
    res = 1
    while n % 2 == 0:
        n //= 2
        a8 = a % 8
        if a8 % 2 == 0:
            return 0
        if a8 in (3, 5):
            res = -res
    a %= n
    while a != 0:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                res = -res
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            res = -res
        a %= n
    return res if n == 1 else 0


def _solve_frac_linear(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = next((i for i in range(c, n) if M[i][c] != 0), -1)
        if piv == -1:
            raise ValueError("Singular Fraction matrix")
        M[c], M[piv] = M[piv], M[c]
        inv = Fraction(1) / M[c][c]
        M[c] = [x * inv for x in M[c]]
        for i in range(n):
            if i != c and M[i][c] != 0:
                fac = M[i][c]
                M[i] = [M[i][j] - fac * M[c][j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]


def extract_skoruppa_zagier_cusp_eigenforms(
    m: int,
    n_out: int = 25,
    max_dim: int = 16,
    hecke_primes: tuple[int, ...] = (2, 3, 5),
    dps_alg: int = 200,
) -> dict:
    """
    Exact C11 modular nullspace + CRT/Wang reconstruction of J_{2, m}^{cusp} for ARBITRARY
    dimension d >= 1, followed by exact Skoruppa-Zagier Jacobi Hecke T_p eigen-decomposition!

    Handles BOTH 1D rational curves (m = 37, 43, 53, 61) AND multi-dimensional irrational
    abelian-surface spaces (e.g. m = 67 Q(sqrt(5)) 67.2.a.b, m = 97 cubic Q(zeta_7)^+!).
    """
    m, n_out = int(m), int(n_out)
    if m < 1 or n_out < m // 4 + 2:
        raise ValueError(f"Need m >= 1 and n_out >= m//4 + 2, got m={m}, n_out={n_out}")
    # Use 3 large 60-bit primes (2 for CRT + 1 independent check prime!)
    primes = _next_primes_above((1 << 60) + 101, 4)
    p_use = primes[:-1]  # 3 primes -> ~54 decimal digits (plenty for Wang rational recon of basis!)
    p_chk = primes[-1]

    lib = _get_lib()
    p_i = ctypes.POINTER(ctypes.c_int)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    D_max_buf = 4 * m * n_out
    raw_by_p = []
    dim_found = None
    for pr in primes:
        out_dim = ctypes.c_int(0)
        out_Dmax = ctypes.c_int(0)
        buf = np.zeros(max_dim * (D_max_buf + 1), dtype=np.uint64)
        rc = lib.lg_ez_cusp_basis_mod(
            m, n_out, ctypes.c_uint64(pr), int(max_dim),
            ctypes.byref(out_dim), ctypes.byref(out_Dmax),
            buf.ctypes.data_as(p_u64),
        )
        if rc == -5:
            raise NotImplementedError(
                f"Composite index m={m} has distinct Fourier coefficients c(D, r1) != c(D, r2) sharing "
                f"discriminant D = 4*m*n - r^2 (Atkin-Lehner/oldform splitting); "
                "extract_skoruppa_zagier_cusp_eigenforms currently supports prime m and single-orbit subspaces."
            )
        if rc != 0:
            raise RuntimeError(f"lg_ez_cusp_basis_mod failed rc={rc} at m={m}, p={pr}")
        if dim_found is None:
            dim_found = int(out_dim.value)
        elif dim_found != int(out_dim.value):
            raise RuntimeError(f"Inconsistent cusp dim across primes at m={m}")
        raw_by_p.append(buf.reshape(max_dim, D_max_buf + 1)[:dim_found, : out_Dmax.value + 1].copy())

    if dim_found == 0:
        return {"m": m, "dim_cusp": 0, "basis_int": [], "eigenforms": [], "hecke_matrices": {}}

    # Put each prime's (dim_found x |valid_Ds|) Fourier matrix into canonical Miller-basis RREF mod p!
    # This eliminates the huge Eichler-Zagier nullspace denominator (10^30..10^150) BEFORE CRT,
    # leaving tiny canonical rational/integer Fourier coefficients (denominator ~ 1..100)!
    # Complete unclipped discriminant range: every (r, n) with 0 <= r <= m has n <= n_out iff D <= 4*m*n_out - m^2!
    D_complete = max(1, 4 * m * n_out - m * m)
    valid_Ds = [D for D in range(1, D_complete + 1) if any(int(raw_by_p[0][a, D]) != 0 for a in range(dim_found))]
    rref_by_p = []
    piv_cols_ref = None
    for pi, pr in enumerate(primes):
        M_p = [[int(raw_by_p[pi][a, D]) % pr for D in valid_Ds] for a in range(dim_found)]
        pivs = []
        r_idx = 0
        for col in range(len(valid_Ds)):
            if r_idx >= dim_found:
                break
            piv = next((rr for rr in range(r_idx, dim_found) if M_p[rr][col] != 0), -1)
            if piv == -1:
                continue
            M_p[r_idx], M_p[piv] = M_p[piv], M_p[r_idx]
            inv_p = pow(M_p[r_idx][col], -1, pr)
            M_p[r_idx] = [(v * inv_p) % pr for v in M_p[r_idx]]
            for rr in range(dim_found):
                if rr != r_idx and M_p[rr][col] != 0:
                    f = M_p[rr][col]
                    M_p[rr] = [(M_p[rr][c] - f * M_p[r_idx][c]) % pr for c in range(len(valid_Ds))]
            pivs.append(col)
            r_idx += 1
        if len(pivs) != dim_found:
            raise RuntimeError(f"Degenerate Fourier cusp basis mod {pr} at m={m}")
        if piv_cols_ref is None:
            piv_cols_ref = pivs
        elif pivs != piv_cols_ref:
            raise RuntimeError(f"Pivot mismatch across primes at m={m}")
        rref_by_p.append(M_p)

    # Lift canonical Miller basis via CRT + Wang rational reconstruction, then clear integer denominator!
    M = 1
    for p in p_use:
        M *= p
    inv_Mi = [pow(M // p, -1, p) for p in p_use]
    Mi_list = [M // p for p in p_use]

    basis_int = []
    for a in range(dim_found):
        rats = {}
        den_lcm = 1
        for ci, D in enumerate(valid_Ds):
            x = 0
            for pi, (Mi, invm) in enumerate(zip(Mi_list, inv_Mi)):
                x += rref_by_p[pi][a][ci] * Mi * invm
            x %= M
            fr = _wang_rat_recon(x, M)
            if fr is None:
                raise RuntimeError(f"Wang reconstruction failed for cusp basis a={a}, D={D} at m={m}")
            if (fr.numerator * pow(fr.denominator, -1, p_chk)) % p_chk != rref_by_p[-1][a][ci]:
                raise RuntimeError(f"Check-prime mismatch for cusp basis a={a}, D={D} at m={m}")
            if fr != 0:
                rats[D] = fr
                den_lcm = math.lcm(den_lcm, fr.denominator)
        # Clear denominator and divide out overall GCD, ensuring leading nonzero coeff > 0
        c_int = {D: int(fr * den_lcm) for D, fr in rats.items()}
        g_all = 0
        for v in c_int.values():
            g_all = math.gcd(g_all, abs(v))
        d_first = min(c_int)
        sgn = -1 if c_int[d_first] < 0 else 1
        c_int = {D: (sgn * v) // g_all for D, v in c_int.items()}
        basis_int.append(c_int)

    # Compute exact rational Jacobi Hecke matrices T_ell on basis_int!
    hecke_mats = {}
    probe_Ds_all = sorted({D for b in basis_int for D in b})
    for ell in hecke_primes:
        if m % ell == 0:
            continue
        # Need ell^2 * D <= D_complete (guaranteed unclipped!)
        cand_Ds = [D for D in probe_Ds_all if ell * ell * D <= D_complete]
        # Select dim_found linearly independent probe rows
        sel_Ds = []
        A_rows = []
        for D in cand_Ds:
            row = [Fraction(basis_int[a].get(D, 0)) for a in range(dim_found)]
            if all(v == 0 for v in row):
                continue
            # Test rank increment via simple elimination
            test_M = A_rows + [row]
            # Check independence
            r_tmp = [list(rr) for rr in test_M]
            rk = 0
            for c in range(dim_found):
                piv = next((i for i in range(rk, len(r_tmp)) if r_tmp[i][c] != 0), -1)
                if piv == -1:
                    continue
                r_tmp[rk], r_tmp[piv] = r_tmp[piv], r_tmp[rk]
                inv = Fraction(1) / r_tmp[rk][c]
                r_tmp[rk] = [x * inv for x in r_tmp[rk]]
                for i in range(len(r_tmp)):
                    if i != rk and r_tmp[i][c] != 0:
                        fac = r_tmp[i][c]
                        r_tmp[i] = [r_tmp[i][j] - fac * r_tmp[rk][j] for j in range(dim_found)]
                rk += 1
            if rk > len(A_rows):
                A_rows.append(row)
                sel_Ds.append(D)
                if len(sel_Ds) == dim_found:
                    break
        if len(sel_Ds) < dim_found:
            continue
        # Compute (T_ell basis_int[b])(D) for each basis b and probe D:
        #   (T_ell c)(D) = c(ell^2 * D) + kronecker(-D, ell) * c(D) + ell * c(D // ell^2 if ell^2 | D else 0)
        def apply_T_ell(c_dict: dict[int, int], D: int) -> int:
            v = c_dict.get(ell * ell * D, 0) + _kronecker(-D, ell) * c_dict.get(D, 0)
            if D % (ell * ell) == 0:
                v += ell * c_dict.get(D // (ell * ell), 0)
            return v

        T_cols = []
        for b_idx in range(dim_found):
            rhs_b = [Fraction(apply_T_ell(basis_int[b_idx], D)) for D in sel_Ds]
            T_cols.append(_solve_frac_linear(A_rows, rhs_b))
        # T_mat[a][b] = coeff of basis[a] in T_ell(basis[b])
        T_mat = [[T_cols[b][a] for b in range(dim_found)] for a in range(dim_found)]
        # Verify ALL remaining cand_Ds match EXACTLY!
        for D in cand_Ds:
            for b_idx in range(dim_found):
                lhs = Fraction(apply_T_ell(basis_int[b_idx], D))
                rhs = sum(T_mat[a][b_idx] * Fraction(basis_int[a].get(D, 0)) for a in range(dim_found))
                if lhs != rhs:
                    raise RuntimeError(f"Hecke T_{ell} consistency failed at m={m}, D={D}: {lhs} != {rhs}")
        hecke_mats[ell] = T_mat

    # Verify Hecke commutation [T_p, T_q] == 0 exactly over Q!
    comm_checks = {}
    h_keys = sorted(hecke_mats)
    for i in range(len(h_keys)):
        for j in range(i + 1, len(h_keys)):
            p1, p2 = h_keys[i], h_keys[j]
            A1, A2 = hecke_mats[p1], hecke_mats[p2]
            ok = True
            for r in range(dim_found):
                for c in range(dim_found):
                    v1 = sum(A1[r][k] * A2[k][c] for k in range(dim_found))
                    v2 = sum(A2[r][k] * A1[k][c] for k in range(dim_found))
                    if v1 != v2:
                        ok = False
            comm_checks[f"[T_{p1},T_{p2}]==0"] = ok
            if not ok:
                raise RuntimeError(f"Hecke operators T_{p1} and T_{p2} failed to commute at m={m}!")

    # Diagonalize into exact high-precision real Hecke eigenforms!
    eigenforms = []
    with mp.workdps(dps_alg):
        if dim_found == 1:
            eigs = {p: mp.mpf(hecke_mats[p][0][0].numerator) / mp.mpf(hecke_mats[p][0][0].denominator) for p in h_keys}
            eigenforms.append({
                "index": 0,
                "hecke_ap": {p: mp.nstr(v, 30) for p, v in eigs.items()},
                "hecke_ap_mpf": eigs,
                "coeffs": {D: mp.mpf(v) for D, v in basis_int[0].items()},
                "coeffs_int": dict(basis_int[0]),
            })
        else:
            # Find a splitting Hecke operator (or linear combo) with distinct eigenvalues
            p_split = h_keys[0]
            M_mp = mp.matrix([[mp.mpf(hecke_mats[p_split][r][c].numerator) / mp.mpf(hecke_mats[p_split][r][c].denominator)
                               for c in range(dim_found)] for r in range(dim_found)])
            if dim_found == 2:
                # Exact 200-digit closed-form quadratic eigenvalues & eigenvectors (zero numerical noise!)
                tr = M_mp[0, 0] + M_mp[1, 1]
                det = M_mp[0, 0] * M_mp[1, 1] - M_mp[0, 1] * M_mp[1, 0]
                disc = tr * tr - 4 * det
                if disc <= 0:
                    raise RuntimeError(f"Expected real split eigenvalues at m={m}, got disc={disc}")
                sq = mp.sqrt(disc)
                evals = [(tr + sq) / 2, (tr - sq) / 2]
                evecs = []
                for lam in evals:
                    if abs(M_mp[0, 1]) > mp.mpf("1e-50"):
                        v = [M_mp[0, 1], lam - M_mp[0, 0]]
                    else:
                        v = [lam - M_mp[1, 1], M_mp[1, 0]]
                    evecs.append(v)
            else:
                evals_c, VR = mp.eig(M_mp)
                order = sorted(range(dim_found), key=lambda idx: -mp.re(evals_c[idx]))
                evals = [mp.re(evals_c[idx]) for idx in order]
                evecs = [[mp.re(VR[r, idx]) for r in range(dim_found)] for idx in order]

            for e_idx, (lam_p0, vec) in enumerate(zip(evals, evecs)):
                # Form linear combination sum_a vec[a] * basis_int[a]
                comb = {}
                for D in probe_Ds_all:
                    val = mp.fsum(vec[a] * mp.mpf(basis_int[a].get(D, 0)) for a in range(dim_found))
                    if abs(val) > mp.mpf("1e-120"):
                        comb[D] = val
                # Normalize so first nonzero coefficient (smallest D) is +1!
                d_first = min(comb)
                scale = comb[d_first]
                comb = {D: v / scale for D, v in comb.items()}
                # Extract ALL Hecke eigenvalues a_p for p in h_keys by action on vec!
                ap_map = {}
                for p in h_keys:
                    Mp = mp.matrix([[mp.mpf(hecke_mats[p][r][c].numerator) / mp.mpf(hecke_mats[p][r][c].denominator)
                                     for c in range(dim_found)] for r in range(dim_found)])
                    Mv = [mp.fsum(Mp[r, c] * vec[c] for c in range(dim_found)) for r in range(dim_found)]
                    k_nz = max(range(dim_found), key=lambda r: abs(vec[r]))
                    ap_val = Mv[k_nz] / vec[k_nz]
                    # Verify eigenvector residual < 1e-160!
                    res_ev = max(abs(Mv[r] - ap_val * vec[r]) for r in range(dim_found))
                    if res_ev > mp.mpf("1e-150"):
                        raise RuntimeError(f"Simultaneous eigenform check failed at m={m}, p={p}: res={res_ev}")
                    ap_map[p] = ap_val
                eigenforms.append({
                    "index": e_idx,
                    "hecke_ap": {p: mp.nstr(v, 30) for p, v in ap_map.items()},
                    "hecke_ap_mpf": ap_map,
                    "coeffs": comb,
                    "basis_weights": [mp.nstr(x / scale, 40) for x in vec],
                })

    return {
        "m": m,
        "dim_cusp": dim_found,
        "D_max": D_max_buf,
        "basis_int": basis_int,
        "hecke_matrices": {p: [[str(x) for x in row] for row in mat] for p, mat in hecke_mats.items()},
        "hecke_commutation": comm_checks,
        "eigenforms": eigenforms,
    }


# ============================================================================
# 3. 28T C11 Eichler-Zagier CRT/Wang Solvers for W_p (1/Phi_10) & DMZ K_m
# ============================================================================

def reconstruct_W_weak_crt(
    m: int,
    tc_int: dict[int, dict[int, int]],
    p24_m1: int,
    n_max: int = 10,
    n_primes: int | None = None,
    H_frac: list[Fraction] | None = None,
    n_threads: int = 12,
) -> dict:
    """
    28T C11 exact multi-prime CRT + Wang rational reconstruction of W_p in J_{2, p}^{weak}
    satisfying Delta * psi_p^F = -p_24(p+1) * (H | V_p) + W_p (Dabholkar-Murthy-Zagier arXiv:1208.4074),
    with mandatory independent check-prime verification.
    """
    m, n_max = int(m), int(n_max)
    ncols, meta = ez_weak_dim(m)
    D_max = 4 * m * n_max
    if H_frac is None:
        H_frac = build_hurwitz_H_frac(D_max)
    H12 = [int(h * 12) for h in H_frac]

    # Collect all available (n, r) constraints
    eq_n, eq_r = [], []
    w_exact_parts = []  # (tc_val, hv12)
    for r in range(0, m + 1):
        row_tc = tc_int.get(r, {})
        for n in range(0, n_max + 1):
            D = 4 * m * n - r * r
            if D not in row_tc:
                continue
            g = math.gcd(math.gcd(n, r), m)
            hv12 = 0
            for a in range(1, g + 1):
                if g % a == 0 and D // (a * a) >= 0:
                    hv12 += a * H12[D // (a * a)]
            eq_n.append(n)
            eq_r.append(r)
            w_exact_parts.append((row_tc[D], hv12))

    n_eq = len(eq_n)
    if n_eq < ncols:
        raise ValueError(f"Insufficient equations ({n_eq}) for dim J_{{2,{m}}}^{{weak}} = {ncols}; increase n_max.")

    if n_primes is None:
        # 60-bit primes give ~18 digits each (only 9..19 primes needed for full exact CRT).
        n_primes = max(8, int(math.ceil(0.32 * m)) + 4)

    n_tot = n_primes + 1  # +1 independent check prime!
    primes = _next_primes_above((1 << 60) + 1009, n_tot)
    pr_arr = np.ascontiguousarray(primes, dtype=np.uint64)
    eq_n_arr = np.ascontiguousarray(eq_n, dtype=np.int32)
    eq_r_arr = np.ascontiguousarray(eq_r, dtype=np.int32)

    rhs_all = np.empty((n_tot, n_eq), dtype=np.uint64)
    for pi, pr in enumerate(primes):
        inv12 = pow(12, -1, pr)
        p24_m = p24_m1 % pr
        for ei, (tc_v, hv12) in enumerate(w_exact_parts):
            rhs_all[pi, ei] = (tc_v + p24_m * (hv12 % pr) * inv12) % pr

    sol_all = np.empty((n_tot, ncols), dtype=np.uint64)
    rc_all = np.empty(n_tot, dtype=np.int32)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    lib = _get_lib()
    ret = lib.lg_ez_weak_solve_crt_batch(
        m, n_max, n_eq,
        eq_n_arr.ctypes.data_as(p_i), eq_r_arr.ctypes.data_as(p_i),
        n_tot, pr_arr.ctypes.data_as(p_u64),
        np.ascontiguousarray(rhs_all).ctypes.data_as(p_u64),
        validate_n_threads(n_threads),
        sol_all.ctypes.data_as(p_u64), rc_all.ctypes.data_as(p_i),
    )
    if ret != ncols or not np.all(rc_all == 0):
        raise RuntimeError(f"lg_ez_weak_solve_crt_batch failed ret={ret}, rc_all={rc_all.tolist()}")

    p_use = primes[:-1]
    p_chk = primes[-1]
    M = 1
    for pr in p_use:
        M *= pr
    Mi_list = [M // pr for pr in p_use]
    inv_Mi = [pow(M // pr, -1, pr) for pr in p_use]

    rats = []
    den_lcm = 1
    for c in range(ncols):
        x = 0
        for pi, (Mi, invm) in enumerate(zip(Mi_list, inv_Mi)):
            x += int(sol_all[pi, c]) * Mi * invm
        x %= M
        fr = _wang_rat_recon(x, M)
        if fr is None:
            raise RuntimeError(f"Wang reconstruction failed at m={m}, col={c}; increase n_primes above {n_primes}")
        if (fr.numerator * pow(fr.denominator, -1, p_chk)) % p_chk != int(sol_all[-1, c]):
            raise RuntimeError(f"Check-prime verification FAILED at m={m}, col={c}; increase n_primes above {n_primes}")
        den_lcm = math.lcm(den_lcm, fr.denominator)
        rats.append(fr)

    return {
        "m": m,
        "dim_weak": ncols,
        "meta": meta,
        "w_rats": rats,
        "n_eq_checked": n_eq,
        "n_crt_primes": n_primes,
        "denominator_lcm_digits": len(str(den_lcm)),
    }


def reconstruct_dmz_K_crt(m: int = 37, a_val: int = 0, n_primes: int = 8, n_threads: int = 12) -> dict:
    """Reconstruct DMZ's optimal-growth form K_m (C(-1)=1, C(D<=-2)=0, C(3)=a_val) in J_{2,m}^{weak}."""
    m = int(m)
    n_max = m // 4 + 1
    ncols, meta = ez_weak_dim(m)
    eq_n, eq_r, rhs_vals = [], [], []
    for r in range(0, m + 1):
        for n in range(0, n_max + 1):
            D = 4 * m * n - r * r
            if D < 0 or D == 3:
                eq_n.append(n)
                eq_r.append(r)
                rhs_vals.append(1 if D == -1 else (int(a_val) if D == 3 else 0))

    n_eq = len(eq_n)
    n_tot = n_primes + 1
    primes = _next_primes_above((1 << 60) + 5003, n_tot)
    pr_arr = np.ascontiguousarray(primes, dtype=np.uint64)
    eq_n_arr = np.ascontiguousarray(eq_n, dtype=np.int32)
    eq_r_arr = np.ascontiguousarray(eq_r, dtype=np.int32)
    rhs_all = np.empty((n_tot, n_eq), dtype=np.uint64)
    for pi, pr in enumerate(primes):
        for ei, rv in enumerate(rhs_vals):
            rhs_all[pi, ei] = rv % pr

    sol_all = np.empty((n_tot, ncols), dtype=np.uint64)
    rc_all = np.empty(n_tot, dtype=np.int32)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    lib = _get_lib()
    ret = lib.lg_ez_weak_solve_crt_batch(
        m, n_max, n_eq,
        eq_n_arr.ctypes.data_as(p_i), eq_r_arr.ctypes.data_as(p_i),
        n_tot, pr_arr.ctypes.data_as(p_u64),
        np.ascontiguousarray(rhs_all).ctypes.data_as(p_u64),
        validate_n_threads(n_threads),
        sol_all.ctypes.data_as(p_u64), rc_all.ctypes.data_as(p_i),
    )
    if ret != ncols or not np.all(rc_all == 0):
        raise RuntimeError(f"DMZ K_{m} CRT solve failed ret={ret}, rc={rc_all.tolist()}")

    p_use, p_chk = primes[:-1], primes[-1]
    M = 1
    for pr in p_use:
        M *= pr
    Mi_list = [M // pr for pr in p_use]
    inv_Mi = [pow(M // pr, -1, pr) for pr in p_use]
    rats = []
    for c in range(ncols):
        x = sum(int(sol_all[pi, c]) * Mi_list[pi] * inv_Mi[pi] for pi in range(n_primes)) % M
        fr = _wang_rat_recon(x, M)
        if fr is None or (fr.numerator * pow(fr.denominator, -1, p_chk)) % p_chk != int(sol_all[-1, c]):
            raise RuntimeError(f"DMZ K_{m} check-prime failed at col={c}")
        rats.append(fr)
    return {"m": m, "dim_weak": ncols, "meta": meta, "w_rats": rats, "n_eq_checked": n_eq}


# ============================================================================
# 4. 28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Regularized Petersson
# ============================================================================

def _mp_leggauss(n: int, dps: int = 195) -> tuple[list[mp.mpf], list[mp.mpf]]:
    xs0, _ = np.polynomial.legendre.leggauss(n)
    xs_mp, ws_mp = [], []
    with mp.workdps(dps):
        for x_init in xs0:
            x = mp.mpf(float(x_init))
            for _ in range(9):
                p0, p1 = mp.mpf(1), x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1)
                x -= p1 / dp
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            xs_mp.append(x)
            ws_mp.append(2 / ((1 - x * x) * dp * dp))
    return xs_mp, ws_mp


def _build_cap_quad_pts(Nth: int, Nx: int, dps: int = 195) -> tuple[list[mp.mpf], list[mp.mpf], list[mp.mpf]]:
    ths, wths = _mp_leggauss(Nth, dps=dps)
    xs, wxs = _mp_leggauss(Nx, dps=dps)
    px, py, pw = [], [], []
    with mp.workdps(dps):
        th_lo, th_hi = mp.pi / 3, mp.pi / 2
        half_th = (th_hi - th_lo) / 2
        mid_th = (th_hi + th_lo) / 2
        for ith in range(Nth):
            th = mid_th + half_th * ths[ith]
            wth = half_th * wths[ith]
            y = mp.sin(th)
            dy = mp.cos(th)
            x_lo, x_hi = dy, mp.mpf("0.5")
            half_x = (x_hi - x_lo) / 2
            mid_x = (x_hi + x_lo) / 2
            ymh = y ** mp.mpf("-0.5")
            for ix in range(Nx):
                px.append(mid_x + half_x * xs[ix])
                py.append(y)
                pw.append(2 * wth * dy * (half_x * wxs[ix]) * ymh)
    return px, py, pw


def _build_strip_quad_pts(y_lo: float, y_hi: float, Ny: int = 14, Nx_trap: int = 80, dps: int = 195):
    ys, wys = _mp_leggauss(Ny, dps=dps)
    px, py, pw = [], [], []
    with mp.workdps(dps):
        ylo, yhi = mp.mpf(str(y_lo)), mp.mpf(str(y_hi))
        mid_y, half_y = (yhi + ylo) / 2, (yhi - ylo) / 2
        for iy in range(Ny):
            y = mid_y + half_y * ys[iy]
            wy = half_y * wys[iy]
            ymh = y ** mp.mpf("-0.5")
            for k in range(Nx_trap // 2 + 1):
                x = mp.mpf(k) / Nx_trap
                wx = mp.mpf(1) / Nx_trap if (k == 0 or k == Nx_trap // 2) else mp.mpf(2) / Nx_trap
                px.append(x)
                py.append(y)
                pw.append(wy * wx * ymh)
    return px, py, pw


def compute_regularized_petersson_bf640(
    m: int,
    meta: list[tuple[int, int, int]],
    w_rats: list[Fraction | mp.mpf],
    cusp_forms: list[dict[int, int | mp.mpf]],
    grid1: tuple[int, int] = (24, 96),
    grid2: tuple[int, int] | None = (28, 112),
    nmax_cap: int = 24,
    nmax_fft: int = 27,
    N_fft: int = 56,
    y_fft: float = 1.5,
    check_split_height: bool = True,
    N_tx_strip: int = 80,
    check_int_scale: int = 12,
    n_threads: int = 12,
) -> dict:
    """
    28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Regularized Petersson Projector!
    Simultaneously projects W_m onto ARBITRARY n_cusp >= 1 cusp eigenforms (rational OR
    irrational algebraic, e.g. both Q(sqrt(5)) eigenforms at m = 67!) and computes their
    full n_cusp x n_cusp Petersson Gram matrix, exact Parseval tails, 12*c_W integrality,
    Grid 1 vs Grid 2 convergence, and y_cut = 1.0 vs 1.25 split-height invariance!
    """
    m = int(m)
    nt = validate_n_threads(n_threads)
    n_basis = len(meta)
    n_cusp = len(cusp_forms)
    if m < 1 or n_basis < 1 or n_cusp < 1 or len(w_rats) != n_basis:
        raise ValueError("Invalid m, meta, w_rats, or cusp_forms")

    meta_j = np.ascontiguousarray([t[0] for t in meta], dtype=np.int32)
    meta_a = np.ascontiguousarray([t[1] for t in meta], dtype=np.int32)
    meta_b = np.ascontiguousarray([t[2] for t in meta], dtype=np.int32)
    w_limbs, w_exps, w_signs = pack_bf640_array(w_rats)

    # Group union of cusp form nonzero discriminants by r = 0..m
    all_Ds = sorted({D for cf in cusp_forms for D, v in cf.items() if v != 0})
    r_offsets = [0]
    c_D_list = []
    c_vals_flat = []
    for r in range(m + 1):
        for D in all_Ds:
            if (D + r * r) % (4 * m) == 0:
                c_D_list.append(int(D))
                for a in range(n_cusp):
                    c_vals_flat.append(cusp_forms[a].get(D, 0))
        r_offsets.append(len(c_D_list))
    r_off_arr = np.ascontiguousarray(r_offsets, dtype=np.int32)
    c_D_arr = np.ascontiguousarray(c_D_list, dtype=np.int32)
    c_limbs, c_exps, c_signs = pack_bf640_array(c_vals_flat)

    lib = _get_lib()
    p_i = ctypes.POINTER(ctypes.c_int)
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)

    # Step 1: 640-bit Horizontal Parseval FFT at y = y_fft
    # For D = 4*m*n - r^2 with 0 <= r <= m, the maximum n needed is (max(all_Ds) + m^2) // (4*m),
    # NOT max(all_Ds) // (4*m) + 1 (which silently dropped large-r tail modes like m=61, r=61, n=18 -> 1.01e-10 bias)!
    n_parseval_needed = (max(all_Ds) + m * m) // (4 * m)
    nmax_fft_use = max(int(nmax_fft), n_parseval_needed + 2)
    N_fft_use = max(int(N_fft), 2 * n_parseval_needed + 4)
    n_parseval_max = n_parseval_needed
    y_l, y_e, y_s = val_to_bf640_single(mp.mpf(str(y_fft)))
    tot_cw = (m + 1) * (n_parseval_max + 1)
    cw_l = np.empty(tot_cw * BF_NLIMBS, dtype=np.uint64)
    cw_e = np.empty(tot_cw, dtype=np.int64)
    cw_s = np.empty(tot_cw, dtype=np.int32)
    rc = lib.lg_dct_parseval_fft_bf640(
        m, nmax_fft_use, int(n_parseval_max), N_fft_use,
        y_l.ctypes.data_as(p_u64), ctypes.c_int64(y_e), ctypes.c_int(y_s),
        n_basis, meta_j.ctypes.data_as(p_i), meta_a.ctypes.data_as(p_i), meta_b.ctypes.data_as(p_i),
        w_limbs.ctypes.data_as(p_u64), w_exps.ctypes.data_as(p_i64), w_signs.ctypes.data_as(p_i),
        nt, cw_l.ctypes.data_as(p_u64), cw_e.ctypes.data_as(p_i64), cw_s.ctypes.data_as(p_i),
    )
    if rc != 0:
        raise RuntimeError(f"lg_dct_parseval_fft_bf640 failed rc={rc}")

    cw_mp = unpack_bf640_array(cw_l, cw_e, cw_s, dps=195)
    c_w = {}
    max_int_err = mp.mpf(0)
    with mp.workdps(195):
        for r in range(m + 1):
            for n in range(n_parseval_max + 1):
                vr = cw_mp[r * (n_parseval_max + 1) + n]
                D = 4 * m * n - r * r
                c_w[(D, r)] = vr
                if n <= 14 and check_int_scale > 0:
                    vs = check_int_scale * vr
                    err = abs(vs - mp.nint(vs)) / max(abs(mp.nint(vs)), mp.mpf(1))
                    if err > max_int_err:
                        max_int_err = err

        def parseval_tails(y_cut: mp.mpf):
            wg_t = [mp.mpf(0)] * n_cusp
            gg_t = [[mp.mpf(0)] * n_cusp for _ in range(n_cusp)]
            for r in range(m + 1):
                mult = mp.mpf(1 if (r == 0 or r == m) else 2)
                for idx in range(r_offsets[r], r_offsets[r + 1]):
                    D = c_D_list[idx]
                    a_exp = mp.pi * D / m
                    integ = mult * mp.sqrt(mp.pi / a_exp) * mp.erfc(mp.sqrt(a_exp * y_cut))
                    cwr = c_w.get((D, r), mp.mpf(0))
                    c_vec = [mp.mpf(cusp_forms[a].get(D, 0)) for a in range(n_cusp)]
                    for a in range(n_cusp):
                        wg_t[a] += integ * cwr * c_vec[a]
                        for b in range(n_cusp):
                            gg_t[a][b] += integ * c_vec[a] * c_vec[b]
            return wg_t, gg_t

        wg_t10, gg_t10 = parseval_tails(mp.mpf("1.0"))
        wg_t125, gg_t125 = parseval_tails(mp.mpf("1.25"))

    # Helper to run C11 640-bit cap/strip integral
    def eval_region(px, py, pw):
        n_pts = len(px)
        xl, xe, xs = pack_bf640_array(px)
        yl, ye, ys = pack_bf640_array(py)
        wl, we, ws = pack_bf640_array(pw)
        owg_l = np.empty(n_cusp * BF_NLIMBS, dtype=np.uint64)
        owg_e = np.empty(n_cusp, dtype=np.int64)
        owg_s = np.empty(n_cusp, dtype=np.int32)
        ogg_l = np.empty(n_cusp * n_cusp * BF_NLIMBS, dtype=np.uint64)
        ogg_e = np.empty(n_cusp * n_cusp, dtype=np.int64)
        ogg_s = np.empty(n_cusp * n_cusp, dtype=np.int32)
        rc2 = lib.lg_dct_petersson_cap_bf640(
            m, int(nmax_cap), n_basis,
            meta_j.ctypes.data_as(p_i), meta_a.ctypes.data_as(p_i), meta_b.ctypes.data_as(p_i),
            w_limbs.ctypes.data_as(p_u64), w_exps.ctypes.data_as(p_i64), w_signs.ctypes.data_as(p_i),
            n_cusp, r_off_arr.ctypes.data_as(p_i), c_D_arr.ctypes.data_as(p_i),
            c_limbs.ctypes.data_as(p_u64), c_exps.ctypes.data_as(p_i64), c_signs.ctypes.data_as(p_i),
            n_pts,
            xl.ctypes.data_as(p_u64), xe.ctypes.data_as(p_i64), xs.ctypes.data_as(p_i),
            yl.ctypes.data_as(p_u64), ye.ctypes.data_as(p_i64), ys.ctypes.data_as(p_i),
            wl.ctypes.data_as(p_u64), we.ctypes.data_as(p_i64), ws.ctypes.data_as(p_i),
            nt,
            owg_l.ctypes.data_as(p_u64), owg_e.ctypes.data_as(p_i64), owg_s.ctypes.data_as(p_i),
            ogg_l.ctypes.data_as(p_u64), ogg_e.ctypes.data_as(p_i64), ogg_s.ctypes.data_as(p_i),
        )
        if rc2 != 0:
            raise RuntimeError(f"lg_dct_petersson_cap_bf640 failed rc={rc2}")
        wg = unpack_bf640_array(owg_l, owg_e, owg_s, dps=195)
        gg_flat = unpack_bf640_array(ogg_l, ogg_e, ogg_s, dps=195)
        gg = [[gg_flat[a * n_cusp + b] for b in range(n_cusp)] for a in range(n_cusp)]
        return wg, gg

    px1, py1, pw1 = _build_cap_quad_pts(*grid1)
    wg_c1, gg_c1 = eval_region(px1, py1, pw1)

    wg_c2, gg_c2 = None, None
    if grid2 is not None:
        px2, py2, pw2 = _build_cap_quad_pts(*grid2)
        wg_c2, gg_c2 = eval_region(px2, py2, pw2)

    wg_st, gg_st = None, None
    if check_split_height:
        ny_strip = max(14, m // 3 + 6)
        pxs, pys, pws = _build_strip_quad_pts(1.0, 1.25, Ny=ny_strip, Nx_trap=N_tx_strip)
        wg_st, gg_st = eval_region(pxs, pys, pws)

    with mp.workdps(195):
        wg_ref = wg_c2 if wg_c2 is not None else wg_c1
        gg_ref = gg_c2 if gg_c2 is not None else gg_c1
        # Full inner products at y_cut = 1.0
        wg_tot = [wg_ref[a] + wg_t10[a] for a in range(n_cusp)]
        gg_tot = [[gg_ref[a][b] + gg_t10[a][b] for b in range(n_cusp)] for a in range(n_cusp)]
        # Project via full Gram inverse (handles both orthogonal eigenforms AND non-orthogonal bases!)
        G_mat = mp.matrix(gg_tot)
        rhs_v = mp.matrix(wg_tot)
        alphas = list(mp.lu_solve(G_mat, rhs_v))

        # Grid 1 vs Grid 2 convergence
        grid_rels = []
        if wg_c2 is not None:
            G1 = mp.matrix([[gg_c1[a][b] + gg_t10[a][b] for b in range(n_cusp)] for a in range(n_cusp)])
            a1 = list(mp.lu_solve(G1, mp.matrix([wg_c1[a] + wg_t10[a] for a in range(n_cusp)])))
            for a in range(n_cusp):
                grid_rels.append(float(abs(alphas[a] - a1[a]) / max(abs(alphas[a]), mp.mpf("1e-50"))))

        # Split-height y_cut = 1.0 vs 1.25 invariance
        split_rels = []
        if check_split_height and wg_st is not None:
            wg_125 = [wg_ref[a] + wg_st[a] + wg_t125[a] for a in range(n_cusp)]
            gg_125 = [[gg_ref[a][b] + gg_st[a][b] + gg_t125[a][b] for b in range(n_cusp)] for a in range(n_cusp)]
            a125 = list(mp.lu_solve(mp.matrix(gg_125), mp.matrix(wg_125)))
            for a in range(n_cusp):
                split_rels.append(float(abs(alphas[a] - a125[a]) / max(abs(alphas[a]), mp.mpf("1e-50"))))

        # Off-diagonal orthogonality diagnostic for n_cusp >= 2
        max_offdiag_cos = 0.0
        for a in range(n_cusp):
            for b in range(a + 1, n_cusp):
                cos_ab = float(abs(gg_tot[a][b]) / mp.sqrt(abs(gg_tot[a][a] * gg_tot[b][b])))
                if cos_ab > max_offdiag_cos:
                    max_offdiag_cos = cos_ab

        return {
            "m": m,
            "n_cusp": n_cusp,
            "alphas_str": [mp.nstr(a, 35) for a in alphas],
            "alphas_mpf": alphas,
            "petersson_norms_str": [mp.nstr(gg_tot[a][a], 35) for a in range(n_cusp)],
            "petersson_norms_mpf": [gg_tot[a][a] for a in range(n_cusp)],
            "gram_matrix_str": [[mp.nstr(gg_tot[a][b], 25) for b in range(n_cusp)] for a in range(n_cusp)],
            "max_offdiag_orthogonality": max_offdiag_cos,
            "grid_rel_diffs": grid_rels,
            "split_height_rel_diffs": split_rels,
            "fft_int_check_err": float(max_int_err),
        }


def elliptic_curve_periods_exact(weierstrass: tuple[int, int, int, int, int], dps: int = 80) -> dict:
    """Exact AGM real period Omega^+, real-locus period c_inf*Omega^+, and imaginary period Omega^-."""
    a1, a2, a3, a4, a6 = [int(v) for v in weierstrass]
    with mp.workdps(dps + 15):
        b2 = mp.mpf(a1 * a1 + 4 * a2)
        b4 = mp.mpf(2 * a4 + a1 * a3)
        b6 = mp.mpf(a3 * a3 + 4 * a6)
        roots = mp.polyroots([mp.mpf(4), b2, 2 * b4, b6])
        real_r = sorted([mp.re(r) for r in roots if abs(mp.im(r)) < mp.mpf(10) ** (-(dps // 2))])
        if len(real_r) == 3:
            e1, e2, e3 = real_r
            om_re = mp.pi / mp.agm(mp.sqrt(e3 - e1), mp.sqrt(e3 - e2))
            om_im = mp.pi / mp.agm(mp.sqrt(e3 - e1), mp.sqrt(e2 - e1))
            c_inf = 2
        else:
            e1 = real_r[0]
            c2 = 12 * e1 + b2
            c0 = 12 * e1 * e1 + 2 * b2 * e1 + 2 * b4
            q = mp.sqrt(c0 / 4)
            p = c2 / 8
            om_re = mp.pi / mp.agm(mp.sqrt(q), mp.sqrt((q + p) / 2))
            om_im = mp.pi / mp.agm(mp.sqrt(q), mp.sqrt((q - p) / 2))
            c_inf = 1
        return {
            "c_inf": c_inf,
            "Omega_plus": om_re,
            "Omega_real_locus": c_inf * om_re,
            "Omega_minus": om_im,
            "Omega_plus_str": mp.nstr(om_re, dps),
            "Omega_real_locus_str": mp.nstr(c_inf * om_re, dps),
            "Omega_minus_str": mp.nstr(om_im, dps),
        }
