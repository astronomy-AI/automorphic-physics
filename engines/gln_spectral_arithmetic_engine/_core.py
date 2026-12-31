"""
gln_spectral_arithmetic_engine v1.0.2 — _core.py
Shared ctypes loader, thread resolver, prime sieve, and 128-bit integer helpers.
Set GLN_SA_USE_UBSAN=1 in the environment to load the UBSan-instrumented dylib.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import numpy as np

PKG_DIR = Path(__file__).resolve().parent
USE_UBSAN = os.environ.get("GLN_SA_USE_UBSAN", "0") == "1"
LIB_PATH = PKG_DIR / ("libgln_specarith_core_ubsan.dylib" if USE_UBSAN else "libgln_specarith_core.dylib")

if not LIB_PATH.exists():
    raise FileNotFoundError(f"Missing compiled C11 library: {LIB_PATH}. Run scripts/build_engine.py first.")

LIB = ctypes.CDLL(str(LIB_PATH))

c_int = ctypes.c_int
c_i64 = ctypes.c_int64
c_u64 = ctypes.c_uint64
c_dbl = ctypes.c_double
ip    = ctypes.POINTER(c_int)
i64p  = ctypes.POINTER(c_i64)
u64p  = ctypes.POINTER(c_u64)
dp    = ctypes.POINTER(c_dbl)

# --- Pillar 1: Modular Symbols ---
LIB.sa_ms_build_p1.argtypes = [c_int, c_u64, u64p, ip, ip, ip, u64p]
LIB.sa_ms_build_p1.restype  = c_int

LIB.sa_ms_build_quotient.argtypes = [c_int, c_int, c_int, c_u64, c_int, ip, ip, ip, u64p, ip, u64p]
LIB.sa_ms_build_quotient.restype  = c_int

LIB.sa_ms_hecke_matrix.argtypes = [c_int, c_int, c_int, c_u64, c_int, ip, ip, ip, u64p, ip, u64p, u64p, c_int]
LIB.sa_ms_hecke_matrix.restype  = c_int

LIB.sa_ms_eigen_primes_batch.argtypes = [
    c_int, c_int, c_u64, c_int, c_int, c_int, c_int,
    ip, ip, ip, u64p, u64p, ip, u64p,
    c_int, ip, u64p, c_int,
]
LIB.sa_ms_eigen_primes_batch.restype = c_int

LIB.sa_ms_atkin_lehner_exact.argtypes = [c_int, c_int, c_int, c_u64, c_int, ip, ip, ip, u64p, ip, u64p, u64p]
LIB.sa_ms_atkin_lehner_exact.restype  = c_int

# --- Pillar 2: Kloosterman / Hyper-Kl_n / Banana / Hadamard ---
LIB.sa_kl_moments_fp_batch.argtypes  = [i64p, c_int, c_int, i64p, u64p, dp, c_int]
LIB.sa_kl_moments_fp_batch.restype   = None

LIB.sa_kl_moments_fp2_batch.argtypes = [i64p, c_int, c_int, i64p, u64p, dp, c_int]
LIB.sa_kl_moments_fp2_batch.restype  = None

LIB.sa_kl_hyper_fp_batch.argtypes = [i64p, c_int, c_int, c_int, c_i64, c_i64, i64p, u64p, dp, dp, dp, c_int]
LIB.sa_kl_hyper_fp_batch.restype  = None

LIB.sa_banana_traces_fp_batch.argtypes  = [i64p, c_int, c_int, c_int, i64p, i64p, c_int, i64p, u64p, dp, c_int]
LIB.sa_banana_traces_fp_batch.restype   = None

LIB.sa_banana_traces_fp2_batch.argtypes = [i64p, c_int, c_int, c_int, i64p, i64p, c_int, i64p, u64p, dp, c_int]
LIB.sa_banana_traces_fp2_batch.restype  = None

LIB.sa_banana_all_t_scan_batch.argtypes = [i64p, c_int, c_int, i64p, c_int, i64p, u64p, dp, c_int]
LIB.sa_banana_all_t_scan_batch.restype  = None

LIB.sa_banana_all_t_rat_scan_batch.argtypes = [i64p, c_int, c_int, i64p, i64p, c_int, i64p, u64p, dp, c_int]
LIB.sa_banana_all_t_rat_scan_batch.restype  = None

LIB.sa_hadamard_alpha_batch.argtypes = [c_int, c_int, i64p, i64p, c_int, i64p, c_int, i64p, c_int]
LIB.sa_hadamard_alpha_batch.restype  = None

LIB.sa_hadamard_all_t_ntt_batch.argtypes = [c_int, c_int, i64p, c_int, i64p, c_int, i64p, c_int]
LIB.sa_hadamard_all_t_ntt_batch.restype  = None

LIB.sa_hadamard_all_t_rat_ntt_batch.argtypes = [c_int, c_int, i64p, c_int, i64p, i64p, c_int, i64p, c_int]
LIB.sa_hadamard_all_t_rat_ntt_batch.restype  = None

LIB.sa_hadamard_beta_batch.argtypes = [c_int, c_int, c_i64, c_i64, i64p, c_int, i64p, i64p, c_int]
LIB.sa_hadamard_beta_batch.restype  = None

# --- Pillar 3: Deep Siegel Sp_4(Z) ---
LIB.sa_sp4_conv4_jacobi_ntt_mod.argtypes = [c_u64, c_u64, c_int, c_int, u64p, u64p, u64p]
LIB.sa_sp4_conv4_jacobi_ntt_mod.restype  = c_int

LIB.sa_sp4_build_jacobi_tables_mod.argtypes = [c_u64, c_u64, c_int, c_int, u64p, u64p, u64p, u64p, u64p, u64p]
LIB.sa_sp4_build_jacobi_tables_mod.restype  = c_int

LIB.sa_sp4_conv2_batch_mod.argtypes = [
    c_u64, c_int, c_int, u64p, ip, ip,
    c_int, ip, ip, c_int, ip, c_int, u64p,
]
LIB.sa_sp4_conv2_batch_mod.restype = c_int

LIB.sa_sp4_scale_mod_u64.argtypes = [c_int, c_u64, c_u64, u64p, u64p]
LIB.sa_sp4_scale_mod_u64.restype  = None

# --- Pillar 4: Fast High-R Maass & General Gamma_0(N, chi) ---
LIB.sa_k_scaled_fast_vec.argtypes = [c_dbl, dp, dp, c_int, c_int]
LIB.sa_k_scaled_fast_vec.restype  = None

LIB.sa_k_complex_vec.argtypes = [c_int, dp, dp, dp, dp, dp, c_int]
LIB.sa_k_complex_vec.restype  = None

LIB.sa_maass_scan_sl2z_fast.argtypes = [c_int, dp, c_int, c_dbl, c_dbl, dp, dp, c_int]
LIB.sa_maass_scan_sl2z_fast.restype  = None

LIB.sa_maass_scan_sl2z_fast_ex.argtypes = [c_int, dp, c_int, c_dbl, c_dbl, dp, dp, dp, c_int]
LIB.sa_maass_scan_sl2z_fast_ex.restype  = None

LIB.sa_maass_refine_sl2z_batch.argtypes = [c_int, dp, c_dbl, c_int, c_dbl, c_dbl, c_int, dp, dp, dp, dp, c_int]
LIB.sa_maass_refine_sl2z_batch.restype  = None

LIB.sa_maass_phase2_sl2z_fast.argtypes = [c_dbl, c_int, c_int, dp, c_int, c_dbl, dp, c_int]
LIB.sa_maass_phase2_sl2z_fast.restype  = None

LIB.sa_maass_gamma0N_matrix.argtypes = [c_dbl, c_int, c_int, c_int, c_int, c_dbl, dp, ip, dp, dp, dp, dp, c_int]
LIB.sa_maass_gamma0N_matrix.restype  = None

LIB.sa_maass_gamma0N_matrix_ex.argtypes = [c_dbl, c_int, c_int, c_int, c_int, c_dbl, dp, ip, dp, dp, dp, dp, dp, c_int]
LIB.sa_maass_gamma0N_matrix_ex.restype  = None

LIB.sa_maass_gamma0N_scan_svd.argtypes = [c_int, dp, c_int, c_int, c_int, c_int, c_dbl, dp, ip, dp, dp, dp, dp, c_int]
LIB.sa_maass_gamma0N_scan_svd.restype  = None

LIB.sa_maass_gamma0N_scan_svd_ex.argtypes = [c_int, dp, c_int, c_int, c_int, c_int, c_dbl, dp, ip, dp, dp, dp, dp, dp, c_int]
LIB.sa_maass_gamma0N_scan_svd_ex.restype  = None

LIB.sa_sym2_coeffs_batch.argtypes = [c_int, c_int, c_int, c_int, ip, dp, dp, c_int]
LIB.sa_sym2_coeffs_batch.restype  = None


def resolve_threads(n_threads: int | None) -> int:
    if n_threads is None:
        return 12
    return max(1, min(28, int(n_threads)))


def primes_up_to(limit: int) -> list[int]:
    if limit < 2:
        return []
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    r = int(limit ** 0.5)
    for i in range(2, r + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i in range(2, limit + 1) if sieve[i]]


def i128_to_pyint(hi: int, lo: int) -> int | None:
    """Convert signed 128-bit (int64 hi, uint64 lo) to Python int; returns None on sentinel INT64_MIN."""
    if int(hi) == -(1 << 63) and int(lo) == 0:
        return None
    return (int(hi) << 64) | int(lo)


def kronecker_symbol(D: int, n: int) -> int:
    """Exact Kronecker symbol (D / n) for discriminant D and integer n >= 0."""
    if n == 0:
        return 1 if abs(D) == 1 else 0
    if n < 0:
        n = -n
        s = -1 if D < 0 else 1
    else:
        s = 1
    # Factor out powers of 2
    v2 = 0
    while (n & 1) == 0:
        n >>= 1
        v2 += 1
    if v2:
        if (D & 1) == 0:
            return 0
        if v2 & 1:
            d8 = D & 7
            if d8 == 3 or d8 == 5:
                s = -s
    a = D % n
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            n8 = n & 7
            if n8 == 3 or n8 == 5:
                s = -s
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            s = -s
        a %= n
    return s if n == 1 else 0


def validate_kronecker_conductor(N: int, chi_disc: int) -> None:
    """Validate that chi_disc defines a genuine Dirichlet character modulo N (fixes silent non-periodic fake characters).
    Allows chi_disc == 1 (trivial) or any discriminant D (D == 0 or 1 mod 4) whose exact conductor divides N
    and whose prime factors divide N (so (D / u) is strictly periodic and multiplicative on (Z/NZ)^*)."""
    N = int(N)
    D = int(chi_disc)
    if D == 1:
        return
    if D == 0 or (D % 4) not in (0, 1):
        raise ValueError(
            f"Invalid quadratic discriminant chi_disc={D}: a Kronecker character discriminant must satisfy D == 0 or 1 (mod 4)."
        )
    # Extract exact conductor f of the primitive quadratic character (D / .):
    # Write D = s^2 * D_0 with D_0 fundamental (squarefree odd part; 2-part in {1, -4, 8, -8}).
    m = abs(D)
    v2 = 0
    while (m & 1) == 0:
        m >>= 1
        v2 += 1
    # Remove odd square factors from odd part m
    odd_sf = 1
    rem = m
    d = 3
    while d * d <= rem:
        if rem % d == 0:
            cnt = 0
            while rem % d == 0:
                rem //= d
                cnt += 1
            if cnt & 1:
                odd_sf *= d
        d += 2
    if rem > 1:
        odd_sf *= rem
    sgn = -1 if D < 0 else 1
    # Fundamental discriminant D_0 has conductor |D_0|
    if v2 % 2 == 1:
        cond = 8 * odd_sf
    else:
        if (sgn * odd_sf) % 4 == 1:
            cond = odd_sf
        else:
            cond = 4 * odd_sf
    if N % cond != 0:
        raise ValueError(
            f"Kronecker character chi_disc={D} has conductor {cond}, which does NOT divide level N={N} "
            f"(so (chi_disc / u) is not a valid Dirichlet character modulo {N})."
        )
    # Also ensure every prime dividing D divides N (otherwise (D / u) vanishes on units coprime to N!)
    tmp = abs(D)
    p = 2
    while p * p <= tmp:
        if tmp % p == 0:
            if N % p != 0:
                raise ValueError(
                    f"Prime {p} divides chi_disc={D} but does not divide N={N}, making (chi_disc / u) vanish on units mod {N}."
                )
            while tmp % p == 0:
                tmp //= p
        p += 1
    if tmp > 1 and N % tmp != 0:
        raise ValueError(
            f"Prime {tmp} divides chi_disc={D} but does not divide N={N}, making (chi_disc / u) vanish on units mod {N}."
        )
