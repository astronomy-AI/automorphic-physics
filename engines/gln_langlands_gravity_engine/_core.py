"""
_core.py — Shared ctypes loader, 640-bit bf640 bit-exact packing, and runtime UBSan switch
for gln_langlands_gravity_engine v1.0.1.

Author: Cameron Buccellato (2026)
"""
from __future__ import annotations

import ctypes
import math
import os
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np

__version__ = "1.0.1"

BF_NLIMBS = 10
BF_BITS = 640
_MASK64 = (1 << 64) - 1

_LIB_CACHE = None
_LIB_PATH_CACHE = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_PATH_CACHE
    pkg_dir = Path(__file__).resolve().parent
    use_ubsan = os.environ.get("GLN_LG_USE_UBSAN", "0").strip() in ("1", "true", "TRUE", "yes")
    fname = "libgln_langlands_gravity_core_ubsan.dylib" if use_ubsan else "libgln_langlands_gravity_core.dylib"
    path = pkg_dir / fname
    if _LIB_CACHE is not None and _LIB_PATH_CACHE == path:
        return _LIB_CACHE
    if not path.exists():
        raise FileNotFoundError(
            f"gln_langlands_gravity_engine shared library not found: {path}. Run `make build` first."
        )
    lib = ctypes.CDLL(str(path))
    _bind_signatures(lib)
    _LIB_CACHE = lib
    _LIB_PATH_CACHE = path
    return lib


def is_ubsan_active() -> bool:
    return os.environ.get("GLN_LG_USE_UBSAN", "0").strip() in ("1", "true", "TRUE", "yes")


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_u64 = ctypes.c_uint64
    c_d = ctypes.c_double
    p_i = ctypes.POINTER(c_i)
    p_i64 = ctypes.POINTER(c_i64)
    p_u64 = ctypes.POINTER(c_u64)
    p_d = ctypes.POINTER(c_d)

    # ---- Pillar 1: nondual_maass_bootstrap ----
    lib.lg_rubinstein_f12_batch.argtypes = [
        c_i, c_i, c_i,
        p_d, p_d, p_d, p_d,
        p_d, p_d, p_d, p_d, p_d, p_d, p_d, p_i,
        c_i,
        p_d, p_d, p_d, p_d,
    ]
    lib.lg_rubinstein_f12_batch.restype = c_i

    lib.lg_rubinstein_eval_L_batch.argtypes = [
        c_i, c_i, c_i,
        p_d, p_d, p_d, p_d,
        c_d, c_d, c_d,
        p_d, p_d, p_d, p_d,
        c_d, c_d, c_d, c_d, c_d, c_i, c_i,
        c_i,
        p_d, p_d, p_d, p_d,
    ]
    lib.lg_rubinstein_eval_L_batch.restype = c_i

    lib.lg_build_higher_rank_dirichlet.argtypes = [
        c_i, c_i, c_i, c_i, p_i, p_d, p_d, p_d, p_d, p_d,
    ]
    lib.lg_build_higher_rank_dirichlet.restype = c_i

    lib.lg_twisted_afe_lm_solve.argtypes = [
        c_i, c_i, c_i, c_i, c_i,
        p_i, p_d, p_d, p_d, p_d, p_d,
        c_i, c_d, c_i,
        p_d, p_d, p_d, p_i,
    ]
    lib.lg_twisted_afe_lm_solve.restype = c_i

    # ---- Pillar 2: mock_jacobi_petersson ----
    lib.lg_chl_phi_inv_mod_batch.argtypes = [
        c_i, c_i, c_i, c_i, p_u64, c_i, p_i, c_i, c_i, c_i, p_i, p_u64, p_u64,
    ]
    lib.lg_chl_phi_inv_mod_batch.restype = c_i

    lib.lg_ez_weak_solve_crt_batch.argtypes = [
        c_i, c_i, c_i, p_i, p_i, c_i, p_u64, p_u64, c_i, p_u64, p_i,
    ]
    lib.lg_ez_weak_solve_crt_batch.restype = c_i

    lib.lg_ez_cusp_basis_mod.argtypes = [
        c_i, c_i, c_u64, c_i, p_i, p_i, p_u64,
    ]
    lib.lg_ez_cusp_basis_mod.restype = c_i

    lib.lg_dct_petersson_cap_bf640.argtypes = [
        c_i, c_i,
        c_i, p_i, p_i, p_i, p_u64, p_i64, p_i,
        c_i, p_i, p_i, p_u64, p_i64, p_i,
        c_i,
        p_u64, p_i64, p_i, p_u64, p_i64, p_i, p_u64, p_i64, p_i,
        c_i,
        p_u64, p_i64, p_i, p_u64, p_i64, p_i,
    ]
    lib.lg_dct_petersson_cap_bf640.restype = c_i

    lib.lg_dct_parseval_fft_bf640.argtypes = [
        c_i, c_i, c_i, c_i,
        p_u64, c_i64, c_i,
        c_i, p_i, p_i, p_i, p_u64, p_i64, p_i,
        c_i,
        p_u64, p_i64, p_i,
    ]
    lib.lg_dct_parseval_fft_bf640.restype = c_i

    # ---- Pillar 3: metaplectic_rademacher ----
    lib.lg_dedekind_12ks.argtypes = [c_i64, c_i64]
    lib.lg_dedekind_12ks.restype = c_i64

    lib.lg_kl_weil_batch.argtypes = [c_i64, c_i64, c_i64, c_i64, c_i64, c_i64, c_i64, c_i, p_d, p_d]
    lib.lg_kl_weil_batch.restype = c_i

    lib.lg_kl_eta_power_batch.argtypes = [c_i64, c_i64, c_i64, c_i64, c_i64, c_i, p_d, p_d]
    lib.lg_kl_eta_power_batch.restype = c_i

    lib.lg_kl_m24_batch.argtypes = [c_i64, c_i64, c_i64, c_i, p_d]
    lib.lg_kl_m24_batch.restype = c_i

    lib.lg_kl_classical_batch.argtypes = [c_i64, c_i64, c_i64, c_i64, c_i, p_d]
    lib.lg_kl_classical_batch.restype = c_i

    lib.lg_bessel_i_scaled_vec.argtypes = [c_i, p_d, p_d, c_i, p_d, p_d]
    lib.lg_bessel_i_scaled_vec.restype = c_i

    lib.lg_rademacher_cumulative_dd.argtypes = [
        c_i, p_d, p_d, c_d, c_d, c_d, c_i, c_i, p_i, p_d, p_d, p_d,
    ]
    lib.lg_rademacher_cumulative_dd.restype = c_i

    # ---- Pillar 4: sl3_sugra_cocycles ----
    lib.lg_sl3_e10_bf640.argtypes = [
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        c_i, c_i, c_i, c_i, c_i,
        p_u64, p_i64, p_i,
    ]
    lib.lg_sl3_e10_bf640.restype = c_i

    lib.lg_epstein_3d_ewald_bf640.argtypes = [
        p_u64, p_i64, p_i,
        p_u64, c_i64, c_i,
        c_i, c_i,
        p_u64, p_i64, p_i,
    ]
    lib.lg_epstein_3d_ewald_bf640.restype = c_i

    lib.lg_elliptic_gamma_bf640_batch.argtypes = [
        c_i, c_i, c_i,
        p_u64, p_i64, p_i, p_u64, p_i64, p_i,
        p_u64, p_i64, p_i, p_u64, p_i64, p_i,
        p_u64, p_i64, p_i, p_u64, p_i64, p_i,
        p_u64, p_i64, p_i, p_u64, p_i64, p_i,
        p_i,
    ]
    lib.lg_elliptic_gamma_bf640_batch.restype = c_i

    lib.lg_sl3_double_rh_integral_bf640.argtypes = [
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        p_u64, c_i64, c_i,
        c_i, c_i, c_i, c_i,
        p_u64, p_i64, p_i,
        p_u64, p_i64, p_i,
    ]
    lib.lg_sl3_double_rh_integral_bf640.restype = c_i

    lib.lg_order3_sieve_prefix.argtypes = [c_i64, c_i, p_i64, p_i64]
    lib.lg_order3_sieve_prefix.restype = c_i

    lib.lg_order3_mellin_bandpass.argtypes = [c_i64, c_d, c_d, c_i, p_d, c_i, p_d, p_d]
    lib.lg_order3_mellin_bandpass.restype = c_i


# ============================================================================
# Bit-Exact 640-Bit bf640 Packing / Unpacking (mpmath / Fraction / int / float)
# ============================================================================

def val_to_bf640_single(x) -> tuple[np.ndarray, int, int]:
    """Convert mp.mpf, Fraction, int, float, or str to exact 640-bit (limbs[10], exp, sign)."""
    with mp.workprec(BF_BITS + 64):
        if isinstance(x, Fraction):
            if x == 0:
                return np.zeros(BF_NLIMBS, dtype=np.uint64), 0, 0
            sgn = 1 if x < 0 else 0
            ax = abs(x)
            num, den = ax.numerator, ax.denominator
            # Exact binary exponent: bit_length(num) - bit_length(den)
            e = num.bit_length() - den.bit_length()
            # We want floor/round( (num / den) * 2^{640 - e} ) in [2^639, 2^640)
            shift = BF_BITS - e
            if shift >= 0:
                # round((num << shift) / den)
                n_sh = num << shift
                iv = (2 * n_sh + den) // (2 * den)
            else:
                d_sh = den << (-shift)
                iv = (2 * num + d_sh) // (2 * d_sh)
            while iv < (1 << (BF_BITS - 1)):
                e -= 1
                shift = BF_BITS - e
                if shift >= 0:
                    n_sh = num << shift
                    iv = (2 * n_sh + den) // (2 * den)
                else:
                    d_sh = den << (-shift)
                    iv = (2 * num + d_sh) // (2 * d_sh)
            while iv >= (1 << BF_BITS):
                iv >>= 1
                e += 1
            limbs = np.array([(iv >> (64 * i)) & _MASK64 for i in range(BF_NLIMBS)], dtype=np.uint64)
            return limbs, int(e), sgn

        xf = mp.mpf(x)
        if mp.isnan(xf) or mp.isinf(xf):
            raise ValueError(f"Non-finite value passed to bf640: {x}")
        if xf == 0:
            return np.zeros(BF_NLIMBS, dtype=np.uint64), 0, 0
        sgn = 1 if xf < 0 else 0
        m, e = mp.frexp(abs(xf))
        iv = int(mp.nint(mp.ldexp(m, BF_BITS)))
        if iv >= (1 << BF_BITS):
            iv >>= 1
            e += 1
        elif iv < (1 << (BF_BITS - 1)):
            iv <<= 1
            e -= 1
        limbs = np.array([(iv >> (64 * i)) & _MASK64 for i in range(BF_NLIMBS)], dtype=np.uint64)
        return limbs, int(e), sgn


def pack_bf640_array(vals) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a sequence of numbers into contiguous (limbs[n*10], exps[n], signs[n])."""
    vals = list(vals)
    n = len(vals)
    limbs = np.zeros((n, BF_NLIMBS), dtype=np.uint64)
    exps = np.zeros(n, dtype=np.int64)
    signs = np.zeros(n, dtype=np.int32)
    for i, v in enumerate(vals):
        l, e, s = val_to_bf640_single(v)
        limbs[i] = l
        exps[i] = e
        signs[i] = s
    return np.ascontiguousarray(limbs.reshape(-1)), np.ascontiguousarray(exps), np.ascontiguousarray(signs)


def bf640_to_mpf(limbs: np.ndarray, exp_v: int, sign_v: int, dps: int = 195) -> mp.mpf:
    """Unpack 640-bit (limbs[10], exp, sign) to mp.mpf at requested decimal precision."""
    with mp.workdps(max(dps, 195)):
        iv = 0
        for i in range(BF_NLIMBS - 1, -1, -1):
            iv = (iv << 64) | int(limbs[i])
        if iv == 0:
            return mp.mpf(0)
        v = mp.ldexp(mp.mpf(iv), int(exp_v) - BF_BITS)
        return -v if int(sign_v) else v


def unpack_bf640_array(limbs: np.ndarray, exps: np.ndarray, signs: np.ndarray, dps: int = 195) -> list[mp.mpf]:
    n = len(exps)
    l2 = limbs.reshape(n, BF_NLIMBS)
    return [bf640_to_mpf(l2[i], int(exps[i]), int(signs[i]), dps=dps) for i in range(n)]


def validate_n_threads(n_threads: int) -> int:
    nt = int(n_threads)
    if nt < 1 or nt > 28:
        raise ValueError(f"n_threads must be in 1..28, got {n_threads}")
    return nt


def sieve_primes(n_max: int) -> list[int]:
    if n_max < 2:
        return []
    is_p = bytearray(b"\x01") * (n_max + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, math.isqrt(n_max) + 1):
        if is_p[i]:
            is_p[i * i : n_max + 1 : i] = bytearray(len(range(i * i, n_max + 1, i)))
    return [i for i in range(2, n_max + 1) if is_p[i]]
