"""
gln_automorphic_engine._core — ctypes loader, thread configuration, and shared helpers.
Set environment variable GLN_USE_UBSAN=1 to load the UBSan-instrumented verification dylib.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PKG_DIR.parent
PROD_DYLIB = PKG_DIR / "libgln_automorphic_core.dylib"
UBSAN_DYLIB = PKG_DIR / "libgln_automorphic_core_ubsan.dylib"

DEFAULT_THREADS = min(12, max(1, os.cpu_count() or 8))


def resolve_threads(n_threads: int | None) -> int:
    if n_threads is None:
        return DEFAULT_THREADS
    return max(1, min(28, int(n_threads)))


def _load_lib() -> tuple[ctypes.CDLL, Path]:
    use_ubsan = os.environ.get("GLN_USE_UBSAN", "0") == "1"
    path = UBSAN_DYLIB if use_ubsan else PROD_DYLIB
    if not path.exists():
        raise FileNotFoundError(
            f"Compiled C11 core library not found at {path}. "
            f"Run `make build` from the repository root first."
        )
    lib = ctypes.CDLL(str(path))
    _bind_signatures(lib)
    return lib, path


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_i = ctypes.c_int
    c_i64 = ctypes.c_int64
    c_d = ctypes.c_double
    p_i = ctypes.POINTER(c_i)
    p_i8 = ctypes.POINTER(ctypes.c_int8)
    p_i64 = ctypes.POINTER(c_i64)
    p_d = ctypes.POINTER(c_d)

    # Pillar 1: automorphic_spectral.c
    lib.gln_k_scaled_vec.argtypes = [c_d, p_d, p_d, c_i, c_i]
    lib.gln_k_scaled_vec.restype = None

    lib.gln_hejhal_gamma0_matrix.argtypes = [c_d, c_i, c_i, c_i, c_i, c_i, c_d, p_d, c_i]
    lib.gln_hejhal_gamma0_matrix.restype = None

    lib.gln_hejhal_gamma2_dirichlet_matrix.argtypes = [c_d, c_i, c_i, c_i, c_d, p_d, c_i]
    lib.gln_hejhal_gamma2_dirichlet_matrix.restype = None

    lib.gln_scan_2d_maass_grid.argtypes = [c_i, p_d, c_i, c_i, c_i, c_d, c_d, p_d, p_d, c_i]
    lib.gln_scan_2d_maass_grid.restype = None

    lib.gln_phase2_eval_horocycle_2d.argtypes = [c_d, c_i, c_i, c_i, c_i, p_d, c_i, c_d, p_d, c_i]
    lib.gln_phase2_eval_horocycle_2d.restype = None

    lib.gln_hejhal_bianchi_matrix.argtypes = [c_i, c_i, c_d, c_d, c_i, p_i, p_i, c_i, p_d, c_i]
    lib.gln_hejhal_bianchi_matrix.restype = None

    lib.gln_phase2_eval_horosphere_3d.argtypes = [c_i, c_i, c_d, c_d, c_i, p_i, p_i, p_d, c_i, p_d, c_i]
    lib.gln_phase2_eval_horosphere_3d.restype = None

    lib.gln_scan_3d_bianchi_grid.argtypes = [c_i, c_i, c_i, p_d, c_d, c_d, c_i, p_i, p_i, c_i, p_d, p_d, c_i]
    lib.gln_scan_3d_bianchi_grid.restype = None

    lib.gln_maass_eval_grid.argtypes = [c_d, c_i, c_i, p_d, c_i, c_i, p_d, p_d, p_d, c_i]
    lib.gln_maass_eval_grid.restype = None

    # Pillar 2: motivic_frobenius.c
    lib.gln_bcm_trace_all_for_prime.argtypes = [c_i, c_i, p_i, c_i, p_i, c_i, p_i64, p_d, p_d]
    lib.gln_bcm_trace_all_for_prime.restype = c_i

    lib.gln_bcm_trace_batch.argtypes = [
        c_i, p_i, c_i, p_i, c_i, p_i,
        c_i, p_i64, p_i64, p_i64, p_i64,
        c_i, p_i64, p_d, p_d, c_i,
    ]
    lib.gln_bcm_trace_batch.restype = None

    lib.gln_cy3_2sf_euler_batch.argtypes = [
        c_i, p_i, c_i, p_i64, p_i64,
        c_i, c_i, p_i64, p_i64, p_d, c_i,
    ]
    lib.gln_cy3_2sf_euler_batch.restype = None

    lib.gln_cy3_1sf_euler_batch.argtypes = [
        c_i, p_i, c_i, p_i64, p_i64, p_i64, p_i64,
        c_i, p_i64, p_i64, c_i,
    ]
    lib.gln_cy3_1sf_euler_batch.restype = None

    # Pillar 3: lfunction_core.c
    lib.gln_lfunc_W_norm_vec.argtypes = [c_d, c_d, c_i, p_d, p_d, c_i, p_d, p_d, p_d, c_i]
    lib.gln_lfunc_W_norm_vec.restype = None

    lib.gln_lfunc_log_gamma_R.argtypes = [c_d, c_d, c_i, p_d, p_d, p_d, p_d]
    lib.gln_lfunc_log_gamma_R.restype = None

    lib.gln_lfunc_eval_single.argtypes = [
        c_d, c_d, c_i, p_d, p_d, c_d, c_d,
        c_d, c_d, c_d, c_i, p_d, p_d,
        p_d, p_d, c_i,
    ]
    lib.gln_lfunc_eval_single.restype = None

    lib.gln_lfunc_eval_batch.argtypes = [
        c_i, p_d, p_d, c_i, p_d, p_d, c_d, c_d,
        c_d, c_d, c_d, c_i, p_d, p_d,
        p_d, p_d, c_i,
    ]
    lib.gln_lfunc_eval_batch.restype = None

    lib.gln_build_dirichlet_from_euler.argtypes = [c_i, c_i, p_i, c_i, p_d, p_d]
    lib.gln_build_dirichlet_from_euler.restype = None

    lib.gln_build_watson_deg6_coeffs.argtypes = [c_i, c_i, p_i, p_d, p_d, p_d]
    lib.gln_build_watson_deg6_coeffs.restype = None

    lib.gln_build_garrett_deg8_coeffs.argtypes = [c_i, c_i, p_i, p_d, p_d, p_d, p_d]
    lib.gln_build_garrett_deg8_coeffs.restype = None

    # Pillar 4: pcurvature.c
    lib.gln_pcurvature_batch.argtypes = [
        c_i, c_i, p_i64, c_i, c_i, p_i64,
        c_i, p_i, p_i, p_i, p_i, p_i, p_i, p_i, p_i, p_i,
        p_i, p_i8, c_i,
    ]
    lib.gln_pcurvature_batch.restype = None

    lib.gln_pcurvature_single_matrix.argtypes = [c_i, c_i, p_i64, c_i, c_i, p_i64, p_i]
    lib.gln_pcurvature_single_matrix.restype = c_i


LIB, LIB_PATH = _load_lib()


def primes_up_to(n: int) -> np.ndarray:
    """Fast vectorized Sieve of Eratosthenes returning int32 array of primes <= n."""
    if n < 2:
        return np.empty(0, dtype=np.int32)
    sieve = np.ones(n + 1, dtype=np.bool_)
    sieve[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p : n + 1 : p] = False
    return np.flatnonzero(sieve).astype(np.int32)


def as_c_double(arr) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_double)]:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def as_c_int32(arr) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_int)]:
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def as_c_int64(arr) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_int64)]:
    a = np.ascontiguousarray(arr, dtype=np.int64)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
