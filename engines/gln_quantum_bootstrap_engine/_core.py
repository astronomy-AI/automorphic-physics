"""
_core.py — Low-level ctypes loader, lossless DD/QD conversion utilities,
and strict input validation for gln_quantum_bootstrap_engine v1.0.1.

Author: Cameron Buccellato (2026)
"""
from __future__ import annotations

import ctypes
import math
import os
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Sequence

import mpmath as mp
import numpy as np

PKG_DIR = Path(__file__).resolve().parent
PROD_LIB_PATH = PKG_DIR / "libgln_quantum_bootstrap_core.dylib"
UBSAN_LIB_PATH = PKG_DIR / "libgln_quantum_bootstrap_core_ubsan.dylib"

_C_INT = ctypes.c_int
_C_DBL = ctypes.c_double
_C_U64 = ctypes.c_uint64
_P_INT = ctypes.POINTER(ctypes.c_int)
_P_DBL = ctypes.POINTER(ctypes.c_double)
_P_U64 = ctypes.POINTER(ctypes.c_uint64)


def _load_core_lib():
    use_ubsan = os.environ.get("GLN_QB_USE_UBSAN", "0") == "1"
    path = UBSAN_LIB_PATH if use_ubsan else PROD_LIB_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Compiled core library missing at {path}. Run `make build` first."
        )
    lib = ctypes.CDLL(str(path))

    # --- Pillar 1: Nekrasov, SU(N) grid, DGW, Hejhal DD ---
    lib.qb_nekrasov_compute_un_dd.argtypes = [
        _C_INT, _C_INT, _C_INT, _C_INT,
        _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _C_INT,
    ]
    lib.qb_nekrasov_compute_un_dd.restype = _C_INT

    lib.qb_eval_sun_grid_dd.argtypes = [
        _C_INT, _C_INT, _C_INT,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_eval_sun_grid_dd.restype = _C_INT

    lib.qb_dgw_B_sun_batch_dd.argtypes = [
        _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL,
    ]
    lib.qb_dgw_B_sun_batch_dd.restype = _C_INT

    lib.qb_dgw_lattice_dd.argtypes = [
        _C_INT, _C_INT, _C_INT,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_dgw_lattice_dd.restype = _C_INT

    lib.qb_hejhal_solve_dd.argtypes = [
        _C_DBL, _C_DBL, _C_INT, _C_INT, _C_INT, _C_DBL,
        _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_hejhal_solve_dd.restype = _C_INT

    lib.qb_hejhal_polish_dd.argtypes = [
        _C_DBL, _C_INT, _C_INT, _C_INT, _C_DBL, _C_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_hejhal_polish_dd.restype = _C_INT

    lib.qb_eval_maass_grid_dd.argtypes = [
        _C_INT, _C_INT, _C_INT, _C_DBL, _C_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_eval_maass_grid_dd.restype = _C_INT

    lib.qb_dd_k_ir_scaled_batch.argtypes = [
        _C_DBL, _C_DBL, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_dd_k_ir_scaled_batch.restype = _C_INT

    lib.qb_barnes_1loop_sun_dd.argtypes = [
        _C_INT, _C_INT, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_barnes_1loop_sun_dd.restype = _C_INT

    # --- Pillar 2: Giant Graviton CRT, D3-Brane, Mehta DD, Dumitriu-Edelman RMT ---
    lib.qb_free_fermion_giant_crt.argtypes = [
        _C_INT, _P_U64, _C_INT, _P_INT, _C_INT, _P_INT, _C_INT, _P_U64, _C_INT,
    ]
    lib.qb_free_fermion_giant_crt.restype = _C_INT

    lib.qb_d3_brane_laplace_dd.argtypes = [
        _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL,
    ]
    lib.qb_d3_brane_laplace_dd.restype = _C_INT

    lib.qb_mehta_sigma2_batch_dd.argtypes = [
        _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL,
    ]
    lib.qb_mehta_sigma2_batch_dd.restype = _C_INT

    lib.qb_mehta_cov_vector_dd.argtypes = [
        _C_INT, _C_DBL, _C_INT, _P_DBL, _P_DBL,
    ]
    lib.qb_mehta_cov_vector_dd.restype = _C_INT

    lib.qb_dumitriu_edelman_rmt_mc.argtypes = [
        _C_DBL, _C_INT, _C_INT, _C_DBL, _C_U64,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_dumitriu_edelman_rmt_mc.restype = _C_INT

    # --- Pillar 3: Exact 212-bit QD L-Functions, Dirichlet Builder, AGM Periods ---
    lib.qb_lfunc_lavrik_deg2_qd_batch.argtypes = [
        _C_INT, _C_INT, _C_INT, _C_INT, _C_INT,
        _P_DBL, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL,
        _C_INT, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_lfunc_lavrik_deg2_qd_batch.restype = _C_INT

    lib.qb_lfunc_dokchitser_qd_batch.argtypes = [
        _C_INT, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _C_INT, _C_INT, _C_INT,
        _P_DBL, _P_DBL,
        _C_INT, _P_DBL, _P_DBL,
        _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_lfunc_dokchitser_qd_batch.restype = _C_INT

    lib.qb_build_dirichlet_deg2_qd.argtypes = [
        _C_INT, _C_INT, _C_INT, _C_INT, _P_INT, _P_DBL, _P_DBL,
    ]
    lib.qb_build_dirichlet_deg2_qd.restype = _C_INT

    lib.qb_build_dirichlet_sym2_qd.argtypes = [
        _C_INT, _C_INT, _C_INT, _C_INT, _P_INT, _P_DBL, _P_DBL,
    ]
    lib.qb_build_dirichlet_sym2_qd.restype = _C_INT

    lib.qb_elliptic_periods_agm_qd.argtypes = [
        _P_DBL, _P_DBL, _P_DBL, _P_DBL, _P_INT,
    ]
    lib.qb_elliptic_periods_agm_qd.restype = _C_INT

    # --- Pillar 4: CFT L-Functions, QD Zeta/Eisenstein, 2D RS, Quadtree Zeros ---
    lib.qb_zeta_qd_batch.argtypes = [
        _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_zeta_qd_batch.restype = _C_INT

    lib.qb_hurwitz_zeta_qd_batch.argtypes = [
        _P_DBL, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_hurwitz_zeta_qd_batch.restype = _C_INT

    lib.qb_eisenstein_sl2z_qd_batch.argtypes = [
        _P_DBL, _P_DBL, _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_eisenstein_sl2z_qd_batch.restype = _C_INT

    lib.qb_cft_rs_unfold_2d_batch.argtypes = [
        _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL,
        _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _C_INT,
    ]
    lib.qb_cft_rs_unfold_2d_batch.restype = _C_INT

    lib.qb_eval_zcirc_grid.argtypes = [
        _C_INT, _C_INT, _C_DBL, _C_DBL, _P_DBL, _P_DBL, _P_DBL, _P_DBL,
    ]
    lib.qb_eval_zcirc_grid.restype = _C_INT

    lib.qb_quadtree_dirichlet_poly_zeros.argtypes = [
        _C_INT, _C_DBL, _C_DBL, _P_DBL, _P_DBL,
        _C_DBL, _C_DBL, _C_DBL, _C_DBL, _C_INT,
        _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_INT, _P_INT, _C_INT,
    ]
    lib.qb_quadtree_dirichlet_poly_zeros.restype = _C_INT

    lib.qb_quadtree_narain_cm_zeros.argtypes = [
        _C_DBL, _C_DBL, _C_DBL, _C_DBL, _C_INT,
        _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_INT, _P_INT, _C_INT,
    ]
    lib.qb_quadtree_narain_cm_zeros.restype = _C_INT

    lib.qb_quadtree_narain_general_zeros.argtypes = [
        _C_INT, _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_DBL, _P_DBL,
        _C_DBL, _C_DBL, _C_DBL, _C_DBL, _C_INT,
        _C_INT, _P_DBL, _P_DBL, _P_DBL, _P_INT, _P_INT, _C_INT,
    ]
    lib.qb_quadtree_narain_general_zeros.restype = _C_INT

    return lib, use_ubsan, str(path)


LIB, IS_UBSAN, LOADED_LIB_PATH = _load_core_lib()


def ptr_f64(arr: np.ndarray):
    return arr.ctypes.data_as(_P_DBL)


def ptr_i32(arr: np.ndarray):
    return arr.ctypes.data_as(_P_INT)


def ptr_u64(arr: np.ndarray):
    return arr.ctypes.data_as(_P_U64)


def validate_threads(n_threads: int) -> int:
    if not isinstance(n_threads, (int, np.integer)) or isinstance(n_threads, bool):
        raise ValueError(f"n_threads must be an integer, got {n_threads!r}")
    nt = int(n_threads)
    if nt < 1 or nt > 32:
        raise ValueError(f"n_threads must be in [1, 32], got {nt}")
    return nt


def check_rc(rc: int, fn_name: str) -> None:
    if rc != 0:
        raise ValueError(f"C11 kernel {fn_name} failed with error code {rc}")


def to_mpf_exact(val) -> mp.mpf:
    """Lossless conversion of int, Fraction, float, str, or mpmath.mpf into mp.mpf at active dps."""
    if isinstance(val, mp.mpf):
        return val
    if isinstance(val, (int, np.integer)):
        return mp.mpf(int(val))
    if isinstance(val, Fraction):
        return mp.mpf(val.numerator) / mp.mpf(val.denominator)
    if isinstance(val, str):
        return mp.mpf(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float value: {val}")
        return mp.mpf(f)
    raise ValueError(f"Unsupported scalar type for exact conversion: {type(val)}")


def mp_to_dd(val) -> tuple[float, float]:
    with mp.workdps(45):
        v = to_mpf_exact(val)
        hi = float(v)
        if not math.isfinite(hi):
            raise ValueError(f"Value overflows float64 DD range: {v}")
        lo = float(v - mp.mpf(hi))
        return hi, lo


def arr_to_dd(vals: Sequence) -> tuple[np.ndarray, np.ndarray]:
    n = len(vals)
    hi = np.empty(n, dtype=np.float64)
    lo = np.empty(n, dtype=np.float64)
    with mp.workdps(45):
        for i, x in enumerate(vals):
            v = to_mpf_exact(x)
            h = float(v)
            if not math.isfinite(h):
                raise ValueError(f"Non-finite DD input at index {i}: {x}")
            hi[i] = h
            lo[i] = float(v - mp.mpf(h))
    return hi, lo


def dd_to_mp(hi: np.ndarray, lo: np.ndarray, dps: int = 40) -> list[mp.mpf]:
    with mp.workdps(dps):
        return [mp.mpf(float(h)) + mp.mpf(float(l)) for h, l in zip(hi, lo)]


def mp_to_qd4(val) -> np.ndarray:
    """Losslessly pack arbitrary-precision real scalar into 4 IEEE-754 double limbs (212 bits)."""
    out = np.zeros(4, dtype=np.float64)
    with mp.workdps(75):
        rem = to_mpf_exact(val)
        for k in range(4):
            h = float(rem)
            if not math.isfinite(h):
                raise ValueError(f"Value overflows IEEE-754 QD range: {val}")
            out[k] = h
            rem = rem - mp.mpf(h)
    return out


def arr_to_qd(vals: Sequence) -> np.ndarray:
    """Pack sequence of real exact scalars into contiguous (N, 4) float64 QD limb array."""
    n = len(vals)
    out = np.zeros((n, 4), dtype=np.float64)
    with mp.workdps(75):
        for i, x in enumerate(vals):
            rem = to_mpf_exact(x)
            for k in range(4):
                h = float(rem)
                if not math.isfinite(h):
                    raise ValueError(f"Value overflows QD range at index {i}: {x}")
                out[i, k] = h
                rem = rem - mp.mpf(h)
    return np.ascontiguousarray(out, dtype=np.float64)


def arr_complex_to_qd(vals: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Pack sequence of complex/real scalars into two (N, 4) float64 QD limb arrays (re, im)."""
    n = len(vals)
    re_out = np.zeros((n, 4), dtype=np.float64)
    im_out = np.zeros((n, 4), dtype=np.float64)
    with mp.workdps(75):
        for i, x in enumerate(vals):
            if isinstance(x, mp.mpc):
                rv, iv = x.real, x.imag
            elif isinstance(x, (complex, np.complexfloating)):
                if not (math.isfinite(x.real) and math.isfinite(x.imag)):
                    raise ValueError(f"Non-finite complex input at index {i}: {x}")
                rv, iv = mp.mpf(float(x.real)), mp.mpf(float(x.imag))
            else:
                rv, iv = to_mpf_exact(x), mp.mpf(0)
            for k in range(4):
                hr = float(rv)
                hi = float(iv)
                if not (math.isfinite(hr) and math.isfinite(hi)):
                    raise ValueError(f"Complex value overflows QD range at index {i}: {x}")
                re_out[i, k] = hr
                im_out[i, k] = hi
                rv = rv - mp.mpf(hr)
                iv = iv - mp.mpf(hi)
    return np.ascontiguousarray(re_out, dtype=np.float64), np.ascontiguousarray(im_out, dtype=np.float64)


def qd4_to_mp(limbs: np.ndarray, dps: int = 68) -> mp.mpf:
    with mp.workdps(dps):
        return (
            mp.mpf(float(limbs[0]))
            + mp.mpf(float(limbs[1]))
            + mp.mpf(float(limbs[2]))
            + mp.mpf(float(limbs[3]))
        )


def qd_to_mp_list(arr_re: np.ndarray, arr_im: np.ndarray | None = None, dps: int = 68) -> list:
    n = arr_re.shape[0]
    with mp.workdps(dps):
        if arr_im is None:
            return [qd4_to_mp(arr_re[i], dps=dps) for i in range(n)]
        return [
            mp.mpc(qd4_to_mp(arr_re[i], dps=dps), qd4_to_mp(arr_im[i], dps=dps))
            for i in range(n)
        ]


def leggauss_mp(n: int, dps: int = 44) -> tuple[list[mp.mpf], list[mp.mpf]]:
    """Exact arbitrary-precision Gauss-Legendre nodes & weights on [-1, 1]."""
    if n < 1:
        raise ValueError(f"Gauss-Legendre order n must be >= 1, got {n}")
    with mp.workdps(dps):
        x0, _ = np.polynomial.legendre.leggauss(n)
        xs, ws = [], []
        for xv in x0:
            x = mp.mpf(float(xv))
            for _ in range(5):
                p0 = mp.mpf(1)
                p1 = x
                for k in range(2, n + 1):
                    p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                dp = n * (x * p1 - p0) / (x * x - 1)
                x -= p1 / dp
            p0 = mp.mpf(1)
            p1 = x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            xs.append(x)
            ws.append(2 / ((1 - x * x) * dp * dp))
        return xs, ws
