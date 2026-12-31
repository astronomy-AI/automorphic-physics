"""
Core ctypes loader, quad-double <-> mpmath exact converters, prime sieve, & provenance
for gln_frontier_engine v1.0.2.
"""
from __future__ import annotations
import ctypes
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import numpy as np
import mpmath as mp

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

INT64_MIN = -(1 << 63)
_PKG_DIR = Path(__file__).resolve().parent
_LIB_CACHE: ctypes.CDLL | None = None
_LIB_PATH_LOADED: Path | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE, _LIB_PATH_LOADED
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    use_ubsan = os.environ.get("GLN_FR_USE_UBSAN", "0") == "1"
    lib_path = _PKG_DIR / ("libgln_frontier_core_ubsan.dylib" if use_ubsan else "libgln_frontier_core.dylib")
    if not lib_path.exists():
        raise FileNotFoundError(f"Compiled shared library not found: {lib_path}")
    lib = ctypes.CDLL(str(lib_path))
    _bind_signatures(lib)
    _LIB_CACHE = lib
    _LIB_PATH_LOADED = lib_path
    return lib


def dylib_provenance() -> dict:
    _get_lib()
    assert _LIB_PATH_LOADED is not None
    h = hashlib.sha256()
    with open(_LIB_PATH_LOADED, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return {
        "version": "1.0.2",
        "dylib_path": str(_LIB_PATH_LOADED),
        "bytes": _LIB_PATH_LOADED.stat().st_size,
        "sha256": h.hexdigest(),
        "ubsan_active": os.environ.get("GLN_FR_USE_UBSAN", "0") == "1",
    }


def primes_up_to(n: int) -> list[int]:
    if n < 2:
        return []
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, int(n ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p : n + 1 : p] = b"\x00" * ((n - p * p) // p + 1)
    return [i for i, v in enumerate(sieve) if v]


def mpf_to_qd4(val) -> np.ndarray:
    """Losslessly split an mpmath.mpf / float / int / Fraction into 4 non-overlapping IEEE-754 doubles (212 bits)."""
    with mp.workdps(85):
        if isinstance(val, Fraction):
            x = mp.mpf(val.numerator) / mp.mpf(val.denominator)
        else:
            x = mp.mpf(val)
        out = np.zeros(4, dtype=np.float64)
        for i in range(4):
            d = float(x)
            out[i] = d
            x = x - mp.mpf(d)
    return out


def qd4_to_mpf(arr: np.ndarray) -> mp.mpf:
    """Reconstruct exact 212-bit quad-double as mpmath.mpf (preserves all ~64 decimal digits)."""
    with mp.workdps(85):
        return mp.mpf(float(arr[0])) + mp.mpf(float(arr[1])) + mp.mpf(float(arr[2])) + mp.mpf(float(arr[3]))


def mpc_to_cqd8(val) -> np.ndarray:
    """Split a complex value (mpmath.mpc / complex / float / Fraction) into 8 IEEE-754 doubles (re[4], im[4])."""
    with mp.workdps(85):
        if isinstance(val, Fraction):
            z = mp.mpc(mp.mpf(val.numerator) / mp.mpf(val.denominator), 0)
        else:
            z = mp.mpc(val)
        out = np.empty(8, dtype=np.float64)
        out[0:4] = mpf_to_qd4(mp.re(z))
        out[4:8] = mpf_to_qd4(mp.im(z))
    return out


def cqd8_to_mpc(arr: np.ndarray) -> mp.mpc:
    with mp.workdps(80):
        return mp.mpc(qd4_to_mpf(arr[0:4]), qd4_to_mpf(arr[4:8]))


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_i = ctypes.c_int
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_u64 = ctypes.c_uint64
    c_d = ctypes.c_double
    p_i = ctypes.POINTER(c_i)
    p_i32 = ctypes.POINTER(c_i32)
    p_i64 = ctypes.POINTER(c_i64)
    p_u64 = ctypes.POINTER(c_u64)
    p_d = ctypes.POINTER(c_d)

    # Pillar 1: cy3_frobenius
    lib.fr_cy3_frobenius_targets.argtypes = [
        c_i, p_i64, c_i, p_i64, c_i64, c_i64,
        c_i, p_i64, c_i, p_i64, p_i64,
        c_i, c_i, c_i, c_i,
        p_i64, p_i64, p_i32, p_i64, p_i64, p_i32, p_i32, c_i,
    ]
    lib.fr_cy3_frobenius_targets.restype = c_i

    lib.fr_cy3_frobenius_census.argtypes = [
        c_i, p_i64, c_i, p_i64, c_i64, c_i64,
        c_i, p_i64, c_i, c_i, c_i, c_i, c_i,
        p_i32, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_i64, p_i64, p_i64, c_i,
    ]
    lib.fr_cy3_frobenius_census.restype = c_i

    lib.fr_gross_koblitz_batch.argtypes = [
        c_i, p_i, c_i, p_i, c_i, p_i64,
        c_i, p_i64, p_i64, p_i64, p_i64,
        c_i, p_i64, c_i,
    ]
    lib.fr_gross_koblitz_batch.restype = c_i

    # Pillar 2: picard_fuchs_qd
    lib.fr_qd_eval_transcendentals.argtypes = [p_d, p_d, p_d, p_d, p_d]
    lib.fr_qd_eval_transcendentals.restype = None

    lib.fr_pf_mum_frobenius_qd.argtypes = [c_i, c_i, p_d, c_i, p_d, p_d]
    lib.fr_pf_mum_frobenius_qd.restype = c_i

    lib.fr_pf_continue_batch_qd.argtypes = [
        c_i, c_i, p_i, p_d, c_i, p_d,
        c_i, c_d, c_i, c_i,
        p_d, p_d, p_i, p_d,
        p_d, p_i32, p_i32, c_i,
    ]
    lib.fr_pf_continue_batch_qd.restype = c_i

    # Pillar 3: hyperbolic_3d
    lib.fr_k_scaled_vec.argtypes = [c_d, p_d, p_d, c_i, c_i]
    lib.fr_k_scaled_vec.restype = None

    lib.fr_h3_compact_geodesics.argtypes = [
        c_i, p_d, c_d, c_d, c_d, c_d, c_i,
        p_d, p_d, p_i32, c_i, p_i32, p_d, p_i32, p_i32, c_i,
    ]
    lib.fr_h3_compact_geodesics.restype = c_i

    lib.fr_h3_wilson_spool_eval.argtypes = [
        c_i, p_d, p_d, p_i32, c_d, c_d, c_i, p_d, p_d, p_d,
    ]
    lib.fr_h3_wilson_spool_eval.restype = None

    lib.fr_h3_congruence_pullback.argtypes = [
        c_i, c_i, c_i, p_u64, p_i32, p_d, p_i32,
        c_i, p_d, p_d, p_d, p_d, p_d, p_d, p_i32, c_i,
    ]
    lib.fr_h3_congruence_pullback.restype = c_i

    lib.fr_h3_scan_stacked_svd.argtypes = [
        c_i, p_d, c_d, c_i, p_d, p_d, p_d,
        c_d, c_i, p_d, p_d, p_d, c_i, p_d, p_d, p_d, c_i,
    ]
    lib.fr_h3_scan_stacked_svd.restype = None

    lib.fr_h3_assemble_matrix.argtypes = [c_d, c_d, c_i, c_i, p_d, p_d, p_d, p_d, p_d]
    lib.fr_h3_assemble_matrix.restype = None

    # Pillar 4: resurgent_lfunc_qd
    lib.fr_qd_lfunc_eval_batch.argtypes = [
        c_i, p_d, p_d, p_d, p_d, c_i, p_d, p_d,
        c_d, c_d, c_i, p_d, p_d, p_d, c_i,
    ]
    lib.fr_qd_lfunc_eval_batch.restype = c_i

    lib.fr_qd_zeta_batch.argtypes = [c_i, p_d, p_d, p_d, c_i]
    lib.fr_qd_zeta_batch.restype = None

    lib.fr_qd_polish_riemann_zeros.argtypes = [c_i, p_d, p_d, p_d, c_i]
    lib.fr_qd_polish_riemann_zeros.restype = None

    lib.fr_qd_eisenstein_sl2z_batch.argtypes = [p_d, p_d, c_i, p_d, p_d, c_i]
    lib.fr_qd_eisenstein_sl2z_batch.restype = None

    lib.fr_qd_stanford_yan_direct.argtypes = [p_d, p_d, p_d, p_d]
    lib.fr_qd_stanford_yan_direct.restype = None

    lib.fr_qd_typeiib_Pnz_direct.argtypes = [p_d, p_d, p_d, c_i, p_d]
    lib.fr_qd_typeiib_Pnz_direct.restype = None
