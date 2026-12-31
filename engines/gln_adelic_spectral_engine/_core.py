"""
gln_adelic_spectral_engine._core — C11 shared library loader, ctypes bindings,
UBSan switch (`GLN_ADELIC_USE_UBSAN=1`), and deterministic utilities.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Sequence

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
USE_UBSAN = os.environ.get("GLN_ADELIC_USE_UBSAN", "0") == "1"
DYLIB_PATH = PKG_DIR / (
    "libgln_adelic_spectral_core_ubsan.dylib"
    if USE_UBSAN
    else "libgln_adelic_spectral_core.dylib"
)

if not DYLIB_PATH.exists():
    raise FileNotFoundError(
        f"Missing gln_adelic_spectral_engine C11 shared library: {DYLIB_PATH}. "
        f"Run `make build` from the repository root first."
    )

LIB = ctypes.CDLL(str(DYLIB_PATH))

_c_int = ctypes.c_int
_c_i8p = ctypes.POINTER(ctypes.c_int8)
_c_u8p = ctypes.POINTER(ctypes.c_uint8)
_c_i32p = ctypes.POINTER(ctypes.c_int32)
_c_i64 = ctypes.c_int64
_c_i64p = ctypes.POINTER(ctypes.c_int64)
_c_u64 = ctypes.c_uint64
_c_u64p = ctypes.POINTER(ctypes.c_uint64)
_c_dbl = ctypes.c_double
_c_dblp = ctypes.POINTER(ctypes.c_double)

# --- Pillar 1: Brandt ---
LIB.adelic_brandt_matrix_weighted.argtypes = [
    _c_int, _c_int, _c_int, _c_int,
    _c_dblp, _c_dblp, _c_i32p,
    _c_dblp, _c_dblp, _c_dblp, _c_dblp, _c_dblp,
    _c_dblp, _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_brandt_matrix_weighted.restype = _c_int

LIB.adelic_brandt_diag_batch_weighted.argtypes = [
    _c_int, _c_i32p, _c_dblp, _c_dblp, _c_i32p,
    _c_int, _c_int, _c_int,
    _c_dblp, _c_dblp, _c_dblp, _c_dblp, _c_dblp,
    _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_brandt_diag_batch_weighted.restype = _c_int

LIB.adelic_enum_quaternary_norm.argtypes = [_c_i64p, _c_i64, _c_int, _c_i32p]
LIB.adelic_enum_quaternary_norm.restype = _c_int

# --- Pillar 2: Buildings & qLDPC ---
LIB.adelic_build_pgl3_cayley.argtypes = [
    _c_int, _c_u8p, _c_u8p, _c_u8p, _c_int, _c_u8p, _c_int, _c_i32p,
]
LIB.adelic_build_pgl3_cayley.restype = _c_int

LIB.adelic_extract_2d_skeleton.argtypes = [
    _c_int, _c_int, _c_i32p, _c_i32p, _c_i32p, _c_int, _c_i32p, _c_i8p,
]
LIB.adelic_extract_2d_skeleton.restype = _c_int

LIB.adelic_normal_full_spectrum.argtypes = [
    _c_int, _c_int, _c_i32p, _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_normal_full_spectrum.restype = _c_int

LIB.adelic_hodge_delta1_lanczos.argtypes = [
    _c_int, _c_int, _c_int,
    _c_i32p, _c_i32p, _c_i32p, _c_i8p,
    _c_dbl, _c_int, _c_int, _c_int, _c_u64,
    _c_dblp, _c_dblp,
]
LIB.adelic_hodge_delta1_lanczos.restype = _c_int

LIB.adelic_hodge_delta1_lanczos_v2.argtypes = [
    _c_int, _c_int, _c_int,
    _c_i32p, _c_i32p, _c_i32p, _c_i8p,
    _c_dbl, _c_int, _c_int, _c_int, _c_u64,
    _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_hodge_delta1_lanczos_v2.restype = _c_int

LIB.adelic_gf2_rank.argtypes = [_c_int, _c_int, _c_u64p]
LIB.adelic_gf2_rank.restype = _c_int

LIB.adelic_gf2_css_orthogonality_violations.argtypes = [
    _c_int, _c_int, _c_int, _c_u64p, _c_u64p,
]
LIB.adelic_gf2_css_orthogonality_violations.restype = _c_i64

LIB.adelic_qldpc_bitflip_mc.argtypes = [
    _c_int, _c_int,
    _c_i32p, _c_i32p, _c_i32p, _c_i32p,
    _c_dbl, _c_int, _c_int, _c_int, _c_u64, _c_i32p,
]
LIB.adelic_qldpc_bitflip_mc.restype = _c_int

LIB.adelic_qldpc_css_decode_mc.argtypes = [
    _c_int, _c_int,
    _c_i32p, _c_i32p, _c_i32p, _c_i32p,
    _c_int, _c_i32p, _c_u64p,
    _c_dbl, _c_int, _c_int, _c_int, _c_u64, _c_i32p,
]
LIB.adelic_qldpc_css_decode_mc.restype = _c_int

# --- Pillar 3: Kloosterman, Lorentzian RMT_2, Gabcke RS, Hurwitz ---
LIB.adelic_kloosterman_table.argtypes = [_c_i64, _c_i64, _c_int, _c_int, _c_dblp]
LIB.adelic_kloosterman_table.restype = _c_int

LIB.adelic_bessel_j_array.argtypes = [_c_dbl, _c_int, _c_dblp]
LIB.adelic_bessel_j_array.restype = _c_int

LIB.adelic_poincare_lorentzian_batch.argtypes = [
    _c_i64, _c_i64, _c_int, _c_int,
    _c_int, _c_dblp, _c_dblp, _c_int,
    _c_dblp, _c_dblp,
]
LIB.adelic_poincare_lorentzian_batch.restype = _c_int

LIB.adelic_kloosterman_asymp_C.argtypes = [_c_i64, _c_i64, _c_int, _c_int]
LIB.adelic_kloosterman_asymp_C.restype = _c_dbl

LIB.adelic_dd_compensated_exp_sum.argtypes = [
    _c_int, _c_dblp, _c_dblp, _c_dblp, _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_dd_compensated_exp_sum.restype = _c_int

LIB.adelic_rs_Z_batch.argtypes = [_c_int, _c_dblp, _c_int, _c_dblp]
LIB.adelic_rs_Z_batch.restype = _c_int

LIB.adelic_rs_scan_blocks.argtypes = [
    _c_dbl, _c_dbl, _c_dbl, _c_int, _c_int, _c_int, _c_dblp, _c_dblp,
]
LIB.adelic_rs_scan_blocks.restype = _c_int

LIB.adelic_hurwitz_zeta_batch.argtypes = [
    _c_int, _c_dblp, _c_dblp, _c_dbl, _c_int,
    _c_dblp, _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_hurwitz_zeta_batch.restype = _c_int

LIB.adelic_hurwitz_zeta_reg_batch.argtypes = [
    _c_int, _c_dblp, _c_dblp, _c_dbl, _c_int,
    _c_dblp, _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_hurwitz_zeta_reg_batch.restype = _c_int

# --- Pillar 4: Galois Frobenius & Complex Dirichlet ---
LIB.adelic_galois_frobenius_batch.argtypes = [
    _c_int, _c_i64p, _c_int, _c_i64p, _c_i64p, _c_int, _c_int,
    _c_i8p, _c_u8p, _c_u8p, _c_i8p,
]
LIB.adelic_galois_frobenius_batch.restype = _c_int

LIB.adelic_build_complex_dirichlet.argtypes = [
    _c_int, _c_int, _c_i32p, _c_int, _c_dblp, _c_dblp, _c_dblp, _c_dblp,
]
LIB.adelic_build_complex_dirichlet.restype = _c_int


def resolve_threads(n_threads: int | None = None) -> int:
    if n_threads is None:
        return min(12, os.cpu_count() or 12)
    nt = int(n_threads)
    if nt < 1:
        return 1
    return min(28, nt)


def dylib_provenance() -> dict[str, str | bool]:
    data = DYLIB_PATH.read_bytes()
    return {
        "path": str(DYLIB_PATH),
        "use_ubsan": USE_UBSAN,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": str(len(data)),
    }


def primes_up_to(limit: int) -> np.ndarray:
    """Fast sieve returning sorted int64 array of primes <= limit."""
    n = int(limit)
    if n < 2:
        return np.empty(0, dtype=np.int64)
    sieve = np.ones(n + 1, dtype=bool)
    sieve[:2] = False
    r = int(n ** 0.5)
    for i in range(2, r + 1):
        if sieve[i]:
            sieve[i * i : n + 1 : i] = False
    return np.flatnonzero(sieve).astype(np.int64)


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test exact for all 64-bit integers."""
    x = int(n)
    if x < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if x == p:
            return True
        if x % p == 0:
            return False
    d = x - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % x == 0:
            continue
        v = pow(a, d, x)
        if v == 1 or v == x - 1:
            continue
        for _ in range(s - 1):
            v = (v * v) % x
            if v == x - 1:
                break
        else:
            return False
    return True


def kronecker_symbol(a: int, n: int) -> int:
    """Exact Kronecker symbol (a / n) for arbitrary integers a, n."""
    a, n = int(a), int(n)
    if n == 0:
        return 1 if abs(a) == 1 else 0
    if (a & 1) == 0 and (n & 1) == 0:
        return 0
    sign = 1
    if n < 0:
        n = -n
        if a < 0:
            sign = -sign
    # Factor out powers of 2 from n
    twos = 0
    while (n & 1) == 0:
        n >>= 1
        twos += 1
    if twos & 1:
        am8 = a & 7
        if am8 in (3, 5):
            sign = -sign
    # Standard Jacobi symbol for odd positive n
    a %= n
    while a != 0:
        while (a & 1) == 0:
            a >>= 1
            nm8 = n & 7
            if nm8 in (3, 5):
                sign = -sign
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            sign = -sign
        a %= n
    return sign if n == 1 else 0


def as_c_f64(arr: Sequence[float] | np.ndarray) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_double)]:
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, a.ctypes.data_as(_c_dblp)


def as_c_i32(arr: Sequence[int] | np.ndarray) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_int32)]:
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(_c_i32p)


def as_c_i64(arr: Sequence[int] | np.ndarray) -> tuple[np.ndarray, ctypes.POINTER(ctypes.c_int64)]:
    a = np.ascontiguousarray(arr, dtype=np.int64)
    return a, a.ctypes.data_as(_c_i64p)
