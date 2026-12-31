"""
_core.py — Low-level ctypes loader, struct definitions, and exact CRT helpers
for gln_higher_rank_engine v1.0.2.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
from typing import Sequence

import numpy as np

__version__ = "1.0.2"

PKG_DIR = Path(__file__).resolve().parent
PROD_DYLIB = PKG_DIR / "libgln_higher_rank_core.dylib"
UBSAN_DYLIB = PKG_DIR / "libgln_higher_rank_core_ubsan.dylib"

DEFAULT_THREADS = 12

# 8 verified 62-bit NTT primes P = c * 2^50 + 1 < 2^62 (~18.37 dec digits each; >10^147 total)
NTT_PRIMES: tuple[int, ...] = (
    2308094809027379201,
    2375648803437936641,
    2384656002692677633,
    2391411402133733377,
    2394789101854261249,
    2406048100922687489,
    2411677600456900609,
    2422936599525326849,
)
NTT_ROOTS: tuple[int, ...] = (3, 3, 5, 5, 19, 3, 29, 3)


class HRKatzGlobalReport(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.c_int64),
        ("bad_prime", ctypes.c_int32),
        ("is_zero", ctypes.c_int32),
        ("tr_zero", ctypes.c_int32),
        ("det_zero", ctypes.c_int32),
        ("nilp_index", ctypes.c_int32),
        ("prim_deg", ctypes.c_int32),
        ("ker_deg", ctypes.c_int32),
        ("qp_div_det", ctypes.c_int32),
        ("det_quo_deg", ctypes.c_int32),
        ("det_quo_c0", ctypes.c_int64),
        ("disc_is_zero", ctypes.c_int32),
        ("disc_sqf_deg", ctypes.c_int32),
        ("disc_is_sq", ctypes.c_int32),
        ("eig_deg_1", ctypes.c_int32),
        ("eig_deg_2", ctypes.c_int32),
    ]


_C_LIB = None


def get_lib() -> ctypes.CDLL:
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB

    use_ubsan = os.environ.get("GLN_HR_USE_UBSAN", "0") == "1"
    dylib = UBSAN_DYLIB if use_ubsan else PROD_DYLIB
    if not dylib.exists():
        raise FileNotFoundError(f"Missing compiled C11 library: {dylib}. Run `make build` from the repository root.")
    lib = ctypes.CDLL(str(dylib))

    u64p = ctypes.POINTER(ctypes.c_uint64)
    i64p = ctypes.POINTER(ctypes.c_int64)
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)

    # Pillar 1: siegel_sp4.c
    lib.hr_poly_mul_ntt_crt.argtypes = [
        ctypes.c_int, u64p, u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u64p, u64p, u64p, ctypes.c_int,
    ]
    lib.hr_poly_mul_ntt_crt.restype = ctypes.c_int

    lib.hr_siegel_mul_ntt_crt.argtypes = [
        ctypes.c_int, u64p, u64p, ctypes.c_int, u64p, u64p, u64p, ctypes.c_int, ctypes.c_int,
    ]
    lib.hr_siegel_mul_ntt_crt.restype = ctypes.c_int

    lib.hr_siegel_build_maass_grid_crt.argtypes = [
        ctypes.c_int, u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u64p, u64p, u64p, ctypes.c_int,
    ]
    lib.hr_siegel_build_maass_grid_crt.restype = ctypes.c_int

    lib.hr_siegel_target_conv_crt.argtypes = [
        ctypes.c_int, u64p, ctypes.c_int, u64p, u64p, i32p, ctypes.c_int, u64p, ctypes.c_int,
    ]
    lib.hr_siegel_target_conv_crt.restype = ctypes.c_int

    lib.hr_siegel_hecke_tp_crt.argtypes = [
        ctypes.c_int, u64p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        u64p, i32p, ctypes.c_int, u64p,
    ]
    lib.hr_siegel_hecke_tp_crt.restype = ctypes.c_int

    # Pillar 2: motivic_varieties.c
    lib.hr_elliptic_surface_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, i64p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int64, ctypes.c_int64, i64p, ctypes.c_int, ctypes.c_int,
        i64p, i64p, i64p, i64p, i64p, i64p, ctypes.c_int,
    ]
    lib.hr_elliptic_surface_batch.restype = ctypes.c_int

    lib.hr_elliptic_ap_fp.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.hr_elliptic_ap_fp.restype = ctypes.c_int64

    lib.hr_raw_quartic_surface_fp.argtypes = [i64p, ctypes.c_int, ctypes.c_int64, ctypes.c_int]
    lib.hr_raw_quartic_surface_fp.restype = ctypes.c_int64

    lib.hr_hyperelliptic_euler_batch.argtypes = [
        ctypes.c_int, i64p, i64p, ctypes.c_int, ctypes.c_int,
        i64p, i64p, i64p, ctypes.c_int,
    ]
    lib.hr_hyperelliptic_euler_batch.restype = ctypes.c_int

    lib.hr_multicover_z2k_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, i32p, i64p, ctypes.c_int,
        i64p, i64p, ctypes.c_int,
    ]
    lib.hr_multicover_z2k_batch.restype = ctypes.c_int

    lib.hr_sato_tate_haar_samples.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, f64p, f64p, ctypes.c_int,
    ]
    lib.hr_sato_tate_haar_samples.restype = ctypes.c_int

    # Pillar 3: katz_pcurvature.c
    lib.hr_katz_pointwise_companion_batch.argtypes = [
        ctypes.c_int, i64p, ctypes.c_int, i64p, i32p, ctypes.c_int,
        ctypes.c_int64, i64p, ctypes.c_int,
        i64p, i32p, i32p, i32p, i32p, i32p, ctypes.c_int,
    ]
    lib.hr_katz_pointwise_companion_batch.restype = ctypes.c_int

    lib.hr_katz_pointwise_matrix_batch.argtypes = [
        ctypes.c_int, i64p, ctypes.c_int, i64p, i32p, ctypes.c_int,
        ctypes.c_int64, i64p, ctypes.c_int,
        i64p, i32p, i32p, i32p, i32p, ctypes.c_int,
    ]
    lib.hr_katz_pointwise_matrix_batch.restype = ctypes.c_int

    lib.hr_katz_global_poly_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, ctypes.c_int, i64p, i32p, ctypes.c_int,
        i64p, ctypes.c_int, ctypes.POINTER(HRKatzGlobalReport), ctypes.c_int,
    ]
    lib.hr_katz_global_poly_batch.restype = ctypes.c_int

    lib.hr_katz_global_poly_single.argtypes = [
        ctypes.c_int, ctypes.c_int, i64p, ctypes.c_int, i64p, i32p, ctypes.c_int,
        ctypes.c_int64, ctypes.POINTER(HRKatzGlobalReport), i64p, i32p, ctypes.c_int,
    ]
    lib.hr_katz_global_poly_single.restype = ctypes.c_int

    lib.hr_katz_quad_field_batch.argtypes = [
        ctypes.c_int, ctypes.c_int64, ctypes.c_int,
        i64p, i64p, ctypes.c_int, i64p, i64p, i32p, ctypes.c_int,
        i64p, ctypes.c_int, ctypes.POINTER(HRKatzGlobalReport), i32p, ctypes.c_int,
    ]
    lib.hr_katz_quad_field_batch.restype = ctypes.c_int

    # Pillar 4: reductive_arthur.c
    lib.hr_chevalley_verify_jacobi_exhaustive.argtypes = [
        ctypes.c_int, ctypes.c_int, i32p, i32p, i32p, i32p, i64p, i64p, ctypes.c_int,
    ]
    lib.hr_chevalley_verify_jacobi_exhaustive.restype = ctypes.c_int

    lib.hr_hee_oh_max_so_roots.argtypes = [
        ctypes.c_int, ctypes.c_int, i32p, u64p, u64p, i32p, i32p, i32p,
    ]
    lib.hr_hee_oh_max_so_roots.restype = ctypes.c_int

    lib.hr_bala_carter_check_wdd_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, i32p, i32p, i32p, i32p, i32p, i32p, ctypes.c_int32,
        i32p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, i32p, i32p, i32p, ctypes.c_int,
    ]
    lib.hr_bala_carter_check_wdd_batch.restype = ctypes.c_int

    lib.hr_parabolic_weyl_orbit.argtypes = [
        ctypes.c_int, i32p, i32p, ctypes.c_int, i32p, i32p, i32p, i32p, i32p,
    ]
    lib.hr_parabolic_weyl_orbit.restype = ctypes.c_int

    _C_LIB = lib
    return _C_LIB


def dylib_provenance() -> dict:
    def _sha(p: Path) -> str | None:
        if not p.exists():
            return None
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for ch in iter(lambda: f.read(65536), b""):
                h.update(ch)
        return h.hexdigest()

    return {
        "version": __version__,
        "prod_dylib": str(PROD_DYLIB),
        "prod_sha256": _sha(PROD_DYLIB),
        "ubsan_dylib": str(UBSAN_DYLIB),
        "ubsan_sha256": _sha(UBSAN_DYLIB),
        "active_ubsan": os.environ.get("GLN_HR_USE_UBSAN", "0") == "1",
    }


def primes_up_to(n: int) -> list[int]:
    if n < 2:
        return []
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(n) + 1):
        if sieve[i]:
            sieve[i * i : n + 1 : i] = b"\x00" * ((n - i * i) // i + 1)
    return [i for i, v in enumerate(sieve) if v]


class CRTReconstructor:
    """Precomputed exact signed CRT reconstructor for a fixed list of primes."""

    def __init__(self, primes: Sequence[int]):
        self.primes = [int(p) for p in primes]
        self.M = 1
        for p in self.primes:
            self.M *= p
        self.half_M = self.M // 2
        self.weights = []
        for p in self.primes:
            Mi = self.M // p
            inv = pow(Mi % p, p - 2, p)
            self.weights.append(Mi * inv)

    def reconstruct(self, residues: Sequence[int]) -> int:
        x = 0
        for r, w in zip(residues, self.weights):
            x += int(r) * w
        x %= self.M
        if x > self.half_M:
            x -= self.M
        return x
