"""
gln_spectral_arithmetic_engine v1.0.2 — kloosterman_hadamard.py (Pillar 2)
High-Speed Multi-Loop QFT Kloosterman / Hyper-Kloosterman Kl_n, Banana CY_{L-1},
& Universal Elliptic Hadamard CY3 Convolution Engine (with O(p log p) All-t NTT!).
"""
from __future__ import annotations

import ctypes
from fractions import Fraction
import numpy as np

from ._core import LIB, c_int, c_i64, i64p, u64p, dp, i128_to_pyint, resolve_threads

HADAMARD_FAMILIES = {
    "A": 0,       # Legendre (1/2,1/2) twisted by chi_{-1}(p)
    "C": 1,       # (1/4,3/4)
    "a": 2,       # Zagier (7, 2, -8)
    "b": 3,       # Apéry (11, 3, -1)
    "c": 4,       # Zagier (10, 3, 9)
    "f": 5,       # Zagier (9, 3, 27)
    "B": 6,       # (1/3, 2/3)
    "A_untw": 7,  # Untwisted Legendre
}

# Exact singular-fiber endpoint Frobenius characters (eps_0, eps_inf) at z = 0 and z = inf:
#   0  -> additive fiber (a_p = 0)
#   1  -> split multiplicative nodal fiber (a_p = +1)
#  -1  -> multiplicative fiber twisted by chi_{-1}(p) = (-4/p)
#  -3  -> multiplicative fiber twisted by chi_{-3}(p) = (-3/p)
# Covers 100% (36/36) of all elliptic Hadamard CY3 family pairs via exact endpoint characters.
HADAMARD_ENDPOINTS: dict[int, tuple[int, int]] = {
    0: (1, 0),    # A (Legendre twisted by chi_{-1}): split mult at 0, additive I_0^* at inf
    1: (1, 0),    # C (1/4, 3/4): split mult at 0, additive III^* at inf
    2: (1, 1),    # a (Zagier 7,2,-8): split mult at 0, split mult at inf
    3: (1, 1),    # b (Apéry 11,3,-1): split mult at 0, split mult at inf
    4: (1, -3),   # c (Zagier 10,3,9): split mult at 0, chi_{-3} mult at inf
    5: (1, -3),   # f (Zagier 9,3,27): split mult at 0, chi_{-3} mult at inf
    6: (1, 0),    # B (1/3, 2/3): split mult at 0, additive IV^* at inf
    7: (-1, 0),   # A_untw (Untwisted Legendre): chi_{-1} mult at 0, additive I_0^* at inf
}


def _eval_endpoint_char(code: int, p_arr: np.ndarray) -> np.ndarray:
    if code == 0:
        return np.zeros(len(p_arr), dtype=np.int64)
    if code == 1:
        return np.ones(len(p_arr), dtype=np.int64)
    if code == -1:
        return np.where((p_arr & 3) == 1, 1, -1).astype(np.int64)
    if code == -3:
        return np.where((p_arr % 3) == 1, 1, -1).astype(np.int64)
    raise ValueError(f"Unknown endpoint character code: {code}")


def _list_has_fractions(t_list) -> bool:
    if isinstance(t_list, np.ndarray):
        if np.issubdtype(t_list.dtype, np.integer):
            return False
        return any(isinstance(t, Fraction) for t in t_list.flat)
    return any(isinstance(t, Fraction) for t in t_list)


def kl_moments_fp(
    primes: list[int] | np.ndarray,
    max_n: int = 12,
    n_threads: int | None = None,
) -> tuple[dict[int, list[int | None]], np.ndarray]:
    """Exact Broadhurst-Roberts Kloosterman moments c_n(p) (n=1..max_n) via packed half-length Radix-4 DD FFT."""
    nt = resolve_threads(n_threads)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    n_p = len(p_arr)
    hi = np.empty(n_p * max_n, dtype=np.int64)
    lo = np.empty(n_p * max_n, dtype=np.uint64)
    err = np.empty(n_p, dtype=np.float64)
    LIB.sa_kl_moments_fp_batch(
        p_arr.ctypes.data_as(i64p), n_p, int(max_n),
        hi.ctypes.data_as(i64p), lo.ctypes.data_as(u64p), err.ctypes.data_as(dp), nt,
    )
    out = {}
    for i, p in enumerate(p_arr):
        base = i * max_n
        out[int(p)] = [i128_to_pyint(hi[base + j], lo[base + j]) for j in range(max_n)]
    return out, err


def kl_moments_fp2(
    primes: list[int] | np.ndarray,
    max_n: int = 12,
    n_threads: int | None = None,
) -> tuple[dict[int, list[int | None]], np.ndarray]:
    """Exact Broadhurst-Roberts Kloosterman moments c_n(p^2) over F_{p^2} via packed half-length Radix-4 DD FFT."""
    nt = resolve_threads(n_threads)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    n_p = len(p_arr)
    hi = np.empty(n_p * max_n, dtype=np.int64)
    lo = np.empty(n_p * max_n, dtype=np.uint64)
    err = np.empty(n_p, dtype=np.float64)
    LIB.sa_kl_moments_fp2_batch(
        p_arr.ctypes.data_as(i64p), n_p, int(max_n),
        hi.ctypes.data_as(i64p), lo.ctypes.data_as(u64p), err.ctypes.data_as(dp), nt,
    )
    out = {}
    for i, p in enumerate(p_arr):
        base = i * max_n
        out[int(p)] = [i128_to_pyint(hi[base + j], lo[base + j]) for j in range(max_n)]
    return out, err


def kl_hyper_fp(
    primes: list[int] | np.ndarray,
    rank_n: int = 3,
    max_m: int = 6,
    t: int | Fraction = 1,
    n_threads: int | None = None,
) -> dict:
    """
    Exact O(p log p) Hyper-Kloosterman Kl_n(a; p) engine for arbitrary rank n >= 2 (e.g. Kl_3 SL_3, Kl_4 Sp_4, Kl_5 SL_5).
    Computes exact integer power-sum moments sum_{a in F_p^*} Kl_n(a; p)^m (m=1..max_m)
    AND exact complex value Kl_n(t; p) at fiber t (e.g. t = 1) for Katz Sato-Tate!
    """
    nt = resolve_threads(n_threads)
    fr = Fraction(t)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    n_p = len(p_arr)
    hi = np.empty(n_p * max_m, dtype=np.int64)
    lo = np.empty(n_p * max_m, dtype=np.uint64)
    s_re = np.empty(n_p, dtype=np.float64)
    s_im = np.empty(n_p, dtype=np.float64)
    err = np.empty(n_p, dtype=np.float64)
    LIB.sa_kl_hyper_fp_batch(
        p_arr.ctypes.data_as(i64p), n_p, int(rank_n), int(max_m),
        c_i64(fr.numerator), c_i64(fr.denominator),
        hi.ctypes.data_as(i64p), lo.ctypes.data_as(u64p),
        s_re.ctypes.data_as(dp), s_im.ctypes.data_as(dp), err.ctypes.data_as(dp), nt,
    )
    moments = {}
    for i, p in enumerate(p_arr):
        base = i * max_m
        moments[int(p)] = [i128_to_pyint(hi[base + j], lo[base + j]) for j in range(max_m)]
    return {
        "rank_n": int(rank_n),
        "primes": p_arr,
        "moments": moments,
        "sample_vals": s_re + 1j * s_im,
        "max_round_err": err,
    }


def banana_traces_fp(
    primes: list[int] | np.ndarray,
    L_min: int,
    L_max: int,
    t_list: list[int | Fraction],
    fp2: bool = False,
    n_threads: int | None = None,
) -> tuple[dict[int, list[dict[int, int | None]]], np.ndarray]:
    """Exact multi-loop equal-mass Feynman banana CY_{L-1} Frobenius traces a_p(B_L(t)) [or a_{p^2}] for L in [L_min, L_max]."""
    nt = resolve_threads(n_threads)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    fracs = [Fraction(t) for t in t_list]
    t_nums = np.ascontiguousarray([f.numerator for f in fracs], dtype=np.int64)
    t_dens = np.ascontiguousarray([f.denominator for f in fracs], dtype=np.int64)
    n_p = len(p_arr)
    n_L = L_max - L_min + 1
    n_t = len(fracs)
    total = n_p * n_L * n_t
    hi = np.empty(total, dtype=np.int64)
    lo = np.empty(total, dtype=np.uint64)
    err = np.empty(n_p, dtype=np.float64)
    fn = LIB.sa_banana_traces_fp2_batch if fp2 else LIB.sa_banana_traces_fp_batch
    fn(
        p_arr.ctypes.data_as(i64p), n_p, int(L_min), int(L_max),
        t_nums.ctypes.data_as(i64p), t_dens.ctypes.data_as(i64p), n_t,
        hi.ctypes.data_as(i64p), lo.ctypes.data_as(u64p), err.ctypes.data_as(dp), nt,
    )
    out = {L: [{} for _ in range(n_t)] for L in range(L_min, L_max + 1)}
    for i, p in enumerate(p_arr):
        pi = int(p)
        for li, L in enumerate(range(L_min, L_max + 1)):
            for j in range(n_t):
                pos = (i * n_L + li) * n_t + j
                out[L][j][pi] = i128_to_pyint(hi[pos], lo[pos])
    return out, err


def banana_all_t_scan(
    primes: list[int] | np.ndarray,
    L: int,
    t_list: list[int | Fraction] | np.ndarray,
    n_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parallel multi-prime O(p log p) blind kinematic attractor scanner for L-loop banana CY_{L-1}!
    Computes a_p(B_L(t)) simultaneously for ALL t in F_p^* per prime and returns (n_primes x n_t) object array.
    Supports both integer arrays AND arbitrary rational Fraction targets (e.g. t = Fraction(-1, 8))!
    """
    nt = resolve_threads(n_threads)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    has_frac = _list_has_fractions(t_list)
    n_p, n_t = len(p_arr), len(t_list)
    hi = np.empty(n_p * n_t, dtype=np.int64)
    lo = np.empty(n_p * n_t, dtype=np.uint64)
    err = np.empty(n_p, dtype=np.float64)
    if has_frac:
        fracs = [Fraction(t) for t in t_list]
        t_nums = np.ascontiguousarray([f.numerator for f in fracs], dtype=np.int64)
        t_dens = np.ascontiguousarray([f.denominator for f in fracs], dtype=np.int64)
        LIB.sa_banana_all_t_rat_scan_batch(
            p_arr.ctypes.data_as(i64p), n_p, int(L),
            t_nums.ctypes.data_as(i64p), t_dens.ctypes.data_as(i64p), n_t,
            hi.ctypes.data_as(i64p), lo.ctypes.data_as(u64p), err.ctypes.data_as(dp), nt,
        )
    else:
        t_arr = np.ascontiguousarray(t_list, dtype=np.int64)
        LIB.sa_banana_all_t_scan_batch(
            p_arr.ctypes.data_as(i64p), n_p, int(L),
            t_arr.ctypes.data_as(i64p), n_t,
            hi.ctypes.data_as(i64p), lo.ctypes.data_as(u64p), err.ctypes.data_as(dp), nt,
        )
    vals = np.empty((n_p, n_t), dtype=object)
    for i in range(n_p):
        for j in range(n_t):
            pos = i * n_t + j
            vals[i, j] = i128_to_pyint(hi[pos], lo[pos])
    return vals, err


def _fam_id(name: str | int) -> int:
    if isinstance(name, int):
        return name
    if name not in HADAMARD_FAMILIES:
        raise ValueError(f"Unknown Hadamard family '{name}'. Choices: {list(HADAMARD_FAMILIES.keys())}")
    return HADAMARD_FAMILIES[name]


def hadamard_alpha_batch(
    fam1: str | int,
    fam2: str | int,
    t_list: list[int | Fraction],
    primes: list[int] | np.ndarray,
    n_threads: int | None = None,
) -> np.ndarray:
    """
    Exact raw elliptic Hadamard convolution -sum_{z in F_p^*} a_p(E_1(z)) a_p(E_2(t/z))
    for arbitrary multi-target rational fibers t_list across primes (computes E_1, E_2 ONCE per prime!).
    Returns (n_primes x n_t) int64 array (INT64_MIN on bad/singular fibers).
    """
    nt = resolve_threads(n_threads)
    f1, f2 = _fam_id(fam1), _fam_id(fam2)
    fracs = [Fraction(t) for t in t_list]
    t_nums = np.ascontiguousarray([f.numerator for f in fracs], dtype=np.int64)
    t_dens = np.ascontiguousarray([f.denominator for f in fracs], dtype=np.int64)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    out = np.empty((len(p_arr), len(fracs)), dtype=np.int64)
    LIB.sa_hadamard_alpha_batch(
        f1, f2,
        t_nums.ctypes.data_as(i64p), t_dens.ctypes.data_as(i64p), len(fracs),
        p_arr.ctypes.data_as(i64p), len(p_arr),
        out.ctypes.data_as(i64p), nt,
    )
    return out


def hadamard_all_t_ntt_scan(
    fam1: str | int,
    fam2: str | int,
    primes: list[int] | np.ndarray,
    t_list: list[int | Fraction] | np.ndarray,
    n_threads: int | None = None,
) -> np.ndarray:
    """
    Exact 62-bit Montgomery NTT simultaneous All-t Hadamard CY3 fiber scanner!
    Computes -sum_{z in F_p^*} a_p(E_1(z)) a_p(E_2(t/z)) for ALL t in t_list in O(p log p) per prime!
    Supports both integer arrays AND arbitrary rational Fraction targets (e.g. Fraction(-1, 8))!
    """
    nt = resolve_threads(n_threads)
    f1, f2 = _fam_id(fam1), _fam_id(fam2)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    has_frac = _list_has_fractions(t_list)
    out = np.empty((len(p_arr), len(t_list)), dtype=np.int64)
    if has_frac:
        fracs = [Fraction(t) for t in t_list]
        t_nums = np.ascontiguousarray([f.numerator for f in fracs], dtype=np.int64)
        t_dens = np.ascontiguousarray([f.denominator for f in fracs], dtype=np.int64)
        LIB.sa_hadamard_all_t_rat_ntt_batch(
            f1, f2,
            p_arr.ctypes.data_as(i64p), len(p_arr),
            t_nums.ctypes.data_as(i64p), t_dens.ctypes.data_as(i64p), len(fracs),
            out.ctypes.data_as(i64p), nt,
        )
    else:
        t_arr = np.ascontiguousarray(t_list, dtype=np.int64)
        LIB.sa_hadamard_all_t_ntt_batch(
            f1, f2,
            p_arr.ctypes.data_as(i64p), len(p_arr),
            t_arr.ctypes.data_as(i64p), len(t_arr),
            out.ctypes.data_as(i64p), nt,
        )
    return out


def hadamard_beta_batch(
    fam1: str | int,
    fam2: str | int,
    t: int | Fraction,
    primes: list[int] | np.ndarray,
    n_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact raw F_p and F_{p^2} Hadamard CY3 traces (a1_raw, a2_raw) using 2x Frobenius-folded F_{p^2} BSGS!
    From (alpha_p, alpha_{p^2}) on the H^3 motive: beta_p = (alpha_p^2 - alpha_{p^2}) / (2 p)!
    """
    nt = resolve_threads(n_threads)
    f1, f2 = _fam_id(fam1), _fam_id(fam2)
    fr = Fraction(t)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    a1 = np.empty(len(p_arr), dtype=np.int64)
    a2 = np.empty(len(p_arr), dtype=np.int64)
    LIB.sa_hadamard_beta_batch(
        f1, f2, c_i64(fr.numerator), c_i64(fr.denominator),
        p_arr.ctypes.data_as(i64p), len(p_arr),
        a1.ctypes.data_as(i64p), a2.ctypes.data_as(i64p), nt,
    )
    return a1, a2


def hadamard_cy3_euler_factors(
    fam1: str | int,
    fam2: str | int,
    t: int | Fraction,
    primes: list[int] | np.ndarray,
    chi_bdy_mode: int | None = None,
    compute_beta: bool = True,
    n_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Exact Gegelia-van Straten (arXiv:2408.10183) H^3(Y_t) GSp_4 Euler factor coefficients:
      P_p(T) = 1 + alpha_p T + beta_p p T^2 + alpha_p p^3 T^3 + p^6 T^4
    where:
      alpha_p = sum_{z in F_p^*} a_p(E_1(z)) a_p(E_2(t/z)) + chi_bdy(p) * (p + 1)
      beta_p  = (alpha_p^2 + sum_{z in F_{p^2}^*} a_{p^2}(E_1(z)) a_{p^2}(E_2(t/z)) + (p^2 + 1)) / (2 p)
    Automatically sets chi_bdy_mode=1 (chi_{-3}(p)) for A*c and A*f (Q(sqrt(-3)) pencils),
    and 0 (+1) for C*b, A*a, A*b if omitted (certified bit-exact vs arXiv:2408.10183 tables).
    """
    nt = resolve_threads(n_threads)
    f1, f2 = _fam_id(fam1), _fam_id(fam2)
    p_arr = np.ascontiguousarray(primes, dtype=np.int64)
    if compute_beta:
        a1_raw, a2_raw = hadamard_beta_batch(f1, f2, t, p_arr, n_threads=nt)
    else:
        a1_raw = hadamard_alpha_batch(f1, f2, [t], p_arr, n_threads=nt)[:, 0]
        a2_raw = None

    sentinel = np.iinfo(np.int64).min
    valid = a1_raw != sentinel
    if chi_bdy_mode is None:
        # Exact universal 2-endpoint motivic boundary formula:
        #   bdy_1(p) = (eps_0(f1)*eps_inf(f2) + eps_inf(f1)*eps_0(f2)) * (p + 1)
        #   bdy_2(p) = (1[eps_0(f1)*eps_inf(f2)!=0] + 1[eps_inf(f1)*eps_0(f2)!=0]) * (p^2 + 1)
        # Exact for ALL 36/36 pairs: hypergeom x hypergeom (0 bdy), hypergeom x sporadic (1 bdy),
        # sporadic x sporadic (2 bdy), and untwisted Legendre A_untw!
        e1_0, e1_i = HADAMARD_ENDPOINTS[f1]
        e2_0, e2_i = HADAMARD_ENDPOINTS[f2]
        chi_bdy_1 = (
            _eval_endpoint_char(e1_0, p_arr) * _eval_endpoint_char(e2_i, p_arr)
            + _eval_endpoint_char(e1_i, p_arr) * _eval_endpoint_char(e2_0, p_arr)
        )
        n_bdy_2 = (1 if (e1_0 != 0 and e2_i != 0) else 0) + (1 if (e1_i != 0 and e2_0 != 0) else 0)
    else:
        # Explicit legacy override (0 -> +1 single boundary, 1 -> chi_{-3} single boundary, -1 -> zero boundary)
        if chi_bdy_mode == 1:
            chi_bdy_1 = np.where((p_arr % 3) == 1, 1, -1).astype(np.int64)
            n_bdy_2 = 1
        elif chi_bdy_mode == -1:
            chi_bdy_1 = np.zeros(len(p_arr), dtype=np.int64)
            n_bdy_2 = 0
        else:
            chi_bdy_1 = np.ones(len(p_arr), dtype=np.int64)
            n_bdy_2 = 1

    alpha = np.where(valid, -a1_raw + chi_bdy_1 * (p_arr + 1), sentinel).astype(np.int64)
    res = {"primes": p_arr, "alpha": alpha}
    if compute_beta and a2_raw is not None:
        # Exact divisibility check: beta_p = (alpha^2 - tr_frob2) / (2*p) MUST be an exact integer!
        # Returns sentinel INT64_MIN (rather than silent truncated garbage) if non-divisible (e.g. bad prime).
        beta = np.full(len(p_arr), sentinel, dtype=np.int64)
        for i in range(len(p_arr)):
            if valid[i] and a2_raw[i] != sentinel:
                p_i = int(p_arr[i])
                al_i = int(alpha[i])
                conv2 = -int(a2_raw[i])
                tr_frob2 = -(conv2 + n_bdy_2 * (p_i * p_i + 1))
                num = al_i * al_i - tr_frob2
                if num % (2 * p_i) == 0:
                    beta[i] = num // (2 * p_i)
        res["beta"] = beta
    return res
