"""
Pillar 1: Universal C11 p-Adic Frobenius Deformation & O(p) Gross-Koblitz Engine
for General (Non-Hypergeometric & Hypergeometric) 4th-Order MUM Calabi-Yau 3-Folds.
"""
from __future__ import annotations
import ctypes
import math
from fractions import Fraction
import numpy as np
import sympy as sp

from ._core import _get_lib, INT64_MIN


# All 14 one-parameter hypergeometric CY3 families (BKSZ 2203.09426 Table 1)
HYPERGEOM_14_CY3 = {
    "X_2222": {"N_conifold": 8,   "alphas": [Fraction(1,2), Fraction(1,2), Fraction(1,2), Fraction(1,2)],   "inv_mu": 2**8,       "kappa": 16, "chi": -128, "P": [2,2,2,2],   "Q": [1]*8},
    "X_43":   {"N_conifold": 9,   "alphas": [Fraction(1,4), Fraction(1,3), Fraction(2,3), Fraction(3,4)],   "inv_mu": 2**6*3**3,  "kappa": 6,  "chi": -156, "P": [4,3],       "Q": [2,1,1,1,1,1]},
    "X_42":   {"N_conifold": 16,  "alphas": [Fraction(1,4), Fraction(1,2), Fraction(1,2), Fraction(3,4)],   "inv_mu": 2**10,      "kappa": 8,  "chi": -176, "P": [4,2],       "Q": [1]*6},
    "X_5":    {"N_conifold": 25,  "alphas": [Fraction(1,5), Fraction(2,5), Fraction(3,5), Fraction(4,5)],   "inv_mu": 5**5,       "kappa": 5,  "chi": -200, "P": [5],         "Q": [1]*5},
    "X_33":   {"N_conifold": 27,  "alphas": [Fraction(1,3), Fraction(1,3), Fraction(2,3), Fraction(2,3)],   "inv_mu": 3**6,       "kappa": 9,  "chi": -144, "P": [3,3],       "Q": [1]*6},
    "X_44":   {"N_conifold": 32,  "alphas": [Fraction(1,4), Fraction(1,4), Fraction(3,4), Fraction(3,4)],   "inv_mu": 2**12,      "kappa": 4,  "chi": -144, "P": [4,4],       "Q": [2,2,1,1,1,1]},
    "X_322":  {"N_conifold": 36,  "alphas": [Fraction(1,3), Fraction(1,2), Fraction(1,2), Fraction(2,3)],   "inv_mu": 2**4*3**3,  "kappa": 12, "chi": -144, "P": [3,2,2],     "Q": [1]*7},
    "X_62":   {"N_conifold": 72,  "alphas": [Fraction(1,6), Fraction(1,2), Fraction(1,2), Fraction(5,6)],   "inv_mu": 2**8*3**3,  "kappa": 4,  "chi": -256, "P": [6,2],       "Q": [3,1,1,1,1,1]},
    "X_6":    {"N_conifold": 108, "alphas": [Fraction(1,6), Fraction(1,3), Fraction(2,3), Fraction(5,6)],   "inv_mu": 2**4*3**6,  "kappa": 3,  "chi": -204, "P": [6],         "Q": [2,1,1,1,1]},
    "X_8":    {"N_conifold": 128, "alphas": [Fraction(1,8), Fraction(3,8), Fraction(5,8), Fraction(7,8)],   "inv_mu": 2**16,      "kappa": 2,  "chi": -296, "P": [8],         "Q": [4,1,1,1,1]},
    "X_64":   {"N_conifold": 144, "alphas": [Fraction(1,6), Fraction(1,4), Fraction(3,4), Fraction(5,6)],   "inv_mu": 2**10*3**3, "kappa": 2,  "chi": -156, "P": [6,4],       "Q": [3,2,2,1,1,1]},
    "X_10":   {"N_conifold": 200, "alphas": [Fraction(1,10),Fraction(3,10),Fraction(7,10),Fraction(9,10)],  "inv_mu": 2**8*5**5,  "kappa": 1,  "chi": -288, "P": [10],        "Q": [5,2,1,1,1]},
    "X_66":   {"N_conifold": 216, "alphas": [Fraction(1,6), Fraction(1,6), Fraction(5,6), Fraction(5,6)],   "inv_mu": 2**8*3**6,  "kappa": 1,  "chi": -120, "P": [6,6],       "Q": [3,3,2,2,1,1]},
    "X_12_2": {"N_conifold": 864, "alphas": [Fraction(1,12),Fraction(5,12),Fraction(7,12),Fraction(11,12)], "inv_mu": 2**12*3**6, "kappa": 1,  "chi": -484, "P": [12,2],      "Q": [6,4,1,1,1,1]},
}


def hypergeom_operator(alphas: list[Fraction], inv_mu: int) -> tuple[list[list[int]], list[int]]:
    """Build exact integer R_theta_polys = [R_0, R_1] and delta_poly = [1, -inv_mu] for a hypergeometric CY3."""
    t = sp.Symbol("t")
    prod_expr = sp.Integer(inv_mu)
    for a in alphas:
        prod_expr = prod_expr * (t + sp.Rational(a.numerator, a.denominator))
    poly = sp.Poly(sp.expand(prod_expr), t)
    coeffs_asc = poly.all_coeffs()[::-1]
    lcm_den = 1
    for c in coeffs_asc:
        lcm_den = sp.ilcm(lcm_den, sp.fraction(sp.Rational(c))[1])
    R0 = [0, 0, 0, 0, int(lcm_den)]
    R1 = [-int(sp.Rational(c) * lcm_den) for c in coeffs_asc]
    return [R0, R1], [1, -int(inv_mu)]


def build_mcgovern_cicy5299_operator() -> dict:
    """Exact Picard-Fuchs operator of McGovern's Oct 2026 CICY-5299 diagonal slice (arXiv:2610.35798)."""
    z = sp.Symbol("z")
    R4 = sp.expand((1 - 3*z)*(2 + 3*z)**2*(1 - 27*z)*(1 - 9*z + 27*z**2))
    R3 = sp.expand(-54*z*(2 + 3*z)*(3 - 56*z + 300*z**2 - 306*z**3 - 729*z**4))
    R2 = sp.expand(-3*z*(98 - 3195*z + 22464*z**2 - 14067*z**3 - 118827*z**4 - 86751*z**5))
    R1 = sp.expand(-3*z*(44 - 2394*z + 24030*z**2 - 36585*z**3 - 128790*z**4 - 83106*z**5))
    R0 = sp.expand(-6*z*(4 - 342*z + 4482*z**2 - 9909*z**3 - 24300*z**4 - 14580*z**5))
    P_k = [sp.Poly(R, z).all_coeffs()[::-1] for R in (R0, R1, R2, R3, R4)]
    d_op = max(len(pk) for pk in P_k) - 1
    R_theta = [[int(P_k[k][m]) if m < len(P_k[k]) else 0 for k in range(5)] for m in range(d_op + 1)]
    Delta_app = sp.expand((1 - 3*z)*(1 - 27*z)*(1 - 9*z + 27*z**2)*(2 + 3*z))
    dpoly = [int(c) for c in sp.Poly(Delta_app, z).all_coeffs()[::-1]]
    return {
        "name": "McGovern_CICY5299",
        "R_theta": R_theta,
        "delta_poly": dpoly,
        "chi_over_kappa": Fraction(-48, 108),  # = -4/9
        "kappa": 108,
        "chi": -48,
        "attractor_z": Fraction(1, 8),
        "theta_polys_z": [R0, R1, R2, R3, R4],
        "z_sym": z,
    }


def build_aesz34_hulek_verrill_operator() -> dict:
    """Exact Picard-Fuchs operator AESZ34 (Hulek-Verrill CY3, Candelas+21 & Xiao-Wu 2612.04977)."""
    z, th = sp.symbols("z th")
    p1 = 35*th**4 + 70*th**3 + 63*th**2 + 28*th + 5
    p2 = (th + 1)**2 * (259*th**2 + 518*th + 285)
    p3 = 225 * (th + 1)**2 * (th + 2)**2
    L_expr = sp.expand(th**4 - z*p1 + z**2*p2 - z**3*p3)
    poly_z = sp.Poly(L_expr, z)
    d_op = poly_z.degree()
    R_theta = []
    for m in range(d_op + 1):
        coeff_m = poly_z.nth(m)
        p_th = sp.Poly(coeff_m, th)
        R_theta.append([int(p_th.nth(k)) for k in range(5)])
    # Leading theta^4 polynomial: 1 - 35 z + 259 z^2 - 225 z^3 = (1 - z)(1 - 9 z)(1 - 25 z)
    Delta = sp.expand((1 - z)*(1 - 9*z)*(1 - 25*z))
    dpoly = [int(c) for c in sp.Poly(Delta, z).all_coeffs()[::-1]]
    poly_th = sp.Poly(L_expr, th)
    theta_polys_z = [sp.expand(poly_th.nth(k)) for k in range(5)]
    return {
        "name": "AESZ34_HulekVerrill",
        "R_theta": R_theta,
        "delta_poly": dpoly,
        "chi_over_kappa": Fraction(-2, 3),  # Hulek-Verrill (1,1,1,1,1)^2 in (P^1)^5: chi=-80, H^3=120 => chi/H^3 = -2/3
        "kappa": 120,
        "chi": -80,
        "attractor_z": Fraction(-1, 7),
        "theta_polys_z": theta_polys_z,
        "z_sym": z,
    }


def _pack_operator(R_theta: list[list[int]], delta_poly: list[int]) -> tuple[int, np.ndarray, int, np.ndarray]:
    d_op = len(R_theta) - 1
    R_arr = np.zeros((d_op + 1, 5), dtype=np.int64)
    for m, row in enumerate(R_theta):
        if len(row) != 5:
            raise ValueError(f"Each R_theta row must have length 5 (theta^0..theta^4), got {len(row)}")
        for k, v in enumerate(row):
            if abs(int(v)) >= (1 << 62):
                raise OverflowError(f"R_theta[{m}][{k}]={v} exceeds int64 safe range")
            R_arr[m, k] = int(v)
    deg_del = len(delta_poly) - 1
    del_arr = np.array([int(c) for c in delta_poly], dtype=np.int64)
    return d_op, np.ascontiguousarray(R_arr), deg_del, np.ascontiguousarray(del_arr)


def cy3_frobenius_targets(
    R_theta: list[list[int]],
    delta_poly: list[int],
    chi_over_kappa: Fraction,
    primes: list[int] | np.ndarray,
    targets: list[tuple[int, int] | Fraction],
    prec_override: int = 0,
    N_mult_override: int = 0,
    max_d_mult_override: int = 0,
    tail_check: int = 8,
    n_threads: int = 12,
) -> dict:
    """
    Compute exact degree-4 Frobenius Euler polynomials P_p(T) = 1 - a_p T + b_p T^2 - p^3 a_p T^3 + p^6 T^4
    at specified rational fibers z = num / den for an ARBITRARY 4th-order MUM Picard-Fuchs operator
    using C11 multi-limb base-p^k Z_p Frobenius deformation (bitwise deterministic 1T == 12T == 28T).
    """
    lib = _get_lib()
    d_op, R_arr, deg_del, del_arr = _pack_operator(R_theta, delta_poly)
    p_arr = np.ascontiguousarray(np.asarray(primes, dtype=np.int64))
    n_primes = int(len(p_arr))
    n_targets = len(targets)
    t_nums = np.empty(n_targets, dtype=np.int64)
    t_dens = np.empty(n_targets, dtype=np.int64)
    for i, t in enumerate(targets):
        if isinstance(t, Fraction):
            t_nums[i] = t.numerator
            t_dens[i] = t.denominator
        else:
            t_nums[i] = int(t[0])
            t_dens[i] = int(t[1])

    out_ap = np.empty((n_primes, n_targets), dtype=np.int64)
    out_bp = np.empty((n_primes, n_targets), dtype=np.int64)
    out_flags = np.empty((n_primes, n_targets), dtype=np.int32)
    out_al2 = np.empty((n_primes, n_targets), dtype=np.int64)
    out_be4 = np.empty((n_primes, n_targets), dtype=np.int64)
    out_dmax = np.zeros(n_primes, dtype=np.int32)
    out_stat = np.zeros(n_primes, dtype=np.int32)

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.fr_cy3_frobenius_targets(
        d_op, R_arr.ctypes.data_as(c_i64_p),
        deg_del, del_arr.ctypes.data_as(c_i64_p),
        int(chi_over_kappa.numerator), int(chi_over_kappa.denominator),
        n_primes, p_arr.ctypes.data_as(c_i64_p),
        n_targets, t_nums.ctypes.data_as(c_i64_p), t_dens.ctypes.data_as(c_i64_p),
        int(prec_override), int(N_mult_override), int(max_d_mult_override), int(tail_check),
        out_ap.ctypes.data_as(c_i64_p), out_bp.ctypes.data_as(c_i64_p),
        out_flags.ctypes.data_as(c_i32_p),
        out_al2.ctypes.data_as(c_i64_p), out_be4.ctypes.data_as(c_i64_p),
        out_dmax.ctypes.data_as(c_i32_p), out_stat.ctypes.data_as(c_i32_p),
        int(n_threads),
    )
    return {
        "primes": p_arr,
        "a_p": out_ap,
        "b_p": out_bp,
        "valid": (out_flags & 1) != 0,
        "symp_ok": (out_flags & 2) != 0,
        "is_rank2": (out_flags & 4) != 0,
        "is_ambiguous": (out_flags & 8) != 0,
        "alpha_2": out_al2,
        "beta_4": out_be4,
        "d_max": out_dmax,
        "status": out_stat,
    }


def cy3_frobenius_census(
    R_theta: list[list[int]],
    delta_poly: list[int],
    chi_over_kappa: Fraction,
    primes: list[int] | np.ndarray,
    prec_override: int = 0,
    N_mult_override: int = 0,
    max_d_mult_override: int = 0,
    tail_check: int = 8,
    max_r2_per_prime: int = 32,
    known_attractor_z: Fraction | None = None,
    n_threads: int = 12,
) -> dict:
    """
    Full-family all-z0 in F_p Frobenius census computing exact smooth counts, symplectic reciprocity,
    Hasse-Witt non-ordinary counts, rank-2 attractor witness fibers, and unconditional arithmetic
    height lower bounds H_min (empty-prime obstruction or singleton second-attractor bound)!
    """
    lib = _get_lib()
    d_op, R_arr, deg_del, del_arr = _pack_operator(R_theta, delta_poly)
    p_arr = np.ascontiguousarray(np.asarray(primes, dtype=np.int64))
    n_primes = int(len(p_arr))

    out_sm = np.zeros(n_primes, dtype=np.int32)
    out_sf = np.zeros(n_primes, dtype=np.int32)
    out_r2 = np.zeros(n_primes, dtype=np.int32)
    out_no = np.zeros(n_primes, dtype=np.int32)
    out_dm = np.zeros(n_primes, dtype=np.int32)
    out_st = np.zeros(n_primes, dtype=np.int32)
    out_z0 = np.zeros((n_primes, max_r2_per_prime), dtype=np.int64)
    out_al = np.zeros((n_primes, max_r2_per_prime), dtype=np.int64)
    out_be = np.zeros((n_primes, max_r2_per_prime), dtype=np.int64)

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.fr_cy3_frobenius_census(
        d_op, R_arr.ctypes.data_as(c_i64_p),
        deg_del, del_arr.ctypes.data_as(c_i64_p),
        int(chi_over_kappa.numerator), int(chi_over_kappa.denominator),
        n_primes, p_arr.ctypes.data_as(c_i64_p),
        int(prec_override), int(N_mult_override), int(max_d_mult_override), int(tail_check),
        int(max_r2_per_prime),
        out_sm.ctypes.data_as(c_i32_p), out_sf.ctypes.data_as(c_i32_p),
        out_r2.ctypes.data_as(c_i32_p), out_no.ctypes.data_as(c_i32_p),
        out_dm.ctypes.data_as(c_i32_p), out_st.ctypes.data_as(c_i32_p),
        out_z0.ctypes.data_as(c_i64_p), out_al.ctypes.data_as(c_i64_p), out_be.ctypes.data_as(c_i64_p),
        int(n_threads),
    )

    empty_primes = []
    singleton_primes = []
    for i in range(n_primes):
        if out_st[i] != 0:
            continue
        p = int(p_arr[i])
        nr = int(out_r2[i])
        if nr == 0:
            empty_primes.append(p)
        elif nr == 1 and known_attractor_z is not None:
            if known_attractor_z.denominator % p != 0:
                z_known = (known_attractor_z.numerator * pow(known_attractor_z.denominator, -1, p)) % p
                if int(out_z0[i, 0]) == z_known:
                    singleton_primes.append(p)

    # Exact height obstruction lower bound in operator z-coordinate:
    # A rational fiber z = a/b (H(z) = max(|a|,|b|)) must reduce to {0, inf} U {Delta(z)=0}
    # (plus z_known = a0/b0 when known_attractor_z is given) at every empty/singleton prime p!
    # Therefore prod p | a * b * Delta_hom(a,b) [* (b0*a - a0*b)], bounded by ||Delta||_1 [* (|a0|+|b0|)] * H^{deg_del + 2 (+1)}!
    delta_l1 = sum(abs(int(c)) for c in delta_poly)
    if known_attractor_z is None:
        log10_prod = sum(math.log10(p) for p in empty_primes)
        deg_tot = deg_del + 2
        log10_Hmin_z = max(0.0, (log10_prod - math.log10(max(1, delta_l1))) / float(deg_tot)) if empty_primes else 0.0
    else:
        ka, kb = abs(known_attractor_z.numerator), known_attractor_z.denominator
        log10_prod = sum(math.log10(p) for p in singleton_primes)
        deg_tot = deg_del + 3
        log10_Hmin_z = max(0.0, (log10_prod - math.log10(max(1, delta_l1 * (ka + kb)))) / float(deg_tot)) if singleton_primes else 0.0

    # For hypergeometric operators with Delta(z) = 1 - inv_mu * z (deg_del == 1, delta[0]==1, delta[1]==-inv_mu),
    # also report the canonical t = inv_mu * z coordinate height bound H(t) where Delta(t) = 1 - t (norm 2),
    # valid whenever no obstruction prime divides inv_mu!
    log10_Hmin_t = None
    if deg_del == 1 and int(delta_poly[0]) == 1 and int(delta_poly[1]) < 0:
        inv_mu = -int(delta_poly[1])
        obs_ps = empty_primes if known_attractor_z is None else singleton_primes
        if obs_ps and all(inv_mu % p != 0 for p in obs_ps):
            if known_attractor_z is None:
                log10_Hmin_t = max(0.0, (log10_prod - math.log10(2.0)) / 3.0)
            else:
                kt = known_attractor_z * inv_mu
                kta, ktb = abs(kt.numerator), kt.denominator
                log10_Hmin_t = max(0.0, (log10_prod - math.log10(2.0 * (kta + ktb))) / 4.0)

    return {
        "primes": p_arr,
        "n_smooth": out_sm,
        "n_symp_fail": out_sf,
        "n_rank2": out_r2,
        "n_nonord": out_no,
        "d_max": out_dm,
        "status": out_st,
        "r2_z0": out_z0,
        "r2_alpha2": out_al,
        "r2_beta4": out_be,
        "empty_primes": empty_primes,
        "singleton_primes": singleton_primes,
        "log10_prod_obstruction_primes": log10_prod,
        "obstruction_degree": deg_tot,
        "delta_l1_norm": delta_l1,
        "log10_H_min": log10_Hmin_z,
        "log10_H_min_z": log10_Hmin_z,
        "log10_H_min_t": log10_Hmin_t,
    }


def gross_koblitz_trace_batch(
    primes: list[int] | np.ndarray,
    P: list[int],
    Q: list[int],
    targets: list[tuple[int, int] | tuple[int, int, int, int]],
    force_mod_p3: bool = False,
    both_conjugates: bool = False,
    n_threads: int = 12,
) -> dict:
    """
    Ultra-fast O(p) exact integer Gross-Koblitz hypergeometric motive trace engine over F_p
    (v1.0.2: exact BCM shift D_true = max_m(max(R_m - L_m, 0) - E_m) and exact
    Hodge weight w = max(S) - min(S) - 1 for ARBITRARY balanced (P, Q) with non-unit Q entries!).
    Automatically selects the exact minimum Hasse-Weil modulus:
      - pure uint64_t mod p^2 when 2*rank*p^{w/2} < p^2,
      - __uint128_t mod p^3 when needed for small p, high rank, or weight-4 motives (CY4 / SO_5),
      - pure uint64_t mod p^4 (p <= 46337) for weight-5..7 hypergeometric motives (e.g. CY5 H(1/2^6;0^6|t), CY7 H(1/2^8;0^8|t)).
    Each target may be:
      - (num, den): rational t = num / den
      - (num, b, D, den): quadratic-field t = (num + b * sqrt(D)) / den (evaluated on split primes;
        canonical root sqrt(D) in [0, (p-1)/2], and positive integer sqrt if D is a perfect square!)
    If `both_conjugates=True`, each non-square quadratic target (num, b, D, den) with b != 0 is
    automatically expanded into BOTH Galois conjugates [(num, +b, D, den), (num, -b, D, den)] so
    non-self-dual Q(sqrt(D)) fibers include both split primes p_1, p_2 above p!
    Composite primes or bad/inert/overflowing primes return INT64_MIN.
    """
    lib = _get_lib()
    P_arr = np.ascontiguousarray(np.asarray(P, dtype=np.int32))
    Q_arr = np.ascontiguousarray(np.asarray(Q, dtype=np.int32))
    p_arr = np.ascontiguousarray(np.asarray(primes, dtype=np.int64))
    n_primes = int(len(p_arr))

    expanded_targets = []
    for t in targets:
        if len(t) == 2:
            expanded_targets.append((int(t[0]), 0, 0, int(t[1])))
        elif len(t) == 4:
            a, b, D, c = int(t[0]), int(t[1]), int(t[2]), int(t[3])
            expanded_targets.append((a, b, D, c))
            if both_conjugates and b != 0 and D != 0:
                is_sq = (D > 0 and math.isqrt(D) ** 2 == D)
                if not is_sq:
                    expanded_targets.append((a, -b, D, c))
        else:
            raise ValueError("Each target must be (num, den) or (num, b, D, den)")

    n_targets = len(expanded_targets)
    t_nums = np.array([t[0] for t in expanded_targets], dtype=np.int64)
    t_bs = np.array([t[1] for t in expanded_targets], dtype=np.int64)
    t_Ds = np.array([t[2] for t in expanded_targets], dtype=np.int64)
    t_dens = np.array([t[3] for t in expanded_targets], dtype=np.int64)

    out = np.empty((n_primes, n_targets), dtype=np.int64)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.fr_gross_koblitz_batch(
        int(len(P_arr)), P_arr.ctypes.data_as(c_i_p),
        int(len(Q_arr)), Q_arr.ctypes.data_as(c_i_p),
        n_primes, p_arr.ctypes.data_as(c_i64_p),
        n_targets,
        t_nums.ctypes.data_as(c_i64_p), t_bs.ctypes.data_as(c_i64_p),
        t_Ds.ctypes.data_as(c_i64_p), t_dens.ctypes.data_as(c_i64_p),
        1 if force_mod_p3 else 0,
        out.ctypes.data_as(c_i64_p),
        int(n_threads),
    )
    return {"primes": p_arr, "traces": out, "valid": out != INT64_MIN, "targets_expanded": expanded_targets}
