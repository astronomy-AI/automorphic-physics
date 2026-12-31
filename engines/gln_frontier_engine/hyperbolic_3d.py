"""
Pillar 3: Parallel C11 Hyperbolic 3-Manifold Automorphic, Geodesic & 3D Quantum Gravity Engine.
Supports:
  - Self-contained vectorized scaled Macdonald Bessel e^{pi R / 2} K_{iR}(u)
  - General k-generator compact hyperbolic 3-manifold parallel Dirichlet-ball geodesic solver
    (Weeks m003(-3,1), Meyerhoff/Thurston m004(5,1)=m003(-2,3), arbitrary m004(p,q), etc.)
  - Exact 3D spin-J Selberg trace formula (Bonifacio 2308.11174 Thm 3.1 Eq. 3.1-3.2)
  - Bourne-Fliss-Knighton (2507.05364) Wilson-spool scalar & graviton 1-loop determinants with
    smooth Gaussian-erfc Ruelle-zeta continuation (eliminating sharp-cutoff oscillation)
  - Pure-C11 parallel congruence Bianchi pullback & stacked-SVD automorphic Laplace solver for
    BOTH Eisenstein Z[w] (m004, m003) and Gaussian Z[i] (2-cusp Whitehead link L5a1) subgroups
"""
from __future__ import annotations
import ctypes
import math
import numpy as np
import mpmath as mp

from ._core import _get_lib


# ============================================================================
# 1. Self-Contained Vectorized Scaled Macdonald Bessel e^{pi R / 2} K_{iR}(u)
# ============================================================================

def k_scaled(R: float, u: np.ndarray | list[float] | float, n_threads: int = 12) -> np.ndarray:
    """Compute e^{pi * R / 2} * K_{iR}(u) for real R >= 0 and u > 0 using C11 parallel engine."""
    lib = _get_lib()
    u_arr = np.ascontiguousarray(np.atleast_1d(np.asarray(u, dtype=np.float64)))
    out = np.empty_like(u_arr)
    c_d_p = ctypes.POINTER(ctypes.c_double)
    lib.fr_k_scaled_vec(
        float(R),
        u_arr.ctypes.data_as(c_d_p),
        out.ctypes.data_as(c_d_p),
        int(len(u_arr)),
        int(n_threads),
    )
    return out


# ============================================================================
# 2. Exact 50-Digit Algebraic PSL_2(C) Generators for Closed H^3 Manifolds
# ============================================================================

def _mat_mp_to_8(M) -> np.ndarray:
    return np.array([
        float(mp.re(M[0, 0])), float(mp.im(M[0, 0])),
        float(mp.re(M[0, 1])), float(mp.im(M[0, 1])),
        float(mp.re(M[1, 0])), float(mp.im(M[1, 0])),
        float(mp.re(M[1, 1])), float(mp.im(M[1, 1])),
    ], dtype=np.float64)


def weeks_generators(dps: int = 50) -> dict:
    """
    Construct exact 50-digit algebraic PSL_2(C) generators (balanced for minimal R_cov)
    for the Weeks manifold m003(-3,1) (unique minimal-volume closed hyperbolic 3-manifold,
    Vol = 0.9427073627769277..., trace field Q(theta), theta^3 - theta^2 + 1 = 0).
    """
    with mp.workdps(dps):
        roots = mp.polyroots([1, -1, 0, 1])
        theta = [r for r in roots if mp.im(r) > 0][0]
        x_ex = 1 / theta
        u_ex = (x_ex + mp.sqrt(x_ex * x_ex - 4)) / 2
        if abs(u_ex) < 1:
            u_ex = 1 / u_ex

        def weeks_AB(u, p):
            x = u + 1 / u
            A = mp.matrix([[u, 0], [0, 1 / u]])
            B = mp.matrix([[p, 1], [p * (x - p) - 1, x - p]])
            return A, B

        def weeks_rels(u, p):
            A, B = weeks_AB(u, p)
            Ai = mp.matrix([[1 / u, 0], [0, u]])
            Bi = mp.matrix([[B[1, 1], -B[0, 1]], [-B[1, 0], B[0, 0]]])
            A2 = A * A
            B2 = B * B
            R1 = A2 * B2 * A2 * Bi * A * Bi
            R2 = A2 * B2 * Ai * B * Ai * B2
            return R1, R2

        p_sol = None
        rng = np.random.default_rng(7)
        for _ in range(40):
            p0 = mp.mpc(float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2)))
            try:
                p_try = mp.findroot(lambda p: weeks_rels(u_ex, p)[0][0, 1], p0, tol=mp.mpf("1e-40"))
                R1, R2 = weeks_rels(u_ex, p_try)
                e1 = min(mp.norm(R1 - mp.eye(2)), mp.norm(R1 + mp.eye(2)))
                e2 = min(mp.norm(R2 - mp.eye(2)), mp.norm(R2 + mp.eye(2)))
                if max(e1, e2) < 1e-34:
                    p_sol = p_try
                    break
            except Exception:
                pass
        if p_sol is None:
            raise RuntimeError("Failed to solve Weeks PSL_2(C) representation")

        A_mp, B_mp = weeks_AB(u_ex, p_sol)
        R1, R2 = weeks_rels(u_ex, p_sol)
        rel_err = float(max(
            min(mp.norm(R1 - mp.eye(2)), mp.norm(R1 + mp.eye(2))),
            min(mp.norm(R2 - mp.eye(2)), mp.norm(R2 + mp.eye(2))),
        ))
        # Balance B via diagonal conjugation leaving A unchanged
        s_opt = abs(B_mp[1, 0] / B_mp[0, 1]) ** mp.mpf("0.25")
        B_bal = mp.matrix([[B_mp[0, 0], B_mp[0, 1] * s_opt * s_opt],
                           [B_mp[1, 0] / (s_opt * s_opt), B_mp[1, 1]]])
        gens = np.vstack([_mat_mp_to_8(A_mp), _mat_mp_to_8(B_bal)])
        l_sys = float(2 * mp.re(mp.log(abs(u_ex))))
        th_sys = float(2 * mp.arg(u_ex))
    return {
        "name": "Weeks_m003(-3,1)",
        "volume": 0.9427073627769277,
        "gens": gens,
        "relator_err": rel_err,
        "systole_ell": l_sys,
        "systole_theta": th_sys,
    }


def m004_dehn_filling_generators(p_surg: int, q_surg: int, dps: int = 60) -> dict:
    """
    Construct exact high-precision Riley PSL_2(C) generators for hyperbolic (p, q) Dehn
    surgery on the figure-eight knot complement m004.
    Notable manifolds:
      - (5, 1) = Meyerhoff / Thurston manifold m003(-2,3) (2nd smallest closed H^3, Vol = 0.98136882889)
      - (6, 1) = m004(6,1) (Vol = 1.28448530047)
      - (7, 1) = m004(7,1) (Vol = 1.4637766449)
      - (5, 2) = m004(5,2) (Vol = 1.4406990067)
    """
    with mp.workdps(dps):
        def riley_eval(m, u):
            A = mp.matrix([[m, 1], [0, 1 / m]])
            B = mp.matrix([[m, 0], [u, 1 / m]])
            Ai = mp.matrix([[1 / m, -1], [0, m]])
            Bi = mp.matrix([[1 / m, 0], [-u, m]])
            W = A * Bi * Ai * B
            R = W * A - B * W
            L = (B * Ai * Bi * A) * (A * Bi * Ai * B)
            return A, B, R, L

        tau = -2j * mp.sqrt(3)
        m0 = mp.exp(mp.pi * 1j / (p_surg + q_surg * tau))
        u0 = mp.exp(1j * mp.pi / 3)

        def sys_fn(m, u):
            _, _, R, L = riley_eval(m, u)
            return [R[1, 0], p_surg * mp.log(m) + q_surg * mp.log(-L[0, 0]) - mp.pi * 1j]

        sol_m, sol_u = mp.findroot(sys_fn, (m0, u0), tol=mp.mpf("1e-45"))
        if abs(mp.im(sol_u)) < mp.mpf("1e-10"):
            raise ValueError(
                f"m004({p_surg},{q_surg}) converged to a non-hyperbolic / reducible representation "
                f"(Im(u) = {float(mp.im(sol_u)):.3e})"
            )
        A, B, R, L = riley_eval(sol_m, sol_u)
        AP_LQ = (A ** p_surg) * (L ** q_surg)
        rel_err = float(mp.norm(R))
        surg_err = float(min(mp.norm(AP_LQ - mp.eye(2)), mp.norm(AP_LQ + mp.eye(2))))
        if max(rel_err, surg_err) > 1e-15:
            raise RuntimeError(
                f"m004({p_surg},{q_surg}) Riley solver residual too large "
                f"(rel_err={rel_err:.3e}, surg_err={surg_err:.3e})"
            )

        # Balance off-diagonal entries by diagonal conjugation diag(s, 1/s)
        # so d(p0, A*p0) and d(p0, B*p0) are both small & symmetric
        s_opt = abs(sol_u) ** mp.mpf("0.25")
        D = mp.matrix([[s_opt, 0], [0, 1 / s_opt]])
        Di = mp.matrix([[1 / s_opt, 0], [0, s_opt]])
        A_bal = D * A * Di
        B_bal = D * B * Di
        gens = np.vstack([_mat_mp_to_8(A_bal), _mat_mp_to_8(B_bal)])

    known_vols = {
        (5, 1): 0.9813688288922321,
        (6, 1): 1.2844853004684107,
        (7, 1): 1.4637766449272472,
        (8, 1): 1.5831666606247926,
        (9, 1): 1.6678044526584588,
        (10, 1): 1.7303379237411527,
        (1, 2): 1.3985088841508064,
        (3, 2): 1.4406990067272606,
        (5, 2): 1.5294773294303813,
        (7, 2): 1.6496097158086056,
        (9, 2): 1.7520920646532676,
        (11, 2): 1.8226748247736368,
        (13, 2): 1.8706811300523927,
        (15, 2): 1.9042801880386484,
        (1, 3): 1.7319827787257587,
    }
    return {
        "name": f"m004({p_surg},{q_surg})" + ("_Meyerhoff" if (abs(p_surg), abs(q_surg)) == (5, 1) else ""),
        "p_surg": p_surg,
        "q_surg": q_surg,
        "volume": known_vols.get((abs(p_surg), abs(q_surg)), float("nan")),
        "gens": gens,
        "relator_err": rel_err,
        "surgery_err": surg_err,
    }


# ============================================================================
# 3. Parallel C11 Compact H^3 Geodesic Spectrum, Selberg Trace & Wilson Spool
# ============================================================================

def compact_h3_geodesics(
    gens: np.ndarray,
    R_seed: float = 3.4,
    dir_gen_rad: float = 0.0,
    R_ball: float = 6.25,
    ell_max: float = 4.65,
    max_elems: int = 1600000,
    max_out: int = 50000,
    n_threads: int = 12,
) -> dict:
    """
    Enumerate the COMPLETE oriented primitive complex geodesic length spectrum {(ell, theta, mult)}
    of ANY cocompact hyperbolic 3-manifold generated by k PSL_2(C) matrices (k <= 16) up to ell_max,
    using parallel level-sync BFS + parallel primitivity + parallel conjugacy/Union-Find in C11.
    Bitwise deterministic across 1T == 12T == 28T.
    """
    lib = _get_lib()
    g_arr = np.ascontiguousarray(np.asarray(gens, dtype=np.float64))
    if g_arr.ndim != 2 or g_arr.shape[1] != 8:
        raise ValueError(f"gens must have shape (n_gens, 8), got {g_arr.shape}")
    n_gens = int(g_arr.shape[0])

    ell_out = np.empty(max_out, dtype=np.float64)
    th_out = np.empty(max_out, dtype=np.float64)
    mult_out = np.empty(max_out, dtype=np.int32)
    n_ball = ctypes.c_int32(0)
    r_cov = ctypes.c_double(0.0)
    n_dir = ctypes.c_int32(0)
    overflow = ctypes.c_int32(0)

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    nb = lib.fr_h3_compact_geodesics(
        n_gens,
        g_arr.ctypes.data_as(c_d_p),
        float(R_seed),
        float(dir_gen_rad),
        float(R_ball),
        float(ell_max),
        int(max_elems),
        ell_out.ctypes.data_as(c_d_p),
        th_out.ctypes.data_as(c_d_p),
        mult_out.ctypes.data_as(c_i32_p),
        int(max_out),
        ctypes.byref(n_ball),
        ctypes.byref(r_cov),
        ctypes.byref(n_dir),
        ctypes.byref(overflow),
        int(n_threads),
    )
    if nb < 0:
        raise RuntimeError(f"fr_h3_compact_geodesics returned error code {nb}")
    ell = ell_out[:nb].copy()
    theta = th_out[:nb].copy()
    mult = mult_out[:nb].copy()
    return {
        "n_buckets": int(nb),
        "n_primitives": int(np.sum(mult)),
        "ell": ell,
        "theta": theta,
        "mult": mult,
        "n_ball": int(n_ball.value),
        "r_cov_est": float(r_cov.value),
        "n_dir_gens": int(n_dir.value),
        "overflow": bool(overflow.value),
        "safe_ell_ceiling": float(R_ball - 2.0 * r_cov.value),
    }


def selberg_trace_3d_spike(
    ell: np.ndarray,
    theta: np.ndarray,
    mult: np.ndarray,
    vol: float,
    t0_grid: np.ndarray | list[float],
    spin: int = 0,
    sigma: float = 0.80,
    L_cut: float | None = None,
    b1: int = 0,
) -> np.ndarray:
    """
    Exact 3D spin-J Selberg trace formula (Bonifacio 2308.11174 Thm 3.1 Eq. 3.1-3.2)
    evaluated on localized Gaussian windows h(t) = exp(-sigma^2 (t - t0)^2) + exp(-sigma^2 (t + t0)^2).
    Includes exact +(1 - b1) * delta_{J,1} * h(0) topological term on the RHS (moving (b1 - 1) h(0)
    from the spectral LHS) and -delta_{J,0} * h(i) trivial-mode subtraction.
    """
    t0_arr = np.atleast_1d(np.asarray(t0_grid, dtype=np.float64))
    Lc = float(np.max(ell)) if L_cut is None else float(L_cut)
    # Build expanded (k*ell, k*theta, weight) table once for vectorized evaluation over t0_arr
    k_ells = []
    weights = []
    for i in range(len(ell)):
        el = float(ell[i])
        if el > Lc:
            break
        th = float(theta[i])
        mu = float(mult[i])
        k = 1
        while k * el <= Lc:
            kl = k * el
            kth = k * th
            denom = 2.0 * (math.cosh(kl) - math.cos(kth))
            spin_fac = 1.0 if spin == 0 else (2.0 * math.cos(spin * kth))
            w_g = mu * (el / denom) * spin_fac * (1.0 / (math.sqrt(math.pi) * sigma)) * math.exp(-kl * kl / (4.0 * sigma * sigma))
            k_ells.append(kl)
            weights.append(w_g)
            k += 1
    k_ells_arr = np.asarray(k_ells, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    mult_ch = 1.0 if spin == 0 else 2.0
    vol_int = mult_ch * (vol / (4.0 * math.pi * math.pi)) * 2.0 * (math.sqrt(math.pi) / sigma) * (
        t0_arr * t0_arr + 0.5 / (sigma * sigma) + float(spin * spin)
    )
    geo = np.cos(np.outer(t0_arr, k_ells_arr)) @ w_arr if len(k_ells_arr) > 0 else np.zeros_like(t0_arr)
    if spin == 0:
        triv = -2.0 * np.exp(sigma * sigma * (1.0 - t0_arr * t0_arr)) * np.cos(2.0 * sigma * sigma * t0_arr)
    elif spin == 1:
        triv = float(1 - b1) * 2.0 * np.exp(-sigma * sigma * t0_arr * t0_arr)
    else:
        triv = np.zeros_like(t0_arr)
    return vol_int + geo + triv


def wilson_spool_dedekind_core_asymptote(ell: float, theta: float, mult: int = 2) -> dict:
    """
    Exact single-geodesic (core-geodesic) graviton Ruelle contribution via Dedekind eta modularity:
      log Z_Ruelle^grav(gamma_unorient) = -sum_{m>=2} log|1 - q^m|^2
                                        = log|1 - q|^2 - ell/12 - log|eta(tau_core)|^2
    where q = exp(-(ell + i*theta)) = exp(2*pi*i * tau_core), tau_core = (-theta + i*ell)/(2*pi).
    Uses exact SL_2(Z) reduction of tau_core so the decomposition holds even for arbitrarily tiny ell -> 0+!
    `mult` is the oriented multiplicity (default 2 = 1 unoriented primitive geodesic {gamma, gamma^{-1}}).
    """
    if ell <= 0.0:
        raise ValueError(f"Geodesic length ell must be strictly positive, got {ell}")
    unorient_mult = 0.5 * float(mult)
    tr = -float(theta) / (2.0 * math.pi)
    ti = float(ell) / (2.0 * math.pi)
    # SL_2(Z)-reduce tau_core = tr + i*ti to fundamental domain |tau| >= 1, |Re(tau)| <= 1/2
    # Since eta(-1/tau) = sqrt(-i*tau)*eta(tau) => log|eta(tau)|^2 = log|eta(-1/tau)|^2 - log|tau|.
    log_abs_mod_factor = 0.0  # accumulates -sum log|tau_k| so log|eta(tau_core)|^2 = log|eta(tau_red)|^2 + log_abs_mod_factor
    for _ in range(200):
        tr = tr - round(tr)
        n2 = tr * tr + ti * ti
        if n2 >= 1.0 - 1e-14:
            break
        log_abs_mod_factor -= 0.5 * math.log(n2)
        tr, ti = -tr / n2, ti / n2
    # Evaluate log|eta(tau_red)|^2 = -pi*ti/6 + sum_{m>=1} log|1 - q_red^m|^2
    q_red = complex(math.exp(-2.0 * math.pi * ti) * math.cos(2.0 * math.pi * tr),
                    math.exp(-2.0 * math.pi * ti) * math.sin(2.0 * math.pi * tr))
    prod_log = 0.0
    qp = q_red
    for _ in range(1, 200):
        prod_log += math.log((1.0 - qp.real) ** 2 + qp.imag ** 2)
        if abs(qp) < 1e-16:
            break
        qp *= q_red
    log_eta_red2 = -(math.pi * ti) / 6.0 + prod_log
    log_eta_core2 = log_eta_red2 + log_abs_mod_factor

    em = math.exp(-ell)
    log_1mq2 = math.log(max(1e-300, 1.0 - 2.0 * em * math.cos(theta) + em * em))
    single_unorient = log_1mq2 - (ell / 12.0) - log_eta_core2
    return {
        "ell": float(ell),
        "theta": float(theta),
        "oriented_mult": int(mult),
        "log_abs_1_minus_q_sq": float(log_1mq2),
        "neg_log_abs_eta_core_sq": float(-log_eta_core2),
        "mod_log_jacobian": float(-log_abs_mod_factor),
        "tau_red_im": float(ti),
        "graviton_ruelle_core_exact": float(unorient_mult * single_unorient),
    }


def wilson_spool_1loop(
    ell: np.ndarray,
    theta: np.ndarray,
    mult: np.ndarray,
    L_cut: float,
    sigma: float = 0.0,
    deltas: tuple[float, ...] | list[float] = (2.0, 3.0),
    vol: float | None = None,
) -> dict:
    """
    Evaluate Bourne-Fliss-Knighton (2507.05364) 1-loop scalar (Delta) and pure 3D gravity
    graviton Wilson-spool geodesic products using C11 kernel `fr_h3_wilson_spool_eval`.
      - sigma <= 0: sharp geodesic cutoff k*ell <= L_cut
      - sigma >  0: smooth Gaussian-erfc Ruelle-zeta continuation w = 0.5 * erfc((k*ell - L_cut)/(sqrt(2)*sigma))
    When `vol` (hyperbolic volume Vol(M)) is provided, also returns the exact Giombi-Maloney-Yin /
    BFK local volume term `graviton_local_vol = -(13/(6*pi))*Vol(M)` and `graviton_total_1loop`!
    """
    lib = _get_lib()
    e_arr = np.ascontiguousarray(ell, dtype=np.float64)
    t_arr = np.ascontiguousarray(theta, dtype=np.float64)
    m_arr = np.ascontiguousarray(mult, dtype=np.int32)
    d_arr = np.ascontiguousarray(deltas, dtype=np.float64)
    out_sc = np.empty(len(d_arr), dtype=np.float64)
    out_gr = ctypes.c_double(0.0)

    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.fr_h3_wilson_spool_eval(
        int(len(e_arr)),
        e_arr.ctypes.data_as(c_d_p),
        t_arr.ctypes.data_as(c_d_p),
        m_arr.ctypes.data_as(c_i32_p),
        float(L_cut),
        float(sigma),
        int(len(d_arr)),
        d_arr.ctypes.data_as(c_d_p),
        out_sc.ctypes.data_as(c_d_p),
        ctypes.byref(out_gr),
    )
    grav_ruelle = float(out_gr.value)
    res = {
        "L_cut": float(L_cut),
        "sigma": float(sigma),
        "scalar": {f"Delta={float(d):.2f}": float(out_sc[i]) for i, d in enumerate(d_arr)},
        "graviton": grav_ruelle,
        "graviton_ruelle": grav_ruelle,
    }
    if vol is not None and not math.isnan(float(vol)):
        loc = -(13.0 / (6.0 * math.pi)) * float(vol)
        res["vol"] = float(vol)
        res["graviton_local_vol"] = float(loc)
        res["graviton_total_1loop"] = float(grav_ruelle + loc)
    return res


def wilson_spool_smooth_continuation(
    ell: np.ndarray,
    theta: np.ndarray,
    mult: np.ndarray,
    deltas: tuple[float, ...] | list[float] = (2.0, 3.0),
    L_max: float | None = None,
    sigmas: tuple[float, ...] = (0.35, 0.45, 0.55),
    vol: float | None = None,
) -> dict:
    """
    Smooth Gaussian-erfc Ruelle-zeta continuation across multiple (L_0, sigma) windows,
    eliminating the O(1) sharp-cutoff geodesic oscillation and returning
    both the plateau estimate and honest stability uncertainty!
    When `vol` is provided, also reports `graviton_local_vol = -(13/(6*pi))*Vol(M)` and
    `graviton_total_1loop_mean = graviton_smooth_mean + graviton_local_vol`.
    """
    Lm = float(np.max(ell)) if L_max is None else float(L_max)
    # Use L_0 <= Lm - 3.2*sigma so the erfc tail at Lm is < 7e-4; never invert L0_lo > L0_hi!
    samples = []
    for sig in sigmas:
        L0_hi = Lm - 3.2 * sig
        if L0_hi <= 1.2:
            continue
        L0_lo = min(L0_hi, max(1.2, L0_hi - 0.8))
        for frac in (0.0, 0.5, 1.0):
            L0 = L0_lo + frac * (L0_hi - L0_lo)
            samples.append(wilson_spool_1loop(ell, theta, mult, L0, sigma=sig, deltas=deltas))
    if not samples:
        sig_fb = min(sigmas)
        L0_fb = max(0.8, Lm - 2.5 * sig_fb)
        samples.append(wilson_spool_1loop(ell, theta, mult, L0_fb, sigma=sig_fb, deltas=deltas))
    sharp_vals = [
        wilson_spool_1loop(ell, theta, mult, lc, sigma=0.0, deltas=deltas)
        for lc in np.linspace(max(2.0, Lm - 1.2), Lm, 7)
    ]
    grav_smooth = np.array([s["graviton"] for s in samples], dtype=np.float64)
    grav_sharp = np.array([s["graviton"] for s in sharp_vals], dtype=np.float64)
    sc_summary = {}
    for d in deltas:
        key = f"Delta={float(d):.2f}"
        sv = np.array([s["scalar"][key] for s in samples], dtype=np.float64)
        sc_summary[key] = {
            "mean": float(np.mean(sv)),
            "half_range": float(0.5 * (np.max(sv) - np.min(sv))),
            "sharp_at_Lmax": float(sharp_vals[-1]["scalar"][key]),
        }
    gmean = float(np.mean(grav_smooth))
    out = {
        "L_max": Lm,
        "graviton_smooth_mean": gmean,
        "graviton_ruelle_smooth_mean": gmean,
        "graviton_smooth_half_range": float(0.5 * (np.max(grav_smooth) - np.min(grav_smooth))),
        "graviton_sharp_range": [float(np.min(grav_sharp)), float(np.max(grav_sharp))],
        "graviton_sharp_swing": float(np.max(grav_sharp) - np.min(grav_sharp)),
        "scalar_summary": sc_summary,
        "smooth_grid": samples,
    }
    if vol is not None and not math.isnan(float(vol)):
        loc = -(13.0 / (6.0 * math.pi)) * float(vol)
        out["vol"] = float(vol)
        out["graviton_local_vol"] = float(loc)
        out["graviton_total_1loop_mean"] = float(gmean + loc)
    return out


# ============================================================================
# 4. General Congruence Bianchi Subgroup (Z[w] & Z[i]) C11 Pullback & Hejhal SVD
# ============================================================================

def _ring_mul(rt: int, x: tuple[int, int], y: tuple[int, int], mod: int = 0) -> tuple[int, int]:
    if rt == 0:  # Z[w], w^2 + w + 1 = 0
        r0 = x[0] * y[0] - x[1] * y[1]
        r1 = x[0] * y[1] + x[1] * y[0] - x[1] * y[1]
    else:        # Z[i], i^2 + 1 = 0
        r0 = x[0] * y[0] - x[1] * y[1]
        r1 = x[0] * y[1] + x[1] * y[0]
    return (r0 % mod, r1 % mod) if mod else (r0, r1)


def _ring_add(x: tuple[int, int], y: tuple[int, int], mod: int = 0) -> tuple[int, int]:
    r0, r1 = x[0] + y[0], x[1] + y[1]
    return (r0 % mod, r1 % mod) if mod else (r0, r1)


def _ring_neg(x: tuple[int, int], mod: int = 0) -> tuple[int, int]:
    return ((-x[0]) % mod, (-x[1]) % mod) if mod else (-x[0], -x[1])


def _mat_mul_ring(rt: int, M, N, mod: int = 0):
    return (
        _ring_add(_ring_mul(rt, M[0], N[0], mod), _ring_mul(rt, M[1], N[2], mod), mod),
        _ring_add(_ring_mul(rt, M[0], N[1], mod), _ring_mul(rt, M[1], N[3], mod), mod),
        _ring_add(_ring_mul(rt, M[2], N[0], mod), _ring_mul(rt, M[3], N[2], mod), mod),
        _ring_add(_ring_mul(rt, M[2], N[1], mod), _ring_mul(rt, M[3], N[3], mod), mod),
    )


def _canon_psl_ring(M, mod: int):
    negM = tuple(_ring_neg(x, mod) for x in M)
    return M if M <= negM else negM


def _pack_mat_key(M, mod: int) -> int:
    C = _canon_psl_ring(M, mod)
    key = 0
    for a, b in C:
        key = key * mod + a
        key = key * mod + b
    return key


def _ring_elem_to_complex(rt: int, x: tuple[int, int]) -> complex:
    if rt == 0:
        return complex(x[0] - 0.5 * x[1], 0.5 * math.sqrt(3.0) * x[1])
    return complex(float(x[0]), float(x[1]))


class CongruenceBianchiGroup:
    """
    Pure-C11 parallel pullback & stacked-SVD Hejhal automorphic Laplace solver for ANY
    finite-index congruence subgroup Gamma <= PSL_2(O_K) for K = Q(sqrt(-3)) (ring_type=0, Z[w])
    or K = Q(i) (ring_type=1, Z[i]), supporting ARBITRARY cusp count h >= 1!
    Built-in presets:
      - CongruenceBianchiGroup.m004()           (Figure-8 knot complement, Z[w] mod 4, index 12, 1 cusp)
      - CongruenceBianchiGroup.m003()           (Figure-8 sister, Z[w] mod 2, index 12, 1 cusp)
      - CongruenceBianchiGroup.whitehead_L5a1() (Whitehead link complement L5a1, Z[i] mod 4, index 12, 2 cusps!)
    """

    def __init__(
        self,
        name: str,
        ring_type: int,
        mod: int,
        reps_exact: list[tuple],
        cmap: dict,
        reps_cusp: list[int],
        cusp_transforms: list[np.ndarray] | None = None,
    ):
        self.name = name
        self.ring_type = int(ring_type)
        self.mod = int(mod)
        self.index = len(reps_exact)
        self.n_cusps = int(max(reps_cusp) + 1)
        self.reps_cusp = np.ascontiguousarray(reps_cusp, dtype=np.int32)

        # Build exact r_j^{-1} in SL_2(C): for r = [[a,b],[c,d]], r^{-1} = [[d,-b],[-c,a]]
        reps_inv = np.empty((self.index, 8), dtype=np.float64)
        for j, r in enumerate(reps_exact):
            ra = _ring_elem_to_complex(ring_type, r[3])
            rb = -_ring_elem_to_complex(ring_type, r[1])
            rc = -_ring_elem_to_complex(ring_type, r[2])
            rd = _ring_elem_to_complex(ring_type, r[0])
            if cusp_transforms is not None:
                # Left-multiply by cusp-normalizing matrix sigma_c^{-1} if provided
                S = cusp_transforms[reps_cusp[j]]
                na = S[0, 0] * ra + S[0, 1] * rc
                nb = S[0, 0] * rb + S[0, 1] * rd
                nc = S[1, 0] * ra + S[1, 1] * rc
                nd = S[1, 0] * rb + S[1, 1] * rd
                ra, rb, rc, rd = na, nb, nc, nd
            reps_inv[j] = [ra.real, ra.imag, rb.real, rb.imag, rc.real, rc.imag, rd.real, rd.imag]
        self.reps_inv = np.ascontiguousarray(reps_inv, dtype=np.float64)

        # Build power-of-2 open-addressing hash table for C11 pullback
        n_entries = len(cmap)
        tsize = 1
        while tsize < n_entries * 4:
            tsize <<= 1
        ht_keys = np.zeros(tsize, dtype=np.uint64)
        ht_vals = np.full(tsize, -1, dtype=np.int32)
        mask = tsize - 1
        for mat_mod, cidx in cmap.items():
            key = _pack_mat_key(mat_mod, mod)
            slot = ((key * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF) & mask
            while ht_vals[slot] != -1:
                slot = (slot + 1) & mask
            ht_keys[slot] = key
            ht_vals[slot] = int(cidx)
        self.table_size = tsize
        self.ht_keys = np.ascontiguousarray(ht_keys, dtype=np.uint64)
        self.ht_vals = np.ascontiguousarray(ht_vals, dtype=np.int32)

    @classmethod
    def m004(cls) -> "CongruenceBianchiGroup":
        """Figure-8 knot complement m004 = S^3 \\ 4_1 (index 12 in PSL_2(Z[w]), level 4, 1 cusp, Vol=2.0298832)."""
        mod, rt = 4, 0
        I = ((1, 0), (0, 0), (0, 0), (1, 0))
        A = ((1, 0), (1, 0), (0, 0), (1, 0))
        B = ((1, 0), (0, 0), (0, 3), (1, 0))
        Ai = ((1, 0), (3, 0), (0, 0), (1, 0))
        Bi = ((1, 0), (0, 0), (0, 1), (1, 0))
        H = {_canon_psl_ring(I, mod)}
        fr = [_canon_psl_ring(I, mod)]
        while fr:
            cur = fr.pop()
            for g in (A, B, Ai, Bi):
                nxt = _canon_psl_ring(_mat_mul_ring(rt, cur, g, mod), mod)
                if nxt not in H:
                    H.add(nxt)
                    fr.append(nxt)
        assert len(H) == 160
        reps_exact, cmap, reps_cusp = [], {}, []
        for k in range(3):
            Uk = I if k == 0 else (((0, 1), (0, 0), (0, 0), (-1, -1)) if k == 1 else ((-1, -1), (0, 0), (0, 0), (0, 1)))
            for n in range(4):
                for m in range(4):
                    r_ex = _mat_mul_ring(rt, Uk, ((1, 0), (m, n), (0, 0), (1, 0)), 0)
                    r_mod = _canon_psl_ring(tuple((x[0] % 4, x[1] % 4) for x in r_ex), 4)
                    if r_mod not in cmap:
                        idx = len(reps_exact)
                        reps_exact.append(r_ex)
                        reps_cusp.append(0)
                        for h in H:
                            cmap[_canon_psl_ring(_mat_mul_ring(rt, r_mod, h, 4), 4)] = idx
        assert len(reps_exact) == 12 and len(cmap) == 1920
        return cls("m004_fig8", 0, 4, reps_exact, cmap, reps_cusp)

    @classmethod
    def m003(cls) -> "CongruenceBianchiGroup":
        """Figure-8 sister manifold m003 (index 12 in PSL_2(Z[w]), level 2, 1 cusp, Vol=2.0298832)."""
        mod, rt = 2, 0
        I = ((1, 0), (0, 0), (0, 0), (1, 0))
        T1 = ((1, 0), (1, 0), (0, 0), (1, 0))
        Tw = ((1, 0), (0, 1), (0, 0), (1, 0))
        S = ((0, 0), (1, 0), (1, 0), (0, 0))
        U = ((0, 1), (0, 0), (0, 0), (1, 1))
        G2 = {I}
        fr = [I]
        while fr:
            c = fr.pop()
            for g in (T1, Tw, S, U):
                n = _mat_mul_ring(rt, c, g, 2)
                if n not in G2:
                    G2.add(n)
                    fr.append(n)
        ord5 = set()
        for g in G2:
            cur, grp = g, [I]
            for k in range(1, 6):
                if cur == I:
                    if k == 5:
                        ord5.add(frozenset(grp))
                    break
                grp.append(cur)
                cur = _mat_mul_ring(rt, cur, g, 2)
        H = sorted(ord5, key=lambda s: sorted(s))[1]
        assert len(H) == 5
        reps_exact, cmap, reps_cusp = [], {}, []
        for k in range(3):
            Uk = I if k == 0 else (((0, 1), (0, 0), (0, 0), (-1, -1)) if k == 1 else ((-1, -1), (0, 0), (0, 0), (0, 1)))
            for n in range(2):
                for m in range(2):
                    r_ex = _mat_mul_ring(rt, Uk, ((1, 0), (m, n), (0, 0), (1, 0)), 0)
                    r_mod = tuple((x[0] % 2, x[1] % 2) for x in r_ex)
                    if r_mod not in cmap:
                        idx = len(reps_exact)
                        reps_exact.append(r_ex)
                        reps_cusp.append(0)
                        for h in H:
                            cmap[_mat_mul_ring(rt, r_mod, h, 2)] = idx
        assert len(reps_exact) == 12 and len(cmap) == 60
        return cls("m003_sister", 0, 2, reps_exact, cmap, reps_cusp)

    @classmethod
    def whitehead_L5a1(cls) -> "CongruenceBianchiGroup":
        """
        Whitehead link complement L5a1 = S^3 \\ L5a1 (torsion-free index-12 mod-4 congruence subgroup
        of PSL_2(Z[i]), EXACT 2 isometric cusps, Vol = 4*G = 3.663862376708876...!).
        Generators in PSL_2(Z[i]) (Wielenberg 1978 / Maclachlan-Reid):
          M1 = [[1, 1], [0, 1]],  M2 = [[1, 0], [1+i, 1]].
        Cusp 0 = infinity (4 cosets, lattice <1, 2i>, 1x2 rectangle of area 2);
        Cusp 1 = 0        (8 cosets, raw lattice <1+i, 2-2i>, mapped ISOMETRICALLY onto
                           identical <1, 2i> coordinates via the Fricke / Atkin-Lehner involution
                           W_{1+i}^{-1} = [[0, 1/sqrt(1+i)], [-sqrt(1+i), 0]] in SL_2(C)!).
        Pullback returns local cusp coordinates with identical lattice <1, 2i> on BOTH cusps
        and exact y_local >= 1/2 (cusp 0: >= 1/sqrt(2), cusp 1: >= 1/2)!
        """
        mod, rt = 4, 1
        I = ((1, 0), (0, 0), (0, 0), (1, 0))
        M1 = ((1, 0), (1, 0), (0, 0), (1, 0))
        M1i = ((1, 0), (3, 0), (0, 0), (1, 0))
        M2 = ((1, 0), (0, 0), (1, 1), (1, 0))
        M2i = ((1, 0), (0, 0), (3, 3), (1, 0))
        H = {_canon_psl_ring(I, mod)}
        fr = [_canon_psl_ring(I, mod)]
        while fr:
            cur = fr.pop()
            for g in (M1, M1i, M2, M2i):
                nxt = _canon_psl_ring(_mat_mul_ring(rt, cur, g, mod), mod)
                if nxt not in H:
                    H.add(nxt)
                    fr.append(nxt)
        assert len(H) == 128

        Si_ex = ((0, 0), (1, 0), (-1, 0), (0, 0))
        U_ex = ((0, 1), (0, 0), (0, 0), (0, -1))
        reps_exact, cmap, reps_cusp = [], {}, []
        for cusp_idx, sig_inv in [(0, I), (1, Si_ex)]:
            for Uk in (I, U_ex):
                for n in range(4):
                    for m in range(4):
                        b_ex = _mat_mul_ring(rt, Uk, ((1, 0), (m, n), (0, 0), (1, 0)), 0)
                        r_ex = _mat_mul_ring(rt, b_ex, sig_inv, 0)
                        r_mod = _canon_psl_ring(tuple((x[0] % 4, x[1] % 4) for x in r_ex), 4)
                        if r_mod not in cmap:
                            idx = len(reps_exact)
                            reps_exact.append(r_ex)
                            reps_cusp.append(cusp_idx)
                            for h in H:
                                cmap[_canon_psl_ring(_mat_mul_ring(rt, r_mod, h, 4), 4)] = idx
        assert len(reps_exact) == 12 and len(cmap) == 1536, f"Got {len(reps_exact)} cosets, {len(cmap)} elems"
        # Isometric Fricke / Atkin-Lehner cusp-1 normalizer W_{1+i}^{-1} = diag(1/sqrt(1+i), sqrt(1+i)) * S^{-1}:
        # maps cusp 1 lattice <1+i, 2-2i> ISOMETRICALLY onto cusp 0 lattice <1, 2i> (swapping M1 <-> M2^{-1})!
        sq1i = np.sqrt(1.0 + 1.0j)
        cusp_tf = [
            np.array([[1.0 + 0j, 0.0 + 0j], [0.0 + 0j, 1.0 + 0j]], dtype=np.complex128),
            np.array([[0.0 + 0j, 1.0 / sq1i], [-sq1i, 0.0 + 0j]], dtype=np.complex128),
        ]
        obj = cls("whitehead_L5a1", 1, 4, reps_exact, cmap, reps_cusp, cusp_transforms=cusp_tf)
        obj.cusp_lattice_basis = [[1, 0], [0, 2]]
        obj.cusp_swap_matrix = np.array([[0.0 + 0j, -1.0 / sq1i], [sq1i, 0.0 + 0j]], dtype=np.complex128)
        return obj

    def pullback(
        self,
        zr: np.ndarray,
        zi: np.ndarray,
        y: np.ndarray,
        n_threads: int = 12,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Pure-C11 parallel pullback of N points (zr, zi, y) in H^3 into the fundamental domain
        in local cusp coordinates (out_zr, out_zi, out_y, out_cusp).
        """
        lib = _get_lib()
        zr_a = np.ascontiguousarray(zr, dtype=np.float64)
        zi_a = np.ascontiguousarray(zi, dtype=np.float64)
        y_a = np.ascontiguousarray(y, dtype=np.float64)
        npts = len(zr_a)
        out_zr = np.empty(npts, dtype=np.float64)
        out_zi = np.empty(npts, dtype=np.float64)
        out_y = np.empty(npts, dtype=np.float64)
        out_c = np.empty(npts, dtype=np.int32)

        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_d_p = ctypes.POINTER(ctypes.c_double)
        rc = lib.fr_h3_congruence_pullback(
            self.ring_type, self.mod, self.table_size,
            self.ht_keys.ctypes.data_as(c_u64_p),
            self.ht_vals.ctypes.data_as(c_i32_p),
            self.reps_inv.ctypes.data_as(c_d_p),
            self.reps_cusp.ctypes.data_as(c_i32_p),
            int(npts),
            zr_a.ctypes.data_as(c_d_p), zi_a.ctypes.data_as(c_d_p), y_a.ctypes.data_as(c_d_p),
            out_zr.ctypes.data_as(c_d_p), out_zi.ctypes.data_as(c_d_p), out_y.ctypes.data_as(c_d_p),
            out_c.ctypes.data_as(c_i32_p),
            int(n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"fr_h3_congruence_pullback failed with rc={rc}")
        return out_zr, out_zi, out_y, out_c

    def scan_stacked_svd(
        self,
        r_grid: np.ndarray,
        Y1: float, W1: np.ndarray, B1: np.ndarray, PY1: np.ndarray,
        Y2: float, W2: np.ndarray, B2: np.ndarray, PY2: np.ndarray,
        norms: np.ndarray,
        n_threads: int = 12,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Parallel C11 Accelerate DGEMM + DGESDD two-horocycle stacked SVD scanner.
        Conventions:
          - W1, W2: shape (nm, npts) row-major Fourier projection weights on original horocycle
          - B1, B2: shape (nm, npts) row-major basis values on pulled-back points (row b = mode b)
          - norms:  shape (nm,) UNSCALED dual-lattice norms |mu| (the C kernel multiplies by 2*pi!)
        """
        lib = _get_lib()
        rg = np.ascontiguousarray(r_grid, dtype=np.float64)
        W1c = np.ascontiguousarray(W1, dtype=np.float64)
        B1c = np.ascontiguousarray(B1, dtype=np.float64)
        PY1c = np.ascontiguousarray(PY1, dtype=np.float64)
        W2c = np.ascontiguousarray(W2, dtype=np.float64)
        B2c = np.ascontiguousarray(B2, dtype=np.float64)
        PY2c = np.ascontiguousarray(PY2, dtype=np.float64)
        nc = np.ascontiguousarray(norms, dtype=np.float64)
        nr = len(rg)
        nm = len(nc)
        sv_min = np.empty(nr, dtype=np.float64)
        sv_2nd = np.empty(nr, dtype=np.float64)
        c_d_p = ctypes.POINTER(ctypes.c_double)
        lib.fr_h3_scan_stacked_svd(
            int(nr), rg.ctypes.data_as(c_d_p),
            float(Y1), int(len(PY1c)), W1c.ctypes.data_as(c_d_p), B1c.ctypes.data_as(c_d_p), PY1c.ctypes.data_as(c_d_p),
            float(Y2), int(len(PY2c)), W2c.ctypes.data_as(c_d_p), B2c.ctypes.data_as(c_d_p), PY2c.ctypes.data_as(c_d_p),
            int(nm), nc.ctypes.data_as(c_d_p),
            sv_min.ctypes.data_as(c_d_p), sv_2nd.ctypes.data_as(c_d_p),
            int(n_threads),
        )
        return sv_min, sv_2nd

    def assemble_matrix(
        self, r: float, Y0: float, W_orig: np.ndarray, B_pb: np.ndarray, PY: np.ndarray, norms: np.ndarray
    ) -> np.ndarray:
        """Assemble single-horocycle Hejhal matrix M(r, Y0) in C11."""
        lib = _get_lib()
        Wc = np.ascontiguousarray(W_orig, dtype=np.float64)
        Bc = np.ascontiguousarray(B_pb, dtype=np.float64)
        PYc = np.ascontiguousarray(PY, dtype=np.float64)
        nc = np.ascontiguousarray(norms, dtype=np.float64)
        nm = len(nc)
        M = np.empty((nm, nm), dtype=np.float64)
        c_d_p = ctypes.POINTER(ctypes.c_double)
        lib.fr_h3_assemble_matrix(
            float(r), float(Y0), int(nm), int(len(PYc)),
            Wc.ctypes.data_as(c_d_p), Bc.ctypes.data_as(c_d_p), PYc.ctypes.data_as(c_d_p),
            nc.ctypes.data_as(c_d_p), M.ctypes.data_as(c_d_p),
        )
        return M
