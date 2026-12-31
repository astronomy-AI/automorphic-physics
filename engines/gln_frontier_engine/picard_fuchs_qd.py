"""
Pillar 2: 28T Strict IEEE-754 212-Bit Quad-Double (qd, ~63.8 decimal digits!)
Picard-Fuchs MUM Frobenius, Adaptive Complex Homotopy Continuation, Monodromy Matrix,
and 4D N=2 Black-Hole Attractor / Macroscopic Bekenstein-Hawking Entropy Engine.
"""
from __future__ import annotations
import ctypes
from fractions import Fraction
import numpy as np
import mpmath as mp
import sympy as sp

from ._core import _get_lib, mpf_to_qd4, qd4_to_mpf, mpc_to_cqd8, cqd8_to_mpc


def theta_op_to_dz_polys(theta_polys: list[sp.Expr], z_sym: sp.Symbol) -> list[sp.Expr]:
    """
    Convert L = sum_{k=0}^r P_k(z) theta^k (where theta = z d/dz) into
    L = sum_{j=0}^r Q_j(z) (d/dz)^j via exact Stirling numbers of the second kind!
    """
    r = len(theta_polys) - 1
    # S(k, j): theta^k = sum_{j=0}^k S(k, j) z^j (d/dz)^j
    S = [[0] * (r + 1) for _ in range(r + 1)]
    S[0][0] = 1
    for k in range(1, r + 1):
        for j in range(1, k + 1):
            S[k][j] = j * S[k - 1][j] + S[k - 1][j - 1]
    Q = [sp.Integer(0)] * (r + 1)
    for k in range(r + 1):
        pk = sp.expand(theta_polys[k])
        if pk == 0:
            continue
        for j in range(k + 1):
            if S[k][j]:
                Q[j] = sp.expand(Q[j] + S[k][j] * (z_sym ** j) * pk)
    return Q


def qd_eval_transcendentals(z) -> dict:
    """Direct wrapper for 212-bit C11 qd transcendentals (exp, log, lgamma, sqrt)."""
    lib = _get_lib()
    p_d = ctypes.POINTER(ctypes.c_double)
    z_in = np.ascontiguousarray(mpc_to_cqd8(z))
    o_exp = np.empty(8, dtype=np.float64)
    o_log = np.empty(8, dtype=np.float64)
    o_lg = np.empty(8, dtype=np.float64)
    o_sq = np.empty(4, dtype=np.float64)
    lib.fr_qd_eval_transcendentals(
        z_in.ctypes.data_as(p_d),
        o_exp.ctypes.data_as(p_d),
        o_log.ctypes.data_as(p_d),
        o_lg.ctypes.data_as(p_d),
        o_sq.ctypes.data_as(p_d),
    )
    return {
        "exp": cqd8_to_mpc(o_exp),
        "log": cqd8_to_mpc(o_log),
        "lgamma": cqd8_to_mpc(o_lg),
        "sqrt_abs_re": qd4_to_mpf(o_sq),
    }


def pf_mum_frobenius_qd(
    R_theta: list[list[int | float | Fraction | mp.mpf]],
    z_val,
    N_terms: int = 160,
) -> list[list[mp.mpc]]:
    """
    Compute the exact 212-bit normalized MUM Frobenius basis Wronskian W[j][d] = (d/dz)^d varpi_hat_j(z_val)
    around z = 0 for an order-r (1 <= r <= 8) operator L = sum_{m=0}^{d_op} z^m R_m(theta), R_0 = r_0 * theta^r.
    Returns r x r list of mpmath.mpc (63+ exact decimal digits!).
    """
    lib = _get_lib()
    d_op = len(R_theta) - 1
    r = len(R_theta[0]) - 1
    R_qd = np.zeros((d_op + 1, r + 1, 4), dtype=np.float64)
    for m in range(d_op + 1):
        for k in range(r + 1):
            R_qd[m, k] = mpf_to_qd4(R_theta[m][k])
    R_flat = np.ascontiguousarray(R_qd.reshape(-1))
    z_in = np.ascontiguousarray(mpc_to_cqd8(z_val))
    W_out = np.empty(r * r * 8, dtype=np.float64)
    p_d = ctypes.POINTER(ctypes.c_double)
    rc = lib.fr_pf_mum_frobenius_qd(
        r, d_op, R_flat.ctypes.data_as(p_d), int(N_terms),
        z_in.ctypes.data_as(p_d), W_out.ctypes.data_as(p_d),
    )
    if rc == -5:
        raise ValueError(
            "Operator is not MUM at z=0: R_0(theta) must equal r_0 * theta^r with r_0 != 0 "
            "and all lower theta^k (k < r) coefficients identically zero."
        )
    if rc != 0:
        raise RuntimeError(f"fr_pf_mum_frobenius_qd failed with rc={rc}")
    W = [[cqd8_to_mpc(W_out[(j * r + d) * 8 : (j * r + d + 1) * 8]) for d in range(r)] for j in range(r)]
    return W


def _pack_dz_polys_cqd(dz_polys: list[sp.Expr], z_sym: sp.Symbol) -> tuple[int, int, np.ndarray, np.ndarray]:
    r = len(dz_polys) - 1
    polys_c = []
    degs = []
    for expr in dz_polys:
        poly = sp.Poly(sp.expand(expr), z_sym)
        if poly.is_zero:
            coeffs = [0]
            degs.append(0)
        else:
            coeffs = poly.all_coeffs()[::-1]
            degs.append(len(coeffs) - 1)
        polys_c.append(coeffs)
    max_deg = max(degs)
    P_arr = np.zeros((r + 1, max_deg + 1, 8), dtype=np.float64)
    for k, coeffs in enumerate(polys_c):
        for j, c in enumerate(coeffs):
            if c != 0:
                with mp.workdps(85):
                    if c.is_Rational:
                        val = mp.mpf(int(c.p)) / mp.mpf(int(c.q))
                    else:
                        re_s = str(sp.re(c).evalf(85))
                        im_s = str(sp.im(c).evalf(85))
                        val = mp.mpc(mp.mpf(re_s), mp.mpf(im_s))
                P_arr[k, j] = mpc_to_cqd8(val)
    return r, max_deg, np.ascontiguousarray(np.array(degs, dtype=np.int32)), np.ascontiguousarray(P_arr.reshape(-1))


def pf_continue_paths_qd(
    dz_polys: list[sp.Expr],
    z_sym: sp.Symbol,
    z_starts: list,
    W_starts: list[list[list]],
    paths: list[list],
    singularities: list | None = None,
    order: int = 135,
    max_ratio: float = 0.25,
    max_substeps: int = 4000,
    n_threads: int = 12,
) -> dict:
    """
    Parallel 28T 212-bit Quad-Double adaptive complex Taylor ODE continuation along multiple paths.
    Each path i starts at z_starts[i] with r x r Wronskian W_starts[i] and follows piecewise-linear
    waypoints paths[i], automatically subdividing steps so |dz| <= max_ratio * dist(z, singularities).
    """
    lib = _get_lib()
    r, max_deg, degs_arr, P_flat = _pack_dz_polys_cqd(dz_polys, z_sym)
    n_paths = len(paths)
    if len(z_starts) != n_paths or len(W_starts) != n_paths:
        raise ValueError("z_starts, W_starts, and paths must have identical length")

    sings = singularities or []
    n_sings = len(sings)
    sings_flat = np.zeros(max(1, n_sings) * 8, dtype=np.float64)
    for i, s in enumerate(sings):
        sings_flat[i * 8 : (i + 1) * 8] = mpc_to_cqd8(s)

    zs_flat = np.empty(n_paths * 8, dtype=np.float64)
    Ws_flat = np.empty(n_paths * r * r * 8, dtype=np.float64)
    offsets = [0]
    all_pts = []
    for i in range(n_paths):
        zs_flat[i * 8 : (i + 1) * 8] = mpc_to_cqd8(z_starts[i])
        for sol in range(r):
            for d in range(r):
                off = (i * r * r + sol * r + d) * 8
                Ws_flat[off : off + 8] = mpc_to_cqd8(W_starts[i][sol][d])
        for pt in paths[i]:
            all_pts.append(mpc_to_cqd8(pt))
        offsets.append(len(all_pts))

    pts_flat = np.ascontiguousarray(np.concatenate(all_pts)) if all_pts else np.zeros(8, dtype=np.float64)
    off_arr = np.ascontiguousarray(np.array(offsets, dtype=np.int32))
    We_flat = np.empty(n_paths * r * r * 8, dtype=np.float64)
    steps_out = np.zeros(n_paths, dtype=np.int32)
    stat_out = np.zeros(n_paths, dtype=np.int32)

    p_d = ctypes.POINTER(ctypes.c_double)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    rc = lib.fr_pf_continue_batch_qd(
        r, max_deg, degs_arr.ctypes.data_as(p_i), P_flat.ctypes.data_as(p_d),
        n_sings, sings_flat.ctypes.data_as(p_d),
        int(order), float(max_ratio), int(max_substeps), int(n_paths),
        zs_flat.ctypes.data_as(p_d), Ws_flat.ctypes.data_as(p_d),
        off_arr.ctypes.data_as(p_i), pts_flat.ctypes.data_as(p_d),
        We_flat.ctypes.data_as(p_d), steps_out.ctypes.data_as(p_i32),
        stat_out.ctypes.data_as(p_i32), int(n_threads),
    )
    if rc != 0:
        raise RuntimeError(f"fr_pf_continue_batch_qd failed with rc={rc}")

    W_ends = []
    for i in range(n_paths):
        Wi = []
        for sol in range(r):
            row = []
            for d in range(r):
                off = (i * r * r + sol * r + d) * 8
                row.append(cqd8_to_mpc(We_flat[off : off + 8]))
            Wi.append(row)
        W_ends.append(Wi)

    return {
        "W_ends": W_ends,
        "steps_taken": [int(x) for x in steps_out],
        "status": [int(x) for x in stat_out],
    }


def pf_monodromy_matrix_qd(
    dz_polys: list[sp.Expr],
    z_sym: sp.Symbol,
    z_base,
    W_base: list[list],
    loop_waypoints: list,
    singularities: list,
    order: int = 135,
    max_ratio: float = 0.25,
) -> dict:
    """
    Compute the 60-digit monodromy matrix M (satisfying W_end = M * W_base) around a closed loop
    starting and ending at z_base!
    """
    path = list(loop_waypoints) + [z_base]
    res = pf_continue_paths_qd(
        dz_polys, z_sym, [z_base], [W_base], [path],
        singularities=singularities, order=order, max_ratio=max_ratio, n_threads=1,
    )
    if res["status"][0] != 0:
        raise RuntimeError(f"Monodromy continuation failed with status={res['status'][0]}")
    with mp.workdps(70):
        W0 = mp.matrix(W_base)
        W1 = mp.matrix(res["W_ends"][0])
        M = W1 * (W0 ** -1)
    return {"M": M, "W_end": res["W_ends"][0], "steps_taken": res["steps_taken"][0]}


def cy3_bh_entropy_from_periods(
    Pi: list[mp.mpc],
    Pip: list[mp.mpc],
    Sigma: list[list[int | float | mp.mpf]],
    Q1: list[int | mp.mpf],
    Q2: list[int | mp.mpf],
    dps: int = 65,
) -> dict:
    """
    Certify Griffiths transversality (<Pi, Pi'> == 0), exact Kahler potential e^{-K} = i <Pi*, Pi>,
    and exact macroscopic 4D N=2 Bekenstein-Hawking entropy S_BH(n1 Q1 + n2 Q2) = pi |<Q, Pi>|^2 / e^{-K}!
    """
    with mp.workdps(dps):
        S = mp.matrix(Sigma)
        p = mp.matrix(Pi)
        pp = mp.matrix(Pip)
        pc = mp.matrix([mp.conj(x) for x in Pi])
        q1 = mp.matrix(Q1)
        q2 = mp.matrix(Q2)

        gt_res = abs((p.T * S * pp)[0, 0])
        exp_mK = mp.j * (pc.T * S * p)[0, 0]
        if mp.re(exp_mK) < 0:
            exp_mK = -exp_mK
        q12 = (q1.T * S * q2)[0, 0]
        Z1 = (q1.T * S * p)[0, 0]
        Z2 = (q2.T * S * p)[0, 0]
        eK = mp.re(exp_mK)
        # Quadratic form S_BH(n1 Q1 + n2 Q2) = A n1^2 + 2 B n1 n2 + C n2^2
        A = mp.pi * (abs(Z1) ** 2) / eK
        C = mp.pi * (abs(Z2) ** 2) / eK
        B = mp.pi * mp.re(Z1 * mp.conj(Z2)) / eK
        det_over_pi2 = (A * C - B * B) / (mp.pi ** 2)
        det_expected = (q12 / 2) ** 2
        return {
            "griffiths_transversality_res": float(gt_res),
            "exp_minus_K": eK,
            "exp_minus_K_imag": float(abs(mp.im(exp_mK))),
            "symplectic_Q1_Q2": float(mp.re(q12)),
            "S_BH_Q1": A,
            "S_BH_Q2": C,
            "S_BH_cross_B": B,
            "det_S_over_pi2": det_over_pi2,
            "det_identity_res": float(abs(det_over_pi2 - det_expected)),
        }
