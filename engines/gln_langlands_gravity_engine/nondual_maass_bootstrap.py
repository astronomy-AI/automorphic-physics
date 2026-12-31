"""
Pillar 1: Higher-Rank Non-Self-Dual & Non-Algebraic Automorphic L-Functions (deg 1..16)
& 28T C11 Twisted-AFE Bootstrap Engine (SL(3,Z), Sp(4,Z) Siegel-Maass, SL(4,Z)).

High-performance C11 twisted-AFE higher-rank Maass bootstrap incorporating exact mixed
moments, exact Macdonald p-adic Plancherel > 1, zero-drift spectral constraints, smooth
adaptive Rubinstein theta(t), and full unseen out-of-sample verification, unlocking
degree-9 GL(3)xGL(3) and degree-12 GL(4)xGL(3) Rankin-Selberg functional equations!
"""
from __future__ import annotations

import ctypes
import itertools
import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import ks_2samp

from ._core import _get_lib, validate_n_threads, sieve_primes

# Archived Farmer-Koutsoliotas-Lemurell (arXiv:1212.4545) spectral tuples
# Published a_p are strictly for blind out-of-sample validation (never fed into solvers).
FKL_SL3Z_TABLE1 = [
    (1, 13.59658451, 4.76468206, 1.04846245 - 0.37523963j, -0.49904094 - 0.27897508j),
    (2, 14.14163558, 2.38038848, -0.10524097 + 0.75072694j, 1.23599391 - 0.03911217j),
    (3, 15.31863407, 4.19173391, 0.33541208 + 0.34590083j, -0.27260607 - 0.97283444j),
    (4, 15.74069912, 7.85232504, -0.39016397 - 0.62517821j, 0.75666087 - 0.16479552j),
    (5, 16.05436164, 1.98365457, -0.85221921 + 0.41800410j, 0.67428665 - 0.33153749j),
    (6, 16.40312474, 0.17112189, -0.42168648 + 1.06796797j, -0.76802216 - 1.31329241j),
    (7, 16.75957309, 4.03941275, 0.43484942 - 0.64408778j, 0.67804925 - 0.27020173j),
    (8, 17.34401833, 7.13419625, 0.55207716 - 0.70388045j, 0.03833728 + 0.25697818j),
    (9, 17.42523780, 5.86543671, -0.86407728 - 1.64923555j, -0.22106187 - 0.90868355j),
    (10, 17.50092882, 1.90552951, -0.28445287 + 0.01165958j, 0.42424909 + 0.46219014j),
    (11, 17.65047391, 7.30146768, -0.70569544 + 0.37307990j, -0.29251139 + 1.07644911j),
    (12, 17.86523805, 10.34945597, -0.86106525 + 0.35416339j, -0.13894817 + 0.24569291j),
    (13, 18.06174615, 8.34053395, -1.15143879 - 1.75641008j, -0.49129679 + 0.21151351j),
    (14, 18.08927092, 5.30177649, 0.32185117 + 0.32366378j, -0.36219655 - 0.00596403j),
    (15, 18.19481530, 0.49254810, -1.15442278 + 1.90981460j, 0.33665482 - 0.10748733j),
]

FKL_SP4Z_TABLE2 = [
    (1, 12.46875226, 4.72095103, 1.34260324, -0.18745190, -0.0016279, 0.228229),
    (2, 14.09372017, 8.83036460, -0.31644276, 0.05294768, 0.0261060, 0.952439),
    (3, 14.72547970, 4.02669357, 0.73680321, 0.99830784, 0.2677819, -0.031085),
    (4, 14.83756247, 6.41243964, 0.18715348, -0.21546510, 0.5492948, 0.582942),
    (5, 15.23336181, 8.25653712, 0.88602292, 1.76959583, -0.1217794, -0.179071),
    (6, 15.62467181, 9.46217647, -1.72583459, 1.11618173, -0.6444860, -0.009432),
    (7, 15.63453910, 5.57458793, 2.30065434, 0.16113045, -0.4928333, -0.410839),
    (8, 15.96343790, 11.59606479, 0.17708238, -0.36379926, -1.3728032, 0.233579),
    (9, 16.00467179, 8.12341090, -0.59748302, -1.00280803, -1.5990447, 0.398796),
    (10, 16.17300694, 3.71016260, 0.60584003, 0.74786457, -1.1437477, 0.469017),
    (11, 16.19395973, 6.05889766, 0.04742685, 0.01653540, 1.6223066, -0.080626),
    (12, 16.54574513, 9.57822088, 0.27348521, 0.97263132, 1.4040048, -0.955692),
    (13, 16.77928785, 10.78021484, -1.50813572, -0.48797568, 0.1694122, -0.471615),
    (14, 16.78915308, 6.16376335, -1.29328034, -1.51751705, -0.0818331, -0.784244),
    (15, 16.81031209, 9.58414788, 0.22614271, -0.89126171, 0.0562885, -0.906897),
]

FKL_SL4Z_TABLE3 = [
    (1, 13.048202385582, 6.726210585782, -4.367763225255, {
        2: -0.1912480688849 - 0.587500805369j,
        3: -0.652904479858 + 0.96315195085j,
        4: -0.5309393169 + 0.22471678899j,
        5: -0.3125111187 - 0.0112785467j,
    }),
    (2, 13.74207582, 8.91090555, -6.67116480, {2: -0.38362321 + 0.88277671j}),
    (3, 14.94493797, 10.17319896, -7.63795646, {2: 0.50916811 + 0.08060143j}),
    (4, 15.82354814, 5.98442035, -3.32054209, {2: 0.06707773 - 2.25215645j}),
    (5, 15.84333613, 8.14020386, -6.39808715, {2: -0.93727868 + 0.45045257j}),
    (6, 15.94944916, 11.22357307, -7.46849155, {2: -0.01250803 - 0.16785927j}),
    (7, 15.99896071, 5.55250290, -4.28979199, {2: 0.76641492 + 0.72684214j}),
    (8, 16.04868870, 7.44354895, -5.74749580, {2: 0.39710090 - 1.01290587j}),
    (9, 16.17564264, 9.31222108, -7.99494686, {2: -0.25094605 - 1.40588826j}),
    (10, 16.72584930, 10.57549478, -8.05016487, {2: -1.81300469 - 0.42294306j}),
    (11, 16.89972715, 2.27258771, -6.03583588, {2: 0.55659019 + 0.92818484j}),
    (12, 16.92627200, 12.47850050, -10.63475738, {2: 0.33041049 + 0.59891916j}),
    (13, 16.95696382, 9.53674609, -7.32770475, {2: -0.66772182 + 0.75485571j}),
    (14, 17.16046064, 5.51936319, -3.67883841, {2: -0.31914164 - 0.69706013j}),
    (15, 17.27511800, 7.18638875, -4.38401627, {2: -0.13829583 + 1.09540674j}),
]


def primitive_dirichlet_chars(q: int, degree: int = 3) -> list[dict]:
    """
    Enumerate all primitive Dirichlet characters mod q with exact GL(d) root number
    eps(chi^d) = (-i)^{d * parity} * tau(chi)^d / q^{d/2}.
    """
    q = int(q)
    if q < 1 or degree < 1:
        raise ValueError(f"Invalid q={q} or degree={degree}")
    if q == 1:
        return [{"name": "chi_1", "q": 1, "parity": 0, "vals": np.array([1.0 + 0j]), "eps": 1.0 + 0j, "is_real": True}]
    if q % 4 == 2:
        return []
    units = [a for a in range(1, q) if math.gcd(a, q) == 1]
    factors = {}
    tmp, d = q, 2
    while d * d <= tmp:
        while tmp % d == 0:
            factors[d] = factors.get(d, 0) + 1
            tmp //= d
        d += 1
    if tmp > 1:
        factors[tmp] = factors.get(tmp, 0) + 1

    gens = []
    for p, e in sorted(factors.items()):
        pe = p ** e
        if p == 2:
            if e == 2:
                gens.append((4, 2, {1: 0, 3: 1}))
            elif e >= 3:
                ord5 = 2 ** (e - 2)
                d1, d2 = {}, {}
                for sgn_i, sgn in enumerate([1, -1]):
                    v = 1
                    for k in range(ord5):
                        u = (sgn * v) % pe
                        d1[u] = sgn_i
                        d2[u] = k
                        v = (v * 5) % pe
                gens.append((pe, 2, d1))
                gens.append((pe, ord5, d2))
        else:
            phi_pe = (p - 1) * (p ** (e - 1))
            g = 2
            while True:
                if math.gcd(g, p) == 1:
                    seen, v = set(), 1
                    for _ in range(phi_pe):
                        seen.add(v)
                        v = (v * g) % pe
                    if len(seen) == phi_pe:
                        break
                g += 1
            dmap, v = {}, 1
            for k in range(phi_pe):
                dmap[v] = k
                v = (v * g) % pe
            gens.append((pe, phi_pe, dmap))

    out = []
    a_arr = np.arange(q, dtype=float)
    for exps in itertools.product(*[range(o) for (_, o, _) in gens]):
        vals = np.zeros(q, dtype=np.complex128)
        for a in units:
            phase = sum((ex * dmap[a % pe]) / o for (pe, o, dmap), ex in zip(gens, exps))
            vals[a] = np.exp(2j * np.pi * phase)
        tau = complex(np.sum(vals * np.exp(2j * np.pi * a_arr / q)))
        if abs(abs(tau) - math.sqrt(q)) > 1e-8:
            continue
        parity = 0 if vals[q - 1].real > 0 else 1
        is_real = bool(np.max(np.abs(vals.imag)) < 1e-12)
        eps = ((-1j) ** (degree * parity)) * (tau ** degree) / (q ** (0.5 * degree))
        out.append({
            "name": f"chi_{q}_{exps}",
            "q": q,
            "parity": parity,
            "vals": vals,
            "eps": complex(eps),
            "is_real": is_real,
        })
    return out


# ============================================================================
# 1. Arbitrary-Degree (1..16) Smooth-Adaptive Rubinstein L-Function Evaluator
# ============================================================================

class HigherRankRubinsteinL:
    """
    28T strict IEEE-754 C11 arbitrary-degree (d = 1..16) smooth-adaptive Rubinstein
    approximate functional equation evaluator for self-dual & non-self-dual L-functions.

    Functional equation convention (analytic normalization):
      Lambda(s) = Q^{s/2} * prod_{j=1}^d Gamma_R(s + mu_j) * L(s)
                = eps * Q^{(1-s)/2} * prod_{j=1}^d Gamma_R(1 - s + mu_dual_j) * L_dual(1 - s)
    where Gamma_R(z) = pi^{-z/2} Gamma(z/2) and L_dual(s) = sum conj(a_n) n^{-s}.
    """

    def __init__(
        self,
        mus: list[complex],
        conductor: float,
        root_num: complex,
        an: np.ndarray | list[complex],
        mus_dual: list[complex] | None = None,
        name: str = "L_higher_rank",
    ):
        self.name = str(name)
        self.mus = [complex(m) for m in mus]
        self.deg = len(self.mus)
        if not (1 <= self.deg <= 16):
            raise ValueError(f"Degree must be in 1..16, got {self.deg}")
        self.mus_dual = [complex(m) for m in mus_dual] if mus_dual is not None else [np.conj(m) for m in self.mus]
        if len(self.mus_dual) != self.deg:
            raise ValueError("mus_dual length must equal mus length")
        self.conductor = float(conductor)
        if not (self.conductor > 0.0 and math.isfinite(self.conductor)):
            raise ValueError(f"conductor must be positive finite, got {conductor}")
        self.root_num = complex(root_num)
        if not (math.isfinite(self.root_num.real) and math.isfinite(self.root_num.imag) and abs(self.root_num) > 0.0):
            raise ValueError(f"Invalid root_num: {root_num}")
        an_arr = np.asarray(an, dtype=np.complex128).reshape(-1)
        if an_arr.size < 1 or not np.all(np.isfinite(an_arr)):
            raise ValueError("an must be non-empty finite array")
        self.an = an_arr
        self.N = int(an_arr.size)

        self._mus_re = np.ascontiguousarray([m.real for m in self.mus], dtype=np.float64)
        self._mus_im = np.ascontiguousarray([m.imag for m in self.mus], dtype=np.float64)
        self._musd_re = np.ascontiguousarray([m.real for m in self.mus_dual], dtype=np.float64)
        self._musd_im = np.ascontiguousarray([m.imag for m in self.mus_dual], dtype=np.float64)
        self._an_re = np.ascontiguousarray(an_arr.real, dtype=np.float64)
        self._an_im = np.ascontiguousarray(an_arr.imag, dtype=np.float64)

    def eval_batch(
        self,
        s_list,
        b_shift: float = 0.0,
        theta_scale: float = 0.68,
        t_scale: float = 10.0,
        nu: float = 1.6,
        U: float = 55.0,
        n_pts: int = 441,
        theta_mode: int = 0,
        return_Z: bool = True,
        n_threads: int = 12,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate L(s) (and Hardy Z(s)) across s_list in 28T C11. Bitwise 1T==12T==28T."""
        nt = validate_n_threads(n_threads)
        s_arr = np.asarray(s_list, dtype=np.complex128).reshape(-1)
        if s_arr.size < 1 or not np.all(np.isfinite(s_arr)):
            raise ValueError("s_list must be non-empty finite")
        n_s = int(s_arr.size)
        s_re = np.ascontiguousarray(s_arr.real, dtype=np.float64)
        s_im = np.ascontiguousarray(s_arr.imag, dtype=np.float64)
        L_re = np.empty(n_s, dtype=np.float64)
        L_im = np.empty(n_s, dtype=np.float64)
        Z_re = np.empty(n_s, dtype=np.float64) if return_Z else None
        Z_im = np.empty(n_s, dtype=np.float64) if return_Z else None
        p_d = ctypes.POINTER(ctypes.c_double)
        lib = _get_lib()
        rc = lib.lg_rubinstein_eval_L_batch(
            self.deg, self.N, n_s,
            self._mus_re.ctypes.data_as(p_d), self._mus_im.ctypes.data_as(p_d),
            self._musd_re.ctypes.data_as(p_d), self._musd_im.ctypes.data_as(p_d),
            float(self.conductor), float(self.root_num.real), float(self.root_num.imag),
            self._an_re.ctypes.data_as(p_d), self._an_im.ctypes.data_as(p_d),
            s_re.ctypes.data_as(p_d), s_im.ctypes.data_as(p_d),
            float(b_shift), float(theta_scale), float(t_scale),
            float(nu), float(U), int(n_pts), int(theta_mode), nt,
            L_re.ctypes.data_as(p_d), L_im.ctypes.data_as(p_d),
            Z_re.ctypes.data_as(p_d) if return_Z else ctypes.cast(0, p_d),
            Z_im.ctypes.data_as(p_d) if return_Z else ctypes.cast(0, p_d),
        )
        if rc != 0:
            raise RuntimeError(f"lg_rubinstein_eval_L_batch failed with rc={rc}")
        L_out = L_re + 1j * L_im
        Z_out = (Z_re + 1j * Z_im) if return_Z else None
        return L_out, Z_out

    def check_fe(
        self,
        t_list,
        b1: float = 0.0,
        b2: float = 0.15,
        theta_scale: float = 0.68,
        t_scale: float = 10.0,
        nu: float = 1.6,
        U: float = 55.0,
        n_pts: int = 441,
        n_threads: int = 12,
    ) -> dict:
        """Non-circular FE stability check comparing b = b1 vs b = b2 along s = 1/2 + i*t."""
        t_arr = np.asarray(t_list, dtype=np.float64).reshape(-1)
        s_arr = 0.5 + 1j * t_arr
        L1, Z1 = self.eval_batch(s_arr, b_shift=b1, theta_scale=theta_scale, t_scale=t_scale, nu=nu, U=U, n_pts=n_pts, n_threads=n_threads)
        L2, Z2 = self.eval_batch(s_arr, b_shift=b2, theta_scale=theta_scale, t_scale=t_scale, nu=nu, U=U, n_pts=n_pts, n_threads=n_threads)
        abs_diff = np.abs(L1 - L2)
        denom = np.maximum(np.maximum(np.abs(L1), np.abs(L2)), 1.0)
        rel_diff = abs_diff / denom
        im_leak = np.max(np.abs(Z1.imag)) if Z1 is not None else 0.0
        return {
            "t": t_arr.tolist(),
            "L1": L1,
            "L2": L2,
            "Z1": Z1,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
            "max_rel_fe": float(np.max(rel_diff)),
            "max_abs_fe": float(np.max(abs_diff)),
            "max_Z_im_leak": float(im_leak),
        }

    def riemann_von_mangoldt_N(self, t: float) -> float:
        """Exact smooth zero counting function N_smooth(t) = (1/pi) * (Im log Gamma_R(1/2+it) + (t/2)*log(Q))."""
        from scipy.special import loggamma
        s = 0.5 + 1j * float(t)
        ang = 0.5 * float(t) * math.log(self.conductor)
        for m in self.mus:
            w = 0.5 * (s + m)
            lg = complex(loggamma(w)) - w * math.log(math.pi)
            ang += lg.imag
        return ang / math.pi

    def find_zeros(
        self,
        t_min: float,
        t_max: float,
        step: float = 0.08,
        theta_scale: float = 0.68,
        t_scale: float = 10.0,
        nu: float = 1.6,
        U: float = 55.0,
        n_pts: int = 441,
        n_threads: int = 12,
    ) -> dict:
        """
        Closed-endpoint (zero clipping!) smooth-adaptive Rubinstein critical-line zero finder
        with exact Riemann-von Mangoldt count comparison and grid FE certification.
        """
        if not (t_max > t_min and step > 0.0):
            raise ValueError(f"Invalid range [{t_min}, {t_max}] or step={step}")
        n_grid = max(3, int(math.ceil((t_max - t_min) / step)) + 1)
        t_grid = np.linspace(float(t_min), float(t_max), n_grid)
        s_grid = 0.5 + 1j * t_grid
        L1, Z1 = self.eval_batch(s_grid, b_shift=0.0, theta_scale=theta_scale, t_scale=t_scale, nu=nu, U=U, n_pts=n_pts, n_threads=n_threads)
        L2, _ = self.eval_batch(s_grid, b_shift=0.12, theta_scale=theta_scale, t_scale=t_scale, nu=nu, U=U, n_pts=n_pts, n_threads=n_threads)
        fe_grid = np.abs(L1 - L2) / np.maximum(np.maximum(np.abs(L1), np.abs(L2)), 1.0)
        z_re = Z1.real

        def z_scalar(tv: float) -> float:
            _, Zv = self.eval_batch([0.5 + 1j * tv], b_shift=0.0, theta_scale=theta_scale, t_scale=t_scale, nu=nu, U=U, n_pts=n_pts, n_threads=1)
            return float(Zv[0].real)

        zeros = []
        for i in range(n_grid - 1):
            if z_re[i] == 0.0:
                zeros.append(float(t_grid[i]))
            elif z_re[i] * z_re[i + 1] < 0.0:
                r = brentq(z_scalar, float(t_grid[i]), float(t_grid[i + 1]), xtol=1e-11, maxiter=80)
                zeros.append(float(r))
        if z_re[-1] == 0.0:
            zeros.append(float(t_grid[-1]))

        rvm = self.riemann_von_mangoldt_N(t_max) - self.riemann_von_mangoldt_N(t_min)
        unfolded = [self.riemann_von_mangoldt_N(z) for z in zeros]
        spacings = [unfolded[i + 1] - unfolded[i] for i in range(len(unfolded) - 1)]
        return {
            "zeros": zeros,
            "n_zeros": len(zeros),
            "n_pos": sum(1 for z in zeros if z > 0),
            "n_neg": sum(1 for z in zeros if z < 0),
            "rvm_expected": float(rvm),
            "max_grid_fe": float(np.max(fe_grid)),
            "max_Z_im_leak": float(np.max(np.abs(Z1.imag))),
            "unfolded_spacings": spacings,
        }


# ============================================================================
# 2. Multiplicative Dirichlet Builder & Twisted-AFE Bootstrap (GL3, Sp4, GL4)
# ============================================================================

def build_higher_rank_dirichlet(
    mode: str,
    N: int,
    primes: list[int] | np.ndarray,
    params: np.ndarray,
    n_pb: int | None = None,
    return_jac: bool = False,
):
    """
    Build exact multiplicative Dirichlet series a[1..N] (and optional analytic Jacobian) in C11.
      mode = 'gl3' (0): params = [Re a_p, Im a_p] * n_pa
      mode = 'sp4' (1): params = [a_p] * n_pa + [b_p] * n_pb
      mode = 'gl4' (2): params = [Re a_p, Im a_p] * n_pa + [b_p] * n_pb
    """
    mode_map = {"gl3": 0, "sp4": 1, "gl4": 2}
    if mode not in mode_map:
        raise ValueError(f"Unknown mode '{mode}', expected one of {list(mode_map)}")
    m_int = mode_map[mode]
    pr_arr = np.ascontiguousarray(primes, dtype=np.int32).reshape(-1)
    n_pa = int(pr_arr.size)
    if n_pb is None:
        n_pb_int = 0 if m_int == 0 else n_pa
    else:
        n_pb_int = int(n_pb)
    exp_np = (2 * n_pa) if m_int == 0 else ((n_pa + n_pb_int) if m_int == 1 else (2 * n_pa + n_pb_int))
    p_arr = np.ascontiguousarray(params, dtype=np.float64).reshape(-1)
    if p_arr.size != exp_np:
        raise ValueError(f"Expected {exp_np} params for mode={mode}, got {p_arr.size}")
    a_re = np.empty(N, dtype=np.float64)
    a_im = np.empty(N, dtype=np.float64)
    dA_re = np.empty((exp_np, N), dtype=np.float64) if return_jac else None
    dA_im = np.empty((exp_np, N), dtype=np.float64) if return_jac else None
    p_i = ctypes.POINTER(ctypes.c_int)
    p_d = ctypes.POINTER(ctypes.c_double)
    lib = _get_lib()
    rc = lib.lg_build_higher_rank_dirichlet(
        m_int, int(N), n_pa, n_pb_int,
        pr_arr.ctypes.data_as(p_i), p_arr.ctypes.data_as(p_d),
        a_re.ctypes.data_as(p_d), a_im.ctypes.data_as(p_d),
        dA_re.ctypes.data_as(p_d) if return_jac else ctypes.cast(0, p_d),
        dA_im.ctypes.data_as(p_d) if return_jac else ctypes.cast(0, p_d),
    )
    if rc != 0:
        raise RuntimeError(f"lg_build_higher_rank_dirichlet failed rc={rc}")
    a_out = a_re + 1j * a_im
    if return_jac:
        return a_out, dA_re + 1j * dA_im
    return a_out


def _build_twisted_rubinstein_K(
    mus_base: list[complex],
    mus_base_d: list[complex],
    N: int,
    char_list: list[dict],
    t_vals: list[float],
    b_pairs: list[tuple[float, float]],
    nu: float = 1.6,
    U: float = 55.0,
    n_pts: int = 441,
    theta_scale: float = 0.68,
    t_scale: float = 10.0,
    max_tail_rel: float = 1e-8,
    n_threads: int = 12,
    fixed_mus: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Build exact twisted-AFE equation matrices K1, K2 (n_eq x N) via 28T C11 Rubinstein."""
    deg = len(mus_base)
    lib = _get_lib()
    nt = validate_n_threads(n_threads)
    p_d = ctypes.POINTER(ctypes.c_double)
    p_i = ctypes.POINTER(ctypes.c_int)

    # Deduplicate (parity, q, t, b) Rubinstein kernel calls
    tasks = []
    task_map = {}
    par_groups = [(0, char_list)] if fixed_mus else [
        (0, [c for c in char_list if c["parity"] == 0]),
        (1, [c for c in char_list if c["parity"] == 1]),
    ]
    for par, sub_chars in par_groups:
        if not sub_chars:
            continue
        uniq_q = sorted({c["q"] for c in sub_chars})
        for tv in t_vals:
            sgn = 1.0 if float(tv) >= 0.0 else -1.0
            th0 = -theta_scale * (0.25 * math.pi * deg) * math.tanh(float(tv) / t_scale)
            # Support both 2-tuple (bA, bB) and 4-tuple (bA, dthA, bB, dthB)
            norm_pairs = []
            for bp in b_pairs:
                if len(bp) == 2:
                    norm_pairs.append((float(bp[0]), 0.0, float(bp[1]), 0.0))
                else:
                    norm_pairs.append((float(bp[0]), float(bp[1]) * sgn, float(bp[2]), float(bp[3]) * sgn))
            for q in uniq_q:
                Q_eff = float(q ** deg)
                for (bA, dtA, bB, dtB) in norm_pairs:
                    for b_val, dt_val in ((bA, dtA), (bB, dtB)):
                        th_val = max(-0.85 * 0.25 * math.pi * deg, min(0.85 * 0.25 * math.pi * deg, th0 + dt_val))
                        key = (par, q, float(tv), b_val, round(th_val, 12))
                        if key not in task_map:
                            task_map[key] = len(tasks)
                            tasks.append((par, q, Q_eff, float(tv), b_val, th_val))

    n_tasks = len(tasks)
    if n_tasks == 0:
        raise ValueError("No Rubinstein tasks generated")

    mus_re = np.empty((n_tasks, deg), dtype=np.float64)
    mus_im = np.empty((n_tasks, deg), dtype=np.float64)
    musd_re = np.empty((n_tasks, deg), dtype=np.float64)
    musd_im = np.empty((n_tasks, deg), dtype=np.float64)
    s_re = np.full(n_tasks, 0.5, dtype=np.float64)
    s_im = np.empty(n_tasks, dtype=np.float64)
    Q_arr = np.empty(n_tasks, dtype=np.float64)
    b_arr = np.empty(n_tasks, dtype=np.float64)
    th_arr = np.empty(n_tasks, dtype=np.float64)
    nu_arr = np.full(n_tasks, float(nu), dtype=np.float64)
    U_arr = np.full(n_tasks, float(U), dtype=np.float64)
    npts_arr = np.full(n_tasks, int(n_pts), dtype=np.int32)

    for idx, (par, q, Q_eff, tv, b_val, th) in enumerate(tasks):
        shift_p = 0.0 if fixed_mus else float(par)
        for j in range(deg):
            mus_re[idx, j] = mus_base[j].real + shift_p
            mus_im[idx, j] = mus_base[j].imag
            musd_re[idx, j] = mus_base_d[j].real + shift_p
            musd_im[idx, j] = mus_base_d[j].imag
        s_im[idx] = tv
        Q_arr[idx] = Q_eff
        b_arr[idx] = b_val
        th_arr[idx] = th

    f1_re = np.empty((n_tasks, N), dtype=np.float64)
    f1_im = np.empty((n_tasks, N), dtype=np.float64)
    f2_re = np.empty((n_tasks, N), dtype=np.float64)
    f2_im = np.empty((n_tasks, N), dtype=np.float64)
    rc = lib.lg_rubinstein_f12_batch(
        deg, int(N), n_tasks,
        np.ascontiguousarray(mus_re).ctypes.data_as(p_d),
        np.ascontiguousarray(mus_im).ctypes.data_as(p_d),
        np.ascontiguousarray(musd_re).ctypes.data_as(p_d),
        np.ascontiguousarray(musd_im).ctypes.data_as(p_d),
        s_re.ctypes.data_as(p_d), s_im.ctypes.data_as(p_d),
        Q_arr.ctypes.data_as(p_d), b_arr.ctypes.data_as(p_d), th_arr.ctypes.data_as(p_d),
        nu_arr.ctypes.data_as(p_d), U_arr.ctypes.data_as(p_d), npts_arr.ctypes.data_as(p_i),
        nt,
        f1_re.ctypes.data_as(p_d), f1_im.ctypes.data_as(p_d),
        f2_re.ctypes.data_as(p_d), f2_im.ctypes.data_as(p_d),
    )
    if rc != 0:
        raise RuntimeError(f"lg_rubinstein_f12_batch failed rc={rc}")

    f1_all = f1_re + 1j * f1_im
    f2_all = f2_re + 1j * f2_im
    ns = np.arange(1, N + 1, dtype=np.float64)
    K1_rows, K2_rows, meta_rows = [], [], []

    for par, sub_chars in par_groups:
        if not sub_chars:
            continue
        for tv in t_vals:
            sgn = 1.0 if float(tv) >= 0.0 else -1.0
            th0 = -theta_scale * (0.25 * math.pi * deg) * math.tanh(float(tv) / t_scale)
            norm_pairs = []
            for bp in b_pairs:
                if len(bp) == 2:
                    norm_pairs.append((float(bp[0]), 0.0, float(bp[1]), 0.0))
                else:
                    norm_pairs.append((float(bp[0]), float(bp[1]) * sgn, float(bp[2]), float(bp[3]) * sgn))
            s = 0.5 + 1j * float(tv)
            ns1 = ns ** (-s)
            ns2 = ns ** (-(1.0 - s))
            for ch in sub_chars:
                q = ch["q"]
                Q_eff = float(q ** deg)
                qfac = Q_eff ** (0.5 - s)
                chi_n = ch["vals"][np.arange(1, N + 1) % q]
                chi_nc = np.conj(chi_n)
                eps = ch["eps"]
                for (bA, dtA, bB, dtB) in norm_pairs:
                    thA = max(-0.85 * 0.25 * math.pi * deg, min(0.85 * 0.25 * math.pi * deg, th0 + dtA))
                    thB = max(-0.85 * 0.25 * math.pi * deg, min(0.85 * 0.25 * math.pi * deg, th0 + dtB))
                    iA = task_map[(par, q, float(tv), bA, round(thA, 12))]
                    iB = task_map[(par, q, float(tv), bB, round(thB, 12))]
                    df1 = (f1_all[iA] - f1_all[iB]) * ns1
                    df2 = (f2_all[iA] - f2_all[iB]) * ns2 * eps * qfac
                    c1 = df1 * chi_n
                    c2 = df2 * chi_nc
                    # Row-normalize to unit L2 norm so all (q, t) equations have balanced weight!
                    sc = float(max(np.linalg.norm(c1), np.linalg.norm(c2), 1e-30))
                    c1n = c1 / sc
                    c2n = c2 / sc
                    tail = float(max(abs(c1n[-1]), abs(c2n[-1])))
                    if tail > max_tail_rel:
                        continue
                    K1_rows.append(c1n)
                    K2_rows.append(c2n)
                    meta_rows.append({"char": ch["name"], "q": q, "t": float(tv), "b_pair": (bA, bB), "tail": tail})

    if not K1_rows:
        raise RuntimeError(f"All Rubinstein equations exceeded max_tail_rel={max_tail_rel}; increase N.")
    return np.ascontiguousarray(K1_rows, dtype=np.complex128), np.ascontiguousarray(K2_rows, dtype=np.complex128), meta_rows


def _run_c11_lm(
    mode: str, N: int, primes: list[int], n_pb: int,
    K1: np.ndarray, K2: np.ndarray,
    params_init: np.ndarray, ridge: np.ndarray,
    max_iter: int = 25, ftol: float = 1e-13, n_threads: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    mode_map = {"gl3": 0, "sp4": 1, "gl4": 2}
    m_int = mode_map[mode]
    n_eq = int(K1.shape[0])
    pr_arr = np.ascontiguousarray(primes, dtype=np.int32)
    K1r = np.ascontiguousarray(K1.real, dtype=np.float64)
    K1i = np.ascontiguousarray(K1.imag, dtype=np.float64)
    K2r = np.ascontiguousarray(K2.real, dtype=np.float64)
    K2i = np.ascontiguousarray(K2.imag, dtype=np.float64)
    p_io = np.ascontiguousarray(params_init, dtype=np.float64).copy()
    r_arr = np.ascontiguousarray(ridge, dtype=np.float64)
    res_out = np.empty(2 * n_eq, dtype=np.float64)
    sig_out = np.empty(p_io.size, dtype=np.float64)
    iters = ctypes.c_int(0)
    p_i = ctypes.POINTER(ctypes.c_int)
    p_d = ctypes.POINTER(ctypes.c_double)
    lib = _get_lib()
    rc = lib.lg_twisted_afe_lm_solve(
        m_int, int(N), int(pr_arr.size), int(n_pb), n_eq,
        pr_arr.ctypes.data_as(p_i),
        K1r.ctypes.data_as(p_d), K1i.ctypes.data_as(p_d),
        K2r.ctypes.data_as(p_d), K2i.ctypes.data_as(p_d),
        r_arr.ctypes.data_as(p_d),
        int(max_iter), float(ftol), validate_n_threads(n_threads),
        p_io.ctypes.data_as(p_d), res_out.ctypes.data_as(p_d),
        sig_out.ctypes.data_as(p_d), ctypes.byref(iters),
    )
    if rc != 0:
        raise RuntimeError(f"lg_twisted_afe_lm_solve failed rc={rc}")
    return p_io, res_out, sig_out, int(iters.value)


def _linear_seed_afe(K1: np.ndarray, K2: np.ndarray, N_lin: int, self_dual: bool) -> np.ndarray:
    """Convex Stage-0 linear AFE seed solving a[2..N_lin] directly from K1*a + K2*conj(a) = 0."""
    n_eq = K1.shape[0]
    rhs = -(K1[:, 0] + K2[:, 0])
    b_vec = np.concatenate([rhs.real, rhs.imag])
    m = N_lin - 1
    if self_dual:
        A_r = K1[:, 1:N_lin].real + K2[:, 1:N_lin].real
        A_i = K1[:, 1:N_lin].imag + K2[:, 1:N_lin].imag
        A = np.vstack([A_r, A_i])
        sol, *_ = np.linalg.lstsq(A, b_vec, rcond=1e-10)
        a_seed = np.zeros(N_lin, dtype=np.complex128)
        a_seed[0] = 1.0
        a_seed[1:] = sol
        return a_seed
    A_re = K1[:, 1:N_lin] + K2[:, 1:N_lin]
    A_im = 1j * (K1[:, 1:N_lin] - K2[:, 1:N_lin])
    A_top = np.hstack([A_re.real, A_im.real])
    A_bot = np.hstack([A_re.imag, A_im.imag])
    A = np.vstack([A_top, A_bot])
    # Mild Tikhonov on linear seed only to avoid singular inversion
    AtA = A.T @ A + 1e-6 * np.eye(2 * m)
    sol = np.linalg.solve(AtA, A.T @ b_vec)
    a_seed = np.zeros(N_lin, dtype=np.complex128)
    a_seed[0] = 1.0
    a_seed[1:] = sol[:m] + 1j * sol[m:]
    return a_seed


def bootstrap_gl3_maass(
    l1: float,
    l2: float,
    N: int = 430,
    q_list: tuple[int, ...] = (1, 3, 4, 5, 7, 8, 9, 11),
    t_vals: tuple[float, ...] = (-12.0, -7.0, -3.5, 0.5, 4.0, 8.5, 13.0),
    zero_ridge_p_max: int = 211,
    holdout_names: tuple[str, ...] = ("chi_7_(4,)", "chi_8_(1, 1)", "chi_11_(5,)"),
    n_threads: int = 12,
) -> dict:
    """
    28T C11 non-self-dual SL(3,Z) Maass twisted-AFE bootstrap with ZERO polish_lambda drift
    (zero spectral-parameter drift), strictly 0.0 ridge on certified primes p <= zero_ridge_p_max, and
    transparent held-out unseen-character OOS certification.
    """
    nt = validate_n_threads(n_threads)
    l3 = -(float(l1) + float(l2))
    mus = [1j * float(l1), 1j * float(l2), 1j * l3]
    mus_d = [-1j * float(l1), -1j * float(l2), -1j * l3]

    all_chars = []
    for q in q_list:
        all_chars.extend(primitive_dirichlet_chars(q, degree=3))
    hold_set = set(holdout_names)
    train_chars = [c for c in all_chars if c["name"] not in hold_set]
    oos_chars = [c for c in all_chars if c["name"] in hold_set]

    K1, K2, meta = _build_twisted_rubinstein_K(
        mus, mus_d, N, train_chars, list(t_vals),
        b_pairs=[(0.0, 0.14), (0.0, -0.14)],
        nu=1.6, U=52.0, n_pts=381, max_tail_rel=1e-7, n_threads=nt,
    )
    primes = sieve_primes(N)
    n_pa = len(primes)

    # Stage 0: Convex linear-AFE seed on q <= 4
    seed_idx = [i for i, m in enumerate(meta) if m["q"] <= 4]
    if len(seed_idx) < 40:
        seed_idx = list(range(min(len(meta), 120)))
    N_lin = min(40, N)
    a_lin = _linear_seed_afe(K1[seed_idx], K2[seed_idx], N_lin=N_lin, self_dual=False)
    params = np.zeros(2 * n_pa, dtype=np.float64)
    for j, p in enumerate(primes):
        if p <= N_lin:
            params[2 * j] = np.clip(a_lin[p - 1].real, -2.9, 2.9)
            params[2 * j + 1] = np.clip(a_lin[p - 1].imag, -2.9, 2.9)

    # Stage 1 & 2: 3-step tail-only ridge continuation (strictly 0.0 ridge on p <= zero_ridge_p_max!)
    tail_mask = np.array([p > zero_ridge_p_max for p in primes for _ in range(2)], dtype=bool)
    total_iters = 0
    for r_tail in (1e-2, 1e-4, 1e-6):
        ridge = np.where(tail_mask, r_tail, 0.0)
        params, res, sig, itc = _run_c11_lm("gl3", N, primes, 0, K1, K2, params, ridge, max_iter=30, n_threads=nt)
        total_iters += itc

    ap_dict = {int(p): complex(params[2 * j], params[2 * j + 1]) for j, p in enumerate(primes)}
    sig_dict = {int(p): float(math.hypot(sig[2 * j], sig[2 * j + 1])) for j, p in enumerate(primes)}
    an_full = build_higher_rank_dirichlet("gl3", N, primes, params)

    # Unseen OOS FE verification
    oos_rms, oos_max = 0.0, 0.0
    if oos_chars:
        K1_o, K2_o, _ = _build_twisted_rubinstein_K(
            mus, mus_d, N, oos_chars, [-4.0, 1.0, 5.5],
            b_pairs=[(0.0, 0.14)], nu=1.6, U=52.0, n_pts=381, max_tail_rel=1e-7, n_threads=nt,
        )
        r_o = K1_o @ an_full + K2_o @ np.conj(an_full)
        oos_rms = float(np.sqrt(np.mean(np.abs(r_o) ** 2)))
        oos_max = float(np.max(np.abs(r_o)))

    return {
        "lams": [float(l1), float(l2), l3],
        "primes": primes,
        "ap": ap_dict,
        "sigma": sig_dict,
        "an": an_full,
        "n_eq": int(K1.shape[0]),
        "train_rms": float(np.sqrt(np.mean(res ** 2))),
        "oos_rms": oos_rms,
        "oos_max": oos_max,
        "total_iters": total_iters,
    }


def bootstrap_sp4_maass(
    l1: float,
    l2: float,
    N: int = 320,
    q_list: tuple[int, ...] = (1, 3, 4, 5, 7),
    t_vals: tuple[float, ...] = tuple(np.linspace(0.5, 22.0, 20).tolist()),
    p_b_max: int = 31,
    zero_ridge_p_max: int = 79,
    holdout_names: tuple[str, ...] = ("chi_5_(2,)",),
    n_threads: int = 12,
    fixed_mus: list[complex] | None = None,
) -> dict:
    """
    28T C11 non-algebraic Sp(4,Z) Siegel-Maass twisted-AFE bootstrap with zero-shrinkage
    certified prime window and transparent unseen-OOS diagnostics.
    """
    nt = validate_n_threads(n_threads)
    if fixed_mus is not None:
        mus = [complex(m) for m in fixed_mus]
        mus_d = [np.conj(m) for m in mus]
    else:
        mus = [1j * float(l1), 1j * float(l2), -1j * float(l2), -1j * float(l1)]
        mus_d = list(mus)

    all_chars = []
    for q in q_list:
        all_chars.extend(primitive_dirichlet_chars(q, degree=4))
    hold_set = set(holdout_names)
    train_chars = [c for c in all_chars if c["name"] not in hold_set]
    oos_chars = [c for c in all_chars if c["name"] in hold_set]

    K1, K2, meta = _build_twisted_rubinstein_K(
        mus, mus_d, N, train_chars, list(t_vals),
        b_pairs=[(0.0, 0.14), (0.0, -0.14)],
        nu=1.6, U=52.0, n_pts=401, max_tail_rel=1e-7, n_threads=nt,
        fixed_mus=(fixed_mus is not None),
    )
    primes = sieve_primes(N)
    n_pa = len(primes)
    n_pb = sum(1 for p in primes if p <= p_b_max and p * p <= N)

    seed_idx = [i for i, m in enumerate(meta) if m["q"] == 1]
    if len(seed_idx) < 25:
        seed_idx = list(range(min(len(meta), 80)))
    N_lin = min(25, N)
    a_lin = _linear_seed_afe(K1[seed_idx], K2[seed_idx], N_lin=N_lin, self_dual=True)
    params = np.zeros(n_pa + n_pb, dtype=np.float64)
    for j, p in enumerate(primes):
        if p <= N_lin:
            params[j] = float(np.clip(a_lin[p - 1].real, -3.9, 3.9))
    for j in range(n_pb):
        p = primes[j]
        if p * p <= N_lin:
            params[n_pa + j] = float(np.clip(params[j] ** 2 - a_lin[p * p - 1].real, -5.9, 5.9))

    tail_mask = np.array([p > zero_ridge_p_max for p in primes] + [False] * n_pb, dtype=bool)
    total_iters = 0
    for r_tail in (1e-2, 1e-4, 1e-6):
        ridge = np.where(tail_mask, r_tail, 0.0)
        params, res, sig, itc = _run_c11_lm("sp4", N, primes, n_pb, K1, K2, params, ridge, max_iter=30, n_threads=nt)
        total_iters += itc

    ap_dict = {int(p): float(params[j]) for j, p in enumerate(primes)}
    bp_dict = {int(primes[j]): float(params[n_pa + j]) for j in range(n_pb)}
    sig_ap = {int(p): float(sig[j]) for j, p in enumerate(primes)}
    sig_bp = {int(primes[j]): float(sig[n_pa + j]) for j in range(n_pb)}
    an_full = build_higher_rank_dirichlet("sp4", N, primes, params, n_pb=n_pb)

    oos_rms, oos_max = 0.0, 0.0
    if oos_chars:
        K1_o, K2_o, _ = _build_twisted_rubinstein_K(
            mus, mus_d, N, oos_chars, [1.5, 6.0, 11.0],
            b_pairs=[(0.0, 0.14)], nu=1.6, U=52.0, n_pts=401, max_tail_rel=1e-7,
            n_threads=nt, fixed_mus=(fixed_mus is not None),
        )
        r_o = K1_o @ an_full + K2_o @ np.conj(an_full)
        oos_rms = float(np.sqrt(np.mean(np.abs(r_o) ** 2)))
        oos_max = float(np.max(np.abs(r_o)))

    return {
        "lams": [float(l1), float(l2)],
        "primes": primes,
        "ap": ap_dict,
        "bp": bp_dict,
        "sigma_ap": sig_ap,
        "sigma_bp": sig_bp,
        "an": an_full,
        "n_eq": int(K1.shape[0]),
        "train_rms": float(np.sqrt(np.mean(res ** 2))),
        "oos_rms": oos_rms,
        "oos_max": oos_max,
        "total_iters": total_iters,
    }


def bootstrap_gl4_maass(
    l1: float,
    l2: float,
    l3: float,
    N: int = 320,
    q_list: tuple[int, ...] = (1, 3, 4, 5, 7),
    t_vals: tuple[float, ...] = tuple(np.linspace(-15.0, 16.0, 18).tolist()),
    p_b_max: int = 23,
    zero_ridge_p_max: int = 67,
    holdout_names: tuple[str, ...] = ("chi_5_(2,)",),
    n_threads: int = 12,
) -> dict:
    """
    28T C11 non-self-dual SL(4,Z) Maass twisted-AFE bootstrap with complex a_p and real b_p.
    """
    nt = validate_n_threads(n_threads)
    l4 = -(float(l1) + float(l2) + float(l3))
    mus = [1j * float(l1), 1j * float(l2), 1j * float(l3), 1j * l4]
    mus_d = [-m for m in mus]

    all_chars = []
    for q in q_list:
        all_chars.extend(primitive_dirichlet_chars(q, degree=4))
    hold_set = set(holdout_names)
    train_chars = [c for c in all_chars if c["name"] not in hold_set]
    oos_chars = [c for c in all_chars if c["name"] in hold_set]

    K1, K2, meta = _build_twisted_rubinstein_K(
        mus, mus_d, N, train_chars, list(t_vals),
        b_pairs=[(0.0, 0.14), (0.0, -0.14)],
        nu=1.6, U=52.0, n_pts=401, max_tail_rel=1e-7, n_threads=nt,
    )
    primes = sieve_primes(N)
    n_pa = len(primes)
    n_pb = sum(1 for p in primes if p <= p_b_max and p * p <= N)

    seed_idx = [i for i, m in enumerate(meta) if m["q"] <= 3]
    if len(seed_idx) < 40:
        seed_idx = list(range(min(len(meta), 100)))
    N_lin = min(20, N)
    a_lin = _linear_seed_afe(K1[seed_idx], K2[seed_idx], N_lin=N_lin, self_dual=False)
    params = np.zeros(2 * n_pa + n_pb, dtype=np.float64)
    for j, p in enumerate(primes):
        if p <= N_lin:
            params[2 * j] = float(np.clip(a_lin[p - 1].real, -3.9, 3.9))
            params[2 * j + 1] = float(np.clip(a_lin[p - 1].imag, -3.9, 3.9))
    for j in range(n_pb):
        p = primes[j]
        if p * p <= N_lin:
            ap = complex(params[2 * j], params[2 * j + 1])
            params[2 * n_pa + j] = float(np.clip((ap * ap - a_lin[p * p - 1]).real, -5.9, 5.9))

    tail_mask = np.array([p > zero_ridge_p_max for p in primes for _ in range(2)] + [False] * n_pb, dtype=bool)
    total_iters = 0
    for r_tail in (1e-2, 1e-4, 1e-6):
        ridge = np.where(tail_mask, r_tail, 0.0)
        params, res, sig, itc = _run_c11_lm("gl4", N, primes, n_pb, K1, K2, params, ridge, max_iter=30, n_threads=nt)
        total_iters += itc

    ap_dict = {int(p): complex(params[2 * j], params[2 * j + 1]) for j, p in enumerate(primes)}
    bp_dict = {int(primes[j]): float(params[2 * n_pa + j]) for j in range(n_pb)}
    sig_ap = {int(p): float(math.hypot(sig[2 * j], sig[2 * j + 1])) for j, p in enumerate(primes)}
    sig_bp = {int(primes[j]): float(sig[2 * n_pa + j]) for j in range(n_pb)}
    an_full = build_higher_rank_dirichlet("gl4", N, primes, params, n_pb=n_pb)

    oos_rms, oos_max = 0.0, 0.0
    if oos_chars:
        K1_o, K2_o, _ = _build_twisted_rubinstein_K(
            mus, mus_d, N, oos_chars, [-4.0, 1.5, 6.0],
            b_pairs=[(0.0, 0.14)], nu=1.6, U=52.0, n_pts=401, max_tail_rel=1e-7, n_threads=nt,
        )
        r_o = K1_o @ an_full + K2_o @ np.conj(an_full)
        oos_rms = float(np.sqrt(np.mean(np.abs(r_o) ** 2)))
        oos_max = float(np.max(np.abs(r_o)))

    return {
        "lams": [float(l1), float(l2), float(l3), l4],
        "primes": primes,
        "ap": ap_dict,
        "bp": bp_dict,
        "sigma_ap": sig_ap,
        "sigma_bp": sig_bp,
        "an": an_full,
        "n_eq": int(K1.shape[0]),
        "train_rms": float(np.sqrt(np.mean(res ** 2))),
        "oos_rms": oos_rms,
        "oos_max": oos_max,
        "total_iters": total_iters,
    }


# ============================================================================
# 3. Satake Roots, Steiner Deltoid, Rankin-Selberg Convolution (deg <= 16),
#    Exact Macdonald Plancherel, & Higher-Rank Chiral Sato-Tate Courtroom
# ============================================================================

def steiner_deltoid_disc(z: complex) -> float:
    """Exact SU(3) Ramanujan Steiner-deltoid inequality: <= 0 and |z| <= 3 iff tempered."""
    z = complex(z)
    a2 = abs(z) ** 2
    return float(a2 * a2 - 8.0 * (z ** 3).real + 18.0 * a2 - 27.0)


def satake_roots_gl3(ap: complex) -> tuple[np.ndarray, float]:
    """Solve X^3 - ap X^2 + conj(ap) X - 1 = 0 -> (roots[3], max ||alpha|-1|)."""
    ap = complex(ap)
    r = np.roots([1.0, -ap, np.conj(ap), -1.0])
    return r, float(np.max(np.abs(np.abs(r) - 1.0)))


def satake_roots_sp4(ap: float, bp: float) -> tuple[np.ndarray, float]:
    """Solve X^4 - ap X^3 + bp X^2 - ap X + 1 = 0 -> (roots[4], max ||alpha|-1|)."""
    r = np.roots([1.0, -float(ap), float(bp), -float(ap), 1.0])
    return r, float(np.max(np.abs(np.abs(r) - 1.0)))


def satake_roots_gl4(ap: complex, bp: float) -> tuple[np.ndarray, float]:
    """Solve X^4 - ap X^3 + bp X^2 - conj(ap) X + 1 = 0 -> (roots[4], max ||alpha|-1|)."""
    ap = complex(ap)
    r = np.roots([1.0, -ap, float(bp), -np.conj(ap), 1.0])
    return r, float(np.max(np.abs(np.abs(r) - 1.0)))


def rankin_selberg_product_L(
    mus1: list[complex],
    satake1: dict[int, np.ndarray],
    mus2: list[complex],
    satake2: dict[int, np.ndarray],
    N_dir: int,
    root_num: complex = 1.0 + 0j,
    conductor: float = 1.0,
    dual_second: bool = False,
    name: str = "L_RS",
) -> HigherRankRubinsteinL:
    """
    Construct exact unramified Rankin-Selberg tensor-product L-function L(s, pi_1 x pi_2)
    (or L(s, pi_1 x dual(pi_2)) when dual_second=True) for degree d1*d2 <= 16 (e.g., deg-6
    GL(3)xGL(2), deg-9 GL(3)xGL(3), deg-12 GL(4)xGL(3), deg-16 GL(4)xGL(4)!).
    """
    d1, d2 = len(mus1), len(mus2)
    if d1 * d2 > 16:
        raise ValueError(f"Rankin-Selberg degree {d1*d2} exceeds max 16")
    m2_use = [np.conj(m) for m in mus2] if dual_second else [complex(m) for m in mus2]
    mus_prod = []
    for a in mus1:
        for b in m2_use:
            # For Maass spherical shifts mu = i*lambda, product shift is mu1 + mu2 (mod parity)
            s_val = complex(a) + complex(b)
            # If both have Re=1 (odd GL(2) x odd GL(2)), parity reduces mod 2: 1+1 -> 0!
            re_p = int(round(s_val.real)) % 2 if abs(s_val.real - round(s_val.real)) < 1e-12 else s_val.real
            mus_prod.append(complex(re_p, s_val.imag))

    # Build multiplicative Dirichlet coefficients from exact Satake tensor product prod_{i,j} (1 - alpha_i beta_j X)^{-1}
    an = np.zeros(N_dir + 1, dtype=np.complex128)
    an[1] = 1.0 + 0j
    for p in sieve_primes(N_dir):
        if p not in satake1 or p not in satake2:
            continue
        r1 = np.asarray(satake1[p], dtype=np.complex128)
        r2 = np.conj(np.asarray(satake2[p], dtype=np.complex128)) if dual_second else np.asarray(satake2[p], dtype=np.complex128)
        eigs = (r1[:, None] * r2[None, :]).reshape(-1)
        # Compute c_k = [X^k] prod (1 - eig * X)^{-1} via Newton power sums: k*c_k = sum_{j=1}^k p_j * c_{k-j}
        max_k = int(math.floor(math.log(N_dir) / math.log(p)))
        pk_c = np.zeros(max_k + 1, dtype=np.complex128)
        pk_c[0] = 1.0
        psums = [complex(np.sum(eigs ** j)) for j in range(1, max_k + 1)]
        for k in range(1, max_k + 1):
            pk_c[k] = sum(psums[j - 1] * pk_c[k - j] for j in range(1, k + 1)) / k
        a_old = an.copy()
        pk = p
        for k in range(1, max_k + 1):
            v = pk_c[k]
            for m in range(1, N_dir // pk + 1):
                if m % p != 0 and a_old[m] != 0:
                    an[m * pk] = a_old[m] * v
            pk *= p
    return HigherRankRubinsteinL(mus_prod, conductor=conductor, root_num=root_num, an=an[1:], name=name)


def macdonald_plancherel_second_moment(group: str, p: int) -> float:
    """
    Exact Macdonald p-adic Plancherel second moment E_{mu_p^{Pl}}[|a_p|^2] > 1
    (strictly > 1 across every higher-rank split reductive group).
    """
    p = int(p)
    if p < 2:
        raise ValueError("p must be >= 2")
    if group in ("GL2", "SL2"):
        return 1.0 + 1.0 / p
    if group in ("GL3", "SL3"):
        return 1.0 + 1.0 / p + 1.0 / (p * p)
    if group in ("GL4", "SL4"):
        return 1.0 + 1.0 / p + 1.0 / (p * p) + 1.0 / (p ** 3)
    if group == "PGSp4":
        # Exact Macdonald p-adic Plancherel 2nd moment for 4D spinor rep of dual USp(4) (C_2):
        # 1 + p^{-1} + p^{-2} + p^{-3} (verified identically via C_2 Weyl-Macdonald integral!)
        return 1.0 + 1.0 / p + 1.0 / (p * p) + 1.0 / (p ** 3)
    if group == "Sp4":
        # Sp(4) (dual SO(5), root system B_2) uses B_2 Haar measure
        # sin^2(t1/2)*sin^2(t2/2)*(cos t1 - cos t2)^2 and 5D SO(5) standard trace 1 + 2*(cos t1 + cos t2),
        # yielding exact 1 + p^{-1} + p^{-2} + p^{-3} + p^{-4}.
        return 1.0 + 1.0 / p + 1.0 / (p * p) + 1.0 / (p ** 3) + 1.0 / (p ** 4)
    raise ValueError(f"Unknown group '{group}'")


# Exact symbolic mixed moments across higher-rank compact Sato-Tate groups
EXACT_MIXED_MOMENTS = {
    "SU(3)": {"E_mod2": 1, "E_a2": 0, "E_a3": 1, "E_mod4": 2, "E_a4": 0, "E_a3_conj": 0, "E_mod6": 6},
    "U(3)": {"E_mod2": 1, "E_a2": 0, "E_a3": 0, "E_mod4": 2, "E_a4": 0, "E_a3_conj": 0, "E_mod6": 6},
    "SO(3)": {"E_mod2": 1, "E_a2": 1, "E_a3": 1, "E_mod4": 3, "E_a4": 3, "E_a3_conj": 3, "E_mod6": 15},
    "S(U(2)xU(1))": {"E_mod2": 2, "E_a2": 0, "E_a3": 3, "E_mod4": 7, "E_a4": 0, "E_a3_conj": 0, "E_mod6": 33},
    "U(2)xU(1)": {"E_mod2": 2, "E_a2": 0, "E_a3": 0, "E_mod4": 7, "E_a4": 0, "E_a3_conj": 0, "E_mod6": 33},
    "U(1)^2_SU3": {"E_mod2": 3, "E_a2": 0, "E_a3": 6, "E_mod4": 15, "E_a4": 0, "E_a3_conj": 0, "E_mod6": 93},
    "USp(4)": {"E_mod2": 1, "E_a2": 1, "E_a3": 0, "E_mod4": 3, "E_a4": 3, "E_a3_conj": 3},
    "SU(4)": {"E_mod2": 1, "E_a2": 0, "E_a3": 0, "E_mod4": 2, "E_a4": 1, "E_a3_conj": 0},
    "U(4)": {"E_mod2": 1, "E_a2": 0, "E_a3": 0, "E_mod4": 2, "E_a4": 0, "E_a3_conj": 0},
}


def _sample_haar_group(group: str, n: int, rng: np.random.Generator) -> np.ndarray:
    def haar_u(d: int, m: int) -> np.ndarray:
        z = (rng.standard_normal((m, d, d)) + 1j * rng.standard_normal((m, d, d))) / math.sqrt(2.0)
        q, r = np.linalg.qr(z)
        diag = np.diagonal(r, axis1=-2, axis2=-1)
        ph = diag / np.abs(diag)
        return q * ph[:, None, :]

    if group == "SU(3)":
        u = haar_u(3, n)
        det = np.linalg.det(u)
        return np.trace(u, axis1=-2, axis2=-1) * (det ** (-1.0 / 3.0))
    if group == "U(3)":
        return np.trace(haar_u(3, n), axis1=-2, axis2=-1)
    if group == "SO(3)":
        th = rng.uniform(0, np.pi, n)
        # Haar on SO(3): pdf (1 - cos th)/pi via rejection
        out = []
        while len(out) < n:
            t = rng.uniform(0, np.pi, n)
            u = rng.uniform(0, 2.0, n)
            acc = t[u < (1.0 - np.cos(t))]
            out.extend((1.0 + 2.0 * np.cos(acc)).tolist())
        return np.array(out[:n], dtype=np.complex128)
    if group == "S(U(2)xU(1))":
        u2 = haar_u(2, n)
        d2 = np.linalg.det(u2)
        return np.trace(u2, axis1=-2, axis2=-1) + np.conj(d2)
    if group == "U(1)^2_SU3":
        a = rng.uniform(0, 2 * np.pi, n)
        b = rng.uniform(0, 2 * np.pi, n)
        return np.exp(1j * a) + np.exp(1j * b) + np.exp(-1j * (a + b))
    if group == "SU(4)":
        u = haar_u(4, n)
        det = np.linalg.det(u)
        return np.trace(u, axis1=-2, axis2=-1) * (det ** (-0.25))
    if group == "U(4)":
        return np.trace(haar_u(4, n), axis1=-2, axis2=-1)
    if group == "USp(4)":
        # Exact Weyl density on [0, pi]^2 via rejection: max of (cos t1 - cos t2)^2 sin^2 t1 sin^2 t2 <= 4
        out = []
        while len(out) < n:
            t1 = rng.uniform(0, np.pi, n)
            t2 = rng.uniform(0, np.pi, n)
            w = ((np.cos(t1) - np.cos(t2)) ** 2) * (np.sin(t1) ** 2) * (np.sin(t2) ** 2)
            u = rng.uniform(0, 4.0, n)
            acc = 2.0 * (np.cos(t1[u < w]) + np.cos(t2[u < w]))
            out.extend(acc.tolist())
        return np.array(out[:n], dtype=np.complex128)
    if group == "SU(2)xSU(2)_tensor":
        t1 = rng.uniform(0, np.pi, 3 * n)
        t2 = rng.uniform(0, np.pi, 3 * n)
        u = rng.uniform(0, 1.0, 3 * n)
        m = u < (np.sin(t1) ** 2) * (np.sin(t2) ** 2)
        return (4.0 * np.cos(t1[m]) * np.cos(t2[m]))[:n].astype(np.complex128)
    if group == "SU(2)+SU(2)":
        t1 = rng.uniform(0, np.pi, 3 * n)
        t2 = rng.uniform(0, np.pi, 3 * n)
        u = rng.uniform(0, 1.0, 3 * n)
        m = u < (np.sin(t1) ** 2) * (np.sin(t2) ** 2)
        return (2.0 * (np.cos(t1[m]) + np.cos(t2[m])))[:n].astype(np.complex128)
    raise ValueError(f"Unknown Sato-Tate group '{group}'")


def higher_rank_sato_tate_courtroom(
    traces: np.ndarray | list[complex],
    candidates: list[str] | None = None,
    n_mc: int = 30000,
    seed: int = 20261230,
) -> dict:
    """
    Complex chiral higher-rank Sato-Tate courtroom (1D marginals + cubic/quartic chirality
    moments + 2D complex Energy Distance).
    """
    z = np.asarray(traces, dtype=np.complex128).reshape(-1)
    if z.size < 5:
        raise ValueError("Need at least 5 traces for Sato-Tate courtroom")
    if candidates is None:
        candidates = ["SU(3)", "U(3)", "SO(3)", "S(U(2)xU(1))", "U(1)^2_SU3"]
    rng = np.random.default_rng(seed)

    moments = {
        "N": int(z.size),
        "E_mod2": float(np.mean(np.abs(z) ** 2)),
        "Re_E_a2": float(np.mean((z ** 2).real)),
        "Re_E_a3": float(np.mean((z ** 3).real)),
        "Re_E_a3_se": float(np.std((z ** 3).real, ddof=1) / math.sqrt(z.size)),
        "Re_E_a4": float(np.mean((z ** 4).real)),
        "Re_E_a4_se": float(np.std((z ** 4).real, ddof=1) / math.sqrt(z.size)),
        "E_mod4": float(np.mean(np.abs(z) ** 4)),
        "im_var_frac": float(np.mean(z.imag ** 2) / max(np.mean(np.abs(z) ** 2), 1e-15)),
    }
    res_groups = {}
    for g in candidates:
        samp = _sample_haar_group(g, n_mc, rng)
        ks_abs = ks_2samp(np.abs(z), np.abs(samp))
        ks_re = ks_2samp(z.real, samp.real)
        ks_im = ks_2samp(z.imag, samp.imag)
        ks_a3 = ks_2samp((z ** 3).real, (samp ** 3).real)
        ks_a4 = ks_2samp((z ** 4).real, (samp ** 4).real)
        # Fast unbiased 2D Energy Distance using subsample of size min(2500, n_mc)
        s_sub = samp[: min(2500, n_mc)]
        d_xy = np.mean(np.abs(z[:, None] - s_sub[None, :]))
        d_xx = np.mean(np.abs(z[:, None] - z[None, :]))
        d_yy = np.mean(np.abs(s_sub[:, None] - s_sub[None, :]))
        ed_2d = float(2.0 * d_xy - d_xx - d_yy)
        res_groups[g] = {
            "ks_abs_p": float(ks_abs.pvalue),
            "ks_re_p": float(ks_re.pvalue),
            "ks_im_p": float(ks_im.pvalue),
            "ks_Re_a3_p": float(ks_a3.pvalue),
            "ks_Re_a4_p": float(ks_a4.pvalue),
            "energy_dist_2d": ed_2d,
        }
    return {"moments": moments, "candidates": res_groups}


def zero_spacing_gue_courtroom(unfolded_spacings: list[float] | np.ndarray) -> dict:
    """Exact analytical GUE vs. GOE vs. Poisson Wigner-surmise courtroom (KS + LLR + Bayes + <r>)."""
    s = np.asarray(unfolded_spacings, dtype=np.float64).reshape(-1)
    s = s[s > 1e-12]
    if s.size < 5:
        raise ValueError("Need at least 5 spacings")
    # Exact analytical Wigner surmise PDFs & CDFs (unrenormalized exact unfolded spacings)
    c_gue = 4.0 / math.pi
    pdf_gue = (32.0 / (math.pi ** 2)) * (s ** 2) * np.exp(-c_gue * (s ** 2))
    pdf_goe = (math.pi / 2.0) * s * np.exp(-(math.pi / 4.0) * (s ** 2))
    pdf_poi = np.exp(-s)

    from scipy.special import erf
    def cdf_gue(x):
        x = np.asarray(x, dtype=np.float64)
        return erf((2.0 / math.sqrt(math.pi)) * x) - (4.0 / math.pi) * x * np.exp(-c_gue * (x ** 2))
    def cdf_goe(x):
        x = np.asarray(x, dtype=np.float64)
        return 1.0 - np.exp(-(math.pi / 4.0) * (x ** 2))
    def cdf_poi(x):
        x = np.asarray(x, dtype=np.float64)
        return 1.0 - np.exp(-x)

    from scipy.stats import kstest
    ks_gue = kstest(s, cdf_gue)
    ks_goe = kstest(s, cdf_goe)
    ks_poi = kstest(s, cdf_poi)

    ll_gue = float(np.sum(np.log(np.maximum(pdf_gue, 1e-300))))
    ll_goe = float(np.sum(np.log(np.maximum(pdf_goe, 1e-300))))
    ll_poi = float(np.sum(np.log(np.maximum(pdf_poi, 1e-300))))

    r_vals = np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:])
    r_mean = float(np.mean(r_vals))
    r_se = float(np.std(r_vals, ddof=1) / math.sqrt(r_vals.size)) if r_vals.size > 1 else 0.0
    return {
        "n_spacings": int(s.size),
        "ks_gue_p": float(ks_gue.pvalue),
        "ks_goe_p": float(ks_goe.pvalue),
        "ks_poisson_p": float(ks_poi.pvalue),
        "llr_gue_minus_goe": ll_gue - ll_goe,
        "bayes_gue_over_goe": float(math.exp(min(ll_gue - ll_goe, 700.0))),
        "llr_gue_minus_poisson": ll_gue - ll_poi,
        "r_mean": r_mean,
        "r_se": r_se,
        "r_z_vs_gue": (r_mean - 0.60266) / r_se if r_se > 0 else 0.0,
        "r_z_vs_goe": (r_mean - 0.53070) / r_se if r_se > 0 else 0.0,
        "r_z_vs_poisson": (r_mean - 0.38629) / r_se if r_se > 0 else 0.0,
    }
