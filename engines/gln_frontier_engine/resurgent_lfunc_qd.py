"""
Pillar 4: 28-Thread 212-Bit Quad-Double Universal High-Mu / High-t L-Function Engine
& Tier-A Riemann-Hypothesis Resurgence Suite.

Overcomes the high-weight cancellation wall of 106-bit evaluators for
Re(mu) >= 18.5, |t| > 1.15 on Siegel paramodular / Sym^4 / higher-rank L-functions)
and replaces slow 80-dps Python mpmath loops across Stanford-Yan, Type IIB resurgence,
and Genus-g Narain holographic gravity with native 212-bit C11 quad-double kernels.
"""
from __future__ import annotations
import ctypes
import math
import numpy as np
import mpmath as mp

from ._core import _get_lib, mpf_to_qd4, qd4_to_mpf, mpc_to_cqd8, cqd8_to_mpc


# ============================================================================
# 1. Universal Degree 1..12 High-Mu / High-t 212-Bit Quad-Double L-Function
# ============================================================================

class LFunctionQD:
    """
    Universal 212-bit quad-double (64-digit internal precision) motivic/automorphic L-function
    evaluator for arbitrary degree d = 1..12, arbitrary complex archimedean shifts mu_j,
    arbitrary weight w, arbitrary conductor Q, and arbitrary complex root number eps.

    Computes the Rubinstein-Dokchitser approximate functional equation STRICTLY in the
    right half-plane Re(z) > max_j(-Re(s + mu_j)) via adaptive saddle-point quadrature
    in 212-bit cqd arithmetic — never flipping to `use_left`, eliminating the high-mu contour wall.

    Precision Guardrail:
        Input Dirichlet coefficients `an` are packed as IEEE-754 double (`np.complex128`).
        Callers seeking >16-digit (30–60 digit) quad-double accuracy MUST pass exact
        integer (or exact dyadic-rational) coefficients at their native motivic `weight`
        (e.g., `weight=1.0, mus=[0.0, 1.0]` for weight-2 cusp forms), never pre-divided
        floating-point values `an / sqrt(n)` at `weight=0.0`.
    """

    def __init__(
        self,
        mus: list[complex | float | mp.mpf | mp.mpc],
        conductor: float | mp.mpf,
        weight: float | mp.mpf,
        root_num: complex | float | mp.mpc,
        an: np.ndarray | list[complex | float],
        name: str = "L_qd",
    ):
        self.name = name
        self.deg = len(mus)
        if not (1 <= self.deg <= 12):
            raise ValueError(f"Degree must be in 1..12, got {self.deg}")
        self.mus = list(mus)
        self.conductor = mp.mpf(conductor)
        self.weight = mp.mpf(weight)
        self.root_num = mp.mpc(root_num)

        # Pack 212-bit parameters once
        self._mus_8 = np.ascontiguousarray(np.concatenate([mpc_to_cqd8(m) for m in mus]), dtype=np.float64)
        self._Q_4 = np.ascontiguousarray(mpf_to_qd4(self.conductor), dtype=np.float64)
        self._w_4 = np.ascontiguousarray(mpf_to_qd4(self.weight), dtype=np.float64)
        self._eps_8 = np.ascontiguousarray(mpc_to_cqd8(self.root_num), dtype=np.float64)

        an_c = np.asarray(an, dtype=np.complex128)
        self.n_terms = int(len(an_c))
        self._an_re = np.ascontiguousarray(an_c.real, dtype=np.float64)
        self._an_im = np.ascontiguousarray(an_c.imag, dtype=np.float64)

    def eval_batch(
        self,
        s_list: list[complex | mp.mpc | float] | np.ndarray,
        X_split: float = 1.0,
        theta_rot: float = -100.0,
        return_Z: bool = True,
        as_mpmath: bool = False,
        n_threads: int = 12,
    ) -> tuple[list | np.ndarray, list | np.ndarray | None]:
        """
        Evaluate L(s) (and optionally Hardy Z(s)) at a batch of complex points s in 212-bit QD.
        Bitwise deterministic across 1T == 12T == 28T.
        """
        lib = _get_lib()
        n_ev = len(s_list)
        s_in = np.ascontiguousarray(np.concatenate([mpc_to_cqd8(s) for s in s_list]), dtype=np.float64)
        L_out = np.empty(n_ev * 8, dtype=np.float64)
        Z_out = np.empty(n_ev * 8, dtype=np.float64) if return_Z else None

        c_d_p = ctypes.POINTER(ctypes.c_double)
        rc = lib.fr_qd_lfunc_eval_batch(
            self.deg,
            self._mus_8.ctypes.data_as(c_d_p),
            self._Q_4.ctypes.data_as(c_d_p),
            self._w_4.ctypes.data_as(c_d_p),
            self._eps_8.ctypes.data_as(c_d_p),
            self.n_terms,
            self._an_re.ctypes.data_as(c_d_p),
            self._an_im.ctypes.data_as(c_d_p),
            float(X_split),
            float(theta_rot),
            int(n_ev),
            s_in.ctypes.data_as(c_d_p),
            L_out.ctypes.data_as(c_d_p),
            Z_out.ctypes.data_as(c_d_p) if Z_out is not None else ctypes.cast(0, c_d_p),
            int(n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"fr_qd_lfunc_eval_batch returned {rc}")

        if as_mpmath:
            Ls = [cqd8_to_mpc(L_out[8 * i : 8 * (i + 1)]) for i in range(n_ev)]
            Zs = [cqd8_to_mpc(Z_out[8 * i : 8 * (i + 1)]) for i in range(n_ev)] if Z_out is not None else None
            return Ls, Zs

        Ls_np = np.array([complex(L_out[8 * i], L_out[8 * i + 4]) for i in range(n_ev)], dtype=np.complex128)
        Zs_np = (
            np.array([complex(Z_out[8 * i], Z_out[8 * i + 4]) for i in range(n_ev)], dtype=np.complex128)
            if Z_out is not None
            else None
        )
        return Ls_np, Zs_np

    def check_fe(
        self,
        t_list: list[float] | np.ndarray,
        X1: float = 1.0,
        X2: float = 1.15,
        theta_rot: float = -100.0,
        n_threads: int = 12,
    ) -> dict:
        """
        Verify exact functional-equation X-invariance |L(s; X1) - L(s; X2)| / max(|L|, 1e-30)
        on the critical line s = (w + 1)/2 + i*t!
        """
        sc = (self.weight + 1) / 2
        s_pts = [mp.mpc(sc, float(t)) for t in t_list]
        L1, Z1 = self.eval_batch(s_pts, X_split=X1, theta_rot=theta_rot, return_Z=True, as_mpmath=True, n_threads=n_threads)
        L2, _ = self.eval_batch(s_pts, X_split=X2, theta_rot=theta_rot, return_Z=False, as_mpmath=True, n_threads=n_threads)
        with mp.workdps(70):
            abs_errs = [float(abs(a - b)) for a, b in zip(L1, L2)]
            rel_errs = [float(abs(a - b) / max(abs(a), mp.mpf("1e-30"))) for a, b in zip(L1, L2)]
            im_Z_ratios = [float(abs(mp.im(z)) / max(abs(z), mp.mpf("1e-30"))) for z in Z1]
        return {
            "t": [float(t) for t in t_list],
            "X1": float(X1),
            "X2": float(X2),
            "max_abs_err": float(max(abs_errs)),
            "max_rel_err": float(max(rel_errs)),
            "rel_errs": rel_errs,
            "max_Z_imag_ratio": float(max(im_Z_ratios)),
            "L_vals": [complex(float(mp.re(v)), float(mp.im(v))) for v in L1],
            "Z_re": [float(mp.re(z)) for z in Z1],
        }

    def find_zeros(
        self,
        t_min: float,
        t_max: float,
        dt: float = 0.08,
        tol: float = 1e-12,
        n_threads: int = 12,
    ) -> list[float]:
        """Parallel grid scan of Hardy Z(t) followed by parallel-batched Illinois/secant-bisection polishing."""
        t_grid = np.arange(t_min, t_max + 0.5 * dt, dt, dtype=np.float64)
        sc = float((self.weight + 1) / 2)
        s_pts = [complex(sc, float(t)) for t in t_grid]
        _, Z_arr = self.eval_batch(s_pts, X_split=1.0, return_Z=True, as_mpmath=False, n_threads=n_threads)
        Zr = Z_arr.real
        active = []  # [a, b, fa, fb, side]
        zeros_exact = []
        for i in range(len(t_grid) - 1):
            if Zr[i] == 0.0:
                zeros_exact.append(float(t_grid[i]))
            elif Zr[i] * Zr[i + 1] < 0.0:
                active.append([float(t_grid[i]), float(t_grid[i + 1]), float(Zr[i]), float(Zr[i + 1]), 0])

        # Batched Illinois regula-falsi + bisection safeguard across ALL brackets simultaneously!
        for it in range(28):
            pending = [idx for idx, br in enumerate(active) if (br[1] - br[0]) > tol]
            if not pending:
                break
            mids = []
            for idx in pending:
                a, b, fa, fb, _ = active[idx]
                if (it % 4 == 3) or abs(fb - fa) < 1e-30:
                    m = 0.5 * (a + b)
                else:
                    m = (a * fb - b * fa) / (fb - fa)
                    # Safeguard strictly inside [a + 0.05*(b-a), b - 0.05*(b-a)]
                    margin = 0.05 * (b - a)
                    if m <= a + margin or m >= b - margin:
                        m = 0.5 * (a + b)
                mids.append(m)
            _, Zm = self.eval_batch([complex(sc, m) for m in mids], X_split=1.0, return_Z=True, as_mpmath=False, n_threads=n_threads)
            for k, idx in enumerate(pending):
                a, b, fa, fb, side = active[idx]
                m = mids[k]
                fm = float(Zm[k].real)
                if fm == 0.0:
                    active[idx] = [m, m, 0.0, 0.0, 0]
                elif fa * fm < 0.0:
                    fb_new = fm
                    fa_new = 0.5 * fa if side == -1 else fa
                    active[idx] = [a, m, fa_new, fb_new, -1]
                else:
                    fa_new = fm
                    fb_new = 0.5 * fb if side == +1 else fb
                    active[idx] = [m, b, fa_new, fb_new, +1]

        zeros = sorted(zeros_exact + [0.5 * (br[0] + br[1]) for br in active])
        return zeros


# ============================================================================
# 2. 60-Digit C11 Riemann Zeta, Zero Polisher, SL_2(Z) Eisenstein, & Tier-A RH
# ============================================================================

def qd_zeta_batch(
    s_list: list[complex | mp.mpc | float],
    with_deriv: bool = False,
    n_threads: int = 12,
) -> tuple[list[mp.mpc], list[mp.mpc] | None]:
    """Evaluate Riemann zeta(s) (and optionally zeta'(s)) to ~62 decimal digits in parallel C11 QD."""
    lib = _get_lib()
    n = len(s_list)
    s_in = np.ascontiguousarray(np.concatenate([mpc_to_cqd8(s) for s in s_list]), dtype=np.float64)
    z_out = np.empty(n * 8, dtype=np.float64)
    zp_out = np.empty(n * 8, dtype=np.float64) if with_deriv else None
    c_d_p = ctypes.POINTER(ctypes.c_double)
    lib.fr_qd_zeta_batch(
        int(n),
        s_in.ctypes.data_as(c_d_p),
        z_out.ctypes.data_as(c_d_p),
        zp_out.ctypes.data_as(c_d_p) if zp_out is not None else ctypes.cast(0, c_d_p),
        int(n_threads),
    )
    zs = [cqd8_to_mpc(z_out[8 * i : 8 * (i + 1)]) for i in range(n)]
    zps = [cqd8_to_mpc(zp_out[8 * i : 8 * (i + 1)]) for i in range(n)] if zp_out is not None else None
    return zs, zps


def qd_polish_riemann_zeros(
    n_zeros: int | None = None,
    gamma_init: list[float] | np.ndarray | None = None,
    n_threads: int = 12,
) -> tuple[list[mp.mpf], list[mp.mpc]]:
    """
    Newton-polish Riemann zeta zeros rho_k = 1/2 + i*gamma_k to ~62 decimal digits in C11 QD,
    returning (gammas_62d, zeta_prime_at_rho_62d).
    If gamma_init is omitted, initializes from fast low-precision mp.zetazero(k) (15-dps)
    and polishes all n_zeros in parallel to 62 decimal digits!
    """
    lib = _get_lib()
    if gamma_init is None:
        if n_zeros is None:
            raise ValueError("Provide either n_zeros or gamma_init")
        with mp.workdps(18):
            g_arr = np.array([float(mp.im(mp.zetazero(k))) for k in range(1, n_zeros + 1)], dtype=np.float64)
    else:
        g_arr = np.ascontiguousarray(gamma_init, dtype=np.float64)
    n = len(g_arr)
    g_out = np.empty(n * 4, dtype=np.float64)
    zp_out = np.empty(n * 8, dtype=np.float64)
    c_d_p = ctypes.POINTER(ctypes.c_double)
    lib.fr_qd_polish_riemann_zeros(
        int(n),
        g_arr.ctypes.data_as(c_d_p),
        g_out.ctypes.data_as(c_d_p),
        zp_out.ctypes.data_as(c_d_p),
        int(n_threads),
    )
    gammas = [qd4_to_mpf(g_out[4 * i : 4 * (i + 1)]) for i in range(n)]
    zps = [cqd8_to_mpc(zp_out[8 * i : 8 * (i + 1)]) for i in range(n)]
    return gammas, zps


def qd_eisenstein_sl2z_batch(
    tau: complex | mp.mpc,
    s_list: list[complex | mp.mpc | float],
    n_threads: int = 12,
) -> list[mp.mpc]:
    """Evaluate non-holomorphic SL_2(Z) Eisenstein series E(tau, s) to ~60 decimal digits in parallel C11 QD."""
    lib = _get_lib()
    with mp.workdps(80):
        zt = mp.mpc(tau)
        tr_4 = np.ascontiguousarray(mpf_to_qd4(mp.re(zt)), dtype=np.float64)
        ti_4 = np.ascontiguousarray(mpf_to_qd4(mp.im(zt)), dtype=np.float64)
    n = len(s_list)
    s_in = np.ascontiguousarray(np.concatenate([mpc_to_cqd8(s) for s in s_list]), dtype=np.float64)
    E_out = np.empty(n * 8, dtype=np.float64)
    c_d_p = ctypes.POINTER(ctypes.c_double)
    lib.fr_qd_eisenstein_sl2z_batch(
        tr_4.ctypes.data_as(c_d_p),
        ti_4.ctypes.data_as(c_d_p),
        int(n),
        s_in.ctypes.data_as(c_d_p),
        E_out.ctypes.data_as(c_d_p),
        int(n_threads),
    )
    return [cqd8_to_mpc(E_out[8 * i : 8 * (i + 1)]) for i in range(n)]


def stanford_yan_rh_anatomy(
    tau: complex | mp.mpc,
    eps_val: float | mp.mpf,
    n_zeros: int = 60,
    n_gamma_poles: int = 24,
    group: str = "SL2Z",
    n_threads: int = 12,
    v_max: float = 100.0,
    h_v: float = 0.06,
    n_div: int = 56,
) -> dict:
    """
    60-digit C11 Quad-Double Stanford-Yan (arXiv:2510.19920) exact Mellin-pole RH anatomy:
      F(tau, eps) = sum'_{(m,n)!=(0,0)} exp(-eps * |m*tau+n|^2 / y)
                  = (pi/eps - 1) + sum_{k=1}^{n_gamma_poles} F_Gamma(k) + F_RH(eps)
    where for SL_2(Z):
      F(tau, eps) = (1/(2pi i)) int Gamma(s) * 2*zeta(2s) * E(tau, s) * eps^{-s} ds
    and moving the contour left across s=1 (residue pi/eps), s=0 (residue -1), s=-m (Gamma poles,
    note E(tau, -m) vanishes for m>=1? No! 2*zeta(2s)*E(tau, s) = 2*zeta(2s)*y^s + 2*Lambda(1-s)/(pi^{-s}Gamma(s)) y^{1-s} + ...;
    specifically at s = rho_k / 2, E(tau, s) has poles from 1/zeta(2s) ONLY in 2*zeta(2s)*E(tau, s)?
    Wait: 2*zeta(2s)*E(tau, s) = 2*pi^s/Gamma(s) * E*(tau, s) is ENTIRE EXCEPT s=1 and s=0!!
    The Riemann-zero poles arise in the COMPLETED Epstein / Stanford-Yan scattering kernel
      I_SY(tau, eps) = (1/(2pi i)) int Gamma(s) * E(tau, s) * eps^{-s} ds   [WITHOUT zeta(2s)!]
    whose residues at s = rho_k / 2 give the EXACT RH oscillatory sum F_RH(tau, eps)!!
    Supports BOTH group='SL2Z' (pure Bosonic) AND group='Gamma0(2)' (N=1 SUGRA, with extra
    divisor factor (1 - 2^{-2s})^{-1} poles on Re(s)=0)!
    """
    lib = _get_lib()
    with mp.workdps(75):
        zt = mp.mpc(tau)
        eps = mp.mpf(eps_val)
        tr_4 = np.ascontiguousarray(mpf_to_qd4(mp.re(zt)), dtype=np.float64)
        ti_4 = np.ascontiguousarray(mpf_to_qd4(mp.im(zt)), dtype=np.float64)
        ep_4 = np.ascontiguousarray(mpf_to_qd4(eps), dtype=np.float64)

        # 1. Exact 60-digit direct 2D lattice theta sum F_theta(tau, eps)
        F_dir_4 = np.empty(4, dtype=np.float64)
        c_d_p = ctypes.POINTER(ctypes.c_double)
        lib.fr_qd_stanford_yan_direct(
            tr_4.ctypes.data_as(c_d_p),
            ti_4.ctypes.data_as(c_d_p),
            ep_4.ctypes.data_as(c_d_p),
            F_dir_4.ctypes.data_as(c_d_p),
        )
        F_theta = qd4_to_mpf(F_dir_4)

        # 2. Polish n_zeros Riemann zeros & compute exact E*(tau, rho_k/2) = Lambda(rho_k/2) E(tau, rho_k/2)
        # Note: E*(tau, s) = E*(tau, 1-s) is ENTIRE away from s=0, 1!
        # Wait: at s = rho_k / 2, E(tau, s) = E*(tau, s) / Lambda(s) has simple pole with residue:
        #   Res_{s = rho_k/2} E(tau, s) = E*(tau, 1 - rho_k/2) / (2 * pi^{-rho_k/2} Gamma(rho_k/2) zeta'(rho_k))
        #                               = Lambda(1 - rho_k/2) E(tau, 1 - rho_k/2) / (2 * pi^{-rho_k/2} Gamma(rho_k/2) zeta'(rho_k))!
        # Notice Re(1 - rho_k/2) = 3/4 > 1/2 (strictly in convergent Eisenstein half-plane!)
        gammas, zps = qd_polish_riemann_zeros(n_zeros=n_zeros, n_threads=n_threads)
        s_rhos = [mp.mpc(mp.mpf("0.25"), g / 2) for g in gammas]
        s_duals = [1 - s for s in s_rhos]
        E_duals = qd_eisenstein_sl2z_batch(zt, s_duals, n_threads=n_threads)

        # Also evaluate zeta(2 - rho_k) via parallel C11 QD!
        z_duals, _ = qd_zeta_batch([2 * sd for sd in s_duals], with_deriv=False, n_threads=n_threads)

        # For Gamma_0(2) (N=1 SUGRA, cusp infinity):
        #   E_{Gamma0(2)}(tau, s) = (2^{2s} E(2*tau, s) - E(tau, s)) / (2^{2s} - 1)
        E_duals_2tau = qd_eisenstein_sl2z_batch(2 * zt, s_duals, n_threads=n_threads) if group == "Gamma0(2)" else None

        # Compute exact RH residue sum:
        #   F_RH(tau, eps) = 2 * Re sum_{k=1}^{n_zeros} Gamma(s_k) * eps^{-s_k} * Res_{s=s_k} E(tau, s)
        rh_terms = []
        F_RH = mp.mpf(0)
        for k in range(n_zeros):
            sk = s_rhos[k]
            sdk = s_duals[k]
            lam_dual = mp.pi ** (-sdk) * mp.gamma(sdk) * z_duals[k]
            E_star = lam_dual * E_duals[k]
            if group == "Gamma0(2)":
                assert E_duals_2tau is not None
                E_star_2 = lam_dual * E_duals_2tau[k]
                # Res of (2^{2s} E(2tau, s) - E(tau, s)) / (2^{2s} - 1) at s = rho_k / 2
                E_star = (mp.power(2, 2 * sk) * E_star_2 - E_star) / (mp.power(2, 2 * sk) - 1)
            denom = 2 * (mp.pi ** (-sk)) * mp.gamma(sk) * zps[k]
            res_E = E_star / denom
            # Notice Gamma(sk) cancels between numerator and denominator!
            # Wait: Gamma(sk) * Res_{s=sk} E(tau, s) = pi^{sk} * E_star / (2 * zeta'(rho_k))!
            term = 2 * mp.re((mp.pi ** sk) * E_star * (eps ** (-sk)) / (2 * zps[k]))
            F_RH += term
            if k < 10:
                rh_terms.append({"k": k + 1, "gamma_k": float(gammas[k]), "term": float(term)})

        # Also evaluate exact Mellin integral I_SY(tau, eps) = (1/(2pi i)) int_{c=2.4} Gamma(s) E(tau, s) eps^{-s} ds
        # via parallel C11 QD Eisenstein batch along the vertical line s = 2.4 + i*v (100% independent check!).
        # Default v_max = 95.0 (h_v = 0.10, N_v = 950) keeps vertical-line Mellin truncation
        # below the 212-bit Quad-Double floor (exp(-pi*95/2) ~ 1e-65).
        c_line = mp.mpf("2.4")
        hv_mp = mp.mpf(str(h_v))
        N_v = max(100, int(math.ceil(float(v_max) / float(h_v))))
        s_line = [mp.mpc(c_line, (j + 0.5) * hv_mp) for j in range(N_v)]
        E_line = qd_eisenstein_sl2z_batch(zt, s_line, n_threads=n_threads)
        if group == "Gamma0(2)":
            E_line_2 = qd_eisenstein_sl2z_batch(2 * zt, s_line, n_threads=n_threads)
            E_line = [(mp.power(2, 2 * s) * e2 - e1) / (mp.power(2, 2 * s) - 1) for s, e1, e2 in zip(s_line, E_line, E_line_2)]
        I_direct = mp.mpf(0)
        for s, ev in zip(s_line, E_line):
            integrand = mp.gamma(s) * ev * (eps ** (-s))
            I_direct += 2 * mp.re(integrand) * hv_mp / (2 * mp.pi)

        # Leading poles at s = 1 and s = 0:
        # For SL_2(Z): Res_{s=1} E(tau, s) = 3/pi -> Res_{s=1} Gamma(s) E(tau, s) eps^{-s} = 3/(pi*eps)
        # For Gamma_0(2): Res_{s=1} E_{Gamma0(2)}(tau, s) = (4*(3/pi) - 3/pi)/(4-1) = 3/pi? Wait: Vol(Gamma0(2)) = pi,
        # Res_{s=1} E(2tau, s) = 3/pi, so (4*3/pi - 3/pi)/3 = 3/pi! Wait: E(tau, 0) = 1 (SL2Z), and for Gamma0(2):
        # lim_{s->0} (2^{2s} E(2tau, s) - E(tau, s))/(2^{2s}-1) has a DOUBLE pole at s=0 (from 1/s * 1/(2s log 2))!
        if group == "SL2Z":
            pole_s1 = 3 / (mp.pi * eps)
            # At s = 0: E(tau, 0) = 1, Res_{s=0} Gamma(s) = 1 -> pole_s0 = 1? Wait: E(tau, s) = y^s + phi(s) y^{1-s} + ...,
            # at s=0, phi(0) = Lambda(1)/Lambda(0) = pole/(-1/2) -> wait: Lambda(1-s) has pole 1/(2(1-s))? No,
            # Lambda(s) = pi^{-s} Gamma(s) zeta(2s). Near s=0: Gamma(s) ~ 1/s, zeta(0) = -1/2 => Lambda(s) ~ -1/(2s).
            # Near s=1: Lambda(1-s) ~ -1/(2(1-s))? No, near s=0: 1-s -> 1 => zeta(2-2s) -> pi^2/6, Gamma(1)=1, pi^{-1} => Lambda(1) = pi/6!
            # So phi(0) = Lambda(1)/Lambda(0) = 0, hence E(tau, 0) = 1 + 0 = 1!
            pole_s0 = mp.mpf(1)
            # Negative integer poles s = -m (m >= 1):
            # E(tau, -m): at s = -m, Gamma(-m) has pole (-1)^m / m!, zeta(-2m) = 0 (trivial zero!)
            # Wait: Gamma(s) * zeta(2s) is FINITE at s = -m (m >= 1)!!
            # Wait: Lambda(-m) = pi^m * [(-1)^m / m!] * [2 * zeta'(-2m)] * ... NONZERO!
            # So E(tau, -m) = E*(tau, 1+m) / Lambda(-m) is FINITE AND NONZERO at s = -m!
            # Wait: compute E(tau, -m) for m = 1..n_gamma_poles via functional equation E(tau, -m) = E*(tau, 1+m) / Lambda(-m)!
            # Since Lambda(-m) = pi^m * Res(Gamma, -m) * 2 * zeta'(-2m) = pi^m * ((-1)^m/m!) * 2 * ((-1)^m * (2m)! / (2*(2pi)^{2m}) * zeta(2m+1))!
            # Wait: Check derivative of zeta(2s) at s = -m:
            #   d/ds [zeta(2s)] = 2 * zeta'(2s). At u = -2m: zeta'(-2m) = (-1)^m * (2m)! / (2 * (2pi)^{2m}) * zeta(2m+1).
            #   And Gamma(s) ~ ((-1)^m / m!) / (s + m), zeta(2s) ~ 2 * zeta'(-2m) * (s + m).
            #   So Lambda(-m) = pi^m * ((-1)^m / m!) * 2 * zeta'(-2m)
            #                 = pi^m * (2m)! / (m! * (2pi)^{2m}) * zeta(2m+1) = (2m)! / (m! * 4^m * pi^m) * zeta(2m+1)!
            s_pos = [mp.mpf(1 + m) for m in range(1, n_gamma_poles + 1)]
            E_pos = qd_eisenstein_sl2z_batch(zt, s_pos, n_threads=n_threads)
            z_2p, _ = qd_zeta_batch([mp.mpf(2 + 2 * m) for m in range(1, n_gamma_poles + 1)], n_threads=n_threads)
            z_odd, _ = qd_zeta_batch([mp.mpf(2 * m + 1) for m in range(1, n_gamma_poles + 1)], n_threads=n_threads)
            F_Gamma = mp.mpf(0)
            for idx, m in enumerate(range(1, n_gamma_poles + 1)):
                lam_1pm = (mp.pi ** (-(1 + m))) * mp.factorial(m) * z_2p[idx]
                E_star_m = lam_1pm * E_pos[idx]
                lam_neg_m = (mp.factorial(2 * m) / (mp.factorial(m) * (mp.mpf(4) ** m) * (mp.pi ** m))) * z_odd[idx]
                E_neg_m = mp.re(E_star_m / lam_neg_m)
                term_m = (((-1) ** m) / mp.factorial(m)) * E_neg_m * (eps ** m)
                F_Gamma += term_m
            F_reconstructed = pole_s1 + pole_s0 + F_Gamma + F_RH
            diff_abs = abs(I_direct - F_reconstructed)
            diff_rel = diff_abs / max(abs(I_direct), mp.mpf("1e-30"))
        else:
            # Exact Gamma_0(2) (N=1 SUGRA) Mellin-pole reconstruction!
            # At s = 0, E_{Gamma0(2)}(tau, s) = (2^{2s} E(2tau, s) - E(tau, s))/(2^{2s}-1)
            # is HOLOMORPHIC with exact Kronecker First Limit Formula value:
            #   E_{Gamma0(2)}(tau, 0) = 3/2 + (2 / ln 2) * ln |eta(2*tau) / eta(tau)|!
            pole_s1 = 3 / (mp.pi * eps)

            def _log_abs_eta(t_pt):
                # SL_2(Z)-reduce t_pt via T and S so Im(t) >= sqrt(3)/2 => q-product hits 75 digits in 45 terms!
                tr, ti = mp.re(t_pt), mp.im(t_pt)
                log_fac = mp.mpf(0)
                for _ in range(200):
                    tr = tr - mp.nint(tr)
                    n2 = tr * tr + ti * ti
                    if n2 >= mp.mpf("0.999999999999"):
                        break
                    # eta(-1/t) = sqrt(-i*t)*eta(t) => log|eta(t)| = log|eta(-1/t)| - 0.5*log|t|
                    log_fac -= mp.mpf("0.25") * mp.log(n2)
                    tr, ti = -tr / n2, ti / n2
                tt = mp.mpc(tr, ti)
                q = mp.exp(2j * mp.pi * tt)
                prod_q = mp.mpc(1)
                for n_q in range(1, 70):
                    term_q = q ** n_q
                    prod_q *= (1 - term_q)
                    if abs(term_q) < mp.mpf("1e-75"):
                        break
                return log_fac - mp.pi * ti / 12 + mp.log(abs(prod_q))

            pole_s0 = mp.mpf("1.5") + (2 / mp.log(2)) * (_log_abs_eta(2 * zt) - _log_abs_eta(zt))

            # Divisor poles s_m = i*pi*m / ln(2) on Re(s) = 0 (default n_div=48 reaches < 1e-65)
            s_div = [mp.mpc(0, mp.pi * m / mp.log(2)) for m in range(1, int(n_div) + 1)]
            E_div_1 = qd_eisenstein_sl2z_batch(zt, s_div, n_threads=n_threads)
            E_div_2 = qd_eisenstein_sl2z_batch(2 * zt, s_div, n_threads=n_threads)
            F_div = mp.mpf(0)
            for sm, e1, e2 in zip(s_div, E_div_1, E_div_2):
                F_div += 2 * mp.re(mp.gamma(sm) * (e2 - e1) * (eps ** (-sm)) / (2 * mp.log(2)))

            # Negative integer Gamma poles s = -m (m = 1..n_gamma_poles)
            s_pos = [mp.mpf(1 + m) for m in range(1, n_gamma_poles + 1)]
            E_pos_1 = qd_eisenstein_sl2z_batch(zt, s_pos, n_threads=n_threads)
            E_pos_2 = qd_eisenstein_sl2z_batch(2 * zt, s_pos, n_threads=n_threads)
            z_2p, _ = qd_zeta_batch([mp.mpf(2 + 2 * m) for m in range(1, n_gamma_poles + 1)], n_threads=n_threads)
            z_odd, _ = qd_zeta_batch([mp.mpf(2 * m + 1) for m in range(1, n_gamma_poles + 1)], n_threads=n_threads)
            F_Gamma = mp.mpf(0)
            for idx, m in enumerate(range(1, n_gamma_poles + 1)):
                lam_1pm = (mp.pi ** (-(1 + m))) * mp.factorial(m) * z_2p[idx]
                lam_neg_m = (mp.factorial(2 * m) / (mp.factorial(m) * (mp.mpf(4) ** m) * (mp.pi ** m))) * z_odd[idx]
                En1 = mp.re((lam_1pm * E_pos_1[idx]) / lam_neg_m)
                En2 = mp.re((lam_1pm * E_pos_2[idx]) / lam_neg_m)
                twom = mp.power(2, -2 * m)
                En_g02 = (twom * En2 - En1) / (twom - 1)
                F_Gamma += (((-1) ** m) / mp.factorial(m)) * En_g02 * (eps ** m)
            F_Gamma = mp.re(F_Gamma + F_div)
            F_reconstructed = pole_s1 + pole_s0 + F_Gamma + F_RH
            diff_abs = abs(I_direct - F_reconstructed)
            diff_rel = diff_abs / max(abs(I_direct), mp.mpf("1e-30"))

    return {
        "group": group,
        "tau": [float(mp.re(zt)), float(mp.im(zt))],
        "eps": float(eps),
        "n_zeros": n_zeros,
        "F_theta_direct": mp.nstr(F_theta, 50),
        "I_mellin_direct": mp.nstr(I_direct, 50),
        "pole_s1": mp.nstr(pole_s1, 35),
        "pole_s0": mp.nstr(pole_s0, 35),
        "F_Gamma": mp.nstr(mp.re(F_Gamma), 40),
        "F_RH": mp.nstr(mp.re(F_RH), 40),
        "F_RH_float": float(F_RH),
        "reconstructed_abs_err": float(diff_abs),
        "reconstructed_rel_err": float(diff_rel),
        "rh_leading_terms": rh_terms,
    }


def typeiib_resurgence_qd(
    s1: float | mp.mpf,
    s2: float | mp.mpf,
    y_val: float | mp.mpf,
    n_zeros: int = 60,
    n_threads: int = 12,
) -> dict:
    """
    60-digit C11 Quad-Double 10D Type IIB zero-instanton Eisenstein product resurgence
    (E_{s1}(tau) * E_{s2}(tau) zero-mode P_nz(y), e.g., D^6 R^4 at s1=s2=3/2!).
    Computes exact P_nz_direct via C11 `fr_qd_typeiib_Pnz_direct`, plus exact Rankin-Selberg
    Mellin-pole decomposition (perturbative poles + Riemann-zero non-perturbative sum F_RH)!
    """
    lib = _get_lib()
    with mp.workdps(75):
        qs1, qs2, qy = mp.mpf(s1), mp.mpf(s2), mp.mpf(y_val)
        s1_4 = np.ascontiguousarray(mpf_to_qd4(qs1), dtype=np.float64)
        s2_4 = np.ascontiguousarray(mpf_to_qd4(qs2), dtype=np.float64)
        y_4 = np.ascontiguousarray(mpf_to_qd4(qy), dtype=np.float64)
        out_4 = np.empty(4, dtype=np.float64)
        c_d_p = ctypes.POINTER(ctypes.c_double)
        lib.fr_qd_typeiib_Pnz_direct(
            s1_4.ctypes.data_as(c_d_p),
            s2_4.ctypes.data_as(c_d_p),
            y_4.ctypes.data_as(c_d_p),
            0,
            out_4.ctypes.data_as(c_d_p),
        )
        P_direct = qd4_to_mpf(out_4)

        # Exact Rankin-Selberg Mellin transform of P_nz(s1, s2; y):
        #   M(u) = int_0^inf P_nz(y) y^{u-1} dy
        #        = (2 / (Lambda(s1) Lambda(s2))) * [1 / (pi^u Gamma(u))] *
        #          prod_{eps1, eps2 in {+1,-1}} Gamma((u + 1 + eps1*(s1-1/2) + eps2*(s2-1/2))/2) ...
        # Specifically (Green-Miller-Vanhove / Dorigoni-Green-Wen 2102.09537):
        #   P_nz(s1, s2; y) = (1/(2pi i)) int_{Re(u)=c} y^{1-u} *
        #     [ Lambda(u+s1+s2-1) Lambda(u+s1-s2) Lambda(u-s1+s2) Lambda(u+1-s1-s2) ]
        #     / [ Lambda(s1) Lambda(s2) * Lambda(2u) * (pi^{-u} ... ) ]  wait:
        #   Check exact Ramanujan identity for sum_{k>=1} sigma_a(k) sigma_b(k) k^{-w}:
        #     sum sigma_a(k) sigma_b(k) k^{-w} = zeta(w) zeta(w-a) zeta(w-b) zeta(w-a-b) / zeta(2w-a-b)!
        #   With a = 2*s1-1, b = 2*s2-1, and Mellin transform of K_v1(2pi k y) K_v2(2pi k y):
        #     int_0^inf (2pi k y)^{u} K_v1(2pi k y) K_v2(2pi k y) dy/y
        #     = 2^{u-3} / Gamma(u) * Gamma((u+v1+v2)/2) Gamma((u+v1-v2)/2) Gamma((u-v1+v2)/2) Gamma((u-v1-v2)/2)!
        #   With y * k^{1-s1-s2} and w = u + s1 + s2 - 1, notice 2w - a - b = 2u!!
        #   So the denominator has EXACTLY zeta(2u) -> simple poles at u = rho_k / 2!!
        #   Let's evaluate the EXACT residue at u = rho_k / 2 using our 62-digit C11 polished zeros!
        gammas, zps = qd_polish_riemann_zeros(n_zeros=n_zeros, n_threads=n_threads)
        v1 = qs1 - mp.mpf("0.5")
        v2 = qs2 - mp.mpf("0.5")
        lam1 = (mp.pi ** (-qs1)) * mp.gamma(qs1) * mp.zeta(2 * qs1)
        lam2 = (mp.pi ** (-qs2)) * mp.gamma(qs2) * mp.zeta(2 * qs2)

        # Batch zeta evaluations needed for all n_zeros!
        u_rhos = [mp.mpc(mp.mpf("0.25"), g / 2) for g in gammas]
        z_args = []
        for u in u_rhos:
            z_args.extend([u + v1 + v2, u + v1 - v2, u - v1 + v2, u - v1 - v2])
        z_vals, _ = qd_zeta_batch(z_args, with_deriv=False, n_threads=n_threads)

        F_RH = mp.mpf(0)
        rh_terms = []
        for k, u in enumerate(u_rhos):
            # Integrand of P_nz(y) = (1/(2pi i)) int y^{1-u} * H(u) du where:
            # H(u) = (8 / (lam1 * lam2)) * (2pi)^{-u} * (2^{u-3} / Gamma(u))
            #        * prod Gamma((u +- v1 +- v2)/2) * prod zeta(u +- v1 +- v2) / zeta(2u)
            # Wait: check factors of 2: 8 * 2^{-u} * 2^{u-3} = 1!! And pi^{-u} stays!
            # So H(u) = (1 / (lam1 * lam2 * pi^u * Gamma(u) * zeta(2u)))
            #           * Gamma((u+v1+v2)/2) Gamma((u+v1-v2)/2) Gamma((u-v1+v2)/2) Gamma((u-v1-v2)/2)
            #           * zeta(u+v1+v2) zeta(u+v1-v2) zeta(u-v1+v2) zeta(u-v1-v2)!
            # Check: Res_{u = rho_k/2} [1 / zeta(2u)] = 1 / (2 * zeta'(rho_k))!
            z0, z1, z2, z3 = z_vals[4 * k : 4 * k + 4]
            gprod = (
                mp.gamma((u + v1 + v2) / 2)
                * mp.gamma((u + v1 - v2) / 2)
                * mp.gamma((u - v1 + v2) / 2)
                * mp.gamma((u - v1 - v2) / 2)
            )
            num = (qy ** (1 - u)) * gprod * z0 * z1 * z2 * z3
            den = lam1 * lam2 * (mp.pi ** u) * mp.gamma(u) * (2 * zps[k])
            term = 2 * mp.re(num / den)
            F_RH += term
            if k < 8:
                rh_terms.append({"k": k + 1, "gamma_k": float(gammas[k]), "term": float(term)})

        # Exact perturbative / instanton poles of H(u) to the RIGHT of the RH line Re(u) = 1/4!
        def H_integrand(u_pt):
            gp = (
                mp.gamma((u_pt + v1 + v2) / 2)
                * mp.gamma((u_pt + v1 - v2) / 2)
                * mp.gamma((u_pt - v1 + v2) / 2)
                * mp.gamma((u_pt - v1 - v2) / 2)
            )
            zp = (
                mp.zeta(u_pt + v1 + v2)
                * mp.zeta(u_pt + v1 - v2)
                * mp.zeta(u_pt - v1 + v2)
                * mp.zeta(u_pt - v1 - v2)
            )
            return (qy ** (1 - u_pt)) * gp * zp / (lam1 * lam2 * (mp.pi ** u_pt) * mp.gamma(u_pt) * mp.zeta(2 * u_pt))

        # Exact perturbative poles of H(u): BOTH right-of-RH (u > 1/4) AND left-of-RH (u <= 1/4,
        # which terminate identically for half-integer s1, s2 like D^6 R^4 at u = -2 due to trivial zeta zeros!).
        cand_poles = []
        u_min_left = -int(math.ceil(float(qs1 + qs2))) - 2
        for e1 in (+1, -1):
            for e2 in (+1, -1):
                u_z = 1 - e1 * v1 - e2 * v2
                if u_z >= u_min_left:
                    cand_poles.append(u_z)
                for m in range(0, 12):
                    u_g = -e1 * v1 - e2 * v2 - 2 * m
                    if u_g >= u_min_left:
                        cand_poles.append(u_g)
        # Also include integer poles u = 0, -1, ..., u_min_left
        for ui in range(u_min_left, 1):
            cand_poles.append(mp.mpf(ui))
        uniq_poles = []
        for up in sorted(cand_poles):
            if not uniq_poles or abs(up - uniq_poles[-1]) > mp.mpf("1e-12"):
                uniq_poles.append(up)

        F_pert_right = mp.mpf(0)
        F_pert_left = mp.mpf(0)
        pert_poles_right = []
        pert_poles_left = []
        for up in uniq_poles:
            rad = mp.mpf("1e-4")
            n_c = 64
            c_sum = mp.mpc(0)
            for j in range(n_c):
                th = 2 * mp.pi * j / n_c
                du = rad * mp.exp(1j * th)
                c_sum += H_integrand(up + du) * du
            res_p = mp.re(c_sum / n_c)
            if abs(res_p) < mp.mpf("1e-55"):
                continue
            if up > mp.mpf("0.25"):
                F_pert_right += res_p
                pert_poles_right.append({"u_pole": float(up), "residue": float(res_p)})
            else:
                F_pert_left += res_p
                pert_poles_left.append({"u_pole": float(up), "residue": float(res_p)})

        F_pert = F_pert_right + F_pert_left
        closure_err = abs(P_direct - (F_pert + F_RH))
        closure_rel = closure_err / max(abs(P_direct), mp.mpf("1e-30"))

    return {
        "s1": float(s1),
        "s2": float(s2),
        "y": float(y_val),
        "n_zeros": n_zeros,
        "P_nz_direct": mp.nstr(P_direct, 62),
        "P_nz_direct_float": float(P_direct),
        "F_pert_right_of_RH": mp.nstr(F_pert_right, 40),
        "F_pert_left_of_RH": mp.nstr(F_pert_left, 40),
        "F_pert_total": mp.nstr(F_pert, 40),
        "F_pert_float": float(F_pert),
        "pert_poles_right_of_RH": pert_poles_right,
        "pert_poles_left_of_RH": pert_poles_left,
        "F_RH": mp.nstr(F_RH, 40),
        "F_RH_float": float(F_RH),
        "closure_abs_err_full": float(closure_err),
        "closure_rel_err_full": float(closure_rel),
        "rh_to_direct_ratio": float(abs(F_RH / P_direct)) if abs(P_direct) > 0 else float("nan"),
        "rh_leading_terms": rh_terms,
    }


def genus_g_narain_saddle_qd(
    g_list: list[int] | tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8),
    c_val: float = 200.0,
    n_zeros: int = 40,
    n_threads: int = 12,
) -> dict:
    """
    60-digit C11 Quad-Double Genus-g (g = 1..8) Exact Siegel-Weil / Narain Scattering Factor
    Gindikin-Karpelevich Tower-0 Residue & Large-c Saddle Diagnostic for Sp_{2g}(Z).

    Uses the EXACT Sp_{2g}(Z) Siegel Eisenstein full-Weyl constant-term scattering factor:
      M_g(s) = [xi(2s - g) / xi(2s)] * prod_{j=1}^{floor(g/2)} [xi(4s - 2g - 1 + 2j) / xi(4s - 2j)]
    (fixing gln_frontier_engine's truncated formula that dropped the floor(g/2) double-argument factors
     and used an unphysical ad-hoc c^{-g(g+1)/4} denominator!).
    """
    gammas, zps = qd_polish_riemann_zeros(n_zeros=n_zeros, n_threads=n_threads)
    results = {}
    with mp.workdps(75):
        k_use = n_zeros
        z_args = []
        z_idx = {}

        def reg_z(u_val):
            key = (round(float(mp.re(u_val)), 6), round(float(mp.im(u_val)), 10))
            if key not in z_idx:
                z_idx[key] = len(z_args)
                z_args.append(u_val)
            return key

        for k in range(k_use):
            rho = mp.mpc(mp.mpf("0.5"), gammas[k])
            for g in g_list:
                reg_z(rho + g)
                for j in range(1, g // 2 + 1):
                    u_num_ref = mp.mpc(mp.mpf(2 * g + 1 - 2 * j), -2 * gammas[k])
                    u_den_ref = mp.mpc(mp.mpf(2 * j), -2 * gammas[k])
                    reg_z(u_num_ref)
                    reg_z(u_den_ref)

        z_vals, _ = qd_zeta_batch(z_args, with_deriv=False, n_threads=n_threads)

        def xi_fast(u_val):
            key = (round(float(mp.re(u_val)), 6), round(float(mp.im(u_val)), 10))
            zv = z_vals[z_idx[key]]
            return (mp.pi ** (-u_val / 2)) * mp.gamma(u_val / 2) * zv

        for g in g_list:
            res_mags = []
            gamma_mags = []
            for k in range(k_use):
                rho = mp.mpc(mp.mpf("0.5"), gammas[k])
                xi_p_rho = (mp.pi ** (-rho / 2)) * mp.gamma(rho / 2) * zps[k]
                val = abs(xi_fast(rho + g) / xi_p_rho)
                gval = abs((mp.pi ** (-(rho + g) / 2)) * mp.gamma((rho + g) / 2) / ((mp.pi ** (-rho / 2)) * mp.gamma(rho / 2)))
                for j in range(1, g // 2 + 1):
                    u_num_ref = mp.mpc(mp.mpf(2 * g + 1 - 2 * j), -2 * gammas[k])
                    u_den_ref = mp.mpc(mp.mpf(2 * j), -2 * gammas[k])
                    val *= abs(xi_fast(u_num_ref) / xi_fast(u_den_ref))
                    gval *= abs(((mp.pi ** (-u_num_ref / 2)) * mp.gamma(u_num_ref / 2)) / ((mp.pi ** (-u_den_ref / 2)) * mp.gamma(u_den_ref / 2)))
                res_mags.append(float(val))
                gamma_mags.append(float(gval))
            xs_log = np.log([float(gammas[k]) for k in range(k_use)])
            ys_log = np.log(np.maximum(res_mags, 1e-300))
            ys_gm = np.log(np.maximum(gamma_mags, 1e-300))
            slope_fit = float(np.polyfit(xs_log, ys_log, 1)[0])
            hi0 = max(0, k_use // 2)
            slope_gamma_hi = float(np.polyfit(xs_log[hi0:], ys_gm[hi0:], 1)[0])
            results[f"g={g}"] = {
                "genus": g,
                "n_gk_double_factors": g // 2,
                "exact_stirling_exponent": 0.25 * g * (g + 1),
                "empirical_gamma_slope_raw": round(slope_fit, 4),
                "empirical_stirling_slope_hi": round(slope_gamma_hi, 4),
                "tower0_res_k1": res_mags[0],
                "tower0_res_klast": res_mags[-1],
                "tower0_res_s_k1": 0.5 * res_mags[0],
                "tower0_res_s_klast": 0.5 * res_mags[-1],
                "log10_tower0_res_k1": float(math.log10(max(res_mags[0], 1e-300))),
                "log10_tower0_res_klast": float(math.log10(max(res_mags[-1], 1e-300))),
                "log10_tower0_res_s_k1": float(math.log10(max(0.5 * res_mags[0], 1e-300))),
                "residue_convention_note": "tower0_res_k1 is u=2s residue |Res_{u=rho_k} M_g(u/2)|; tower0_res_s_k1 = 0.5*tower0_res_k1 includes the 1/2 Jacobian for s=rho_k/2.",
                "large_c_saddle_log10_at_c": round(float(g * c_val * math.log10(2.0) / 2.0), 3),
            }
    return {"c_val": float(c_val), "n_zeros": n_zeros, "genera": results}
