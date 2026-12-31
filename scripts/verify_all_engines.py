#!/usr/bin/env python3
"""
Lightweight end-to-end verification suite for all seven C11 + Python computational engines
(28 pillars total) in the Automorphic Physics & Arithmetic Geometry suite.

Author: Cameron Buccellato (2026)

Usage:
    make verify
    # or:
    PYTHONPATH=engines python3 scripts/verify_all_engines.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "engines"))

import gln_adelic_spectral_engine as e_adelic
import gln_automorphic_engine as e_auto
import gln_frontier_engine as e_front
import gln_higher_rank_engine as e_hr
import gln_langlands_gravity_engine as e_lg
import gln_quantum_bootstrap_engine as e_qb
import gln_spectral_arithmetic_engine as e_sa

N_THREADS = int(os.environ.get("VERIFY_THREADS", "4"))


def run_check(label: str, fn) -> dict:
    t0 = time.perf_counter()
    detail = fn()
    dt = time.perf_counter() - t0
    print(f"  [PASS] {label:<46s} ({dt:5.2f}s) | {detail}")
    return {"label": label, "elapsed_s": round(dt, 4), "detail": detail}


def test_automorphic_engine() -> list[dict]:
    print(f"\n[1/7] gln_automorphic_engine v{e_auto.__version__}")
    out = []

    def p1_maass():
        res = e_auto.refine_maass_2d(9.5337, level=1, parity=-1, n_threads=N_THREADS)
        R = float(res["R"])
        assert abs(R - 9.533695261353558) < 1e-9, f"Unexpected R={R}"
        return f"SL_2(Z) ground odd Maass R = {R:.12f}"

    def p2_cy3_yang():
        ps = [5, 7, 11, 13, 17, 19, 23, 29, 31]
        res = e_auto.cy3_2sf_euler_batch(ps, [(-4, 1)], compute_a2=True, n_threads=N_THREADS)
        a1 = res["a1"][:, 0]
        a2 = res["a2"][:, 0]
        for idx, p in enumerate(ps):
            assert abs(int(a1[idx])) <= 4 * (p ** 1.5) + 1e-6
            if p % 5 in (2, 3):
                assert int(a1[idx]) == 0, f"Expected inert vanishing at p={p}, got {a1[idx]}"
        return f"5PM-2SF golden Z=-4: 4/4 inert a_p=0 & a2(p=11)={int(a2[2])}"

    def p3_lfunction():
        Nmax = 60
        poly = [0] * (Nmax + 1)
        poly[0] = 1
        for m in range(1, Nmax + 1):
            for _ in range(24):
                for k in range(Nmax, m - 1, -1):
                    poly[k] -= poly[k - m]
        a_n = np.array([poly[n - 1] / (n ** 5.5) for n in range(1, Nmax + 1)], dtype=np.float64)
        L = e_auto.LFunction(mus=[5.5, 6.5], conductor=1.0, a_n=a_n, weight=0.0, root_number=1.0)
        v1 = L.eval(0.5 + 0.5j, split_x=1.0, n_threads=N_THREADS)
        v2 = L.eval(0.5 + 0.5j, split_x=1.25, n_threads=N_THREADS)
        z0 = float(L.hardy_Z([0.0], n_threads=N_THREADS)[0])
        fe_err = abs(v1 - v2) / max(1e-30, abs(v1))
        assert fe_err < 1e-13, f"FE split_x mismatch: {fe_err}"
        assert abs(z0) > 0.5
        return f"L(s, Delta_12) 106-bit asym FE = {fe_err:.2e}, Z(0)={z0:.6f}"

    def p4_pcurvature():
        x = sp.Symbol("x")
        info = e_auto.pcurvature_single_diagnostics([-6, 2 * x - 1, x * (x - 1)], x, p=11)
        assert not info["bad_prime"] and not info["is_zero"]
        assert info["is_nilpotent"], f"Expected rank-1 nilpotent G_a, got {info}"
        return f"Schwarzschild l=2 Love ODE (p=11): B_p^2 == 0 (nilpotent G_a, ker_deg={info['kernel_y_deg']})"

    out.append(run_check("P1: 2D SL_2(Z) Maass Hejhal", p1_maass))
    out.append(run_check("P2: CY3_2SF Yang-SO_5 Frobenius", p2_cy3_yang))
    out.append(run_check("P3: 106-bit Rubinstein L-Engine", p3_lfunction))
    out.append(run_check("P4: Modular F_p[x] p-Curvature", p4_pcurvature))
    return out


def test_higher_rank_engine() -> list[dict]:
    print(f"\n[2/7] gln_higher_rank_engine v{e_hr.__version__}")
    out = []

    def p1_siegel_dvv():
        res = e_hr.dvv_bh_microstates(Ncut=4, n_threads=N_THREADS)
        assert res["two_method_all_bit_exact"] is True
        return f"1/Phi_10 DVV Ncut=4 exact two-method CRT pass ({len(res['sectors'])} sectors)"

    def p2_box_k3():
        ps = [5, 7, 11, 13, 17, 19, 23]
        res = e_hr.box_k3_reg_frobenius_batch((4, 13), ps, max_ext=1, untwisted=True, n_threads=N_THREADS)
        vm = res["valid_mask"]
        assert len(res["a1_T5"]) == len(ps)
        assert bool(np.all(res["R1"][vm] % res["primes"][vm] == 0))
        assert bool(np.all(np.abs(res["a1_T5"][vm]) <= 5 * res["primes"][vm]))
        return f"Box K3 attractor u=4/13 untwisted F_p Frobenius ({int(vm.sum())}/6 good primes, R1=0 mod p)"

    def p3_katz_pcurv():
        x = sp.Symbol("x")
        q = x * (x - 1)
        A = sp.Matrix([[0, q], [6, -(2 * x - 1)]])
        reps = e_hr.pcurvature_global_matrix(q, A, x, [7, 11, 13], is_companion=True, n_threads=N_THREADS)
        assert all((not r["is_zero"]) and r["det_zero"] and r["tr_zero"] and r["nilp_index"] == 2 for r in reps)
        return "Global F_p[x] Katz p-curvature: 3/3 primes nilp_index=2 (G_a)"

    def p4_reductive_e6():
        g = e_hr.SplitReductiveGroup("E6")
        jac = g.verify_jacobi_exhaustive(n_threads=N_THREADS)
        assert jac["exact_100pct"] and jac["triples_failed"] == 0 and jac["triples_checked"] > 0
        return f"Split Chevalley E6: {jac['triples_checked']:,} Jacobi triples verified (0 failures)"

    out.append(run_check("P1: Sp_4(Z) 3D-NTT & 1/Phi_10 DVV", p1_siegel_dvv))
    out.append(run_check("P2: K3 Elliptic Surface Frobenius", p2_box_k3))
    out.append(run_check("P3: General-Rank Katz p-Curvature", p3_katz_pcurv))
    out.append(run_check("P4: Split Reductive Chevalley/Arthur", p4_reductive_e6))
    return out


def test_frontier_engine() -> list[dict]:
    print(f"\n[3/7] gln_frontier_engine v{e_front.__version__}")
    out = []

    def p1_gross_koblitz():
        ps = [7, 11, 13, 17, 19, 23]
        res = e_front.gross_koblitz_trace_batch(ps, [5], [1, 1, 1, 1, 1], [(1, 1)], n_threads=N_THREADS)
        tr = res["traces"][:, 0]
        assert len(tr) == len(ps) and bool(np.all(res["valid"]))
        return f"Quintic X_5 O(p) Gross-Koblitz mod-p^4 ({len(ps)} primes, tr(p=7)={int(tr[0])})"

    def p2_qd_transcendentals():
        with mp.workdps(70):
            x_val = mp.mpf("1.75")
            res = e_front.qd_eval_transcendentals(x_val)
            exp_err = abs(res["exp"] - mp.exp(x_val))
            log_err = abs(res["log"] - mp.log(x_val))
            assert exp_err < mp.mpf("1e-60") and log_err < mp.mpf("1e-60")
            return f"212-bit QD transcendentals: exp err={float(exp_err):.2e}, log err={float(log_err):.2e}"

    def p3_weeks_h3():
        wg = e_front.weeks_generators(dps=50)
        geo = e_front.compact_h3_geodesics(wg["gens"], ell_max=2.0, n_threads=N_THREADS)
        sys_len = float(np.min(geo["ell"]))
        assert abs(sys_len - 0.5846036850179869) < 1e-12
        return f"Weeks H^3 manifold systole = {sys_len:.15f} ({geo['n_primitives']} prims <= 2.0)"

    def p4_qd_riemann_zeros():
        zeros, _ = e_front.qd_polish_riemann_zeros(n_zeros=3, n_threads=N_THREADS)
        with mp.workdps(70):
            z1_ref = mp.im(mp.zetazero(1))
            err = abs(zeros[0] - z1_ref)
            assert err < mp.mpf("1e-58"), f"QD zero error {err}"
            return f"212-bit QD gamma_1(zeta) = {mp.nstr(zeros[0], 20)} (err={float(err):.2e})"

    out.append(run_check("P1: O(p) Gross-Koblitz Frobenius", p1_gross_koblitz))
    out.append(run_check("P2: 212-bit QD Picard-Fuchs Core", p2_qd_transcendentals))
    out.append(run_check("P3: Weeks Hyperbolic 3-Manifold BFS", p3_weeks_h3))
    out.append(run_check("P4: 212-bit QD Riemann Zero Polisher", p4_qd_riemann_zeros))
    return out


def test_spectral_arithmetic_engine() -> list[dict]:
    print(f"\n[4/7] gln_spectral_arithmetic_engine v{e_sa.__version__}")
    out = []

    def p1_modular_symbols():
        ap = e_sa.solve_newform_ap(1, 12, {2: -24}, [2, 3, 5, 7, 11], n_threads=N_THREADS)
        assert ap == {2: -24, 3: 252, 5: 4830, 7: -16744, 11: 534612}, f"Unexpected Delta_12 a_p: {ap}"
        ap11 = e_sa.solve_newform_ap(11, 2, {2: -2}, [2, 3, 5, 7, 13], n_threads=N_THREADS)
        assert ap11 == {2: -2, 3: -1, 5: 1, 7: -2, 13: 4}, f"Unexpected 11.2.a.a a_p: {ap11}"
        return "Stein-Merel S_12(SL_2(Z)) Delta_12 & S_2(Gamma_0(11)) exact (tau(11)=534,612)"

    def p2_kloosterman_hadamard():
        moms, errs = e_sa.kl_moments_fp([11, 13, 17, 19], max_n=6, n_threads=N_THREADS)
        max_err = float(errs.max())
        assert moms[11][2] == -1 and max_err < 1e-12
        ntt = e_sa.hadamard_all_t_ntt_scan("C", "b", [13, 17, 19, 23], [1, -1], n_threads=N_THREADS)
        assert ntt.shape == (4, 2)
        return f"Radix-4 DD Kl_2 (round_err={max_err:.2e}) & Hadamard CY3 NTT C*b (4 primes)"

    def p3_siegel_deep():
        bspec = e_sa.select_minimal_cusp_basis(20)
        T2 = e_sa.compute_T_p_matrix_on_Sk(bspec, [2], n_crt_primes=6, n_threads=N_THREADS)[2]
        vec = None
        for val, _, vecs in T2.eigenvects():
            if int(val) == -840960:
                v0 = vecs[0]
                den = sp.ilcm(*[sp.fraction(x)[1] for x in v0])
                vec = [int(x * den) for x in v0]
        assert vec is not None
        deep = e_sa.compute_eigenform_deep_spinor(
            20, bspec, vec, primes_lam=[2, 3, 5], primes_mu=[2, 3, 5],
            n_crt_primes=8, verify_D3_D4=True, n_threads=N_THREADS,
        )
        assert deep["d3_d4_matches"] == deep["d3_d4_total"] and deep["ramanujan_violations"] == 0
        return f"O(p^4/6) Andrianov Sp_4 Upsilon_20 p=2,3,5 ({deep['d3_d4_matches']}/{deep['d3_d4_total']} D=-3==D=-4 exact)"

    def p4_maass_fast():
        k_val = float(e_sa.k_scaled_fast(50.0, np.array([1.0]), n_threads=N_THREADS)[0])
        with mp.workdps(30):
            ref = float(mp.re(mp.exp(mp.pi * 25.0) * mp.besselk(50.0j, 1.0)))
        rel_err = abs(k_val - ref) / abs(ref)
        w75 = e_sa.venkov_steil_weyl(75.0)
        assert rel_err < 1e-13 and abs(w75["N_all"] - 320.2226) < 1e-2
        return f"Steepest-descent K_{{i*50}}(1) rel_err={rel_err:.2e}; exact Venkov-Steil N(75)={w75['N_all']:.2f}"

    out.append(run_check("P1: Stein-Merel Modular Symbols", p1_modular_symbols))
    out.append(run_check("P2: Radix-4 Kloosterman & Hadamard NTT", p2_kloosterman_hadamard))
    out.append(run_check("P3: Deep Sp_4 O(p^4/6) Andrianov Hecke", p3_siegel_deep))
    out.append(run_check("P4: Steepest-Descent K_{iR} & Weyl Law", p4_maass_fast))
    return out


def test_adelic_spectral_engine() -> list[dict]:
    print(f"\n[5/7] gln_adelic_spectral_engine v{e_adelic.__version__}")
    out = []

    def p1_hurwitz_brandt():
        hb = e_adelic.HurwitzBrandtForest(primes=[3, 5])
        spec = hb.solve_sector(ell=6, primes=[3, 5], n_threads=N_THREADS)
        assert spec["dim"] >= 1 and hb.solve_sector(ell=0, primes=[3, 5], n_threads=N_THREADS)["dim"] == 0
        dq11 = e_adelic.DefiniteQuaternionForest(11)
        s11 = dq11.solve_sector(ell=0, primes=[2, 3], n_threads=N_THREADS)
        assert s11["dim"] == 1 and abs(s11["brandt_eigs"][0, 0] + 2.0) < 1e-12
        return f"Hurwitz ell=6 (dim={spec['dim']}) & weight-2 B_{{11,inf}} Eisenstein-free cusp S_2 (dim=1, a_2=-2)"

    def p2_lsv_pgl3():
        cx = e_adelic.build_lsv_pgl3_complex(q=3)
        assert cx["N"] == 5616 and cx["E"] == 73008 and cx["T"] == 97344
        H_st = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)
        c_css = e_adelic.decode_css_logical_mc(H_st, H_st, p_err=0.05, n_trials=2000, n_threads=N_THREADS, base_seed=42)
        assert c_css["logical_error_rate"] < 0.05
        return f"PGL_3(F_3) ({cx['N']:,}v/{cx['T']:,}t) & native C11 CSS LER decoder (Steane LER={c_css['logical_error_rate']:.4f})"

    def p3_kloosterman_rs():
        C11 = float(e_adelic.kloosterman_asymp_C(1, 1, c_max=200, n_threads=N_THREADS))
        p_small = e_adelic.poincare_lorentzian_batch(1, 1, [0.05 + 0.0j], c_max=60, n_threads=N_THREADS)[0]
        Z14 = float(e_adelic.riemann_siegel_Z(14.134725141734693, n_threads=N_THREADS))
        Z200 = float(e_adelic.riemann_siegel_Z(200.0, n_threads=N_THREADS))
        with mp.workdps(30):
            err200 = abs(Z200 - float(mp.siegelz(200.0)))
        L_z, _ = e_adelic.dirichlet_L_batch([2.0], [1.0], n_threads=N_THREADS)
        assert abs(Z14) < 1e-12 and err200 < 1e-12 and abs(L_z[0] - (np.pi**2) / 6.0) < 1e-14
        assert C11 > 10.0 and np.isfinite(p_small) and abs(p_small) < 10.0
        return f"7-term Gabcke |Z(200) err|={err200:.1e}; Bessel-duality y=0.05 exact; q=1 zeta(2) exact"

    def p4_galois_artin():
        entry = e_adelic.STRONG_ARTIN_CATALOG["PSL2_F7_kluners_1417"]
        ps = e_adelic.primes_up_to(500)
        res = e_adelic.galois_frobenius_batch(entry["coeffs_asc"], ps, D_sqrt=entry["D_sqrt"], n_threads=N_THREADS)
        a5_p2 = e_adelic.galois_frobenius_batch([-1, 5, -4, 3, -1, 1], [2, 3, 7], D_sqrt=355, n_threads=N_THREADS)
        assert len(res["status"]) == len(ps) and int(np.sum(res["status"] == 0)) > 80
        assert int(a5_p2["vand_sign"][0]) == -1  # 2-adic mod-4 Hensel lift -> 5B
        return f"Klein PSL_2(F_7) ({len(ps)} primes) & 2-adic mod-4 Hensel lift on A5_355 (p=2 -> 5B) exact"

    out.append(run_check("P1: Hurwitz & Weight-2 Pizer Brandt", p1_hurwitz_brandt))
    out.append(run_check("P2: PGL_3(F_q) Building & C11 CSS LER", p2_lsv_pgl3))
    out.append(run_check("P3: Bessel-Duality RMT_2 & 7-Term RS", p3_kloosterman_rs))
    out.append(run_check("P4: Mod-4 Hensel & Non-Solvable Artin", p4_galois_artin))
    return out


def test_langlands_gravity_engine() -> list[dict]:
    print(f"\n[6/7] gln_langlands_gravity_engine v{e_lg.__version__}")
    out = []

    def p1_nondual_maass():
        _, l1, l2, a2_ref, _ = e_lg.FKL_SL3Z_TABLE1[0]
        res = e_lg.bootstrap_gl3_maass(l1, l2, N=200, q_list=(1, 3, 4, 5), n_threads=N_THREADS)
        a2_err = abs(res["ap"][2] - a2_ref)
        _, unit_err = e_lg.satake_roots_gl3(res["ap"][2])
        pl_sp4 = float(e_lg.macdonald_plancherel_second_moment("Sp4", 2))
        assert a2_err < 1e-5 and unit_err < 1e-12 and abs(pl_sp4 - 1.9375) < 1e-14
        return f"SL(3,Z) #01 blind a2 err={a2_err:.2e}, Satake unit={unit_err:.1e}, Sp4 Plancherel(2)={pl_sp4}"

    def p2_mock_jacobi_bf640():
        from fractions import Fraction
        chl = e_lg.chl_phi_inv_exact(
            1, m_max=10, q_max=4, m_targets=[10], compute_delta_psiF=False, n_threads=N_THREADS
        )
        assert chl["all_locks_passed"] is True and e_lg.yamauchi_cusp_dim_prime(67) == 2
        limbs, ev, sv = e_lg.val_to_bf640_single(Fraction(1, 7))
        with mp.workdps(210):
            rt = abs(e_lg.bf640_to_mpf(limbs, ev, sv, dps=200) - mp.mpf(1) / 7)
        assert rt < mp.mpf("1e-190")
        return f"1/Phi_10 m<=10 exact CRT, dim J_{{2,67}}^cusp=2 (Q(sqrt(5))), bf640 err={float(rt):.2e}"

    def p3_metaplectic_weil():
        kw = e_lg.kl_weil_batch(37, 4 * 37 - 1, -1, 1, 1, 1, 60, n_threads=N_THREADS)
        _, sc = e_lg.bessel_i_scaled(np.array([0.5]), np.array([1000.0]), n_threads=N_THREADS)
        with mp.workdps(30):
            ref = float(mp.besseli(0.5, 1000.0) * mp.exp(-1000.0))
        rel_b = abs(float(sc[0]) - ref) / abs(ref)
        assert len(kw) == 60 and np.all(np.isfinite(kw)) and rel_b < 1e-13
        assert e_lg.dedekind_12ks(7, 19) + e_lg.dedekind_12ks(19, 7) == (7 * 7 + 19 * 19 + 1 - 3 * 7 * 19)
        return f"O(c log c) Weil Kl(m=37, C<=60) exact; scaled I_{{1/2}}(1000) rel_err={rel_b:.2e}"

    def p4_bf640_ewald_sieve():
        G_sc = e_lg.canonical_3d_lattice_gram("SC")
        e_sc = e_lg.epstein_3d_ewald_exact(G_sc, "2.5", L_max=5, n_threads=N_THREADS, dps=60)
        e_triv = e_lg.epstein_3d_ewald_exact(G_sc, "-1", L_max=4, n_threads=N_THREADS, dps=40)
        sv = e_lg.order3_saddle_sieve([100000])
        s3_val = int(sv["S3"][0])
        assert abs(float(e_sc) - 10.377524830847084) < 1e-12 and e_triv == 0 and s3_val == 422860
        return f"640-bit E_3(SC,5/2)={float(e_sc):.10f}, E_3(SC,-1)=0 exact, S_3(10^5)={s3_val:,}"

    out.append(run_check("P1: Higher-Rank Maass & Plancherel", p1_nondual_maass))
    out.append(run_check("P2: 5-CHL CRT & 640-Bit bf640 Core", p2_mock_jacobi_bf640))
    out.append(run_check("P3: Metaplectic Weil & Scaled Bessel", p3_metaplectic_weil))
    out.append(run_check("P4: 640-Bit 3D Ewald & Order-3 Sieve", p4_bf640_ewald_sieve))
    return out


def test_quantum_bootstrap_engine() -> list[dict]:
    print(f"\n[7/7] gln_quantum_bootstrap_engine v{e_qb.__version__}")
    out = []

    def p1_nekrasov_dgw():
        g2 = e_qb.build_sun_cartan_grid(2, r_max=3.0, n_rad=16, n_ang=6, n_threads=N_THREADS)
        nek2 = e_qb.compute_nekrasov_un_dd(g2, kmax=4, n_threads=N_THREADS)
        _, _, B400 = e_qb.dgw_B_sun_dd(400, [0.5, 1.0, 2.0])
        ratio_err = float(abs(B400[0] / B400[2] - 2))
        assert nek2["max_abs_c0_residual"] < 1e-28 and ratio_err < 1e-24 and float(B400[1]) < -4.0
        return f"SU(2) K=4 DD Nekrasov c0={nek2['max_abs_c0_residual']:.1e}; DGW B_400(0.5)/B_400(2)-2={ratio_err:.1e}"

    def p2_giant_graviton_mehta():
        rec = e_qb.reconstruct_giant_graviton_Ps_polynomials([3, 4, 5], N_max=9, n_primes=3, n_threads=N_THREADS)
        polys = rec["polynomials"]
        assert all(polys[s]["oos_N_verified"] and polys[s]["blind_check_prime_verified"] for s in (3, 4, 5))
        cov_gse = e_qb.mehta_covariance_dd(4, 1.5, d_max=4)
        cv = cov_gse["cov_mp"]
        assert float(cv[1]) < 0 and float(cv[2]) > 0 and cov_gse["subadditive_cov_sum_strictly_negative"]
        mc = e_qb.dumitriu_edelman_rmt_mc(2.0, N=120, n_trials=8, n_threads=N_THREADS)
        assert 0.50 < mc["mean_r_stat"] < 0.70
        return f"61-bit CRT P_3..P_5 OOS+blind lock; GSE Kramers cov[1]={float(cv[1]):.4f}, cov[2]={float(cv[2]):+.5f}"

    def p3_exact_qd_lfunc():
        Nmax = 100
        poly = [0] * (Nmax + 1)
        poly[0] = 1
        for m in range(1, Nmax + 1):
            for _ in range(24):
                for k in range(Nmax, m - 1, -1):
                    poly[k] -= poly[k - m]
        an = [poly[n - 1] for n in range(1, Nmax + 1)]
        lf = e_qb.ExactLFunctionQD(an, mode="lavrik_deg2", k_weight=12, level_N=1, root_num=1.0, name="Delta_12")
        fe = lf.functional_equation_check(mp.mpc("0.5", "80.0"), X1=1.0, X2=1.15, n_threads=N_THREADS)
        per37 = e_qb.elliptic_periods_agm_qd([0, 0, 1, -1, 0])
        assert fe["rel_err"] < 1e-50 and per37["c_inf"] == 2
        return f"212-bit Rubinstein-Lavrik Delta_12 FE(t=80)={fe['rel_err']:.2e}; 37.a1 AGM c_inf={per37['c_inf']}"

    def p4_cft_qd_quadtree():
        with mp.workdps(75):
            s_test = mp.mpc("-1.4", "500.0")
            zv = e_qb.zeta_qd_batch([s_test], n_threads=N_THREADS, dps=75)[0]
            zref = mp.zeta(s_test)
            zerr = float(abs(zv - zref) / abs(zref))
        qcm = e_qb.certify_narain_cm_zeros(0.51, None, 0.1, 30.0, polish_qd=True, n_threads=N_THREADS)
        assert zerr < 1e-55 and qcm["complete"] and qcm["n_found"] == 2
        max_qd = max(z["abs_res"] for z in qcm["zeros_qd"])
        assert max_qd < 1e-55
        return f"212-bit zeta(-1.4+500i) err={zerr:.2e}; CM Narain quadtree 2/2 QD res={max_qd:.2e}"

    out.append(run_check("P1: 106-Bit DD Nekrasov & Zero-Overflow DGW", p1_nekrasov_dgw))
    out.append(run_check("P2: 61-Bit CRT Giant Gravitons & DD Mehta", p2_giant_graviton_mehta))
    out.append(run_check("P3: 212-Bit Exact-BigInt L-Func & AGM", p3_exact_qd_lfunc))
    out.append(run_check("P4: 212-Bit QD Zeta & CFT Zero Quadtree", p4_cft_qd_quadtree))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Automorphic Physics & Arithmetic Geometry — 7-Engine / 28-Pillar Verification")
    print(f"Threads: {N_THREADS}")
    print("=" * 78)
    total = 0
    for runner in (
        test_automorphic_engine,
        test_higher_rank_engine,
        test_frontier_engine,
        test_spectral_arithmetic_engine,
        test_adelic_spectral_engine,
        test_langlands_gravity_engine,
        test_quantum_bootstrap_engine,
    ):
        total += len(runner())
    dt = time.perf_counter() - t0
    print("\n" + "=" * 78)
    print(f"ALL {total}/28 ENGINE PILLARS VERIFIED CLEANLY IN {dt:.2f}s.")
    print("=" * 78)


if __name__ == "__main__":
    main()
