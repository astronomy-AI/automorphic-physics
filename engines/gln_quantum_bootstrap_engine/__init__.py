"""
gln_quantum_bootstrap_engine v1.0.1
===================================
Strict IEEE-754 C11 + 106-bit Double-Double + 212-bit Quad-Double + Accelerate Engine
for 4D N=4 SYM Nekrasov Localization, Giant-Graviton Matrix Models & All-3-Class RMT,
Exact Big-Integer 212-bit L-Functions, & CFT L-Function Complex-Plane Zero Certification.

Author: Cameron Buccellato (2026)

Four Orthogonal Pillars:
  1. `nekrasov_sym_spectrometer`: Pair-memoized 28T 106-bit DD U(2)/U(3)/U(4) Nekrasov localization,
     exact analytic C/H/LapH SU(N) correlators, zero-overflow DD DGW B_{SU(N)}(t) & lattice,
     and 28T 106-bit DD Hejhal Maass polisher (28+ exact digits).
  2. `giant_graviton_rmt_crt`: 28T 128-bit-bitmask Slater multi-prime 61-bit CRT Free-Fermion
     giant-graviton matrix-model solver (SU(N)/U(N), arXiv:2603.20083), exact 106-bit DD D3-brane
     Laplace integral & Mehta GOE/GUE/GSE Sigma^2 / inter-cell covariance, 28T Accelerate
     Dumitriu-Edelman O(N^2) tridiagonal beta-ensemble MC, & 50-digit Blaschke spectral-edge bounds.
  3. `exact_arith_lfunc_qd`: True 212-bit Quad-Double (~64-digit) Exact-Big-Integer & Algebraic-Field
     L-Function Engine (zero float64 truncation: Lavrik deg-2 up to k<=120+ & dyadic-band
     saddle-optimal Dokchitser deg 1..8), QD multiplicative Dirichlet builder, critical-line
     zero/Lehmer-pair finder, & 64-digit elliptic AGM periods / Shimura modular degree.
  4. `cft_lfunc_zero_cert`: 28T 212-bit QD zeta/Hurwitz/completed SL(2,Z) Eisenstein E_s*(tau),
     28T C11 direct 2D fundamental-domain Rankin-Selberg unfolding for Virasoro CFTs (complex s!),
     28T zero-miss adaptive complex-plane Argument-Principle quadtree zero certifiers with automatic
     Bohr-Kronecker sup Re(rho) ceilings, & 60-digit Chowla-Selberg high-T y^{3/4} resummation.
"""
from __future__ import annotations

__version__ = "1.0.1"

from ._core import IS_UBSAN, LOADED_LIB_PATH
from .nekrasov_sym_spectrometer import (
    build_fd_grid_dd,
    build_sun_cartan_grid,
    compute_nekrasov_un_dd,
    dd_k_ir_scaled_batch,
    dgw_B_sun_dd,
    eval_dgw_sun_lattice_dd,
    eval_maass_grid_dd,
    eval_sun_correlators_dd,
    polish_maass_form_dd,
)
from .giant_graviton_rmt_crt import (
    DEFAULT_CRT_PRIMES_61BIT,
    blaschke_spectral_edge_bounds,
    discrete_schrodinger_clk,
    dumitriu_edelman_rmt_mc,
    eval_d3_brane_laplace_dd,
    mehta_covariance_dd,
    mehta_sigma2_dd,
    reconstruct_giant_graviton_Ps_polynomials,
    solve_free_fermion_giant_crt,
)
from .exact_arith_lfunc_qd import (
    ExactLFunctionQD,
    build_dirichlet_deg2_qd,
    build_dirichlet_sym2_qd,
    elliptic_periods_agm_qd,
    kronecker_symbol,
    shimura_modular_degree_qd,
    twist_dirichlet_qd,
)
from .cft_lfunc_zero_cert import (
    bohr_kronecker_supremum_dirichlet_poly,
    certify_dirichlet_poly_zeros,
    certify_narain_cm_zeros,
    certify_narain_general_zeros,
    chowla_selberg_highT_resummation_qd,
    eisenstein_sl2z_qd_batch,
    eval_zcirc_grid,
    hurwitz_zeta_qd_batch,
    make_fd_grid_f64,
    narain_cm_kronecker_supremum,
    rs_unfold_2d_batch,
    zeta_qd_batch,
)

__all__ = [
    "__version__",
    "IS_UBSAN",
    "LOADED_LIB_PATH",
    # Pillar 1
    "build_sun_cartan_grid",
    "compute_nekrasov_un_dd",
    "eval_sun_correlators_dd",
    "dgw_B_sun_dd",
    "eval_dgw_sun_lattice_dd",
    "polish_maass_form_dd",
    "eval_maass_grid_dd",
    "build_fd_grid_dd",
    "dd_k_ir_scaled_batch",
    # Pillar 2
    "DEFAULT_CRT_PRIMES_61BIT",
    "solve_free_fermion_giant_crt",
    "reconstruct_giant_graviton_Ps_polynomials",
    "discrete_schrodinger_clk",
    "eval_d3_brane_laplace_dd",
    "mehta_sigma2_dd",
    "mehta_covariance_dd",
    "dumitriu_edelman_rmt_mc",
    "blaschke_spectral_edge_bounds",
    # Pillar 3
    "ExactLFunctionQD",
    "kronecker_symbol",
    "build_dirichlet_deg2_qd",
    "build_dirichlet_sym2_qd",
    "twist_dirichlet_qd",
    "elliptic_periods_agm_qd",
    "shimura_modular_degree_qd",
    # Pillar 4
    "zeta_qd_batch",
    "hurwitz_zeta_qd_batch",
    "eisenstein_sl2z_qd_batch",
    "bohr_kronecker_supremum_dirichlet_poly",
    "narain_cm_kronecker_supremum",
    "certify_dirichlet_poly_zeros",
    "certify_narain_cm_zeros",
    "certify_narain_general_zeros",
    "make_fd_grid_f64",
    "eval_zcirc_grid",
    "rs_unfold_2d_batch",
    "chowla_selberg_highT_resummation_qd",
]
