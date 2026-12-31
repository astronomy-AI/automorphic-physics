"""
gln_langlands_gravity_engine v1.0.1
===================================
Strict IEEE-754 C11 + 640-Bit Fixed-Limb Engine (~192 decimal digits) for
Higher-Rank Non-Self-Dual Maass Bootstraps, 4D Black-Hole Mock-Jacobi Petersson
Projections, Metaplectic Kloosterman-Rademacher Physics, & 8D SUGRA / AdS_5 Cocycles.

Author: Cameron Buccellato (2026)

  Pillar 1 (nondual_maass_bootstrap):
    Higher-Rank Non-Self-Dual & Non-Algebraic Automorphic L-Functions (deg 1..16) & Twisted-AFE
    Bootstrap (SL(3,Z), Sp(4,Z) Siegel-Maass, SL(4,Z), Deg-9 GL(3)xGL(3), Deg-12 GL(4)xGL(3)),
    Complex Chiral Sato-Tate & Exact Macdonald p-adic Plancherel Courtroom, & GRH Zero/GUE Atlas.

  Pillar 2 (mock_jacobi_petersson):
    Exact 4D Quantum Black-Hole Mock-Modular, Jacobi, & 5-CHL Z_N / 1/Phi_10 O(m^2) CRT Recurrence,
    Eichler-Zagier J_{2,m}^{weak} & arbitrary-dim Skoruppa-Zagier J_{2,m}^{cusp} Hecke Splitter,
    & 28T Strict-C11 640-Bit (~192-Digit) Orthogonal DCT-I Regularized Petersson Projector.

  Pillar 3 (metaplectic_rademacher):
    Metaplectic & Weil-Representation AdS_2/Z_c Kloosterman-Rademacher Engine: O(c log c) Quadratic
    Gauss-Sum Weil Kloosterman K_c^{(m)} (arbitrary m >= 1), Dedekind-eta^r / M_24 / Classical
    Kloosterman, Overflow-Safe Log-Scaled Bessel I_nu(x), & 5-Regime Sharp/Smooth-Shell Analyzer.

  Pillar 4 (sl3_sugra_cocycles):
    640-Bit (~150-Digit) SL(3,Z) Epstein-Eisenstein E_{[10];s} (incl. cured GRV Eq. B.47),
    3D Lattice Terras-Ewald Epstein Zeta (arbitrary SPD 3x3 Gram), 2D A_2 Double-RH Cauchy Box,
    AdS_5 x S^5 Elliptic Gamma 1-Cocycles & Universal Order-3 Dedekind Law, & Order-3 Saddle Sieve.
"""
from ._core import __version__, is_ubsan_active, val_to_bf640_single, bf640_to_mpf, sieve_primes

from .nondual_maass_bootstrap import (
    HigherRankRubinsteinL,
    build_higher_rank_dirichlet,
    primitive_dirichlet_chars,
    bootstrap_gl3_maass,
    bootstrap_sp4_maass,
    bootstrap_gl4_maass,
    rankin_selberg_product_L,
    satake_roots_gl3,
    satake_roots_sp4,
    satake_roots_gl4,
    steiner_deltoid_disc,
    macdonald_plancherel_second_moment,
    higher_rank_sato_tate_courtroom,
    zero_spacing_gue_courtroom,
    FKL_SL3Z_TABLE1,
    FKL_SP4Z_TABLE2,
    FKL_SL4Z_TABLE3,
)

from .mock_jacobi_petersson import (
    chl_phi_inv_exact,
    yamauchi_cusp_dim_prime,
    ez_weak_dim,
    extract_skoruppa_zagier_cusp_eigenforms,
    reconstruct_W_weak_crt,
    reconstruct_dmz_K_crt,
    compute_regularized_petersson_bf640,
    elliptic_curve_periods_exact,
    build_hurwitz_H_frac,
)

from .metaplectic_rademacher import (
    dedekind_12ks,
    kl_weil_batch,
    kl_m24_batch,
    kl_eta_power_batch,
    kl_classical_batch,
    bessel_i_scaled,
    rademacher_cumulative_dd,
    rademacher_m24_microstates,
    weil_smooth_shell_cancellation,
)

from .sl3_sugra_cocycles import (
    sl3_e10_exact,
    epstein_3d_ewald_exact,
    canonical_3d_lattice_gram,
    elliptic_gamma_batch_exact,
    felder_varchenko_Q,
    universal_order3_dedekind_C,
    verify_order3_cocycle_exact,
    sl3_double_rh_cauchy_box_exact,
    order3_saddle_sieve,
    order3_mellin_bandpass_grh,
    order3_H6_factor,
    order3_estermann_cascade_exponents,
)

__all__ = [
    "__version__",
    "is_ubsan_active",
    "val_to_bf640_single",
    "bf640_to_mpf",
    "sieve_primes",
    # Pillar 1
    "HigherRankRubinsteinL",
    "build_higher_rank_dirichlet",
    "primitive_dirichlet_chars",
    "bootstrap_gl3_maass",
    "bootstrap_sp4_maass",
    "bootstrap_gl4_maass",
    "rankin_selberg_product_L",
    "satake_roots_gl3",
    "satake_roots_sp4",
    "satake_roots_gl4",
    "steiner_deltoid_disc",
    "macdonald_plancherel_second_moment",
    "higher_rank_sato_tate_courtroom",
    "zero_spacing_gue_courtroom",
    "FKL_SL3Z_TABLE1",
    "FKL_SP4Z_TABLE2",
    "FKL_SL4Z_TABLE3",
    # Pillar 2
    "chl_phi_inv_exact",
    "yamauchi_cusp_dim_prime",
    "ez_weak_dim",
    "extract_skoruppa_zagier_cusp_eigenforms",
    "reconstruct_W_weak_crt",
    "reconstruct_dmz_K_crt",
    "compute_regularized_petersson_bf640",
    "elliptic_curve_periods_exact",
    "build_hurwitz_H_frac",
    # Pillar 3
    "dedekind_12ks",
    "kl_weil_batch",
    "kl_m24_batch",
    "kl_eta_power_batch",
    "kl_classical_batch",
    "bessel_i_scaled",
    "rademacher_cumulative_dd",
    "rademacher_m24_microstates",
    "weil_smooth_shell_cancellation",
    # Pillar 4
    "sl3_e10_exact",
    "epstein_3d_ewald_exact",
    "canonical_3d_lattice_gram",
    "elliptic_gamma_batch_exact",
    "felder_varchenko_Q",
    "universal_order3_dedekind_C",
    "verify_order3_cocycle_exact",
    "sl3_double_rh_cauchy_box_exact",
    "order3_saddle_sieve",
    "order3_mellin_bandpass_grh",
    "order3_H6_factor",
    "order3_estermann_cascade_exponents",
]
