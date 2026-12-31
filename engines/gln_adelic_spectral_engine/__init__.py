"""
gln_adelic_spectral_engine v1.0.2
=================================
Strict IEEE-754 C11 + Accelerate BLAS/LAPACK + 106-bit Double-Double engine for
Adelic Bruhat-Tits Forests, 2D Ramanujan Buildings, Real-Time Spectral Chaos, and Strong Artin L-Functions.

Author: Cameron Buccellato (2026)

Four Pillars (macOS / Apple Silicon + Accelerate):
  1. adelic_forest_brandt      — Double-coset/conjugate-folded BLAS3 Hurwitz & multi-component Pizer
                                 definite quaternion Brandt forests B_{q0,infty} (h >= 1, weight-2
                                 Eisenstein projection), exact all-order Kesten-McKay & Sato-Tate CFKRS
                                 shift-integral moments (M = 1..5), & meromorphic CFKRS dual-term
                                 higher-degree L-ramp engine (d = 2..8, self-dual & non-self-dual).
  2. ramanujan_buildings_qldpc — C11 finite-field LSV 2D A_2 Ramanujan complexes PGL_3(F_q)/PSL_3(F_q),
                                 full-spectrum commuting normal-matrix Kang-Li 2D complex RH certifier,
                                 parallel bitwise 1-cochain Garland Hodge Laplacian (Delta_1^up) Lanczos
                                 with exact Rayleigh gradient-energy diagnostics, LPS p-adic BTZ graphs,
                                 C_2 symplectic links W(3,q), & 64-bit word-packed GF(2) native C11
                                 true quantum CSS logical-error-rate (LER) decoder.
  3. realtime_sff_kloosterman  — Parallel multiplicative-CRT Kloosterman sums S(m,n;c), exact Bessel-
                                 duality zero-truncation Lorentzian spinning RMT_2 / Poincare evaluator &
                                 uncapped Maass-atlas completeness spectrometer, 106-bit DD compensated
                                 exponential sum, 7-term Gabcke (C0..C6 Chebyshev) Riemann-Siegel Z(t) &
                                 continuous bi-tangent GL(1,A) convex-hull scanner, & Hurwitz/Dirichlet L.
  4. galois_artin_strong       — Parallel 128-bit-safe C11 F_p[x] distinct-degree factorization & exact
                                 F_{p^d} / 2-adic mod-4 Frobenius-Hensel Vandermonde discriminant-sign
                                 classifier (A_5, Klein PSL_2(F_7)), non-solvable GL_2..GL_6 Strong Artin
                                 complex Dirichlet builder, & finite-group vs. Haar spherical t-design courtroom.
"""
from ._core import (
    DYLIB_PATH,
    LIB,
    USE_UBSAN,
    dylib_provenance,
    is_prime,
    kronecker_symbol,
    primes_up_to,
    resolve_threads,
)
from .adelic_forest_brandt import (
    DefiniteQuaternionForest,
    HurwitzBrandtForest,
    build_a4_invariant_subspace,
    build_jy_real_decomp,
    cfkrs_dual_term_ramp_ratio,
    cfkrs_shift_integral_moment,
    compute_cfkrs_arithmetic_constants,
    enum_quaternary_norm,
    eval_wigner_D_single,
    exact_local_km_st_factors,
    hurwitz_double_cosets,
)
from .galois_artin_strong import (
    ARTIN_EULER_TABLES,
    STRONG_ARTIN_CATALOG,
    build_artin_lfunc_data,
    build_complex_dirichlet,
    classify_frobenius_classes,
    galois_frobenius_batch,
    spherical_tdesign_courtroom,
)
from .ramanujan_buildings_qldpc import (
    analyze_css_code,
    build_c2_symplectic_link_w3q,
    build_homological_2d_css_code,
    build_hypergraph_product_css,
    build_lps_btz_graph,
    build_lsv_pgl3_complex,
    build_sipser_spielman_code,
    certify_kang_li_2d_rh,
    compute_garland_hodge_gap,
    decode_bitflip_mc,
    decode_css_logical_mc,
    gf2_rank,
    oppenheim_blomer_brumley_oracle,
)
from .realtime_sff_kloosterman import (
    audit_maass_atlas_completeness,
    bessel_j_array,
    davenport_heilbronn_susceptibility,
    dd_compensated_exp_sum,
    dirichlet_L_batch,
    extract_gl1_phase_staircase,
    hurwitz_zeta_batch,
    kloosterman_asymp_C,
    kloosterman_table,
    poincare_lorentzian_batch,
    riemann_siegel_Z,
    scan_zeta_fhk_blocks,
)

__version__ = "1.0.2"

__all__ = [
    "__version__",
    "LIB",
    "USE_UBSAN",
    "DYLIB_PATH",
    "dylib_provenance",
    "primes_up_to",
    "is_prime",
    "kronecker_symbol",
    "resolve_threads",
    # Pillar 1
    "build_jy_real_decomp",
    "eval_wigner_D_single",
    "enum_quaternary_norm",
    "hurwitz_double_cosets",
    "build_a4_invariant_subspace",
    "HurwitzBrandtForest",
    "DefiniteQuaternionForest",
    "exact_local_km_st_factors",
    "compute_cfkrs_arithmetic_constants",
    "cfkrs_shift_integral_moment",
    "cfkrs_dual_term_ramp_ratio",
    # Pillar 2
    "build_lsv_pgl3_complex",
    "certify_kang_li_2d_rh",
    "compute_garland_hodge_gap",
    "build_lps_btz_graph",
    "build_c2_symplectic_link_w3q",
    "oppenheim_blomer_brumley_oracle",
    "gf2_rank",
    "analyze_css_code",
    "build_homological_2d_css_code",
    "build_hypergraph_product_css",
    "build_sipser_spielman_code",
    "decode_bitflip_mc",
    "decode_css_logical_mc",
    # Pillar 3
    "kloosterman_table",
    "bessel_j_array",
    "poincare_lorentzian_batch",
    "kloosterman_asymp_C",
    "audit_maass_atlas_completeness",
    "dd_compensated_exp_sum",
    "riemann_siegel_Z",
    "scan_zeta_fhk_blocks",
    "extract_gl1_phase_staircase",
    "hurwitz_zeta_batch",
    "dirichlet_L_batch",
    "davenport_heilbronn_susceptibility",
    # Pillar 4
    "STRONG_ARTIN_CATALOG",
    "ARTIN_EULER_TABLES",
    "galois_frobenius_batch",
    "build_complex_dirichlet",
    "classify_frobenius_classes",
    "build_artin_lfunc_data",
    "spherical_tdesign_courtroom",
]
