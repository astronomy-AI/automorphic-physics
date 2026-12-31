"""
gln_higher_rank_engine v1.0.2
=============================
Strict IEEE-754 C11 + Exact Algebraic Higher-Rank Automorphic, Non-Hypergeometric Motivic,
General-Rank Grothendieck-Katz p-Curvature, & Split-Reductive Arthur/Unitary Engine.

Author: Cameron Buccellato (2026)

Four Pillars (macOS / Apple Silicon):
  1. siegel_sp4        — Parallel 62-bit Montgomery 3D/1D NTT Sp_4(Z) Siegel modular forms (k<=32),
                         Hecke T(p), Andrianov spinor P_p(X), Rubinstein-rotated spinor L-functions,
                         & two-method 1/Phi_10 DVV black-hole microstates.
  2. motivic_varieties — Parallel Mestre-Shanks BSGS elliptic surfaces / K3s (F_p, F_{p^2}, F_{p^3}),
                         twist-free quartic Jacobians, arbitrary hyperelliptic curves & (Z/2)^k covers,
                         and 27-group 1D & 2D Joint (a_1, a_2) Higher-Rank Sato-Tate courtroom.
  3. katz_pcurvature   — Parallel shrinking-horizon pointwise companion (r=1..32, O(r p^2)),
                         global polynomial F_p[x] & inert quadratic-field F_{p^2}[x] (r=1..16),
                         automated 8-phase Katz classifier, Leverrier-Faddeev eigenvectors,
                         operator-kernel invariance, CRT ODE reconstructor, & InCoordinates flatness.
  4. reductive_arthur  — All-9-Cartan-types (A..G) Chevalley algebras with parallel exhaustive Jacobi,
                         2-prime Bala-Carter sl_2-triples, exact branch-and-bound Hee Oh (2002),
                         Ciubotaru (2608.05767) generic unitary ceilings, & grouped parabolic poles.
"""
from ._core import (
    CRTReconstructor,
    DEFAULT_THREADS,
    NTT_PRIMES,
    NTT_ROOTS,
    __version__,
    dylib_provenance,
    primes_up_to,
)
from .katz_pcurvature import (
    classify_katz_phase,
    crt_reconstruct_borel_riccati,
    leverrier_faddeev_eigenvectors,
    pcurvature_global_matrix,
    pcurvature_global_primitive_matrix,
    pcurvature_pointwise_companion,
    pcurvature_pointwise_matrix,
    pcurvature_quad_field,
    scalar_ode_to_companion,
    theta_op_to_dz_coeffs,
    verify_in_coordinates_flatness,
    verify_operator_kernel_invariance,
)
from .motivic_varieties import (
    ALL_26_SATO_TATE_GROUPS,
    box_k3_reg_frobenius_batch,
    box_k3_reg_weierstrass_coeffs,
    elliptic_ap_fp,
    elliptic_surface_frobenius_batch,
    higher_rank_sato_tate_courtroom,
    hyperelliptic_euler_batch,
    multicover_z2k_batch,
    quartic_to_weierstrass_jacobian,
    raw_quartic_surface_fp,
    sato_tate_haar_samples,
)
from .reductive_arthur import (
    SplitReductiveGroup,
    bourbaki_cartan_matrix,
    cartan_symmetrizer,
)
from .siegel_sp4 import (
    SiegelFormCRT,
    build_igusa_generators,
    build_maass_jacobi_tables,
    build_sl2_eisenstein_and_delta,
    build_spinor_dirichlet_series,
    decompose_siegel_cusp_space,
    dvv_bh_microstates,
    eval_spinor_L,
    find_spinor_L_zeros,
    poly_mul_exact_crt,
)

__all__ = [
    "__version__",
    "DEFAULT_THREADS",
    "NTT_PRIMES",
    "NTT_ROOTS",
    "CRTReconstructor",
    "dylib_provenance",
    "primes_up_to",
    # Pillar 1: siegel_sp4
    "poly_mul_exact_crt",
    "build_sl2_eisenstein_and_delta",
    "build_maass_jacobi_tables",
    "SiegelFormCRT",
    "build_igusa_generators",
    "decompose_siegel_cusp_space",
    "build_spinor_dirichlet_series",
    "eval_spinor_L",
    "find_spinor_L_zeros",
    "dvv_bh_microstates",
    # Pillar 2: motivic_varieties
    "quartic_to_weierstrass_jacobian",
    "raw_quartic_surface_fp",
    "elliptic_ap_fp",
    "elliptic_surface_frobenius_batch",
    "box_k3_reg_weierstrass_coeffs",
    "box_k3_reg_frobenius_batch",
    "hyperelliptic_euler_batch",
    "multicover_z2k_batch",
    "sato_tate_haar_samples",
    "ALL_26_SATO_TATE_GROUPS",
    "higher_rank_sato_tate_courtroom",
    # Pillar 3: katz_pcurvature
    "scalar_ode_to_companion",
    "theta_op_to_dz_coeffs",
    "pcurvature_pointwise_companion",
    "pcurvature_pointwise_matrix",
    "pcurvature_global_matrix",
    "pcurvature_global_primitive_matrix",
    "pcurvature_quad_field",
    "classify_katz_phase",
    "leverrier_faddeev_eigenvectors",
    "verify_operator_kernel_invariance",
    "crt_reconstruct_borel_riccati",
    "verify_in_coordinates_flatness",
    # Pillar 4: reductive_arthur
    "bourbaki_cartan_matrix",
    "cartan_symmetrizer",
    "SplitReductiveGroup",
]
