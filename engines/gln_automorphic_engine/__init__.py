"""
gln_automorphic_engine v1.0.2 — High-Performance Computational Engine for Automorphic Forms,
Motivic Frobenius Geometry, High-Precision L-Functions, and Modular p-Curvature.

Author: Cameron Buccellato (2026)

Four Strict IEEE-754 C11 + 106-bit Double-Double Pillars (macOS / Apple Silicon):
  1. automorphic_spectral — 2D SL_2(Z), Gamma_0*(2,3), Gamma(2), 3D Bianchi Z[i] & 4-sector Z[omega],
                            Phase-2 DST/DCT/FFT extraction, & 2D hyperbolic Watson integrals
  2. motivic_frobenius    — O(p log p) universal BCM hypergeometric motives (auto-dd to p=200k+),
                            O(p log p) CY3_2SF Sp(4)<->SO(5) Yang duality, O(p^2 log p) F_{p^2} CY3_1SF,
                            & 10-group exact Sato-Tate courtroom (analytic 1D CDFs + discrete-atom KS)
  3. lfunction_core       — Universal degree 1..8 106-bit Double-Double Dokchitser/Mellin-Barnes L-engine
                            with Rubinstein exponential rotation, Hardy Z(t), critical-line zero locator,
                            unknown conductor/eps discovery, & C11 deg-4/6/8 Dirichlet series builders
  4. pcurvature_oracle    — Parallel C11 Challenge.lean:35722 PCurvatureTheory.higher (r=1..8),
                            exact Laguerre-Forsyth W_3/W_4 invariants, sqfree(-det B_p),
                            Hasse-Witt kernel-degree tracker, & namespace-aware Challenge.lean AST auditor.
"""

from ._core import DEFAULT_THREADS, LIB_PATH, primes_up_to
from .automorphic_spectral import (
    bianchi_basis_pairs,
    build_fundamental_domain_grid,
    compute_watson_integrals,
    eval_maass_on_grid,
    extract_bianchi_3d_phase2,
    extract_maass_2d_phase2,
    k_scaled,
    refine_bianchi_3d,
    refine_gamma2_dirichlet,
    refine_maass_2d,
    scan_bianchi_3d_atlas,
    scan_maass_2d_atlas,
    solve_bianchi_3d,
    solve_gamma2_dirichlet,
    solve_maass_2d,
)
from .lfunction_core import (
    LFunction,
    build_dirichlet_from_euler,
    build_garrett_deg8_coeffs,
    build_gsp4_dirichlet,
    build_watson_deg6_coeffs,
)
from .motivic_frobenius import (
    HYPERGEOMETRIC_FAMILIES,
    INT64_MIN,
    SATO_TATE_EXACT_MOMENTS,
    bcm_trace_all,
    bcm_trace_batch,
    cy3_1sf_euler_batch,
    cy3_2sf_euler_batch,
    sato_tate_courtroom,
)
from .pcurvature_oracle import (
    AUDITED_SEMANTIC_GUARDRAILS,
    DEFAULT_GLN_DIR,
    GlnChallengeOracle,
    clear_ode_denominators,
    laguerre_forsyth_invariants,
    pcurvature_batch,
    pcurvature_single_diagnostics,
    theta_op_to_dz_coeffs,
)

__version__ = "1.0.2"

__all__ = [
    "__version__",
    "DEFAULT_THREADS",
    "LIB_PATH",
    "primes_up_to",
    # Pillar 1
    "k_scaled",
    "solve_maass_2d",
    "refine_maass_2d",
    "scan_maass_2d_atlas",
    "extract_maass_2d_phase2",
    "solve_gamma2_dirichlet",
    "refine_gamma2_dirichlet",
    "bianchi_basis_pairs",
    "solve_bianchi_3d",
    "refine_bianchi_3d",
    "scan_bianchi_3d_atlas",
    "extract_bianchi_3d_phase2",
    "build_fundamental_domain_grid",
    "eval_maass_on_grid",
    "compute_watson_integrals",
    # Pillar 2
    "HYPERGEOMETRIC_FAMILIES",
    "INT64_MIN",
    "SATO_TATE_EXACT_MOMENTS",
    "bcm_trace_all",
    "bcm_trace_batch",
    "cy3_2sf_euler_batch",
    "cy3_1sf_euler_batch",
    "sato_tate_courtroom",
    # Pillar 3
    "LFunction",
    "build_dirichlet_from_euler",
    "build_gsp4_dirichlet",
    "build_watson_deg6_coeffs",
    "build_garrett_deg8_coeffs",
    # Pillar 4
    "AUDITED_SEMANTIC_GUARDRAILS",
    "DEFAULT_GLN_DIR",
    "GlnChallengeOracle",
    "theta_op_to_dz_coeffs",
    "clear_ode_denominators",
    "laguerre_forsyth_invariants",
    "pcurvature_batch",
    "pcurvature_single_diagnostics",
]
