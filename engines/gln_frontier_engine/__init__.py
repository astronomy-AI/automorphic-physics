"""
gln_frontier_engine v1.0.2
==========================
Four-pillar strict IEEE-754 C11 + 212-bit Quad-Double (~64-digit) computational engine
for Picard-Fuchs geometry, hyperbolic 3-manifolds, and high-weight resurgent L-functions.

Author: Cameron Buccellato (2026)

Four Pillars (macOS / Apple Silicon + Accelerate):
  1. cy3_frobenius      — Universal C11 p-adic Frobenius deformation & O(p) mod-p^4 Gross-Koblitz (weight <= 7)
  2. picard_fuchs_qd    — 212-bit Quad-Double Picard-Fuchs analytic continuation (order 135) & monodromy
  3. hyperbolic_3d      — Parallel C11 H^3 closed geodesic BFS, Wilson-spool determinants, Riley Dehn filling,
                          & congruence Bianchi Maass solver
  4. resurgent_lfunc_qd — Parallel 212-bit Quad-Double high-mu/high-t L-function engine (LFunctionQD)
                          & 60-digit Riemann zeta / Eisenstein / resurgent duality suite
"""
from ._core import (
    INT64_MIN,
    dylib_provenance,
    primes_up_to,
    mpf_to_qd4,
    qd4_to_mpf,
    mpc_to_cqd8,
    cqd8_to_mpc,
)
from .cy3_frobenius import (
    HYPERGEOM_14_CY3,
    hypergeom_operator,
    build_mcgovern_cicy5299_operator,
    build_aesz34_hulek_verrill_operator,
    cy3_frobenius_targets,
    cy3_frobenius_census,
    gross_koblitz_trace_batch,
)
from .picard_fuchs_qd import (
    theta_op_to_dz_polys,
    qd_eval_transcendentals,
    pf_mum_frobenius_qd,
    pf_continue_paths_qd,
    pf_monodromy_matrix_qd,
    cy3_bh_entropy_from_periods,
)
from .hyperbolic_3d import (
    k_scaled,
    weeks_generators,
    m004_dehn_filling_generators,
    compact_h3_geodesics,
    selberg_trace_3d_spike,
    wilson_spool_1loop,
    wilson_spool_smooth_continuation,
    wilson_spool_dedekind_core_asymptote,
    CongruenceBianchiGroup,
)
from .resurgent_lfunc_qd import (
    LFunctionQD,
    qd_zeta_batch,
    qd_polish_riemann_zeros,
    qd_eisenstein_sl2z_batch,
    stanford_yan_rh_anatomy,
    typeiib_resurgence_qd,
    genus_g_narain_saddle_qd,
)

__version__ = "1.0.2"

__all__ = [
    "__version__",
    "INT64_MIN",
    "dylib_provenance",
    "primes_up_to",
    "mpf_to_qd4",
    "qd4_to_mpf",
    "mpc_to_cqd8",
    "cqd8_to_mpc",
    "HYPERGEOM_14_CY3",
    "hypergeom_operator",
    "build_mcgovern_cicy5299_operator",
    "build_aesz34_hulek_verrill_operator",
    "cy3_frobenius_targets",
    "cy3_frobenius_census",
    "gross_koblitz_trace_batch",
    "theta_op_to_dz_polys",
    "qd_eval_transcendentals",
    "pf_mum_frobenius_qd",
    "pf_continue_paths_qd",
    "pf_monodromy_matrix_qd",
    "cy3_bh_entropy_from_periods",
    "k_scaled",
    "weeks_generators",
    "m004_dehn_filling_generators",
    "compact_h3_geodesics",
    "selberg_trace_3d_spike",
    "wilson_spool_1loop",
    "wilson_spool_smooth_continuation",
    "wilson_spool_dedekind_core_asymptote",
    "CongruenceBianchiGroup",
    "LFunctionQD",
    "qd_zeta_batch",
    "qd_polish_riemann_zeros",
    "qd_eisenstein_sl2z_batch",
    "stanford_yan_rh_anatomy",
    "typeiib_resurgence_qd",
    "genus_g_narain_saddle_qd",
]
