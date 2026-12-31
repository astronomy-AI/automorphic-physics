"""
gln_spectral_arithmetic_engine v1.0.2
4th Orthogonal Strict IEEE-754 C11 + Python Engine for the `gln` Physics & Math Discovery Track
(complementing gln_automorphic_engine, gln_higher_rank_engine, and gln_frontier_engine):

  - Pillar 1 (`modular_symbols`): Universal exact classical modular symbols S_k(Gamma_0(N), chi)
    for ALL weights k >= 2, levels N >= 1, trivial/quadratic/cyclotomic Nebentypus chi,
    exact cuspidal boundary map, Atkin-Lehner W_Q, and automatic rational + irrational decomposition.
  - Pillar 2 (`kloosterman_hadamard`): Packed half-length Radix-4 106-bit DD Kloosterman &
    O(p log p) Bluestein Hyper-Kloosterman Kl_n (n >= 2) FFT, Multi-Loop Banana CY_{L-1} traces
    & all-t blind attractor scanner, and Universal Elliptic Hadamard CY3 engine (F_p, F_{p^2},
    & O(p log p) 62-bit Montgomery NTT simultaneous All-t fiber scanner).
  - Pillar 3 (`siegel_deep_hecke`): Self-contained C11 1D-NTT Jacobi + Pre-Montgomery 1+2-factor
    Siegel Sp_4(Z) engine through k = 36 (c = 72 Witten Pure 3D Gravity octic field!), featuring
    the O(p^4 / 6) Andrianov Reduced-Coset mu_p Breakthrough (100,000x faster than O(p^6), pushing
    full degree-4 spinor Euler factors to p <= 199+ and lambda_p to p <= 1009+!) + Böcherer batch.
  - Pillar 4 (`maass_chaos_fast`): O(1)-in-R Steepest-Descent K_{iR}(u) & complex K_{iR}(x+iy),
    precomputed-pullback BLAS/LAPACK High-R SL_2(Z) Maass scanner + parallel in-C11 root refiner,
    arbitrary-level multi-cusp congruence Gamma_0(N, chi) Maass solver, & C11 Sym^2 convolution.
"""
from ._core import LIB, USE_UBSAN, kronecker_symbol, primes_up_to, resolve_threads, validate_kronecker_conductor
from .modular_symbols import (
    ModularSymbolsSpace,
    make_kronecker_chi_table,
    solve_newform_ap,
)
from .kloosterman_hadamard import (
    HADAMARD_ENDPOINTS,
    HADAMARD_FAMILIES,
    banana_all_t_scan,
    banana_traces_fp,
    hadamard_all_t_ntt_scan,
    hadamard_alpha_batch,
    hadamard_beta_batch,
    hadamard_cy3_euler_factors,
    kl_hyper_fp,
    kl_moments_fp,
    kl_moments_fp2,
)
from .siegel_deep_hecke import (
    FastGarnerCRT,
    andrianov_coset_targets,
    build_maass_form_catalog,
    compute_T_p_matrix_on_Sk,
    compute_bocherer_batch,
    compute_eigenform_deep_spinor,
    eval_sp4_basis_targets_crt,
    generate_ntt_primes_62,
    is_fundamental_neg_disc,
    reduce_bqf,
    reduced_forms_of_disc,
    select_minimal_cusp_basis,
)
from .maass_chaos_fast import (
    Gamma0NMaassGroup,
    extract_sl2z_phase2_fast,
    k_complex,
    k_scaled_fast,
    scan_sl2z_atlas_fast,
    selberg_trace_completeness_audit,
    split_nebentypus_eigenform,
    sym2_coeffs_batch,
    venkov_steil_weyl,
)

__version__ = "1.0.2"

__all__ = [
    "__version__",
    "LIB",
    "USE_UBSAN",
    "primes_up_to",
    "resolve_threads",
    "kronecker_symbol",
    "validate_kronecker_conductor",
    # Pillar 1
    "ModularSymbolsSpace",
    "make_kronecker_chi_table",
    "solve_newform_ap",
    # Pillar 2
    "HADAMARD_FAMILIES",
    "HADAMARD_ENDPOINTS",
    "kl_moments_fp",
    "kl_moments_fp2",
    "kl_hyper_fp",
    "banana_traces_fp",
    "banana_all_t_scan",
    "hadamard_alpha_batch",
    "hadamard_all_t_ntt_scan",
    "hadamard_beta_batch",
    "hadamard_cy3_euler_factors",
    # Pillar 3
    "FastGarnerCRT",
    "generate_ntt_primes_62",
    "reduce_bqf",
    "reduced_forms_of_disc",
    "is_fundamental_neg_disc",
    "andrianov_coset_targets",
    "build_maass_form_catalog",
    "select_minimal_cusp_basis",
    "eval_sp4_basis_targets_crt",
    "compute_T_p_matrix_on_Sk",
    "compute_eigenform_deep_spinor",
    "compute_bocherer_batch",
    # Pillar 4
    "k_scaled_fast",
    "k_complex",
    "venkov_steil_weyl",
    "extract_sl2z_phase2_fast",
    "scan_sl2z_atlas_fast",
    "selberg_trace_completeness_audit",
    "split_nebentypus_eigenform",
    "Gamma0NMaassGroup",
    "sym2_coeffs_batch",
]
