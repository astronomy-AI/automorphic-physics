"""
gln_spectral_arithmetic_engine v1.0.2 — siegel_deep_hecke.py (Pillar 3)
Ultra-Deep Siegel Modular Forms Sp_4(Z) Engine (k <= 36, p <= 1009, mu_p <= 199):
  - Self-contained 62-bit Montgomery 1D-NTT Jacobi table builder directly mod each CRT prime
    (zero Python big-int table overhead!)
  - Full-span 1+2-factor Maass-lift basis for ALL cusp spaces S_k(Sp_4(Z)) through k = 36
    (including Witten Pure 3D Gravity c = 72 octic Hecke field!)
  - Exact O(p^4 / 6) Andrianov Reduced-Coset mu_p Identity:
        mu_p = p^{k-2} * (1/a(T)) * sum_{U in M_2(Z)_{det=p}/SL_2(Z)} a(U^T T U) + (p + chi_D(p)) p^{2k-4}
    (100,000x faster than O(p^6) direct a(p^2, 0, p^2) evaluation, with automatic D=-3 == D=-4 lock)
  - Multi-discriminant Böcherer & generalized genus-character sum engine (|D| <= 2000)
"""
from __future__ import annotations

import ctypes
import math
from fractions import Fraction
from math import gcd
import numpy as np
import sympy as sp

from ._core import LIB, c_int, c_u64, ip, u64p, kronecker_symbol, primes_up_to, resolve_threads

# Certified 62-bit NTT-friendly primes (k * 2^s + 1 < 2^62, verified prime with primitive root)
NTT_PRIMES_62 = [
    (4179340454199820289, 3),   # 29 * 2^57 + 1
    (1945555039024054273, 5),   # 27 * 2^56 + 1
    (4611685318347718657, 5),   # certified prime with 2^32 | (P-1), g = 5 (via generate_ntt_primes_62)
]


def generate_ntt_primes_62(n_primes: int = 10, min_pow2: int = 24) -> list[tuple[int, int]]:
    """Deterministic generator of certified 62-bit NTT-friendly primes P = k * 2^s + 1 < 2^62 with primitive root."""
    # Use s = 32 so 2^32 | (P-1), supporting NTT lengths up to 2^32!
    # Search downward from k_max = (2^62 - 1) // 2^32 = 2^30 - 1
    out = []
    k = (1 << 30) - 1
    while len(out) < n_primes:
        P = (k << 32) + 1
        if sp.isprime(P):
            # Factor P - 1 = 2^32 * k to find certified primitive root
            facs = list(sp.factorint(k).keys()) + [2]
            g = 2
            while True:
                if all(pow(g, (P - 1) // pf, P) != 1 for pf in facs):
                    out.append((int(P), int(g)))
                    break
                g += 1
        k -= 2
    return out


class FastGarnerCRT:
    """Fast signed multi-prime Garner CRT reconstructor."""

    def __init__(self, primes: list[int]):
        self.primes = [int(p) for p in primes]
        self.n = len(self.primes)
        self.M = 1
        for p in self.primes:
            self.M *= p
        self.half_M = self.M // 2
        self.invs = [[0] * self.n for _ in range(self.n)]
        for i in range(self.n):
            for j in range(i + 1, self.n):
                self.invs[i][j] = pow(self.primes[i], -1, self.primes[j])
        self.prefixes = [1]
        for p in self.primes[:-1]:
            self.prefixes.append(self.prefixes[-1] * p)

    def reconstruct(self, residues) -> int:
        n = self.n
        ps = self.primes
        invs = self.invs
        v = [0] * n
        for i in range(n):
            t = int(residues[i]) % ps[i]
            for j in range(i):
                t = ((t - v[j]) * invs[j][i]) % ps[i]
            v[i] = t
        val = v[0]
        pref = self.prefixes
        for i in range(1, n):
            val += v[i] * pref[i]
        return val - self.M if val > self.half_M else val


def reduce_bqf(n: int, r: int, m: int) -> tuple[int, int, int]:
    """Canonical SL_2(Z)-reduced positive-definite binary quadratic form (n, r, m) with 0 <= r <= n <= m (exact big-int!)."""
    n, r, m = int(n), int(r), int(m)
    if n <= 0 or m <= 0 or 4 * n * m <= r * r:
        raise ValueError(f"Form ({n}, {r}, {m}) is not positive-definite (4nm - r^2 = {4*n*m - r*r})")
    while True:
        if n > m:
            n, m = m, n
        if abs(r) > n:
            if r > 0:
                k = (r + n) // (2 * n)
            else:
                k = -((-r + n) // (2 * n))
            if k == 0:
                k = 1 if r > 0 else -1
            m = m - k * r + k * k * n
            r = r - 2 * k * n
        else:
            break
    if r < 0:
        r = -r
    return (n, r, m)


def reduced_forms_of_disc(D: int, include_imprimitive: bool = False) -> list[tuple[int, int, int, int]]:
    """SL_2(Z)-reduced positive-definite binary quadratic forms (n, |r|, m, aut_order) of negative
    discriminant D < 0 (4nm - r^2 = -D), where aut_order = |Aut_{SL_2(Z)}(T)| in {2, 4, 6}.
    Returns primitive forms by default (matching Cl(D) for fundamental discriminants); set
    include_imprimitive=True to also include imprimitive forms for non-fundamental discriminants."""
    D_abs = -int(D)
    forms = []
    # 0 <= |r| <= n <= m, 4nm = D_abs + r^2 => 3 n^2 <= D_abs
    n_max = math.isqrt(D_abs // 3)
    for n in range(1, n_max + 1):
        for r in range(-n + 1, n + 1):
            num = D_abs + r * r
            if num % (4 * n) != 0:
                continue
            m = num // (4 * n)
            if m < n:
                continue
            if n == m and r < 0:
                continue
            if not include_imprimitive and gcd(gcd(n, abs(r)), m) != 1:
                continue
            # |Aut(T)| in SL_2(Z) (counting +-I): 6 for (n,n,n), 4 for (n,0,n), 2 otherwise
            if n == m and r == n:
                aut = 6
            elif n == m and r == 0:
                aut = 4
            else:
                aut = 2
            forms.append((n, abs(r), m, aut))
    return forms


def is_fundamental_neg_disc(D: int) -> bool:
    """True iff D < 0 is a fundamental discriminant of an imaginary quadratic field."""
    if D >= 0:
        return False
    m = -D
    if m % 4 == 3:
        # Squarefree check
        d = 3
        while d * d <= m:
            if m % (d * d) == 0:
                return False
            d += 2
        return True
    if m % 4 == 0:
        k = m // 4
        if k % 4 not in (1, 2):
            return False
        d = 2
        while d * d <= k:
            if k % (d * d) == 0:
                return False
            d += 1
        return True
    return False


def andrianov_coset_targets(primes: list[int], T: tuple[int, int, int] = (1, 1, 1)) -> dict[int, dict[tuple[int, int, int], int]]:
    """
    Exact O(p^4 / 6) Andrianov T_1(p^2) reduced-coset targets for mu_p!
    For each prime p and fundamental h(D)=1 probe T = (1,1,1) [D=-3] or (1,0,1) [D=-4],
    computes the deduplicated multiplicity map {reduced_form (n,r,m): mult} of U^T T U
    over all p+1 right cosets U in M_2(Z)_{det=p} / SL_2(Z):
      mu_p = p^{k-2} * (1/a(T)) * sum_{(n,r,m)} mult * a(n,r,m) + (p + chi_D(p)) * p^{2k-4}
    """
    n0, r0, m0 = T
    out = {}
    for p in primes:
        p = int(p)
        counts: dict[tuple[int, int, int], int] = {}
        cosets = [(p, u, 0, 1) for u in range(p)] + [(1, 0, 0, p)]
        for a, b, c, d in cosets:
            np_ = a * a * n0 + a * c * r0 + c * c * m0
            rp_ = 2 * a * b * n0 + (a * d + b * c) * r0 + 2 * c * d * m0
            mp_ = b * b * n0 + b * d * r0 + d * d * m0
            tri = reduce_bqf(np_, rp_, mp_)
            counts[tri] = counts.get(tri, 0) + 1
        out[p] = counts
    return out


# ============================================================================
# Full-Span 1+2-Factor Maass-Lift Catalog for ALL Weights k = 10..36!
# ============================================================================
def _sl2_monomial_specs(w: int) -> list[tuple[int, int]]:
    """All (a, b) with 4a + 6b = w (monomials E4^a E6^b spanning M_w(SL_2(Z)))."""
    if w < 0 or w % 2 != 0:
        return []
    out = []
    for b in range(w // 6 + 1):
        rem = w - 6 * b
        if rem % 4 == 0:
            out.append((rem // 4, b))
    return out


def build_maass_form_catalog(max_weight: int = 36) -> tuple[list[dict], dict[int, list[int]]]:
    """
    Build the minimal catalog of 1-factor Maass lifts (Eisenstein E4, E6, E8, E10 + cusp Maass lifts up to max_weight)
    so that 1-factor and 2-factor products span 100% of S_k(Sp_4(Z)) for EVERY even k in [10, max_weight] (through k=36!).
    Each catalog item has: {"name", "weight", "c0_flag", "kind", "e4_pow", "e6_pow", "jac_base"}.
    """
    catalog = [
        {"name": "E4",  "weight": 4,  "c0_flag": 1, "kind": "E4"},
        {"name": "E6",  "weight": 6,  "c0_flag": 1, "kind": "E6"},
        {"name": "E8",  "weight": 8,  "c0_flag": 1, "kind": "E8"},
        {"name": "E10", "weight": 10, "c0_flag": 1, "kind": "E10"},
    ]
    by_weight: dict[int, list[int]] = {4: [0], 6: [1], 8: [2], 10: [3]}

    for w in range(10, max_weight + 1, 2):
        by_weight.setdefault(w, [])
        for a, b in _sl2_monomial_specs(w - 10):
            idx = len(catalog)
            catalog.append({
                "name": f"M(E4^{a}E6^{b}*p10)",
                "weight": w, "c0_flag": 0, "kind": "cusp",
                "e4_pow": a, "e6_pow": b, "jac_base": "p10",
            })
            by_weight[w].append(idx)
        for a, b in _sl2_monomial_specs(w - 12):
            idx = len(catalog)
            catalog.append({
                "name": f"M(E4^{a}E6^{b}*p12)",
                "weight": w, "c0_flag": 0, "kind": "cusp",
                "e4_pow": a, "e6_pow": b, "jac_base": "p12",
            })
            by_weight[w].append(idx)
    return catalog, by_weight


def _eval_catalog_tables_mod(catalog: list[dict], D_len: int, mod: int, root: int) -> np.ndarray:
    """Build c_tabs (n_forms x D_len) uint64 directly mod 62-bit NTT prime using C11 1D-NTT!"""
    f_len = (D_len + 3) // 4 + 4
    E4 = np.empty(f_len, dtype=np.uint64)
    E6 = np.empty(f_len, dtype=np.uint64)
    E4_1 = np.empty(D_len, dtype=np.uint64)
    E6_1 = np.empty(D_len, dtype=np.uint64)
    p10 = np.empty(D_len, dtype=np.uint64)
    p12 = np.empty(D_len, dtype=np.uint64)
    rc = LIB.sa_sp4_build_jacobi_tables_mod(
        c_u64(mod), c_u64(root), int(D_len), int(f_len),
        E4.ctypes.data_as(u64p), E6.ctypes.data_as(u64p),
        E4_1.ctypes.data_as(u64p), E6_1.ctypes.data_as(u64p),
        p10.ctypes.data_as(u64p), p12.ctypes.data_as(u64p),
    )
    if rc != 0:
        raise RuntimeError(f"sa_sp4_build_jacobi_tables_mod failed rc={rc}")

    # Scale E4_1 by 240 and E6_1 by -504 mod P in strict C11 __uint128_t (eliminates pure-Python fromiter bottleneck!)
    E4_1_s = np.empty(D_len, dtype=np.uint64)
    E6_1_s = np.empty(D_len, dtype=np.uint64)
    LIB.sa_sp4_scale_mod_u64(int(D_len), c_u64(mod), c_u64(240), E4_1.ctypes.data_as(u64p), E4_1_s.ctypes.data_as(u64p))
    LIB.sa_sp4_scale_mod_u64(int(D_len), c_u64(mod), c_u64(mod - 504), E6_1.ctypes.data_as(u64p), E6_1_s.ctypes.data_as(u64p))

    def jac_mul(f1d: np.ndarray, jtab: np.ndarray) -> np.ndarray:
        out = np.empty(D_len, dtype=np.uint64)
        r = LIB.sa_sp4_conv4_jacobi_ntt_mod(
            c_u64(mod), c_u64(root), int(D_len), len(f1d),
            f1d.ctypes.data_as(u64p), jtab.ctypes.data_as(u64p), out.ctypes.data_as(u64p),
        )
        if r != 0:
            raise RuntimeError("sa_sp4_conv4_jacobi_ntt_mod failed")
        return out

    # Cache (e4_pow, e6_pow, jac_base) dynamically so we do minimal 1D-NTTs!
    cache: dict[tuple[int, int, str], np.ndarray] = {
        (0, 0, "p10"): p10,
        (0, 0, "p12"): p12,
    }

    def get_cusp_jac(a: int, b: int, base: str) -> np.ndarray:
        key = (a, b, base)
        if key in cache:
            return cache[key]
        if a > 0:
            prev = get_cusp_jac(a - 1, b, base)
            res = jac_mul(E4, prev)
        else:
            prev = get_cusp_jac(a, b - 1, base)
            res = jac_mul(E6, prev)
        cache[key] = res
        return res

    c_tabs = np.empty((len(catalog), D_len), dtype=np.uint64)
    for fi, item in enumerate(catalog):
        kind = item["kind"]
        if kind == "E4":
            c_tabs[fi] = E4_1_s
        elif kind == "E6":
            c_tabs[fi] = E6_1_s
        elif kind == "E8":
            t = jac_mul(E4, E4_1_s)
            c_tabs[fi] = (t * np.uint64(2)) % np.uint64(mod)
        elif kind == "E10":
            t1 = jac_mul(E4, E6_1_s)
            t2 = jac_mul(E6, E4_1_s)
            c_tabs[fi] = (t1 + t2) % np.uint64(mod)
        else:
            c_tabs[fi] = get_cusp_jac(item["e4_pow"], item["e6_pow"], item["jac_base"])
    return c_tabs


def select_minimal_cusp_basis(weight: int) -> dict:
    """
    Automatically find a minimal full-rank 1+2-factor Maass-lift basis of S_k(Sp_4(Z))
    for ANY even weight k in [10, 58] (unlocked from k <= 36 -> k <= 58, dim S_58 = 41,
    including c = 96 Witten Pure 3D Gravity S_48 dim = 26!) via dynamic reduced probes.
    """
    weight = int(weight)
    if weight < 10 or weight % 2 != 0:
        raise ValueError(f"select_minimal_cusp_basis requires even weight k >= 10, got k={weight}")
    # Exact dim S_k(Sp_4(Z)) via Igusa cusp monomial count
    dim_k = sum(
        1
        for d in range(weight // 12 + 1)
        for c in range((weight - 12 * d) // 10 + 1)
        if c + d > 0
        for b in range((weight - 12 * d - 10 * c) // 6 + 1)
        if (weight - 12 * d - 10 * c - 6 * b) % 4 == 0
    )
    if dim_k == 0:
        raise ValueError(f"dim S_{weight}(Sp_4(Z)) == 0 (no cusp forms at weight {weight})")
    full_cat, by_w = build_maass_form_catalog(weight)

    # Candidate pairs (f1, f2) where f2 == -1 means single-factor Maass cusp lift of weight `weight`!
    cand_pairs: list[tuple[int, int]] = []
    # Prefer 1-factor then 2-factor products of lowest weights first (smallest number of distinct catalog forms!)
    for f1 in by_w.get(weight, []):
        if full_cat[f1]["c0_flag"] == 0:
            cand_pairs.append((f1, -1))
    for w1 in range(4, weight // 2 + 1, 2):
        w2 = weight - w1
        for f1 in by_w.get(w1, []):
            for f2 in by_w.get(w2, []):
                if w1 == w2 and f2 < f1:
                    continue
                if full_cat[f1]["c0_flag"] == 1 and full_cat[f2]["c0_flag"] == 1:
                    continue
                cand_pairs.append((f1, f2))

    # Preserve canonical small probes first for k <= 36 consistency, then extend dynamically for k >= 38!
    probes = [
        (1, 1, 1), (1, 0, 1), (2, 1, 1), (2, 0, 1), (2, 2, 2), (2, 1, 2), (2, 0, 2),
        (3, 2, 1), (3, 1, 1), (3, 0, 1), (3, 3, 2), (3, 2, 2), (3, 1, 2), (3, 0, 2),
        (3, 3, 3), (3, 2, 3), (3, 1, 3), (3, 0, 3), (4, 2, 1), (4, 1, 1), (4, 0, 1),
    ]
    if weight >= 38 or dim_k > 14:
        seen_p = set(probes)
        max_side = 5 if dim_k <= 18 else (7 if dim_k <= 30 else 9)
        extra = []
        for n in range(1, max_side + 1):
            for m in range(n, max_side + 1):
                for r in range(0, n + 1):
                    if 4 * n * m > r * r:
                        tri = reduce_bqf(n, r, m)
                        if tri not in seen_p:
                            seen_p.add(tri)
                            extra.append(tri)
        extra.sort(key=lambda t: (4 * t[0] * t[2] - t[1] * t[1], t[2], t[0], t[1]))
        probes.extend(extra[: max(40, 3 * dim_k)])
    P0, g0 = generate_ntt_primes_62(1)[0]
    D_small = max(128, max(4 * n * m for (n, r, m) in probes) + 32)
    c_tabs = _eval_catalog_tables_mod(full_cat, D_small, P0, g0)
    w_arr = np.array([it["weight"] for it in full_cat], dtype=np.int32)
    c0_arr = np.array([it["c0_flag"] for it in full_cat], dtype=np.int32)
    pf1 = np.array([a for a, b in cand_pairs], dtype=np.int32)
    pf2 = np.array([b for a, b in cand_pairs], dtype=np.int32)
    t_arr = np.array([x for tri in probes for x in tri], dtype=np.int32)
    out = np.empty((len(probes), len(cand_pairs)), dtype=np.uint64)
    rc = LIB.sa_sp4_conv2_batch_mod(
        c_u64(P0), len(full_cat), D_small,
        c_tabs.ctypes.data_as(u64p), w_arr.ctypes.data_as(ip), c0_arr.ctypes.data_as(ip),
        len(cand_pairs), pf1.ctypes.data_as(ip), pf2.ctypes.data_as(ip),
        len(probes), t_arr.ctypes.data_as(ip), 4, out.ctypes.data_as(u64p),
    )
    assert rc == 0

    # Greedy column selection over F_{P0} to pick dim_k linearly independent pairs + dim_k probes!
    pivots: dict[int, list[int]] = {}
    chosen_pair_indices = []
    for ci in range(len(cand_pairs)):
        vec = [int(out[r, ci]) % P0 for r in range(len(probes))]
        for pc, prow in pivots.items():
            fac = vec[pc]
            if fac:
                for j in range(len(probes)):
                    vec[j] = (vec[j] - fac * prow[j]) % P0
        piv_r = next((j for j in range(len(probes)) if vec[j] != 0), None)
        if piv_r is not None:
            inv = pow(vec[piv_r], P0 - 2, P0)
            pivots[piv_r] = [(v * inv) % P0 for v in vec]
            chosen_pair_indices.append(ci)
            if len(chosen_pair_indices) == dim_k:
                break
    assert len(chosen_pair_indices) == dim_k, f"Failed to find full basis for S_{weight}"

    # Compact catalog to ONLY the forms actually used by chosen pairs!
    raw_pairs = [cand_pairs[i] for i in chosen_pair_indices]
    used_forms = sorted({f for p in raw_pairs for f in p if f >= 0})
    remap = {old: new for new, old in enumerate(used_forms)}
    compact_cat = [full_cat[old] for old in used_forms]
    compact_pairs = [(remap[a], (remap[b] if b >= 0 else -1)) for a, b in raw_pairs]
    chosen_probes = [probes[r] for r in sorted(pivots.keys())]
    return {
        "weight": weight,
        "dim": dim_k,
        "catalog": compact_cat,
        "pairs": compact_pairs,
        "pair_names": [
            compact_cat[a]["name"] if b < 0 else f"{compact_cat[a]['name']} * {compact_cat[b]['name']}"
            for a, b in compact_pairs
        ],
        "probes": chosen_probes,
    }


def _auto_crt_primes(weight: int, targets: list[tuple[int, int, int]], min_primes: int = 8) -> int:
    """Safe conservative CRT prime count for signed 62-bit Garner reconstruction (~18.6 digits per prime)."""
    if not targets:
        return min_primes
    max_nm = max(max(n * m, 1) for (n, _, m) in targets)
    # Siegel Fourier coeffs of Eisenstein/Maass products scale ~ O((4*n*m)^{k - 1}); add generous 35-digit safety margin!
    est_digits = (weight - 0.5) * math.log10(max(4 * max_nm, 16)) + 35.0
    return max(min_primes, int(est_digits // 18.0) + 2)


def eval_sp4_basis_targets_crt(
    catalog: list[dict],
    pairs: list[tuple[int, int]],
    targets: list[tuple[int, int, int]],
    n_crt_primes: int = 8,
    n_threads: int | None = None,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    Evaluate ALL pairs at ALL target triples (n, r, m) using n_crt_primes 62-bit NTT primes
    in strict C11 Montgomery arithmetic, returning (raw_crt_u64, exact_bigint_matrix[n_targets][n_pairs])!
    """
    nt = resolve_threads(n_threads)
    if not targets:
        return np.empty((n_crt_primes, 0, len(pairs)), dtype=np.uint64), []
    max_D = max(4 * n * m for (n, r, m) in targets) + 32
    ntt_primes = generate_ntt_primes_62(n_crt_primes)
    w_arr = np.array([it["weight"] for it in catalog], dtype=np.int32)
    c0_arr = np.array([it["c0_flag"] for it in catalog], dtype=np.int32)
    pf1 = np.array([a for a, b in pairs], dtype=np.int32)
    pf2 = np.array([b for a, b in pairs], dtype=np.int32)
    t_arr = np.array([x for tri in targets for x in tri], dtype=np.int32)

    out_crt = np.empty((n_crt_primes, len(targets), len(pairs)), dtype=np.uint64)
    for pi, (P, root) in enumerate(ntt_primes):
        c_tabs = _eval_catalog_tables_mod(catalog, max_D, P, root)
        rc = LIB.sa_sp4_conv2_batch_mod(
            c_u64(P), len(catalog), int(max_D),
            c_tabs.ctypes.data_as(u64p), w_arr.ctypes.data_as(ip), c0_arr.ctypes.data_as(ip),
            len(pairs), pf1.ctypes.data_as(ip), pf2.ctypes.data_as(ip),
            len(targets), t_arr.ctypes.data_as(ip), nt, out_crt[pi].ctypes.data_as(u64p),
        )
        if rc != 0:
            raise RuntimeError(f"sa_sp4_conv2_batch_mod failed rc={rc} at prime {pi}")

    crt = FastGarnerCRT([P for P, _ in ntt_primes])
    exact = [[crt.reconstruct(out_crt[:, ti, j]) for j in range(len(pairs))] for ti in range(len(targets))]
    return out_crt, exact


def compute_T_p_matrix_on_Sk(
    basis_spec: dict,
    primes: list[int],
    n_crt_primes: int | None = None,
    n_threads: int | None = None,
) -> dict[int, sp.Matrix]:
    """
    Compute the EXACT rational Hecke matrix T(p) on ANY Siegel cusp space S_k(Sp_4(Z)) (k <= 58!)
    at ANY prime p (e.g. c = 96 Witten Pure 3D Gravity S_48!) via our 2-factor Maass C11 engine!
    When n_crt_primes is None, automatically computes an overflow-safe CRT prime count.
    """
    weight = basis_spec["weight"]
    probes = basis_spec["probes"]
    dim = basis_spec["dim"]
    for p in primes:
        if int(p) < 2 or not sp.isprime(int(p)):
            raise ValueError(f"compute_T_p_matrix_on_Sk requires prime inputs, got p={p}")

    # Collect all targets needed: probes + Andrianov T(p) formula terms on each probe!
    # Exact Andrianov T(p) on a(n, r, m):
    #   (T(p) F)(n, r, m) = a(p*n, p*r, p*m) + p^{k-2} * sum_{U in M_2(Z)_{det=p}/SL_2(Z), p | U^T T U} a(U^T T U / p)
    #                       + p^{2k-3} * [a(n/p, r/p, m/p) if p | (n,r,m) else 0]
    needed = set(probes)
    tp_recipes: dict[tuple[int, tuple[int, int, int]], list[tuple[tuple[int, int, int], int]]] = {}
    for p in primes:
        p = int(p)
        cosets = [(p, u, 0, 1) for u in range(p)] + [(1, 0, 0, p)]
        for tri in probes:
            n0, r0, m0 = tri
            terms: list[tuple[tuple[int, int, int], int]] = []
            # Term 1: a(p*n, p*r, p*m) with weight 1
            t1 = reduce_bqf(p * n0, p * r0, p * m0)
            needed.add(t1)
            terms.append((t1, 1))
            # Term 2: p^{k-2} * sum_{U: p | U^T T U} a(U^T T U / p)
            pkm2 = p ** (weight - 2)
            for a, b, c, d in cosets:
                np_ = a * a * n0 + a * c * r0 + c * c * m0
                rp_ = 2 * a * b * n0 + (a * d + b * c) * r0 + 2 * c * d * m0
                mp_ = b * b * n0 + b * d * r0 + d * d * m0
                if np_ % p == 0 and rp_ % p == 0 and mp_ % p == 0:
                    t2 = reduce_bqf(np_ // p, rp_ // p, mp_ // p)
                    needed.add(t2)
                    terms.append((t2, pkm2))
            # Term 3: p^{2k-3} * a(n/p, r/p, m/p)
            if n0 % p == 0 and r0 % p == 0 and m0 % p == 0:
                t3 = reduce_bqf(n0 // p, r0 // p, m0 // p)
                needed.add(t3)
                terms.append((t3, p ** (2 * weight - 3)))
            tp_recipes[(p, tri)] = terms

    targets = sorted(needed)
    t_idx = {tri: i for i, tri in enumerate(targets)}
    n_crt = _auto_crt_primes(weight, targets, min_primes=8) if n_crt_primes is None else int(n_crt_primes)
    _, exact = eval_sp4_basis_targets_crt(
        basis_spec["catalog"], basis_spec["pairs"], targets,
        n_crt_primes=n_crt, n_threads=n_threads,
    )

    # Probe matrix M[r, j] = basis_j(probe_r) -> M^{-1}
    M_dm = sp.Matrix([[sp.Integer(exact[t_idx[tri]][j]) for j in range(dim)] for tri in probes]).to_DM().to_field()
    Minv_dm = M_dm.inv()

    T_mats = {}
    for p in primes:
        p = int(p)
        cols = []
        for tri in probes:
            row_vals = [0] * dim
            for t_sub, coeff in tp_recipes[(p, tri)]:
                erow = exact[t_idx[t_sub]]
                for j in range(dim):
                    row_vals[j] += coeff * erow[j]
            cols.append([sp.Integer(v) for v in row_vals])
        Tp_dm = Minv_dm * sp.Matrix(cols).to_DM().to_field()
        # Wait: M * T_p = T_p_probes => T_p = M^{-1} * T_p_probes (check: col j of T_p_probes is T_p(basis_j) at probes!)
        T_mats[p] = Tp_dm.to_Matrix()
    return T_mats


def compute_eigenform_deep_spinor(
    weight: int,
    basis_spec: dict,
    basis_vector: list[int],
    primes_lam: list[int],
    primes_mu: list[int],
    n_crt_primes: int | None = None,
    verify_D3_D4: bool = True,
    n_threads: int | None = None,
) -> dict:
    """
    Compute exact lambda_p (up to p <= 1009+) AND exact mu_p (up to p <= 199+ via our O(p^4 / 6)
    Andrianov Reduced-Coset identity!) for any rational Siegel cusp eigenform F in S_k(Sp_4(Z))!
    Automatically cross-checks EVERY lambda_p and mu_p across BOTH D = -3 and D = -4!
    """
    for p in primes_lam:
        if int(p) < 2 or not sp.isprime(int(p)):
            raise ValueError(f"primes_lam requires prime inputs, got p={p}")
    for p in primes_mu:
        if int(p) < 2 or not sp.isprime(int(p)):
            raise ValueError(f"primes_mu requires prime inputs, got p={p}")
    needed = {(1, 1, 1), (1, 0, 1)}
    for p in primes_lam:
        needed.add((p, p, p))
        if verify_D3_D4:
            needed.add((p, 0, p))
    cosets_D3 = andrianov_coset_targets(primes_mu, T=(1, 1, 1))
    cosets_D4 = andrianov_coset_targets(primes_mu, T=(1, 0, 1)) if verify_D3_D4 else {}
    for mp_map in cosets_D3.values():
        needed.update(mp_map.keys())
    for mp_map in cosets_D4.values():
        needed.update(mp_map.keys())

    targets = sorted(needed)
    t_idx = {tri: i for i, tri in enumerate(targets)}
    n_crt = _auto_crt_primes(weight, targets, min_primes=8) if n_crt_primes is None else int(n_crt_primes)
    _, exact = eval_sp4_basis_targets_crt(
        basis_spec["catalog"], basis_spec["pairs"], targets,
        n_crt_primes=n_crt, n_threads=n_threads,
    )

    bv = [int(x) for x in basis_vector]
    def eval_F(tri):
        row = exact[t_idx[tri]]
        return sum(bv[j] * row[j] for j in range(len(bv)))

    a111 = eval_F((1, 1, 1))
    a101 = eval_F((1, 0, 1))
    if a111 == 0:
        raise ValueError(f"Degenerate probe coefficient a(1,1,1) == 0 (a101={a101})")
    if verify_D3_D4 and a101 == 0:
        raise ValueError(f"verify_D3_D4=True requires nonzero a(1,0,1), got a(1,0,1) == 0 (set verify_D3_D4=False)")

    lam_p: dict[int, int] = {}
    mu_p: dict[int, int] = {}
    d3_d4_matches = 0
    d3_d4_total = 0
    ramanujan_viols = 0
    satake_err_max = 0.0

    for p in primes_lam:
        p = int(p)
        chi3 = 0 if p == 3 else (1 if p % 3 == 1 else -1)
        chi4 = 0 if p == 2 else (1 if p % 4 == 1 else -1)
        l3 = Fraction(eval_F((p, p, p)), a111) + (1 + chi3) * (p ** (weight - 2))
        assert l3.denominator == 1, f"Non-integral lambda_p at p={p}: {l3}"
        if verify_D3_D4:
            l4 = Fraction(eval_F((p, 0, p)), a101) + (1 + chi4) * (p ** (weight - 2))
            d3_d4_total += 1
            assert l3 == l4, f"D=-3 vs D=-4 lambda_p mismatch at p={p}: {l3} != {l4}"
            d3_d4_matches += 1
        lp = int(l3)
        lam_p[p] = lp
        a1 = float(lp) / (p ** (weight - 1.5))
        if abs(a1) > 4.0 + 1e-12:
            ramanujan_viols += 1

    for p in primes_mu:
        p = int(p)
        chi3 = 0 if p == 3 else (1 if p % 3 == 1 else -1)
        chi4 = 0 if p == 2 else (1 if p % 4 == 1 else -1)
        S3 = sum(mult * eval_F(tri) for tri, mult in cosets_D3[p].items())
        assert S3 % a111 == 0, f"Andrianov S3 not divisible by a111 at p={p}"
        m3 = (p ** (weight - 2)) * (S3 // a111) + (p + chi3) * (p ** (2 * weight - 4))
        if verify_D3_D4:
            S4 = sum(mult * eval_F(tri) for tri, mult in cosets_D4[p].items())
            assert S4 % a101 == 0, f"Andrianov S4 not divisible by a101 at p={p}"
            m4 = (p ** (weight - 2)) * (S4 // a101) + (p + chi4) * (p ** (2 * weight - 4))
            d3_d4_total += 1
            assert m3 == m4, f"D=-3 vs D=-4 mu_p mismatch at p={p}: {m3} != {m4}"
            d3_d4_matches += 1
        mu_p[p] = int(m3)
        if p in lam_p:
            a1 = float(lam_p[p]) / (p ** (weight - 1.5))
            a2 = float(m3) / (p ** (2 * weight - 3))
            # Check Satake unit circle: Q_p(X) = (1 - 2 cos(t1) u + u^2)(1 - 2 cos(t2) u + u^2)
            # => s1 + s2 = a1, s1*s2 = a2 - 2 where s_i = 2 cos(t_i) in [-2, 2]!
            c_prod = a2 - 2.0
            disc = a1 * a1 - 4.0 * c_prod
            if disc < -1e-9:
                ramanujan_viols += 1
            else:
                s1 = 0.5 * (a1 + math.sqrt(max(0.0, disc)))
                s2 = 0.5 * (a1 - math.sqrt(max(0.0, disc)))
                err = max(0.0, abs(s1) - 2.0, abs(s2) - 2.0)
                if err > 1e-10:
                    ramanujan_viols += 1
                satake_err_max = max(satake_err_max, err)

    return {
        "weight": weight,
        "a_111": a111,
        "a_101": a101,
        "lambda_p": lam_p,
        "mu_p": mu_p,
        "d3_d4_matches": d3_d4_matches,
        "d3_d4_total": d3_d4_total,
        "ramanujan_violations": ramanujan_viols,
        "max_satake_err": satake_err_max,
        "n_targets_evaluated": len(targets),
    }


def compute_bocherer_batch(
    basis_spec: dict,
    basis_vectors: dict[str, list[int]],
    disc_list: list[int],
    n_crt_primes: int | None = None,
    n_threads: int | None = None,
) -> dict[str, list[dict]]:
    """
    Compute exact Böcherer sums B_F(D) = sum_{[T] in Cl(D)} (2 / |Aut(T)|) * a_F(T)
    (and coherence ratios |B_F(D)| / sum |a_F(T)|) across hundreds of fundamental negative discriminants
    simultaneously for multiple eigenforms in a single batched C11 Montgomery-CRT pass!
    """
    disc_forms = {D: reduced_forms_of_disc(D) for D in disc_list}
    targets = sorted({(n, r, m) for fl in disc_forms.values() for (n, r, m, _) in fl})
    t_idx = {tri: i for i, tri in enumerate(targets)}
    n_crt = _auto_crt_primes(basis_spec["weight"], targets, min_primes=8) if n_crt_primes is None else int(n_crt_primes)
    _, exact = eval_sp4_basis_targets_crt(
        basis_spec["catalog"], basis_spec["pairs"], targets,
        n_crt_primes=n_crt, n_threads=n_threads,
    )

    out: dict[str, list[dict]] = {}
    for name, bv in basis_vectors.items():
        rows = []
        for D in disc_list:
            fl = disc_forms[D]
            # Weighted class sum (standard Böcherer normalization: sum a(T)/w_T where w_T = |Aut(T)|/2 in {1,2,3})
            B_frac = Fraction(0)
            abs_sum = Fraction(0)
            h_D = len(fl)
            for (n, r, m, aut) in fl:
                erow = exact[t_idx[(n, r, m)]]
                val = sum(int(bv[j]) * erow[j] for j in range(len(bv)))
                w_T = aut // 2  # 1 generic, 2 for D=-4, 3 for D=-3
                B_frac += Fraction(val, w_T)
                abs_sum += Fraction(abs(val), w_T)
            coh = float(abs(B_frac) / abs_sum) if abs_sum > 0 else 0.0
            rows.append({
                "D": int(D),
                "h": int(h_D),
                "B_exact_str": str(B_frac),
                "B_float": float(B_frac),
                "abs_sum_float": float(abs_sum),
                "coherence": coh,
            })
        out[name] = rows
    return out
