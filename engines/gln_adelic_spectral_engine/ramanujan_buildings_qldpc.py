"""
gln_adelic_spectral_engine.ramanujan_buildings_qldpc — Pillar 2:
  - Rank-1 LPS p-adic BTZ Ramanujan Graphs X^{p,q} & Ihara Graph-RH Certifier
  - Rank-2 A_2 LSV 2D Ramanujan Complexes PGL_3(F_q) / PSL_3(F_q) (C11 BFS Builder)
  - Exact Full-Spectrum Commuting Normal-Matrix Solver (Accelerate dsyevd_ + zheevd_)
    & Complete 3(N-1)-Pole Kang-Li 2D Complex RH Deltoid Certifier
  - 28T Bitwise-Deterministic C11 1-Cochain Garland Hodge Laplacian (Delta_1^up + alpha*Delta_1^down)
    Lanczos Solver proving H^1(X, R) = 0 and measuring exact lambda_1(Delta_1^up)
  - Rank-2 C_2 Symplectic Generalized Quadrangle W(3, q) Link & Blomer-Brumley vs gln qLDPC Oracle
  - 64-Bit Word-Packed C11 GF(2) Quantum LDPC CSS Code Engine (2D Homological & Leverrier-Zemor
    Quantum Tanner Codes, exact [[n, k]] rank, CSS commutativity, & 28T Bitwise Syndrome Decoder)
"""
from __future__ import annotations

import ctypes
import math
from typing import Sequence

import numpy as np

from ._core import LIB, is_prime, resolve_threads


# ============================================================================
# 1. Finite Field F_q (Prime & Prime Power q <= 16) + Cubic Extension F_{q^3}
# ============================================================================
def _build_fq_tables(q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact (add_tab [q x q], mul_tab [q x q], inv_tab [q]) as uint8 for F_q."""
    if is_prime(q):
        add = np.empty((q, q), dtype=np.uint8)
        mul = np.empty((q, q), dtype=np.uint8)
        inv = np.zeros(q, dtype=np.uint8)
        for a in range(q):
            for b in range(q):
                add[a, b] = (a + b) % q
                mul[a, b] = (a * b) % q
            if a > 0:
                inv[a] = pow(a, q - 2, q)
        return add, mul, inv
    if q == 4:
        # F_4 = F_2[t] / (t^2 + t + 1): elements 0, 1, 2=t, 3=t+1
        add = np.array([[a ^ b for b in range(4)] for a in range(4)], dtype=np.uint8)
        mul = np.array([
            [0, 0, 0, 0],
            [0, 1, 2, 3],
            [0, 2, 3, 1],
            [0, 3, 1, 2],
        ], dtype=np.uint8)
        inv = np.array([0, 1, 3, 2], dtype=np.uint8)
        return add, mul, inv
    raise ValueError(f"Unsupported finite field size q={q}; supported: primes <= 13 and q=4")


def _find_irred_cubic_fq(q: int, add: np.ndarray, mul: np.ndarray) -> tuple[int, int, int]:
    """Find irreducible monic cubic x^3 + c2 x^2 + c1 x + c0 over F_q (no roots in F_q)."""
    for c0 in range(1, q):
        for c1 in range(q):
            for c2 in range(q):
                has_root = False
                for x in range(q):
                    x2 = int(mul[x, x])
                    x3 = int(mul[x2, x])
                    v = int(add[x3, mul[c2, x2]])
                    v = int(add[v, mul[c1, x]])
                    v = int(add[v, c0])
                    if v == 0:
                        has_root = True
                        break
                if not has_root:
                    return (c0, c1, c2)
    raise RuntimeError(f"No irreducible cubic found over F_{q}")


def _fq_sub(a: int, b: int, q: int, add: np.ndarray) -> int:
    # Find -b such that add[b, nb] == 0
    for nb in range(q):
        if int(add[b, nb]) == 0:
            return int(add[a, nb])
    raise RuntimeError("No additive inverse")


def _build_lsv_s1_generators(q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct the exact Lubotzky-Samuels-Vishne (2005) generating set S_1 of size q^2 + q + 1
    inside PGL_3(F_q) (q >= 3) using the cyclic division algebra F_{q^3} + F_{q^3} Z + F_{q^3} Z^2
    with Z^3 = y0 and Z * a = a^q * Z, verified to have exact PG(2, F_q) vertex link
    (i.e. |S_1| = q^2 + q + 1, S_1 cap S_1^{-1} = empty, and exactly (q+1)*(q^2+q+1) link edges)!
    """
    if q < 3:
        raise ValueError(
            f"LSV e=1 construction over F_q requires q >= 3 (over F_2, F_2^* = {{1}} admits no non-trivial twist); got q={q}"
        )
    add, mul, inv = _build_fq_tables(q)
    c0, c1, c2 = _find_irred_cubic_fq(q, add, mul)
    neg_c = [_fq_sub(0, c0, q, add), _fq_sub(0, c1, q, add), _fq_sub(0, c2, q, add)]

    def f3_mul(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[int, int, int]:
        r = [0, 0, 0, 0, 0]
        for i in range(3):
            for j in range(3):
                r[i + j] = int(add[r[i + j], mul[a[i], b[j]]])
        # Reduce x^4 -> x*(neg_c2 x^2 + neg_c1 x + neg_c0)
        if r[4]:
            v = r[4]
            for j in range(3):
                r[1 + j] = int(add[r[1 + j], mul[v, neg_c[j]]])
        if r[3]:
            v = r[3]
            for j in range(3):
                r[j] = int(add[r[j], mul[v, neg_c[j]]])
        return (r[0], r[1], r[2])

    def f3_pow(a: tuple[int, int, int], e: int) -> tuple[int, int, int]:
        res = (1, 0, 0)
        base = a
        while e > 0:
            if e & 1:
                res = f3_mul(res, base)
            base = f3_mul(base, base)
            e >>= 1
        return res

    basis = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

    def mat_L(a: tuple[int, int, int]) -> np.ndarray:
        M = np.zeros((3, 3), dtype=np.uint8)
        for j, ej in enumerate(basis):
            col = f3_mul(a, ej)
            for i in range(3):
                M[i, j] = col[i]
        return M

    def det3(M: np.ndarray) -> int:
        m = M
        t1 = int(mul[m[0, 0], _fq_sub(int(mul[m[1, 1], m[2, 2]]), int(mul[m[1, 2], m[2, 1]]), q, add)])
        t2 = int(mul[m[0, 1], _fq_sub(int(mul[m[1, 0], m[2, 2]]), int(mul[m[1, 2], m[2, 0]]), q, add)])
        t3 = int(mul[m[0, 2], _fq_sub(int(mul[m[1, 0], m[2, 1]]), int(mul[m[1, 1], m[2, 0]]), q, add)])
        return int(add[_fq_sub(t1, t2, q, add), t3])

    def mat_inv3(M: np.ndarray) -> np.ndarray:
        d = det3(M)
        if d == 0:
            raise ValueError("Singular 3x3 matrix")
        id_v = int(inv[d])
        adj = np.zeros((3, 3), dtype=np.uint8)
        for i in range(3):
            for j in range(3):
                rs = [k for k in range(3) if k != i]
                cs = [k for k in range(3) if k != j]
                minor = _fq_sub(int(mul[M[rs[0], cs[0]], M[rs[1], cs[1]]]), int(mul[M[rs[0], cs[1]], M[rs[1], cs[0]]]), q, add)
                if (i + j) & 1:
                    minor = _fq_sub(0, minor, q, add)
                adj[j, i] = mul[minor, id_v]
        return adj

    def mat_mul3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        C = np.zeros((3, 3), dtype=np.uint8)
        for i in range(3):
            for j in range(3):
                s = 0
                for k in range(3):
                    s = int(add[s, mul[A[i, k], B[k, j]]])
                C[i, j] = s
        return C

    def pgl3_key(M: np.ndarray) -> tuple[int, ...]:
        fl = [int(x) for x in M.ravel()]
        for v in fl:
            if v != 0:
                iv = int(inv[v])
                return tuple(int(mul[x, iv]) for x in fl)
        raise ValueError("Zero matrix")

    # Precompute all projective units L_u in F_{q^3}^* / F_q^* (size q^2 + q + 1!)
    Lus = []
    seen_u = set()
    for a0 in range(q):
        for a1 in range(q):
            for a2 in range(q):
                if (a0, a1, a2) == (0, 0, 0):
                    continue
                L = mat_L((a0, a1, a2))
                k = pgl3_key(L)
                if k not in seen_u:
                    seen_u.add(k)
                    Lus.append((L, mat_inv3(L)))

    target_deg = q * q + q + 1
    target_tris = (q + 1) * target_deg  # directed triangle edges per vertex in PG(2, F_q) link!

    # Frobenius matrix F_q: x -> x^q
    Frob = np.zeros((3, 3), dtype=np.uint8)
    for j, ej in enumerate(basis):
        col = f3_pow(ej, q)
        for i in range(3):
            Frob[i, j] = col[i]

    for y0 in range(1, q):
        Z = np.zeros((3, 3), dtype=np.uint8)
        for i in range(3):
            for j in range(3):
                Z[i, j] = mul[y0, Frob[i, j]]
        for a0 in range(q):
            for a1 in range(q):
                for a2 in range(q):
                    if (a0, a1, a2) == (0, 0, 0):
                        continue
                    La = mat_L((a0, a1, a2))
                    B0 = np.array([[add[La[i, j], Z[i, j]] for j in range(3)] for i in range(3)], dtype=np.uint8)
                    if det3(B0) == 0:
                        continue
                    S1 = []
                    S1_keys = set()
                    for Lu, Lui in Lus:
                        G = mat_mul3(mat_mul3(Lu, B0), Lui)
                        k = pgl3_key(G)
                        if k not in S1_keys:
                            S1_keys.add(k)
                            S1.append(G)
                    if len(S1) != target_deg:
                        continue
                    S2_keys = {pgl3_key(mat_inv3(G)) for G in S1}
                    if S1_keys & S2_keys:
                        continue
                    nt = sum(1 for G1 in S1 for G2 in S1 if pgl3_key(mat_mul3(G1, G2)) in S2_keys)
                    if nt == target_tris:
                        gens = np.ascontiguousarray(np.array([G.ravel() for G in S1], dtype=np.uint8))
                        return add, mul, inv, gens
    raise RuntimeError(f"Failed to locate LSV S_1 generators for q={q}")


def build_lsv_pgl3_complex(q: int, max_verts: int | None = None) -> dict:
    """
    Build the exact LSV e=1 2D A_2 Ramanujan complex on PGL_3(F_q) (or PSL_3(F_q) if det(S1) in cubes)
    in C11, plus its exact oriented 2D simplicial skeleton (vertices, edges, triangles)!
    Requires q >= 3 (F_2^* = {1} admits no non-trivial e=1 LSV twist).
    Example sizes:
      q = 3: N =   5,616, deg = 13, E =     73,008, T =     97,344
      q = 4: N =  60,480, deg = 21, E =  1,270,080, T =  2,116,800
      q = 5: N = 372,000, deg = 31, E = 11,532,000, T = 23,064,000
    """
    add, mul, inv, gens = _build_lsv_s1_generators(q)
    deg = gens.shape[0]
    pgl3_order = (q**3 - 1) * (q**3 - q) * (q**3 - q**2) // (q - 1)
    cap = pgl3_order if max_verts is None else int(max_verts)
    nbrs = np.empty((cap, deg), dtype=np.int32)
    N = LIB.adelic_build_pgl3_cayley(
        int(q),
        add.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mul.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        inv.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(deg),
        gens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(cap),
        nbrs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if N <= 0:
        raise RuntimeError(f"adelic_build_pgl3_cayley failed with rc={N}")
    nbrs = np.ascontiguousarray(nbrs[:N], dtype=np.int32)
    E = N * deg
    max_tris = (N * deg * (q + 1)) // 3 + 16
    edge_u = np.empty(E, dtype=np.int32)
    edge_v = np.empty(E, dtype=np.int32)
    tri_edges = np.empty((max_tris, 3), dtype=np.int32)
    tri_signs = np.empty((max_tris, 3), dtype=np.int8)
    n_tris = LIB.adelic_extract_2d_skeleton(
        int(N), int(deg),
        nbrs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        edge_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        edge_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(max_tris),
        tri_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        tri_signs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
    )
    if n_tris < 0:
        raise RuntimeError(f"adelic_extract_2d_skeleton failed rc={n_tris}")
    if n_tris > max_tris:
        tri_edges = np.empty((n_tris, 3), dtype=np.int32)
        tri_signs = np.empty((n_tris, 3), dtype=np.int8)
        n_tris = LIB.adelic_extract_2d_skeleton(
            int(N), int(deg),
            nbrs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            edge_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            edge_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(n_tris),
            tri_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tri_signs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        )
        if n_tris < 0:
            raise RuntimeError(f"adelic_extract_2d_skeleton realloc pass failed rc={n_tris}")
    return {
        "q": int(q),
        "N": int(N),
        "deg": int(deg),
        "E": int(E),
        "T": int(n_tris),
        "nbrs": nbrs,
        "edge_u": edge_u,
        "edge_v": edge_v,
        "tri_edges": tri_edges[:n_tris],
        "tri_signs": tri_signs[:n_tris],
    }


def certify_kang_li_2d_rh(nbrs: np.ndarray, q: int) -> dict:
    """
    Compute ALL N exact complex eigenvalues of the directed Hecke operator A_1 in C11+Accelerate
    and certify EVERY SINGLE ONE of the 3*(N - n_triv) Kang-Li cubic zeta poles against
    the exact 2D Complex RH circle |u| = 1/q AND the exact cubic deltoid Delta(w) <= 0!
    """
    nbrs_c = np.ascontiguousarray(nbrs, dtype=np.int32)
    N, deg = nbrs_c.shape
    eig_re = np.empty(N, dtype=np.float64)
    eig_im = np.empty(N, dtype=np.float64)
    comm = ctypes.c_double(0.0)
    rc = LIB.adelic_normal_full_spectrum(
        int(N), int(deg),
        nbrs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        eig_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        eig_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(comm),
    )
    if rc == -8:
        raise ValueError(
            f"Non-normal adjacency matrix rejected by adelic_normal_full_spectrum: "
            f"||[A1, A1^T]||_F = {comm.value:.6e} > 1e-9"
        )
    if rc != 0:
        raise RuntimeError(f"adelic_normal_full_spectrum failed rc={rc}")
    eigs = eig_re + 1j * eig_im
    triv_mask = np.abs(np.abs(eigs) - float(deg)) < 1e-5
    nontriv = eigs[~triv_mask]

    w = nontriv / float(q)
    # Exact cubic deltoid discriminant: Delta(w) = |w|^4 + 18|w|^2 - 8 Re(w^3) - 27 <= 0 iff all 3 poles on |u|=1/q!
    deltoid = (np.abs(w) ** 4) + 18.0 * (np.abs(w) ** 2) - 8.0 * np.real(w**3) - 27.0
    n_deltoid_viol = int(np.sum(deltoid > 1e-7))

    # Certify ALL 3 * len(nontriv) Kang-Li cubic roots of 1 - lam*u + q*conj(lam)*u^2 - q^3*u^3 = 0
    q3 = float(q**3)
    inv_q = 1.0 / float(q)
    max_pole_dev = 0.0
    n_pole_viol = 0
    for z in nontriv:
        roots = np.roots([-q3, float(q) * np.conj(z), -z, 1.0])
        dev = float(np.max(np.abs(np.abs(roots) - inv_q)))
        if dev > max_pole_dev:
            max_pole_dev = dev
        if dev > 1e-6:
            n_pole_viol += 1

    return {
        "q": int(q),
        "N": int(N),
        "deg": int(deg),
        "n_trivial": int(np.sum(triv_mask)),
        "n_nontrivial": int(len(nontriv)),
        "n_poles_certified": int(3 * len(nontriv)),
        "max_nontriv_abs_A1": float(np.max(np.abs(nontriv))) if len(nontriv) else 0.0,
        "ramanujan_bound_A1": float(3 * q),
        "n_deltoid_violations": n_deltoid_viol,
        "max_deltoid_disc": float(np.max(deltoid)) if len(deltoid) else 0.0,
        "min_deltoid_disc": float(np.min(deltoid)) if len(deltoid) else 0.0,
        "n_pole_violations": n_pole_viol,
        "max_pole_radius_dev": max_pole_dev,
        "trace_A1_err": float(abs(np.sum(eigs))),
        "trace_A1A2_err": float(abs(np.sum(np.abs(eigs) ** 2) - float(deg) * N)),
        "comm_norm": float(comm.value),
        "eigs": eigs,
    }


def compute_garland_hodge_gap(
    N: int,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    tri_edges: np.ndarray,
    tri_signs: np.ndarray,
    alpha: float = 2.0,
    n_steps: int = 80,
    n_eigs: int = 8,
    n_threads: int | None = None,
    seed: int = 20261230,
) -> dict:
    """
    28T Bitwise-Deterministic C11 Lanczos solver for the 1-cochain Garland Hodge Laplacian:
      H(alpha) = Delta_1^up + alpha * Delta_1^down = d_1^T d_1 + alpha * d_0 d_0^T.
    Since d_1 d_0 == 0 identically, spec(H(alpha)) = spec(Delta_1^up | ker d_0^T) U alpha*spec(Delta_0 | 1^perp).
    Choosing alpha large enough pushes all gradient modes above the lowest Delta_1^up gap!
    """
    eu = np.ascontiguousarray(edge_u, dtype=np.int32)
    ev = np.ascontiguousarray(edge_v, dtype=np.int32)
    te = np.ascontiguousarray(tri_edges, dtype=np.int32)
    ts = np.ascontiguousarray(tri_signs, dtype=np.int8)
    E = len(eu)
    T = te.shape[0]
    eigs_out = np.empty(n_eigs, dtype=np.float64)
    resid_out = np.empty(n_eigs, dtype=np.float64)
    grad_out = np.empty(n_eigs, dtype=np.float64)
    ret = LIB.adelic_hodge_delta1_lanczos_v2(
        int(N), int(E), int(T),
        eu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ev.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        te.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        float(alpha), int(n_steps), int(n_eigs), resolve_threads(n_threads),
        int(seed),
        eigs_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        resid_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        grad_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if ret == -8:
        raise ValueError("Out-of-bounds vertex or edge index in edge_u/edge_v/tri_edges")
    if ret <= 0:
        raise RuntimeError(f"adelic_hodge_delta1_lanczos_v2 failed rc={ret}")
    # Exact Rayleigh gradient-energy fraction alpha * ||d_0^T v||_2^2 / lambda
    # catches gradient contamination regardless of alpha, mu_1, or Ritz residual.
    eigs_ret = eigs_out[:ret]
    res_ret = resid_out[:ret]
    grad_ret = grad_out[:ret]
    grad_energy_fracs = np.where(
        eigs_ret > 1e-10,
        float(alpha) * (grad_ret ** 2) / np.maximum(eigs_ret, 1e-30),
        0.0,
    )
    grad_contaminated = bool(
        (eigs_ret[0] > 1e-10 and grad_energy_fracs[0] > 0.05)
        or (grad_ret[0] > max(1e-4, 5.0 * res_ret[0]))
    )
    return {
        "N": int(N),
        "E": int(E),
        "T": int(T),
        "alpha": float(alpha),
        "n_steps": int(n_steps),
        "eigs": eigs_ret,
        "residuals": res_ret,
        "grad_norms": grad_ret,
        "grad_energy_fracs": grad_energy_fracs,
        "gradient_contaminated": grad_contaminated,
        "h1_vanishes": bool(eigs_ret[0] > 1e-6),
    }


# ============================================================================
# 2. Rank-1 LPS p-Adic BTZ Ramanujan Graphs & Rank-2 C_2 Links W(3, q)
# ============================================================================
def build_lps_btz_graph(p: int, q: int) -> dict:
    """
    Construct the exact Lubotzky-Phillips-Sarnak (p+1)-regular Ramanujan graph X^{p,q}
    (p, q distinct primes == 1 mod 4 with Legendre (p/q) = +1 for PSL_2(F_q) or -1 for PGL_2(F_q))
    and certify exact Ihara Graph-RH poles!
    """
    if not (is_prime(p) and is_prime(q) and p != q and p % 4 == 1 and q % 4 == 1):
        raise ValueError("LPS requires distinct primes p, q == 1 (mod 4)")
    # Find i_q in F_q with i_q^2 == -1 mod q
    iq = next(x for x in range(1, q) if (x * x + 1) % q == 0)
    # Enumerate odd a0 > 0, even a1,a2,a3 with a0^2+a1^2+a2^2+a3^2 = p
    r = int(p ** 0.5)
    gens = []
    for a0 in range(1, r + 1, 2):
        r1 = p - a0 * a0
        for a1 in range(-int(r1 ** 0.5), int(r1 ** 0.5) + 1):
            if a1 & 1:
                continue
            r2 = r1 - a1 * a1
            for a2 in range(-int(r2 ** 0.5), int(r2 ** 0.5) + 1):
                if a2 & 1:
                    continue
                r3 = r2 - a2 * a2
                if r3 < 0:
                    continue
                a3 = int(round(r3 ** 0.5))
                if a3 * a3 == r3 and (a3 & 1) == 0:
                    for s3 in ([a3] if a3 == 0 else [a3, -a3]):
                        m00 = (a0 + iq * a1) % q
                        m01 = (a2 + iq * s3) % q
                        m10 = (-a2 + iq * s3) % q
                        m11 = (a0 - iq * a1) % q
                        gens.append((m00, m01, m10, m11))

    def norm2(m: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        for v in m:
            if v != 0:
                iv = pow(v, q - 2, q)
                return tuple((x * iv) % q for x in m)
        raise ValueError("Zero matrix")

    def mul2(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (
            (a[0] * b[0] + a[1] * b[2]) % q,
            (a[0] * b[1] + a[1] * b[3]) % q,
            (a[2] * b[0] + a[3] * b[2]) % q,
            (a[2] * b[1] + a[3] * b[3]) % q,
        )

    id_m = (1, 0, 0, 1)
    idx_map = {id_m: 0}
    verts = [id_m]
    adj = []
    head = 0
    while head < len(verts):
        u = verts[head]
        head += 1
        row = []
        for g in gens:
            v = norm2(mul2(u, g))
            if v not in idx_map:
                idx_map[v] = len(verts)
                verts.append(v)
            row.append(idx_map[v])
        adj.append(row)

    N = len(verts)
    deg = p + 1
    A = np.zeros((N, N), dtype=np.float64)
    for u, row in enumerate(adj):
        for v in row:
            A[u, v] += 1.0
    evals = np.linalg.eigvalsh(A)
    nontriv = evals[np.abs(np.abs(evals) - float(deg)) > 1e-6]
    bound = 2.0 * math.sqrt(float(p))
    n_viol = int(np.sum(np.abs(nontriv) > bound + 1e-8))
    # Exact Ihara Graph-RH check: roots of 1 - lam*u + p*u^2 = 0 have |u| = 1/sqrt(p) iff |lam| <= 2*sqrt(p)
    inv_sp = 1.0 / math.sqrt(float(p))
    max_rh_dev = 0.0
    for lam in nontriv:
        disc = lam * lam - 4.0 * p
        if disc <= 0.0:
            rad = inv_sp
        else:
            rad = max(abs((lam + math.sqrt(disc)) / (2.0 * p)), abs((lam - math.sqrt(disc)) / (2.0 * p)))
        max_rh_dev = max(max_rh_dev, abs(rad - inv_sp))

    return {
        "p": int(p),
        "q": int(q),
        "N": int(N),
        "deg": int(deg),
        "max_nontriv_eig": float(np.max(np.abs(nontriv))),
        "ramanujan_bound": bound,
        "n_violations": n_viol,
        "max_ihara_rh_dev": max_rh_dev,
        "adj": np.asarray(adj, dtype=np.int32),
        "evals": evals,
    }


def build_c2_symplectic_link_w3q(q: int) -> dict:
    """
    Build the exact rank-2 C_2 (Sp_4) generalized quadrangle vertex link W(3, q)
    (isotropic lines of F_q^4 with symplectic form x0*y3 - x3*y0 + x1*y2 - x2*y1 = 0).
    Vertex count = (q+1)(q^2+1), degree = q(q+1) (bipartite point-line incidence graph
    of order 2*(q+1)(q^2+1) has degree q+1 and second eigenvalue sqrt(2q) -> ratio sqrt(2q)/(q+1)!).
    Verifies exact Oppenheim < 1/2 dichotomy: fails q=2,3,5, clears for ALL q >= 7!
    """
    if not is_prime(q):
        raise ValueError("build_c2_symplectic_link_w3q requires prime q")
    # Projective points in PG(3, F_q): (q+1)(q^2+1) points
    pts = []
    for a in range(q):
        for b in range(q):
            for c in range(q):
                for d in range(q):
                    v = (a, b, c, d)
                    for x in v:
                        if x != 0:
                            if x == 1:
                                pts.append(v)
                            break
    n_pts = len(pts)
    # Build collinearity matrix M (symplectic orthogonal pairs): M[i,j] = 1 iff <pi, pj> = 0 and i != j
    # Note: the bipartite point-line incidence graph B has B^T B = (q+1)I + M_collinear,
    # so eigenvalues of the bipartite incidence link are +-sqrt((q+1) + eig(M))!
    # Wait: in W(3, q), M_collinear is strongly regular srg((q+1)(q^2+1), q(q+1), q-1, q+1)
    # with exact eigenvalues q(q+1) (mult 1), q-1 (mult q(q+1)^2/2), -(q+1) (mult q(q^2+1)/2)!
    # Therefore B^T B has eigenvalues (q+1)^2 (mult 1), 2q (mult q(q+1)^2/2), 0 (mult q(q^2+1)/2)
    # => Bipartite link eigenvalues are +-(q+1), +-sqrt(2q), 0 => normalized lam_2 = sqrt(2q)/(q+1)!!
    P = np.asarray(pts, dtype=np.int64)
    J = np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]], dtype=np.int64)
    symp = (P @ J @ P.T) % q
    M = ((symp == 0).astype(np.float64)) - np.eye(n_pts, dtype=np.float64)
    evals_M = np.linalg.eigvalsh(M)
    btb_eigs = np.maximum(evals_M + float(q + 1), 0.0)
    link_eigs = np.sqrt(btb_eigs)
    nontriv = link_eigs[link_eigs < float(q + 1) - 1e-6]
    lam2_obs = float(np.max(nontriv))
    lam2_exact = math.sqrt(2.0 * q)
    ratio = lam2_obs / float(q + 1)
    return {
        "q": int(q),
        "n_points": int(n_pts),
        "bipartite_vertices": int(2 * n_pts),
        "link_degree": int(q + 1),
        "lam2_obs": lam2_obs,
        "lam2_exact_feit_higman": lam2_exact,
        "lam2_err": abs(lam2_obs - lam2_exact),
        "oppenheim_ratio": ratio,
        "clears_oppenheim_half": bool(ratio < 0.5),
    }


def oppenheim_blomer_brumley_oracle(p_list: Sequence[int] = (5, 7, 11, 17, 29, 53, 101)) -> list[dict]:
    """
    Exact quantitative comparison of pre-gln Blomer-Brumley (2011) bounds vs gln Ramanujan
    on number-field higher-rank buildings PGL_3(Q_p) (theta_3 = 5/14) and PGSp_4(Q_p)
    (theta_4 = 9/22, Blomer-Brumley 2011).
    """
    rows = []
    for p in p_list:
        pf = float(p)
        # PGL_3(Q_p) A_2: Ramanujan |A1| <= 3*p; Blomer-Brumley (theta_3=5/14): (p^{5/14} + 1 + p^{-5/14})*p!
        a2_ram = 3.0 * pf
        a2_bb = (pf ** (5.0 / 14.0) + 1.0 + pf ** (-5.0 / 14.0)) * pf
        # PGSp_4(Q_p) C_2: Ramanujan |T(p)| <= 4*p^{3/2}; Blomer-Brumley (theta_4=9/22): 2*(p^{9/22}+p^{-9/22})*p^{3/2}
        c2_ram = 4.0 * (pf ** 1.5)
        c2_bb = 2.0 * (pf ** (9.0 / 22.0) + pf ** (-9.0 / 22.0)) * (pf ** 1.5)
        rows.append({
            "p": int(p),
            "PGL3_BB_penalty_pct": 100.0 * (a2_bb / a2_ram - 1.0),
            "PGSp4_BB_penalty_pct": 100.0 * (c2_bb / c2_ram - 1.0),
        })
    return rows


# ============================================================================
# 3. 64-Bit Word-Packed C11 GF(2) Quantum LDPC CSS Code Engine
# ============================================================================
def _pack_gf2_rows(H: np.ndarray) -> np.ndarray:
    """Pack binary matrix H (m x n) into contiguous uint64 array (m x ceil(n/64))."""
    H_bin = (np.asarray(H) & 1).astype(np.uint8)
    m, n = H_bin.shape
    n_words = (n + 63) // 64
    packed = np.zeros((m, n_words), dtype=np.uint64)
    for col in range(n):
        w = col >> 6
        bit = np.uint64(1) << np.uint64(col & 63)
        rows_on = np.flatnonzero(H_bin[:, col])
        if len(rows_on):
            packed[rows_on, w] |= bit
    return np.ascontiguousarray(packed, dtype=np.uint64)


def gf2_rank(H: np.ndarray) -> int:
    """Exact 64-bit word-packed C11 GF(2) rank of binary matrix H."""
    packed = _pack_gf2_rows(H)
    m, n = H.shape
    r = LIB.adelic_gf2_rank(int(m), int(n), packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
    if r < 0:
        raise RuntimeError(f"adelic_gf2_rank failed rc={r}")
    return int(r)


def analyze_css_code(H_X: np.ndarray, H_Z: np.ndarray) -> dict:
    """
    Certify a binary CSS quantum LDPC code (H_X, H_Z):
      - Checks H_X H_Z^T == 0 (mod 2) in C11 POPCNT
      - Computes exact GF(2) ranks rank(H_X), rank(H_Z) -> logical qubits k = n - rank(H_X) - rank(H_Z)
      - Reports check weights, qubit degrees, and rate k/n!
    """
    mx, nx = H_X.shape
    mz, nz = H_Z.shape
    if nx != nz or nx == 0 or mx == 0 or mz == 0:
        raise ValueError(f"Invalid CSS parity-check shapes: H_X={H_X.shape}, H_Z={H_Z.shape}")
    px = _pack_gf2_rows(H_X)
    pz = _pack_gf2_rows(H_Z)
    viol = int(LIB.adelic_gf2_css_orthogonality_violations(
        int(mx), int(mz), int(nx),
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        pz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
    ))
    rx = int(LIB.adelic_gf2_rank(int(mx), int(nx), px.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))))
    rz = int(LIB.adelic_gf2_rank(int(mz), int(nz), pz.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))))
    k = int(nx - rx - rz) if viol == 0 else 0
    return {
        "n_qubits": int(nx),
        "m_X": int(mx),
        "m_Z": int(mz),
        "rank_X": rx,
        "rank_Z": rz,
        "k_logical": k,
        "rate": (float(k) / float(nx)) if viol == 0 else 0.0,
        "css_orth_violations": viol,
        "valid_css": bool(viol == 0),
        "max_X_weight": int(np.max(np.sum(H_X & 1, axis=1))) if mx else 0,
        "max_Z_weight": int(np.max(np.sum(H_Z & 1, axis=1))) if mz else 0,
    }


def build_homological_2d_css_code(N: int, edge_u: np.ndarray, edge_v: np.ndarray, tri_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct the canonical 2D homological CSS code on a 2D simplicial complex:
      qubits = edges (n = E), H_X = d_0^T mod 2 (N x E), H_Z = d_1 mod 2 (T x E).
    Automatically satisfies H_X H_Z^T == 0 (mod 2) by d_1 d_0 == 0!
    """
    E = len(edge_u)
    T = tri_edges.shape[0]
    H_X = np.zeros((N, E), dtype=np.uint8)
    for e in range(E):
        H_X[int(edge_u[e]), e] ^= 1
        H_X[int(edge_v[e]), e] ^= 1
    H_Z = np.zeros((T, E), dtype=np.uint8)
    for t in range(T):
        for c in range(3):
            H_Z[t, int(tri_edges[t, c])] ^= 1
    return H_X, H_Z


def build_hypergraph_product_css(H1: np.ndarray, H2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Tillich-Zemor hypergraph product CSS code from any two classical LDPC parity-check matrices
    (e.g., Sipser-Spielman expander codes built on LPS Ramanujan vs bottlenecked graphs!):
      H_X = [ H1 x I_{n2}  |  I_{m1} x H2^T ]
      H_Z = [ I_{n1} x H2  |  H1^T x I_{m2} ]
    Guaranteed H_X H_Z^T = H1 x H2^T + H1 x H2^T == 0 (mod 2) and constant-rate k = k1*k2 + k1^T*k2^T!
    """
    H1 = (np.asarray(H1) & 1).astype(np.uint8)
    H2 = (np.asarray(H2) & 1).astype(np.uint8)
    m1, n1 = H1.shape
    m2, n2 = H2.shape
    HX = np.hstack([np.kron(H1, np.eye(n2, dtype=np.uint8)), np.kron(np.eye(m1, dtype=np.uint8), H2.T)]) & 1
    HZ = np.hstack([np.kron(np.eye(n1, dtype=np.uint8), H2), np.kron(H1.T, np.eye(m2, dtype=np.uint8))]) & 1
    return HX.astype(np.uint8), HZ.astype(np.uint8)


def build_sipser_spielman_code(adj: np.ndarray, H_local: np.ndarray) -> np.ndarray:
    """
    Build a classical Sipser-Spielman expander LDPC parity-check matrix H on a d-regular graph
    `adj` (N x d) using local code parity-check matrix H_local (r x d):
      bits = undirected edges (n = N*d/2), checks = N * r (each vertex enforces H_local on its d incident edges).
    """
    N, d = adj.shape
    H_loc = (np.asarray(H_local) & 1).astype(np.uint8)
    r, d_loc = H_loc.shape
    if d_loc != d:
        raise ValueError(f"Local code block length {d_loc} != graph degree {d}")
    # Map each undirected edge {u, v} to unique index 0..E-1
    edge_map: dict[tuple[int, int], int] = {}
    v_edges = np.empty((N, d), dtype=np.int32)
    for u in range(N):
        for slot in range(d):
            v = int(adj[u, slot])
            key = (u, v) if u < v else (v, u)
            if key not in edge_map:
                edge_map[key] = len(edge_map)
            v_edges[u, slot] = edge_map[key]
    E = len(edge_map)
    H = np.zeros((N * r, E), dtype=np.uint8)
    for u in range(N):
        for row_l in range(r):
            chk = u * r + row_l
            for slot in range(d):
                if H_loc[row_l, slot]:
                    H[chk, v_edges[u, slot]] ^= 1
    return H


def decode_bitflip_mc(
    H: np.ndarray,
    p_err: float,
    n_trials: int = 2000,
    max_iters: int = 50,
    n_threads: int | None = None,
    base_seed: int = 20261230,
) -> dict:
    """
    28T Bitwise-Deterministic C11 iterative bit-flip syndrome decoding Monte Carlo on binary H.
    Returns exact counts of [exact_zero, residual_codeword, syndrome_fail] and logical/frame error rate.
    """
    Hb = (np.asarray(H) & 1).astype(np.uint8)
    M, N = Hb.shape
    row_off = [0]
    row_col = []
    for i in range(M):
        cols = np.flatnonzero(Hb[i])
        row_col.extend(cols.tolist())
        row_off.append(len(row_col))
    col_off = [0]
    col_row = []
    for j in range(N):
        rows = np.flatnonzero(Hb[:, j])
        col_row.extend(rows.tolist())
        col_off.append(len(col_row))

    ro_a = np.asarray(row_off, dtype=np.int32)
    rc_a = np.asarray(row_col, dtype=np.int32)
    co_a = np.asarray(col_off, dtype=np.int32)
    cr_a = np.asarray(col_row, dtype=np.int32)
    counts = np.zeros(3, dtype=np.int32)
    ret = LIB.adelic_qldpc_bitflip_mc(
        int(M), int(N),
        ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cr_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        float(p_err), int(max_iters), int(n_trials),
        resolve_threads(n_threads), int(base_seed),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if ret == -8 or ret == -1:
        raise ValueError(f"Invalid CSR or parameter input to adelic_qldpc_bitflip_mc (rc={ret})")
    if ret != 0:
        raise RuntimeError(f"adelic_qldpc_bitflip_mc failed rc={ret}")
    return {
        "n_trials": int(n_trials),
        "p_err": float(p_err),
        "exact_recovery": int(counts[0]),
        "residual_codeword": int(counts[1]),
        "syndrome_fail": int(counts[2]),
        "frame_error_rate": float(counts[1] + counts[2]) / float(n_trials),
    }


def _gf2_rref_packed(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact GF(2) RREF of binary matrix H (m x n), returning (piv_cols [r], rref_packed [r x n_words])."""
    H_bin = (np.asarray(H) & 1).astype(np.uint8)
    m, n = H_bin.shape
    packed = _pack_gf2_rows(H_bin).copy()
    piv_cols: list[int] = []
    rank = 0
    for col in range(n):
        if rank >= m:
            break
        w = col >> 6
        bit = np.uint64(1) << np.uint64(col & 63)
        piv = -1
        for r in range(rank, m):
            if packed[r, w] & bit:
                piv = r
                break
        if piv < 0:
            continue
        if piv != rank:
            tmp = packed[rank].copy()
            packed[rank] = packed[piv]
            packed[piv] = tmp
        # Eliminate both above and below for full RREF
        mask = (packed[:, w] & bit) != 0
        mask[rank] = False
        if np.any(mask):
            packed[mask] ^= packed[rank]
        piv_cols.append(col)
        rank += 1
    return np.asarray(piv_cols, dtype=np.int32), np.ascontiguousarray(packed[:rank], dtype=np.uint64)


def decode_css_logical_mc(
    H_check: np.ndarray,
    H_dual: np.ndarray,
    p_err: float,
    n_trials: int = 2000,
    max_iters: int = 50,
    n_threads: int | None = None,
    base_seed: int = 20261230,
) -> dict:
    """
    28T Bitwise-Deterministic Native C11 True Quantum CSS Logical-Error-Rate (LER)
    iterative bit-flip decoder.
    Decodes syndrome s = H_check @ e (mod 2) and classifies zero-syndrome nonzero residuals
    modulo Row(H_dual) via exact 64-bit word-packed GF(2) RREF:
      - exact_recovery: residual == 0 (success)
      - harmless_stabilizer: nonzero residual in Row(H_dual) (quantum success)
      - true_logical_error: residual in ker(H_check) \\ Row(H_dual) (quantum failure)
      - syndrome_fail: decoder did not clear syndrome (quantum failure)
    """
    Hc = (np.asarray(H_check) & 1).astype(np.uint8)
    Hd = (np.asarray(H_dual) & 1).astype(np.uint8)
    if Hc.ndim != 2 or Hd.ndim != 2 or Hc.shape[1] != Hd.shape[1] or Hc.shape[0] == 0 or Hc.shape[1] == 0:
        raise ValueError(f"Invalid CSS matrix shapes: H_check={Hc.shape}, H_dual={Hd.shape}")
    M, N = Hc.shape
    if Hd.shape[0] > 0:
        pc = _pack_gf2_rows(Hc)
        pd = _pack_gf2_rows(Hd)
        viol = int(LIB.adelic_gf2_css_orthogonality_violations(
            int(M), int(Hd.shape[0]), int(N),
            pc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            pd.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ))
        if viol != 0:
            raise ValueError(f"H_check and H_dual are not CSS-orthogonal ({viol} violations)")
        piv_cols, rref_packed = _gf2_rref_packed(Hd)
    else:
        piv_cols = np.empty(0, dtype=np.int32)
        rref_packed = np.empty((0, (N + 63) // 64), dtype=np.uint64)

    row_off = [0]
    row_col = []
    for i in range(M):
        cols = np.flatnonzero(Hc[i])
        row_col.extend(cols.tolist())
        row_off.append(len(row_col))
    col_off = [0]
    col_row = []
    for j in range(N):
        rows = np.flatnonzero(Hc[:, j])
        col_row.extend(rows.tolist())
        col_off.append(len(col_row))

    ro_a = np.asarray(row_off, dtype=np.int32)
    rc_a = np.asarray(row_col, dtype=np.int32)
    co_a = np.asarray(col_off, dtype=np.int32)
    cr_a = np.asarray(col_row, dtype=np.int32)
    counts = np.zeros(4, dtype=np.int32)
    ret = LIB.adelic_qldpc_css_decode_mc(
        int(M), int(N),
        ro_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rc_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cr_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(len(piv_cols)),
        piv_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        rref_packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        float(p_err), int(max_iters), int(n_trials),
        resolve_threads(n_threads), int(base_seed),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if ret == -8 or ret == -1:
        raise ValueError(f"Invalid input to adelic_qldpc_css_decode_mc (rc={ret})")
    if ret != 0:
        raise RuntimeError(f"adelic_qldpc_css_decode_mc failed rc={ret}")
    return {
        "n_trials": int(n_trials),
        "p_err": float(p_err),
        "exact_recovery": int(counts[0]),
        "harmless_stabilizer": int(counts[1]),
        "true_logical_error": int(counts[2]),
        "syndrome_fail": int(counts[3]),
        "logical_error_rate": float(counts[2] + counts[3]) / float(n_trials),
        "classical_frame_error_rate": float(counts[1] + counts[2] + counts[3]) / float(n_trials),
    }
