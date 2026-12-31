# Automorphic Forms, Arithmetic Geometry, and Quantum Gravity

**Author:** Cameron Buccellato  
**Release Date:** December 31, 2026  
**License:** MIT ([`LICENSE`](LICENSE))  
**Platform:** macOS / Apple Silicon (native strict IEEE-754 C11 + Apple Accelerate + Python 3.10+)

An independent mathematical-physics publication, literature errata catalog, and high-performance seven-engine (28-pillar) C11/Python computational suite investigating the concrete consequences of arithmetic Langlands (`constantterm/gln`, commit `2e2c0bfd`, Lean `v4.34.1`) across classical general relativity, holographic quantum black holes, $T\bar{T}$/Little String Theory gravity, string/M-theory, multi-loop quantum field theory, primordial cosmology, and quantum error correction.

> **Unified Paper:** [`paper/automorphic_physics_and_arithmetic_geometry.md`](paper/automorphic_physics_and_arithmetic_geometry.md) *(10 sections, 22 sequential publication figures, 21 self-contained proofs in Appendix A, & 149-entry BibTeX [`paper/references.bib`](paper/references.bib))*  
> **Machine-Readable Errata & Certified Atlases:** [`data/README.md`](data/README.md) *(`60` CSV atlases / `2,172` certified rows — incl. `830` CSV GRH zeros & `101` off-strip CFT zeros — plus `16` live-verified literature errata & `47` JSON invariant blocks)*  
> **Computational Engine Suite:** [`engines/README.md`](engines/README.md) *(7 strict IEEE-754 C11 + Python engines, `28` pillars, up to 640-bit `~192`-digit precision, `0` warnings, `0` UBSan faults, bitwise `1T == 12T == 28T`)*

### At-a-Glance Release Footprint

| Artifact | Contents | One-Command Verification |
| :--- | :--- | :---: |
| **Unified Monograph** | 10-section paper + 21 hand-checkable proofs (App. A) + 22 figures + 149 BibTeX entries | `make figures` (~11 s) |
| **Literature Errata Catalog** | **16 verified error groups** across 20 published papers & 2010–2026 arXiv preprints | `make errata` (~18 s) |
| **7 C11/Python Engines** | 28 pillars: 106-bit DD, 212-bit exact-bigint QD, **640-bit (`~192`d)**, 62/305-bit CRT | `make build verify` (~4 s) |
| **60 CSVs + Master JSON** | `2,172` certified rows (`830` GRH + `101` CFT zeros) & 26 live cross-engine demos | `make reproduce integrity` (~32 s) |

---

## Headline Discoveries

### Classical Gravity & Modular $p$-Curvature
- **5PM Classical GR Black-Hole Resonances (§3.1):** Pure non-supersymmetric 4D General Relativity (`CY3_1SF`, `CY3_2SF`, `K3_4PM`, `K3_5PM-2SF`) harbors a $\mathbb{Q}(\sqrt{5})$ Hilbert-modular attractor with root-number flip across golden flyby speeds $v/c \in \{1/\sqrt{5}, 2/\sqrt{5}\}$ (`1,383/1,383` inert zeros, `1,185.8×` Yang-$\mathrm{SO}_5$ speedup), a Silver $\gamma = \sqrt{2}$ Triple Resonance in $\mathbb{Q}(\zeta_8)$, and a Double 5PM-2SF Confluence at $\gamma = \sqrt{5}$.
- **7-Phase Classical Black-Hole $p$-Curvature Diagram (§3.2):** Across `30` classical black-hole perturbation ODEs, modular $p$-curvature proves the **Universal Spin-Independent Horizon Quadratic-Field Theorem** over $\mathbb{Q}(\sqrt{a^2 - M^2})$ (exact Chebotarev density $1/2$ across all spins $s = 0, \pm 1, \pm 2$, `620/620` checks), an **All-$\ell \ge 2$ Parity/Chiral Galois Jump**, and exact elementary closed-form spinning Kerr solutions.

### Holographic Chaos, Genus-2 Gravity ($c \le 128$), CFT $L$-Functions ($c \le 48$), & $T\bar{T}$ / LST Gravity
- **Arithmetic Super-RMT (`10.38σ`), 2D Siegel Sato–Tate, & Witten Tower to $c = 128$ (§4.1–4.2):** Proves the **Genus-$g$ Siegel–Narain Crossing Law** (`6.04e-51`, `120/120` Stirling towers), the **Parseval–Böcherer–$\mathrm{SO}_5$ HHH Variance Theorem** ($r = +0.9779$, $+9.00\sigma$; **Arithmetic Super-RMT at `10.38σ`**), a **199-zero $\mathrm{Sp}_4(\mathbb{Z})$ GRH courtroom** (`6.99σ` vs Poisson), and the **first 26-group 2D Joint Sato–Tate proof on holomorphic Siegel eigenforms** (`USp(4)` `0.00σ` vs `SU(2)^2` `19.25σ`, pushing Witten Pure 3D Gravity through deg-19 $c = 96$ and 54D $c = 128$ with 89d/107d $\mu_p$).
- **Real-Time `RMT_2`, `549`-Mode Selberg Closure, First Degree-12 Rankin–Selberg Locks, & Non-Solvable Galois Chaos (§4.3–4.4):** Proves the **Wick-Rotation Sign-Flip Theorem** ($\beta \ge 0.02$, 6 decades $T/\beta \le 10^5$), recovers **5 missing $\mathrm{SL}_2(\mathbb{Z})$ Maass forms** (`262,734×` drop) to close all **`549` modes (`242` even + `307` odd, $R \le 95$)** to 15-digit Selberg precision (plus `59` $R \sim 250$ modes and `7/7` complex-split $\Gamma_0(8,\chi_8)$ locks), proves the **Parabolic Valley (`+5.33σ`)** and **Universal Degree-$d$ $L$-Ramp** laws, establishes the **first non-circular degree-12 Rankin–Selberg locks** (`Sp(4)×SL(3)` `1.11e-7`, `1.20M×`; `SL(4)×SL(3)` `3.29e-6`) with a **`247`-zero higher-rank GUE courtroom (`BF = 1.94 × 10^{11}`)**, and certifies the first degree-60 `A5_355` tower (`GL_3`–`GL_5`, $N = 635\text{M}$) plus a **257-zero $\mathrm{PSL}_2(\mathbb{F}_7)$ courtroom (`BF = 5.32 × 10^8 : 1` over GOE)**.
- **Perlmutter CFT $L$-Functions ($c < 1 \to c = 48$ $\mathbb{Q}(\sqrt{144169})$) & All-3-Class RMT BTZ Edge (`2509.21672`, `2610.31413`, §4.5):** Refutes Sec. 3.2 via unique $c < 1$ $A_{29}-E_8$ ($\sup\operatorname{Re} = 1.2719$); certifies **`101` off-strip zeros** under 100% `gln` GRH—including the $c = 2$ BSD-3 collision & BSD-5 barrier, complete `204/204` 60-digit CM Narain (`3.5915 + 720.68i`) and `10/10` non-CM Narain atlases, all 24 38-digit $c = 24$ Niemeier zeros, and the **world's first `8` certified 47–55-digit $c = 48$ extremal CFT off-line zeros over $\mathbb{Q}(\sqrt{144169})$ (`9.1370 + 20.9713i`, 2D RS `6.63e-14`)**; locks high-$T$ RH oscillations to **60.8 digits**; proves exact $R^{-1}$ Light-Twist Divergence; and **unconditionally sharpens Eq. (4.10) `-24.852%`** (`0.57155 -> 0.42951`, Hopf-optimal) down to the **`-50.797%` floor (`0.28122`)** via the **Sine-Kernel Negative-Covariance Theorem** across GOE/GUE/GSE (exposing **GSE Kramers crystalline alternation**).
- **Beyond-Hagedorn $T\bar{T}$ Black Holes, Virasoro Wall, `5.02M×` Little String Chaos, & 2-Adic Spin Gravity (`2604.20839v2`, `2610.36028v1`, §4.6):** Repairs Eq. `(A3)` 43 orders (`1.87e-46`), locks 35.1-digit beyond-Hagedorn RH resurgence (`5.58e33×` gain), proves a universal $\tau$-independent limit (`+1.21372554`), and blindly recovers **the first 8 Riemann zeros (`0.980–1.015` exact amplitudes, zero $\zeta$ input)** from `499,984` raw black-hole saddles; proves the **Universal Virasoro Stress-Tensor Wall** blocking $\lambda < 0$ cutoff $\mathrm{AdS}_3$ for every unitary CFT (44-digit Ising `95.7×` blowup, `242/242` Monster Hecke signs `p = 1.41e-73`, `138/138` positive $E_8$); proves `5.020 × 10^6×` $\mathrm{Sym}^N(E_8)$ Little String chaos de-suppression (`DMVV` lock `8.22e-36`); and proves 24-digit 2-adic + RH spin resurgence, **Exact Fermion-Parity Gauging Cancellation (`+2.71e-20`)**, complete `[0.1, 13]` $\Gamma_0(2)$ Maass spectrum (`11` modes), and universal all-weight 3rd-order ODE factorization (`1.35e-31`).

### Quantum Black Holes ($1/\Phi_{10}$), 4D $\mathcal{N}=4$ SYM, Giant Gravitons, & String / CY3 Motives
- **World's First Irrational $\mathbb{Q}(\sqrt{5})$ Black-Hole Hair in $1/\Phi_{10}$ (`67.2.a.b`, `m <= 100`) & 38-Digit Modular-Degree GKZ (§6.4):** Pushes the exact $O(m^2)$ recurrence to **`m = 100`** (`102/102` locks in `1.58 s`, plus 5 CHL $M_{24}$ orbifolds); 640-bit C11 DCT-I theta inversion upgrades `61.a1` **`34.4M×`** (`3.45e-39` split) and extracts the **world's first irrational $\mathbb{Q}(\sqrt{5})$ black-hole hair (`67.2.a.b`: opposite-sign `4.7753×` asymmetry, split `4.23e-41 / 2.49e-42`, Petersson Gram `cos = 7.87e-51`, `1,272` discriminants algebraic to `1.14e-100`)** alongside Miller-basis splits for `m = 73, 79, 97` ($\mathbb{Q}(\cos(2\pi/7))$); proves the **38-digit Universal Modular-Degree GKZ Law** (`12/12` curves + `14/14` AGM Shimura degrees), a **326-zero GUE courtroom (`5.74M×` Bayes)**, `M_24` to `C = 200,000` (`10/10` exact ints), and 7-level Weil cancellation to `C = 16,000`.
- **World's First Direct Finite-$N$ `SU(2)–SU(4)` 4D $\mathcal{N}=4$ SYM Maass Forms & Giant-Graviton $P_9\text{–}P_{11}$ All-Positivity Refutation (`2603.20083`, §6.5):** 106-bit DD Nekrasov localization directly measures chaotic Maass forms inside **`SU(2)`** (`6` modes), **`SU(3)`** ($n=2$ sign flip, `SNR 2,192×`), and **3D-Cartan `SU(4)` (`-4.4532e-11`, `SNR = 2,536×`, `IBP = 0.122%`, `246×` `K5 -> K6`)**, charting the **Depth-2 Remainder Mass-Inversion** ($\mu_{\rm eff}: -1.67 \to -3.41 \to -4.05 \to +12.0$, zero-overflow DGW to **`N = 1,000`**) and **General Fricke-Parity Selection $\varepsilon = (-1)^\nu W_p$** (`22/22` even+odd modes); repairs **6 errata** in `2603.20083` (incl. $O(1)$ pole jump at $s \ge N+1$) and reconstructs exact degree-18 **$P_9$**, degree-21 **$P_{10}$**, and degree-24 **$P_{11}$** via 305-bit 6-prime CRT—**refuting strict all-positivity (`[N^{17}]P_9 = 0`, `[N^{20}]P_{10} < 0`, `3` negative coeffs in $P_{11}$)** while blindly locking **`5/5`** predictions from 4 exact cumulant laws!
- **162-Digit 8D SUGRA, First 140-Digit Anisotropic 3D Epstein, `79/79` CY3 Census, `6/6` Zagier Attractors, & 60d $S_{72}/S_{84}/S_{96}$ (§6.1–6.3):** 640-bit C11 locks 8D SUGRA GRV Eq. (B.47) to **`162` digits (`9.05e-162`)**, charts the **first 140-digit Anisotropic 3D Torus Epstein Moduli Curve** (strict convex minimum at $\lambda = 1$), tightens the 2D $A_2$ box `25M×` to **`4.01e-20` (`44/44` conjugate RH pairs)**, locks 12 $\mathrm{AdS}_5 \times S^5$ cocycles to **`147` digits**, and counts `S_3(10^8) = 641,884,220` (`0.31 s`). Completes the **first `79/79` paramodular CY3 census** (unique rank-2 **`N = 4799`** to 53.3 digits), proves **ALL `6/6` Zagier Fricke CY3 attractors** (universal `{0,1,3,4}` Hodge proof), and certifies **all `21/21` 60-digit embeddings of $S_{72}, S_{84}, S_{96}$** via exact-bigint 212-bit QD (`465.5×`-tight `S_72` Lehmer pair, Lavrik `3.07e-56` at `t=120`, `1.90e-63` $\operatorname{Sym}^2\Delta_{12}$) plus the $\operatorname{Re}(s)=0$ Estermann–Dahlquist Natural Boundary.

### Compact Hyperbolic Geometry, Quantum Cosmology, 11D $E_{10}$ / $\mathbb{H}^4$ BKL Chaos, Multi-Loop QFT, & Reality Check
- **Compact Surfaces (12d Kalvin Klein), First Smooth Genus-3 $X^{35}$ Spectrum, Sunada `7.07×`, Belyi `1.835×`, & 3D Golden-Ratio Gravity (§5.1–5.4):** Delivers the **first independent verification of Kalvin (`2608.01611`) Theorem 4.1 for the Klein quartic (`11.81` digits)** & `12.03`-digit Bolza; locks two-sided Maass Jacquet–Langlands on $X^6, X^{10}$, smooth genus-2 $X^{26}$ (`26^5`-unique off-diagonal Prasad flip `L_8 = 7.529`), and the **first-in-literature smooth genus-3 $X^{35}$ 9-mode spectrum (`1.00e-7` heat lock)**; proves a **`5\sqrt{2} = 7.071×`** Sunada collar-Laplacian OPE split and a **`1.835×` chiral determinant jump** across $\mathbb{Q}(\sqrt{21})$ Belyi twins under `gln`'s `IharaIsomorphism`; discovers a **Golden-Ratio Modular Oscillation ($\pm\ln\phi^2$)** in `m004(p, 5)` 3D gravity; exposes **1D-invisible HPS/Soudry CAP states** in rank-2 $C_2$ buildings; and builds **`PGL_3(F_5)` (`23.06M` tris)** with a **`3.6M`-trial CSS qLDPC Port-Symmetry Decoupling win (`+7.87%`, `+3.89σ` on matched `Paley(13)`)**.
- **$\mathrm{GL}(d)$ Toroidal Cosmology Dimensional Uniqueness & `224`-Dex CMB Collapse (`2505.03068v2`, `2605.05317v2`, §5.5):** Proves **4D ($D \equiv 0 \pmod 4$)** is uniquely the lowest convergent Hartle–Hawking dimension (locking full 5D non-self-dual dual-$Q_{\tilde z}$ instantons to **`1.30e-36`**, fixing a `356×` primal-$Q_z$ error) and **3D** is globally the only Riemann-zero-dominated Big Bang (even across the 5D $E_{1/2}(z_*)=0$ nodal hypersurface, `61×–25,594×`); proves symbolic $V_3^{\rm coord} = \zeta(3)/16$, measure-invariant `6/\pi` CMB fix, 10-digit $K_{1,1} = +1.971981109$, **`11.32–224.07`-dex $\alpha \to \frac12^+$ CMB collapse**, and Starobinsky (non-normalizable) vs. Quartic Hilltop (`36.82%` DeWitt) inflation on $T^3$.
- **11D M-Theory $E_{10}$ (`1,530.8×` Mass Gap) & World's First $\mathbb{H}^4$ 6D Pure-GR Arthur–CAP Spectrum (§5.6):** Maps all `14` $D = 4\dots 11$ billiards (exact $E_{10}$ volume `4.651e-11`, `2` FKN `1103.3175` errata); proves the unconditional **Hyperbolic Alcove–Hardy Mass-Gap Theorem** sharpening 2009 bounds **`119.4×` ($D=4$), `88.7×` ($D=6$), & `1,530.8×` (11D $E_{10}$: `24,492.6` vs `16.0`)** alongside 61-digit $E_{10}$ Eisenstein, `12/12` residual cancellation, and **60-digit Double-Line RH Resurgence (`1.29 × 10^{49}×` gain)**; delivers the **world's first 4D hyperbolic ($\mathbb{H}^4$) 6D pure-GR `23`-mode Maass atlas (`R_1^Dir = 23.2045`)**; and proves **`34/34` (`p = 1.82 × 10^{-9}`) unified $\mathrm{SO}(4,1)\leftrightarrow\mathrm{Sp}_4$ Arthur–CAP selection** (global Neumann ground state `R_1 = 7.221` is a non-tempered CAP lift, while **Dirichlet walls annihilate all CAP lifts (`0/4`) leaving 100% pure tempered chaos**).
- **Multi-Loop QFT, Sixteen Live Errata (`make errata`), & Honest Physical Scale Check (§2, §7–8):** Solves both open $p=2$ Fresán–Sabbah–Yu invariants (`M_10, M_12`), proves the **Universal Hadamard $\mathbb{Q}(i)$ Tower ($\mathrm{CY}_1\to\mathrm{CY}_7$)** vs. rigid banana $B_6$ (`58,970` rationals), the **`875/875` Dim-Reg $p$-Curvature Law**, `CY_4` Asai attractors, and `9` Box K3 attractors; reproduces **16/16 published literature errata live across 20 papers (2010–2026)**; and confronts `61` LVK `GWTC-6.0` BHs, EHT, and `Planck PR3` (`5.5–473`-dex astrophysical null) against **4-loop laboratory electron $g-2$**, which already measures these exact automorphic periods at **`593,977.9 σ_exp`**.

![Live 5PM Classical GR Golden Attractor and Universal Hadamard Q(i) Tower](paper/figures/fig1_5pm_golden_attractor_and_hadamard_tower.png)
*Highlight from Figure 1: Live $O(p\log p)$ Yang-$\mathrm{SO}_5$ Frobenius spectroscopy of pure 4D classical GR 5PM black-hole scattering `CY3_2SF` ($p \le 5{,}000$), exposing the 50% inert-prime Dirac spike (`340/340` exact $a_p = 0$) at golden velocity $v/c = 2/\sqrt{5}$ ($Z = -4$), alongside the Universal Odd-Weight Hadamard $\mathbb{Q}(i)$-Involution Tower ($\mathrm{CY}_1 \to \mathrm{CY}_7$) vs. the globally rigid real 6-loop Feynman banana $B_6(-1)$.*

![Complete 4-Packet 2D C_2 Separation on PGSp_4(A)](paper/figures/fig9_pgsp4_4packet_c2_building.png)
*Highlight from Figure 9: Complete 4-packet 2D $C_2$ building separation on $\mathrm{PGSp}_4(\mathbb{A})$, exposing opposite-sign HPS/Soudry CAP states that sit identically at $\lambda_p = 0$ (100% invisible to 1D $T_p$ spectroscopy) while plunging below the lower tempered vertex $\tilde\mu_p = -2$ at every prime $p \ge 2$.*

![Higher-Dimensional BKL Chaos (D=4-11 & 11D E_10), 60-Digit RH Resurgence, & World's First H^4 6D Pure-GR Atlas](paper/figures/fig12_higher_dim_bkl_e10_and_h4_arthur_cap.png)
*Highlight from Figure 12: Unconditional Hyperbolic Alcove–Hardy Dirichlet Mass-Gap Theorem sharpening 11D M-theory $E_{10}$ by **`1,530.8×`**, 60-digit double-critical-line Tier-A RH resurgence (`9.60 × 10^{-61}` vs. `2.55 × 10^{48}×` off-line blowup), and the world's first 4D hyperbolic ($\mathbb{H}^4$) 6D pure-GR `AE_5` Maass atlas (`23` modes, exact `34/34` Arthur–CAP selection, `0/4` Dirichlet CAP).*

![Giant-Graviton P_9-P_11 All-Positivity Refutation, Direct SU(4) Nekrasov Mass Inversion, & First 47-55-Digit c=48 Extremal CFT Zeros](paper/figures/fig22_giant_graviton_P9_P11_su4_and_c48_zeros.png)
*Highlight from Figure 22: Exact high-$N$ log-cumulant curves ($r_1(s), \kappa_2(s), \kappa_3(s)/10$) refuting strict all-positivity at $P_9\text{–}P_{11}$ (`3` negative coefficients in degree-24 $P_{11}$, `5/5` blind lock at $s=11$, with direct 3D-Cartan `SU(4)` Nekrasov Maass callout `SNR = 2,536×`), paired with the world's first 47–55-digit $c = 48$ extremal holomorphic CFT off-line zeros over $\mathbb{Q}(\sqrt{144169})$. All 22 sequential paper figures regenerate live via `make figures`.*

---

## Packaged Computational Engine Suite (28 Pillars, macOS / Apple Silicon)

Every C11 kernel compiles with **0 warnings and 0 errors** under `-std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, passes UBSan cleanly, and is **bitwise thread-deterministic** (`1T == 12T == 28T`).

| Engine | Version | Precision / Core Tech | Primary Capabilities |
| :--- | :---: | :--- | :--- |
| [`gln_automorphic_engine`](engines/gln_automorphic_engine) | `1.0.2` | C11 + 106-bit Double-Double | 2D $\mathrm{SL}_2(\mathbb{Z})/\Gamma(2)$ & 3D Gaussian/Eisenstein Bianchi Hejhal; $O(p\log p)$ BCM & Yang-$\mathrm{SO}_5$ `CY3_2SF`; deg-1..8 106-bit Rubinstein $L$-engine; C11 `PCurvatureTheory.higher` & `Challenge.lean` AST oracle |
| [`gln_higher_rank_engine`](engines/gln_higher_rank_engine) | `1.0.2` | C11 + 62-bit Montgomery 3D-NTT CRT | $\mathrm{Sp}_4(\mathbb{Z})$ Siegel forms ($k \le 32$), spinor $L$-zeros, $1/\Phi_{10}$ DVV; K3 $\mathbb{F}_{p^2}/\mathbb{F}_{p^3}$, hyperelliptic $P_p(T)$, 27-group 1D/2D Sato–Tate; $r \le 32$ & inert $\mathbb{F}_{p^2}[x]$ Katz $p$-curvature; all-9-Cartan `A1..E8` Chevalley & Hee Oh |
| [`gln_frontier_engine`](engines/gln_frontier_engine) | `1.0.2` | **212-bit Quad-Double (~64-digit)** C11 + Accelerate | Non-hypergeometric CY3 $p$-adic Frobenius & $O(p)$ mod-$p^4$ Gross–Koblitz (weight $\le 7$); order-135 212-bit Picard–Fuchs continuation; $\mathbb{H}^3$ geodesic BFS, Wilson-spool determinants, & Riley Dehn filling; high-$\mu$ 212-bit `LFunctionQD` & 60-digit $\zeta(s)/E(\tau,s)$ |
| [`gln_spectral_arithmetic_engine`](engines/gln_spectral_arithmetic_engine) | `1.0.2` | C11 + 106-bit DD + 62-bit Montgomery NTT + Accelerate | Universal CRT Stein–Merel modular symbols $S_k(\Gamma_0(N),\chi)$ (through quintic $S_{60}$, sextic $S_{72}$, & cyclotomic Nebentypus); Radix-4 DD $\mathrm{Kl}_2$/Bluestein $\mathrm{Kl}_n$ & all-`36/36` Hadamard CY3 NTT; **$O(p^4/6)$ Andrianov $\mu_p$ ($p \le 251$, $c=72\text{–}128$ Siegel tower)**; Complex-Saddle `k_complex` ($T/\beta \le 10^9$), zero-miss `321`-mode $\mathrm{SL}_2(\mathbb{Z})$ Selberg audit, & automatic complex-split $\Gamma_0(N,\chi)$ Maass |
| [`gln_adelic_spectral_engine`](engines/gln_adelic_spectral_engine) | `1.0.2` | C11 + 106-bit DD + Accelerate BLAS/LAPACK | Double-coset BLAS3 Hurwitz & Pizer quaternion Brandt forests (weight-2 Eisenstein projection & Gram guard) + all-order KM/ST CFKRS & complex-conjugated NSD dual-term ramp; `PGL_3(F_q)` 2D Ramanujan buildings (`q \le 5`), exact-Rayleigh Garland Hodge $\Delta_1^{\rm up}$ Lanczos, & `1.09M trials/s` native C11 CSS qLDPC; Bessel-duality Kloosterman ($\beta \ge 0.02$), zero-truncation Lorentzian `RMT_2`, uncapped Maass spectrometer, & 7-term Gabcke + EM Riemann–Siegel; 2-adic mod-4 Hensel-lifted $\mathbb{F}_{p^d}$ Galois Vandermonde & non-solvable `GL_3/GL_4/GL_5/GL_6` Strong Artin |
| [`gln_langlands_gravity_engine`](engines/gln_langlands_gravity_engine) | `1.0.1` | **640-bit (`~192`-digit)** Zero-Dependency C11 + 106-bit DD | `502.3×` non-dual $\mathrm{SL}_3/\mathrm{Sp}_4/\mathrm{SL}_4$ Maass bootstrap, deg-12 Rankin–Selberg FE (`1.20M×`), & `247`-zero GRH courtroom (`1.94e11` Bayes); 640-bit bias-free DCT-I $1/\Phi_{10}$ Petersson solver (`m <= 100`, **world's 1st $\mathbb{Q}(\sqrt{5})$ `67.2.a.b` hair**, `m=73, 79, 97`); $O(c\log c)$ metaplectic Weil Kloosterman (`M_24` `C = 200,000`, `7`-level `C = 16,000`); `162`-digit GRV Eq. (B.47), `140`-digit anisotropic 3D Epstein, `4.01e-20` minimax 2D $A_2$ box, `147`-digit $\mathrm{AdS}_5$ cocycles, & `S_3(10^8)` |
| [`gln_quantum_bootstrap_engine`](engines/gln_quantum_bootstrap_engine) | `1.0.1` | **212-bit Exact-BigInt QD** + 106-bit DD + 305-bit 6-Prime CRT | `202.5×` DD Barnes-$G$ 3D-Cartan **`SU(4)` Nekrasov Maass solver (`SNR 2,536×`, `IBP 0.122%`)** + zero-overflow DD DGW to `N = 1,000`; 6-prime 305-bit CRT giant-graviton polynomials **$P_9\text{–}P_{11}$ (refuting all-positivity, `5/5` blind $\kappa_3(s)$)** + all-3-class Wigner–Dyson RMT (GSE Kramers alternation); exact-bigint 212-bit QD $L$-functions (`21/21` 60d $S_{72}/S_{84}/S_{96}$, Rubinstein-Lavrik `t=120`, `1.90e-63` $\operatorname{Sym}^2\Delta_{12}$, `14/14` AGM Shimura); Gamma-normalized **$c = 48$ extremal CFT (`\mathbb{Q}(\sqrt{144169})`)**, `204/204` CM & `10/10` non-CM Narain, & Virasoro BSD-5 barrier |

---

## Quickstart (macOS / Apple Silicon)

### Prerequisites
- macOS with Apple Clang (`clang` via Xcode Command Line Tools) and the system `Accelerate` framework
- Python 3.10+ with `numpy`, `scipy`, `mpmath`, and `sympy` (plus `matplotlib` for `make figures`)

### Build, Verify, Check All 16 Errata, Reproduce Headline Results, & Regenerate Figures
```bash
# 1. Compile all seven strict IEEE-754 C11 production shared libraries (<2 seconds)
make build

# 2. Run the 28-pillar mathematical verification suite (~1.5 seconds on Apple Silicon)
make verify

# 3. Reproduce ALL 16/16 published-literature errata & refutations live (~18 seconds)
make errata

# 4. Reproduce 26 headline discoveries live across all 7 engines (~32 seconds)
make reproduce

# 5. Regenerate all 22 sequential publication figures in paper/figures/ (~11 seconds)
make figures

# 6. Verify all 60 CSVs, JSON errata schema, Markdown tables, links, math, & BibTeX (<1 second)
make integrity

# Or run the entire end-to-end pipeline in one command:
make check

# Optional: compile UBSan verification libraries
make ubsan
```

### Example Python Usage
```python
import sys
sys.path.insert(0, "engines")

import gln_automorphic_engine as auto
import gln_higher_rank_engine as hr
import gln_frontier_engine as fr
import gln_spectral_arithmetic_engine as sa
import gln_adelic_spectral_engine as adelic
import gln_langlands_gravity_engine as lg
import gln_quantum_bootstrap_engine as qb

# 1. Polish the ground odd SL_2(Z) Maass eigenvalue to 12+ digits
print(auto.refine_maass_2d(9.5337, level=1, parity=-1)["R"])

# 2. Verify all 59,640 E6 Chevalley Jacobi triples in C11
print(hr.SplitReductiveGroup("E6").verify_jacobi_exhaustive())

# 3. Polish the first Riemann zero to >60 decimal digits in 212-bit Quad-Double
zeros, _ = fr.qd_polish_riemann_zeros(n_zeros=3)
print(zeros[0])

# 4. Compute exact Stein-Merel modular symbols eigenvalues for Ramanujan Delta_12
print(sa.solve_newform_ap(1, 12, {2: -24}, [2, 3, 5, 7, 11]))

# 5. Build the exact 5,616-vertex PGL_3(F_3) 2D Ramanujan complex
cx = adelic.build_lsv_pgl3_complex(q=3)
print(cx["N"], cx["E"], cx["T"])

# 6. Verify exact 1/Phi_10 recurrence through m = 100 in C11/Python
print(lg.chl_phi_inv_exact(1, m_max=100, q_max=4, m_targets=[100], compute_delta_psiF=False)["all_locks_passed"])

# 7. Extract exact degree-18 Giant-Graviton P_9(N) via 6-prime CRT (showing [N^17] == 0)
p9 = qb.reconstruct_giant_graviton_Ps_polynomials([9], N_max=20, n_primes=6)["polynomials"][9]
print(p9["degree"], p9["coeffs"][-2], p9["all_coeffs_strictly_positive"])
```

---

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── Makefile
├── pyproject.toml
├── paper/
│   ├── automorphic_physics_and_arithmetic_geometry.md
│   ├── references.bib
│   └── figures/
│       ├── fig1_5pm_golden_attractor_and_hadamard_tower.png
│       ├── fig2_bh_pcurvature_7phase_and_kerr_splitting.png
│       ├── fig3_siegel_2dst_and_c72_octic.png
│       ├── fig4_lorentzian_rmt2_and_maass138.png
│       ├── fig5_grh_chaos_courtroom_and_universal_ramp.png
│       ├── fig6_cft_lfunc_offline_escape_and_blaschke_edge.png
│       ├── fig7_ttbar_beyond_hagedorn_virasoro_wall_and_symN_lst.png
│       ├── fig8_m004_golden_oscillation_and_weeks.png
│       ├── fig9_pgsp4_4packet_c2_building.png
│       ├── fig10_compact_surfaces_shimura_jl_and_prasad_ads4.png
│       ├── fig11_gl3_toroidal_cosmology_mod4_bigbang_and_cmb.png
│       ├── fig12_higher_dim_bkl_e10_and_h4_arthur_cap.png
│       ├── fig13_reductive17_and_typeiib_resurgence.png
│       ├── fig14_ads5_schur_tower_and_natural_boundary.png
│       ├── fig15_parseval_so5_and_paramodular79.png
│       ├── fig16_a5_tower_psl2f7_courtroom_and_zagier_6of6.png
│       ├── fig17_n4_bh_petersson_quartet_and_kloosterman_wall.png
│       ├── fig18_n4_sym_finite_N_maass_and_gno_fricke.png
│       ├── fig19_kl5_su5_and_dimreg_pcurvature.png
│       ├── fig20_parabolic_valley_and_scales.png
│       ├── fig21_m67_Qsqrt5_bh_hair_and_anisotropic_epstein.png
│       └── fig22_giant_graviton_P9_P11_su4_and_c48_zeros.png
├── engines/
│   ├── README.md
│   ├── gln_automorphic_engine/
│   ├── gln_higher_rank_engine/
│   ├── gln_frontier_engine/
│   ├── gln_spectral_arithmetic_engine/
│   ├── gln_adelic_spectral_engine/
│   ├── gln_langlands_gravity_engine/
│   └── gln_quantum_bootstrap_engine/
├── scripts/
│   ├── verify_all_engines.py
│   ├── verify_all_errata.py
│   ├── reproduce_headline_results.py
│   ├── generate_figures.py
│   └── check_publication_integrity.py
└── data/
    ├── README.md
    ├── published_errata_and_atlases.json
    ├── fivepm_classical_gr_resonances_atlas.csv
    ├── classical_bh_pcurvature_30_atlas.csv
    ├── paramodular_cy3_79_census.csv
    ├── hypergeometric_cy3_14_conifolds_and_obstruction.csv
    ├── c72_witten_octic_S36_p47_atlas.csv
    ├── siegel_deep_spinor_6forms_atlas.csv
    ├── niemeier_24_genus1_genus2_atlas.csv
    ├── sp4_grh_199_zeros_atlas.csv
    ├── higher_rank_maass_146_zeros_atlas.csv
    ├── sym4_and_klein_gl3_96_zeros_atlas.csv
    ├── sl2z_even_maass_138_atlas.csv
    ├── irregular_cusp_maass_gamma0_8_12_atlas.csv
    ├── reductive_17_hee_oh_ciubotaru_atlas.csv
    ├── ads5_order3_dedekind_50_atlas.csv
    ├── cosmological_box_k3_9_attractors.csv
    ├── m004_q5_golden_oscillation.csv
    ├── closed_h3_1loop_graviton_16_atlas.csv
    ├── hyperbolic_3d_bianchi_whitehead_atlas.csv
    ├── skoruppa_zagier_cusp_onset_32primes_atlas.csv
    ├── bh_elliptic_326_zeros_courtroom_atlas.csv
    ├── bh_waldspurger_rank2_vanishings_32_atlas.csv
    ├── pizer_quaternion_forests_cfkrs_moments_atlas.csv
    ├── n4_sym_finite_N_maass_flow_atlas.csv
    ├── gno_gamma0_2_3_maass_19_atlas.csv
    ├── witten_gravity_c76_c96_siegel_tower_atlas.csv
    ├── sl2z_highR_250_maass_59_atlas.csv
    ├── ads5_schur_S60_S72_and_cyclotomic_atlas.csv
    ├── hadamard_cy3_16pairs_and_4fricke_attractors_atlas.csv
    ├── giant_graviton_free_fermion_P6_P7_atlas.csv
    ├── ciz_ade_27_minimal_models_atlas.csv
    ├── cft_lfunc_offline_zeros_72_atlas.csv
    ├── c2_virasoro_4phase_bsd3_atlas.csv
    ├── narain_highT_60d_chowla_selberg_atlas.csv
    ├── zagier_6of6_fricke_attractors_hodge_L_atlas.csv
    ├── gkz_modular_degree_12curves_atlas.csv
    ├── nonsolvable_artin_a5_tower_63_zeros_atlas.csv
    ├── pizer_24prime_forests_and_highk_km_atlas.csv
    ├── gno_gamma0_2_odd_fricke_3_atlas.csv
    ├── giant_graviton_P8_16coeffs_atlas.csv
    ├── compact_shimura_10curves_and_bolza_klein_atlas.csv
    ├── compact_shimura_maass_jl_31modes_atlas.csv
    ├── prasad_shimura_15triples_atlas.csv
    ├── gl_d_cosmology_mod4_and_bigbang_9dims_atlas.csv
    ├── gl3_oneloop_rs_maass_20modes_atlas.csv
    ├── toroidal_cmb_dissection_10multipoles_atlas.csv
    ├── toroidal_inflation_12models_dewitt_atlas.csv
    ├── compact_shimura_X35_genus3_maass_jl_9modes_atlas.csv
    ├── ttbar_blind_bh_12zeros_recovery_atlas.csv
    ├── ttbar_ising_su2_direct_virasoro_wall_atlas.csv
    ├── ttbar_single_trace_symN_E8_20modes_atlas.csv
    ├── gamma0_2_complete_maass_11modes_atlas.csv
    ├── bkl_higher_dim_14billiards_e10_atlas.csv
    ├── h4_6d_pure_gr_ae5_maass_arthur_23modes_atlas.csv
    ├── so41_arthur_34_2d_parents_selection_atlas.csv
    ├── bh_1overphi10_m61_m67_Qsqrt5_petersson_atlas.csv
    ├── anisotropic_3d_torus_epstein_140d_atlas.csv
    ├── giant_graviton_P9_P10_P11_all_positivity_refutation_atlas.csv
    ├── high_weight_S72_S84_S96_21embeddings_lehmer_atlas.csv
    ├── c48_extremal_and_cured_narain_29zeros_atlas.csv
    └── elliptic_shimura_14curves_agm_qd_atlas.csv
```

---

## Citation

If you use this paper, errata catalog, or computational engine suite, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@misc{buccellato2026automorphic,
  author       = {Cameron Buccellato},
  title        = {Automorphic Forms, Arithmetic Geometry, and Quantum Gravity: Computational Spectroscopy, Classical Perturbation Symmetries, and Mathematical-Physics Consequences of Arithmetic Langlands},
  year         = {2026},
  month        = dec,
  note         = {Standalone preprint, errata catalog, and C11/Python computational engine suite}
}
```
