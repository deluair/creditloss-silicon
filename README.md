<p align="center">
  <img src="docs/banner.jpg" alt="creditloss-silicon banner" width="100%" />
</p>

# creditloss-silicon

**Multi-Factor Gaussian Copula Portfolio Credit Loss Monte Carlo, Glasserman-Li (2005) Exponential-Tilting Importance Sampling, Exact Euler Risk Contributions & Vasicek ASRF Limit in Raw Apple Silicon ARM64+NEON**

`creditloss-silicon` emits a standalone, ad-hoc codesigned **33,184-byte** Apple Silicon ARM64+NEON Mach-O executable (`dist/creditloss_silicon`) with **zero libc/libm imports** (`nm -u` empty), raw Darwin `svc #0x80` syscalls, and **927 hand-scheduled NEON SIMD instructions** (`649` `.2d` FP64/I64 + `278` `.16b`). Calibrated strictly to primary public US banking data (**Federal Reserve Board CHGDEL 1985–2026 Q3**, **FRED**, and **FDIC BankFind 2026 Q3 Call Reports** across all **4,214** active FDIC-insured US commercial banks), it computes exact analytic Vasicek ASRF benchmarks, 100k–200k scenario multi-factor Gaussian copula Monte Carlo with exact Pass-2 Euler Expected Shortfall attribution, and Glasserman-Li two-step Importance Sampling delivering up to **2,763× variance reduction** at the 99.99% credit loss tail — while beating fair `-O3 -mcpu=native` NEON-C by **1.29×** end-to-end (**1.38×** on Monte Carlo at **462.5M obligor-scenarios/sec**), scalar C by **2.51×**, and vectorized Python/NumPy/SciPy by **16.39×**.

---

## Executive Highlights

| Metric | Value | Source Receipt |
|---|---|---|
| Standalone ARM64+NEON Mach-O size | **33,184 bytes** (limit: 65,536 B) | `dist/creditloss_silicon` |
| External library imports (`nm -u`) | **0** (pure `svc #0x80` Mach-O, `codesign -vvv` valid) | `scripts/verify.sh` |
| Instruction mix (`otool -tvj`) | **3,349 insns** (`649` NEON `.2d` + `278` NEON `.16b`, `0` `x18`/`udf`/`xzr` issues) | `results/benchmark_results.json` |
| Full 3-Stage Latency (436 exposures, 5 factors, 100k MC + 10k IS) | **173.09 ms** (vs 223.49 ms NEON-C, 434.62 ms Scalar C, 2,837.33 ms Python) | `results/benchmark_results.json` |
| Single-Core Speedups (`creditloss_silicon`) | **16.39×** vs Python · **2.51×** vs Scalar C · **1.29×** vs NEON-C | `results/benchmark_results.json` |
| Stage-2 MC Throughput (200k scenarios × 436 buckets = 87.2M pairs) | **462.52 M obligor-scenarios/sec** (**1.38×** vs NEON-C, **3.51×** vs Scalar C, **5.55×** vs NumPy) | `results/benchmark_results.json` |
| Glasserman-Li Two-Step IS Variance Reduction (99.99% tail, $750B) | **2,763.2× VRF** (`p_IS = 9.26e-5 ± 1.83e-6`, 50.7% tail hit rate, ESS = 2,037) | `results/empirical_results.json` |
| Primary US Banking Universe (2026 Q3 FDIC `ACTIVE:1 AND INSFDIC:1`) | **4,214 insured banks** ($26.77T assets, $11.36T 5-segment loans; Top-100 = **$8.33T**, 73.35%) | `data/segment_calibration.json` |
| 50-Digit `mpmath` Transcendental ULP Audit (`CLMP` Probe) | `vec_log` ≤ 2 ULP (incl. `5e-324`) · `vec_exp` ≤ 1 ULP (`[-745.13, +709.7827]`) · `sin`/`cos` ≤ 1 ULP | `tests/test_creditloss.py` |

---

## Benchmarks & Microarchitectural Engineering

<p align="center">
  <img src="docs/benchmark_speedup.png" alt="Hardware-timed benchmark speedups and throughput" width="100%" />
</p>

### Suite A: Full 3-Stage Pipeline (N = 436 Real US Bank Buckets, K = 5 Factors, 100k MC + 10k IS)

All three native executables use the exact same binary ABI (`CLM1`/`CLMO`), counter-based SplitMix64 → Xoshiro256\*\* PRNG, Box-Muller pairing, and ARM64 `CNTVCT_EL0`/`CNTFRQ_EL0` hardware cycle timers (`(dt/freq)*1e9 + ((dt%freq)*1e9)/freq`). Timings are 5-run medians on Apple M5 (`macOS 27.3.1`, `arm64`). Both C baselines are compiled with `-O3 -mcpu=native -Wall -Wextra -Werror`, and `creditloss_c_simd` uses explicit `<arm_neon.h>` FP64 NEON intrinsics with vectorized Estrin transcendentals (zero handicapping).

| Engine | Stage 1: Vasicek ASRF (ms) | Stage 2: 100k MC + Euler RC (ms) | Stage 3: 10k Glasserman-Li IS (ms) | Total (ms) | Total Speedup vs Engine |
|---|---:|---:|---:|---:|---:|
| **Python / NumPy / SciPy** | 0.592 | 528.775 | 2,307.744 | 2,837.328 | **16.39×** |
| **Scalar C (`-O3 -mcpu=native`)** | 0.360 | 331.433 | 102.822 | 434.623 | **2.51×** |
| **NEON-C (`-O3 -mcpu=native`, `<arm_neon.h>`)** | 0.273 | 130.171 | 93.038 | 223.490 | **1.29×** |
| **`creditloss_silicon` (Raw ARM64+NEON)** | **0.238** | **94.327** | **78.514** | **173.087** | **1.00×** |

### Suite B: Stage-2 Monte Carlo Throughput (200,000 Scenarios × 436 Exposures = 87.2M Obligor-Scenarios)

| Engine | Median MC Time (ms) | Throughput (M Obligor-Scenarios / s) | Speedup (`creditloss_silicon` vs) |
|---|---:|---:|---:|
| Python / NumPy / SciPy | 1,045.795 | 83.38 | **5.55×** |
| Scalar C (`-O3 -mcpu=native`) | 661.683 | 131.79 | **3.51×** |
| NEON-C (`-O3 -mcpu=native`) | 260.613 | 334.60 | **1.38×** |
| **`creditloss_silicon` (Raw ARM64+NEON)** | **188.532** | **462.52** | **1.00×** |

### Why Raw ARM64+NEON Beats `-O3 -mcpu=native` NEON-C

1. **8-Scenario Tiling with 4 Permanent Accumulators (`v28..v31`):** Stage 2 holds all 4 `.2d` portfolio loss accumulators (`8` scenarios) permanently in `v28..v31` across all $N$ obligors with zero stack spills, loading each obligor's `c_i`, `d_i / b_i`, and `a_{i,k} / b_i` once across 8 parallel scenarios.
2. **2×-Interleaved Fused Xoshiro256\*\* + Estrin Box-Muller (`bm_pair_2x`):** Because `5 = 1 + 4` and `9 = 1 + 8`, full Xoshiro256\*\* runs in pure NEON `.2d` shifts/adds/XORs with zero 64-bit multiplies. `bm_pair_2x` interleaves two `.2d` pipes (4 scenarios = 8 normals per call), hiding `fdiv.2d` latency behind `scvtf` + `ang` Cody-Waite reduction and hiding `fsqrt.2d` latency behind dual Estrin `sin`/`cos` trees.
3. **2×-Interleaved `vec_exp_2x` inside Cody `erfc` & Stage 3 Newton-Raphson:** Inside `vec_erfc_pos` (`erfc_eval_r2`/`erfc_eval_r3`), both `exp(-ysq^2)` and `exp(-del_x)` execute simultaneously in one `vec_exp_2x` call. Stage 3 runs 4-obligor-interleaved Newton-Raphson (`vec_exp_2x` + dual overlapped `fdiv.2d`) plus 2-scenario-parallel NEON Xoshiro256\*\* Bernoulli sampling.
4. **Tail-Only Pass-2 Euler Replay:** Counter-based SplitMix64 seeding per scenario enables Stage 2 Pass 2 to skip ~92% of scenario pairs where $L_m < \text{VaR}_{99\%}$, computing exact per-obligor Euler ES risk contributions ($\sum_i \text{RC}_i^{\text{ES}} \equiv \text{ES}$ to `< 1e-12` relative error) with $O(M)$ memory.

---

## Mathematical Model & Vasicek Reconciliation

<p align="center">
  <img src="docs/loss_distribution_is.png" alt="Vasicek ASRF convergence and Glasserman-Li IS variance reduction" width="100%" />
</p>

### 1. Multi-Factor Gaussian Copula & Exact Vasicek ASRF Limit

For $N$ exposures with loss-given-default amounts $c_i = \text{EAD}_i \cdot \text{LGD}_i$, unconditional default probabilities $p_i$, thresholds $d_i = \Phi^{-1}(p_i)$, factor loading vectors $a_i \in \mathbb{R}^K$ with $\rho_i = \|a_i\|_2^2 \in (0, 1)$, and idiosyncratic weights $b_i = \sqrt{1 - \rho_i}$:

$$X_i = a_i^\top Z + b_i \varepsilon_i, \qquad L = \sum_{i=1}^N c_i \mathbf{1}\{X_i \le d_i\}, \qquad Z \sim \mathcal{N}(0, I_K), \quad \varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$

In the infinite-granularity single-factor limit ($K=1$, $N \to \infty$), Stage 1 evaluates the exact Vasicek (2002) ASRF quantiles and Expected Shortfall via 32-point Gauss-Legendre quadrature on $[z_\alpha, z_\alpha + 8.5]$ (verified against `scipy.stats.multivariate_normal` bivariate normal CDF to `< 1e-7` relative error) and exact ASRF Unexpected Loss via 64-point composite Gauss-Legendre quadrature on $[-8.5, 8.5]$:

$$\text{VaR}_\alpha^{\text{Vas}} = \sum_{i=1}^N c_i \Phi\!\left(\frac{d_i + \sqrt{\rho_i} z_\alpha}{\sqrt{1-\rho_i}}\right), \qquad \text{ES}_\alpha^{\text{Vas}} = \sum_{i=1}^N \frac{c_i}{1-\alpha} \int_{z_\alpha}^{\infty} \Phi\!\left(\frac{d_i + \sqrt{\rho_i} z}{\sqrt{1-\rho_i}}\right)\phi(z)\,dz.$$

**Suite C Convergence ($1T homogeneous portfolio, PD = 1.5%, LGD = 45%, ρ = 0.18):**

| Obligors $N$ | Vasicek VaR 99.9% ($B) | MC VaR 99.9% ($B) | Granularity Add-On | Vasicek ES 99.9% ($B) | MC ES 99.9% ($B) |
|---:|---:|---:|---:|---:|---:|
| 50 | 77.12 | 90.00 | **+16.70%** | 93.63 | 102.77 |
| 100 | 77.12 | 85.50 | **+10.87%** | 93.63 | 101.79 |
| 250 | 77.12 | 81.00 | **+5.03%** | 93.63 | 100.01 |
| 500 | 77.12 | 80.10 | **+3.87%** | 93.63 | 96.79 |
| 1,000 | 77.12 | 76.95 | **-0.22%** | 93.63 | 93.26 |
| 5,000 | 77.12 | 78.39 | **+1.65%** | 93.63 | 92.87 |

### 2. Glasserman-Li (2005) Two-Step Importance Sampling

To estimate rare-event tail probabilities $P(L > x)$ and conditional tail expectations $\mathbb{E}[L \mid L > x]$ without crude-MC collapse:
1. **Macro Factor Shift:** Draw $Z \sim \mathcal{N}(\mu^*, I_K)$ where $\mu^*$ solves the exact Glasserman-Li (2005) Eq. (17) joint saddlepoint $\max_z \{\inf_{\theta \ge 0} [\psi_z(\theta) - \theta x] - \frac{1}{2}\|z\|_2^2\}$ via Envelope-Theorem L-BFGS-B.
2. **Conditional Exponential Twisting:** Given $Z$, if $\sum_i c_i p_i(Z) < x$, solve $\psi'_Z(\theta^*) = x$ in-kernel via 4-obligor-interleaved NEON Newton-Raphson, sample $D_i \sim \text{Bernoulli}(p_i(\theta^*, Z))$, and weight by the exact Radon-Nikodym likelihood ratio $W = \exp(-\mu^{*\top} Z + \frac{1}{2}\|\mu^*\|_2^2 - \theta^* L + \psi_Z(\theta^*))$.

**Glasserman-Li Tail Ladder on Top-100 US FDIC-Insured Banks (10k IS vs 100k Crude MC):**

| Tail Threshold $x$ | Crude MC 100k $\hat{p}_{\text{MC}}$ | Glasserman-Li 10k $\hat{p}_{\text{IS}} \pm \text{SE}$ | IS Tail ES ($B) | IS Hit Rate | ESS (of 10k) | Variance Reduction (VRF) |
|---:|---:|---:|---:|---:|---:|---:|
| **$450B** | $5.99 \times 10^{-3}$ | $6.04 \times 10^{-3} \pm 1.01 \times 10^{-4}$ | 521.81 | 49.3% | 2,633 | **58.9×** |
| **$520B** | $2.49 \times 10^{-3}$ | $2.27 \times 10^{-3} \pm 4.09 \times 10^{-5}$ | 592.01 | 49.6% | 2,348 | **135.0×** |
| **$580B** (99.9%) | $1.06 \times 10^{-3}$ | $9.95 \times 10^{-4} \pm 1.76 \times 10^{-5}$ | 652.65 | 50.2% | 2,413 | **319.2×** |
| **$620B** | $6.50 \times 10^{-4}$ | $5.72 \times 10^{-4} \pm 1.09 \times 10^{-5}$ | 692.56 | 50.4% | 2,153 | **479.6×** |
| **$680B** | $2.90 \times 10^{-4}$ | $2.47 \times 10^{-4} \pm 4.57 \times 10^{-6}$ | 752.89 | 51.0% | 2,261 | **1,181.2×** |
| **$750B** (99.99%) | $1.20 \times 10^{-4}$ | $9.26 \times 10^{-5} \pm 1.83 \times 10^{-6}$ | 823.67 | 50.7% | 2,037 | **2,763.2×** |

---

## Empirical US Banking Findings (2026 Q3 FDIC + 1991–2026 Q3 Fed CHGDEL)

<p align="center">
  <img src="docs/us_banks_euler_rc.png" alt="US Top-100 FDIC-insured banks Euler ES risk attribution" width="100%" />
</p>

All empirical datasets are fetched directly from primary public US federal endpoints and cryptographically pinned in `data/manifest.json` (17 primary + derived files, verified read-only via `data/fetch_data.py --verify`):
- **Federal Reserve Board CHGDEL** (`chgallsa.htm` & `delallsa.htm`, 1985:1–2026:3; 143 common quarters 1991:1–2026:3 across all 5 segments; cross-verified to `abs_diff = 0.0` against 9 FRED series).
- **FDIC BankFind Financials API** (`REPDTE:20260930 AND ACTIVE:1 AND INSFDIC:1`): **4,214** active FDIC-insured US commercial banks holding **$26.77T** total assets and **$11.36T** in 5 mapped loan segments; Top-100 banks hold **$8.33T** (73.35%) and **$1.765T** Tier 1 capital across **436** positive bank × segment buckets.

### Segment Calibration & Exact 99.9% Euler ES Attribution

| Segment | Mapped EAD ($B) | EAD Share | TTC PD | LGD (Prior) | Empirical $\hat{\rho}_s$ | Basel CRE31 $\rho$ | Vasicek VaR 99.9% ($B) | MC Euler ES 99.9% ($B) | ES Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C&I** (`CI`) | 2,179.75 | 26.15% | 1.49% | 45% | 0.0796 | 0.1771 | 85.75 | 106.03 | 16.11% |
| **CRE** (`CRE`) | 1,748.39 | 20.98% | 1.31% | 35% | **0.2478** | 0.1823 | 131.60 | 70.37 | 10.69% |
| **Residential RE** (`RES`) | 2,433.21 | 29.20% | 1.41% | 25% | **0.2449** | 0.1500 | 135.23 | 92.52 | 14.05% |
| **Credit Cards** (`CC`) | 1,157.38 | 13.89% | 5.92% | 75% | 0.0275 | 0.0400 | 124.76 | 366.98 | 55.74% |
| **Other Consumer & Ag** (`OTH`) | 815.50 | 9.78% | 2.23% | 50% | 0.0313 | 0.0895 | 28.07 | 22.43 | 3.41% |
| **Top-100 Total** | **8,334.24** | **100.0%** | — | — | — | — | **505.40** | **658.33** | **100.0%** |

### Regime Comparison (Top-100 US Insured Banks, $8.33T Mapped Loans, $1.765T Tier 1 Capital)

| Regime | Vasicek EL ($B) | Vasicek VaR 99.9% ($B) | MC VaR 99.9% ($B) | MC ES 99.9% ($B) | ES 99.9% / Tier 1 |
|---|---:|---:|---:|---:|---:|
| **Empirical TTC Multi-Factor (1991–2026 Q3)** | 91.70 | 505.40 | 584.05 | 658.33 | 37.29% |
| **Point-in-Time 2026 Q3 Cycle State** | 67.53 | 280.83 | 476.63 | 537.29 | 30.43% |
| **Basel III CRE31 Regulatory Correlations** | 91.70 | 544.86 | 624.44 | 707.50 | 40.08% |

Two structural insights emerge immediately from the primary data:
1. **Empirical Real-Estate Tail Cyclicality Exceeds Basel CRE31:** Over 1991–2026 Q3 (incorporating the 2008–2010 GFC), empirical Vasicek asset correlations for CRE (`0.2478` vs Basel `0.1823`) and Residential RE (`0.2449` vs Basel `0.1500`) exceed Basel III regulatory correlations, whereas empirical C&I (`0.0796` vs `0.1771`) is substantially lower.
2. **Binary Bank-Bucket Concentration vs Granular ASRF:** In the 436-bucket bank-level representation, single large credit-card portfolios (e.g., JPMorgan Chase `$134.3B` RC, Capital One `$135.3B` RC) act as indivisible binary obligors — generating a `$78.65B` granularity jump above the infinite-granularity Vasicek ASRF benchmark (`$505.40B` → `$584.05B`) and shifting Credit Cards from 24.7% of Vasicek VaR to 55.7% of finite-`N` MC ES 99.9%. See **Scope & Limitations** below for an explicit quantitative discussion of this modeling boundary.

---

## Hardening, Security & Verification Gates

`./scripts/verify.sh` enforces all 6 hardened gates locally with zero cloud CI spend:
1. **Fail-Closed Exact-Set Manifest Verification:** `data/fetch_data.py --verify` is strictly read-only, mutually exclusive with `--download`/`--refresh`, and rejects missing files, subsets, extras, duplicate entries, path traversal, and SHA-256/byte mismatches.
2. **Mach-O & Disassembly Audit:** Confirms `dist/creditloss_silicon <= 65,536 B`, `nm -u` empty (`rc=0`), valid `codesign -vvv`, zero `x18` platform register misuse, zero `udf`/`.long`, zero `[xzr]`/`[wzr]` memory bases, valid `sp` opcodes, and ≥ 500 NEON `.2d` opcodes.
3. **Zero-Warning Matched C Baselines:** Compiles both `creditloss_c` and `creditloss_c_simd` with `-O3 -mcpu=native -Wall -Wextra -Werror`.
4. **Exhaustive Pytest Suite (`tests/test_creditloss.py`):**
   - **50-digit `mpmath` probe audit (`CLMP`):** Explicitly tests `vec_log(5e-324)` (subnormal scaling via branchless `2^54`) and split-$k$ `vec_exp` across `[-745.13, +709.7827]`, plus `cos`, `sin`, `phi`, `phi_inv`.
   - **Exact exit codes (`0..7`) across all 3 binaries:** Tests TOCTOU-free `O_WRONLY | O_CREAT` + `fstat64` aliasing guard (`rc == 3`, input SHA-256 unchanged on both direct path and hardlink), private input copy via `read()` into `MAP_PRIVATE | MAP_ANON`, and post-compute output finiteness guard (`ead = [1e308, 1e308]` overflow → exact `rc == 6`, no stray output file).
   - **4-Way Exact Parity & SciPy Reconciliation:** Verifies `creditloss_silicon == creditloss_c_simd == creditloss_c == creditloss_py` on odd-`N` and real FDIC portfolios, exact Vasicek ES against `scipy.stats.multivariate_normal`, exact Euler identities, and IS unbiasedness + VRF.
5. **3-Binary SHA-256 Pinning:** Cross-checks SHA-256 hashes of `dist/creditloss_silicon`, `baselines/c/creditloss_c`, and `baselines/c/creditloss_c_simd` against `results/benchmark_results.json`.
6. **Public Hygiene Audit:** Zero `.github/workflows`, zero private paths, zero personal emails.

### Quick Start

```bash
# 1. Verify immutable primary data manifest (read-only)
.venv/bin/python data/fetch_data.py --verify

# 2. Run the full 6-gate hardened verification suite
./scripts/verify.sh

# 3. Re-run benchmarks and regenerate charts (optional)
.venv/bin/python benchmarks/run_benchmarks.py
.venv/bin/python scripts/generate_charts.py
```

---

## Scope, Limitations & Where We Lose

- **Bank-Segment Granularity vs Borrower-Level Retail Books:** FDIC Call Reports disclose institution-by-segment loan totals (`LNCI`, `LNCRCD`, `LNRERES`, etc.), not individual borrower loans. Modeling each bank × segment bucket (`N = 436`) as a single binary-default obligor cleanly demonstrates finite-`N` granularity risk and Glasserman-Li IS on concentrated exposures, but overstates idiosyncratic jump risk for diversified retail books (especially Credit Cards) compared to borrower-level portfolios. For retail books, the included Vasicek ASRF benchmark (`$124.76B` CC VaR 99.9%) is the more realistic infinite-granularity reference; borrower-level disaggregation can be fed directly into `creditloss_silicon` up to `N = 100,000` obligors.
- **Static 1-Year Gaussian Copula & Fixed TTC LGD Priors:** The engine models single-horizon default-only loss under a Gaussian copula with BCBS CRE32 through-the-cycle LGD priors (45% C&I, 35% CRE, 25% Residential RE, 75% Credit Card, 50% Other). It does not model stochastic LGD, credit-spread migration (CreditMetrics), multi-year dynamic balance-sheet paths, or Student-$t$ tail dependence (which exhibits positive upper-tail dependence absent in Gaussian copulas).
- **Single-Core Execution & Where C/GPU Wins:** `creditloss_silicon` is intentionally a single-threaded, zero-dependency, 33 KB ARM64+NEON binary. Multi-threaded C/Rust (`pthread`/GCD across 10–16 cores) or Metal/GPU compute shaders will outperform a single-core kernel on multi-million-scenario sweeps (though counter-based per-scenario SplitMix64 seeding makes multi-core sharding trivial at the orchestration layer). Furthermore, for very small runs ($N \le 20, M \le 1{,}000$), process-launch and syscall overhead (~1 ms) outweighs raw kernel speed.
- **Apple Silicon Only:** `dist/creditloss_silicon` targets Darwin `arm64` Mach-O with raw macOS `svc #0x80` syscalls and is non-portable to x86_64 or Linux without a separate ELF/ABI backend.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen (`deluair@users.noreply.github.com`).
