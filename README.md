<p align="center">
  <img src="docs/banner.jpg" alt="creditloss-silicon banner" width="100%" />
</p>

# creditloss-silicon

**Multi-Factor Gaussian Copula Portfolio Credit Loss Monte Carlo, Glasserman-Li (2005) Exponential-Tilting Importance Sampling, Exact Acerbi-Tasche Euler Risk Contributions & Vasicek ASRF Limit in Raw Apple Silicon ARM64+NEON**

`creditloss-silicon` emits a standalone, deterministically inline-codesigned **33,216-byte** Apple Silicon ARM64+NEON Mach-O executable (`dist/creditloss_silicon`) with **zero libc/libm imports** (`nm -u` empty), raw Darwin `svc #0x80` syscalls, and **994 hand-scheduled NEON SIMD instructions** (`684` `.2d` FP64/I64 + `310` `.16b`). Calibrated strictly to primary public US banking data (**Federal Reserve Board CHGDEL 1985–2026 Q3**, **FRED**, and **FDIC BankFind 2026 Q3 Call Reports** across all **4,214** active FDIC-insured US institutions), it computes exact analytic Vasicek ASRF benchmarks, 100k–200k scenario multi-factor Gaussian copula Monte Carlo with exact Acerbi-Tasche (2002) boundary-prorated Euler Expected Shortfall attribution, and Glasserman-Li two-step Importance Sampling delivering up to **3,302.6× equal-sample variance reduction** (**396.2× wall-time-adjusted**) at the 99.99% credit loss tail — while beating a 100% matched `-O3 -mcpu=native` NEON-C baseline by **1.10×** end-to-end (**1.14×** on Monte Carlo at **461.91M obligor-scenarios/sec**), non-vectorized Scalar C (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) by **2.45×** (**3.41×** on MC), and Python/NumPy/SciPy by **14.46×** (**5.43×** on vectorized NumPy MC).

---

## Executive Highlights

| Metric | Value | Source Receipt |
|---|---|---|
| Standalone ARM64+NEON Mach-O size | **33,216 bytes** (limit: 65,536 B, byte-identical inline SHA-256 `LC_CODE_SIGNATURE`) | `dist/creditloss_silicon` |
| External library imports (`nm -u`) | **0** (pure `svc #0x80` Mach-O, `codesign -vvv` valid across M1–M5 hosts) | `scripts/verify.sh` |
| Instruction mix (`otool -tvj`) | **3,632 insns** (`684` NEON `.2d` + `310` NEON `.16b`, `0` `x18`/`udf`/`xzr` issues) | `results/benchmark_results.json` |
| Full 3-Stage Latency (435 exposures, 5 factors, 100k MC + 10k IS) | **172.731 ms** (vs 189.942 ms matched NEON-C, 423.907 ms Scalar C no-vec, 2,498.439 ms Python) | `results/benchmark_results.json` |
| Single-Core Speedups (`creditloss_silicon`) | **14.46×** vs Python · **2.45×** vs Scalar C (no-vec) · **1.10×** vs matched NEON-C | `results/benchmark_results.json` |
| Stage-2 MC Throughput (200k scenarios × 435 buckets = 87.0M pairs) | **461.91 M obligor-scenarios/sec** (**1.14×** vs matched NEON-C, **3.41×** vs Scalar C no-vec, **5.43×** vs NumPy) | `results/benchmark_results.json` |
| Glasserman-Li Two-Step IS Variance Reduction (99.99% tail, $750B) | **3,302.6× equal-sample VRF** (**396.2× wall-time-adjusted**, `p_IS = 8.08e-5 ± 1.56e-6`, 50.6% hit rate, ESS = 2,106) | `results/empirical_results.json` |
| Primary US Banking Universe (2026 Q3 FDIC `ACTIVE:1 AND INSFDIC:1`) | **4,214 insured institutions** ($26.77T assets, $11.05T 5-segment loans; Top-100 = **$8.11T**, 73.36%, 435 buckets) | `data/segment_calibration.json` |
| 80-Digit `mpmath` Transcendental ULP Audit (`CLMP` Probe) | `vec_log` ≤ 2 ULP (incl. `5e-324`) · `vec_exp` ≤ 2 ULP (`[-745.13, +709.7827]`) · `sin`/`cos` ≤ 2 ULP (`\|x\| ≤ 2^19`) · `vec_phi_inv` ≤ 2 ULP (incl. `0.50002`) | `tests/test_creditloss.py` |

---

## Benchmarks & Microarchitectural Engineering

<p align="center">
  <img src="docs/benchmark_speedup.png" alt="Hardware-timed benchmark speedups and throughput" width="100%" />
</p>

### Suite A: Full 3-Stage Pipeline (N = 435 Real US Bank Buckets, K = 5 Factors, 100k MC + 10k IS)

All three native executables use the exact same binary ABI (`CLM1`/`CLMO`), counter-based SplitMix64 → Xoshiro256\*\* PRNG (with disjoint MC/IS stage tags), Box-Muller pairing, pre-touched out-of-timer scratch/output allocations, and ARM64 `CNTVCT_EL0`/`CNTFRQ_EL0` hardware cycle timers (`(dt/freq)*1e9 + ((dt%freq)*1e9)/freq`). Timings are **5-run medians** for all three native binaries and **3-run medians** for Python on Apple M5 Max (`macOS 27.3.1`, `arm64`). The matched NEON-C baseline (`creditloss_c_simd`, `-O3 -mcpu=native -Wall -Wextra -Werror`) implements the exact same paired-pipe `neon_exp_2x`, fused 2×-interleaved `neon_bm_pair_2x` (normal-only log + 2-term Cody-Waite), 4-obligor NEON Newton-Raphson, and 2-scenario-parallel NEON Xoshiro256\*\* Bernoulli sampling with zero artificial handicap. Scalar C is compiled explicitly with `-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror`. Note that Python Stage 2 is vectorized NumPy, whereas Python Stage 3 contains an interpreted per-scenario Bernoulli draw loop (explaining the 25.15× Stage-3 ratio), and the optimal macro shift $\mu^*$ is precomputed in Python via L-BFGS-B (`0.98 ms` for Suite A) outside all engine timers.

| Engine | Stage 1: Vasicek ASRF (ms) | Stage 2: 100k MC + Euler RC (ms) | Stage 3: 10k Glasserman-Li IS (ms) | Total (ms) | Total Speedup vs Engine |
|---|---:|---:|---:|---:|---:|
| **Python / NumPy / SciPy** (3-run median; Stage 3 loop interpreted) | 0.464 | 520.915 | 1,976.965 | 2,498.439 | **14.46×** |
| **Scalar C (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`)** | 0.336 | 320.417 | 103.145 | 423.907 | **2.45×** |
| **Matched NEON-C (`-O3 -mcpu=native`, `<arm_neon.h>`)** | 0.258 | 107.111 | 82.565 | 189.942 | **1.10×** |
| **`creditloss_silicon` (Raw ARM64+NEON)** | **0.243** | **93.859** | **78.622** | **172.731** | **1.00×** |

### Suite B: Stage-2 Monte Carlo Throughput (200,000 Scenarios × 435 Exposures = 87.0M Obligor-Scenarios)

| Engine | Median MC Time (ms) | Throughput (M Obligor-Scenarios / s) | Speedup (`creditloss_silicon` vs) |
|---|---:|---:|---:|
| Python / NumPy / SciPy (3-run median) | 1,022.347 | 85.10 | **5.43×** |
| Scalar C (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`) | 643.210 | 135.26 | **3.41×** |
| Matched NEON-C (`-O3 -mcpu=native`) | 214.216 | 406.13 | **1.14×** |
| **`creditloss_silicon` (Raw ARM64+NEON)** | **188.349** | **461.91** | **1.00×** |

### Why Raw ARM64+NEON Still Beats 100%-Matched `-O3 -mcpu=native` NEON-C

1. **Zero-Spill 8-Scenario Tiling (`v28..v31`) Across 2×4-Scenario Halves:** Stage 2 holds all 4 `.2d` portfolio loss accumulators (`8` scenarios) permanently in `v28..v31` across all $N$ obligors with zero register spills, processing two 4-scenario halves per obligor pair and amortizing `c_i`, `d_i / b_i`, and `a_{i,k} / b_i` loads across 4 parallel scenarios per half.
2. **Hand-Scheduled 2×-Interleaved Fused Xoshiro256\*\* + Estrin Box-Muller (`bm_pair_2x`):** Because `5 = 1 + 4` and `9 = 1 + 8`, full Xoshiro256\*\* runs in pure NEON `.2d` shifts/adds/XORs with zero 64-bit multiplies. `bm_pair_2x` interleaves two `.2d` pipes (4 scenarios = 8 normals per call), hiding `fdiv.2d` latency behind `scvtf` + `ang` Cody-Waite reduction and hiding `fsqrt.2d` latency behind dual Estrin `sin`/`cos` trees without Clang's stack-spill register allocator pressure.
3. **2×-Interleaved `vec_exp_2x` inside Cody `erfc` & 4-Obligor Stage-3 Newton-Raphson:** Inside `vec_erfc_pos` (`erfc_eval_r2`/`erfc_eval_r3`), both `exp(-ysq^2)` and `exp(-del_x)` execute simultaneously in one `vec_exp_2x` call. Stage 3 runs 4-obligor-interleaved Newton-Raphson (`vec_exp_2x` + dual overlapped `fdiv.2d`) plus 2-scenario-parallel NEON Xoshiro256\*\* Bernoulli sampling.
4. **Tail-Only Pass-2 Euler Replay (~98% Pair-Skip Rate):** Counter-based SplitMix64 seeding per scenario lets Stage 2 Pass 2 replay 2-scenario pairs only when $\max(L_m, L_{m+1}) \ge \text{VaR}_{99\%}$, skipping ~98% of scenario pairs while computing exact boundary-prorated Acerbi-Tasche Euler ES risk contributions ($\sum_i \text{RC}_i^{\text{ES}} \equiv \text{ES}$ to `< 1e-12` relative error) with $O(M)$ memory.

---

## Mathematical Model, Acerbi-Tasche ES & Vasicek Reconciliation

<p align="center">
  <img src="docs/loss_distribution_is.png" alt="Vasicek ASRF convergence and Glasserman-Li IS variance reduction" width="100%" />
</p>

### 1. Multi-Factor Gaussian Copula, Quantile Convention & Exact Acerbi-Tasche (2002) ES

For $N$ exposures with loss-given-default amounts $c_i = \text{EAD}_i \cdot \text{LGD}_i$, unconditional default probabilities $p_i$, thresholds $d_i = \Phi^{-1}(p_i)$, factor loading vectors $a_i \in \mathbb{R}^K$ with $\rho_i = \|a_i\|_2^2 \in (0, 1)$, and idiosyncratic weights $b_i = \sqrt{1 - \rho_i}$:

$$X_i = a_i^\top Z + b_i \varepsilon_i, \qquad L = \sum_{i=1}^N c_i \mathbf{1}\{X_i \le d_i\}, \qquad Z \sim \mathcal{N}(0, I_K), \quad \varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$

Empirical VaR uses the upper order-statistic index $k_\alpha = \min(\lfloor \alpha M \rfloor, M - 1)$ on sorted losses. Under discrete atoms where multiple scenarios tie at $L_m = \text{VaR}_\alpha$, all four engines compute the **exact Acerbi-Tasche (2002) Expected Shortfall** and **boundary-prorated Euler Risk Contributions** (for both equal-weight crude MC and weighted IS):

$$\text{ES}_\alpha = \frac{\sum_{L_m > \text{VaR}_\alpha} w_m L_m + \text{VaR}_\alpha \cdot \bigl((1-\alpha) - W_{>}\bigr)}{1 - \alpha}, \qquad \theta_{\text{tie}} = \frac{(1-\alpha) - W_{>}}{W_{=}}, \qquad \text{RC}_i^{\text{ES}} = \frac{\sum_{L_m > \text{VaR}_\alpha} w_m c_i D_{i,m} + \theta_{\text{tie}} \sum_{L_m = \text{VaR}_\alpha} w_m c_i D_{i,m}}{1 - \alpha},$$

guaranteeing $\sum_{i=1}^N \text{RC}_i^{\text{ES}} \equiv \text{ES}_\alpha$ identically even under heavy discrete VaR ties (e.g., Suite C $N=50$ below).

In the infinite-granularity single-factor limit ($K=1$, $N \to \infty$), Stage 1 evaluates the exact Vasicek (2002) ASRF quantiles and Expected Shortfall via 32-point Gauss-Legendre quadrature on $[z_\alpha, z_\alpha + 8.5]$ (verified against `scipy.stats.multivariate_normal` bivariate normal CDF to `< 1e-7` relative error) and exact ASRF Unexpected Loss via 64-point composite Gauss-Legendre quadrature on $[-8.5, 8.5]$:

$$\text{VaR}_\alpha^{\text{Vas}} = \sum_{i=1}^N c_i \Phi\!\left(\frac{d_i + \sqrt{\rho_i} z_\alpha}{\sqrt{1-\rho_i}}\right), \qquad \text{ES}_\alpha^{\text{Vas}} = \sum_{i=1}^N \frac{c_i}{1-\alpha} \int_{z_\alpha}^{\infty} \Phi\!\left(\frac{d_i + \sqrt{\rho_i} z}{\sqrt{1-\rho_i}}\right)\phi(z)\,dz.$$

**Suite C Convergence ($1T homogeneous portfolio, PD = 1.5%, LGD = 45%, ρ = 0.18; uniform 100,000 MC scenarios per row, 5-seed empirical MC ±SE):**

| Obligors $N$ | Vasicek VaR 99.9% ($B) | MC VaR 99.9% ± SE ($B) | Granularity Add-On | Vasicek ES 99.9% ($B) | MC ES 99.9% ± SE ($B) |
|---:|---:|---:|---:|---:|---:|
| 50 | 77.13 | 90.00 ± 4.93 | **+16.682%** | 93.63 | 112.32 ± 3.76 |
| 100 | 77.13 | 85.50 ± 0.00 | **+10.848%** | 93.63 | 104.72 ± 2.89 |
| 250 | 77.13 | 81.00 ± 1.61 | **+5.014%** | 93.63 | 100.37 ± 2.75 |
| 500 | 77.13 | 80.10 ± 1.61 | **+3.847%** | 93.63 | 97.54 ± 2.33 |
| 1,000 | 77.13 | 76.95 ± 1.54 | **-0.237%** | 93.63 | 93.91 ± 4.67 |
| 2,500 | 77.13 | 76.68 ± 0.41 | **-0.587%** | 93.63 | 89.81 ± 2.00 |
| 5,000 | 77.13 | 76.77 ± 1.26 | **-0.470%** | 93.63 | 91.16 ± 2.85 |

*(At $N=100$, all 5 independent 100k-scenario seeds landed on the same discrete default-count atom `$85.50B`, giving 0.00 empirical VaR SE across the 5 seeds; the continuous ES estimate reflects the underlying tail sampling variance `±$2.89B`.)*

### 2. Glasserman-Li (2005) Two-Step Importance Sampling (Equal-Sample & Wall-Time-Adjusted VRF)

To estimate rare-event tail probabilities $P(L > x)$ and conditional tail expectations $\mathbb{E}[L \mid L > x]$ without crude-MC collapse:
1. **Macro Factor Shift ($\mu^*$):** Draw $Z \sim \mathcal{N}(\mu^*, I_K)$ where $\mu^*$ solves the exact Glasserman-Li (2005) Eq. (17) joint saddlepoint $\max_z \{\inf_{\theta \ge 0} [\psi_z(\theta) - \theta x] - \frac{1}{2}\|z\|_2^2\}$ via Envelope-Theorem L-BFGS-B in Python (`1.06–1.30 ms` per threshold, precomputed outside the binary timers).
2. **Conditional Exponential Twisting:** Given $Z$, if $\sum_i c_i p_i(Z) < x$, solve $\psi'_Z(\theta^*) = x$ in-kernel via 4-obligor-interleaved NEON Newton-Raphson, sample $D_i \sim \text{Bernoulli}(p_i(\theta^*, Z))$, and weight by the exact Radon-Nikodym likelihood ratio $W = \exp(-\mu^{*\top} Z + \frac{1}{2}\|\mu^*\|_2^2 - \theta^* L + \psi_Z(\theta^*))$.

**Glasserman-Li Tail Ladder on Corrected Top-100 US FDIC-Insured Institutions (10k IS vs 100k Crude MC):**
Because each IS scenario costs `~7.4–7.6 µs` vs `~0.89 µs` per crude MC scenario (`~8.4×` per-scenario cost ratio), the table reports **both** equal-sample VRF ($\frac{\hat{p}(1-\hat{p})/M_{\text{IS}}}{\widehat{\text{SE}}_{\text{IS}}^2}$) and **wall-time-adjusted VRF** ($\text{VRF} / \text{cost\_ratio}$):

| Tail Threshold $x$ | Crude MC 100k $\hat{p}_{\text{MC}}$ | Glasserman-Li 10k $\hat{p}_{\text{IS}} \pm \text{SE}$ | IS Tail ES ($B) | IS Hit Rate | ESS (of 10k) | Equal-Sample VRF | Wall-Time-Adjusted VRF |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **$450B** | $5.77 \times 10^{-3}$ | $5.69 \times 10^{-3} \pm 9.57 \times 10^{-5}$ | 521.76 | 49.1% | 2,612 | **61.8×** | **7.2×** |
| **$520B** | $2.25 \times 10^{-3}$ | $2.21 \times 10^{-3} \pm 3.81 \times 10^{-5}$ | 589.43 | 49.9% | 2,514 | **151.8×** | **17.8×** |
| **$580B** (~99.9%) | $8.70 \times 10^{-4}$ | $9.08 \times 10^{-4} \pm 1.66 \times 10^{-5}$ | 650.40 | 49.7% | 2,303 | **329.3×** | **39.1×** |
| **$620B** | $5.70 \times 10^{-4}$ | $5.16 \times 10^{-4} \pm 9.62 \times 10^{-6}$ | 690.19 | 50.2% | 2,233 | **557.0×** | **66.2×** |
| **$680B** | $2.80 \times 10^{-4}$ | $2.18 \times 10^{-4} \pm 4.13 \times 10^{-6}$ | 750.86 | 50.4% | 2,178 | **1,277.4×** | **152.7×** |
| **$750B** (~99.99%) | $1.30 \times 10^{-4}$ | $8.08 \times 10^{-5} \pm 1.56 \times 10^{-6}$ | 821.00 | 50.6% | 2,106 | **3,302.6×** | **396.2×** |

---

## Empirical US Banking Findings (2026 Q3 FDIC + 1985–2026 Q3 Fed CHGDEL)

<p align="center">
  <img src="docs/us_banks_euler_rc.png" alt="US Top-100 FDIC-insured institutions Euler ES risk attribution" width="100%" />
</p>

All empirical datasets are fetched directly from primary public US federal endpoints and cryptographically pinned in `data/manifest.json` (17 primary + derived files, verified read-only via `data/fetch_data.py --verify`):
- **Federal Reserve Board CHGDEL** (`chgallsa.htm` & `delallsa.htm`, full release **1985:1–2026:3** = 167 quarters; **143 common quarters 1991:1–2026:3** across all 5 segments; latest quarter `2026 Q3` cross-verified to `abs_diff = 0.0` against all **10** FRED series including `CORCACBS`).
- **FDIC BankFind Financials API** (`REPDTE:20260930 AND ACTIVE:1 AND INSFDIC:1`, canonically sorted by `(-ASSET, CERT)` and re-serialized from paginated API responses): **4,214** active FDIC-insured US institutions (comprising commercial banks `N`/`SM`/`NM`/`SI` plus `199` savings banks `SB`, `43` savings associations `SL`, and `9` other insured `OI`) holding **$26.77T** total assets and **$11.05T** (`$11,049.40B`) in 5 non-overlapping mapped loan segments. Residential exposure uses `LNRERES` directly (without double-counting `LNRELOC` HELOCs, verified via the Call Report accounting identity `LNRE == LNRERES + LNRENRES + LNRECONS + LNREMULT + LNREAG` holding within $5K for `3,225 / 3,242` HELOC-reporting institutions). The Top-100 institutions (including `6 SB` and `1 OI`) hold **$8.11T** (`$8,105.91B`, `73.36%`) and **$1.765T** Tier 1 capital across **435** positive institution × segment buckets.

### Calibration Methodology & Caveats

- **Empirical PD Proxies:** Segment PDs are empirical proxies computed as annualized net charge-off rates divided by assumed constant through-the-cycle LGDs, floored at **5 bps (`0.05%`)** for probit stability. In the 2026 Q3 point-in-time regime, Residential RE observed net charge-offs are `0.00%`, so its `0.05%` 2026 Q3 PD reflects the 5 bp floor rather than a positive realized charge-off rate.
- **Asset Correlation Estimator (`ddof=1`):** Empirical $\hat{\rho}_s = s_Y^2 / (1 + s_Y^2)$ uses the unbiased sample variance (`ddof=1`, not exact Gaussian MLE) of probit-transformed quarterly PD proxies. Because quarterly net charge-offs are serially correlated and divided by constant LGD, both cyclical LGD variation and autocorrelation are absorbed into $\hat{\rho}_s$.
- **LGD Priors:** The 45% C&I prior aligns with BCBS CRE32 Foundation-IRB senior unsecured corporate LGD; CRE (35%), Residential RE (25%), Credit Cards (75%), and Other Consumer & Ag (50%) are stylized supervisory/industry through-the-cycle assumptions (CRE32 does not prescribe Foundation-IRB retail LGDs). Basel CRE31 regulatory correlations $R(\text{PD})$ are shown as comparative benchmarks assuming regulatory eligibility.

### Segment Calibration & 100k-MC Euler ES Attribution (`±SE` across 5 independent 100k seeds)

| Segment | Mapped EAD ($B) | EAD Share | TTC PD Proxy | 2026 Q3 PD Proxy | LGD Prior | Empirical $\hat{\rho}_s$ | Basel CRE31 $\rho$ | Vasicek VaR 99.9% ($B) | MC Euler ES 99.9% ± SE ($B) | ES Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C&I** (`CI`) | 2,182.51 | 26.92% | 1.49% | 1.22% | 45% | 0.0796 | 0.1771 | 85.85 | 112.96 ± 7.32 | 17.38% |
| **CRE** (`CRE`) | 1,748.61 | 21.57% | 1.31% | 0.34% | 35% | **0.2478** | 0.1823 | 131.61 | 64.87 ± 10.52 | 9.98% |
| **Residential RE** (`RES`) | 2,201.35 | 27.16% | 1.41% | 0.05% *(5 bp floor)* | 25% | **0.2449** | 0.1500 | 122.34 | 74.41 ± 4.13 | 11.45% |
| **Credit Cards** (`CC`) | 1,157.35 | 14.28% | 5.92% | 4.85% | 75% | 0.0275 | 0.0400 | 124.76 | 376.19 ± 16.26 | 57.89% |
| **Other Consumer & Ag** (`OTH`) | 816.10 | 10.07% | 2.23% | 2.70% | 50% | 0.0313 | 0.0895 | 28.09 | 21.42 ± 3.18 | 3.30% |
| **Top-100 Total** | **8,105.91** | **100.0%** | — | — | — | — | — | **492.66** | **649.84 ± 6.14** | **100.0%** |

### Regime Comparison (Top-100 US Insured Institutions, $8.11T Mapped Loans, $1.765T Tier 1 Capital)

| Regime | Vasicek EL ($B) | Vasicek VaR 99.9% ($B) | MC VaR 99.9% ($B) | MC ES 99.9% ($B) | ES 99.9% / Tier 1 |
|---|---:|---:|---:|---:|---:|
| **Empirical TTC Multi-Factor (1991–2026 Q3)** | 90.91 | 492.66 | 568.81 *(± 5.33)* | 649.84 *(± 6.14)* | 36.82% |
| **Point-in-Time 2026 Q3 Cycle State** | 67.52 | 279.72 | 478.52 | 533.86 | 30.25% |
| **Basel III CRE31 Regulatory Correlations** | 90.91 | 537.01 | 616.66 | 702.96 | 39.83% |

### Structural Decomposition: Finite Granularity vs Multi-Factor Diversification & Whole-Bank vs Card RC

1. **Empirical Real-Estate Probit Variance vs Basel CRE31:** Over 1991–2026 Q3 (spanning the 2008–2010 GFC), empirical probit-moment correlations on net charge-offs for CRE (`0.2478` vs Basel `0.1823`) and Residential RE (`0.2449` vs Basel `0.1500`) exceed Basel III CRE31 comparators, whereas empirical C&I (`0.0796` vs `0.1771`) is lower — subject to the constant-LGD and autocorrelation caveats above.
2. **Clean Granularity vs Multi-Factor Decomposition (`N = 435`):** Comparing the 5-factor MC VaR (`$568.81B ± $5.33B`) directly to 1-factor infinite-granularity ASRF (`$492.66B`) yields a net difference of `+$76.16B`, which decomposes cleanly into two opposing forces:
   - **Pure Finite-`N` Granularity Jump (`1-Factor Finite MC` vs `ASRF`):** `$660.45B − $492.66B` = **`+$167.79B`** (indivisible bank × segment buckets acting as binary defaults).
   - **Multi-Factor Cross-Sector Diversification (`5-Factor MC` vs `1-Factor MC`):** `$568.81B − $660.45B` = **`−$91.64B`** (imperfect cross-sector correlation across the 5 Fed CHGDEL segments).
3. **Whole-Bank vs Credit-Card Euler Attribution:** In the 435-bucket representation, whole-bank 99.9% Euler ES contributions are led by **Capital One** (`$135.69B ± $6.56B` whole-bank RC on `$414.61B` mapped EAD; of which **`$130.29B ± $6.89B`** comes from its `$251.77B` Credit Card book) and **JPMorgan Chase** (`$134.76B ± $9.04B` whole-bank RC on `$1,047.51B` mapped EAD; of which **`$85.19B ± $10.06B`** comes from its `$218.44B` Credit Card book). See **Scope & Limitations** below regarding binary bank-bucket concentration.

---

## Hardening, Security & Verification Gates

`./scripts/verify.sh` enforces all 6 hardened gates locally with zero cloud CI spend:
1. **Fail-Closed Exact-Set Manifest Verification:** `data/fetch_data.py --verify` is strictly read-only, mutually exclusive with `--download`/`--refresh`/`--rebuild-derived`, and rejects missing files, subsets, extras, duplicate entries, path traversal, and SHA-256/byte mismatches; `fetch_data.py` also enforces the FDIC `LNRE` accounting identity (`3,225 / 3,242` match without `LNRELOC`).
2. **Mach-O & Disassembly Audit:** Confirms `dist/creditloss_silicon <= 65,536 B`, `nm -u` empty (`rc=0`), valid deterministic inline SHA-256 `codesign -vvv`, zero `x18` platform register misuse, zero `udf`/`.long`, zero `[xzr]`/`[wzr]` memory bases, valid `sp` opcodes, and ≥ 500 NEON `.2d` opcodes.
3. **Zero-Warning Matched C Baselines:** Compiles `creditloss_c` (`-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror`) and matched `creditloss_c_simd` (`-O3 -mcpu=native -Wall -Wextra -Werror`).
4. **Exhaustive Pytest Suite (`tests/test_creditloss.py`, 10 tests):**
   - **80-digit `mpmath` probe audit (`CLMP`):** Enforces `vec_log <= 2 ULP` (incl. `5e-324`), `vec_exp <= 2 ULP` (`[-745.13, +709.7827]`), `vec_cos`/`vec_sin <= 2 ULP` (`|x| <= 2^19`, rejecting `cos(1e20)`/`sin(-1e20)` with exact `rc == 6`), and `vec_phi_inv <= 2 ULP` (explicitly probing `p = 0.50002`, `0.5 ± 1e-15`, and mixed-lane pairs).
   - **Exact exit codes (`0..7`) across all 3 binaries:** Tests TOCTOU-free `O_WRONLY | O_CREAT` + `fstat64` aliasing guard (`rc == 3`, input SHA-256 unchanged on direct path & hardlink), private input copy via `read()` into `MAP_PRIVATE | MAP_ANON`, bit-exact zero `is_mu` padding (rejecting `-0.0` with `rc == 4`), checked input `close()`, and BOTH input-aggregation (`1e308`) and true post-compute (`1e200` `vas_ul` overflow -> exact `rc == 6`, zero output file) finiteness guards.
   - **4-Way `< 1e-9` Parity, Acerbi-Tasche VaR-Tie Regression & SciPy Reconciliation:** Verifies `creditloss_silicon == creditloss_c_simd == creditloss_c == creditloss_py` (`rel_tol = 1e-9`) on odd-`N`, discrete VaR-tie (Suite C `N=50` exact `$112.32B` ES + `N=4` MC & weighted IS ties), and real **435-bucket FDIC** portfolios; verifies exact Vasicek ES against `scipy.stats.multivariate_normal`, exact Euler identities (`< 1e-12`), and IS statistical consistency (within 3 combined SE; mathematical unbiasedness holds by Radon-Nikodym) + VRF.
5. **Portable Deterministic SHA-256 Pinning:** Strictly verifies byte-for-byte SHA-256 of `dist/creditloss_silicon` across all Apple Silicon hosts (inline `LC_CODE_SIGNATURE`), confirms C baseline builds and visual assets without brittle host-Clang hash failures.
6. **Tracked-File Hygiene Audit:** Audits every `git ls-files` entry (including `data/raw/`) for zero `.github/workflows`, zero private paths, zero personal emails, and zero private machine/user identifiers.

### Quick Start

```bash
# 1. Verify immutable primary data manifest (read-only)
python3 data/fetch_data.py --verify

# 2. Run the full 6-gate hardened verification suite
./scripts/verify.sh

# 3. Re-run benchmarks and regenerate charts (optional)
python3 benchmarks/run_benchmarks.py
python3 scripts/generate_charts.py
```

---

## Scope, Limitations & Where We Lose

- **Bank-Segment Granularity vs Borrower-Level Retail Books:** FDIC Call Reports disclose institution-by-segment loan totals (`LNCI`, `LNCRCD`, `LNRERES`, etc.), not individual borrower loans. Modeling each institution × segment bucket (`N = 435`) as a single binary-default obligor cleanly demonstrates finite-`N` granularity risk (`+$167.79B` in 1-factor MC vs ASRF) and Glasserman-Li IS on concentrated exposures, but overstates idiosyncratic jump risk for diversified retail books (especially Credit Cards) compared to borrower-level portfolios. For retail books, the included Vasicek ASRF benchmark (`$124.76B` CC VaR 99.9%) is the more realistic infinite-granularity reference; borrower-level disaggregation can be fed directly into `creditloss_silicon` up to `N = 100,000` obligors.
- **Static 1-Year Gaussian Copula & Fixed TTC LGD Priors:** The engine models single-horizon default-only loss under a Gaussian copula with empirical net-charge-off PD proxies and fixed TTC LGD assumptions (45% C&I aligned with BCBS CRE32 corporate senior unsecured; 35% CRE, 25% Residential RE, 75% Credit Card, 50% Other stylized assumptions). It does not model stochastic LGD, credit-spread migration (CreditMetrics), multi-year dynamic balance-sheet paths, or Student-$t$ tail dependence (which exhibits positive upper-tail dependence absent in Gaussian copulas).
- **Single-Core Execution & Where C/GPU Wins:** `creditloss_silicon` is intentionally a single-threaded, zero-dependency, 33 KB ARM64+NEON binary. Against a 100% algorithmically matched `-O3 -mcpu=native` NEON-C baseline, raw ARM64+NEON holds a real but modest `1.10×–1.14×` single-core advantage from register-pinned scheduling. Multi-threaded C/Rust (`pthread`/GCD across 10–16 cores) or Metal/GPU compute shaders will outperform any single-core kernel on multi-million-scenario sweeps (though counter-based per-scenario SplitMix64 seeding makes multi-core sharding trivial at the orchestration layer). Furthermore, for very small runs ($N \le 20, M \le 1{,}000$), process-launch and syscall overhead (~1 ms) outweighs raw kernel speed.
- **Apple Silicon Only:** `dist/creditloss_silicon` targets Darwin `arm64` Mach-O with raw macOS `svc #0x80` syscalls and is non-portable to x86_64 or Linux without a separate ELF/ABI backend.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (creditloss-silicon):** **Borderline (`1.10×` vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is usually more pragmatic.** Clean +10% (+14% on Stage-2 MC at 462M/s) over matched NEON-C via fused register-resident SplitMix64 + Box-Muller + Bernoulli draws in 33.2 KiB, while Rust/C is within 10% and multi-threadable. Pure raw ARM64+NEON earns a genuine `+10%` single-core edge and a `33,216 B` zero-import binary, while Rust/C + NEON intrinsics captures ~`91%` of the throughput with compile-time memory safety, `x86_64`/Linux portability, and trivial multi-threading.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Top-100 US Banks 435 Buckets: 100k MC + 10k Glasserman-Li IS`) | **`172.73 ms`** (`1.00×`) | `189.94 ms` (**`1.10×`**) | `423.91 ms` (`2.45×`) | 2,498.44 ms (`14.5×` vs Python NumPy/SciPy) |
| **Binary Footprint & Imports** | **`33,216 B`**, `1,358` NEON/Q ops, **`0` libc/libm imports** | `51,136 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen (`deluair@users.noreply.github.com`).
