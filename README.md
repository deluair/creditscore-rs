# creditscore-rs

**Credit Risk Scorecard: Optimal Monotonic WoE Binning, L2 Logistic PDO Scaling, KS/Gini/PSI & PD Calibration in Pure Base Rust**

`creditscore-rs` is a pure base Rust (`std`-only, zero external crate dependencies) credit risk scorecard development, validation, and Basel IRB probability-of-default (PD) backtesting engine. It implements exact 3D Bellman dynamic-programming optimal monotonic Weight-of-Evidence (WoE) & Information Value (IV) binning, Jacobi-preconditioned L2-regularized Newton-CG logistic regression with Points-to-Double-the-Odds (PDO) scaling, exact $O(N \log N)$ AUROC/Gini/DeLong/KS/Hosmer-Lemeshow $\chi^2$/Brier/PSI/CSI diagnostics, finite-sample Basel binomial and Vasicek correlated default backtesting, and thread-count-invariant parallel bootstrap confidence intervals.

---

## Why Pure Base Rust for Credit Risk Research?

Empirical credit risk modeling pipelines routinely combine four separate stacks: a binning package (`optbinning` or custom R/Mata loops), a generalized linear solver (`scikit-learn`, `statsmodels`, R `glm.fit`, or Stata `logit`), adaptive numerical quadrature (`scipy.integrate.quad`) for correlated default tails, and custom resampling loops for bootstrap intervals. On a 250,000-loan portfolio with 15 characteristics and 200 bootstrap replicates, that orchestration runs in 1.5 s (Python) to 15.7 s (StataNow) while introducing subtle cross-platform drift from BLAS/LAPACK bindings, C-runtime math differences, and inconsistent tie-breaking or missing-value rules.

`creditscore-rs` eliminates those failure modes by design:

- **Zero external dependencies:** `crates/creditscore-core/Cargo.toml` has an empty `[dependencies]` section; `crates/creditscore-cli/Cargo.toml` depends solely on `creditscore-core` (no `clap`, `serde`, `rand`, BLAS, or C libraries).
- **Memory-safe & panic-free library surface:** `#![forbid(unsafe_code)]` is enforced on both crates. All fallible library and CLI paths return `Result<T, CreditscoreError>` with zero `unwrap()`, `expect()`, `panic!()`, or `todo!()` calls.
- **Full IEEE-754 `f64` numerical transparency:** Kahan-Babuška-Neumaier compensated summation, Welford online variance, exact `u128`/`i128` Mann-Whitney concordance, overflow-free sigmoid/softplus/logistic weights, pure-`std` special functions (`erf`/`erfc`, Acklam + Halley $\Phi^{-1}$, Lanczos $\ln\Gamma$, regularized incomplete gamma/beta and inverses, Kolmogorov/Jacobi theta $Q_{\text{KS}}$), and adaptive 32-point Gauss-Legendre quadrature over $[-37, 37]$.
- **Deterministic multi-core parallelism:** `std::thread::scope` parallelizes feature binning, row-chunk Newton-CG evaluations, scoring, and bootstrap replicates. Per-replicate `SplitMix64` $\to$ `Xoshiro256PlusPlus` seeding yields bit-for-bit identical output regardless of thread count.
- **Air-gapped reproducibility & local CI:** No external package registry fetches or hosted CI workflows (`scripts/verify.sh` runs all four gates locally).

### Workspace Layout

```text
creditscore-rs/
├── crates/
│   ├── creditscore-core/   # Pure-std library (0 external dependencies; 12 modules, 53 tests)
│   └── creditscore-cli/    # Zero-dependency CLI binary `creditscore` (6 integration tests)
├── wrappers/
│   ├── python/creditscore_py.py  # Zero-extra-crate Python + NumPy wrapper with doctests
│   ├── r/creditscore.R           # Zero-extra-crate R wrapper (data.table::fwrite + base JSON)
│   └── stata/creditscore.ado     # Zero-dependency Stata .ado command (e()/r() + Mata parser)
├── docs/
│   ├── MATH_SPEC.md        # Complete mathematical specification & complexity proofs
│   ├── DATA_PROVENANCE.md  # US SBA 7(a) aggregate calibration moments & dataset manifest
│   └── AUDIT_REPORT.md     # Adversarial numerical, econometric & fairness audit report
├── benchmarks/             # Cross-engine harnesses (Rust, Python, R 4.6.2, StataNow 19.5 SE)
│   └── results.json        # Live measured fleet timings & cross-engine parity payload
└── scripts/verify.sh       # Local CI gate: workflow check, fmt, clippy -D warnings, release tests
```

---

## Live Measured Benchmarks

All timings and parity figures in this section come directly from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T05:25:23Z`).

**Dataset Specification (`benchmarks/data/scale.csv`):**
- $N = 250{,}000$ loans, $p = 15$ numeric risk features, $B = 39{,}359$ defaults (observed default rate `0.157436` / `15.7436%`), `200` stratified bootstrap replicates (including Hosmer-Lemeshow $\chi^2$).
- **Data provenance** ([`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)): The local fleet file `$REAL_DATA_DIR/sba_status_real.csv` (sourced from `b1/finobservatory/data/parquet/sba_status.parquet`) contains US SBA 7(a) & 504 program-by-status aggregate totals (`1,400,048` resolved 7(a) loans: `1,179,360` PIF, `220,688` CHGOFF, `15.7629%` resolved default rate, `62.3401%` gross charge-off loss rate) rather than loan-level microdata. `benchmarks/data/parity.csv` (seed `42`, $N=10{,}000$) and `benchmarks/data/scale.csv` (seed `1042`, $N=250{,}000$) are generated deterministically by `benchmarks/generate_data.py` calibrated to those exact SBA 7(a) aggregate moments.

### Cross-Fleet End-to-End Performance (`scale.csv`: $N = 250{,}000, p = 15, B = 200$)

| Host / Machine | Engine | Threads | Runs | Warm Compute Median (ms) | Cold E2E (ms) | CSV I/O (ms) | Same-Host Speedup (Compute / Cold E2E) | Max Abs Diff vs Rust `ms5` (13 scale metrics) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ms5` (Apple M5 Max) | **Rust `creditscore` 0.1.0** | 18 | 3 | **99.33** (`97.33–107.57`) | 207.07 | 68.84 | **1.00x / 1.00x** | `0.00e+00` (baseline) |
| `ms5` (Apple M5 Max) | Python 3.12.14 (`numpy`/`scipy`/`sklearn`) | — | 3 | 1,511.46 (`1,505.91–1,535.30`) | 1,556.68 | 21.37 | **15.22x / 7.52x** | `4.62e-14` (`hosmer_lemeshow_chi2`) |
| `m5` (Apple M5) | **Rust `creditscore` 0.1.0** | 10 | 3 | **175.37** (`173.34–175.94`) | 261.87 | 86.77 | **1.00x / 1.00x** | `2.22e-16` (`intercept`) |
| `m5` (Apple M5) | R 4.6.2 (`aarch64-apple-darwin27.0.0`) | — | 3 | 4,097.00 (`4,083.00–4,234.00`) | 4,266.00 | 32.00 | **23.36x / 16.29x** (`41.25x` vs `ms5`) | `2.18e-10` (`log_likelihood`) |
| `m4` (Apple M4) | **Rust `creditscore` 0.1.0** | 10 | 3 | **193.39** (`191.33–196.57`) | 253.80 | 63.17 | **1.00x / 1.00x** | `2.22e-16` (`intercept`) |
| `m4` (Apple M4) | Python 3.12.13 (`numpy`/`scipy`/`sklearn`) | — | 3 | 1,721.27 (`1,718.99–1,724.59`) | 1,747.24 | 25.97 | **8.90x / 6.88x** | `4.62e-14` (`hosmer_lemeshow_chi2`) |
| `mm4` (Mac Mini M4) | **Rust `creditscore` 0.1.0** | 10 | 3 | **247.34** (`231.94–256.50`) | 333.78 | 96.59 | **1.00x / 1.00x** | `2.22e-16` (`intercept`) |
| `mm4` (Mac Mini M4) | StataNow 19.5 SE (Mata + Stata) | — | 2\* | 15,745.50 (`15,718.00` compute) | 16,338.00 | 1,005.00 | **63.66x / 48.95x** (`158.52x` vs `ms5`) | `2.13e-14` (`hosmer_lemeshow_chi2`) |
| `b1` (Linux x86_64) | Rust `creditscore` (`rust_b1`) | — | — | *Not measured (`null`)* | — | — | — | — |

Notes:
- `*` StataNow 19.5 SE ran 2 warm iterations (`15,333.00 ms`, `16,158.00 ms`; `38.8s` total elapsed) to stay safely under the 60s batch timeout (`scale_note` in `benchmarks/results.json`). Its reported `scale_compute_ms_median` is `15,718.00 ms` (`63.55x` vs `rust_mm4`).
- Python peak RSS on `scale.csv`: `433.19 MB` (`ms5`) and `404.72 MB` (`m4`).
- `rust_b1` is `null` in `benchmarks/results.json` and was not measured on Linux x86_64 in this run.

### Per-Stage Compute Breakdown (`scale.csv`, median ms)

| Stage | Rust `ms5` | Python `ms5` | Speedup (`ms5`) | Rust `m5` | R 4.6.2 `m5` | Speedup (`m5`) | Rust `mm4` | StataNow `mm4` | Speedup (`mm4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Optimal DP WoE/IV Binning | 8.49 | 334.02 | **39.36x** | 14.69 | 356.00 | **24.23x** | 29.40 | 2,627.00 | **89.35x** |
| WoE Matrix Transform | 0.78 | 40.39 | **51.49x** | 1.40 | 58.00 | **41.45x** | 2.17 | 115.50 | **53.11x** |
| L2 Newton-CG Logistic Regression | 30.06 | 229.88 | **7.65x** | 47.21 | 2,068.00 | **43.80x** | 66.28 | 4,558.00 | **68.77x** |
| PDO Scorecard Scoring | 2.43 | 38.97 | **16.01x** | 4.08 | 57.00 | **13.97x** | 5.71 | 231.50 | **40.57x** |
| Validation (AUROC/DeLong/KS/HL/Brier) | 4.39 | 71.60 | **16.31x** | 5.38 | 15.00 | **2.79x** | 5.28 | 133.00 | **25.21x** |
| 50/50 Split PSI | 1.78 | 5.45 | **3.07x** | 2.19 | 9.00 | **4.11x** | 2.19 | 34.00 | **15.52x** |
| Basel Binomial + Vasicek Backtest | 0.72 | 94.47 | **131.10x** | 0.87 | 2.00 | **2.29x** | 0.89 | 1.50 | **1.69x** |
| Stratified Bootstrap (`B = 200`, incl. HL $\chi^2$) | 50.36 | 700.13 | **13.90x** | 98.57 | 1,545.00 | **15.67x** | 134.93 | 8,017.50 | **59.42x** |
| **Total Warm Compute Median** | **99.33** | **1,511.46** | **15.22x** | **175.37** | **4,097.00** | **23.36x** | **247.34** | **15,745.50** | **63.66x** |

*Note:* Per-stage medians are taken independently across runs, so their sum may differ slightly from the reported total warm compute median.

### Realized Scale Scorecard Estimates (`rust_ms5`, `scale.csv`, $\lambda = 1.0$)

| Metric | Value |
|---|---:|
| Total IV Sum (15 features) | `4.406350` |
| Intercept $\hat{\beta}_0$ | `-1.724762` |
| Log-Likelihood $\ell(\hat{\boldsymbol{\theta}})$ | `-75,802.1683` |
| McFadden $R^2$ | `0.303599` |
| Newton / Total CG Iterations | `15` / `40` ($\|g\|_\infty = 2.33 \times 10^{-12}$) |
| AUROC (DeLong SE) | `0.863870` (`0.000955`) |
| 95% Stratified Bootstrap AUROC CI | `[0.861891, 0.865607]` |
| Gini (Accuracy Ratio) | `0.727740` |
| Kolmogorov-Smirnov (KS) | `0.564674` |
| Hosmer-Lemeshow $\chi^2_8$ ($p$-value) | `8.997095` (`0.342541`) |
| Brier Score | `0.092959` |
| 50/50 Split PSI | `0.000153` (`Stable`) |

### Parity Dataset Summary (`parity.csv`: $N = 10{,}000, p = 15, B = 200$)

- `rust_parity` (`ms5`, 18T): `70.19 ms` full multi-model parity suite (bins, WoE L2, raw L2, raw MLE, scorecard, validation, portfolio & reference backtest, and 200 bootstrap reps).
- `python_ms5`: `214.00 ms` warm compute median (`219.38 ms` cold E2E, `206.0 MB` peak RSS).
- `python_m4`: `235.08 ms` warm compute median (`244.00 ms` cold E2E, `185.69 MB` peak RSS).
- `r_m5`: `348.00 ms` warm compute median (`381.00 ms` cold E2E).
- `stata_mm4`: `925.00 ms` parity compute (`6,312.00 ms` full harness including native Stata `roctab`, `ksmirnov`, `logit`, and `lfit`).

---

## Mathematical Formulation & Implemented Estimators

Full derivations, edge-case specifications, and stability proofs appear in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 1. Exact 3D Bellman DP Optimal Monotonic WoE & IV Binning

For binary target $y_i \in \{0, 1\}$ with $G = \sum (1 - y_i)$ goods and $B = \sum y_i$ bads, and optional Dirichlet smoothing $\alpha \ge 0$ (default $\alpha = 0$ with feasibility $g_k \ge 1, b_k \ge 1$), bin $k$ has shares:

$$p_k^{(0)}(\alpha) = \frac{g_k + \alpha}{G + K_{\text{tot}} \alpha}, \qquad p_k^{(1)}(\alpha) = \frac{b_k + \alpha}{B + K_{\text{tot}} \alpha}$$

Under the default `WoeConvention::GoodOverBad` ($s = +1$; `BadOverGood` uses $s = -1$):

$$\mathrm{WoE}_k = s \ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right), \qquad \mathrm{IV} = \sum_{k=1}^{K} \left(p_k^{(0)}(\alpha) - p_k^{(1)}(\alpha)\right)\ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right) + \mathbb{I}(|\mathcal{B}_{\text{miss}}| > 0)\,\mathrm{IV}_{\text{miss}}$$

Missing (`NaN`) values are isolated in $\mathcal{B}_{\text{miss}}$ outside the numeric monotonicity constraint (Siddiqi, 2017). Because a naive 2D state $V(k, j)$ violates Bellman's principle of optimality under monotonicity, the state tracks the penultimate cutpoint $i$:

$$V(k, i, j) = v(i, j) + \max_{\substack{k-2 \le h < i \\ V(k-1, h, i) > -\infty \\ \mathcal{M}(w(h, i),\, w(i, j))}} V(k - 1, h, i)$$

Sorted prefix-maximum binary search solves each feature in $O(N \log N + K_{\max} M^2 \log M)$ time over $M \le M_{\max}$ tie-aware atomic pre-bins (default $M_{\max} = 64$; `None` for exact all-unique support). Supported trends: `Auto`, `Increasing`, `Decreasing`, `Peak`, `Valley`, and `Unconstrained`.

### 2. L2-Regularized Newton-CG Logistic Regression

With augmented design matrix $\tilde{X} = [\mathbf{1}_N, X]$, linear predictor $\eta_i = \tilde{\mathbf{x}}_i^\top \boldsymbol{\theta}$, and unpenalized intercept penalty $P = \mathrm{diag}(0, 1, \dots, 1)$:

$$J(\boldsymbol{\theta}) = \sum_{i=1}^{N} \left[\max(\eta_i, 0) + \ln\!\left(1 + e^{-|\eta_i|}\right) - y_i \eta_i\right] + \frac{\lambda}{2}\boldsymbol{\theta}^\top P \boldsymbol{\theta}$$

Curvature weights avoid catastrophic cancellation in $1 - p_i$ via:

$$w_i = p_i(1 - p_i) = \frac{e^{-|\eta_i|}}{\left(1 + e^{-|\eta_i|}\right)^2}$$

The solver uses Jacobi-preconditioned matrix-free Conjugate Gradient with Eisenstat-Walker forcing tolerances, backtracking Armijo line search, exact chain-rule original-coordinate gradient monitoring under internal scaling, inverse-Hessian ($\widehat{\Sigma}_{\text{inv}} = H^{-1}$) and sandwich ($\widehat{\Sigma}_{\text{sand}} = H^{-1} I_{\text{obs}} H^{-1}$) covariances, nested no-intercept null log-likelihood $\ell_0 = -N \ln 2$, and effective degrees of freedom $\mathrm{df}_{\text{eff}} = \mathrm{tr}(H^{-1} I_{\text{obs}})$.

### 3. Points-to-Double-the-Odds (PDO) Scorecard Scaling

Given anchor score $S_0$, anchor Good:Bad odds $O_0$, and $\mathrm{PDO} > 0$:

$$\mathrm{Factor} = \frac{\mathrm{PDO}}{\ln 2}, \qquad \mathrm{Offset} = S_0 - \mathrm{Factor}\cdot\ln(O_0), \qquad S(\mathbf{x}) = \mathrm{Offset} - \mathrm{Factor}\cdot\eta(\mathbf{x})$$

Both `BasePlusAttributes` ($B_0 = \mathrm{Offset} - \mathrm{Factor}\cdot\beta_0$, $a_{j,k} = -\mathrm{Factor}\cdot\beta_j\cdot\mathrm{WoE}_{j,k}$) and `DistributedIntercept` ($s_{j,k} = B_0/p - \mathrm{Factor}\cdot\beta_j\cdot\mathrm{WoE}_{j,k}$) allocations are implemented, with exact PD inversion:

$$\mathrm{PD}(S) = \sigma\!\left(\frac{\mathrm{Offset} - S}{\mathrm{Factor}}\right)$$

### 4. Discrimination, Calibration & Population Stability

- **AUROC & Gini (exact `u128`/`i128` Mann-Whitney):** Over sorted tie blocks $b = 1, \dots, B_{\text{tie}}$ with cumulative goods $C_b^{(0)}$ and bads $C_b^{(1)}$:
  $$\widehat{\mathrm{AUROC}} = \frac{1}{2 N_1 N_0}\sum_{b=1}^{B_{\text{tie}}} m_{b,1}\!\left(2 C_{b-1}^{(0)} + m_{b,0}\right), \qquad \widehat{\mathrm{Gini}} = 2\,\widehat{\mathrm{AUROC}} - 1$$
  Standard errors follow DeLong, DeLong & Clarke-Pearson (1988) in $O(N \log N)$ via Sun & Xu (2014) placement values.
- **Kolmogorov-Smirnov (KS):** Evaluated strictly at tie-block endpoints, $\mathrm{KS} = \max_{1 \le b \le B_{\text{tie}}} |C_b^{(0)}/N_0 - C_b^{(1)}/N_1|$, with both asymptotic Kolmogorov and Stephens (1970) finite-sample $p$-values.
- **Hosmer-Lemeshow $\chi^2$ & Brier:** Supports `EqualCount` ($\hat{C}$), `TieAwareQuantile`, and `FixedIntervals` ($\hat{H}$), with $\mathrm{df} = G_{\text{eff}} - 2$ (`InSample`) or $G_{\text{eff}}$ (`OutOfSample`), plus Brier score and Spiegelhalter (1986) calibration $z$-test.
- **PSI & CSI:** $\mathrm{PSI} = \sum_k (A_k - E_k)\ln(A_k/E_k)$ with configurable zero handling (`Error`, `ClipFloor`, `LaplaceSmooth`), Yurdakul (2018) asymptotic $\chi^2_{K-1}$ test, and exact empirical score-shift attribution $\Delta\bar{S}_j = \sum_k (\hat{A}_{j,k} - \hat{E}_{j,k})\,a_{j,k}$.

### 5. Basel PD Backtesting (Binomial & Vasicek Correlated Default)

For rating grade $(n, d, p)$ with asset correlation $\rho \in (0, 1)$:

- **Exact Binomial:** $p_{\text{binom}}^{(\text{upper})} = I_p(d, n - d + 1)$, Clopper-Pearson confidence intervals, and traffic-light zones (`Green`/`Yellow`/`Red`, default $\alpha_{\text{yellow}} = 0.05$, $\alpha_{\text{red}} = 0.001$).
- **Exact Finite-Sample Vasicek-Binomial Integral (Tasche, 2008):**
  $$p_{\text{vasicek, exact}}^{(\text{upper})}(d; n, p, \rho) = \int_{-\infty}^{\infty} I_{p(z; p, \rho)}(d,\; n - d + 1)\,\phi(z)\,dz, \qquad p(z; p, \rho) = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{\rho}\,z}{\sqrt{1 - \rho}}\right)$$
  Evaluated via transition-bracketed adaptive 32-point Gauss-Legendre quadrature over $[-37, 37]$, alongside the asymptotic LHP limit and Basel II/III IRB correlation presets (`CorporateIrb`, `SmeIrb`, `RetailOtherIrb`, `ResidentialMortgage`, `QualifyingRevolvingRetail`, `Fixed`).
- **Multi-Period Correlated Backtest:** Implements Tasche (2008) §3.3 normal-transform and finite-$n$ bivariate-normal variance statistics across $T$ annual periods.

### 6. Deterministic Parallel Bootstrap

Per-replicate `SplitMix64(seed + r)` $\to$ `Xoshiro256PlusPlus` seeding guarantees thread-count-invariant results across `Stratified` and `Unstratified` resampling with `Percentile`, `Basic`, and `BCa` intervals (Hyndman & Fan Type 7 quantiles) for AUROC, Gini, KS, Brier score, Hosmer-Lemeshow $\chi^2$, default rate, and optional PSI.

### Primary References

- **BCBS (2005).** *Studies on the Validation of Internal Rating Systems*, Working Paper No. 14, Bank for International Settlements.
- **BCBS (2006).** *International Convergence of Capital Measurement and Capital Standards: A Revised Framework (Comprehensive Version)*, Bank for International Settlements.
- **DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988).** Comparing the areas under two or more correlated ROC curves: a nonparametric approach. *Biometrics*, 44(3), 837–845.
- **Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
- **Hosmer, D. W., & Lemeshow, S. (1980).** Goodness of fit tests for the multiple logistic regression model. *Communications in Statistics — Theory and Methods*, 9(10), 1043–1069.
- **Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013).** *Applied Logistic Regression* (3rd ed.). Wiley.
- **Nocedal, J., & Wright, S. J. (2006).** *Numerical Optimization* (2nd ed.). Springer.
- **Siddiqi, N. (2017).** *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards* (2nd ed.). Wiley.
- **Spiegelhalter, D. J. (1986).** Probabilistic prediction in patient management and clinical trials. *Statistics in Medicine*, 5(5), 421–433.
- **Stephens, M. A. (1970).** Use of the Kolmogorov-Smirnov, Cramér-von Mises and related statistics without extensive tables. *JRSS B*, 32(1), 115–122.
- **Sun, X., & Xu, W. (2014).** Fast implementation of DeLong's algorithm for comparing the areas under correlated ROC curves. *IEEE Signal Processing Letters*, 21(11), 1389–1393.
- **Tasche, D. (2008).** Validation of internal rating systems and PD estimates. In *The Analytics of Risk Model Validation* (pp. 169–196). Academic Press.
- **Thomas, L. C., Crook, J. N., & Edelman, D. B. (2017).** *Credit Scoring and Its Applications* (2nd ed.). SIAM.
- **Vasicek, O. A. (2002).** The distribution of loan portfolio value. *Risk*, 15(12), 160–162.
- **Yurdakul, B. (2018).** *Statistical Properties of Population Stability Index*. PhD Dissertation, Western Michigan University.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

### CLI Commands (`target/release/creditscore`)

```bash
# 1. Self-contained synthetic portfolio demo
./target/release/creditscore demo --n 10000 --features 8

# 2. End-to-end estimation (WoE binning, L2 logistic, PDO scorecard, validation, backtest, bootstrap)
./target/release/creditscore estimate \
  --input benchmarks/data/parity.csv \
  --target default \
  --lambda 1.0 \
  --max-bins 6 \
  --bootstrap-reps 200 \
  --output report.json

# 3. Full numerical parity JSON bundle (for cross-engine comparison)
./target/release/creditscore parity \
  --input benchmarks/data/parity.csv \
  --output parity_out.json

# 4. Cold + warm end-to-end timing benchmark
./target/release/creditscore bench \
  --input benchmarks/data/scale.csv \
  --runs 3 \
  --bootstrap-reps 200
```

### Rust Library API Example

```rust
use std::path::Path;
use creditscore_core::{
    read_csv_dataset, validate_predictions, vasicek_backtest, BaselCorrelation,
    BinningConfig, CsvOptions, HlGrouping, HlSampleMode, LogisticConfig, PdoConfig,
    Scorecard, TrafficLightConfig,
};

fn main() -> creditscore_core::Result<()> {
    let ds = read_csv_dataset(Path::new("benchmarks/data/parity.csv"), &CsvOptions::default())?;
    let scorecard = Scorecard::fit_pipeline(
        &ds.feature_names,
        &ds.features,
        &ds.targets,
        &BinningConfig::default(),
        &LogisticConfig::default(),
        PdoConfig::default(),
    )?;

    let scores = scorecard.score_exact(&ds.features)?;
    let pds = scorecard.predict_pd(&ds.features)?;
    let val = validate_predictions(
        &pds,
        &ds.targets,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
        0.95,
    )?;
    let bt = vasicek_backtest(
        1_000,
        25,
        0.02,
        BaselCorrelation::Fixed(0.12),
        &TrafficLightConfig::default(),
    )?;

    println!(
        "AUROC={:.6} Gini={:.6} KS={:.6} HL_chi2={:.4} (p={:.4}) Vasicek_p={:.6} (n_scored={})",
        val.auroc.auroc,
        val.auroc.gini,
        val.ks.ks,
        val.hosmer_lemeshow.statistic,
        val.hosmer_lemeshow.p_value,
        bt.p_value_exact_upper,
        scores.len(),
    );
    Ok(())
}
```

---

## Foreign Language Wrappers (Python, R & Stata)

All three wrappers invoke the compiled pure-Rust binary (`cargo build --release` $\to$ `creditscore`, from crate `creditscore-cli`) with **zero extra Rust crates** and zero FFI/PyO3/extendr build chains. Each wrapper auto-discovers the binary via explicit argument, `CREDITSCORE_BIN`, `$CARGO_TARGET_DIR/{release,debug}/creditscore`, repo-local `target/{release,debug}/creditscore`, or `PATH`.

### Python ([`wrappers/python/creditscore_py.py`](wrappers/python/creditscore_py.py))

Requires only the Python standard library and `numpy` (optional `pandas.DataFrame` inputs are accepted automatically). Automatically marshals `X`/`y` via temporary CSV/JSON, returns NumPy arrays (`coefficients`, `params`, `std_errors`, `z_stats`, `p_values`, `feature_iv`, `cutpoints`, backtest grade arrays), and provides vectorized `.transform_woe()`, `.score()`, and `.predict_pd()`.

```python
import sys
sys.path.insert(0, "wrappers/python")
import numpy as np
from creditscore_py import estimate, estimate_csv

# Fit from NumPy arrays or a pandas DataFrame (NaN values are binned automatically)
fit = estimate(
    X, y,
    feature_names=["fico_score", "dti_ratio", "ltv_ratio"],
    l2_lambda=1.0,
    bootstrap_reps=200,
)
print(fit.summary())
pds = fit.predict_pd(X_test)      # NumPy float64 calibrated PDs
scores = fit.score(X_test)        # NumPy float64 exact PDO scores

# Or score a large CSV directly with zero Python serialization overhead
fit_csv = estimate_csv("benchmarks/data/parity.csv", target="default")
```

Run the bundled doctests or standalone example:

```bash
python3 wrappers/python/creditscore_py.py --doctest
python3 wrappers/python/creditscore_py.py
```

### R ([`wrappers/r/creditscore.R`](wrappers/r/creditscore.R))

Uses `data.table::fwrite` for lossless CSV marshaling (with automatic `utils::write.csv` fallback) and a built-in zero-dependency base-R JSON parser (no `jsonlite` required). Returns a tidy S3 `"creditscore_fit"` list containing `summary`, `coefficients`, `bins`, `hosmer_lemeshow`, `backtest`, and `bootstrap` `data.frame`s, plus `print()` and vectorized `predict(..., type = "pd" | "score" | "rounded_score" | "woe")`.

```r
source("wrappers/r/creditscore.R")

# Formula interface or data.frame/CSV interface
fit <- creditscore(default ~ fico_score + dti_ratio + ltv_ratio,
                   data = loans_df, lambda = 1.0, bootstrap_reps = 200)
print(fit)
fit$coefficients      # tidy data.frame of WoE logistic betas, SEs, z, p, IV, bins
fit$bins              # tidy WoE & PDO scorecard table per feature
fit$backtest          # tidy Basel binomial & Vasicek grade backtest table
pds <- predict(fit, newdata = loans_df, type = "pd")
```

### Stata ([`wrappers/stata/creditscore.ado`](wrappers/stata/creditscore.ado))

Pure Stata + built-in Mata `.ado` command (zero SSC packages). Exports the estimation sample to a temporary CSV (`export delimited`, preserving Stata missing values `.` for Rust's dedicated missing bin), invokes `creditscore` via `shell`, parses JSON in native Mata, posts full estimation results to `e()` (including `e(b)`, `e(se)`, `e(z)`, `e(p_val)`, `e(iv)`, `e(n_bins)`, `e(hl_table)`, `e(backtest)`, `e(auroc)`, `e(gini)`, `e(ks)`, `e(hl_chi2)`, `e(brier)`, `e(psi)`, `e(ll)`, `e(r2_p)`, `e(total_iv)`, and bootstrap CIs) plus headline scalars and `r(table)` in `r()`, and optionally generates exact PDO scores (`genscore()`) and calibrated PDs (`genpd()`).

```stata
adopath ++ "wrappers/stata"

creditscore default fico_score dti_ratio ltv_ratio, ///
    lambda(1.0) maxbins(6) bootstrap(200) genscore(pdo_score) genpd(pd_hat)

display "AUROC = " e(auroc) " | Gini = " e(gini) " | KS = " e(ks) " | Total IV = " r(total_iv)
matrix list e(b)
matrix list e(backtest)
```

---

## Numerical Parity & Verification

Target parity tolerance is **`1e-9`** across WoE/IV, logistic $\hat{\boldsymbol{\beta}}$, standard errors, covariances, AUROC/Gini/DeLong SE, KS, Hosmer-Lemeshow $\chi^2$, Brier score, PSI, Basel binomial/Vasicek $p$-values, and PDO scorecard points.

### Cross-Engine Parity Summary

| Comparison | Dataset | Scope | `max_abs_diff` | Largest Diff Field | Status |
|---|---|---|---:|---|---|
| Rust vs Python (`ms5` / `m4`) | `parity.csv` | 13 core metrics (`results.json`) | `2.31e-14` | `hosmer_lemeshow_chi2` | **PASS** |
| Rust vs Python (`ms5` / `m4`) | `scale.csv` | 13 core metrics (`results.json`) | `4.62e-14` | `hosmer_lemeshow_chi2` | **PASS** |
| Rust vs R 4.6.2 (`m5`) | `parity.csv` | 13 core metrics (`results.json`) | `1.14e-11` | `log_likelihood` | **PASS** |
| Rust vs R 4.6.2 (`m5`) | `scale.csv` | 13 core metrics (`results.json`) | `2.18e-10` | `log_likelihood` | **PASS** |
| Rust vs StataNow 19.5 SE (`mm4`) | `parity.csv` | 13 core metrics (`results.json`) | `2.49e-14` | `hosmer_lemeshow_chi2` | **PASS** |
| Rust vs StataNow 19.5 SE (`mm4`) | `scale.csv` | 13 core metrics (`results.json`) | `2.13e-14` | `hosmer_lemeshow_chi2` | **PASS** |
| Cross-host Rust (`ms5` 18T vs `m5`/`m4`/`mm4` 10T) | `scale.csv` | 13 core metrics (`results.json`) | `2.22e-16` | `intercept` | **PASS** |
| Rust vs Python (deep suite) | `parity.csv` | 94 checks (`parity_summary.json`) | `8.73e-12` | `raw_logistic_l2_z_stats` | **PASS (94/94)** |
| Rust vs Python (deep suite) | `scale.csv` | 94 checks (`parity_summary.json`) | `4.87e-10` | `raw_logistic_l2_z_stats` | **PASS (94/94)** |

Additional native package cross-checks recorded in `benchmarks/results.json`:
- **R `stats::glm.fit(binomial)` raw MLE vs Rust `raw_logistic_mle` (`parity.csv`):** intercept `7.28e-14`, coefficients `7.99e-15`, log-likelihood `4.55e-12`, deviance `9.10e-12`.
- **R reference backtest ($n=1{,}000, d=25, \mathrm{PD}=0.02, \rho=0.12$):** exact binomial, Clopper-Pearson, exact/asymptotic Vasicek $p$-values, and worst-case default rates all agree to $\le 7.77 \times 10^{-16}$.
- **StataNow built-in checks (`parity.csv`):** `roctab` AUROC `4.06e-10`, DeLong SE `2.60e-18`, `ksmirnov` $D$ `0.00e+00`, reference binomial upper-tail `2.22e-16`, exact Vasicek upper-tail `6.66e-16`.
- **Cross-host bootstrap determinism:** `rust_ms5` (18 threads), `rust_m5` (10T), `rust_m4` (10T), and `rust_mm4` (10T) produce bit-for-bit identical 95% bootstrap AUROC CIs (`[0.8618906693318086, 0.8656066991129134]`).

### Running the Local Ship Gate

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` enforces four strictly local gates (zero GitHub-hosted CI):
1. Verifies zero `.github/workflows/` files exist.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release` (**59 / 59** tests: 6 CLI + 12 `core_rigor` + 41 `integration_tests`).

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most vs. where gaps narrow:** The largest speedups occur in compute-bound algorithmic loops: finite-sample Vasicek quadrature vs Python's `scipy.integrate.quad` (`131.10x`), WoE matrix transforms (`41.45x–53.11x`), exact DP monotonic binning (`24.23x–89.35x`), L2 logistic fitting vs R/Stata (`43.80x–68.77x`), and parallel bootstrap (`13.90x–59.42x`). By contrast, pure-`std` single-threaded CSV parsing takes `68.84 ms` on `scale.csv` versus Python's C-accelerated reader (`21.37 ms`), narrowing cold end-to-end speedup on `ms5` from `15.22x` (warm compute) to `7.52x` (cold E2E). Already-fast vector operations like 50/50 PSI (`5.45 ms` Python, `9.00 ms` R) show smaller margins (`3.07x–4.11x`).
- **Single-core vs. multi-core scaling:** Comparing `ms5` (18 threads: `99.33 ms`) against `m5` (10 threads: `175.37 ms`), scaling is strongest in embarrassingly parallel stages (bootstrap `50.36` vs `98.57 ms`, binning `8.49` vs `14.69 ms`). Inherently sequential stages (global sort for AUROC/KS/HL, PSI, and single-grade backtest quadrature) scale primarily with single-core IPC and cache bandwidth.
- **Benchmark scope caveats:**
  - `benchmarks/data/{parity,scale}.csv` are deterministically generated micro-datasets calibrated to real US SBA 7(a) aggregate moments (`docs/DATA_PROVENANCE.md`), not raw loan-level SBA FOIA microdata.
  - `rust_b1` (Linux x86_64) was not measured (`null`) in `benchmarks/results.json`.
  - `stata_mm4` ran 2 warm iterations instead of 3 on `scale.csv` to remain inside the 60s batch timeout.
- **Modeling & algorithmic edge cases:**
  - Default `max_prebins = Some(64)` bounds DP runtime to $O(K_{\max} \cdot 64^2 \log 64)$ per feature; pass `max_prebins = None` (CLI `--max-prebins 0`) for exact optimization over all $U$ unique values at $O(K_{\max} U^2 \log U)$ cost.
  - Unregularized logistic regression (`l2_lambda = 0.0`) on completely or quasi-completely separated data intentionally returns `CreditscoreError::ConvergenceFailure` or `SingularMatrix` rather than silently emitting divergent coefficients.
  - `creditscore-core` uses an in-memory dense row-major `f64` design matrix ($O(Nd)$), tailored for structured tabular banking portfolios rather than ultra-sparse high-dimensional text/click matrices; categorical features must be numerically encoded (or target/WoE-mapped externally) prior to continuous monotonic binning.

---

## License

MIT — see [`LICENSE`](LICENSE).
