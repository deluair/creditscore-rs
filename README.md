# creditscore-rs

**Credit Risk Scorecard: Optimal Monotonic WoE Binning, L2 Logistic PDO Scaling, KS/Gini/PSI & PD Calibration in Pure Base Rust**

`creditscore-rs` is a pure base Rust (`std`-only, zero external crate dependencies) engine for credit risk scorecard estimation, regulatory discrimination/calibration validation, and Basel IRB probability-of-default (PD) backtesting. It implements exact 3D Bellman dynamic-programming optimal monotonic Weight-of-Evidence (WoE) and Information Value (IV) binning, L2-regularized Newton-CG / Cholesky logistic regression with Points-to-Double-the-Odds (PDO) scaling, exact $O(N \log N)$ AUROC/Gini/DeLong/KS/Hosmer-Lemeshow $\chi^2$/Brier/PSI/CSI diagnostics, finite-sample Basel binomial and Vasicek correlated default backtesting, and thread-count-invariant parallel bootstrap confidence intervals.

---

## 1. Overview & Why Pure Base Rust Matters

Empirical credit-risk modeling pipelines typically stitch together four separate numerical runtimes: an optimal binning solver (`optbinning` or ad-hoc quantile loops), a penalized generalized linear solver (`scikit-learn`, `statsmodels`, R `glm.fit`, or Stata `logit`), adaptive numerical quadrature (`scipy.integrate.quad`) for correlated Vasicek default tails, and custom resampling loops for bootstrap confidence intervals. On a 250,000-loan portfolio with 15 characteristics and 200 bootstrap replicates, that multi-runtime stack takes `1.48 s` (Python) to `16.93 s` (StataNow) while exposing research outputs to subtle cross-platform drift from BLAS/LAPACK backends, C-runtime math differences, inconsistent tie-block handling, and divergent missing-value conventions.

`creditscore-rs` eliminates both the runtime bottleneck and the dependency drift:

- **Zero external dependencies:** [`crates/creditscore-core/Cargo.toml`](crates/creditscore-core/Cargo.toml) has an empty `[dependencies]` table; [`crates/creditscore-cli/Cargo.toml`](crates/creditscore-cli/Cargo.toml) depends solely on `creditscore-core` (no `clap`, `serde`, `rand`, BLAS, or C toolchains).
- **Memory-safe & panic-free library surface:** `#![forbid(unsafe_code)]` is enforced across both crates. All fallible library and CLI paths return `Result<T, CreditscoreError>` with zero `unwrap()`, `expect()`, or `panic!()` calls.
- **Strict IEEE-754 `f64` numerical transparency:** Kahan-Babuška-Neumaier compensated summation, Welford online variance, exact `u128`/`i128` Mann-Whitney concordance, overflow-free sigmoid/softplus/logistic weights, pure-`std` special functions (`erf`/`erfc`, Acklam + Halley $\Phi^{-1}$, Lanczos $\ln\Gamma$, regularized incomplete gamma/beta and inverses, Kolmogorov/Jacobi theta $Q_{\text{KS}}$), and transition-bracketed 32-point Gauss-Legendre quadrature over $[-37, 37]$.
- **Deterministic multi-core scaling:** `std::thread::scope` parallelizes feature binning, row-chunk objective/gradient/Hessian evaluations, scoring, and bootstrap replicates. Per-replicate `SplitMix64` $\to$ `Xoshiro256PlusPlus` seeding produces bit-for-bit identical output regardless of thread count.
- **Air-gapped reproducibility & local CI:** Zero `.github/workflows/` files; all verification gates run locally via [`scripts/verify.sh`](scripts/verify.sh).

### Workspace Layout

```text
creditscore-rs/
├── crates/
│   ├── creditscore-core/   # Pure-std library (0 external crates; 12 modules)
│   └── creditscore-cli/    # Zero-dependency `creditscore` CLI binary
├── examples/
│   ├── phd_replication.rs  # Monte Carlo size/power & SBA-calibrated IRB study
│   └── real_data_analysis.py # FDIC Call Reports empirical banking panel runner
├── wrappers/
│   ├── python/creditscore_py.py  # Zero-extra-crate Python + NumPy wrapper
│   ├── r/creditscore.R           # Zero-extra-crate R wrapper
│   └── stata/creditscore.ado     # Pure Stata + Mata wrapper
├── docs/
│   ├── MATH_SPEC.md        # Full mathematical specification & complexity proofs
│   ├── DATA_PROVENANCE.md  # US SBA 7(a) aggregate calibration moments & manifest
│   ├── AUDIT_REPORT.md     # Adversarial numerical, econometric & fairness audit
│   ├── EMPIRICAL_RESULTS.md # Real FDIC Call Reports empirical validation report
│   └── PHD_GUIDE.md        # Econometric replication guide
├── benchmarks/             # Cross-engine harnesses (Rust, Python, R, StataNow)
│   └── results.json        # Live measured fleet timings & parity results
└── scripts/verify.sh       # Local CI: workflow check, fmt, clippy, release tests
```

---

## 2. Live Measured Benchmarks

All timings, thread-scaling ratios, estimates, and parity discrepancies below are taken exclusively from [`benchmarks/results.json`](benchmarks/results.json) (measured `2026-12-29T17:42:52Z`, primary host `ms5`).

**Benchmark Portfolio (`benchmarks/data/scale.csv`):**
- $N = 250{,}000$ loans, $p = 15$ numeric risk features, $B = 39{,}359$ defaults (observed default rate `0.157436` / `15.7436%`), `200` stratified bootstrap replicates (including Hosmer-Lemeshow $\chi^2$).
- **Data provenance** ([`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)): The local fleet file `$REAL_DATA_DIR/sba_status_real.csv` (from `b1/finobservatory/data/parquet/sba_status.parquet`) provides US SBA 7(a) & 504 program-by-status aggregate totals (`1,400,048` resolved 7(a) loans: `1,179,360` PIF, `220,688` CHGOFF, `15.7629%` resolved default rate, `62.3401%` gross charge-off loss rate) rather than loan-level microdata. `benchmarks/data/parity.csv` (seed `42`, $N = 10{,}000$) and `benchmarks/data/scale.csv` (seed `1042`, $N = 250{,}000$) are deterministically generated micro-datasets calibrated to those exact SBA 7(a) aggregate moments.

### Cross-Fleet End-to-End Performance (`scale.csv`: $N = 250{,}000, p = 15, B = 200$)

| Host / Engine Key | Runtime & Platform | Threads | Runs | Warm Compute Median (ms) | Range (min–max ms) | Cold E2E (ms) | CSV I/O (ms) | Same-Host Speedup (Compute / Cold E2E) | Max Abs Diff vs `rust_ms5` (13 scale metrics) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ms5` (`rust_ms5`) | **Rust `creditscore` 0.1.0** | 18 | 3 | **46.76** | `46.52–46.94` | 108.71 | 59.03 | **1.00x / 1.00x** | `0.00e+00` (baseline) |
| `ms5` (`python_ms5`) | Python `3.12.14` (`darwin`) | — | 3 | 1,483.98 | `1,483.00–1,488.52` | 1,506.72 | 18.19 | **31.73x / 13.86x** | `4.62e-14` (`hosmer_lemeshow_chi2`) |
| `m5` (`rust_m5`) | **Rust `creditscore` 0.1.0** | 10 | 3 | **87.66** | `86.43–87.73` | 151.98 | 65.61 | **1.00x / 1.00x** | `0.00e+00` (exact match) |
| `m5` (`r_m5`) | R `4.6.2` (`aarch64-apple-darwin27.0.0`) | — | 3 | 4,234.00 | `4,233.00–4,448.00` | 4,483.00 | 35.00 | **48.30x / 29.50x** (`90.54x` vs `rust_ms5`) | `2.18e-10` (`log_likelihood`) |
| `m4` (`rust_m4`) | **Rust `creditscore` 0.1.0** | 10 | 3 | **108.01** | `106.67–108.93` | 176.15 | 71.46 | **1.00x / 1.00x** | `0.00e+00` (exact match) |
| `m4` (`python_m4`) | Python `3.12.13` (`darwin`) | — | 3 | 2,332.16 | `2,271.39–2,519.55` | 2,306.27 | 34.88 | **21.59x / 13.09x** | `4.62e-14` (`hosmer_lemeshow_chi2`) |
| `mm4` (`rust_mm4`) | **Rust `creditscore` 0.1.0** | 10 | 3 | **121.33** | `117.68–124.28` | 201.17 | 72.61 | **1.00x / 1.00x** | `0.00e+00` (exact match) |
| `mm4` (`stata_mm4`) | StataNow `19.5` SE | — | 2\* | 16,933.00 (`16,915.50` compute) | `15,931.00–17,935.00` | 16,509.00 | 578.00 | **139.56x / 82.07x** (`362.09x` vs `rust_ms5`) | `2.13e-14` (`hosmer_lemeshow_chi2`) |
| `b1` (`rust_b1`) | Rust (`rust_b1`) | — | — | *Skipped (`null`)* | — | — | — | — | — |

Notes from `benchmarks/results.json`:
- `*` `stata_mm4` ran 2 warm iterations (`scale_note`: `"Capped at 2 iterations (37.1s elapsed) to stay safely under 60s batch timeout"`). Its `scale_ms_median` is `16,933.00 ms` (`139.56x` vs `rust_mm4`) and its `scale_compute_ms_median` is `16,915.50 ms` (`139.42x` vs `rust_mm4`).
- `rust_b1` is `null` in `benchmarks/results.json` (not measured on `b1` in this run).
- Python peak RSS on `scale.csv`: `416.22 MB` (`python_ms5`) and `431.56 MB` (`python_m4`).

### Rust Multi-Core Thread Scaling (`scale.csv`)

| Host | 1-Thread Compute (ms) | Multi-Thread Compute (ms) | Threads | Parallel Speedup |
|---|---:|---:|---:|---:|
| `ms5` | `374.91` | `46.76` | 18 | **8.02x** |
| `m5` | `390.42` | `87.66` | 10 | **4.45x** |
| `m4` | `430.02` | `108.01` | 10 | **3.98x** |
| `mm4` | `436.93` | `121.33` | 10 | **3.60x** |

### Per-Stage Compute Breakdown (`scale.csv`, median ms)

| Stage | Rust `ms5` | Python `ms5` | Speedup (`ms5`) | Rust `m5` | R 4.6.2 `m5` | Speedup (`m5`) | Rust `mm4` | StataNow `mm4` | Speedup (`mm4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Optimal DP WoE/IV Binning | 6.30 | 322.68 | **51.19x** | 14.69 | 366.00 | **24.92x** | 21.53 | 2,869.50 | **133.29x** |
| WoE Matrix Transform | 0.76 | 39.03 | **51.69x** | 1.50 | 61.00 | **40.74x** | 3.08 | 121.50 | **39.42x** |
| L2 Logistic Regression | 13.31 | 224.75 | **16.89x** | 24.53 | 2,137.00 | **87.11x** | 36.62 | 5,021.50 | **137.12x** |
| PDO Scorecard Scoring | 0.87 | 38.92 | **44.91x** | 2.31 | 58.00 | **25.15x** | 4.14 | 224.50 | **54.17x** |
| Validation (AUROC/DeLong/KS/HL/Brier) | 3.07 | 71.15 | **23.20x** | 3.66 | 16.00 | **4.37x** | 3.41 | 135.50 | **39.72x** |
| 50/50 Split PSI | 1.26 | 5.43 | **4.30x** | 1.50 | 9.00 | **6.00x** | 1.38 | 36.00 | **26.05x** |
| Basel Binomial + Vasicek Backtest | 0.70 | 92.14 | **132.56x** | 0.83 | 1.00 | **1.21x** | 0.84 | 1.00 | **1.19x** |
| Stratified Bootstrap (`B = 200`, incl. HL $\chi^2$) | 20.35 | 689.68 | **33.88x** | 38.22 | 1,603.00 | **41.94x** | 48.92 | 8,506.00 | **173.87x** |
| **Total Warm Compute Median** | **46.76** | **1,483.98** | **31.73x** | **87.66** | **4,234.00** | **48.30x** | **121.33** | **16,933.00** | **139.56x** |

*Note:* Stage medians are computed independently across runs, so their sum can differ slightly from the total warm compute median.

### Realized Scale Scorecard Estimates (`rust_ms5`, `scale.csv`, $\lambda = 1.0$)

| Metric | Measured Value |
|---|---:|
| Total IV Sum (15 features) | `4.406350` |
| Intercept $\hat{\beta}_0$ | `-1.724762` |
| Log-Likelihood $\ell(\hat{\boldsymbol{\theta}})$ | `-75,802.1683` |
| McFadden $R^2$ | `0.303599` |
| Newton / Total CG Iterations | `8` / `0` (direct Cholesky Newton for $d \le 128$; $\|g\|_\infty = 2.72 \times 10^{-12}$) |
| AUROC (DeLong SE) | `0.863870` (`0.000955`) |
| 95% Stratified Bootstrap AUROC CI | `[0.862349, 0.865806]` |
| Gini (Accuracy Ratio) | `0.727740` |
| Kolmogorov-Smirnov (KS) | `0.564674` |
| Hosmer-Lemeshow $\chi^2_8$ ($p$-value) | `8.997095` (`0.342541`) |
| Brier Score | `0.092959` |
| 50/50 Split PSI | `0.000153` (`Stable`) |

### Parity Dataset Timings (`parity.csv`: $N = 10{,}000, p = 15, B = 200$)

- `rust_parity` (`ms5`, 18T): `63.82 ms` full multi-model parity suite (bins, WoE L2, raw L2, raw MLE, scorecard, validation, portfolio & reference backtest, and 200 bootstrap reps).
- `python_ms5`: `208.42 ms` warm compute median (`218.45 ms` cold E2E, `206.03 MB` peak RSS).
- `python_m4`: `252.68 ms` warm compute median (`273.08 ms` cold E2E, `185.52 MB` peak RSS).
- `r_m5`: `335.00 ms` warm compute median (`367.00 ms` cold E2E).
- `stata_mm4`: `543.00 ms` parity compute (`2,628.00 ms` full harness including native Stata `roctab`, `ksmirnov`, `logit`, and `lfit`).

---

## 3. Mathematical Formulation & Implemented Estimators

Complete derivations, feasibility proofs, and special-function accuracy bounds are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

### 3.1 Exact 3D Bellman DP Optimal Monotonic WoE & IV Binning

For binary target $y_i \in \{0, 1\}$ with $G = \sum_{i=1}^N (1 - y_i)$ goods, $B = \sum_{i=1}^N y_i$ bads, and optional Dirichlet smoothing $\alpha \ge 0$ (default $\alpha = 0$ with feasibility $g_k \ge 1, b_k \ge 1$), bin $k \in \{1, \dots, K\}$ has smoothed event/non-event shares (with $K_{\text{tot}} = K + \mathbb{I}(|\mathcal{B}_{\text{miss}}| > 0)$):

$$p_k^{(0)}(\alpha) = \frac{g_k + \alpha}{G + K_{\text{tot}} \alpha}, \qquad p_k^{(1)}(\alpha) = \frac{b_k + \alpha}{B + K_{\text{tot}} \alpha}$$

Under the default `WoeConvention::GoodOverBad` ($s = +1$; `BadOverGood` sets $s = -1$), bin WoE and total Information Value (Jeffreys divergence) are:

$$\mathrm{WoE}_k = s \ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right), \qquad \mathrm{IV} = \sum_{k=1}^{K} \left(p_k^{(0)}(\alpha) - p_k^{(1)}(\alpha)\right)\ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right) + \mathbb{I}(|\mathcal{B}_{\text{miss}}| > 0)\,\mathrm{IV}_{\text{miss}}$$

Non-finite (`NaN`) observations are isolated in a dedicated missing bin $\mathcal{B}_{\text{miss}}$ excluded from the numeric monotonicity constraint (Siddiqi, 2017, Ch. 6). Because a 2D state $V(k, j)$ violates Bellman's principle of optimality under monotonicity, the DP augments the state with the penultimate cutpoint $i$:

$$V(k, i, j) = v(i, j) + \max_{\substack{k-2 \le h < i \\ V(k-1, h, i) > -\infty \\ \mathcal{M}(w(h, i),\, w(i, j))}} V(k - 1, h, i)$$

Sorted prefix-maximum binary search solves each feature globally over $M \le M_{\max}$ tie-aware atomic pre-bins (default $M_{\max} = 64$; `None` for exact all-unique support) in $O(N \log N + K_{\max} M^2 \log M)$ time. Supported trends: `Auto`, `Increasing`, `Decreasing`, `Peak`, `Valley`, and `Unconstrained`.

### 3.2 L2-Regularized Newton-CG Logistic Regression

With augmented design matrix $\tilde{X} = [\mathbf{1}_N, X]$ (or $X$ when `fit_intercept = false`), linear predictor $\eta_i = \tilde{\mathbf{x}}_i^\top \boldsymbol{\theta}$, and unpenalized intercept penalty $P = \mathrm{diag}(0, 1, \dots, 1)$:

$$J(\boldsymbol{\theta}) = \sum_{i=1}^{N} \left[\max(\eta_i, 0) + \ln\!\left(1 + e^{-|\eta_i|}\right) - y_i \eta_i\right] + \frac{\lambda}{2}\boldsymbol{\theta}^\top P \boldsymbol{\theta}$$

Diagonal curvature weights avoid catastrophic cancellation in $1 - p_i$ via:

$$w_i = p_i(1 - p_i) = \frac{e^{-|\eta_i|}}{\left(1 + e^{-|\eta_i|}\right)^2}$$

For $d \le 128$, the solver runs direct Cholesky-factored Newton steps with Armijo backtracking (`cg_iters_total = 0`); for larger $d$ or scaled-gradient fallback, it switches seamlessly to Jacobi-preconditioned matrix-free Conjugate Gradient with Eisenstat-Walker forcing tolerances (`Nocedal & Wright, 2006`). Post-convergence inference computes inverse-Hessian ($\widehat{\Sigma}_{\text{inv}} = H^{-1}$) and sandwich ($\widehat{\Sigma}_{\text{sand}} = H^{-1} I_{\text{obs}} H^{-1}$) covariances, nested no-intercept null log-likelihood $\ell_0 = -N \ln 2$, and effective degrees of freedom $\mathrm{df}_{\text{eff}} = \mathrm{tr}(H^{-1} I_{\text{obs}})$.

### 3.3 Points-to-Double-the-Odds (PDO) Scorecard Scaling

Following Siddiqi (2017, Ch. 10) and Thomas, Crook & Edelman (2017, Ch. 1), given anchor score $S_0$, anchor Good:Bad odds $O_0$, and $\mathrm{PDO} > 0$:

$$\mathrm{Factor} = \frac{\mathrm{PDO}}{\ln 2}, \qquad \mathrm{Offset} = S_0 - \mathrm{Factor}\cdot\ln(O_0), \qquad S(\mathbf{x}) = \mathrm{Offset} - \mathrm{Factor}\cdot\eta(\mathbf{x})$$

Both `BasePlusAttributes` ($B_0 = \mathrm{Offset} - \mathrm{Factor}\cdot\beta_0$, $a_{j,k} = -\mathrm{Factor}\cdot\beta_j\cdot\mathrm{WoE}_{j,k}$) and `DistributedIntercept` ($s_{j,k} = B_0/p - \mathrm{Factor}\cdot\beta_j\cdot\mathrm{WoE}_{j,k}$) decompositions are supported, with exact score-to-PD inversion:

$$\mathrm{PD}(S) = \sigma\!\left(\frac{\mathrm{Offset} - S}{\mathrm{Factor}}\right)$$

### 3.4 Discrimination, Calibration & Population Stability

- **AUROC, Gini & DeLong SE (exact `u128`/`i128` Mann-Whitney):** Over sorted tie blocks $b = 1, \dots, B_{\text{tie}}$ with cumulative goods $C_b^{(0)}$ and bads $C_b^{(1)}$:
  $$\widehat{\mathrm{AUROC}} = \frac{1}{2 N_1 N_0}\sum_{b=1}^{B_{\text{tie}}} m_{b,1}\!\left(2 C_{b-1}^{(0)} + m_{b,0}\right), \qquad \widehat{\mathrm{Gini}} = \widehat{\mathrm{AR}} = 2\,\widehat{\mathrm{AUROC}} - 1$$
  Exact $O(N \log N)$ DeLong standard errors follow DeLong, DeLong & Clarke-Pearson (1988) and Sun & Xu (2014).
- **Kolmogorov-Smirnov (KS):** Evaluated strictly at tie-block endpoints, $\mathrm{KS} = \max_{1 \le b \le B_{\text{tie}}} |C_b^{(0)}/N_0 - C_b^{(1)}/N_1|$, with asymptotic Kolmogorov and Stephens (1970) finite-sample $p$-values.
- **Hosmer-Lemeshow $\chi^2$ & Brier:** Supports `EqualCount` ($\hat{C}$), `TieAwareQuantile`, and `FixedIntervals` ($\hat{H}$), with $\mathrm{df} = G_{\text{eff}} - 2$ (`InSample`) or $G_{\text{eff}}$ (`OutOfSample`), plus Brier score and Spiegelhalter (1986) calibration $z$-test.
- **PSI & CSI:** $\mathrm{PSI} = \sum_k (A_k - E_k)\ln(A_k/E_k)$ with configurable zero handling (`Error`, `ClipFloor`, `LaplaceSmooth`), Yurdakul (2018) asymptotic $\chi^2_{K-1}$ test, and exact empirical score-shift attribution $\Delta\bar{S}_j = \sum_k (\hat{A}_{j,k} - \hat{E}_{j,k})\,a_{j,k}$.

### 3.5 Basel PD Backtesting & Deterministic Bootstrap

- **Exact Binomial & Clopper-Pearson (BCBS WP14, 2005; Tasche, 2008):** Upper-tail $p_{\text{binom}}^{(\text{upper})} = I_p(d, n - d + 1)$, exact Clopper-Pearson bounds, and traffic-light zones (`Green`, `Yellow`, `Red`).
- **Exact Finite-Sample Vasicek-Binomial Integral (Tasche, 2008):**
  $$p_{\text{vasicek, exact}}^{(\text{upper})}(d; n, p, \rho) = \int_{-\infty}^{\infty} I_{p(z; p, \rho)}(d,\; n - d + 1)\,\phi(z)\,dz, \qquad p(z; p, \rho) = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{\rho}\,z}{\sqrt{1 - \rho}}\right)$$
  Evaluated via transition-bracketed adaptive 32-point Gauss-Legendre quadrature over $[-37, 37]$, alongside the asymptotic LHP limit, multi-period Tasche (2008) §3.3 tests, and Basel II/III IRB correlation presets (`CorporateIrb`, `SmeIrb`, `RetailOtherIrb`, `ResidentialMortgage`, `QualifyingRevolvingRetail`, `Fixed`).
- **Bootstrap Confidence Intervals:** `Stratified` and `Unstratified` resampling with `Percentile`, `Basic`, and `BCa` intervals (Hyndman & Fan Type 7 quantiles) for AUROC, Gini, KS, Brier score, Hosmer-Lemeshow $\chi^2$, default rate, and optional PSI.

### Academic References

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
- **Sun, X., & Xu, W. (2014).** Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 1389–1393.
- **Tasche, D. (2008).** Validation of internal rating systems and PD estimates. In *The Analytics of Risk Model Validation* (pp. 169–196). Academic Press.
- **Thomas, L. C., Crook, J. N., & Edelman, D. B. (2017).** *Credit Scoring and Its Applications* (2nd ed.). SIAM.
- **Vasicek, O. A. (2002).** The distribution of loan portfolio value. *Risk*, 15(12), 160–162.
- **Yurdakul, B. (2018).** *Statistical Properties of Population Stability Index*. PhD Dissertation, Western Michigan University.

---

## 4. Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
```

### CLI Commands (`creditscore`)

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

# 3. Full numerical parity JSON bundle
./target/release/creditscore parity \
  --input benchmarks/data/parity.csv \
  --output parity_out.json

# 4. Cold + warm end-to-end benchmark timings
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

### Foreign Wrappers & Reproducible Examples

Zero-extra-crate wrappers invoke the compiled `creditscore` binary directly with no FFI toolchains:
- **Python:** [`wrappers/python/creditscore_py.py`](wrappers/python/creditscore_py.py) (`python3 wrappers/python/creditscore_py.py --doctest`)
- **R:** [`wrappers/r/creditscore.R`](wrappers/r/creditscore.R) (`source("wrappers/r/creditscore.R")`)
- **Stata:** [`wrappers/stata/creditscore.ado`](wrappers/stata/creditscore.ado) (`adopath ++ "wrappers/stata"`)
- **Empirical & Monte Carlo replications:** `cargo run --release --example phd_replication` ([`examples/phd_replication.rs`](examples/phd_replication.rs)) and `python3 examples/real_data_analysis.py` ([`examples/real_data_analysis.py`](examples/real_data_analysis.py)).

---

## 5. Numerical Parity & Verification

The cross-engine parity tolerance target is **`1e-9`** across WoE/IV, logistic $\hat{\boldsymbol{\beta}}$, standard errors, covariances, AUROC/Gini/DeLong SE, KS, Hosmer-Lemeshow $\chi^2$, Brier score, PSI, Basel binomial/Vasicek $p$-values, and PDO scorecard points.

### Cross-Engine Parity Summary (`benchmarks/results.json`)

| Comparison | Dataset | Scope (13 headline metrics) | `max_abs_diff` | Largest Diff Field | Status |
|---|---|---|---:|---|---|
| Rust (`rust_parity`) vs Python (`python_ms5` / `python_m4`) | `parity.csv` | 13 core metrics (`results.json`) | `4.55e-13` | `log_likelihood` | **PASS** |
| Rust (`rust_ms5`) vs Python (`python_ms5` / `python_m4`) | `scale.csv` | 13 core metrics (`results.json`) | `4.62e-14` | `hosmer_lemeshow_chi2` | **PASS** |
| Rust (`rust_parity`) vs R 4.6.2 (`r_m5`) | `parity.csv` | 13 core metrics (`results.json`) | `1.18e-11` | `log_likelihood` | **PASS** |
| Rust (`rust_ms5`) vs R 4.6.2 (`r_m5`) | `scale.csv` | 13 core metrics (`results.json`) | `2.18e-10` | `log_likelihood` | **PASS** |
| Rust (`rust_parity`) vs StataNow 19.5 SE (`stata_mm4`) | `parity.csv` | 13 core metrics (`results.json`) | `4.55e-13` | `log_likelihood` | **PASS** |
| Rust (`rust_ms5`) vs StataNow 19.5 SE (`stata_mm4`) | `scale.csv` | 13 core metrics (`results.json`) | `2.13e-14` | `hosmer_lemeshow_chi2` | **PASS** |
| Cross-host Rust (`rust_ms5` 18T vs `rust_m5`/`rust_m4`/`rust_mm4` 10T) | `scale.csv` | 13 core metrics (`results.json`) | `0.00e+00` | — (bit-for-bit identical) | **PASS** |

Additional native package cross-checks recorded in [`benchmarks/results.json`](benchmarks/results.json):
- **R `stats::glm.fit(binomial)` raw MLE vs `rust_parity.raw_logistic_mle` (`parity.csv`):** intercept `7.28e-14`, coefficients `7.99e-15`, log-likelihood `4.55e-12`, deviance `9.09e-12`.
- **R reference backtest ($n=1{,}000, d=25, \mathrm{PD}=0.02, \rho=0.12$):** exact binomial, Clopper-Pearson, exact/asymptotic Vasicek $p$-values, and worst-case default rates agree to $\le 7.77 \times 10^{-16}$.
- **StataNow built-in checks (`parity.csv`):** `roctab` AUROC `4.06e-10`, DeLong SE `2.60e-18`, `ksmirnov` $D$ `0.00e+00`, `logit` WoE MLE log-likelihood vs R `glm.fit` `1.05e-11`, reference binomial upper-tail `2.22e-16`, exact Vasicek upper-tail `6.66e-16`.
- **Deep 94-check Python parity suite ([`benchmarks/parity_summary.json`](benchmarks/parity_summary.json)):** `94 / 94` checks pass on `parity.csv` (`max_abs_diff = 8.73e-12`) and `94 / 94` pass on `scale.csv` (`max_abs_diff = 4.87e-10`).
- **Cross-host bootstrap determinism (`results.json`):** `rust_ms5` (18T), `rust_m5` (10T), `rust_m4` (10T), and `rust_mm4` (10T) produce bit-for-bit identical 95% bootstrap AUROC CIs (`[0.862349128226186, 0.8658057880592646]`).

### Running the Local Verification Gate

```bash
bash scripts/verify.sh
```

[`scripts/verify.sh`](scripts/verify.sh) runs four local gates (zero GitHub-hosted CI):
1. Confirms zero `.github/workflows/` files exist.
2. `cargo fmt --all -- --check`
3. `cargo clippy --workspace --all-targets -- -D warnings`
4. `cargo test --workspace --release`

---

## 6. Honest Limitations & Engineering Notes

- **Where Rust wins most vs. I/O & vector margins:** The largest gains appear in compute-intensive algorithmic loops: finite-sample Vasicek quadrature vs Python's `scipy.integrate.quad` (`132.56x` on `ms5`), WoE matrix transforms (`51.69x`), exact DP monotonic binning (`51.19x` on `ms5`, `133.29x` on `mm4`), L2 logistic fitting vs R and StataNow (`87.11x` on `m5`, `137.12x` on `mm4`), and parallel bootstrap (`33.88x–173.87x`). Conversely, single-threaded pure-`std` CSV parsing takes `59.03 ms` on `scale.csv` vs Python's C-backed parser (`18.19 ms`), narrowing `ms5` cold end-to-end speedup from `31.73x` (warm compute) to `13.86x` (cold E2E). Fast vectorized stages such as 50/50 PSI (`5.43 ms` Python, `9.00 ms` R) show smaller margins (`4.30x–6.00x`).
- **Single-core vs. multi-core scaling:** On `scale.csv`, 1-thread to multi-thread speedups are `8.02x` on `ms5` (`374.91 ms` $\to$ `46.76 ms` at 18T), `4.45x` on `m5` (`390.42 ms` $\to$ `87.66 ms` at 10T), `3.98x` on `m4` (`430.02 ms` $\to$ `108.01 ms` at 10T), and `3.60x` on `mm4` (`436.93 ms` $\to$ `121.33 ms` at 10T). Embarrassingly parallel stages (bootstrap and per-feature DP binning) scale strongly, whereas global sorts (AUROC/KS/HL), PSI, and single-grade quadrature remain single-core bound.
- **Benchmark coverage caveats:**
  - `benchmarks/data/parity.csv` and `benchmarks/data/scale.csv` are deterministically generated micro-datasets calibrated to real US SBA 7(a) aggregate moments ([`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)), because `$REAL_DATA_DIR/sba_status_real.csv` stores aggregate totals rather than loan-level records. (Real institution-level microdata validation on FDIC Call Reports is documented separately in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).)
  - `rust_b1` is `null` in [`benchmarks/results.json`](benchmarks/results.json) (not measured).
  - `stata_mm4` capped `scale.csv` at 2 warm iterations (`scale_note`) to fit within the 60s batch timeout.
- **Known algorithmic edge cases:**
  - Default `max_prebins = Some(64)` bounds DP binning time to $O(K_{\max} \cdot 64^2 \log 64)$ per feature; pass `max_prebins = None` (`--max-prebins 0` in the CLI) for exact optimization over all $U$ unique values at $O(K_{\max} U^2 \log U)$ cost.
  - Unregularized logistic regression (`l2_lambda = 0.0`) on completely or quasi-completely separated data intentionally returns `CreditscoreError::ConvergenceFailure` or `SingularMatrix` rather than emitting divergent coefficients.
  - `creditscore-core` stores a dense row-major `f64` design matrix ($O(Nd)$ memory), designed for structured banking portfolios rather than sparse high-dimensional text/click matrices; categorical characteristics must be numerically encoded prior to continuous monotonic binning.

---

## License

MIT — see [`LICENSE`](LICENSE).
