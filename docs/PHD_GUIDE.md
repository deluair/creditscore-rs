# PhD Econometrics & Finance Guide: `creditscore-rs`

This guide connects the exact estimators implemented in `creditscore-rs` (`creditscore-core` + `creditscore-cli`) to the econometrics of binary default modeling, Basel IRB validation, Monte Carlo simulation design, and cross-language empirical replication. Every equation, default setting, and benchmark figure matches [`docs/MATH_SPEC.md`](MATH_SPEC.md), [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md), [`docs/AUDIT_REPORT.md`](AUDIT_REPORT.md), and the runnable script [`examples/phd_replication.rs`](../examples/phd_replication.rs).

---

## 1. Quick Start: Reproducing the Worked Study

Run the full Monte Carlo finite-sample study (Tables 1–2) and US SBA 7(a)-calibrated credit policy & Basel SME IRB capital exercise (Table 3) from the repository root:

```bash
cargo run --release --example phd_replication
```

On a 16-thread Apple Silicon host the release build executes all three Monte Carlo studies (1,200 logistic fits + exact DeLong intervals, 13,000 Basel backtest draws, 800 Hosmer-Lemeshow replications), the full development/out-of-time scorecard pipeline, 300 stratified BCa bootstrap replicates, CSI drift decomposition, and SME IRB capital calculations in **`0.43 s`** with **zero external crate dependencies** (`std` only, `#![forbid(unsafe_code)]`, thread-count-invariant `Xoshiro256PlusPlus::derive_stream` seeding).

---

## 2. Exact Equations & Identification Assumptions

### 2.1 Exact 3D Bellman DP Monotonic WoE & IV Binning

For cross-sectional loan observations $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ with $y_i \in \{0, 1\}$ ($1$ = default/bad, $0$ = non-default/good), total counts $G = \sum (1 - y_i)$ and $B = \sum y_i$, and optional Dirichlet smoothing $\alpha \ge 0$ (default $\alpha = 0$):

$$p_k^{(0)}(\alpha) = \frac{g_k + \alpha}{G + K_{\text{tot}}\alpha}, \qquad p_k^{(1)}(\alpha) = \frac{b_k + \alpha}{B + K_{\text{tot}}\alpha},$$

$$\mathrm{WoE}_k = s \ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right), \qquad \mathrm{IV} = \sum_{k=1}^{K_{\text{tot}}} \left(p_k^{(0)}(\alpha) - p_k^{(1)}(\alpha)\right) \ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right),$$

where $s = +1$ under the default `WoeConvention::GoodOverBad` (higher WoE = lower default risk; increasing WoE is strictly equivalent to decreasing default rate $r_k = b_k / (g_k + b_k)$) and $s = -1$ under `WoeConvention::BadOverGood`.

- **Why 3D DP instead of 2D DP:** Under monotonicity $\mathcal{M}(w_{\text{prev}}, w_{\text{curr}})$, Bellman's principle of optimality fails for a 2D state $V(k, j)$ because two $(k-1)$-bin prefixes ending at pre-bin $i$ carry different trailing WoE values. `OptimalBinner` augments the state with the penultimate boundary $i$:
  $$V(k, i, j) = v(i, j) + \max_{\substack{k-2 \le h < i \\ \mathcal{M}(w(h, i),\, w(i, j))}} V(k - 1, h, i),$$
  accelerated exactly to $O(K_{\max} M^2 \log M)$ via sorted prefix-maximum binary search over trailing WoE.
- **Identification assumptions:**
  1. *Piecewise-constant conditional log-odds:* within each bin $\mathcal{B}_k$, borrowers share a common marginal odds ratio.
  2. *Monotonicity (or unimodality):* true default risk moves monotonically (or as `Peak`/`Valley`) across finite ordered feature values.
  3. *Informative missingness preservation:* `NaN` values are isolated into a dedicated missing bin $\mathcal{B}_{\text{miss}}$ outside the numeric monotonicity constraint, avoiding attenuation or MNAR bias from mean/median imputation.
  4. *Fixed outcome horizon:* $y_i$ must measure default over a consistent horizon (e.g., 12-month Basel PD or resolved lifetime status); right-censored loans require survival/discrete-time hazard modeling rather than cross-sectional binary logit.

### 2.2 L2-Regularized Newton-CG Logistic Regression & Inference

Given design matrix $\tilde{X} = [\mathbf{1}_N, X] \in \mathbb{R}^{N \times d}$ (or $X$ when `fit_intercept = false`), penalty matrix $P = \mathrm{diag}(0, 1, \dots, 1)$ (intercept unpenalized), and $\lambda \ge 0$ (`scikit-learn` equivalence $C = 1/\lambda$):

$$\min_{\boldsymbol{\theta} \in \mathbb{R}^d} J(\boldsymbol{\theta}) = \sum_{i=1}^{N} \left[\mathrm{softplus}(\eta_i) - y_i \eta_i\right] + \frac{\lambda}{2} \boldsymbol{\theta}^\top P \boldsymbol{\theta}, \qquad \eta_i = \tilde{\mathbf{x}}_i^\top \boldsymbol{\theta},$$

$$g(\boldsymbol{\theta}) = \tilde{X}^\top (\mathbf{p} - \mathbf{y}) + \lambda P \boldsymbol{\theta}, \qquad H_\lambda(\boldsymbol{\theta}) = \tilde{X}^\top \hat{W} \tilde{X} + \lambda P, \qquad \hat{w}_i = \frac{e^{-|\hat{\eta}_i|}}{(1 + e^{-|\hat{\eta}_i|})^2}.$$

Two covariance estimators are available:
- **`CovarianceType::InverseHessian`:** $\widehat{\Sigma}_{\text{inv}} = H_\lambda^{-1}$ (exact inverse Fisher information at $\lambda = 0$; Laplace posterior covariance for $\lambda > 0$).
- **`CovarianceType::Sandwich`:** $\widehat{\Sigma}_{\text{sand}} = H_\lambda^{-1} (\tilde{X}^\top \hat{W} \tilde{X}) H_\lambda^{-1}$ (Le Cessie & van Houwelingen, 1992 frequentist ridge covariance).

Effective degrees of freedom are $\mathrm{df}_{\text{eff}} = \mathrm{tr}(H_\lambda^{-1} I_{\text{obs}})$ ($\equiv d$ at $\lambda = 0$), yielding $\mathrm{AIC} = -2\ell + 2\,\mathrm{df}_{\text{eff}}$ and $\mathrm{BIC} = -2\ell + \mathrm{df}_{\text{eff}}\ln N$. When `fit_intercept = false`, the nested null log-likelihood is $\ell_0 = -N \ln 2$ (fixed in Audit 2; see [`docs/AUDIT_REPORT.md`](AUDIT_REPORT.md)).

- **Identification & convergence assumptions:** Strict conditional independence of $y_i \mid \tilde{\mathbf{x}}_i$; full column rank of $\tilde{X}$ (when $\lambda = 0$); absence of complete/quasi-complete separation (when $\lambda = 0$, separation intentionally returns `ConvergenceFailure` or `SingularMatrix`). Under `fit_intercept = true`, note that `LogisticFit::{std_errors, z_stats, p_values}` store the intercept at index `0` and slope $\hat{\beta}_j$ at index `1 + j`.

### 2.3 Points-to-Double-the-Odds (PDO) Scorecard Scaling

For anchor score $S_0$, base Good:Bad odds $O_0 = (1 - \mathrm{PD}_0)/\mathrm{PD}_0$, and points-to-double-the-odds $\Delta = \mathrm{PDO} > 0$:

$$\mathrm{Factor} = \frac{\Delta}{\ln 2}, \qquad \mathrm{Offset} = S_0 - \mathrm{Factor}\cdot\ln O_0, \qquad S(\mathbf{x}) = \mathrm{Offset} - \mathrm{Factor}\cdot\eta(\mathbf{x}).$$

Inversion is exact: $\mathrm{PD}(S) = \sigma\!\left((\mathrm{Offset} - S)/\mathrm{Factor}\right)$. `PointAllocation::BasePlusAttributes` stores $B_0 = \mathrm{Offset} - \mathrm{Factor}\cdot\beta_0$ and $a_{j,k} = -\mathrm{Factor}\cdot\beta_j\cdot\mathrm{WoE}_{j,k}$; `DistributedIntercept` absorbs $B_0 / p$ into every feature's bin points. Rounding error obeys $|\tilde{S}(\mathbf{x}) - S(\mathbf{x})| \le (p + 1)/2$ (or $p/2$ when distributed).

### 2.4 Discrimination, Calibration, Stability & Drift Attribution

- **Exact AUROC, Gini & DeLong Variance (`auroc_gini`):** Using sorted tie blocks $b = 1, \dots, B_{\text{tie}}$ with cumulative counts $(C_b^{(0)}, C_b^{(1)})$ and `u128` concordance:
  $$\widehat{\mathrm{AUROC}} = \frac{\sum_b m_{b,1}(2 C_{b-1}^{(0)} + m_{b,0})}{2 N_1 N_0}, \qquad \widehat{\mathrm{Gini}} = 2\,\widehat{\mathrm{AUROC}} - 1,$$
  $$\widehat{\mathrm{Var}}_{\text{DeLong}} = \frac{S_{10}^2}{N_1} + \frac{S_{01}^2}{N_0}, \qquad \widehat{\mathrm{SE}}(\widehat{\mathrm{Gini}}) = 2\,\widehat{\mathrm{SE}}_{\text{DeLong}}.$$
- **Exact Tie-Block KS (`kolmogorov_smirnov`):** $\mathrm{KS} = \max_{b} |C_b^{(0)}/N_0 - C_b^{(1)}/N_1|$ evaluated strictly at tie-block endpoints, with both exact Kolmogorov asymptotic $p$-value $Q_{\text{KS}}(\mathrm{KS}\sqrt{n_{\text{eff}}})$ and Stephens (1970) finite-sample adjustment.
- **Hosmer-Lemeshow $\chi^2$ (`hosmer_lemeshow`):**
  $$H_{\mathrm{HL}} = \sum_{g=1}^{G_{\text{eff}}} \frac{(O_{g,1} - n_g \bar{p}_g)^2}{n_g \bar{p}_g (1 - \bar{p}_g)}, \qquad \mathrm{df} = \begin{cases} G_{\text{eff}} - 2 & \text{`HlSampleMode::InSample`}, \\ G_{\text{eff}} & \text{`HlSampleMode::OutOfSample`}. \end{cases}$$
- **Brier Score & Spiegelhalter (1986) $z$ (`brier_score`):** $\mathrm{BS} = N^{-1}\sum (\hat{p}_i - y_i)^2$, standardized by $\mathbb{E}_0[\mathrm{BS}] = N^{-1}\sum \hat{p}_i(1 - \hat{p}_i)$ and $\mathrm{Var}_0(\mathrm{BS}) = N^{-2}\sum (1 - 2\hat{p}_i)^2 \hat{p}_i(1 - \hat{p}_i)$.
- **PSI / CSI & Exact Score-Shift Attribution (`psi_from_scores`, `csi_for_scorecard`):**
  $$\mathrm{PSI} = \sum_{k=1}^{K} (A_k - E_k)\ln\!\left(\frac{A_k}{E_k}\right), \qquad T_{\mathrm{PSI}} = \frac{N_E N_A}{N_E + N_A}\mathrm{PSI} \xrightarrow{d} \chi^2_{K-1},$$
  $$\Delta \bar{S}_j = \sum_{k=1}^{K_j} \left(\frac{n_{j,k}^{(A)}}{N_A} - \frac{n_{j,k}^{(E)}}{N_E}\right) a_{j,k}, \qquad \sum_{j=1}^{p} \Delta \bar{S}_j = \bar{S}_{\text{actual}} - \bar{S}_{\text{expected}}.$$
  Empirical (unclipped, unsmoothed) bin frequencies are always used for $\Delta \bar{S}_j$ so the additive decomposition holds to machine precision even when monitoring bins are empty.

### 2.5 Basel PD Backtesting & Vasicek Single-Factor Correlation

Let obligor $i$ default when latent asset return $R_i = \sqrt{\rho}\,Z + \sqrt{1 - \rho}\,\varepsilon_i \le \Phi^{-1}(p)$, with systematic macro factor $Z \sim \mathcal{N}(0, 1)$ and asset correlation $\rho \in (0, 1)$ (`BaselCorrelation::{Fixed, CorporateIrb, SmeIrb, RetailOtherIrb, ResidentialMortgage, QualifyingRevolving}`).

- **Binomial (`binomial_backtest`, assumes $\rho = 0$):** $p_{\text{binom}}^{(\text{upper})} = I_p(d, n - d + 1)$ with exact Clopper-Pearson interval bounds.
- **Finite-sample Vasicek (`vasicek_backtest`):**
  $$p_{\text{vasicek, exact}}^{(\text{upper})} = \int_{-\infty}^{\infty} I_{p(z; p, \rho)}(d, n - d + 1)\,\phi(z)\,dz, \qquad p(z; p, \rho) = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{\rho}\,z}{\sqrt{1 - \rho}}\right),$$
  integrated via transition-bracketed adaptive 32-point Gauss-Legendre quadrature over $[-37, 37]$.
- **Asymptotic LHP limit & IRB unexpected-loss capital:**
  $$p_{\text{vasicek, asymp}}^{(\text{upper})} = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{1 - \rho}\,\Phi^{-1}(\hat{p})}{\sqrt{\rho}}\right), \qquad K_g = \mathrm{LGD}\cdot\left[\Phi\!\left(\frac{\Phi^{-1}(p_g) + \sqrt{\rho_g}\,\Phi^{-1}(0.999)}{\sqrt{1 - \rho_g}}\right) - p_g\right].$$
- **Multi-period Vasicek (`multi_period_vasicek_backtest`, Tasche 2008):** Combines $T$ independent annual cohorts $(n_t, d_t, p_t)$ using either the normal-transform test $Z_{\text{multi}} = -\sqrt{T}\bar{Z}_T$ or the exact finite-$n$ bivariate-normal variance statistic $Z_{\text{Tasche}}$ evaluating $\Phi_2(\Phi^{-1}(p_t), \Phi^{-1}(p_t); \rho)$.
- **Critical identifying assumption:** Independence of systematic factors $Z_1, \dots, Z_T$ across years and homogeneous $\rho$ within each rating grade. Persistent multi-year credit recessions violate inter-period independence and inflate rejection rates in the 5-year test.

### 2.6 Deterministic Parallel Bootstrap (`bootstrap_validation_metrics`)

Replicate $r$ seeds `Xoshiro256PlusPlus::derive_stream(base_seed, r as u64)`, guaranteeing bit-for-bit identical confidence intervals across thread counts. `BootstrapStrategy::Stratified` resamples goods and bads separately to preserve $(N_0, N_1)$; quantiles use Hyndman & Fan (1996) Type 7 interpolation (matching `numpy.quantile`). `CiMethod::BCa` applies bias-correction $\hat{z}_0$ and leave-one-out / grouped jackknife acceleration $\hat{a}$ ($M_{\text{jack}} = 200$ stratified delete-$d$ blocks for $N > 2{,}000$).

---

## 3. Common Pitfalls & Methodological Traps

| # | Pitfall | Empirical Consequence | Mitigation in `creditscore-rs` |
|---|---|---|---|
| 1 | **In-sample WoE binning leakage** | Fitting cutpoints and logistic slopes on the same sample yields optimistic AUROC/KS and understated post-selection SEs. | Fit `OptimalBinner` strictly on the development split; evaluate `transform_matrix` and `validate_predictions(..., HlSampleMode::OutOfSample)` on holdout/OOT cohorts. |
| 2 | **Inverted WoE / score sign** | Passing PDO points (higher = safer) with `HigherMeansRiskier` produces `AUROC = 1 - true` and negative Gini. | Use `ScoreOrientation::HigherMeansSafer` for PDO scores or `HigherMeansRiskier` for $\hat{p}_i$ / $\hat{\eta}_i$. |
| 3 | **Binomial PD backtest under $\rho > 0$** | Treating correlated defaults as i.i.d. explodes Type I error with portfolio size ($n = 5{,}000, \rho = 0.12$: empirical size **`0.297`** vs. nominal `0.05`; Table 2). | Always pair `binomial_backtest` with `vasicek_backtest` (and `multi_period_vasicek_backtest` across years). |
| 4 | **HL DOF & finite-sample estimation variance** | Evaluating $\hat{p}(\mathbf{x}; \hat{\boldsymbol{\beta}}_{\text{dev}})$ on an independent sample of *equal* size $N_{\text{oos}} = N_{\text{dev}}$ inflates `OutOfSample` ($\mathrm{df}=10$) rejection under $H_0$ (`0.117`–`0.140` in Part I-1C) due to estimation error in $\hat{\boldsymbol{\beta}}_{\text{dev}}$. | Interpret HL alongside `brier_score` (`spiegelhalter_z`) and check calibration slope/intercept; prefer much larger $N_{\text{dev}}$ or bootstrap/simulation calibration bands. |
| 5 | **Ridge shrinkage bias in Wald CIs** | Large $\lambda$ shrinks $\hat{\beta}_j$ toward zero; `InverseHessian` understates frequentist variance in small samples. | Keep $\lambda$ modest (e.g., `1.0`) or report `CovarianceType::Sandwich` SEs alongside unpenalized MLE ($\lambda = 0$) sensitivity checks. |
| 6 | **Complete separation at $\lambda = 0$** | Unregularized MLE diverges ($\|\hat{\boldsymbol{\beta}}\| \to \infty$), silently emitting garbage SEs in naive IRLS implementations. | `creditscore-core` returns `ConvergenceFailure` or `SingularMatrix`; switch to `l2_lambda > 0` or collapse sparse bins via `min_bin_goods`/`min_bin_bads`. |
| 7 | **Splitting tied scores in AUROC / KS** | Computing KS per observation instead of per tie block artificially inflates KS whenever discrete scorecard points repeat. | Both `auroc_gini` and `kolmogorov_smirnov` aggregate strictly over tie blocks (`TieBlock`). |
| 8 | **CSI drift computed from clipped shares** | Using PSI's zero-floor/Laplace shares inside $\Delta \bar{S}_j$ breaks $\sum \Delta \bar{S}_j = \bar{S}_{\text{oot}} - \bar{S}_{\text{dev}}$ on empty monitoring bins. | `csi_for_scorecard` uses exact empirical shares for `expected_score_shift` (verified to `1.85e-12` in `phd_replication.rs`). |
| 9 | **Unstratified bootstrap on low-default books** | Small $N_1$ causes degenerate single-class replicates or extreme tail variance in percentile intervals. | Default to `BootstrapStrategy::Stratified` with `CiMethod::BCa`. |

---

## 4. Diagnostic Interpretation Playbook

### 4.1 Feature IV, Discrimination & Stability Thresholds

| Metric | Weak / Alert | Moderate / Monitor | Strong / Healthy | Notes |
|---|---|---|---|---|
| **Feature IV** (Siddiqi, 2017) | `< 0.02` (unpredictive) or `> 0.50` (check leakage) | `0.02 – 0.10` (weak), `0.10 – 0.30` (medium) | `0.30 – 0.50` (strong) | Simulated features in `phd_replication.rs` deliberately exceed `0.50`; investigate `> 0.50` on real loan data for target leakage. |
| **AUROC / Gini** | `< 0.65` / `< 0.30` | `0.65 – 0.75` / `0.30 – 0.50` | `> 0.75` / `> 0.50` | Always report DeLong or BCa bootstrap 95% CI alongside point estimate. |
| **KS Separation** | `< 0.20` | `0.20 – 0.40` | `> 0.40` | Evaluate on holdout/OOT; compare with Stephens-adjusted $p$-value for small $N$. |
| **PSI / CSI** | `>= 0.25` (`SignificantShift`) | `0.10 – 0.25` (`ModerateShift`) | `< 0.10` (`Stable`) | Check Yurdakul `chi2_stat` / `p_value` too: at $N = 250{,}000$, tiny trivial shifts become statistically significant (`p < 0.05`) despite `PSI < 0.01`. |

### 4.2 Basel Traffic-Light Matrix (Binomial vs. Vasicek)

| Binomial Zone | Vasicek Zone | Economic / Validation Interpretation | Recommended Action |
|---|---|---|---|
| **Green** | **Green** | Realized defaults consistent with forecast PD even ignoring macro correlation. | No recalibration required. |
| **Yellow / Red** | **Green** | Realized excess defaults explainable by a plausible systematic downturn ($Z < 0$) at portfolio correlation $\rho$ (see **Table 3 Panel B**). | Confirm macro realization and peer benchmarks; do **not** reflexively re-fit TTC PDs on one bad year. |
| **Green** | **Yellow / Red** | Rare numerical case only if $\rho$ mis-specified (exact Vasicek is wider than Binomial for symmetric high-variance tails near $p_0$). | Audit asset correlation assumption $\rho$. |
| **Red** | **Yellow / Red** | Excess defaults exceed even correlated downturn tolerance. | Escalate to multi-period Tasche test, recalibrate PD intercept/master scale, and inspect CSI drift. |

### 4.3 Calibration Quadrant (Hosmer-Lemeshow vs. Spiegelhalter)

- **HL $p \ge 0.05$, $|Z_{\text{Spiegel}}| < 1.96$:** Well-calibrated across deciles and globally (e.g., dev cohort in Table 3: $\chi^2_8 = 12.03$, $p = 0.150$).
- **HL $p < 0.05$, $|Z_{\text{Spiegel}}| \ge 1.96$:** Global level shift (typically macro shock or stale intercept; OOT cohort in Table 3: $\chi^2_{10} = 101.67$, $p < 0.001$ while AUROC remains `0.8656`).
- **HL $p < 0.05$, $|Z_{\text{Spiegel}}| < 1.96$:** Local/nonlinear miscalibration (mean PD is right, tails or middle deciles are skewed — e.g., missing quadratic term $x_1^2$). Fix via WoE re-binning or nonlinear interactions.
- **HL $p \ge 0.05$, $|Z_{\text{Spiegel}}| \ge 1.96$:** Small systematic bias diffused across all deciles (check out-of-time PD drift).

---

## 5. Summary of Verified Results from `examples/phd_replication.rs`

All values below are exact deterministic outputs from `cargo run --release --example phd_replication` (`0.43 s`, 16 threads):

1. **Table 1 — Logistic Regression & Oracle DeLong AUROC ($R = 400$, $\beta_1 = -0.65$, $\beta_3 = -0.35$, $\beta_4 = 0$, $\mathrm{AUROC}^* = 0.688075$):**
   - **MLE ($\lambda = 0$, Inverse Hessian):** RMSE($\hat{\beta}_1$) shrinks monotonically as $1/\sqrt{N}$: **`0.1520`** ($N=500$) $\to$ **`0.0752`** ($N=2{,}000$) $\to$ **`0.0344`** ($N=10{,}000$). 95% Wald coverage sits at **`0.950 / 0.945 / 0.950`**; empirical size ($\beta_4 = 0$) at **`0.060 / 0.050 / 0.045`**; power ($\beta_3 = -0.35$) climbs from **`0.760`** to **`1.000`**.
   - **L2 Ridge ($\lambda = 1$, Sandwich):** Reduces small-sample RMSE at $N=500$ (**`0.1475`** vs. `0.1520`) at the cost of slight shrinkage bias (**`+0.0163`** vs. `-0.0031`), converging to MLE at $N=10{,}000$ (`0.0344`, coverage `0.953`).
   - **Exact DeLong AUROC:** Bias $\le 0.0022$, RMSE **`0.03116 -> 0.01688 -> 0.00726`**, 95% coverage **`0.955 / 0.943 / 0.945`**.

2. **Table 2 — Basel PD Backtesting Size & Power ($p_0 = 0.02$, $\alpha = 0.05$, $R = 1{,}000$):**
   - At $\rho = 0$, exact Binomial is conservative due to discreteness (`0.026`–`0.031`).
   - At $\rho = 0.12$, naive Binomial suffers catastrophic size explosion: **`0.170`** ($n=250$), **`0.228`** ($n=1{,}000$), **`0.297`** ($n=5{,}000$). Exact Vasicek maintains nominal size: **`0.061 / 0.046 / 0.064`** (and asymptotic LHP converges tightly by $n = 1{,}000$: `0.048` / `0.065`).
   - Power at $p_{\text{true}} = 0.040$ ($n = 1{,}000, \rho = 0.12$) triples from **`0.210`** (1-year exact Vasicek) to **`0.607`** (5-year Tasche finite-$n$) / **`0.624`** (5-year normal transform).

3. **Part I-1C — Hosmer-Lemeshow Calibration ($R = 400$):**
   - Under $H_0$ (linear logit), `InSample` ($\mathrm{df} = 8$) rejects at **`0.060`** for both $N = 1{,}000$ and $N = 5{,}000$; `OutOfSample` ($\mathrm{df} = 10$, equal holdout size) rejects at **`0.117 / 0.140`** due to dev-sample estimation variance (Pitfall #4).
   - Under $H_1$ (omitted $+0.35(x_1^2 - 1)$), power jumps from **`0.733 / 0.735`** ($N = 1{,}000$) to **`1.000 / 1.000`** ($N = 5{,}000$).

4. **Table 3 — US SBA 7(a)-Calibrated Credit Policy & Basel SME IRB Study ($N_{\text{dev}} = 12{,}000$, $N_{\text{oot}} = 6{,}000$, $Z_{\text{macro}} = -0.85$):**
   - Baseline simulated dev default rate: **`16.3083%`** (calibrated to verified SBA 7(a) target `15.7629%`); macro-stressed OOT default rate: **`23.7333%`**.
   - Discriminatory power holds under macro stress: Dev AUROC **`0.8771`** (KS `0.5817`, HL $\chi^2_8 = 12.03$, $p = 0.150$) vs. OOT AUROC **`0.8656`** (95% BCa **`[0.8549, 0.8759]`**, Gini `0.7311 [0.7098, 0.7518]`, KS `0.5763 [0.5490, 0.6004]`).
   - Exact additive score drift: Score PSI **`0.0310` (`Stable`)**, mean score shift **`-10.77` pts**, matched identically by $\sum_j \Delta \bar{S}_j =$ **`-10.77` pts** (`|diff| = 1.851e-12`).
   - Note how `local_unemp_pct` exhibits weak cross-sectional IV (`0.0110`) yet the largest CSI (`0.6944`) and `-3.72` pts drift under the `+1.2 pp` regional unemployment shift — illustrating why monitoring CSI catches macro covariate shifts that aggregate score PSI (`0.0310`) hides.
   - Policy takeaway (Panel B): Across all five quintile grades (`A`–`E`), naive Binomial backtesting triggers false alarms (`p = 0.0000`–`0.0121`) during the `Z_macro = -0.85` downturn, whereas exact Vasicek stays **`Green`** (`p = 0.1389`–`0.2600`). Under verified SBA 7(a) gross LGD (`62.34%`) and mean guarantee (`73.77%`), retained SME IRB capital $K_g^{\text{net}}$ falls from `5.33%–21.31%` ($K_g^{\text{raw}}$) to **`1.40%–5.59%`**.

> **Adapting to Your Own Loan Microdata:** Replace `simulate_sba_cohort(...)` in a copy of `examples/phd_replication.rs` with `creditscore_core::io::read_csv_dataset(path, target_col, &CsvOptions::default())?` and pass `&ds.feature_names, &ds.features, &ds.targets` straight into `Scorecard::fit_pipeline`.

---

## 6. Migrating Existing Stata, R, and Python Replication Code

Build the single zero-dependency CLI binary once:

```bash
cargo build --release
```

All three wrappers (`wrappers/python/creditscore_py.py`, `wrappers/r/creditscore.R`, `wrappers/stata/creditscore.ado`) auto-discover `target/release/creditscore` (or `CREDITSCORE_BIN` / `PATH`).

### 6.1 Stata (`wrappers/stata/creditscore.ado`)

**Before (native Stata — ~15.7 s on $N = 250{,}000$, no built-in DP WoE or Vasicek):**
```stata
logit default fico_sbss dscr_ratio dti_ratio ltv_ratio
predict double pd_hat, pr
roctab default pd_hat, detail
ksmirnov pd_hat, by(default)
estat gof, group(10) table
bitesti 1200 75 0.0351
```

**After (drop-in pure-Rust engine — 63.66× faster compute on `mm4`, full `e()`/`r()` post-estimation):**
```stata
adopath ++ "wrappers/stata"

creditscore default fico_sbss dscr_ratio dti_ratio ltv_ratio, ///
    lambda(1.0) minbins(2) maxbins(6) minbinsize(0.05) maxprebins(64) ///
    bootstrap(200) seed(42) genscore(pdo_score) genpd(pd_hat)

display "AUROC = " e(auroc) " | Gini = " e(gini) " | KS = " e(ks) " | HL chi2 = " e(hl_chi2)
matrix list e(b)
matrix list e(backtest)
```

### 6.2 R (`wrappers/r/creditscore.R`)

**Before (R `scorecard` + `glm` + `pROC` + `ResourceSelection` — ~4.1 s on $N = 250{,}000$):**
```r
bins  <- scorecard::woebin(df, y = "default")
df_w  <- scorecard::woebin_ply(df, bins)
fit   <- stats::glm(default ~ ., data = df_w, family = binomial())
pd    <- stats::predict(fit, type = "response")
auc   <- pROC::auc(df$default, pd)
hl    <- ResourceSelection::hoslem.test(df$default, pd, g = 10)
```

**After (zero-extra-CRAN wrapper — 23.36× faster compute on `m5`, tidy S3 frames):**
```r
source("wrappers/r/creditscore.R")

fit <- creditscore(default ~ fico_sbss + dscr_ratio + dti_ratio + ltv_ratio,
                   data = df, lambda = 1.0, max_bins = 6L, bootstrap_reps = 200L)
print(fit)
fit$coefficients      # term, estimate, std_error, z_stat, p_value, iv, n_bins
fit$bins              # exact DP WoE/IV & PDO points table
fit$backtest          # grade-level binomial & Vasicek backtest
pds <- predict(fit, newdata = df_oot, type = "pd")   # also "score", "rounded_score", "woe"
```

### 6.3 Python (`wrappers/python/creditscore_py.py`)

**Before (`optbinning` + `scikit-learn` + `scipy.integrate.quad` — ~1.51 s on `ms5`, ~433 MB RSS):**
```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
clf = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs")
clf.fit(X_woe, y)
pds = clf.predict_proba(X_woe)[:, 1]
auc = roc_auc_score(y, pds)
```

**After (`estimate()` for NumPy/pandas or `estimate_csv()` for zero-overhead disk reads — 15.22× faster on `ms5`):**
```python
import sys
sys.path.insert(0, "wrappers/python")
from creditscore_py import estimate, estimate_csv

fit = estimate(
    X, y,
    feature_names=["fico_sbss", "dscr_ratio", "dti_ratio", "ltv_ratio"],
    l2_lambda=1.0,
    bootstrap_reps=200,
)
print(fit.summary())
pds = fit.predict_pd(X_oot)
scores = fit.score(X_oot)

# Direct CSV bypass (avoids Python CSV marshaling):
fit_csv = estimate_csv("benchmarks/data/scale.csv", target="default")
```

For large Monte Carlo loops ($R \ge 1{,}000$), call `creditscore-core` directly from Rust (as in [`examples/phd_replication.rs`](../examples/phd_replication.rs)) to eliminate subprocess overhead entirely.

### 6.4 CLI Pipeline (Reproducible `Makefile` / Shell Scripts)

```bash
./target/release/creditscore estimate \
  --input benchmarks/data/parity.csv \
  --target default \
  --lambda 1.0 \
  --max-bins 6 \
  --bootstrap 200 \
  --json
```

### 6.5 Cross-Engine Parameter & Convention Mapping

| Concept | `creditscore-rs` | Python (`sklearn`/`scipy`) | R (`glm`/`stats`) | Stata (`logit`/`roctab`) |
|---|---|---|---|---|
| **L2 Penalty** | `l2_lambda` ($\lambda$) | `C = 1.0 / lambda` | Manual ridge penalty | Manual Mata penalty |
| **WoE Sign** | `GoodOverBad`: $\ln(p_k^{(0)}/p_k^{(1)})$ | `optbinning`: check sign! | `scorecard`: check sign! | User-defined |
| **Unpenalized Intercept** | Always unpenalized | Default (`lbfgs`) | Default | Default |
| **No-Intercept Null LL** | $-N \ln 2$ | Nested $\boldsymbol{\beta}=\mathbf{0}$ | `glm(y ~ X - 1)` | Check `e(ll_0)` |
| **Quantiles (Bootstrap)** | Hyndman-Fan Type 7 | `np.quantile(..., method="linear")` | `quantile(..., type = 7)` | `centile` / Mata |
| **HL DOF** | `InSample`: $G-2$; `OutOfSample`: $G$ | User-specified | `hoslem.test(..., g=10)` ($G-2$) | `estat gof` ($G-2$) |
| **Verified Parity** | Baseline (`ms5`, `m5`, `m4`, `mm4`) | `<= 4.62e-14` (`scale.csv` 13 metrics); `<= 4.87e-10` (94 deep checks) | `<= 2.18e-10` (`scale.csv`, 13 metrics) | `<= 2.13e-14` (`scale.csv`, 13 metrics) |

---

## 7. References & Verification Checklist

Key primary references (full bibliography in [`docs/MATH_SPEC.md`](MATH_SPEC.md) §9):
- BCBS (2005), *Studies on the Validation of Internal Rating Systems*, Working Paper No. 14.
- BCBS (2006), *Basel II Comprehensive Version*, §§272–273, 328–330 (IRB asset correlation curves).
- DeLong, DeLong & Clarke-Pearson (1988), *Biometrics*, 44(3), 837–845.
- Efron & Tibshirani (1993), *An Introduction to the Bootstrap*, Ch. 14 (BCa).
- Hosmer, Lemeshow & Sturdivant (2013), *Applied Logistic Regression* (3rd ed.), §5.2.
- Le Cessie & van Houwelingen (1992), *JRSS-C*, 41(1), 191–201 (ridge sandwich covariance).
- Siddiqi (2017), *Intelligent Credit Scoring* (2nd ed.), Ch. 6, 10, 13.
- Spiegelhalter (1986), *Statistics in Medicine*, 5(5), 421–433.
- Tasche (2008), *Validation of Internal Rating Systems and PD Estimates* (multi-period Vasicek).
- Vasicek (2002), *Risk*, 15(12), 160–162.
- Yurdakul (2018), *Statistical Properties of Population Stability Index* ($\chi^2_{K-1}$ test).

**Before submitting a paper or replication package:**
1. Run `bash scripts/verify.sh` (local CI: zero workflows, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace --release`).
2. Run `cargo run --release --example phd_replication` and confirm all self-verification invariants pass.
3. Verify your empirical dataset provenance, censoring window, split boundary (dev vs. OOT), and asset correlation choice $\rho$ are reported in every table note.
