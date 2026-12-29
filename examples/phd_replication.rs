//! Worked PhD Empirical Replication & Monte Carlo Power Study for `creditscore-rs`.
//!
//! Run from the workspace root with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Pure `std` + `creditscore-core` (zero external dependencies, `#![forbid(unsafe_code)]`,
//! deterministic thread-count-invariant `Xoshiro256PlusPlus` streams).
//!
//! Contents:
//! - Part I: Monte Carlo Finite-Sample Studies
//!   - 1A: Logistic Regression (MLE vs. L2 Ridge Sandwich) & Exact DeLong AUROC
//!     across N in {500, 2000, 10000} (R = 400 replications).
//!   - 1B: Basel PD Backtesting Size & Power under Correlated Defaults
//!     (Binomial vs. Exact, Asymptotic & 5-year Multi-Period Vasicek; R = 1000).
//!   - 1C: Hosmer-Lemeshow Chi-Squared Calibration Size & Power
//!     (In-Sample df = 8 vs. Out-of-Sample df = 10; R = 400).
//! - Part II: Worked Empirical-Style US SBA 7(a)-Calibrated Credit Policy & Basel IRB
//!   Capital Study (dev N = 12,000, macro-stressed OOT N = 6,000, informative missingness,
//!   BCa bootstrap CIs, exact CSI score-shift attribution, SME IRB traffic lights & K_g).
//! - Publication-ready LaTeX `booktabs` Tables 1, 2, and 3 printed to stdout.

#![forbid(unsafe_code)]

use std::thread;
use std::time::Instant;

use creditscore_core::backtest::{
    binomial_backtest, multi_period_vasicek_backtest, portfolio_backtest, vasicek_backtest,
    BaselCorrelation, GradeBacktestInput, PeriodObservation, TrafficLightConfig, TrafficLightZone,
};
use creditscore_core::binning::{BinningConfig, MonotonicTrend, WoeConvention};
use creditscore_core::bootstrap::{
    bootstrap_validation_metrics, BootstrapConfig, BootstrapStrategy, CiMethod,
};
use creditscore_core::error::{CreditscoreError, Result};
use creditscore_core::linalg::Matrix;
use creditscore_core::logistic::{CovarianceType, LogisticConfig, LogisticRegression};
use creditscore_core::metrics::{
    auroc_gini, csi_for_scorecard, hosmer_lemeshow, psi_from_scores, validate_predictions,
    HlGrouping, HlSampleMode, PsiBand, PsiZeroHandling, ScoreOrientation,
};
use creditscore_core::rng::Xoshiro256PlusPlus;
use creditscore_core::scorecard::{PdoConfig, PointAllocation, Scorecard};
use creditscore_core::special::{gauss_legendre, norm_cdf, norm_pdf, norm_ppf, sigmoid};

/// Standard normal 97.5th percentile for 95% two-sided Wald intervals.
const Z_975: f64 = 1.959_963_984_540_054;
/// Nominal one-sided / two-sided alpha for size and power checks.
const ALPHA_05: f64 = 0.05;

/// Verified US SBA 7(a) aggregate calibration constants (`docs/DATA_PROVENANCE.md`).
const SBA_DEFAULT_RATE: f64 = 0.157_628_88;
const SBA_LGD_GROSS: f64 = 0.623_401_34;
const SBA_GUARANTEE_SHARE: f64 = 0.737_7;

/// Deterministic worker count bounded to avoid thread thrashing.
fn worker_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
}

/// Deterministic parallel map over indices `0..n_items`, preserving index order.
fn parallel_map<T, F>(n_items: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let nt = worker_threads().min(n_items.max(1));
    if nt <= 1 || n_items <= 1 {
        let mut out = Vec::with_capacity(n_items);
        for i in 0..n_items {
            out.push(f(i)?);
        }
        return Ok(out);
    }

    let chunk = n_items.div_ceil(nt);
    let mut chunk_results: Vec<Result<Vec<T>>> = Vec::with_capacity(nt);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(nt);
        for t in 0..nt {
            let start = t * chunk;
            let end = (start + chunk).min(n_items);
            if start >= end {
                continue;
            }
            let f_ref = &f;
            handles.push(scope.spawn(move || -> Result<Vec<T>> {
                let mut local = Vec::with_capacity(end - start);
                for idx in start..end {
                    local.push(f_ref(idx)?);
                }
                Ok(local)
            }));
        }
        for h in handles {
            let res = h.join().map_err(|_| CreditscoreError::InvalidParameter {
                name: "thread_join".to_string(),
                detail: "worker thread panicked during parallel Monte Carlo execution".to_string(),
            })?;
            chunk_results.push(res);
        }
        Ok::<(), CreditscoreError>(())
    })?;

    let mut out = Vec::with_capacity(n_items);
    for cr in chunk_results {
        out.extend(cr?);
    }
    Ok(out)
}

/// Exact analytical mean and sample SD (ddof = 1) of a slice.
fn mean_and_sd(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
    if vals.len() < 2 {
        return (mean, 0.0);
    }
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / ((vals.len() - 1) as f64);
    (mean, var.sqrt())
}

/// Compute exact Binomial(n, p) draw via Bernoulli trials (fast & exact for n <= 5,000).
fn sample_binomial(rng: &mut Xoshiro256PlusPlus, n: usize, p: f64) -> usize {
    let pc = p.clamp(0.0, 1.0);
    let mut d = 0usize;
    for _ in 0..n {
        if rng.next_f64() < pc {
            d += 1;
        }
    }
    d
}

/// Conditional Vasicek default probability p(z; p, rho).
fn vasicek_cond_pd(p: f64, rho: f64, z: f64) -> Result<f64> {
    if rho <= 0.0 {
        return Ok(p);
    }
    let inv_p = norm_ppf(p)?;
    let arg = (inv_p - rho.sqrt() * z) / (1.0 - rho).sqrt();
    norm_cdf(arg)
}

/// Basel II/III IRB unexpected-loss capital requirement K_g (99.9% confidence, M = 1 yr).
fn basel_irb_capital(pd: f64, rho: f64, lgd: f64) -> Result<f64> {
    let inv_pd = norm_ppf(pd.clamp(1e-6, 1.0 - 1e-6))?;
    let inv_999 = norm_ppf(0.999)?;
    let wcdr = norm_cdf((inv_pd + rho.sqrt() * inv_999) / (1.0 - rho).sqrt())?;
    Ok(lgd * (wcdr - pd).max(0.0))
}

/// Compute exact population AUROC* for a normal linear predictor eta ~ N(beta0, sigma_eta^2)
/// via nested 64-point Gauss-Legendre quadrature over [-10, 10].
fn exact_population_auroc(beta0: f64, sigma_eta: f64) -> Result<f64> {
    let (nodes, weights) = gauss_legendre(64)?;
    let a = -10.0_f64;
    let b = 10.0_f64;
    let half = 0.5 * (b - a);
    let mid = 0.5 * (a + b);

    let mut p1 = 0.0_f64;
    let mut num = 0.0_f64;

    for (&u1, &w1) in nodes.iter().zip(weights.iter()) {
        let z1 = mid + half * u1;
        let phi1 = norm_pdf(z1);
        let prob1 = sigmoid(beta0 + sigma_eta * z1);
        let wt1 = half * w1;
        p1 += wt1 * prob1 * phi1;

        // Inner integral: int_{-10}^{z1} (1 - sigma(beta0 + sigma_eta * z0)) * phi(z0) dz0
        let h0 = 0.5 * (z1 - a);
        let m0 = 0.5 * (a + z1);
        let mut inner = 0.0_f64;
        for (&u0, &w0) in nodes.iter().zip(weights.iter()) {
            let z0 = m0 + h0 * u0;
            let p0_z = 1.0 - sigmoid(beta0 + sigma_eta * z0);
            inner += h0 * w0 * p0_z * norm_pdf(z0);
        }
        num += wt1 * prob1 * phi1 * inner;
    }

    let p0 = 1.0 - p1;
    Ok(num / (p1 * p0))
}

// ============================================================================
// Experiment 1A: Logistic Regression (MLE vs. L2 Ridge Sandwich) & DeLong AUROC
// ============================================================================

#[derive(Debug, Clone)]
struct Exp1ARep {
    mle_ok: bool,
    mle_b1: f64,
    mle_se1: f64,
    mle_cov1: bool,
    mle_size4: bool,
    mle_pow3: bool,
    ridge_ok: bool,
    ridge_b1: f64,
    ridge_se1: f64,
    ridge_cov1: bool,
    ridge_size4: bool,
    ridge_pow3: bool,
    auroc: f64,
    auroc_cov: bool,
}

#[derive(Debug, Clone)]
struct EstimatorSummary {
    n_ok: usize,
    bias_b1: f64,
    rmse_b1: f64,
    se_mc_ratio_b1: f64,
    cov95_b1: f64,
    size_b4: f64,
    power_b3: f64,
}

#[derive(Debug, Clone)]
struct Exp1ARow {
    n_obs: usize,
    n_reps: usize,
    mle: EstimatorSummary,
    ridge: EstimatorSummary,
    auroc_bias: f64,
    auroc_rmse: f64,
    auroc_cov95: f64,
}

fn summarize_estimator(
    vals: &[f64],
    ses: &[f64],
    covs: &[bool],
    sizes: &[bool],
    pows: &[bool],
    true_b1: f64,
) -> EstimatorSummary {
    let n_ok = vals.len();
    let (mean_b1, mc_sd) = mean_and_sd(vals);
    let bias_b1 = mean_b1 - true_b1;
    let rmse_b1 = (vals
        .iter()
        .map(|&v| {
            let e = v - true_b1;
            e * e
        })
        .sum::<f64>()
        / (n_ok.max(1) as f64))
        .sqrt();
    let mean_se = ses.iter().sum::<f64>() / (n_ok.max(1) as f64);
    let se_mc_ratio_b1 = if mc_sd > 0.0 {
        mean_se / mc_sd
    } else {
        f64::NAN
    };
    let cov95_b1 = covs.iter().filter(|&&c| c).count() as f64 / (n_ok.max(1) as f64);
    let size_b4 = sizes.iter().filter(|&&s| s).count() as f64 / (n_ok.max(1) as f64);
    let power_b3 = pows.iter().filter(|&&p| p).count() as f64 / (n_ok.max(1) as f64);
    EstimatorSummary {
        n_ok,
        bias_b1,
        rmse_b1,
        se_mc_ratio_b1,
        cov95_b1,
        size_b4,
        power_b3,
    }
}

fn run_experiment_1a(sample_sizes: &[usize], n_reps: usize) -> Result<(f64, Vec<Exp1ARow>)> {
    let beta0 = -1.90_f64;
    let betas = [-0.65_f64, 0.45, -0.35, 0.00];
    let rho12 = 0.40_f64;
    let s12 = (1.0 - rho12 * rho12).sqrt();
    let rho34 = -0.25_f64;
    let s34 = (1.0 - rho34 * rho34).sqrt();

    let sigma_eta2 = betas[0] * betas[0]
        + betas[1] * betas[1]
        + 2.0 * rho12 * betas[0] * betas[1]
        + betas[2] * betas[2]
        + betas[3] * betas[3]
        + 2.0 * rho34 * betas[2] * betas[3];
    let pop_auroc = exact_population_auroc(beta0, sigma_eta2.sqrt())?;

    let mle_cfg = LogisticConfig {
        l2_lambda: 0.0,
        fit_intercept: true,
        covariance_type: CovarianceType::InverseHessian,
        n_threads: 1,
        ..Default::default()
    };
    let ridge_cfg = LogisticConfig {
        l2_lambda: 1.0,
        fit_intercept: true,
        covariance_type: CovarianceType::Sandwich,
        n_threads: 1,
        ..Default::default()
    };
    let mle_solver = LogisticRegression::new(mle_cfg)?;
    let ridge_solver = LogisticRegression::new(ridge_cfg)?;

    let mut rows = Vec::with_capacity(sample_sizes.len());
    for (s_idx, &n_obs) in sample_sizes.iter().enumerate() {
        let base_seed = 0x1A00_0000_u64.wrapping_add((s_idx as u64) * 100_000);
        let reps = parallel_map(n_reps, |r| {
            let mut rng = Xoshiro256PlusPlus::derive_stream(base_seed, r as u64);
            let mut x_data = Vec::with_capacity(n_obs * 4);
            let mut y = Vec::with_capacity(n_obs);
            let mut oracle_eta = Vec::with_capacity(n_obs);

            for _ in 0..n_obs {
                let z1 = rng.next_standard_normal();
                let z2 = rng.next_standard_normal();
                let z3 = rng.next_standard_normal();
                let z4 = rng.next_standard_normal();
                let x1 = z1;
                let x2 = rho12 * z1 + s12 * z2;
                let x3 = z3;
                let x4 = rho34 * z3 + s34 * z4;
                let eta = beta0 + betas[0] * x1 + betas[1] * x2 + betas[2] * x3 + betas[3] * x4;
                let prob = sigmoid(eta);
                y.push(u8::from(rng.next_f64() < prob));
                oracle_eta.push(eta);
                x_data.extend_from_slice(&[x1, x2, x3, x4]);
            }

            let x_mat = Matrix::from_vec(n_obs, 4, x_data)?;

            let (mle_ok, mle_b1, mle_se1, mle_cov1, mle_size4, mle_pow3) =
                match mle_solver.fit(&x_mat, &y) {
                    Ok(fit) if fit.converged => {
                        let b1 = fit.coefficients[0];
                        let se1 = fit.std_errors[1];
                        let cov1 = (b1 - betas[0]).abs() <= Z_975 * se1;
                        let size4 = fit.p_values[4] < ALPHA_05;
                        let pow3 = fit.p_values[3] < ALPHA_05;
                        (true, b1, se1, cov1, size4, pow3)
                    }
                    _ => (false, 0.0, 0.0, false, false, false),
                };

            let (ridge_ok, ridge_b1, ridge_se1, ridge_cov1, ridge_size4, ridge_pow3) =
                match ridge_solver.fit(&x_mat, &y) {
                    Ok(fit) if fit.converged => {
                        let b1 = fit.coefficients[0];
                        let se1 = fit.std_errors[1];
                        let cov1 = (b1 - betas[0]).abs() <= Z_975 * se1;
                        let size4 = fit.p_values[4] < ALPHA_05;
                        let pow3 = fit.p_values[3] < ALPHA_05;
                        (true, b1, se1, cov1, size4, pow3)
                    }
                    _ => (false, 0.0, 0.0, false, false, false),
                };

            let auc = auroc_gini(&oracle_eta, &y, ScoreOrientation::HigherMeansRiskier, 0.95)?;
            let auroc_cov = match (auc.ci_lower, auc.ci_upper) {
                (Some(lo), Some(hi)) => pop_auroc >= lo && pop_auroc <= hi,
                _ => false,
            };

            Ok(Exp1ARep {
                mle_ok,
                mle_b1,
                mle_se1,
                mle_cov1,
                mle_size4,
                mle_pow3,
                ridge_ok,
                ridge_b1,
                ridge_se1,
                ridge_cov1,
                ridge_size4,
                ridge_pow3,
                auroc: auc.auroc,
                auroc_cov,
            })
        })?;

        let mut mle_b = Vec::new();
        let mut mle_se = Vec::new();
        let mut mle_c = Vec::new();
        let mut mle_sz = Vec::new();
        let mut mle_pw = Vec::new();
        let mut rdg_b = Vec::new();
        let mut rdg_se = Vec::new();
        let mut rdg_c = Vec::new();
        let mut rdg_sz = Vec::new();
        let mut rdg_pw = Vec::new();
        let mut aucs = Vec::with_capacity(n_reps);
        let mut auc_covs = 0usize;

        for rep in &reps {
            if rep.mle_ok {
                mle_b.push(rep.mle_b1);
                mle_se.push(rep.mle_se1);
                mle_c.push(rep.mle_cov1);
                mle_sz.push(rep.mle_size4);
                mle_pw.push(rep.mle_pow3);
            }
            if rep.ridge_ok {
                rdg_b.push(rep.ridge_b1);
                rdg_se.push(rep.ridge_se1);
                rdg_c.push(rep.ridge_cov1);
                rdg_sz.push(rep.ridge_size4);
                rdg_pw.push(rep.ridge_pow3);
            }
            aucs.push(rep.auroc);
            if rep.auroc_cov {
                auc_covs += 1;
            }
        }

        let (auc_mean, _) = mean_and_sd(&aucs);
        let auc_bias = auc_mean - pop_auroc;
        let auc_rmse = (aucs
            .iter()
            .map(|&a| {
                let e = a - pop_auroc;
                e * e
            })
            .sum::<f64>()
            / (n_reps as f64))
            .sqrt();
        let auroc_cov95 = auc_covs as f64 / (n_reps as f64);

        rows.push(Exp1ARow {
            n_obs,
            n_reps,
            mle: summarize_estimator(&mle_b, &mle_se, &mle_c, &mle_sz, &mle_pw, betas[0]),
            ridge: summarize_estimator(&rdg_b, &rdg_se, &rdg_c, &rdg_sz, &rdg_pw, betas[0]),
            auroc_bias: auc_bias,
            auroc_rmse: auc_rmse,
            auroc_cov95,
        });
    }

    Ok((pop_auroc, rows))
}

// ============================================================================
// Experiment 1B: Basel PD Backtesting Finite-Sample Size & Power
// ============================================================================

#[derive(Debug, Clone)]
struct Exp1BSizeRow {
    rho: f64,
    n_obligors: usize,
    binom_rej: f64,
    vasicek_exact_rej: Option<f64>,
    vasicek_asymp_rej: Option<f64>,
}

#[derive(Debug, Clone)]
struct Exp1BPowerRow {
    p_true: f64,
    single_vasicek_exact_rej: f64,
    multi5_tasche_rej: f64,
    multi5_norm_rej: f64,
}

fn run_experiment_1b(n_reps: usize) -> Result<(Vec<Exp1BSizeRow>, Vec<Exp1BPowerRow>)> {
    let p0 = 0.02_f64;
    let tl_cfg = TrafficLightConfig::default();

    let rhos = [0.00_f64, 0.04, 0.12];
    let ns = [250usize, 1_000, 5_000];
    let mut size_rows = Vec::with_capacity(rhos.len() * ns.len());

    for (ri, &rho) in rhos.iter().enumerate() {
        for (ni, &n_ob) in ns.iter().enumerate() {
            let base_seed = 0x1B00_0000_u64
                .wrapping_add((ri as u64) * 100_000)
                .wrapping_add((ni as u64) * 10_000);
            let outcomes = parallel_map(n_reps, |r| {
                let mut rng = Xoshiro256PlusPlus::derive_stream(base_seed, r as u64);
                let z = rng.next_standard_normal();
                let cond_p = vasicek_cond_pd(p0, rho, z)?;
                let d = sample_binomial(&mut rng, n_ob, cond_p);
                let bin = binomial_backtest(n_ob, d, p0, &tl_cfg)?;
                let bin_rej = bin.p_value_upper < ALPHA_05;
                let (vex_rej, vas_rej) = if rho > 0.0 {
                    let v = vasicek_backtest(n_ob, d, p0, BaselCorrelation::Fixed(rho), &tl_cfg)?;
                    let asymp_rej = match v.p_value_asymptotic_upper {
                        Some(p) => p < ALPHA_05,
                        None => d == n_ob,
                    };
                    (v.p_value_exact_upper < ALPHA_05, asymp_rej)
                } else {
                    (false, false)
                };
                Ok((bin_rej, vex_rej, vas_rej))
            })?;

            let denom = n_reps as f64;
            let binom_rej = outcomes.iter().filter(|x| x.0).count() as f64 / denom;
            let (vasicek_exact_rej, vasicek_asymp_rej) = if rho > 0.0 {
                (
                    Some(outcomes.iter().filter(|x| x.1).count() as f64 / denom),
                    Some(outcomes.iter().filter(|x| x.2).count() as f64 / denom),
                )
            } else {
                (None, None)
            };

            size_rows.push(Exp1BSizeRow {
                rho,
                n_obligors: n_ob,
                binom_rej,
                vasicek_exact_rej,
                vasicek_asymp_rej,
            });
        }
    }

    let p_trues = [0.020_f64, 0.025, 0.030, 0.040];
    let n_pow = 1_000usize;
    let rho_pow = 0.12_f64;
    let t_periods = 5usize;
    let mut power_rows = Vec::with_capacity(p_trues.len());

    for (pi, &p_true) in p_trues.iter().enumerate() {
        let base_seed = 0x1B50_0000_u64.wrapping_add((pi as u64) * 100_000);
        let outcomes = parallel_map(n_reps, |r| {
            let mut rng = Xoshiro256PlusPlus::derive_stream(base_seed, r as u64);
            let mut periods = Vec::with_capacity(t_periods);
            let mut single_rej = false;
            for t in 0..t_periods {
                let z = rng.next_standard_normal();
                let cond_p = vasicek_cond_pd(p_true, rho_pow, z)?;
                let d = sample_binomial(&mut rng, n_pow, cond_p);
                if t == 0 {
                    let v =
                        vasicek_backtest(n_pow, d, p0, BaselCorrelation::Fixed(rho_pow), &tl_cfg)?;
                    single_rej = v.p_value_exact_upper < ALPHA_05;
                }
                periods.push(PeriodObservation {
                    period_label: format!("Y{}", t + 1),
                    n_obligors: n_pow,
                    n_defaults: d,
                    forecast_pd: p0,
                });
            }
            let mp = multi_period_vasicek_backtest(&periods, rho_pow, &tl_cfg)?;
            Ok((
                single_rej,
                mp.p_value_tasche_finite_n < ALPHA_05,
                mp.p_value_normal_transform < ALPHA_05,
            ))
        })?;

        let denom = n_reps as f64;
        power_rows.push(Exp1BPowerRow {
            p_true,
            single_vasicek_exact_rej: outcomes.iter().filter(|x| x.0).count() as f64 / denom,
            multi5_tasche_rej: outcomes.iter().filter(|x| x.1).count() as f64 / denom,
            multi5_norm_rej: outcomes.iter().filter(|x| x.2).count() as f64 / denom,
        });
    }

    Ok((size_rows, power_rows))
}

// ============================================================================
// Experiment 1C: Hosmer-Lemeshow Chi-Squared Calibration Size & Power
// ============================================================================

#[derive(Debug, Clone)]
struct Exp1CRow {
    n_obs: usize,
    misspecified: bool,
    in_sample_rej: f64,
    out_of_sample_rej: f64,
    mean_brier_oos: f64,
}

fn simulate_hl_sample(
    rng: &mut Xoshiro256PlusPlus,
    n_obs: usize,
    misspecified: bool,
) -> Result<(Matrix, Vec<u8>)> {
    let quad_coef = if misspecified { 0.35 } else { 0.0 };
    let mut x_data = Vec::with_capacity(n_obs * 2);
    let mut y = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        let x1 = rng.next_standard_normal();
        let x2 = rng.next_standard_normal();
        let eta = -1.75 - 0.65 * x1 + 0.45 * x2 + quad_coef * (x1 * x1 - 1.0);
        y.push(u8::from(rng.next_f64() < sigmoid(eta)));
        x_data.push(x1);
        x_data.push(x2);
    }
    Ok((Matrix::from_vec(n_obs, 2, x_data)?, y))
}

fn run_experiment_1c(n_reps: usize) -> Result<Vec<Exp1CRow>> {
    let solver = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        fit_intercept: true,
        n_threads: 1,
        ..Default::default()
    })?;
    let mut rows = Vec::new();

    for &misspecified in &[false, true] {
        for (ni, &n_obs) in [1_000usize, 5_000].iter().enumerate() {
            let base_seed = 0x1C00_0000_u64
                .wrapping_add(u64::from(misspecified) * 100_000)
                .wrapping_add((ni as u64) * 10_000);
            let outcomes = parallel_map(n_reps, |r| {
                let mut rng = Xoshiro256PlusPlus::derive_stream(base_seed, r as u64);
                let (x_dev, y_dev) = simulate_hl_sample(&mut rng, n_obs, misspecified)?;
                let (x_oos, y_oos) = simulate_hl_sample(&mut rng, n_obs, misspecified)?;
                let fit = solver.fit(&x_dev, &y_dev)?;
                let p_dev = fit.predict_proba(&x_dev)?;
                let p_oos = fit.predict_proba(&x_oos)?;
                let hl_in = hosmer_lemeshow(
                    &p_dev,
                    &y_dev,
                    10,
                    HlGrouping::EqualCount,
                    HlSampleMode::InSample,
                )?;
                let hl_oos = hosmer_lemeshow(
                    &p_oos,
                    &y_oos,
                    10,
                    HlGrouping::EqualCount,
                    HlSampleMode::OutOfSample,
                )?;
                let brier = creditscore_core::metrics::brier_score(&p_oos, &y_oos)?.brier_score;
                Ok((hl_in.p_value < ALPHA_05, hl_oos.p_value < ALPHA_05, brier))
            })?;

            let denom = n_reps as f64;
            rows.push(Exp1CRow {
                n_obs,
                misspecified,
                in_sample_rej: outcomes.iter().filter(|x| x.0).count() as f64 / denom,
                out_of_sample_rej: outcomes.iter().filter(|x| x.1).count() as f64 / denom,
                mean_brier_oos: outcomes.iter().map(|x| x.2).sum::<f64>() / denom,
            });
        }
    }

    Ok(rows)
}

// ============================================================================
// Part II: Worked SBA 7(a)-Calibrated Credit Policy & Basel IRB Capital Study
// ============================================================================

struct EmpiricalCohort {
    x: Matrix,
    y: Vec<u8>,
}

/// Generate a development or macro-stressed OOT small-business loan cohort calibrated
/// to US SBA 7(a) aggregate moments (`docs/DATA_PROVENANCE.md`).
fn simulate_sba_cohort(
    seed: u64,
    n_obs: usize,
    is_oot_stressed: bool,
    beta0_override: Option<f64>,
) -> Result<(EmpiricalCohort, f64)> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let p_feats = 8usize;
    let mut data = Vec::with_capacity(n_obs * p_feats);
    let mut raw_etas = Vec::with_capacity(n_obs);
    let mut uniforms = Vec::with_capacity(n_obs);

    // Systematic macro shock Z_macro = -0.85 applied to OOT cohort under SME IRB correlation.
    let rho_macro = BaselCorrelation::SmeIrb {
        annual_sales_meur: 10.0,
    }
    .evaluate(SBA_DEFAULT_RATE)?;
    let z_macro = if is_oot_stressed { -0.85_f64 } else { 0.0_f64 };
    let sqrt_rho = rho_macro.sqrt();
    let sqrt_1m_rho = (1.0 - rho_macro).sqrt();

    let unemp_shift = if is_oot_stressed { 1.2_f64 } else { 0.0 };
    let dti_shift = if is_oot_stressed { 0.04_f64 } else { 0.0 };
    let util_shift = if is_oot_stressed { 0.05_f64 } else { 0.0 };

    for _ in 0..n_obs {
        // Common latent credit quality factor
        let q = rng.next_standard_normal();

        let fico_sbss = (180.0 + 38.0 * q + 18.0 * rng.next_standard_normal()).clamp(60.0, 300.0);
        let dscr_raw = (1.38 + 0.34 * q + 0.25 * rng.next_standard_normal()).clamp(0.45, 3.60);
        // Informative MNAR missingness (~4% overall, concentrated in lower-quality opaque borrowers)
        let miss_prob = if q < -0.8 { 0.14 } else { 0.015 };
        let dscr_is_missing = rng.next_f64() < miss_prob;
        let dscr_ratio = if dscr_is_missing { f64::NAN } else { dscr_raw };

        let dti_ratio =
            (0.40 - 0.10 * q + 0.09 * rng.next_standard_normal() + dti_shift).clamp(0.05, 0.98);
        let ltv_ratio = (0.76 - 0.11 * q + 0.12 * rng.next_standard_normal()).clamp(0.15, 1.15);
        // Calibrated around SBA 7(a) resolved mean loan ~$250,399 (exp(12.43) ~= 250,200)
        let log_loan_usd = (12.25 + 0.22 * q + 0.85 * rng.next_standard_normal()).clamp(9.2, 15.4);
        let business_age_yrs = (7.5 + 3.2 * q + 5.0 * rng.next_f64()).clamp(0.2, 35.0);
        let credit_util =
            (0.46 - 0.15 * q + 0.14 * rng.next_standard_normal() + util_shift).clamp(0.02, 0.99);
        let local_unemp_pct =
            (4.6 + 1.4 * rng.next_standard_normal() + unemp_shift).clamp(2.2, 12.5);

        // Structural default index (intercept calibrated below to exact SBA 7(a) 15.7629% mean PD)
        let mut eta = -0.0165 * (fico_sbss - 180.0) - 0.95 * (dscr_raw - 1.38)
            + 2.40 * (dti_ratio - 0.40)
            + 1.45 * (ltv_ratio - 0.76)
            - 0.24 * (log_loan_usd - 12.25)
            - 0.055 * (business_age_yrs - 10.0)
            + 1.70 * (credit_util - 0.46)
            + 0.12 * (local_unemp_pct - 4.6);
        if dscr_is_missing {
            // Opaque borrowers lacking cash-flow statements carry elevated default risk
            eta += 0.55;
        }

        raw_etas.push(eta);
        uniforms.push(rng.next_f64());
        data.extend_from_slice(&[
            fico_sbss,
            dscr_ratio,
            dti_ratio,
            ltv_ratio,
            log_loan_usd,
            business_age_yrs,
            credit_util,
            local_unemp_pct,
        ]);
    }

    let beta0 = match beta0_override {
        Some(b) => b,
        None => calibrate_intercept(&raw_etas, SBA_DEFAULT_RATE),
    };

    let mut y = Vec::with_capacity(n_obs);
    for (eta0, u) in raw_etas.into_iter().zip(uniforms) {
        let base_pd = sigmoid(beta0 + eta0).clamp(1e-6, 1.0 - 1e-6);
        let realized_pd = if is_oot_stressed {
            let inv_p = norm_ppf(base_pd)?;
            norm_cdf((inv_p - sqrt_rho * z_macro) / sqrt_1m_rho)?
        } else {
            base_pd
        };
        y.push(u8::from(u < realized_pd));
    }

    Ok((
        EmpiricalCohort {
            x: Matrix::from_vec(n_obs, p_feats, data)?,
            y,
        },
        beta0,
    ))
}

/// Bisection solver for logistic intercept matching a target expected default rate.
fn calibrate_intercept(raw_etas: &[f64], target_rate: f64) -> f64 {
    let mut lo = -12.0_f64;
    let mut hi = 4.0_f64;
    let inv_n = 1.0 / (raw_etas.len() as f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let mean_p = raw_etas.iter().map(|&e| sigmoid(mid + e)).sum::<f64>() * inv_n;
        if mean_p < target_rate {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn zone_label(z: TrafficLightZone) -> &'static str {
    match z {
        TrafficLightZone::Green => "Green",
        TrafficLightZone::Yellow => "Yellow",
        TrafficLightZone::Red => "Red",
    }
}

fn psi_band_label(b: PsiBand) -> &'static str {
    match b {
        PsiBand::Stable => "Stable",
        PsiBand::ModerateShift => "Moderate",
        PsiBand::SignificantShift => "Significant",
    }
}

fn tex_escape(s: &str) -> String {
    s.replace('_', "\\_")
}

fn print_latex_table_1(pop_auroc: f64, rows: &[Exp1ARow]) {
    println!();
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(
        r"\caption{{Monte Carlo Finite-Sample Performance: Logistic Regression and Exact DeLong AUROC ($R = {}$, $\beta_1 = -0.65$, $\beta_3 = -0.35$, $\beta_4 = 0$)}}",
        rows.first().map_or(0, |r| r.n_reps)
    );
    println!(r"\label{{tab:mc_logistic_auroc}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"Estimator & $N$ & Bias($\hat{{\beta}}_1$) & RMSE($\hat{{\beta}}_1$) & SE/SD & 95\% Cov & Size($\beta_4$) & Power($\beta_3$) \\"
    );
    println!(r"\midrule");
    for r in rows {
        println!(
            r"MLE ($\lambda=0$, Inv.\ Hess.) & {:>5} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} \\",
            r.n_obs,
            r.mle.bias_b1,
            r.mle.rmse_b1,
            r.mle.se_mc_ratio_b1,
            r.mle.cov95_b1,
            r.mle.size_b4,
            r.mle.power_b3
        );
        println!(
            r"L2 Ridge ($\lambda=1$, Sandwich) & {:>5} & {:+.4} & {:.4} & {:.3} & {:.3} & {:.3} & {:.3} \\",
            r.n_obs,
            r.ridge.bias_b1,
            r.ridge.rmse_b1,
            r.ridge.se_mc_ratio_b1,
            r.ridge.cov95_b1,
            r.ridge.size_b4,
            r.ridge.power_b3
        );
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Oracle Exact DeLong AUROC ($\mathrm{{AUROC}}^* = {:.6}$)}}}} \\",
        pop_auroc
    );
    println!(
        r"Sample $N$ & \multicolumn{{2}}{{r}}{{Bias($\widehat{{\mathrm{{AUROC}}}}$)}} & RMSE & \multicolumn{{2}}{{r}}{{DeLong 95\% Cov}} & \multicolumn{{2}}{{r}}{{Converged ($R_{{\text{{MLE}}}} / R_{{\text{{L2}}}}$)}} \\"
    );
    for r in rows {
        println!(
            r"{:>5} & \multicolumn{{2}}{{r}}{{{:+.5}}} & {:.5} & \multicolumn{{2}}{{r}}{{{:.3}}} & \multicolumn{{2}}{{r}}{{{} / {}}} \\",
            r.n_obs, r.auroc_bias, r.auroc_rmse, r.auroc_cov95, r.mle.n_ok, r.ridge.n_ok
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(
        r"\par\medskip\footnotesize\textit{{Notes:}} Correlated Gaussian design with $\mathrm{{Corr}}(x_1, x_2) = 0.40$, $\mathrm{{Corr}}(x_3, x_4) = -0.25$, $\beta_0 = -1.90$ ($\approx 15.8\%$ default rate). Nominal significance level $\alpha = 0.05$ for empirical size ($\beta_4 = 0$) and power ($\beta_3 = -0.35$). DeLong coverage uses exact $O(N \log N)$ structural-component variance around the analytical population $\mathrm{{AUROC}}^*$ evaluated via nested 64-point Gauss-Legendre quadrature."
    );
    println!(r"\end{{table}}");
}

fn print_latex_table_2(size_rows: &[Exp1BSizeRow], power_rows: &[Exp1BPowerRow], n_reps: usize) {
    println!();
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(
        r"\caption{{Monte Carlo Size and Power of Basel PD Backtests ($p_0 = 0.02$, nominal $\alpha = 0.05$, $R = {}$)}}",
        n_reps
    );
    println!(r"\label{{tab:mc_basel_backtest}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{rrrrr}}");
    println!(r"\toprule");
    println!(
        r"\multicolumn{{5}}{{l}}{{\textit{{Panel A: Empirical Size ($H_0: p_{{\text{{true}}}} = 0.02$)}}}} \\"
    );
    println!(r"$\rho$ & $n$ & Binomial & Vasicek Exact & Vasicek Asymp. \\");
    println!(r"\midrule");
    for r in size_rows {
        let vex = r
            .vasicek_exact_rej
            .map_or("---".to_string(), |v| format!("{v:.3}"));
        let vas = r
            .vasicek_asymp_rej
            .map_or("---".to_string(), |v| format!("{v:.3}"));
        println!(
            r"{:.2} & {:>5} & {:.3} & {} & {} \\",
            r.rho, r.n_obligors, r.binom_rej, vex, vas
        );
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{5}}{{l}}{{\textit{{Panel B: Empirical Power ($n = 1{{,}}000$, $\rho = 0.12$, $T = 5$ independent years)}}}} \\"
    );
    println!(
        r"$p_{{\text{{true}}}}$ & & 1-Yr Vasicek Exact & 5-Yr Tasche Finite-$n$ & 5-Yr Normal Transform \\"
    );
    println!(r"\midrule");
    for r in power_rows {
        println!(
            r"{:.3} & & {:.3} & {:.3} & {:.3} \\",
            r.p_true, r.single_vasicek_exact_rej, r.multi5_tasche_rej, r.multi5_norm_rej
        );
    }
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(
        r"\par\medskip\footnotesize\textit{{Notes:}} One-sided upper-tail rejection rates at $\alpha_{{\text{{yellow}}}} = 0.05$. At $\rho = 0$, the exact binomial test coincides with the $\rho \to 0^+$ limit of the Vasicek-binomial integral. Under correlated defaults ($\rho > 0$), ignoring systematic correlation inflates binomial rejection rates far above 0.05 as $n$ grows; finite-sample Vasicek integration preserves nominal size."
    );
    println!(r"\end{{table}}");
}

#[allow(clippy::too_many_arguments)]
fn print_latex_table_3(
    scorecard: &Scorecard,
    csis: &[creditscore_core::metrics::CsiResult],
    dev_val: &creditscore_core::metrics::ValidationSummary,
    oot_val: &creditscore_core::metrics::ValidationSummary,
    oot_boot: &creditscore_core::bootstrap::ScorecardBootstrapReport,
    psi_score: &creditscore_core::metrics::PsiResult,
    bt_report: &creditscore_core::backtest::PortfolioBacktestReport,
    grade_rhos: &[f64],
    grade_k_raw: &[f64],
    grade_k_net: &[f64],
    csi_sum: f64,
    actual_score_drift: f64,
) {
    println!();
    println!(r"\begin{{table}}[htbp]");
    println!(r"\centering");
    println!(
        r"\caption{{US SBA 7(a)-Calibrated Credit Scorecard, CSI Drift Attribution, and Basel SME IRB Capital Backtest}}"
    );
    println!(r"\label{{tab:sba_empirical_study}}");
    println!(r"\small");
    println!(r"\begin{{tabular}}{{lrrrrrrr}}");
    println!(r"\toprule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel A: Optimal Monotonic WoE Logistic Model ($\lambda = 1.0$, Sandwich SE) and OOT Feature Drift ($N_{{\text{{dev}}}} = 12{{,}}000$, $N_{{\text{{oot}}}} = 6{{,}}000$)}}}} \\"
    );
    println!(
        r"Feature & Bins & IV & $\hat{{\beta}}_j$ & SE (Sand.) & $p$-value & CSI & $\Delta\bar{{S}}_j$ (pts) \\"
    );
    println!(r"\midrule");
    for (j, (feat, csi)) in scorecard.features.iter().zip(csis.iter()).enumerate() {
        let se = scorecard.logistic_fit.std_errors[1 + j];
        let pval = scorecard.logistic_fit.p_values[1 + j];
        let n_bins_str = if feat.missing_bin.is_some() {
            format!("{}+M", feat.bins.len())
        } else {
            format!("{}", feat.bins.len())
        };
        println!(
            r"{} & {} & {:.4} & {:+.4} & {:.4} & {:.4} & {:.4} & {:+.2} \\",
            tex_escape(&feat.feature_name),
            n_bins_str,
            feat.iv,
            feat.beta,
            se,
            pval,
            csi.psi.psi,
            csi.expected_score_shift
        );
    }
    println!(r"\midrule");
    println!(
        r"\multicolumn{{8}}{{l}}{{Dev AUROC = {:.4} (KS = {:.4}, HL $\chi^2_{{{}}} = {:.2}$, $p = {:.3}$) $|$ OOT AUROC = {:.4} [95\% BCa: {:.4}, {:.4}]}} \\",
        dev_val.auroc.auroc,
        dev_val.ks.ks,
        dev_val.hosmer_lemeshow.df,
        dev_val.hosmer_lemeshow.statistic,
        dev_val.hosmer_lemeshow.p_value,
        oot_val.auroc.auroc,
        oot_boot.auroc.ci.lower,
        oot_boot.auroc.ci.upper
    );
    println!(
        r"\multicolumn{{8}}{{l}}{{OOT HL $\chi^2_{{{}}} = {:.2}$ ($p = {:.3}$), Brier = {:.4} $|$ Score PSI = {:.4} ({}) $|$ $\sum \Delta\bar{{S}}_j = {:+.2}$ vs.\ actual ${:+.2}$ pts}} \\",
        oot_val.hosmer_lemeshow.df,
        oot_val.hosmer_lemeshow.statistic,
        oot_val.hosmer_lemeshow.p_value,
        oot_val.brier.brier_score,
        psi_score.psi,
        psi_band_label(psi_score.band),
        csi_sum,
        actual_score_drift
    );
    println!(r"\midrule");
    println!(
        r"\multicolumn{{8}}{{l}}{{\textit{{Panel B: Out-of-Time Macro-Stressed Rating-Grade PD Backtest and Basel SME IRB Capital ($\mathrm{{LGD}} = 62.34\%$, $Z_{{\text{{macro}}}} = -0.85$)}}}} \\"
    );
    println!(
        r"Grade & $n_g$ & Pred.\ PD & Real.\ DR & Binom.\ $p$ & Vasicek $p$ (Zone) & $K_g^{{\text{{raw}}}}$ & $K_g^{{\text{{net}}}}$ \\"
    );
    println!(r"\midrule");
    for (idx, row) in bt_report.grades.iter().enumerate() {
        println!(
            r"{} & {:>4} & {:.2}\% & {:.2}\% & {:.4} & {:.4} ({}) & {:.2}\% & {:.2}\% \\",
            tex_escape(&row.grade_id),
            row.binomial.n_obligors,
            100.0 * row.binomial.forecast_pd,
            100.0 * row.binomial.observed_dr,
            row.binomial.p_value_upper,
            row.vasicek.p_value_exact_upper,
            zone_label(row.vasicek.zone),
            100.0 * grade_k_raw[idx],
            100.0 * grade_k_net[idx]
        );
    }
    let avg_rho = grade_rhos.iter().sum::<f64>() / (grade_rhos.len().max(1) as f64);
    println!(r"\bottomrule");
    println!(r"\end{{tabular}}");
    println!(
        r"\par\medskip\footnotesize\textit{{Notes:}} Loan-level data are deterministically simulated (seed 20261229) calibrated to verified US SBA 7(a) aggregates in \texttt{{docs/DATA\_PROVENANCE.md}} (1,400,048 resolved loans, 15.76\% default rate, 62.34\% gross charge-off LGD, 73.77\% mean SBA guarantee). ``+M'' denotes a dedicated missing-value bin for opaque borrowers lacking DSCR. $K_g^{{\text{{raw}}}}$ is the 99.9\% Basel SME IRB unexpected-loss capital charge (annual sales EUR 10M, mean $\rho_g = {:.4}$); $K_g^{{\text{{net}}}} = (1 - 0.7377) K_g^{{\text{{raw}}}}$ is retained bank capital net of the SBA guarantee. OOT cohort adds macro shifts and systematic factor $Z_{{\text{{macro}}}} = -0.85$.",
        avg_rho
    );
    println!(r"\end{{table}}");
}

fn main() -> Result<()> {
    let t_start = Instant::now();
    println!("=========================================================================");
    println!("creditscore-rs | Deepening Pass 3: PhD Replication & Monte Carlo Study");
    println!(
        "Threads: {} | Pure base Rust (std only, zero external crates)",
        worker_threads()
    );
    println!("=========================================================================");

    // ---- Part I, Experiment 1A ----
    let t1a = Instant::now();
    let sample_sizes = [500usize, 2_000, 10_000];
    let n_reps_1a = 400usize;
    let (pop_auroc, exp1a) = run_experiment_1a(&sample_sizes, n_reps_1a)?;
    println!(
        "\n[Part I-1A] Logistic MLE vs. L2 Ridge Sandwich & Exact DeLong AUROC ({:.2}s)",
        t1a.elapsed().as_secs_f64()
    );
    println!("Population oracle AUROC* = {pop_auroc:.6}");
    print_latex_table_1(pop_auroc, &exp1a);

    // ---- Part I, Experiment 1B ----
    let t1b = Instant::now();
    let n_reps_1b = 1_000usize;
    let (size_rows, power_rows) = run_experiment_1b(n_reps_1b)?;
    println!(
        "\n[Part I-1B] Basel Binomial vs. Exact/Asymptotic/Multi-Period Vasicek ({:.2}s)",
        t1b.elapsed().as_secs_f64()
    );
    print_latex_table_2(&size_rows, &power_rows, n_reps_1b);

    // ---- Part I, Experiment 1C ----
    let t1c = Instant::now();
    let n_reps_1c = 400usize;
    let exp1c = run_experiment_1c(n_reps_1c)?;
    println!(
        "\n[Part I-1C] Hosmer-Lemeshow Chi-Squared Calibration Size & Power (R = {n_reps_1c}, {:.2}s)",
        t1c.elapsed().as_secs_f64()
    );
    println!(
        "{:<16} {:>7} {:>14} {:>15} {:>12}",
        "DGP", "N", "In-Sample(df=8)", "Out-of-Smp(10)", "Mean Brier"
    );
    for r in &exp1c {
        let dgp = if r.misspecified {
            "H1: +0.35*x1^2"
        } else {
            "H0: Linear logit"
        };
        println!(
            "{:<16} {:>7} {:>14.3} {:>15.3} {:>12.5}",
            dgp, r.n_obs, r.in_sample_rej, r.out_of_sample_rej, r.mean_brier_oos
        );
    }

    // ---- Part II: Worked SBA 7(a)-Calibrated Empirical Policy Exercise ----
    let t2 = Instant::now();
    let feature_names = vec![
        "fico_sbss".to_string(),
        "dscr_ratio".to_string(),
        "dti_ratio".to_string(),
        "ltv_ratio".to_string(),
        "log_loan_usd".to_string(),
        "business_age_yrs".to_string(),
        "credit_util".to_string(),
        "local_unemp_pct".to_string(),
    ];

    let (dev, beta0_cal) = simulate_sba_cohort(20_261_229, 12_000, false, None)?;
    let (oot, _) = simulate_sba_cohort(20_261_230, 6_000, true, Some(beta0_cal))?;

    let bin_cfg = BinningConfig {
        min_bins: 2,
        max_bins: 6,
        min_bin_size: 0.05,
        monotonic_trend: MonotonicTrend::Auto,
        woe_convention: WoeConvention::GoodOverBad,
        missing_fallback_zero: true,
        ..Default::default()
    };
    let log_cfg = LogisticConfig {
        l2_lambda: 1.0,
        fit_intercept: true,
        covariance_type: CovarianceType::Sandwich,
        ..Default::default()
    };
    let pdo_cfg = PdoConfig {
        target_score: 600.0,
        target_odds: 50.0,
        pdo: 20.0,
        allocation: PointAllocation::BasePlusAttributes,
    };

    let scorecard =
        Scorecard::fit_pipeline(&feature_names, &dev.x, &dev.y, &bin_cfg, &log_cfg, pdo_cfg)?;

    let dev_scores = scorecard.score_exact(&dev.x)?;
    let oot_scores = scorecard.score_exact(&oot.x)?;
    let dev_pds = scorecard.predict_pd(&dev.x)?;
    let oot_pds = scorecard.predict_pd(&oot.x)?;

    let dev_val = validate_predictions(
        &dev_pds,
        &dev.y,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
        0.95,
    )?;
    let oot_val = validate_predictions(
        &oot_pds,
        &oot.y,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::OutOfSample,
        0.95,
    )?;

    let oot_boot = bootstrap_validation_metrics(
        &oot_pds,
        &oot.y,
        Some(&dev_pds),
        &BootstrapConfig {
            n_replicates: 300,
            confidence_level: 0.95,
            seed: 42,
            strategy: BootstrapStrategy::Stratified,
            ci_method: CiMethod::BCa,
            hl_sample_mode: HlSampleMode::OutOfSample,
            ..Default::default()
        },
    )?;

    let psi_zh = PsiZeroHandling::ClipFloor {
        eps: 1e-4,
        renormalize: false,
    };
    let psi_score = psi_from_scores(&dev_scores, &oot_scores, 10, None, psi_zh)?;
    let csis = csi_for_scorecard(&scorecard, &dev.x, &oot.x, psi_zh)?;

    let dev_mean_score = dev_scores.iter().sum::<f64>() / (dev_scores.len() as f64);
    let oot_mean_score = oot_scores.iter().sum::<f64>() / (oot_scores.len() as f64);
    let actual_score_drift = oot_mean_score - dev_mean_score;
    let csi_sum: f64 = csis.iter().map(|c| c.expected_score_shift).sum();

    // Partition OOT cohort into 5 score quintile rating grades (Grade A = safest, E = riskiest)
    let mut order: Vec<usize> = (0..oot.y.len()).collect();
    order.sort_by(|&a, &b| oot_scores[b].total_cmp(&oot_scores[a]));
    let n_grades = 5usize;
    let grade_names = ["A (Low)", "B", "C", "D", "E (High)"];
    let sme_corr = BaselCorrelation::SmeIrb {
        annual_sales_meur: 10.0,
    };
    let tl_cfg = TrafficLightConfig::default();

    let mut grade_inputs = Vec::with_capacity(n_grades);
    let mut grade_rhos = Vec::with_capacity(n_grades);
    let mut grade_k_raw = Vec::with_capacity(n_grades);
    let mut grade_k_net = Vec::with_capacity(n_grades);

    for (g, &gname) in grade_names.iter().enumerate() {
        let start = g * oot.y.len() / n_grades;
        let end = (g + 1) * oot.y.len() / n_grades;
        let slice = &order[start..end];
        let n_g = slice.len();
        let d_g: usize = slice.iter().map(|&i| usize::from(oot.y[i])).sum();
        let mean_pd_g: f64 = slice.iter().map(|&i| oot_pds[i]).sum::<f64>() / (n_g as f64);
        let rho_g = sme_corr.evaluate(mean_pd_g)?;
        let k_raw = basel_irb_capital(mean_pd_g, rho_g, SBA_LGD_GROSS)?;
        let k_net = (1.0 - SBA_GUARANTEE_SHARE) * k_raw;

        grade_inputs.push(GradeBacktestInput {
            grade_id: gname.to_string(),
            n_obligors: n_g,
            n_defaults: d_g,
            forecast_pd: mean_pd_g,
        });
        grade_rhos.push(rho_g);
        grade_k_raw.push(k_raw);
        grade_k_net.push(k_net);
    }

    let bt_report = portfolio_backtest(&grade_inputs, sme_corr, &tl_cfg)?;
    let dev_dr = dev.y.iter().map(|&v| f64::from(v)).sum::<f64>() / (dev.y.len() as f64);
    let oot_dr = oot.y.iter().map(|&v| f64::from(v)).sum::<f64>() / (oot.y.len() as f64);

    println!(
        "\n[Part II] SBA 7(a)-Calibrated Empirical Policy Study ({:.2}s)",
        t2.elapsed().as_secs_f64()
    );
    println!(
        "Dev default rate: {:.4}% (target SBA 7(a): {:.4}%) | Stressed OOT default rate: {:.4}%",
        100.0 * dev_dr,
        100.0 * SBA_DEFAULT_RATE,
        100.0 * oot_dr
    );
    println!(
        "OOT BCa bootstrap (B=300): AUROC={:.4} [{:.4}, {:.4}] | Gini={:.4} [{:.4}, {:.4}] | KS={:.4} [{:.4}, {:.4}]",
        oot_boot.auroc.point_estimate,
        oot_boot.auroc.ci.lower,
        oot_boot.auroc.ci.upper,
        oot_boot.gini.point_estimate,
        oot_boot.gini.ci.lower,
        oot_boot.gini.ci.upper,
        oot_boot.ks.point_estimate,
        oot_boot.ks.ci.lower,
        oot_boot.ks.ci.upper,
    );
    print_latex_table_3(
        &scorecard,
        &csis,
        &dev_val,
        &oot_val,
        &oot_boot,
        &psi_score,
        &bt_report,
        &grade_rhos,
        &grade_k_raw,
        &grade_k_net,
        csi_sum,
        actual_score_drift,
    );

    // ---- Self-Verification Mathematical Invariants ----
    let check = |cond: bool, msg: &str| -> Result<()> {
        if !cond {
            return Err(CreditscoreError::InvalidParameter {
                name: "self_verification".to_string(),
                detail: msg.to_string(),
            });
        }
        Ok(())
    };

    check(
        exp1a[0].mle.rmse_b1 > exp1a[1].mle.rmse_b1 && exp1a[1].mle.rmse_b1 > exp1a[2].mle.rmse_b1,
        "MLE RMSE must strictly decrease across N = 500 -> 2000 -> 10000",
    )?;
    check(
        (0.90..=0.99).contains(&exp1a[2].mle.cov95_b1),
        "MLE 95% Wald CI coverage at N = 10,000 must lie in [0.90, 0.99]",
    )?;
    check(
        (0.90..=0.99).contains(&exp1a[2].auroc_cov95),
        "DeLong 95% AUROC CI coverage at N = 10,000 must lie in [0.90, 0.99]",
    )?;

    let r_12_5000 = size_rows
        .iter()
        .find(|r| (r.rho - 0.12).abs() < 1e-12 && r.n_obligors == 5_000)
        .ok_or_else(|| CreditscoreError::InvalidParameter {
            name: "size_rows".to_string(),
            detail: "missing rho=0.12, n=5000 cell".to_string(),
        })?;
    let vex_size =
        r_12_5000
            .vasicek_exact_rej
            .ok_or_else(|| CreditscoreError::InvalidParameter {
                name: "vasicek_exact_rej".to_string(),
                detail: "missing exact Vasicek size at rho=0.12, n=5000".to_string(),
            })?;
    check(
        r_12_5000.binom_rej > 0.20,
        "Naive binomial size under rho=0.12, n=5000 must exceed 0.20",
    )?;
    check(
        (0.025..=0.085).contains(&vex_size),
        "Exact Vasicek size under rho=0.12, n=5000 must lie in [0.025, 0.085]",
    )?;

    let csi_err = (csi_sum - actual_score_drift).abs();
    check(
        csi_err < 1e-10,
        &format!("CSI exact score-shift identity failed: |diff| = {csi_err:.3e}"),
    )?;

    println!("\n=========================================================================");
    println!("SELF-VERIFICATION PASSED:");
    println!(
        "  - MLE RMSE monotonic decrease: {:.4} -> {:.4} -> {:.4}",
        exp1a[0].mle.rmse_b1, exp1a[1].mle.rmse_b1, exp1a[2].mle.rmse_b1
    );
    println!(
        "  - N=10,000 95% coverage: MLE Wald = {:.3}, DeLong AUROC = {:.3}",
        exp1a[2].mle.cov95_b1, exp1a[2].auroc_cov95
    );
    println!(
        "  - rho=0.12, n=5,000 size: Binomial = {:.3} (> 0.20), Exact Vasicek = {:.3} (in [0.025, 0.085])",
        r_12_5000.binom_rej, vex_size
    );
    println!("  - CSI exact shift identity: |sum(dS_j) - (S_oot - S_dev)| = {csi_err:.3e}");
    println!(
        "Total elapsed time: {:.2}s",
        t_start.elapsed().as_secs_f64()
    );
    println!("=========================================================================");

    Ok(())
}
