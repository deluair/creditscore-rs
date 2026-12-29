//! Basel PD calibration backtesting: exact binomial test, Clopper-Pearson intervals,
//! exact finite-sample & asymptotic Vasicek single-factor correlated default tests,
//! Basel II/III IRB asset correlation curves, and Tasche (2008) multi-period tests.
//!
//! Reference: `docs/MATH_SPEC.md` §5; BCBS WP14 (2005); Tasche (2008); Vasicek (2002); BCBS (2006).

use std::sync::OnceLock;

use crate::error::{CreditscoreError, Result};
use crate::linalg::{kahan_sum, neumaier_add};
use crate::special::{
    beta_ppf, chi2_sf, gauss_legendre, norm_cdf, norm_pdf, norm_ppf, norm_sf, reg_beta_i,
};

/// Cached 32-point Gauss-Legendre nodes and weights (computed once per process).
fn gl32_nodes_weights() -> Result<&'static (Vec<f64>, Vec<f64>)> {
    static GL32: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    if let Some(cached) = GL32.get() {
        return Ok(cached);
    }
    let computed = gauss_legendre(32)?;
    Ok(GL32.get_or_init(|| computed))
}

/// Asset correlation specification $\rho \in (0, 1)$ for Vasicek single-factor backtesting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BaselCorrelation {
    /// Fixed constant asset correlation $\rho \in (0, 1)$.
    Fixed(f64),
    /// Basel II/III IRB Corporate curve ($\rho \in [0.12, 0.24]$).
    CorporateIrb,
    /// Basel II/III IRB SME firm-size-adjusted curve (`annual_sales_meur` clamped to $[5, 50]$ million EUR).
    SmeIrb {
        /// Borrower annual consolidated sales in millions of EUR.
        annual_sales_meur: f64,
    },
    /// Basel II/III IRB Other Retail curve ($\rho \in [0.03, 0.16]$).
    RetailOtherIrb,
    /// Basel II/III IRB Residential Mortgage ($\rho = 0.15$).
    ResidentialMortgage,
    /// Basel II/III IRB Qualifying Revolving Retail Exposure ($\rho = 0.04$).
    QualifyingRevolving,
}

impl BaselCorrelation {
    /// Evaluate asset correlation $\rho(p) \in (0, 1)$ for a given forecast probability of default $p \in (0, 1)$.
    pub fn evaluate(&self, pd: f64) -> Result<f64> {
        if !pd.is_finite() || pd <= 0.0 || pd >= 1.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "pd".to_string(),
                detail: format!("forecast PD ({pd}) must be finite and in (0, 1)"),
            });
        }
        match *self {
            Self::Fixed(rho) => {
                if !rho.is_finite() || rho <= 0.0 || rho >= 1.0 {
                    return Err(CreditscoreError::InvalidParameter {
                        name: "rho".to_string(),
                        detail: format!("asset correlation ({rho}) must be finite and in (0, 1)"),
                    });
                }
                Ok(rho)
            }
            Self::CorporateIrb => {
                let w = (1.0 - (-50.0 * pd).exp()) / (1.0 - (-50.0_f64).exp());
                Ok(0.12 * w + 0.24 * (1.0 - w))
            }
            Self::SmeIrb { annual_sales_meur } => {
                if !annual_sales_meur.is_finite() {
                    return Err(CreditscoreError::NonFiniteValue {
                        context: "BaselCorrelation::SmeIrb::annual_sales_meur".to_string(),
                    });
                }
                let base = Self::CorporateIrb.evaluate(pd)?;
                let s = annual_sales_meur.clamp(5.0, 50.0);
                let size_adj = 0.04 * (1.0 - (s - 5.0) / 45.0);
                Ok(base - size_adj)
            }
            Self::RetailOtherIrb => {
                let w = (1.0 - (-35.0 * pd).exp()) / (1.0 - (-35.0_f64).exp());
                Ok(0.03 * w + 0.16 * (1.0 - w))
            }
            Self::ResidentialMortgage => Ok(0.15),
            Self::QualifyingRevolving => Ok(0.04),
        }
    }
}

/// Basel traffic-light significance levels and interval confidence configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrafficLightConfig {
    /// Upper-tail significance threshold entering Yellow zone (default `0.05`).
    pub alpha_yellow: f64,
    /// Upper-tail significance threshold entering Red zone (default `0.001`).
    pub alpha_red: f64,
    /// Two-sided confidence level for Clopper-Pearson intervals (default `0.95`).
    pub ci_level: f64,
}

impl Default for TrafficLightConfig {
    fn default() -> Self {
        Self {
            alpha_yellow: 0.05,
            alpha_red: 0.001,
            ci_level: 0.95,
        }
    }
}

/// Basel PD backtesting traffic-light zone (BCBS WP14, 2005; Tasche, 2008).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrafficLightZone {
    /// Upper-tail $p \ge \alpha_{\text{yellow}}$: forecast PD not rejected.
    Green,
    /// $\alpha_{\text{red}} \le p < \alpha_{\text{yellow}}$: warning zone; monitor or investigate.
    Yellow,
    /// $p < \alpha_{\text{red}}$: strong evidence of PD underestimation.
    Red,
}

/// Result of an exact independent-defaults binomial PD backtest.
#[derive(Debug, Clone, PartialEq)]
pub struct BinomialBacktestResult {
    /// Number of obligors $n$.
    pub n_obligors: usize,
    /// Observed defaults $d$.
    pub n_defaults: usize,
    /// Assigned forecast PD $p$.
    pub forecast_pd: f64,
    /// Realized default rate $\hat{p} = d / n$.
    pub observed_dr: f64,
    /// Exact upper-tail $p$-value $\mathbb{P}(D \ge d \mid n, p)$.
    pub p_value_upper: f64,
    /// Exact lower-tail $p$-value $\mathbb{P}(D \le d \mid n, p)$.
    pub p_value_lower: f64,
    /// Central two-sided exact $p$-value $\min(1, 2\min(p_{\text{lower}}, p_{\text{upper}}))$.
    pub p_value_two_sided: f64,
    /// Normal approximation $z = (d - np)/\sqrt{np(1-p)}$.
    pub normal_z: f64,
    /// Normal approximation upper-tail $p$-value $1 - \Phi(z)$.
    pub normal_p_upper: f64,
    /// Exact Clopper-Pearson lower confidence bound for true PD.
    pub clopper_pearson_lower: f64,
    /// Exact Clopper-Pearson upper confidence bound for true PD.
    pub clopper_pearson_upper: f64,
    /// Minimum default count triggering Yellow zone (`None` if unreachable).
    pub critical_defaults_yellow: Option<usize>,
    /// Minimum default count triggering Red zone (`None` if unreachable).
    pub critical_defaults_red: Option<usize>,
    /// Traffic-light classification based on `p_value_upper`.
    pub zone: TrafficLightZone,
}

/// Result of a Vasicek single-factor correlated default PD backtest.
#[derive(Debug, Clone, PartialEq)]
pub struct VasicekBacktestResult {
    /// Number of obligors $n$.
    pub n_obligors: usize,
    /// Observed defaults $d$.
    pub n_defaults: usize,
    /// Assigned forecast PD $p$.
    pub forecast_pd: f64,
    /// Realized default rate $\hat{p} = d / n$.
    pub observed_dr: f64,
    /// Asset correlation $\rho \in (0, 1)$ used.
    pub asset_correlation: f64,
    /// Exact finite-sample Gaussian-copula mixture upper-tail $p$-value $\int I_{p(z)}(d, n-d+1)\phi(z)\,dz$.
    pub p_value_exact_upper: f64,
    /// Asymptotic LHP ($n \to \infty$) closed-form Vasicek upper-tail $p$-value (`None` if $d = 0$ or $d = n$).
    pub p_value_asymptotic_upper: Option<f64>,
    /// Worst-case default rate quantile $q_{1 - \alpha_{\text{yellow}}}(p, \rho)$.
    pub worst_case_dr_yellow: f64,
    /// Worst-case default rate quantile $q_{1 - \alpha_{\text{red}}}(p, \rho)$.
    pub worst_case_dr_red: f64,
    /// Implied systematic normal factor realization $\hat{z}$ (when $0 < d < n$).
    pub implied_factor_z: Option<f64>,
    /// Traffic-light classification based on `p_value_exact_upper`.
    pub zone: TrafficLightZone,
}

/// Single annual observation period for multi-period correlated backtesting.
#[derive(Debug, Clone, PartialEq)]
pub struct PeriodObservation {
    /// Human-readable period identifier (e.g., `"2022"`).
    pub period_label: String,
    /// Number of obligors $n_t$ at start of period $t$.
    pub n_obligors: usize,
    /// Realized defaults $d_t$ during period $t$.
    pub n_defaults: usize,
    /// Forecast PD $p_t \in (0, 1)$ for period $t$.
    pub forecast_pd: f64,
}

/// Multi-period Vasicek correlated backtest result across $T$ independent periods (Tasche, 2008, §3.3).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPeriodVasicekResult {
    /// Number of observation periods $T$.
    pub n_periods: usize,
    /// Constant intra-period asset correlation $\rho$.
    pub asset_correlation: f64,
    /// Simple time-average forecast PD $\frac{1}{T}\sum p_t$.
    pub mean_forecast_pd: f64,
    /// Simple time-average realized default rate $\frac{1}{T}\sum \hat{p}_t$.
    pub mean_observed_dr: f64,
    /// Mean implied systematic factor $\bar{Z}_T$.
    pub mean_implied_z: f64,
    /// Normal-transform upper-tail statistic $-\sqrt{T}\,\bar{Z}_T$.
    pub z_normal_transform: f64,
    /// Upper-tail $p$-value from the normal-transform test.
    pub p_value_normal_transform: f64,
    /// Tasche (2008) finite-$n$ bivariate-normal variance test statistic $Z_{\text{Tasche}}$.
    pub z_tasche_finite_n: f64,
    /// Upper-tail $p$-value from the Tasche finite-$n$ test.
    pub p_value_tasche_finite_n: f64,
    /// Traffic-light classification based on `p_value_tasche_finite_n`.
    pub zone: TrafficLightZone,
}

/// Per-grade input row for portfolio-wide PD backtesting.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeBacktestInput {
    /// Rating grade label (e.g., `"BB"`, `"Decile 1"`).
    pub grade_id: String,
    /// Number of obligors $n_g$.
    pub n_obligors: usize,
    /// Realized defaults $d_g$.
    pub n_defaults: usize,
    /// Forecast PD $p_g \in (0, 1)$.
    pub forecast_pd: f64,
}

/// Combined binomial and Vasicek backtest results for one rating grade.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeBacktestRow {
    /// Rating grade label.
    pub grade_id: String,
    /// Independent-defaults exact binomial backtest result.
    pub binomial: BinomialBacktestResult,
    /// Correlated-defaults Vasicek backtest result.
    pub vasicek: VasicekBacktestResult,
}

/// Multi-grade portfolio backtest summary across all rating grades.
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioBacktestReport {
    /// Grade-by-grade binomial and Vasicek results.
    pub grades: Vec<GradeBacktestRow>,
    /// Multi-grade independent Pearson calibration $\chi^2_G = \sum_g \frac{(d_g - n_g p_g)^2}{n_g p_g (1 - p_g)}$.
    pub aggregate_chi2: f64,
    /// Degrees of freedom $G$ (out-of-sample external calibration).
    pub aggregate_df: usize,
    /// Upper-tail $\chi^2_G$ $p$-value.
    pub aggregate_p_value: f64,
    /// Total portfolio obligors $\sum n_g$.
    pub total_obligors: usize,
    /// Total portfolio realized defaults $\sum d_g$.
    pub total_defaults: usize,
    /// Exposure-weighted portfolio forecast PD $\frac{\sum n_g p_g}{\sum n_g}$.
    pub portfolio_forecast_pd: f64,
    /// Realized portfolio default rate $\frac{\sum d_g}{\sum n_g}$.
    pub portfolio_observed_dr: f64,
}

fn validate_traffic_light(config: &TrafficLightConfig) -> Result<()> {
    if !config.alpha_red.is_finite()
        || !config.alpha_yellow.is_finite()
        || !config.ci_level.is_finite()
    {
        return Err(CreditscoreError::NonFiniteValue {
            context: "TrafficLightConfig".to_string(),
        });
    }
    if config.alpha_red <= 0.0
        || config.alpha_yellow >= 1.0
        || config.alpha_red >= config.alpha_yellow
    {
        return Err(CreditscoreError::InvalidParameter {
            name: "alpha_red,alpha_yellow".to_string(),
            detail: format!(
                "require 0 < alpha_red ({}) < alpha_yellow ({}) < 1",
                config.alpha_red, config.alpha_yellow
            ),
        });
    }
    if config.ci_level <= 0.0 || config.ci_level >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "ci_level".to_string(),
            detail: format!("must be in (0, 1), got {}", config.ci_level),
        });
    }
    Ok(())
}

fn classify_zone(p_upper: f64, config: &TrafficLightConfig) -> TrafficLightZone {
    if p_upper < config.alpha_red {
        TrafficLightZone::Red
    } else if p_upper < config.alpha_yellow {
        TrafficLightZone::Yellow
    } else {
        TrafficLightZone::Green
    }
}

fn validate_grade_inputs(n_obligors: usize, n_defaults: usize, forecast_pd: f64) -> Result<()> {
    if n_obligors == 0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "n_obligors".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    if n_defaults > n_obligors {
        return Err(CreditscoreError::InvalidParameter {
            name: "n_defaults".to_string(),
            detail: format!("n_defaults ({n_defaults}) exceeds n_obligors ({n_obligors})"),
        });
    }
    if !forecast_pd.is_finite() || forecast_pd <= 0.0 || forecast_pd >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "forecast_pd".to_string(),
            detail: format!("must be finite and in (0, 1), got {forecast_pd}"),
        });
    }
    Ok(())
}

/// Binary search for smallest $k \in \{1, \dots, n\}$ such that $\mathbb{P}(D \ge k \mid n, p) \le \alpha$.
fn critical_binomial_defaults(n: usize, p: f64, alpha: f64) -> Result<Option<usize>> {
    // Check if even k = n does not achieve <= alpha.
    let p_all = reg_beta_i(p, n as f64, 1.0)?;
    if p_all > alpha {
        return Ok(None);
    }
    let mut lo = 1usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let tail = reg_beta_i(p, mid as f64, (n - mid + 1) as f64)?;
        if tail <= alpha {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(Some(lo))
}

/// Run an exact binomial PD backtest for a single rating grade.
pub fn binomial_backtest(
    n_obligors: usize,
    n_defaults: usize,
    forecast_pd: f64,
    config: &TrafficLightConfig,
) -> Result<BinomialBacktestResult> {
    validate_grade_inputs(n_obligors, n_defaults, forecast_pd)?;
    validate_traffic_light(config)?;

    let nf = n_obligors as f64;
    let df = n_defaults as f64;
    let observed_dr = df / nf;

    let p_value_upper = if n_defaults == 0 {
        1.0
    } else {
        reg_beta_i(forecast_pd, df, (n_obligors - n_defaults + 1) as f64)?
    };
    let p_value_lower = if n_defaults == n_obligors {
        1.0
    } else {
        reg_beta_i(
            1.0 - forecast_pd,
            (n_obligors - n_defaults) as f64,
            df + 1.0,
        )?
    };
    let p_value_two_sided = (2.0 * p_value_upper.min(p_value_lower)).min(1.0);

    let normal_z = (df - nf * forecast_pd) / (nf * forecast_pd * (1.0 - forecast_pd)).sqrt();
    let normal_p_upper = norm_sf(normal_z)?;

    let alpha_ci = 1.0 - config.ci_level;
    let clopper_pearson_lower = if n_defaults == 0 {
        0.0
    } else {
        beta_ppf(0.5 * alpha_ci, df, (n_obligors - n_defaults + 1) as f64)?
    };
    let clopper_pearson_upper = if n_defaults == n_obligors {
        1.0
    } else {
        // Use beta symmetry directly: I^{-1}_{1 - alpha/2}(d+1, n-d) = 1 - I^{-1}_{alpha/2}(n-d, d+1),
        // avoiding cancellation in 1.0 - 0.5 * alpha_ci for high confidence levels.
        1.0 - beta_ppf(0.5 * alpha_ci, (n_obligors - n_defaults) as f64, df + 1.0)?
    };

    let critical_defaults_yellow =
        critical_binomial_defaults(n_obligors, forecast_pd, config.alpha_yellow)?;
    let critical_defaults_red =
        critical_binomial_defaults(n_obligors, forecast_pd, config.alpha_red)?;
    let zone = classify_zone(p_value_upper, config);

    Ok(BinomialBacktestResult {
        n_obligors,
        n_defaults,
        forecast_pd,
        observed_dr,
        p_value_upper,
        p_value_lower,
        p_value_two_sided,
        normal_z,
        normal_p_upper,
        clopper_pearson_lower,
        clopper_pearson_upper,
        critical_defaults_yellow,
        critical_defaults_red,
        zone,
    })
}

/// Composite 32-point Gauss-Legendre integral of `f` over `[a, b]` using `panels` equal sub-panels
/// with zero heap allocations.
fn composite_gl32<F>(
    a: f64,
    b: f64,
    panels: usize,
    nodes: &[f64],
    weights: &[f64],
    f: &F,
) -> Result<f64>
where
    F: Fn(f64) -> Result<f64>,
{
    if b <= a {
        return Ok(0.0);
    }
    let h = (b - a) / (panels as f64);
    let half_h = 0.5 * h;
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for p_idx in 0..panels {
        let mid = a + ((p_idx as f64) + 0.5) * h;
        for (&xi, &wi) in nodes.iter().zip(weights.iter()) {
            let z = mid + half_h * xi;
            neumaier_add(&mut sum, &mut comp, half_h * wi * f(z)?);
        }
    }
    Ok(sum + comp)
}

/// Evaluate exact Vasicek conditional upper tail $I_{p(z)}(d, n - d + 1)$.
fn vasicek_cond_tail(
    z: f64,
    z_p: f64,
    sqrt_rho: f64,
    sqrt_1m_rho: f64,
    d: f64,
    n_minus_d_plus_1: f64,
) -> Result<f64> {
    let arg = (z_p - sqrt_rho * z) / sqrt_1m_rho;
    let pz = norm_cdf(arg)?;
    if pz <= 0.0 {
        return Ok(0.0);
    }
    if pz >= 1.0 {
        return Ok(1.0);
    }
    reg_beta_i(pz, d, n_minus_d_plus_1)
}

/// Run an exact finite-sample and asymptotic Vasicek single-factor correlated PD backtest.
pub fn vasicek_backtest(
    n_obligors: usize,
    n_defaults: usize,
    forecast_pd: f64,
    correlation: BaselCorrelation,
    config: &TrafficLightConfig,
) -> Result<VasicekBacktestResult> {
    validate_grade_inputs(n_obligors, n_defaults, forecast_pd)?;
    validate_traffic_light(config)?;

    let rho = correlation.evaluate(forecast_pd)?;
    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (1.0 - rho).sqrt();
    let z_p = norm_ppf(forecast_pd)?;

    let nf = n_obligors as f64;
    let df = n_defaults as f64;
    let observed_dr = df / nf;

    // Exact finite-sample Vasicek-Binomial integral via transition-bracketed adaptive Gauss-Legendre.
    let p_value_exact_upper = if n_defaults == 0 {
        1.0
    } else {
        let a_beta = df;
        let b_beta = (n_obligors - n_defaults + 1) as f64;

        let p_hat_star = ((df - 0.5) / nf).clamp(1e-12, 1.0 - 1e-12);
        let z_hat_star = norm_ppf(p_hat_star)?;
        let z_star = (z_p - sqrt_1m_rho * z_hat_star) / sqrt_rho;
        let pdf_z_hat = norm_pdf(z_hat_star).max(1e-300);
        let sigma_z =
            (sqrt_1m_rho / sqrt_rho) * (p_hat_star * (1.0 - p_hat_star) / nf).sqrt() / pdf_z_hat;

        let half_width = if n_obligors <= 100 || n_defaults == 1 || n_defaults == n_obligors {
            10.0_f64.max(10.0 * sigma_z)
        } else {
            (10.0 * sigma_z).max(1e-4)
        };

        let mut a = (z_star - half_width).clamp(-37.0, 37.0);
        let mut b = (z_star + half_width).clamp(-37.0, 37.0);
        if b <= a {
            a = -10.0;
            b = 10.0;
        }

        // Expand left endpoint `a` until 1 - I_{p(a)} <= 1e-15 (or Phi(a) underflows).
        let mut step_left = half_width.max(0.25);
        let mut tail_a = vasicek_cond_tail(a, z_p, sqrt_rho, sqrt_1m_rho, a_beta, b_beta)?;
        while a > -37.0 && 1.0 - tail_a > 1e-15 && norm_cdf(a)? > 1e-300 {
            a = (a - step_left).max(-37.0);
            step_left *= 2.0;
            tail_a = vasicek_cond_tail(a, z_p, sqrt_rho, sqrt_1m_rho, a_beta, b_beta)?;
        }

        // Expand right endpoint `b` until I_{p(b)} <= 1e-15 (or 1 - Phi(b) underflows).
        let mut step_right = half_width.max(0.25);
        while b < 37.0 {
            let tail_b = vasicek_cond_tail(b, z_p, sqrt_rho, sqrt_1m_rho, a_beta, b_beta)?;
            if tail_b <= 1e-15 || norm_sf(b)? <= 1e-300 {
                break;
            }
            b = (b + step_right).min(37.0);
            step_right *= 2.0;
        }

        // Exact left-tail contribution: matches Phi(a) to < 1e-15 whenever tail_a == 1,
        // and avoids spurious norm_cdf(-12) overshoot if the crossover lies far below -12.
        let left_tail = norm_cdf(a)? * tail_a;
        let (gl_nodes, gl_weights) = gl32_nodes_weights()?;
        let integrand = |z: f64| -> Result<f64> {
            let cond = vasicek_cond_tail(z, z_p, sqrt_rho, sqrt_1m_rho, a_beta, b_beta)?;
            Ok(cond * norm_pdf(z))
        };

        let mut prev_mid = composite_gl32(a, b, 2, gl_nodes, gl_weights, &integrand)?;
        let mut panels = 4usize;
        let mut mid = prev_mid;
        while panels <= 256 {
            mid = composite_gl32(a, b, panels, gl_nodes, gl_weights, &integrand)?;
            let scale = (left_tail + mid).max(1e-15);
            if (mid - prev_mid).abs() <= 1e-13 * scale {
                break;
            }
            prev_mid = mid;
            panels *= 2;
        }

        (left_tail + mid).clamp(0.0, 1.0)
    };

    let (p_value_asymptotic_upper, implied_factor_z) = if n_defaults > 0 && n_defaults < n_obligors
    {
        let z_obs = norm_ppf(observed_dr)?;
        let z_imp = (z_p - sqrt_1m_rho * z_obs) / sqrt_rho;
        let p_asymp = norm_cdf(z_imp)?;
        (Some(p_asymp), Some(z_imp))
    } else {
        (None, None)
    };

    // Use exact normal symmetry Phi^{-1}(1 - alpha) = -Phi^{-1}(alpha) to avoid
    // cancellation in (1 - alpha) for stringent red/yellow significance levels.
    let worst_case_dr_yellow =
        norm_cdf((z_p - sqrt_rho * norm_ppf(config.alpha_yellow)?) / sqrt_1m_rho)?;
    let worst_case_dr_red = norm_cdf((z_p - sqrt_rho * norm_ppf(config.alpha_red)?) / sqrt_1m_rho)?;
    let zone = classify_zone(p_value_exact_upper, config);

    Ok(VasicekBacktestResult {
        n_obligors,
        n_defaults,
        forecast_pd,
        observed_dr,
        asset_correlation: rho,
        p_value_exact_upper,
        p_value_asymptotic_upper,
        worst_case_dr_yellow,
        worst_case_dr_red,
        implied_factor_z,
        zone,
    })
}

/// Symmetric bivariate normal quadrant probability $\Phi_2(c, c; \rho) = \int_{-\infty}^{\infty} [\Phi((c - \sqrt{\rho}z)/\sqrt{1-\rho})]^2 \phi(z)\,dz$.
///
/// Uses transition-bracketed adaptive 32-point Gauss-Legendre quadrature centered at the
/// crossover $z^* = c / \sqrt{\rho}$ with width $O(\sqrt{(1-\rho)/\rho})$, maintaining
/// $< 10^{-13}$ accuracy uniformly across all $\rho \in (0, 1)$ including $\rho \to 1^-$.
fn bivariate_normal_sym_quadrant(c: f64, rho: f64) -> Result<f64> {
    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (1.0 - rho).sqrt();
    let (nodes, weights) = gl32_nodes_weights()?;

    let z_star = c / sqrt_rho;
    let sigma_z = sqrt_1m_rho / sqrt_rho;
    let half_width = (10.0 * sigma_z).max(1e-4);

    let mut a = (z_star - half_width).clamp(-37.0, 37.0);
    let mut b = (z_star + half_width).clamp(-37.0, 37.0);
    if b <= a {
        a = -10.0;
        b = 10.0;
    }

    let cond_sq = |z: f64| -> Result<f64> {
        let p = norm_cdf((c - sqrt_rho * z) / sqrt_1m_rho)?;
        Ok(p * p)
    };

    let mut step_left = half_width.max(0.25);
    let mut sq_a = cond_sq(a)?;
    while a > -37.0 && 1.0 - sq_a > 1e-15 && norm_cdf(a)? > 1e-300 {
        a = (a - step_left).max(-37.0);
        step_left *= 2.0;
        sq_a = cond_sq(a)?;
    }

    let mut step_right = half_width.max(0.25);
    while b < 37.0 {
        let sq_b = cond_sq(b)?;
        if sq_b <= 1e-15 || norm_sf(b)? <= 1e-300 {
            break;
        }
        b = (b + step_right).min(37.0);
        step_right *= 2.0;
    }

    let left_tail = norm_cdf(a)? * sq_a;
    let f = |z: f64| -> Result<f64> { Ok(cond_sq(z)? * norm_pdf(z)) };

    let mut prev_mid = composite_gl32(a, b, 2, nodes, weights, &f)?;
    let mut panels = 4usize;
    let mut mid = prev_mid;
    while panels <= 256 {
        mid = composite_gl32(a, b, panels, nodes, weights, &f)?;
        let scale = (left_tail + mid).max(1e-15);
        if (mid - prev_mid).abs() <= 1e-13 * scale {
            break;
        }
        prev_mid = mid;
        panels *= 2;
    }

    Ok((left_tail + mid).clamp(0.0, 1.0))
}

/// Run a Tasche (2008) multi-period correlated PD backtest across $T$ independent periods.
pub fn multi_period_vasicek_backtest(
    periods: &[PeriodObservation],
    asset_correlation: f64,
    config: &TrafficLightConfig,
) -> Result<MultiPeriodVasicekResult> {
    if periods.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "backtest::multi_period_vasicek_backtest".to_string(),
        });
    }
    if !asset_correlation.is_finite() || asset_correlation <= 0.0 || asset_correlation >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "asset_correlation".to_string(),
            detail: format!("must be finite and in (0, 1), got {asset_correlation}"),
        });
    }
    validate_traffic_light(config)?;

    let t_count = periods.len();
    let sqrt_rho = asset_correlation.sqrt();
    let sqrt_1m_rho = (1.0 - asset_correlation).sqrt();

    let mut p_forecasts = Vec::with_capacity(t_count);
    let mut obs_drs = Vec::with_capacity(t_count);
    let mut implied_zs = Vec::with_capacity(t_count);
    let mut diff_terms = Vec::with_capacity(t_count);
    let mut var_terms = Vec::with_capacity(t_count);

    for obs in periods {
        validate_grade_inputs(obs.n_obligors, obs.n_defaults, obs.forecast_pd)?;
        let nt = obs.n_obligors as f64;
        let dt = obs.n_defaults as f64;
        let pt = obs.forecast_pd;
        let dr = dt / nt;

        let p_tilde = dr.clamp(0.5 / nt, 1.0 - 0.5 / nt);
        let z_pt = norm_ppf(pt)?;
        let z_tilde = norm_ppf(p_tilde)?;
        let z_hat = (z_pt - sqrt_1m_rho * z_tilde) / sqrt_rho;

        let phi2 = bivariate_normal_sym_quadrant(z_pt, asset_correlation)?;
        let cov_term = (phi2 - pt * pt).max(0.0);
        let var_t = (pt * (1.0 - pt)) / nt + ((nt - 1.0) / nt) * cov_term;

        p_forecasts.push(pt);
        obs_drs.push(dr);
        implied_zs.push(z_hat);
        diff_terms.push(dr - pt);
        var_terms.push(var_t);
    }

    let tf = t_count as f64;
    let mean_forecast_pd = kahan_sum(&p_forecasts) / tf;
    let mean_observed_dr = kahan_sum(&obs_drs) / tf;
    let mean_implied_z = kahan_sum(&implied_zs) / tf;

    let z_normal_transform = -tf.sqrt() * mean_implied_z;
    let p_value_normal_transform = norm_sf(z_normal_transform)?;

    let total_var = kahan_sum(&var_terms);
    let z_tasche_finite_n = if total_var > 0.0 {
        kahan_sum(&diff_terms) / total_var.sqrt()
    } else {
        0.0
    };
    let p_value_tasche_finite_n = norm_sf(z_tasche_finite_n)?;
    let zone = classify_zone(p_value_tasche_finite_n, config);

    Ok(MultiPeriodVasicekResult {
        n_periods: t_count,
        asset_correlation,
        mean_forecast_pd,
        mean_observed_dr,
        mean_implied_z,
        z_normal_transform,
        p_value_normal_transform,
        z_tasche_finite_n,
        p_value_tasche_finite_n,
        zone,
    })
}

/// Run binomial, Vasicek, and aggregate $\chi^2$ calibration backtests across all rating grades.
pub fn portfolio_backtest(
    grades: &[GradeBacktestInput],
    correlation: BaselCorrelation,
    config: &TrafficLightConfig,
) -> Result<PortfolioBacktestReport> {
    if grades.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "backtest::portfolio_backtest".to_string(),
        });
    }
    validate_traffic_light(config)?;

    let mut rows = Vec::with_capacity(grades.len());
    let mut chi2_terms = Vec::with_capacity(grades.len());
    let mut expected_defaults_terms = Vec::with_capacity(grades.len());
    let mut total_obligors = 0usize;
    let mut total_defaults = 0usize;

    for g in grades {
        let binom = binomial_backtest(g.n_obligors, g.n_defaults, g.forecast_pd, config)?;
        let vas = vasicek_backtest(
            g.n_obligors,
            g.n_defaults,
            g.forecast_pd,
            correlation,
            config,
        )?;

        let ng = g.n_obligors as f64;
        let dg = g.n_defaults as f64;
        let pg = g.forecast_pd;
        let diff = dg - ng * pg;
        let denom = ng * pg * (1.0 - pg);
        chi2_terms.push((diff * diff) / denom);
        expected_defaults_terms.push(ng * pg);

        total_obligors += g.n_obligors;
        total_defaults += g.n_defaults;
        rows.push(GradeBacktestRow {
            grade_id: g.grade_id.clone(),
            binomial: binom,
            vasicek: vas,
        });
    }

    let aggregate_df = grades.len();
    let aggregate_chi2 = kahan_sum(&chi2_terms);
    let aggregate_p_value = chi2_sf(aggregate_chi2, aggregate_df as f64)?;
    let portfolio_forecast_pd = kahan_sum(&expected_defaults_terms) / (total_obligors as f64);
    let portfolio_observed_dr = (total_defaults as f64) / (total_obligors as f64);

    Ok(PortfolioBacktestReport {
        grades: rows,
        aggregate_chi2,
        aggregate_df,
        aggregate_p_value,
        total_obligors,
        total_defaults,
        portfolio_forecast_pd,
        portfolio_observed_dr,
    })
}
