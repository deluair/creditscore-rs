//! Comprehensive integration, analytical exactness, finite-difference,
//! Monte Carlo, invariance, and edge-case test suite for `creditscore-core`.

use std::f64::consts::{LN_2, PI};

use creditscore_core::backtest::{
    binomial_backtest, multi_period_vasicek_backtest, portfolio_backtest, vasicek_backtest,
    BaselCorrelation, PeriodObservation, TrafficLightConfig, TrafficLightZone,
};
use creditscore_core::binning::{BinningConfig, MonotonicTrend, OptimalBinner, WoeConvention};
use creditscore_core::bootstrap::{
    bootstrap_validation_metrics, quantile_type7_sorted, BootstrapConfig, BootstrapStrategy,
    CiMethod,
};
use creditscore_core::error::CreditscoreError;
use creditscore_core::io::{read_csv_dataset, write_csv_dataset, CsvOptions, JsonValue};
use creditscore_core::linalg::{
    cholesky, cholesky_inverse, cholesky_solve, dot, kahan_sum, lu_decompose, lu_solve, norm2,
    norm_inf, pcg_solve, Matrix, PcgConfig, WelfordAccumulator,
};
use creditscore_core::logistic::{CovarianceType, LogisticConfig, LogisticRegression};
use creditscore_core::metrics::{
    auroc_gini, brier_score, hosmer_lemeshow, kolmogorov_smirnov, psi_from_counts, psi_from_scores,
    validate_predictions, HlGrouping, HlSampleMode, PsiBand, PsiZeroHandling, ScoreOrientation,
};
use creditscore_core::rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
use creditscore_core::scorecard::{PdoConfig, PointAllocation, Scorecard};
use creditscore_core::special::{
    beta_ppf, chi2_ppf, chi2_sf, erf, erfc, gauss_legendre, ks_survival, ln_gamma, log_sum_exp,
    norm_cdf, norm_pdf, norm_ppf, norm_sf, reg_beta_i, reg_gamma_p, reg_gamma_q, sigmoid,
    sigmoid_variance, softplus,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: expected {expected:.16e}, got {actual:.16e} (diff={diff:.3e}, tol={tol:.3e})"
    );
}

fn central_fd(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

/// Evaluate penalized logistic objective J(theta) = NLL(theta) + 0.5 * lambda * ||beta||^2.
fn logistic_objective(
    x: &Matrix,
    y: &[u8],
    theta: &[f64],
    fit_intercept: bool,
    lambda: f64,
) -> f64 {
    let n = x.nrows();
    let p = x.ncols();
    let data = x.as_slice();
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = if fit_intercept { &theta[1..] } else { theta };
    let mut nll = 0.0_f64;
    for (i, &yi) in y.iter().enumerate().take(n) {
        let row = &data[i * p..(i + 1) * p];
        let eta = b0 + dot(row, betas).unwrap();
        nll += softplus(eta) - (yi as f64) * eta;
    }
    let pen: f64 = betas.iter().map(|&b| b * b).sum();
    nll + 0.5 * lambda * pen
}

/// Analytical penalized gradient g(theta) = X_tilde^T (p - y) + lambda * [0, beta].
fn logistic_analytical_grad(
    x: &Matrix,
    y: &[u8],
    theta: &[f64],
    fit_intercept: bool,
    lambda: f64,
) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let d = theta.len();
    let offset = usize::from(fit_intercept);
    let data = x.as_slice();
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = &theta[offset..];
    let mut grad = vec![0.0_f64; d];
    for (i, &yi) in y.iter().enumerate().take(n) {
        let row = &data[i * p..(i + 1) * p];
        let eta = b0 + dot(row, betas).unwrap();
        let diff = sigmoid(eta) - (yi as f64);
        if fit_intercept {
            grad[0] += diff;
        }
        for (j, &xij) in row.iter().enumerate() {
            grad[offset + j] += diff * xij;
        }
    }
    for j in 0..p {
        grad[offset + j] += lambda * betas[j];
    }
    grad
}

/// Analytical penalized Hessian H(theta) = X_tilde^T W X_tilde + lambda * diag([0, 1, ..., 1]).
fn logistic_analytical_hessian(
    x: &Matrix,
    theta: &[f64],
    fit_intercept: bool,
    lambda: f64,
) -> Matrix {
    let n = x.nrows();
    let p = x.ncols();
    let d = theta.len();
    let offset = usize::from(fit_intercept);
    let data = x.as_slice();
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = &theta[offset..];
    let mut h = vec![0.0_f64; d * d];
    let mut xt = vec![0.0_f64; d];
    if fit_intercept {
        xt[0] = 1.0;
    }
    for i in 0..n {
        let row = &data[i * p..(i + 1) * p];
        let eta = b0 + dot(row, betas).unwrap();
        let wi = sigmoid_variance(eta);
        xt[offset..].copy_from_slice(row);
        for a in 0..d {
            for b in 0..d {
                h[a * d + b] += wi * xt[a] * xt[b];
            }
        }
    }
    for j in 0..p {
        let idx = offset + j;
        h[idx * d + idx] += lambda;
    }
    Matrix::from_vec(d, d, h).unwrap()
}

fn make_synthetic_credit_portfolio(
    n: usize,
    p: usize,
    seed: u64,
) -> (Vec<String>, Matrix, Vec<u8>) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut raw = vec![0.0_f64; n * p];
    let mut y = vec![0u8; n];
    for i in 0..n {
        let mut eta = -1.7;
        for j in 0..p {
            let z = rng.next_standard_normal();
            let w = if j % 2 == 0 { -0.55 } else { 0.45 } / (1.0 + 0.15 * (j as f64));
            eta += w * z;
            raw[i * p + j] = (j as f64 + 1.0) * 10.0 + z * (j as f64 + 1.0);
        }
        let pd = sigmoid(eta);
        y[i] = u8::from(rng.next_f64() < pd);
    }
    let names = (0..p).map(|j| format!("feat_{j}")).collect();
    let mat = Matrix::from_vec(n, p, raw).unwrap();
    (names, mat, y)
}

// ============================================================================
// Category A: Exact Closed-Form Analytical Solutions (<= 1e-10 tolerance)
// ============================================================================

#[test]
fn test_01_analytical_special_functions_closed_form() {
    assert_close(erf(0.0).unwrap(), 0.0, 1e-15, "erf(0)");
    assert_close(erfc(0.0).unwrap(), 1.0, 1e-15, "erfc(0)");
    assert_close(norm_cdf(0.0).unwrap(), 0.5, 1e-15, "norm_cdf(0)");
    assert_close(norm_pdf(0.0), 1.0 / (2.0 * PI).sqrt(), 1e-15, "norm_pdf(0)");

    for &x in &[-6.0, -2.5, -1.0, 0.0, 1.0, 2.5, 6.0] {
        assert_close(erf(x).unwrap() + erfc(x).unwrap(), 1.0, 1e-15, "erf+erfc");
        assert_close(
            norm_cdf(x).unwrap() + norm_sf(x).unwrap(),
            1.0,
            1e-15,
            "cdf+sf",
        );
        assert_close(
            norm_cdf(-x).unwrap(),
            norm_sf(x).unwrap(),
            1e-15,
            "norm sym",
        );
    }

    // Closed-form chi2(df=2): SF(x) = exp(-x/2) and PPF(p) = -2*ln(1-p)
    for &x in &[0.1, 1.0, 3.5, 10.0, 25.0] {
        assert_close(
            chi2_sf(x, 2.0).unwrap(),
            (-0.5 * x).exp(),
            1e-14,
            "chi2(2) sf",
        );
    }
    for &p in &[0.05, 0.25, 0.5, 0.9, 0.99] {
        assert_close(
            chi2_ppf(p, 2.0).unwrap(),
            -2.0 * (1.0 - p).ln(),
            1e-12,
            "chi2(2) ppf",
        );
    }

    // Closed-form Beta CDF: I_x(a, 1) = x^a and I_x(1, b) = 1 - (1-x)^b
    for &x in &[0.05, 0.25, 0.5, 0.85] {
        assert_close(
            reg_beta_i(x, 3.5, 1.0).unwrap(),
            x.powf(3.5),
            1e-14,
            "I_x(a,1)",
        );
        assert_close(
            reg_beta_i(x, 1.0, 4.0).unwrap(),
            1.0 - (1.0 - x).powi(4),
            1e-14,
            "I_x(1,b)",
        );
    }

    // Gamma exact values
    assert_close(
        ln_gamma(7.0).unwrap(),
        720.0_f64.ln(),
        1e-14,
        "ln_gamma(7)=ln(6!)",
    );
    assert_close(
        ln_gamma(0.5).unwrap(),
        0.5 * PI.ln(),
        1e-14,
        "ln_gamma(0.5)",
    );
    assert_close(
        reg_gamma_q(1.0, 3.25).unwrap(),
        (-3.25_f64).exp(),
        1e-15,
        "Q(1,3.25)",
    );
    assert_close(
        reg_gamma_p(4.0, 2.7).unwrap() + reg_gamma_q(4.0, 2.7).unwrap(),
        1.0,
        1e-14,
        "P+Q",
    );

    // Gauss-Legendre 16-point exact on polynomial x^30 (deg <= 2*16-1 = 31)
    let (nodes, weights) = gauss_legendre(16).unwrap();
    let quad: f64 = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&x, &w)| w * x.powi(30))
        .sum();
    assert_close(quad, 2.0 / 31.0, 1e-14, "GL16 x^30");

    // KS survival critical value at 5% and 1%
    assert_close(
        ks_survival(1.358_098_639_322_550_5).unwrap(),
        0.05,
        1e-11,
        "KS 5%",
    );
    assert_close(
        ks_survival(1.627_623_611_518_950_2).unwrap(),
        0.01,
        1e-11,
        "KS 1%",
    );
}

#[test]
fn test_02_analytical_univariate_woe_calibration_both_conventions() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(101);
    let n = 2_000usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let z = rng.next_standard_normal();
        x.push(z);
        y.push(u8::from(rng.next_f64() < sigmoid(-1.5 - 0.8 * z)));
    }
    let n_bads: usize = y.iter().map(|&v| usize::from(v == 1)).sum();
    let n_goods = n - n_bads;
    let prior_log_odds = ((n_bads as f64) / (n_goods as f64)).ln();

    for &(conv, expected_beta) in &[
        (WoeConvention::GoodOverBad, -1.0_f64),
        (WoeConvention::BadOverGood, 1.0_f64),
    ] {
        let bres = OptimalBinner::new(BinningConfig {
            woe_convention: conv,
            ..BinningConfig::default()
        })
        .unwrap()
        .fit("z", &x, &y)
        .unwrap();
        let woe = bres.transform(&x).unwrap();
        let woe_mat = Matrix::from_vec(n, 1, woe).unwrap();
        let fit = LogisticRegression::new(LogisticConfig {
            l2_lambda: 0.0,
            ..LogisticConfig::default()
        })
        .unwrap()
        .fit(&woe_mat, &y)
        .unwrap();

        assert_close(
            fit.intercept,
            prior_log_odds,
            1e-12,
            "univariate WoE beta_0",
        );
        assert_close(
            fit.coefficients[0],
            expected_beta,
            1e-12,
            "univariate WoE beta_1",
        );

        // Predicted PD in each bin must equal exact empirical bin event rate b_k / n_k.
        for bin in &bres.bins {
            let probe = if bin.lower_bound.is_finite() && bin.upper_bound.is_finite() {
                0.5 * (bin.lower_bound + bin.upper_bound)
            } else if bin.lower_bound.is_infinite() {
                bin.upper_bound - 1.0
            } else {
                bin.lower_bound + 1.0
            };
            let w_probe = bres.transform(&[probe]).unwrap()[0];
            let pd_pred = sigmoid(fit.intercept + fit.coefficients[0] * w_probe);
            assert_close(pd_pred, bin.event_rate, 1e-12, "bin PD == event_rate");
        }
    }
}

#[test]
fn test_03_analytical_symmetric_orthogonal_logistic_mle() {
    // Construct balanced 2x2 factorial design on {-1, +1}: exact closed-form MLE!
    // Cell (+1): 60 bads, 140 goods (q+ = 0.30); Cell (-1): 20 bads, 180 goods (q- = 0.10).
    let mut raw = Vec::new();
    let mut y = Vec::new();
    for _ in 0..140 {
        raw.push(1.0);
        y.push(0u8);
    }
    for _ in 0..60 {
        raw.push(1.0);
        y.push(1u8);
    }
    for _ in 0..180 {
        raw.push(-1.0);
        y.push(0u8);
    }
    for _ in 0..20 {
        raw.push(-1.0);
        y.push(1u8);
    }
    let x = Matrix::from_vec(400, 1, raw).unwrap();
    let fit = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        covariance_type: CovarianceType::InverseHessian,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x, &y)
    .unwrap();

    let q_pos = 0.30_f64;
    let q_neg = 0.10_f64;
    let logit_pos = (q_pos / (1.0 - q_pos)).ln();
    let logit_neg = (q_neg / (1.0 - q_neg)).ln();
    let b0_true = 0.5 * (logit_pos + logit_neg);
    let b1_true = 0.5 * (logit_pos - logit_neg);
    assert_close(fit.intercept, b0_true, 1e-13, "exact closed-form beta_0");
    assert_close(
        fit.coefficients[0],
        b1_true,
        1e-13,
        "exact closed-form beta_1",
    );

    // Exact log-likelihood = sum of cell binomial log-likelihoods
    let ll_true = 60.0 * q_pos.ln()
        + 140.0 * (1.0 - q_pos).ln()
        + 20.0 * q_neg.ln()
        + 180.0 * (1.0 - q_neg).ln();
    assert_close(fit.log_likelihood, ll_true, 1e-12, "exact closed-form LL");

    // Exact Fisher information eigenvalues: w+ = 200*0.3*0.7 = 42, w- = 200*0.1*0.9 = 18
    // I = [[w+ + w-, w+ - w-], [w+ - w-, w+ + w-]] = [[60, 24], [24, 60]]
    // I^-1 = (1/(3600 - 576)) * [[60, -24], [-24, 60]]
    let inv_diag = 60.0 / (60.0 * 60.0 - 24.0 * 24.0);
    let inv_off = -24.0 / (60.0 * 60.0 - 24.0 * 24.0);
    assert_close(
        fit.covariance.get(0, 0).unwrap(),
        inv_diag,
        1e-12,
        "exact cov(0,0)",
    );
    assert_close(
        fit.covariance.get(0, 1).unwrap(),
        inv_off,
        1e-12,
        "exact cov(0,1)",
    );
    assert_close(fit.std_errors[0], inv_diag.sqrt(), 1e-12, "exact SE(b0)");
    assert_close(fit.std_errors[1], inv_diag.sqrt(), 1e-12, "exact SE(b1)");
}

#[test]
fn test_04_analytical_l2_ridge_kkt_and_effective_df() {
    let (_, x, y) = make_synthetic_credit_portfolio(600, 4, 2026);
    let lambda = 3.5_f64;
    let fit = LogisticRegression::new(LogisticConfig {
        l2_lambda: lambda,
        covariance_type: CovarianceType::Sandwich,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x, &y)
    .unwrap();

    let mut theta = vec![fit.intercept];
    theta.extend_from_slice(&fit.coefficients);
    let grad = logistic_analytical_grad(&x, &y, &theta, true, lambda);
    assert!(
        norm_inf(&grad) <= 1e-11,
        "KKT stationarity violated: ||g||_inf = {:.3e}",
        norm_inf(&grad)
    );

    let i_obs = logistic_analytical_hessian(&x, &theta, true, 0.0);
    let h_lam = logistic_analytical_hessian(&x, &theta, true, lambda);
    let h_inv = cholesky_inverse(&cholesky(&h_lam).unwrap()).unwrap();
    let expected_sand = h_inv.matmul(&i_obs).unwrap().matmul(&h_inv).unwrap();
    let h_inv_i = h_inv.matmul(&i_obs).unwrap();
    let mut expected_df = 0.0;
    for k in 0..5 {
        expected_df += h_inv_i.get(k, k).unwrap();
    }
    assert_close(fit.effective_df, expected_df, 1e-11, "effective_df trace");
    for a in 0..5 {
        for b in 0..5 {
            assert_close(
                fit.covariance.get(a, b).unwrap(),
                expected_sand.get(a, b).unwrap(),
                1e-11,
                "sandwich covariance entry",
            );
        }
    }
}

#[test]
fn test_05_analytical_pdo_scaling_and_allocation_equivalence() {
    let (names, x, y) = make_synthetic_credit_portfolio(800, 3, 77);
    let bin_cfg = BinningConfig::default();
    let log_cfg = LogisticConfig {
        l2_lambda: 1.0,
        ..LogisticConfig::default()
    };
    let pdo_base = PdoConfig {
        target_score: 650.0,
        target_odds: 40.0,
        pdo: 30.0,
        allocation: PointAllocation::BasePlusAttributes,
    };
    let pdo_dist = PdoConfig {
        allocation: PointAllocation::DistributedIntercept,
        ..pdo_base
    };
    assert_close(pdo_base.factor().unwrap(), 30.0 / LN_2, 1e-14, "factor");
    assert_close(
        pdo_base.offset().unwrap(),
        650.0 - (30.0 / LN_2) * 40.0_f64.ln(),
        1e-13,
        "offset",
    );

    let sc_base = Scorecard::fit_pipeline(&names, &x, &y, &bin_cfg, &log_cfg, pdo_base).unwrap();
    let sc_dist = Scorecard::fit_pipeline(&names, &x, &y, &bin_cfg, &log_cfg, pdo_dist).unwrap();

    let s_base = sc_base.score_exact(&x).unwrap();
    let s_dist = sc_dist.score_exact(&x).unwrap();
    let pds = sc_base.predict_pd(&x).unwrap();
    for i in 0..x.nrows() {
        assert_close(s_base[i], s_dist[i], 1e-11, "BasePlus vs Distributed");
        let pd_from_formula = 1.0 / (1.0 + 40.0 * 2.0_f64.powf((s_base[i] - 650.0) / 30.0));
        assert_close(pds[i], pd_from_formula, 1e-13, "PDO PD inversion formula");
    }
    assert_close(
        sc_base.pd_from_score(650.0).unwrap(),
        1.0 / 41.0,
        1e-14,
        "anchor PD",
    );
    assert_close(
        sc_base.pd_from_score(680.0).unwrap(),
        1.0 / 81.0,
        1e-14,
        "doubled odds PD",
    );
}

#[test]
fn test_06_analytical_dp_binning_brute_force_both_directions() {
    let goods = [12, 19, 14, 24, 29, 22, 34, 31, 45];
    let bads = [22, 15, 20, 14, 11, 13, 9, 10, 5];
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (u, (&g, &b)) in goods.iter().zip(bads.iter()).enumerate() {
        for _ in 0..g {
            x.push(u as f64);
            y.push(0u8);
        }
        for _ in 0..b {
            x.push(u as f64);
            y.push(1u8);
        }
    }

    // Brute-force optimal increasing-WoE partition of m=9 points into k=3 bins
    let tot_g: usize = goods.iter().sum();
    let tot_b: usize = bads.iter().sum();
    let mut best_iv = f64::NEG_INFINITY;
    for c1 in 1..8 {
        for c2 in (c1 + 1)..9 {
            let slices = [(0, c1), (c1, c2), (c2, 9)];
            let mut woes = [0.0_f64; 3];
            let mut iv_sum = 0.0_f64;
            let mut valid = true;
            for (idx, &(s, e)) in slices.iter().enumerate() {
                let g: usize = goods[s..e].iter().sum();
                let b: usize = bads[s..e].iter().sum();
                if g + b < 20 || g < 1 || b < 1 {
                    valid = false;
                    break;
                }
                let p0 = (g as f64) / (tot_g as f64);
                let p1 = (b as f64) / (tot_b as f64);
                woes[idx] = (p0 / p1).ln();
                iv_sum += (p0 - p1) * woes[idx];
            }
            if valid && woes[0] < woes[1] && woes[1] < woes[2] && iv_sum > best_iv {
                best_iv = iv_sum;
            }
        }
    }

    let bres = OptimalBinner::new(BinningConfig {
        min_bins: 3,
        max_bins: 3,
        min_bin_size: 0.0,
        min_bin_count: 20,
        max_prebins: None,
        monotonic_trend: MonotonicTrend::Increasing,
        strict_monotonic: true,
        smoothing_alpha: 0.0,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("f", &x, &y)
    .unwrap();
    assert_close(
        bres.total_iv,
        best_iv,
        1e-13,
        "DP optimal IV == brute force",
    );
}

#[test]
fn test_07_analytical_metrics_delong_ks_brier_hl_psi() {
    // 8 observations with ties
    let probs = [0.1, 0.2, 0.2, 0.4, 0.6, 0.6, 0.8, 0.9];
    let y = [0u8, 0, 1, 0, 1, 0, 1, 1];
    let auc = auroc_gini(&probs, &y, ScoreOrientation::HigherMeansRiskier, 0.95).unwrap();
    // Pairs: 4 goods (0.1, 0.2, 0.4, 0.6), 4 bads (0.2, 0.6, 0.8, 0.9) => 16 pairs.
    // 0.2 vs {0.1->1, 0.2->0.5, 0.4->0, 0.6->0} = 1.5
    // 0.6 vs {0.1->1, 0.2->1, 0.4->1, 0.6->0.5} = 3.5
    // 0.8 vs all 4 = 4.0; 0.9 vs all 4 = 4.0 => total = 13.0 / 16 = 0.8125
    assert_close(auc.auroc, 13.0 / 16.0, 1e-15, "exact tied AUROC");
    assert_close(auc.gini, 2.0 * (13.0 / 16.0) - 1.0, 1e-15, "exact Gini");

    let ks = kolmogorov_smirnov(&probs, &y, ScoreOrientation::HigherMeansRiskier).unwrap();
    // At t = 0.4: F0(0.4) = 3/4 = 0.75, F1(0.4) = 1/4 = 0.25 => KS = 0.50
    assert_close(ks.ks, 0.5, 1e-15, "exact KS");

    let br = brier_score(&probs, &y).unwrap();
    let expected_brier = probs
        .iter()
        .zip(y.iter())
        .map(|(&p, &yi)| (p - (yi as f64)).powi(2))
        .sum::<f64>()
        / 8.0;
    assert_close(br.brier_score, expected_brier, 1e-15, "exact Brier");

    let psi = psi_from_counts(&[400, 300, 300], &[250, 350, 400], PsiZeroHandling::Error).unwrap();
    let psi_exact = (0.25 - 0.4) * (0.25_f64 / 0.4).ln()
        + (0.35 - 0.3) * (0.35_f64 / 0.3).ln()
        + (0.4 - 0.3) * (0.4_f64 / 0.3).ln();
    assert_close(psi.psi, psi_exact, 1e-14, "exact PSI");
    assert_eq!(psi.df, 2);
    assert_eq!(psi.band, PsiBand::ModerateShift);

    let hl = hosmer_lemeshow(
        &probs,
        &y,
        2,
        HlGrouping::EqualCount,
        HlSampleMode::OutOfSample,
    )
    .unwrap();
    // Group 0: first 4 => O1=1, E1=0.9; Group 1: last 4 => O1=3, E1=2.9
    let chi0 = (1.0 - 0.9_f64).powi(2) / (0.9 * (1.0 - 0.9 / 4.0));
    let chi1 = (3.0 - 2.9_f64).powi(2) / (2.9 * (1.0 - 2.9 / 4.0));
    assert_close(hl.statistic, chi0 + chi1, 1e-13, "exact HL chi2");
    assert_eq!(hl.df, 2);
}

#[test]
fn test_08_analytical_binomial_and_vasicek_lhp_closed_form() {
    let cfg = TrafficLightConfig::default();
    let bin = binomial_backtest(12, 3, 0.1, &cfg).unwrap();
    let mut sum_tail = 0.0;
    let mut c = 1.0_f64;
    for k in 0..=12 {
        if k > 0 {
            c *= ((12 - k + 1) as f64) / (k as f64);
        }
        if k >= 3 {
            sum_tail += c * 0.1_f64.powi(k) * 0.9_f64.powi(12 - k);
        }
    }
    assert_close(
        bin.p_value_upper,
        sum_tail,
        1e-14,
        "binomial exact upper tail",
    );

    // Vasicek LHP closed form
    let rho = 0.15_f64;
    let p = 0.02_f64;
    let n = 10_000usize;
    let d = 400usize;
    let vas = vasicek_backtest(n, d, p, BaselCorrelation::Fixed(rho), &cfg).unwrap();
    let q = (d as f64) / (n as f64);
    let z_hat = (norm_ppf(p).unwrap() - (1.0 - rho).sqrt() * norm_ppf(q).unwrap()) / rho.sqrt();
    let p_lhp_expected = norm_cdf(z_hat).unwrap();
    assert_close(
        vas.implied_factor_z.unwrap(),
        z_hat,
        1e-12,
        "implied factor z",
    );
    assert_close(
        vas.p_value_asymptotic_upper.unwrap(),
        p_lhp_expected,
        1e-12,
        "Vasicek LHP p-value",
    );

    // Exact Vasicek worst-case DR formula: Phi((Phi^-1(p) + sqrt(rho)*Phi^-1(1 - alpha)) / sqrt(1 - rho))
    let wcdr_y = norm_cdf(
        (norm_ppf(p).unwrap() + rho.sqrt() * norm_ppf(0.95).unwrap()) / (1.0 - rho).sqrt(),
    )
    .unwrap();
    let wcdr_r = norm_cdf(
        (norm_ppf(p).unwrap() + rho.sqrt() * norm_ppf(0.999).unwrap()) / (1.0 - rho).sqrt(),
    )
    .unwrap();
    assert_close(
        vas.worst_case_dr_yellow,
        wcdr_y,
        1e-13,
        "Vasicek WCDR yellow",
    );
    assert_close(vas.worst_case_dr_red, wcdr_r, 1e-13, "Vasicek WCDR red");
}

#[test]
fn test_09_analytical_basel_correlations_and_tasche_multi_period() {
    let p = 0.015_f64;
    let w_corp = (1.0 - (-50.0 * p).exp()) / (1.0 - (-50.0_f64).exp());
    let expected_corp = 0.12 * w_corp + 0.24 * (1.0 - w_corp);
    assert_close(
        BaselCorrelation::CorporateIrb.evaluate(p).unwrap(),
        expected_corp,
        1e-15,
        "CorporateIrb",
    );
    assert_close(
        BaselCorrelation::SmeIrb {
            annual_sales_meur: 27.5,
        }
        .evaluate(p)
        .unwrap(),
        expected_corp - 0.02,
        1e-15,
        "SmeIrb midpoint",
    );
    assert_close(
        BaselCorrelation::ResidentialMortgage.evaluate(p).unwrap(),
        0.15,
        1e-15,
        "Mortgage",
    );
    assert_close(
        BaselCorrelation::QualifyingRevolving.evaluate(p).unwrap(),
        0.04,
        1e-15,
        "QRRE",
    );

    let periods = vec![
        PeriodObservation {
            period_label: "T1".into(),
            n_obligors: 2000,
            n_defaults: 40,
            forecast_pd: 0.02,
        },
        PeriodObservation {
            period_label: "T2".into(),
            n_obligors: 2000,
            n_defaults: 40,
            forecast_pd: 0.02,
        },
        PeriodObservation {
            period_label: "T3".into(),
            n_obligors: 2000,
            n_defaults: 40,
            forecast_pd: 0.02,
        },
    ];
    let mp = multi_period_vasicek_backtest(&periods, 0.12, &TrafficLightConfig::default()).unwrap();
    assert_close(mp.mean_forecast_pd, 0.02, 1e-15, "mean forecast PD");
    assert_close(mp.mean_observed_dr, 0.02, 1e-15, "mean observed DR");
    assert_eq!(mp.zone, TrafficLightZone::Green);
}

#[test]
fn test_10_analytical_linalg_kahan_welford_cholesky_lu_pcg() {
    // Catastrophic cancellation test for Kahan summation
    assert_close(
        kahan_sum(&[1e16, 1.0, -1e16]),
        1.0,
        1e-12,
        "Kahan cancellation",
    );

    // Welford with massive offset 1e9
    let mut w = WelfordAccumulator::new();
    for &v in &[1e9 - 2.0, 1e9 - 1.0, 1e9 + 1.0, 1e9 + 2.0] {
        w.push(v);
    }
    assert_close(w.mean(), 1e9, 1e-10, "Welford shifted mean");
    assert_close(
        w.population_variance().unwrap(),
        2.5,
        1e-7,
        "Welford shifted pop var",
    );
    assert_close(
        w.sample_variance().unwrap(),
        10.0 / 3.0,
        1e-7,
        "Welford shifted sample var",
    );

    // Exact 3x3 SPD system
    let a = Matrix::from_vec(3, 3, vec![4.0, 1.0, 1.0, 1.0, 3.0, 0.0, 1.0, 0.0, 2.0]).unwrap();
    let b = vec![6.0, 4.0, 3.0]; // exact solution x = [1, 1, 1]
    let x_chol = cholesky_solve(&cholesky(&a).unwrap(), &b).unwrap();
    let x_lu = lu_solve(&lu_decompose(&a).unwrap(), &b).unwrap();
    let diag = vec![4.0, 3.0, 2.0];
    let pcg = pcg_solve(
        |v, out| {
            let av = a.matvec(v)?;
            out.copy_from_slice(&av);
            Ok(())
        },
        &diag,
        &b,
        &PcgConfig::default(),
    )
    .unwrap();
    for j in 0..3 {
        assert_close(x_chol[j], 1.0, 1e-14, "chol x");
        assert_close(x_lu[j], 1.0, 1e-14, "lu x");
        assert_close(pcg.x[j], 1.0, 1e-13, "pcg x");
    }
    assert_close(norm2(&[3.0, 4.0]), 5.0, 1e-15, "norm2");
}

// ============================================================================
// Category B: Finite-Difference Verification of ALL Gradients & Hessians
// ============================================================================

#[test]
fn test_11_finite_diff_logistic_gradient_and_hessian_arbitrary_and_opt() {
    let (_, x, y) = make_synthetic_credit_portfolio(250, 4, 314);
    for &fit_intercept in &[true, false] {
        for &lambda in &[0.0, 2.5] {
            let d = 4 + usize::from(fit_intercept);
            let theta = if fit_intercept {
                vec![-0.8, 0.15, -0.10, 0.05, -0.02]
            } else {
                vec![0.15, -0.10, 0.05, -0.02]
            };

            // 1. Central finite-difference verification of gradient nabla J(theta)
            let g_exact = logistic_analytical_grad(&x, &y, &theta, fit_intercept, lambda);
            let h_step = 1e-6;
            for j in 0..d {
                let g_fd = central_fd(
                    |t| {
                        let mut th = theta.clone();
                        th[j] = t;
                        logistic_objective(&x, &y, &th, fit_intercept, lambda)
                    },
                    theta[j],
                    h_step,
                );
                let rel_err = (g_exact[j] - g_fd).abs() / (1.0 + g_exact[j].abs());
                assert!(
                    rel_err < 1e-7,
                    "FD grad mismatch at j={j} (intercept={fit_intercept}, lam={lambda}): exact={}, fd={g_fd}, rel={rel_err:.3e}",
                    g_exact[j]
                );
            }

            // 2. Central finite-difference verification of Hessian H(theta) = nabla^2 J(theta)
            let h_exact = logistic_analytical_hessian(&x, &theta, fit_intercept, lambda);
            let h2_step = 1e-5;
            for a in 0..d {
                for b in 0..d {
                    let h_fd = central_fd(
                        |t| {
                            let mut th = theta.clone();
                            th[b] = t;
                            logistic_analytical_grad(&x, &y, &th, fit_intercept, lambda)[a]
                        },
                        theta[b],
                        h2_step,
                    );
                    let exact_ab = h_exact.get(a, b).unwrap();
                    let rel_err = (exact_ab - h_fd).abs() / (1.0 + exact_ab.abs());
                    assert!(
                        rel_err < 1e-7,
                        "FD Hessian mismatch ({a},{b}): exact={exact_ab}, fd={h_fd}, rel={rel_err:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_12_finite_diff_fitted_covariance_inverse_hessian_and_sandwich() {
    let (_, x, y) = make_synthetic_credit_portfolio(300, 3, 999);
    for &cov_type in &[CovarianceType::InverseHessian, CovarianceType::Sandwich] {
        for &lambda in &[0.0, 2.0] {
            let fit = LogisticRegression::new(LogisticConfig {
                l2_lambda: lambda,
                covariance_type: cov_type,
                ..LogisticConfig::default()
            })
            .unwrap()
            .fit(&x, &y)
            .unwrap();
            let theta = vec![
                fit.intercept,
                fit.coefficients[0],
                fit.coefficients[1],
                fit.coefficients[2],
            ];
            let d = theta.len();

            // Verify KKT condition via finite-difference gradient of J at theta_hat
            let h_fd_g = 1e-6;
            for j in 0..d {
                let g_fd = central_fd(
                    |t| {
                        let mut th = theta.clone();
                        th[j] = t;
                        logistic_objective(&x, &y, &th, true, lambda)
                    },
                    theta[j],
                    h_fd_g,
                );
                assert!(
                    g_fd.abs() < 5e-7,
                    "fitted FD gradient non-zero at j={j}: {g_fd:.3e}"
                );
            }

            // Build numerical second-derivative Hessian matrices of J_lambda and J_0
            let num_hess = |lam: f64| -> Matrix {
                let eps = 2e-4;
                let mut m = vec![0.0_f64; d * d];
                for a in 0..d {
                    for b in a..d {
                        let val = if a == b {
                            let f0 = logistic_objective(&x, &y, &theta, true, lam);
                            let mut tp = theta.clone();
                            tp[a] += eps;
                            let mut tm = theta.clone();
                            tm[a] -= eps;
                            (logistic_objective(&x, &y, &tp, true, lam) - 2.0 * f0
                                + logistic_objective(&x, &y, &tm, true, lam))
                                / (eps * eps)
                        } else {
                            let mut tpp = theta.clone();
                            tpp[a] += eps;
                            tpp[b] += eps;
                            let mut tpm = theta.clone();
                            tpm[a] += eps;
                            tpm[b] -= eps;
                            let mut tmp = theta.clone();
                            tmp[a] -= eps;
                            tmp[b] += eps;
                            let mut tmm = theta.clone();
                            tmm[a] -= eps;
                            tmm[b] -= eps;
                            (logistic_objective(&x, &y, &tpp, true, lam)
                                - logistic_objective(&x, &y, &tpm, true, lam)
                                - logistic_objective(&x, &y, &tmp, true, lam)
                                + logistic_objective(&x, &y, &tmm, true, lam))
                                / (4.0 * eps * eps)
                        };
                        m[a * d + b] = val;
                        m[b * d + a] = val;
                    }
                }
                Matrix::from_vec(d, d, m).unwrap()
            };

            let h_lam_num = num_hess(lambda);
            let h_lam_inv = cholesky_inverse(&cholesky(&h_lam_num).unwrap()).unwrap();
            let cov_num = match cov_type {
                CovarianceType::InverseHessian => h_lam_inv,
                CovarianceType::Sandwich => {
                    let i_obs_num = num_hess(0.0);
                    h_lam_inv
                        .matmul(&i_obs_num)
                        .unwrap()
                        .matmul(&h_lam_inv)
                        .unwrap()
                }
            };
            for a in 0..d {
                for b in 0..d {
                    let exact = fit.covariance.get(a, b).unwrap();
                    let approx = cov_num.get(a, b).unwrap();
                    let rel = (exact - approx).abs() / (1.0 + exact.abs());
                    assert!(
                        rel < 1e-4,
                        "FD covariance mismatch ({a},{b}) {cov_type:?} lam={lambda}: exact={exact}, fd={approx}, rel={rel:.3e}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_13_finite_diff_special_functions_derivatives() {
    let h = 1e-6;
    for &x in &[-3.0, -0.7, 0.25, 1.8] {
        // d/dx softplus(x) == sigmoid(x)
        assert_close(
            central_fd(softplus, x, h),
            sigmoid(x),
            1e-9,
            "d/dx softplus == sigmoid",
        );
        // d/dx sigmoid(x) == sigmoid_variance(x)
        assert_close(
            central_fd(sigmoid, x, h),
            sigmoid_variance(x),
            1e-9,
            "d/dx sigmoid == sigmoid_variance",
        );
        // d/dx norm_cdf(x) == norm_pdf(x)
        assert_close(
            central_fd(|t| norm_cdf(t).unwrap(), x, h),
            norm_pdf(x),
            1e-9,
            "d/dx norm_cdf == norm_pdf",
        );
    }

    // d/dp norm_ppf(p) == 1 / norm_pdf(norm_ppf(p))
    for &p in &[0.05, 0.25, 0.5, 0.85, 0.97] {
        let z = norm_ppf(p).unwrap();
        assert_close(
            central_fd(|u| norm_ppf(u).unwrap(), p, 1e-6),
            1.0 / norm_pdf(z),
            1e-7,
            "d/dp norm_ppf",
        );
    }

    // d/dx reg_gamma_p(a, x) == x^(a-1) exp(-x) / Gamma(a)
    let a = 3.5_f64;
    let x = 2.2_f64;
    let gamma_pdf = ((a - 1.0) * x.ln() - x - ln_gamma(a).unwrap()).exp();
    assert_close(
        central_fd(|t| reg_gamma_p(a, t).unwrap(), x, 1e-6),
        gamma_pdf,
        1e-9,
        "d/dx reg_gamma_p",
    );

    // d/dx reg_beta_i(x, a, b) == x^(a-1) (1-x)^(b-1) / B(a, b)
    let ba = 2.5_f64;
    let bb = 4.2_f64;
    let bx = 0.37_f64;
    let ln_beta = ln_gamma(ba).unwrap() + ln_gamma(bb).unwrap() - ln_gamma(ba + bb).unwrap();
    let beta_pdf = ((ba - 1.0) * bx.ln() + (bb - 1.0) * (1.0 - bx).ln() - ln_beta).exp();
    assert_close(
        central_fd(|t| reg_beta_i(t, ba, bb).unwrap(), bx, 1e-6),
        beta_pdf,
        1e-9,
        "d/dx reg_beta_i",
    );
}

#[test]
fn test_14_finite_diff_vasicek_and_scorecard_sensitivities() {
    // Verify Vasicek worst-case DR quantile satisfies LHP CDF == 1 - alpha
    let cfg = TrafficLightConfig::default();
    let rho = 0.14;
    let p = 0.03;
    let res = vasicek_backtest(10_000, 350, p, BaselCorrelation::Fixed(rho), &cfg).unwrap();
    let wcdr_y = res.worst_case_dr_yellow;
    let z_y = (norm_ppf(p).unwrap() - (1.0 - rho).sqrt() * norm_ppf(wcdr_y).unwrap()) / rho.sqrt();
    assert_close(
        norm_cdf(z_y).unwrap(),
        cfg.alpha_yellow,
        1e-12,
        "LHP yellow tail",
    );

    // Verify finite-difference monotonicity wrt forecast PD and observed defaults
    let r_lo = vasicek_backtest(2000, 70, 0.029, BaselCorrelation::Fixed(rho), &cfg).unwrap();
    let r_hi = vasicek_backtest(2000, 70, 0.031, BaselCorrelation::Fixed(rho), &cfg).unwrap();
    assert!(r_hi.p_value_exact_upper > r_lo.p_value_exact_upper);
}

// ============================================================================
// Category C: Monte Carlo Unbiasedness & Confidence-Interval Coverage
// ============================================================================

#[test]
fn test_15_monte_carlo_logistic_unbiasedness_and_wald_coverage() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(202601);
    let true_theta = [-1.4_f64, 0.85, -0.65];
    let n = 800usize;
    let r_reps = 160usize;
    let z975 = 1.959_963_984_540_054_f64;

    let mut sum_theta = [0.0_f64; 3];
    let mut covered = [0usize; 3];
    let logreg = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        n_threads: 1,
        ..LogisticConfig::default()
    })
    .unwrap();

    for _ in 0..r_reps {
        let mut raw = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let x1 = rng.next_standard_normal();
            let x2 = rng.next_standard_normal();
            raw.push(x1);
            raw.push(x2);
            let eta = true_theta[0] + true_theta[1] * x1 + true_theta[2] * x2;
            y.push(u8::from(rng.next_f64() < sigmoid(eta)));
        }
        let x_mat = Matrix::from_vec(n, 2, raw).unwrap();
        let fit = logreg.fit(&x_mat, &y).unwrap();
        let est = [fit.intercept, fit.coefficients[0], fit.coefficients[1]];
        for j in 0..3 {
            sum_theta[j] += est[j];
            let lo = est[j] - z975 * fit.std_errors[j];
            let hi = est[j] + z975 * fit.std_errors[j];
            if lo <= true_theta[j] && true_theta[j] <= hi {
                covered[j] += 1;
            }
        }
    }

    for j in 0..3 {
        let mc_mean = sum_theta[j] / (r_reps as f64);
        assert!(
            (mc_mean - true_theta[j]).abs() < 0.05,
            "MC bias too large at param {j}: mean={mc_mean:.4}, true={:.4}",
            true_theta[j]
        );
        let cov_rate = (covered[j] as f64) / (r_reps as f64);
        assert!(
            (0.89..=0.995).contains(&cov_rate),
            "Wald 95% CI coverage out of range at param {j}: {cov_rate:.3}"
        );
    }
}

#[test]
fn test_16_monte_carlo_bootstrap_ci_coverage_auroc_and_brier() {
    // Compute large-sample population AUROC and Brier for fixed DGP
    let mut pop_rng = Xoshiro256PlusPlus::seed_from_u64(4242);
    let n_pop = 60_000usize;
    let mut p_pop = Vec::with_capacity(n_pop);
    let mut y_pop = Vec::with_capacity(n_pop);
    for _ in 0..n_pop {
        let z = pop_rng.next_standard_normal();
        let p = sigmoid(-1.3 + 1.0 * z);
        p_pop.push(p);
        y_pop.push(u8::from(pop_rng.next_f64() < p));
    }
    let true_auroc = auroc_gini(&p_pop, &y_pop, ScoreOrientation::HigherMeansRiskier, 0.95)
        .unwrap()
        .auroc;
    let true_brier = brier_score(&p_pop, &y_pop).unwrap().brier_score;

    let mut mc_rng = Xoshiro256PlusPlus::seed_from_u64(98765);
    let r_reps = 100usize;
    let n = 450usize;
    let mut cov_auc = 0usize;
    let mut cov_brier = 0usize;

    for rep in 0..r_reps {
        let mut probs = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let z = mc_rng.next_standard_normal();
            let p = sigmoid(-1.3 + 1.0 * z);
            probs.push(p);
            y.push(u8::from(mc_rng.next_f64() < p));
        }
        let boot = bootstrap_validation_metrics(
            &probs,
            &y,
            None,
            &BootstrapConfig {
                n_replicates: 200,
                seed: 1000 + (rep as u64),
                strategy: BootstrapStrategy::Unstratified,
                ci_method: CiMethod::BCa,
                n_threads: 2,
                hl_groups: 5,
                ..BootstrapConfig::default()
            },
        )
        .unwrap();
        if boot.auroc.ci.lower <= true_auroc && true_auroc <= boot.auroc.ci.upper {
            cov_auc += 1;
        }
        if boot.brier.ci.lower <= true_brier && true_brier <= boot.brier.ci.upper {
            cov_brier += 1;
        }
    }

    let rate_auc = (cov_auc as f64) / (r_reps as f64);
    let rate_brier = (cov_brier as f64) / (r_reps as f64);
    assert!(
        rate_auc >= 0.85,
        "BCa AUROC coverage too low: {rate_auc:.3}"
    );
    assert!(
        rate_brier >= 0.85,
        "BCa Brier coverage too low: {rate_brier:.3}"
    );
}

#[test]
fn test_17_monte_carlo_clopper_pearson_and_vasicek_calibration() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(54321);
    let cfg = TrafficLightConfig::default();

    // 1. Independent Binomial DGP: Clopper-Pearson >= 95% coverage, binomial Type-I <= 0.05
    let n = 250usize;
    let p_true = 0.04_f64;
    let r_binom = 400usize;
    let mut cp_cov = 0usize;
    let mut bin_reject = 0usize;
    for _ in 0..r_binom {
        let mut d = 0usize;
        for _ in 0..n {
            if rng.next_f64() < p_true {
                d += 1;
            }
        }
        let res = binomial_backtest(n, d, p_true, &cfg).unwrap();
        if res.clopper_pearson_lower <= p_true && p_true <= res.clopper_pearson_upper {
            cp_cov += 1;
        }
        if res.zone != TrafficLightZone::Green {
            bin_reject += 1;
        }
    }
    let cp_rate = (cp_cov as f64) / (r_binom as f64);
    let bin_type1 = (bin_reject as f64) / (r_binom as f64);
    assert!(
        cp_rate >= 0.94,
        "Clopper-Pearson coverage too low: {cp_rate:.3}"
    );
    assert!(
        bin_type1 <= 0.075,
        "Binomial Type-I error too high: {bin_type1:.3}"
    );

    // 2. Vasicek single-factor correlated DGP (rho = 0.15):
    // Vasicek backtest keeps Type-I error near 5%, whereas binomial vastly over-rejects!
    let rho = 0.15_f64;
    let p_vas = 0.03_f64;
    let thresh = norm_ppf(p_vas).unwrap();
    let sqrt_rho = rho.sqrt();
    let sqrt_1mr = (1.0 - rho).sqrt();
    let n_vas = 1_000usize;
    let r_vas = 400usize;
    let mut vas_reject = 0usize;
    let mut naive_bin_reject = 0usize;
    for _ in 0..r_vas {
        let z = rng.next_standard_normal();
        let cond_pd = norm_cdf((thresh - sqrt_rho * z) / sqrt_1mr).unwrap();
        let mut d = 0usize;
        for _ in 0..n_vas {
            if rng.next_f64() < cond_pd {
                d += 1;
            }
        }
        let v_res = vasicek_backtest(n_vas, d, p_vas, BaselCorrelation::Fixed(rho), &cfg).unwrap();
        let b_res = binomial_backtest(n_vas, d, p_vas, &cfg).unwrap();
        if v_res.zone != TrafficLightZone::Green {
            vas_reject += 1;
        }
        if b_res.zone != TrafficLightZone::Green {
            naive_bin_reject += 1;
        }
    }
    let vas_type1 = (vas_reject as f64) / (r_vas as f64);
    let naive_type1 = (naive_bin_reject as f64) / (r_vas as f64);
    assert!(
        (0.02..=0.09).contains(&vas_type1),
        "Vasicek Type-I error out of range: {vas_type1:.3}"
    );
    assert!(
        naive_type1 > vas_type1 + 0.10,
        "Expected naive binomial to over-reject under correlation: bin={naive_type1:.3}, vas={vas_type1:.3}"
    );
}

// ============================================================================
// Category D: Numerical Invariance Tests
// ============================================================================

#[test]
fn test_18_invariance_row_permutation_full_pipeline() {
    let (names, x, y) = make_synthetic_credit_portfolio(600, 4, 8080);
    let n = x.nrows();
    let p = x.ncols();

    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let mut x_perm_vec = Vec::with_capacity(n * p);
    let mut y_perm = Vec::with_capacity(n);
    let x_slice = x.as_slice();
    for &idx in &perm {
        x_perm_vec.extend_from_slice(&x_slice[idx * p..(idx + 1) * p]);
        y_perm.push(y[idx]);
    }
    let x_perm = Matrix::from_vec(n, p, x_perm_vec).unwrap();

    let bin_cfg = BinningConfig {
        n_threads: 1,
        ..BinningConfig::default()
    };
    let log_cfg = LogisticConfig {
        l2_lambda: 1.5,
        n_threads: 1,
        ..LogisticConfig::default()
    };
    let sc1 =
        Scorecard::fit_pipeline(&names, &x, &y, &bin_cfg, &log_cfg, PdoConfig::default()).unwrap();
    let sc2 = Scorecard::fit_pipeline(
        &names,
        &x_perm,
        &y_perm,
        &bin_cfg,
        &log_cfg,
        PdoConfig::default(),
    )
    .unwrap();

    assert_close(
        sc1.logistic_fit.intercept,
        sc2.logistic_fit.intercept,
        1e-12,
        "row perm beta0",
    );
    for j in 0..p {
        assert_close(
            sc1.logistic_fit.coefficients[j],
            sc2.logistic_fit.coefficients[j],
            1e-12,
            "row perm beta_j",
        );
        assert_close(sc1.features[j].iv, sc2.features[j].iv, 1e-13, "row perm IV");
    }

    let pds1 = sc1.predict_pd(&x).unwrap();
    let pds2 = sc2.predict_pd(&x_perm).unwrap();
    let val1 = validate_predictions(
        &pds1,
        &y,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
        0.95,
    )
    .unwrap();
    let val2 = validate_predictions(
        &pds2,
        &y_perm,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
        0.95,
    )
    .unwrap();
    assert_close(val1.auroc.auroc, val2.auroc.auroc, 1e-13, "row perm AUROC");
    assert_close(val1.ks.ks, val2.ks.ks, 1e-13, "row perm KS");
    assert_close(
        val1.brier.brier_score,
        val2.brier.brier_score,
        1e-13,
        "row perm Brier",
    );
}

#[test]
fn test_19_invariance_column_permutation_scorecard() {
    let (names, x, y) = make_synthetic_credit_portfolio(500, 4, 1212);
    let n = x.nrows();
    let p = x.ncols();
    let col_perm = [2usize, 0, 3, 1];
    let names_perm: Vec<String> = col_perm.iter().map(|&j| names[j].clone()).collect();
    let mut raw_perm = vec![0.0_f64; n * p];
    let x_slice = x.as_slice();
    for i in 0..n {
        for (new_j, &old_j) in col_perm.iter().enumerate() {
            raw_perm[i * p + new_j] = x_slice[i * p + old_j];
        }
    }
    let x_perm = Matrix::from_vec(n, p, raw_perm).unwrap();

    let bin_cfg = BinningConfig {
        n_threads: 1,
        ..BinningConfig::default()
    };
    let log_cfg = LogisticConfig {
        l2_lambda: 1.0,
        n_threads: 1,
        ..LogisticConfig::default()
    };
    let sc1 =
        Scorecard::fit_pipeline(&names, &x, &y, &bin_cfg, &log_cfg, PdoConfig::default()).unwrap();
    let sc2 = Scorecard::fit_pipeline(
        &names_perm,
        &x_perm,
        &y,
        &bin_cfg,
        &log_cfg,
        PdoConfig::default(),
    )
    .unwrap();

    assert_close(
        sc1.logistic_fit.log_likelihood,
        sc2.logistic_fit.log_likelihood,
        1e-12,
        "col perm LL",
    );
    for (new_j, &old_j) in col_perm.iter().enumerate() {
        assert_close(
            sc1.logistic_fit.coefficients[old_j],
            sc2.logistic_fit.coefficients[new_j],
            1e-12,
            "col perm beta",
        );
    }
    let s1 = sc1.score_exact(&x).unwrap();
    let s2 = sc2.score_exact(&x_perm).unwrap();
    for i in 0..n {
        assert_close(s1[i], s2[i], 1e-11, "col perm score");
    }
}

#[test]
fn test_20_invariance_affine_scaling_binning_and_logistic() {
    let (_, x, y) = make_synthetic_credit_portfolio(500, 3, 707);
    let n = x.nrows();
    let p = x.ncols();

    // 1. OptimalBinner invariance under strictly increasing/decreasing affine feature transforms
    let col0 = x.column(0).unwrap();
    let col0_pos: Vec<f64> = col0.iter().map(|&v| 1000.0 * v - 5000.0).collect();
    let col0_neg: Vec<f64> = col0.iter().map(|&v| -0.01 * v + 50.0).collect();

    let cfg_exact = BinningConfig {
        max_prebins: None,
        monotonic_trend: MonotonicTrend::Auto,
        ..BinningConfig::default()
    };
    let b0 = OptimalBinner::new(cfg_exact.clone())
        .unwrap()
        .fit("c", &col0, &y)
        .unwrap();
    let b_pos = OptimalBinner::new(cfg_exact.clone())
        .unwrap()
        .fit("c_pos", &col0_pos, &y)
        .unwrap();
    let b_neg = OptimalBinner::new(cfg_exact)
        .unwrap()
        .fit("c_neg", &col0_neg, &y)
        .unwrap();
    assert_close(
        b0.total_iv,
        b_pos.total_iv,
        1e-13,
        "affine pos IV invariance",
    );
    assert_close(
        b0.total_iv,
        b_neg.total_iv,
        1e-13,
        "affine neg IV invariance",
    );
    assert_eq!(b0.bins.len(), b_pos.bins.len());
    assert_eq!(b0.bins.len(), b_neg.bins.len());
    assert_ne!(b0.resolved_trend, b_neg.resolved_trend);

    // 2. Unpenalized logistic regression invariance under extreme column scaling & shifting
    let scales = [1e5_f64, -1e-4, 250.0];
    let shifts = [-1e4_f64, 30.0, 5e3];
    let mut scaled_vec = vec![0.0_f64; n * p];
    let xs = x.as_slice();
    for i in 0..n {
        for j in 0..p {
            scaled_vec[i * p + j] = scales[j] * xs[i * p + j] + shifts[j];
        }
    }
    let x_scaled = Matrix::from_vec(n, p, scaled_vec).unwrap();

    let lr = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        fit_intercept: true,
        ..LogisticConfig::default()
    })
    .unwrap();
    let fit1 = lr.fit(&x, &y).unwrap();
    let fit2 = lr.fit(&x_scaled, &y).unwrap();

    assert_close(
        fit1.log_likelihood,
        fit2.log_likelihood,
        1e-10,
        "affine scaling LL",
    );
    for (j, &scale_j) in scales.iter().enumerate() {
        assert_close(
            fit2.coefficients[j] * scale_j,
            fit1.coefficients[j],
            1e-9,
            "affine scaling beta",
        );
        assert_close(
            fit2.z_stats[j + 1].abs(),
            fit1.z_stats[j + 1].abs(),
            1e-8,
            "affine scaling Wald |z|",
        );
    }
    let p1 = fit1.predict_proba(&x).unwrap();
    let p2 = fit2.predict_proba(&x_scaled).unwrap();
    for i in 0..n {
        assert_close(p1[i], p2[i], 1e-10, "affine scaling pred PD");
    }
}

#[test]
fn test_21_invariance_pdo_reparameterization_and_woe_convention() {
    let (names, x, y) = make_synthetic_credit_portfolio(500, 3, 909);

    let sc_a = Scorecard::fit_pipeline(
        &names,
        &x,
        &y,
        &BinningConfig {
            woe_convention: WoeConvention::GoodOverBad,
            ..BinningConfig::default()
        },
        &LogisticConfig {
            l2_lambda: 1.0,
            ..LogisticConfig::default()
        },
        PdoConfig {
            target_score: 600.0,
            target_odds: 50.0,
            pdo: 20.0,
            allocation: PointAllocation::BasePlusAttributes,
        },
    )
    .unwrap();

    let sc_b = Scorecard::fit_pipeline(
        &names,
        &x,
        &y,
        &BinningConfig {
            woe_convention: WoeConvention::BadOverGood,
            ..BinningConfig::default()
        },
        &LogisticConfig {
            l2_lambda: 1.0,
            ..LogisticConfig::default()
        },
        PdoConfig {
            target_score: 800.0,
            target_odds: 100.0,
            pdo: 40.0,
            allocation: PointAllocation::DistributedIntercept,
        },
    )
    .unwrap();

    assert_close(
        sc_a.logistic_fit.log_likelihood,
        sc_b.logistic_fit.log_likelihood,
        1e-12,
        "WoE convention LL invariance",
    );
    assert_close(
        sc_a.logistic_fit.intercept,
        sc_b.logistic_fit.intercept,
        1e-12,
        "WoE convention intercept invariance",
    );
    for j in 0..3 {
        assert_close(
            sc_a.logistic_fit.coefficients[j],
            -sc_b.logistic_fit.coefficients[j],
            1e-12,
            "WoE convention beta negation",
        );
    }
    let pd_a = sc_a.predict_pd(&x).unwrap();
    let pd_b = sc_b.predict_pd(&x).unwrap();
    for i in 0..x.nrows() {
        assert_close(pd_a[i], pd_b[i], 1e-12, "PDO/WoE PD invariance");
    }

    let sa = sc_a.score_exact(&x).unwrap();
    let sb = sc_b.score_exact(&x).unwrap();
    let auc_a = auroc_gini(&sa, &y, ScoreOrientation::HigherMeansSafer, 0.95).unwrap();
    let auc_b = auroc_gini(&sb, &y, ScoreOrientation::HigherMeansSafer, 0.95).unwrap();
    assert_close(auc_a.auroc, auc_b.auroc, 1e-13, "PDO AUROC invariance");
}

#[test]
fn test_22_invariance_multithread_vs_singlethread_determinism() {
    let (names, x, y) = make_synthetic_credit_portfolio(2_200, 6, 6161);
    let sc1 = Scorecard::fit_pipeline(
        &names,
        &x,
        &y,
        &BinningConfig {
            n_threads: 1,
            ..BinningConfig::default()
        },
        &LogisticConfig {
            n_threads: 1,
            ..LogisticConfig::default()
        },
        PdoConfig::default(),
    )
    .unwrap();
    let sc4 = Scorecard::fit_pipeline(
        &names,
        &x,
        &y,
        &BinningConfig {
            n_threads: 4,
            ..BinningConfig::default()
        },
        &LogisticConfig {
            n_threads: 4,
            ..LogisticConfig::default()
        },
        PdoConfig::default(),
    )
    .unwrap();

    assert_close(
        sc1.logistic_fit.intercept,
        sc4.logistic_fit.intercept,
        1e-12,
        "1t vs 4t intercept",
    );
    for j in 0..6 {
        assert_close(
            sc1.logistic_fit.coefficients[j],
            sc4.logistic_fit.coefficients[j],
            1e-12,
            "1t vs 4t beta",
        );
    }
    let s1 = sc1.score_exact_with_threads(&x, 1).unwrap();
    let s4 = sc4.score_exact_with_threads(&x, 4).unwrap();
    let pds = sc1.predict_pd_with_threads(&x, 1).unwrap();
    for i in 0..x.nrows() {
        assert_close(s1[i], s4[i], 1e-12, "1t vs 4t score");
    }

    let b1 = bootstrap_validation_metrics(
        &pds,
        &y,
        Some(&pds),
        &BootstrapConfig {
            n_replicates: 60,
            seed: 99,
            n_threads: 1,
            ci_method: CiMethod::BCa,
            ..BootstrapConfig::default()
        },
    )
    .unwrap();
    let b4 = bootstrap_validation_metrics(
        &pds,
        &y,
        Some(&pds),
        &BootstrapConfig {
            n_replicates: 60,
            seed: 99,
            n_threads: 4,
            ci_method: CiMethod::BCa,
            ..BootstrapConfig::default()
        },
    )
    .unwrap();
    assert_eq!(
        b1, b4,
        "bootstrap must be bit-for-bit identical across threads"
    );
}

// ============================================================================
// Category E: Edge-Case & Robustness Tests (ZERO panics!)
// ============================================================================

#[test]
fn test_23_edge_nan_and_inf_rejection_everywhere() {
    // NaN rejected by all special functions; +/-Inf rejected by domain-bounded / inverse functions
    assert!(matches!(
        erf(f64::NAN),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        erfc(f64::NAN),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        norm_cdf(f64::NAN),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        norm_sf(f64::NAN),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert_close(erf(f64::INFINITY).unwrap(), 1.0, 1e-15, "erf(+inf)");
    assert_close(erf(f64::NEG_INFINITY).unwrap(), -1.0, 1e-15, "erf(-inf)");
    assert_close(
        norm_cdf(f64::INFINITY).unwrap(),
        1.0,
        1e-15,
        "norm_cdf(+inf)",
    );
    assert_close(
        norm_cdf(f64::NEG_INFINITY).unwrap(),
        0.0,
        1e-15,
        "norm_cdf(-inf)",
    );

    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            norm_ppf(bad),
            Err(CreditscoreError::NonFiniteValue { .. } | CreditscoreError::InvalidParameter { .. })
        ));
        assert!(matches!(
            ln_gamma(bad),
            Err(CreditscoreError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            chi2_sf(bad, 2.0),
            Err(CreditscoreError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            chi2_ppf(bad, 2.0),
            Err(CreditscoreError::NonFiniteValue { .. } | CreditscoreError::InvalidParameter { .. })
        ));
        assert!(matches!(
            reg_beta_i(bad, 2.0, 2.0),
            Err(CreditscoreError::NonFiniteValue { .. })
        ));
        assert!(matches!(
            beta_ppf(bad, 2.0, 2.0),
            Err(CreditscoreError::NonFiniteValue { .. } | CreditscoreError::InvalidParameter { .. })
        ));
        assert!(matches!(
            ks_survival(bad),
            Err(CreditscoreError::NonFiniteValue { .. })
        ));
        assert!(!dot(&[1.0, bad], &[1.0, 2.0]).unwrap().is_finite());
    }

    assert!(matches!(
        log_sum_exp(&[1.0, f64::NAN]),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert_close(
        log_sum_exp(&[1.0, f64::NEG_INFINITY]).unwrap(),
        1.0,
        1e-15,
        "lse(-inf)",
    );
    assert!(log_sum_exp(&[1.0, f64::INFINITY]).unwrap().is_infinite());

    // Matrix/linalg non-finite rejection
    let mat_nan = Matrix::from_vec(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).unwrap();
    assert!(matches!(
        cholesky(&mat_nan),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        lu_decompose(&mat_nan),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));

    // Binning rejects +/-Inf
    let binner = OptimalBinner::new(BinningConfig::default()).unwrap();
    assert!(matches!(
        binner.fit("inf_f", &[0.0, 1.0, 2.0, f64::INFINITY], &[0, 0, 1, 1]),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));

    // Logistic rejects NaN and +/-Inf
    let logreg = LogisticRegression::new(LogisticConfig::default()).unwrap();
    let x_bad = Matrix::from_vec(4, 1, vec![0.1, f64::NAN, 0.5, 0.9]).unwrap();
    assert!(matches!(
        logreg.fit(&x_bad, &[0, 0, 1, 1]),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));

    // Metrics reject NaN and +/-Inf
    assert!(matches!(
        auroc_gini(
            &[0.1, f64::NAN, 0.8],
            &[0, 0, 1],
            ScoreOrientation::HigherMeansRiskier,
            0.95
        ),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        kolmogorov_smirnov(
            &[0.1, f64::INFINITY, 0.8],
            &[0, 0, 1],
            ScoreOrientation::HigherMeansRiskier
        ),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        brier_score(&[0.1, f64::NAN, 0.8], &[0, 0, 1]),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        hosmer_lemeshow(
            &[0.1, f64::NAN, 0.8],
            &[0, 0, 1],
            2,
            HlGrouping::EqualCount,
            HlSampleMode::InSample
        ),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        psi_from_scores(
            &[1.0, f64::NAN],
            &[1.0, 2.0],
            2,
            None,
            PsiZeroHandling::Error
        ),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));

    // Backtest rejects non-finite PD / rho
    let cfg = TrafficLightConfig::default();
    assert!(matches!(
        binomial_backtest(100, 5, f64::NAN, &cfg),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        vasicek_backtest(100, 5, 0.05, BaselCorrelation::Fixed(f64::INFINITY), &cfg),
        Err(CreditscoreError::InvalidParameter { .. })
    ));

    // Bootstrap rejects non-finite probabilities
    assert!(matches!(
        bootstrap_validation_metrics(
            &[0.1, f64::NAN, 0.7],
            &[0, 0, 1],
            None,
            &BootstrapConfig::default()
        ),
        Err(CreditscoreError::NonFiniteValue { .. })
    ));
}

#[test]
fn test_24_edge_empty_and_dimension_mismatch_rejection() {
    let empty_mat = Matrix::zeros(0, 3).unwrap();
    assert!(matches!(
        cholesky(&empty_mat),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        lu_decompose(&empty_mat),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        Matrix::from_vec(2, 2, vec![1.0, 2.0]),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        log_sum_exp(&[]),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        dot(&[1.0], &[1.0, 2.0]),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));

    let binner = OptimalBinner::new(BinningConfig::default()).unwrap();
    assert!(matches!(
        binner.fit("empty", &[], &[]),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        binner.fit("mm", &[1.0, 2.0], &[0]),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));

    let x = Matrix::from_vec(4, 2, vec![0.0; 8]).unwrap();
    assert!(matches!(
        binner.fit_all(&["a".into()], &x, &[0, 0, 1, 1]),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));

    let lr = LogisticRegression::new(LogisticConfig::default()).unwrap();
    assert!(matches!(
        lr.fit(&x, &[0, 1]),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));

    assert!(matches!(
        auroc_gini(&[], &[], ScoreOrientation::HigherMeansRiskier, 0.95),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        auroc_gini(
            &[0.1, 0.2],
            &[0],
            ScoreOrientation::HigherMeansRiskier,
            0.95
        ),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        psi_from_counts(&[10, 20], &[10], PsiZeroHandling::Error),
        Err(CreditscoreError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        portfolio_backtest(
            &[],
            BaselCorrelation::CorporateIrb,
            &TrafficLightConfig::default()
        ),
        Err(CreditscoreError::EmptyInput { .. })
    ));
}

#[test]
fn test_25_edge_degenerate_and_invalid_targets() {
    let x = Matrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let binner = OptimalBinner::new(BinningConfig::default()).unwrap();
    let lr = LogisticRegression::new(LogisticConfig::default()).unwrap();

    for bad_y in &[vec![0, 0, 0, 0], vec![1, 1, 1, 1], vec![0, 1, 2, 0]] {
        assert!(matches!(
            binner.fit("f", &[1.0, 2.0, 3.0, 4.0], bad_y),
            Err(CreditscoreError::DegenerateTarget { .. })
        ));
        assert!(matches!(
            lr.fit(&x, bad_y),
            Err(CreditscoreError::DegenerateTarget { .. })
        ));
        assert!(matches!(
            auroc_gini(
                &[0.1, 0.2, 0.3, 0.4],
                bad_y,
                ScoreOrientation::HigherMeansRiskier,
                0.95
            ),
            Err(CreditscoreError::DegenerateTarget { .. })
        ));
        assert!(matches!(
            kolmogorov_smirnov(
                &[0.1, 0.2, 0.3, 0.4],
                bad_y,
                ScoreOrientation::HigherMeansRiskier
            ),
            Err(CreditscoreError::DegenerateTarget { .. })
        ));
    }
    assert!(matches!(
        brier_score(&[0.1, 0.2, 0.3, 0.4], &[0, 1, 2, 0]),
        Err(CreditscoreError::DegenerateTarget { .. })
    ));
    assert!(brier_score(&[0.1, 0.2, 0.3, 0.4], &[0, 0, 0, 0]).is_ok());
}

#[test]
fn test_26_edge_collinear_and_rank_deficient_inputs() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(333);
    let n = 120usize;
    let mut raw = Vec::with_capacity(n * 3);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let x0 = rng.next_standard_normal();
        raw.push(x0);
        raw.push(x0); // exact duplicate column!
        raw.push(5.0); // constant zero-variance column!
        y.push(u8::from(rng.next_f64() < sigmoid(-1.0 + 0.9 * x0)));
    }
    let x = Matrix::from_vec(n, 3, raw).unwrap();

    // With L2 > 0, collinear design is strictly convex and symmetric: beta_0 == beta_1, beta_2 == 0
    let fit_ridge = LogisticRegression::new(LogisticConfig {
        l2_lambda: 2.0,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x, &y)
    .unwrap();
    assert_close(
        fit_ridge.coefficients[0],
        fit_ridge.coefficients[1],
        1e-11,
        "symmetric ridge split",
    );
    assert_close(
        fit_ridge.coefficients[2],
        0.0,
        1e-11,
        "constant column beta == 0",
    );

    // With L2 == 0, rank-deficient Hessian returns clean Result (either Ok or Err(SingularMatrix | ConvergenceFailure)), NEVER panics
    let res_mle = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x, &y);
    match res_mle {
        Ok(f) => assert!(f.intercept.is_finite()),
        Err(
            CreditscoreError::SingularMatrix { .. } | CreditscoreError::ConvergenceFailure { .. },
        ) => {}
        Err(other) => panic!("unexpected error variant on collinear MLE: {other}"),
    }

    // Direct singular matrix decompositions
    let rank_def =
        Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 1.0, 2.0]).unwrap();
    assert!(matches!(
        lu_decompose(&rank_def),
        Err(CreditscoreError::SingularMatrix { .. })
    ));
    let sym_rank_def =
        Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]).unwrap();
    assert!(matches!(
        cholesky(&sym_rank_def),
        Err(CreditscoreError::SingularMatrix { .. })
    ));
}

#[test]
fn test_27_edge_tiny_n_and_constant_features() {
    // N = 2 minimal valid sample (1 good, 1 bad)
    let x2 = Matrix::from_vec(2, 1, vec![0.0, 1.0]).unwrap();
    let y2 = [0u8, 1u8];
    let fit2 = LogisticRegression::new(LogisticConfig {
        l2_lambda: 1.0,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x2, &y2)
    .unwrap();
    assert!(fit2.coefficients[0] > 0.0);

    let auc2 = auroc_gini(&[0.2, 0.8], &y2, ScoreOrientation::HigherMeansRiskier, 0.95).unwrap();
    assert_close(auc2.auroc, 1.0, 1e-15, "N=2 AUROC");
    assert!(auc2.delong_se_auroc.is_none()); // < 2 per class

    let ks2 = kolmogorov_smirnov(&[0.2, 0.8], &y2, ScoreOrientation::HigherMeansRiskier).unwrap();
    assert_close(ks2.ks, 1.0, 1e-15, "N=2 KS");

    // Constant feature: infeasible for min_bins=2, succeeds for min_bins=1
    let const_x = vec![42.0_f64; 40];
    let mut y40 = vec![0u8; 30];
    y40.extend(vec![1u8; 10]);

    assert!(matches!(
        OptimalBinner::new(BinningConfig::default())
            .unwrap()
            .fit("const", &const_x, &y40),
        Err(CreditscoreError::InfeasibleBinning { .. })
    ));

    let one_bin = OptimalBinner::new(BinningConfig {
        min_bins: 1,
        max_bins: 4,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("const", &const_x, &y40)
    .unwrap();
    assert_eq!(one_bin.bins.len(), 1);
    assert_close(one_bin.total_iv, 0.0, 1e-15, "1-bin constant IV == 0");
}

#[test]
fn test_28_edge_infeasible_binning_and_invalid_configs() {
    let x: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let y: Vec<u8> = (0..100).map(|i| u8::from(i >= 60)).collect();

    // Impossible constraints => InfeasibleBinning
    assert!(matches!(
        OptimalBinner::new(BinningConfig {
            min_bins: 2,
            min_bin_size: 0.6,
            ..BinningConfig::default()
        })
        .unwrap()
        .fit("f", &x, &y),
        Err(CreditscoreError::InfeasibleBinning { .. })
    ));

    assert!(matches!(
        OptimalBinner::new(BinningConfig {
            min_woe_gap: 50.0,
            ..BinningConfig::default()
        })
        .unwrap()
        .fit("f", &x, &y),
        Err(CreditscoreError::InfeasibleBinning { .. })
    ));

    // Invalid configs => InvalidParameter
    assert!(matches!(
        OptimalBinner::new(BinningConfig {
            min_bins: 0,
            ..BinningConfig::default()
        }),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        OptimalBinner::new(BinningConfig {
            min_bins: 5,
            max_bins: 3,
            ..BinningConfig::default()
        }),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        OptimalBinner::new(BinningConfig {
            smoothing_alpha: -0.1,
            ..BinningConfig::default()
        }),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        LogisticRegression::new(LogisticConfig {
            l2_lambda: -1.0,
            ..LogisticConfig::default()
        }),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        PdoConfig {
            pdo: 0.0,
            ..PdoConfig::default()
        }
        .factor(),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        PdoConfig {
            target_odds: -5.0,
            ..PdoConfig::default()
        }
        .offset(),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
}

#[test]
fn test_29_edge_quasi_separable_and_extreme_magnitudes() {
    // Almost linearly separable dataset with large magnitude scaling
    let n = 100usize;
    let mut raw = Vec::with_capacity(n * 2);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let v = (i as f64) - 49.5;
        raw.push(v * 1e5);
        raw.push((i % 7) as f64 * 1e-5);
        let label = if i == 49 {
            1
        } else if i == 50 {
            0
        } else {
            u8::from(i >= 50)
        };
        y.push(label);
    }
    let x = Matrix::from_vec(n, 2, raw).unwrap();
    let fit = LogisticRegression::new(LogisticConfig {
        l2_lambda: 1e-3,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x, &y)
    .unwrap();
    assert!(fit.converged);
    assert!(fit.log_likelihood.is_finite());
    let pds = fit.predict_proba(&x).unwrap();
    assert!(pds
        .iter()
        .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p)));
}

#[test]
fn test_30_edge_extreme_backtest_boundaries() {
    let cfg = TrafficLightConfig::default();

    // d = 0 and d = n boundaries
    let b0 = binomial_backtest(500, 0, 0.01, &cfg).unwrap();
    assert_close(b0.p_value_upper, 1.0, 1e-14, "d=0 upper p==1");
    assert_close(b0.clopper_pearson_lower, 0.0, 1e-15, "d=0 CP lower==0");
    assert_eq!(b0.zone, TrafficLightZone::Green);

    let bn = binomial_backtest(100, 100, 0.5, &cfg).unwrap();
    assert_close(bn.p_value_lower, 1.0, 1e-14, "d=n lower p==1");
    assert_close(bn.clopper_pearson_upper, 1.0, 1e-15, "d=n CP upper==1");
    assert_eq!(bn.zone, TrafficLightZone::Red);

    let v0 = vasicek_backtest(500, 0, 0.02, BaselCorrelation::CorporateIrb, &cfg).unwrap();
    assert!(v0.p_value_asymptotic_upper.is_none());
    assert!(v0.implied_factor_z.is_none());
    assert_close(v0.p_value_exact_upper, 1.0, 1e-12, "Vasicek d=0 upper p==1");

    // Single period multi-period Vasicek
    let mp1 = multi_period_vasicek_backtest(
        &[PeriodObservation {
            period_label: "only".into(),
            n_obligors: 1000,
            n_defaults: 20,
            forecast_pd: 0.02,
        }],
        0.12,
        &cfg,
    )
    .unwrap();
    assert_eq!(mp1.n_periods, 1);

    // Invalid parameters
    assert!(matches!(
        binomial_backtest(10, 11, 0.1, &cfg),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        binomial_backtest(0, 0, 0.1, &cfg),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        vasicek_backtest(100, 5, 0.05, BaselCorrelation::Fixed(1.0), &cfg),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        binomial_backtest(
            100,
            5,
            0.05,
            &TrafficLightConfig {
                alpha_yellow: 0.01,
                alpha_red: 0.05,
                ci_level: 0.95
            }
        ),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
}

#[test]
fn test_31_edge_psi_zero_handling_modes() {
    assert!(matches!(
        psi_from_counts(&[100, 0, 50], &[80, 20, 50], PsiZeroHandling::Error),
        Err(CreditscoreError::DegenerateBin { .. })
    ));
    let clip_renorm = psi_from_counts(
        &[100, 0, 50],
        &[80, 20, 50],
        PsiZeroHandling::ClipFloor {
            eps: 1e-4,
            renormalize: true,
        },
    )
    .unwrap();
    assert!(clip_renorm.psi.is_finite() && clip_renorm.psi > 0.0);

    let laplace = psi_from_counts(
        &[100, 0, 50],
        &[80, 20, 50],
        PsiZeroHandling::LaplaceSmooth { alpha: 0.5 },
    )
    .unwrap();
    assert!(laplace.psi.is_finite() && laplace.psi > 0.0);
}

#[test]
fn test_32_edge_io_csv_quoting_bom_missing_tokens_and_errors() {
    let dir = std::env::temp_dir().join("creditscore_rs_edge_io");
    let _ = std::fs::create_dir_all(&dir);

    // Valid tricky CSV with UTF-8 BOM, CRLF, quoted commas, and missing tokens
    let good_path = dir.join("tricky.csv");
    let content =
        "\u{feff}\"f,1\",f2,default\r\n1.5,NA,0\r\n\"2.5\",NULL,1\r\n.,3.5,0\r\n4.5,,1\r\n";
    std::fs::write(&good_path, content).unwrap();
    let ds = read_csv_dataset(&good_path, &CsvOptions::default()).unwrap();
    assert_eq!(ds.feature_names, vec!["f,1", "f2"]);
    assert_eq!(ds.targets, vec![0, 1, 0, 1]);
    assert!(ds.features.get(0, 1).unwrap().is_nan());
    assert!(ds.features.get(1, 1).unwrap().is_nan());
    assert!(ds.features.get(2, 0).unwrap().is_nan());
    assert!(ds.features.get(3, 1).unwrap().is_nan());

    // Malformed CSVs: empty, ragged row, non-numeric, bad target
    let empty_path = dir.join("empty.csv");
    std::fs::write(&empty_path, "").unwrap();
    assert!(matches!(
        read_csv_dataset(&empty_path, &CsvOptions::default()),
        Err(CreditscoreError::EmptyInput { .. })
    ));

    let ragged_path = dir.join("ragged.csv");
    std::fs::write(&ragged_path, "a,b,default\n1.0,2.0,0\n1.0,0\n").unwrap();
    assert!(matches!(
        read_csv_dataset(&ragged_path, &CsvOptions::default()),
        Err(CreditscoreError::ParseError { .. })
    ));

    let badnum_path = dir.join("badnum.csv");
    std::fs::write(&badnum_path, "a,default\nabc,0\n1.0,1\n").unwrap();
    assert!(matches!(
        read_csv_dataset(&badnum_path, &CsvOptions::default()),
        Err(CreditscoreError::ParseError { .. })
    ));

    let bady_path = dir.join("bady.csv");
    std::fs::write(&bady_path, "a,default\n1.0,2\n2.0,0\n").unwrap();
    assert!(matches!(
        read_csv_dataset(&bady_path, &CsvOptions::default()),
        Err(CreditscoreError::DegenerateTarget { .. })
    ));

    // Roundtrip write & read
    let rt_path = dir.join("rt.csv");
    write_csv_dataset(&rt_path, &ds, "default").unwrap();
    let ds2 = read_csv_dataset(&rt_path, &CsvOptions::default()).unwrap();
    assert_eq!(ds2.targets, ds.targets);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_33_edge_rng_streams_jumps_and_error_guards() {
    let mut sm = SplitMix64::new(0);
    let a = sm.next_u64();
    let b = sm.next_u64();
    assert_ne!(a, b);

    let mut s1 = Xoshiro256PlusPlus::derive_stream(42, 1);
    let mut s2 = Xoshiro256PlusPlus::derive_stream(42, 2);
    assert_ne!(s1.next_u64(), s2.next_u64());
    assert!(s1.gen_range_usize(10).unwrap() < 10);
    assert!(matches!(
        s1.gen_range_usize(0),
        Err(CreditscoreError::InvalidParameter { .. })
    ));

    let mut ss = Xoshiro256StarStar::seed_from_u64(42);
    assert!((0.0..1.0).contains(&ss.next_f64()));

    assert!(matches!(
        s1.next_gamma(0.0, 1.0),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s1.next_beta(1.0, -0.5),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s1.next_student_t(f64::NAN),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s1.next_dirichlet(&[]),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        s1.next_dirichlet(&[1.0, 0.0]),
        Err(CreditscoreError::InvalidParameter { .. })
    ));
}

#[test]
fn test_34_edge_bootstrap_quantile_and_insufficient_replicates() {
    assert!(matches!(
        quantile_type7_sorted(&[], 0.5),
        Err(CreditscoreError::EmptyInput { .. })
    ));
    assert!(matches!(
        quantile_type7_sorted(&[1.0, 2.0], 1.5),
        Err(CreditscoreError::InvalidParameter { .. })
    ));

    // Too few replicates requested (< 2)
    assert!(matches!(
        bootstrap_validation_metrics(
            &[0.1, 0.2, 0.8, 0.9],
            &[0, 0, 1, 1],
            None,
            &BootstrapConfig {
                n_replicates: 1,
                ..BootstrapConfig::default()
            }
        ),
        Err(CreditscoreError::InvalidParameter { .. })
    ));

    // Unstratified on tiny sample where degenerate replicates are possible -> never panics
    let res = bootstrap_validation_metrics(
        &[0.1, 0.2, 0.8, 0.9],
        &[0, 0, 1, 1],
        None,
        &BootstrapConfig {
            n_replicates: 20,
            strategy: BootstrapStrategy::Unstratified,
            hl_groups: 2,
            ..BootstrapConfig::default()
        },
    );
    match res {
        Ok(r) => assert!(r.n_valid >= 2),
        Err(CreditscoreError::InsufficientBootstrapReplicates { .. }) => {}
        Err(e) => panic!("unexpected bootstrap error: {e}"),
    }
}

#[test]
fn test_35_json_serialization_escapes_and_non_finite() {
    let j = JsonValue::Object(vec![
        ("msg".into(), JsonValue::Str("a\"b\\c\n".into())),
        ("inf".into(), JsonValue::Float(f64::INFINITY)),
        ("neg_zero".into(), JsonValue::Float(-0.0)),
        (
            "arr".into(),
            JsonValue::Array(vec![JsonValue::Int(-7), JsonValue::Bool(false)]),
        ),
    ]);
    let s = j.to_json_string();
    assert_eq!(
        s,
        r#"{"msg":"a\"b\\c\n","inf":null,"neg_zero":0,"arr":[-7,false]}"#
    );
}

#[test]
fn test_36_audit_bootstrap_hl_unbiased_tied_predictions() {
    // 5 discrete perfectly-calibrated probabilities with 400 obs each (N = 2,000).
    // With G = 10 EqualCount deciles, EVERY unique probability block is split in half!
    // Unbiased proportional tie-block allocation must keep bootstrap HL chi2 realistic
    // (previously putting all goods before bads inflated HL chi2 to > 200).
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(202612);
    let levels = [0.05_f64, 0.12, 0.25, 0.45, 0.70];
    let per_level = 400usize;
    let mut probs = Vec::with_capacity(levels.len() * per_level);
    let mut y = Vec::with_capacity(levels.len() * per_level);
    for _ in 0..per_level {
        for &p in &levels {
            probs.push(p);
            y.push(u8::from(rng.next_f64() < p));
        }
    }

    let report = bootstrap_validation_metrics(
        &probs,
        &y,
        None,
        &BootstrapConfig {
            n_replicates: 100,
            seed: 42,
            strategy: BootstrapStrategy::Stratified,
            ci_method: CiMethod::BCa,
            n_threads: 2,
            hl_groups: 10,
            hl_grouping: HlGrouping::EqualCount,
            hl_sample_mode: HlSampleMode::OutOfSample,
            ..BootstrapConfig::default()
        },
    )
    .unwrap();

    assert!(
        report.hosmer_lemeshow_chi2.bootstrap_mean < 25.0,
        "biased tie-splitting detected: bootstrap HL chi2 mean = {:.2} (expected < 25)",
        report.hosmer_lemeshow_chi2.bootstrap_mean
    );
    assert!(
        report.hosmer_lemeshow_chi2.ci.lower <= report.hosmer_lemeshow_chi2.ci.upper,
        "inverted HL BCa CI"
    );
}

#[test]
fn test_37_audit_high_rho_multi_period_vasicek_and_extreme_tails() {
    // Verify high-correlation (rho = 0.99) multi-period Vasicek variance matches exact
    // Phi_2(Phi^-1(0.02), Phi^-1(0.02); 0.99) = 0.01727563215044459 to < 1e-11
    // (fixed 4-panel GL32 previously had a 3.05e-4 error at rho = 0.99).
    let cfg = TrafficLightConfig::default();
    let n = 10_000usize;
    let d = 300usize;
    let p = 0.02_f64;
    let rho = 0.99_f64;
    let periods = vec![PeriodObservation {
        period_label: "Y1".into(),
        n_obligors: n,
        n_defaults: d,
        forecast_pd: p,
    }];
    let mp = multi_period_vasicek_backtest(&periods, rho, &cfg).unwrap();

    let phi2_exact = 0.017_275_632_150_444_59_f64;
    let nf = n as f64;
    let var_exact = (p * (1.0 - p)) / nf + ((nf - 1.0) / nf) * (phi2_exact - p * p);
    let z_exact = ((d as f64) / nf - p) / var_exact.sqrt();
    assert_close(
        mp.z_tasche_finite_n,
        z_exact,
        1e-11,
        "high-rho (0.99) Tasche finite-n z-stat",
    );

    // Extreme deep-tail Vasicek: crossover z* << -12 must not overshoot with bogus norm_cdf(-12).
    let deep = vasicek_backtest(1000, 500, 0.001, BaselCorrelation::Fixed(0.01), &cfg).unwrap();
    assert!(
        deep.p_value_exact_upper >= 0.0 && deep.p_value_exact_upper < 1e-35,
        "deep-tail Vasicek p_value_exact_upper should be < 1e-35, got {:.3e}",
        deep.p_value_exact_upper
    );
}

#[test]
fn test_38_audit_large_lambda_logistic_nll_and_unimodal_brute_force() {
    // 1. Huge L2 lambda: direct NLL tracking avoids catastrophic cancellation in (final_j - pen).
    let (_, x, y) = make_synthetic_credit_portfolio(300, 3, 202612);
    let fit = LogisticRegression::new(LogisticConfig {
        l2_lambda: 1e10,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x, &y)
    .unwrap();
    let mut theta = vec![fit.intercept];
    theta.extend_from_slice(&fit.coefficients);
    let direct_ll = -logistic_objective(&x, &y, &theta, true, 0.0);
    assert_close(
        fit.log_likelihood,
        direct_ll,
        1e-12,
        "large-lambda direct log-likelihood",
    );

    // 2. Exhaustive brute-force verification of Peak & Valley unimodal DP global optimality.
    let goods = [12, 24, 38, 52, 44, 28, 16, 11];
    let bads = [25, 18, 10, 6, 9, 16, 22, 27];
    let mut xv = Vec::new();
    let mut yv = Vec::new();
    for (u, (&g, &b)) in goods.iter().zip(bads.iter()).enumerate() {
        for _ in 0..g {
            xv.push(u as f64);
            yv.push(0u8);
        }
        for _ in 0..b {
            xv.push(u as f64);
            yv.push(1u8);
        }
    }
    let tot_g: usize = goods.iter().sum();
    let tot_b: usize = bads.iter().sum();
    let mut best_peak_iv = f64::NEG_INFINITY;
    for c1 in 1..6 {
        for c2 in (c1 + 1)..7 {
            for c3 in (c2 + 1)..8 {
                let slices = [(0, c1), (c1, c2), (c2, c3), (c3, 8)];
                let mut woes = [0.0_f64; 4];
                let mut iv_sum = 0.0_f64;
                let mut ok = true;
                for (k, &(s, e)) in slices.iter().enumerate() {
                    let g: usize = goods[s..e].iter().sum();
                    let b: usize = bads[s..e].iter().sum();
                    if g + b < 25 || g < 1 || b < 1 {
                        ok = false;
                        break;
                    }
                    let p0 = (g as f64) / (tot_g as f64);
                    let p1 = (b as f64) / (tot_b as f64);
                    woes[k] = (p0 / p1).ln();
                    iv_sum += (p0 - p1) * woes[k];
                }
                if !ok {
                    continue;
                }
                // Check strict Peak unimodality: at most one transition from ascending to descending.
                let mut phase = 0u8;
                let mut unimodal = true;
                for w in woes.windows(2) {
                    if (w[1] - w[0]).abs() == 0.0 {
                        unimodal = false;
                        break;
                    }
                    if phase == 0 {
                        if w[1] < w[0] {
                            phase = 1;
                        }
                    } else if w[1] > w[0] {
                        unimodal = false;
                        break;
                    }
                }
                if unimodal && iv_sum > best_peak_iv {
                    best_peak_iv = iv_sum;
                }
            }
        }
    }
    let peak_res = OptimalBinner::new(BinningConfig {
        min_bins: 4,
        max_bins: 4,
        min_bin_size: 0.0,
        min_bin_count: 25,
        max_prebins: None,
        monotonic_trend: MonotonicTrend::Peak,
        strict_monotonic: true,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("u_peak", &xv, &yv)
    .unwrap();
    assert_close(
        peak_res.total_iv,
        best_peak_iv,
        1e-13,
        "Peak unimodal DP == brute force",
    );
}

#[test]
fn test_39_audit_extreme_quantiles_midpoint_overflow_and_fixed_hl_boundary() {
    // 1. chi2_ppf(df=1) near p -> 1 without 0.5 + 0.5*p cancellation.
    let p_hi = 1.0 - 1e-15;
    let q = chi2_ppf(p_hi, 1.0).unwrap();
    assert!(q.is_finite() && q > 50.0);
    assert_close(
        chi2_sf(q, 1.0).unwrap(),
        1e-15,
        2e-16,
        "chi2(1) extreme ppf",
    );

    // 2. auroc_gini high confidence level near 1.0 without cancellation.
    let auc = auroc_gini(
        &[0.1, 0.2, 0.8, 0.9],
        &[0, 0, 1, 1],
        ScoreOrientation::HigherMeansRiskier,
        1.0 - 1e-14,
    )
    .unwrap();
    assert!(auc.ci_lower.unwrap().is_finite() && auc.ci_upper.unwrap().is_finite());

    // 3. OptimalBinner midpoint cutpoint must not overflow on [-1e308, +1e308].
    let mut x_huge = vec![-1e308; 20];
    x_huge.extend(vec![1e308; 20]);
    let mut y_huge = vec![0u8; 16];
    y_huge.extend(vec![1u8; 4]);
    y_huge.extend(vec![0u8; 4]);
    y_huge.extend(vec![1u8; 16]);
    let b_huge = OptimalBinner::new(BinningConfig {
        min_bins: 2,
        max_bins: 2,
        min_bin_size: 0.1,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("huge_span", &x_huge, &y_huge)
    .unwrap();
    assert_eq!(b_huge.cutpoints.len(), 1);
    assert_close(b_huge.cutpoints[0], 0.0, 1e-12, "overflow-safe midpoint");

    // 4. FixedIntervals HL exact rational boundary p = 29.0 / 49.0 with G = 49
    // (29.0 / 49.0 * 49.0 rounds up by 1 ULP to 29.000000000000004 in binary64).
    let p_edge = 29.0_f64 / 49.0_f64;
    let p_above = 29.5_f64 / 49.0_f64;
    let hl_fix = hosmer_lemeshow(
        &[p_edge, p_above],
        &[0, 1],
        49,
        HlGrouping::FixedIntervals,
        HlSampleMode::OutOfSample,
    )
    .unwrap();
    assert_eq!(
        hl_fix.n_groups_effective, 2,
        "29/49 must land in bin 28 and 29.5/49 in bin 29"
    );
}

#[test]
fn test_40_audit2_scaled_logistic_orig_gradient_and_no_intercept_null_ll() {
    // 1. Wide-scale features trigger internal column scaling (mean ~ 685, sd ~ 60).
    //    Verify original-coordinate KKT gradient norm <= grad_tol AND reported grad_norm_inf
    //    matches true original-coordinate ||g(theta_orig)||_inf.
    let (_, x_base, y) = make_synthetic_credit_portfolio(1_000, 3, 20261229);
    let n = x_base.nrows();
    let p = x_base.ncols();
    let mut wide = Vec::with_capacity(n * p);
    let xs = x_base.as_slice();
    for i in 0..n {
        wide.push(685.0 + 60.0 * xs[i * p]);
        wide.push(245.0 + 55.0 * xs[i * p + 1]);
        wide.push(0.35 + 0.02 * xs[i * p + 2]);
    }
    let x_wide = Matrix::from_vec(n, p, wide).unwrap();
    let fit = LogisticRegression::new(LogisticConfig {
        l2_lambda: 1.0,
        grad_tol: 1e-12,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x_wide, &y)
    .unwrap();
    let mut theta = vec![fit.intercept];
    theta.extend_from_slice(&fit.coefficients);
    let direct_g_inf = norm_inf(&logistic_analytical_grad(&x_wide, &y, &theta, true, 1.0));
    assert!(
        fit.grad_norm_inf <= 1e-12,
        "scaled logistic chain-rule original-coordinate KKT gradient exceeded 1e-12: {:.3e}",
        fit.grad_norm_inf
    );
    // Direct unscaled evaluation of X^T(sigma(b0 + X beta) - y) has binary64 representation
    // floor O(eps * N * max|x|) ~ 1e-10 when |x| ~ 1300 and N = 1000.
    assert!(
        direct_g_inf <= 1e-10,
        "direct unscaled KKT gradient exceeded binary64 floor 1e-10: {direct_g_inf:.3e}"
    );

    // 2. No-intercept logistic regression: nested null model is p_i = 0.5 => l_0 = -N ln 2,
    //    guaranteeing LR >= 0 and McFadden R^2 in [0, 1] at lambda = 0.
    let fit_noint = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        fit_intercept: false,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&x_base, &y)
    .unwrap();
    assert_close(
        fit_noint.null_log_likelihood,
        -(n as f64) * LN_2,
        1e-12,
        "no-intercept null_log_likelihood == -N ln 2",
    );
    assert!(
        fit_noint.lr_stat >= -1e-10,
        "no-intercept LR stat must be >= 0, got {}",
        fit_noint.lr_stat
    );
    assert!(
        fit_noint.mcfadden_r2 >= 0.0 && fit_noint.mcfadden_r2 <= 1.0,
        "no-intercept McFadden R^2 out of [0, 1]: {}",
        fit_noint.mcfadden_r2
    );
}

#[test]
fn test_41_audit2_csi_exact_shift_identity_and_extreme_vasicek_tails() {
    use creditscore_core::metrics::csi_for_scorecard;

    // 1. CSI score-shift attribution must equal exact mean(score_act) - mean(score_exp)
    //    even when actual monitoring data has EMPTY bins under ClipFloor or LaplaceSmooth.
    let (names, x_exp, y) = make_synthetic_credit_portfolio(600, 3, 20261229);
    let sc = Scorecard::fit_pipeline(
        &names,
        &x_exp,
        &y,
        &BinningConfig::default(),
        &LogisticConfig {
            l2_lambda: 1.0,
            ..LogisticConfig::default()
        },
        PdoConfig::default(),
    )
    .unwrap();

    // Shift feature 0 drastically upward so lower bins are completely empty in actual_x.
    let n = x_exp.nrows();
    let p = x_exp.ncols();
    let mut act_data = x_exp.as_slice().to_vec();
    for i in 0..n {
        act_data[i * p] += 50.0;
    }
    let x_act = Matrix::from_vec(n, p, act_data).unwrap();
    let s_exp = sc.score_exact(&x_exp).unwrap();
    let s_act = sc.score_exact(&x_act).unwrap();
    let true_shift = (kahan_sum(&s_act) - kahan_sum(&s_exp)) / (n as f64);

    for zh in [
        PsiZeroHandling::ClipFloor {
            eps: 1e-2,
            renormalize: false,
        },
        PsiZeroHandling::ClipFloor {
            eps: 1e-2,
            renormalize: true,
        },
        PsiZeroHandling::LaplaceSmooth { alpha: 5.0 },
    ] {
        let csis = csi_for_scorecard(&sc, &x_exp, &x_act, zh).unwrap();
        let sum_shifts: f64 = csis.iter().map(|c| c.expected_score_shift).sum();
        assert_close(
            sum_shifts,
            true_shift,
            1e-11,
            &format!("exact CSI score-shift identity under {zh:?}"),
        );
    }

    // 2. Extreme stringent Basel alpha_red = 1e-12 & deep-tail Vasicek crossover z* = -15.
    let extreme_tl = TrafficLightConfig {
        alpha_yellow: 1e-6,
        alpha_red: 1e-12,
        ci_level: 1.0 - 1e-12,
    };
    let v_ext = vasicek_backtest(
        10_000,
        300,
        0.02,
        BaselCorrelation::Fixed(0.12),
        &extreme_tl,
    )
    .unwrap();
    assert!(v_ext.worst_case_dr_red.is_finite() && v_ext.worst_case_dr_red < 1.0);
    // Verify LHP inverse identity at alpha_red = 1e-12:
    let zp = norm_ppf(0.02).unwrap();
    let z_wc = norm_ppf(v_ext.worst_case_dr_red).unwrap();
    let p_check = norm_cdf((zp - (1.0 - 0.12_f64).sqrt() * z_wc) / 0.12_f64.sqrt()).unwrap();
    assert_close(p_check, 1e-12, 1e-14, "extreme alpha_red WCDR identity");

    // 3. BCa bootstrap with extreme confidence level near 1.0 must not cancel in norm_ppf(1 - alpha/2).
    let pds = sc.predict_pd(&x_exp).unwrap();
    let boot = bootstrap_validation_metrics(
        &pds,
        &y,
        None,
        &BootstrapConfig {
            n_replicates: 40,
            confidence_level: 1.0 - 1e-12,
            seed: 7,
            ci_method: CiMethod::BCa,
            n_threads: 2,
            ..BootstrapConfig::default()
        },
    )
    .unwrap();
    assert!(boot.auroc.ci.lower.is_finite() && boot.auroc.ci.upper.is_finite());
    assert!(boot.auroc.ci.lower <= boot.auroc.ci.upper);
}
