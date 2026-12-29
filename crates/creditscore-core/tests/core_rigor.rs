//! Comprehensive mathematical rigor, exactness, and invariant test suite for `creditscore-core`.

use std::f64::consts::PI;

use creditscore_core::backtest::{
    binomial_backtest, multi_period_vasicek_backtest, portfolio_backtest, vasicek_backtest,
    BaselCorrelation, GradeBacktestInput, PeriodObservation, TrafficLightConfig, TrafficLightZone,
};
use creditscore_core::binning::{BinningConfig, MonotonicTrend, OptimalBinner, WoeConvention};
use creditscore_core::bootstrap::{
    bootstrap_validation_metrics, quantile_type7_sorted, BootstrapConfig, BootstrapStrategy,
    CiMethod,
};
use creditscore_core::io::{read_csv_dataset, write_csv_dataset, CsvOptions, Dataset, JsonValue};
use creditscore_core::linalg::{
    cholesky, cholesky_inverse, cholesky_solve, dot, kahan_sum, lu_decompose, lu_inverse, lu_solve,
    pcg_solve, Matrix, PcgConfig, WelfordAccumulator,
};
use creditscore_core::logistic::{CovarianceType, LogisticConfig, LogisticRegression};
use creditscore_core::metrics::{
    auroc_gini, brier_score, csi_for_scorecard, hosmer_lemeshow, kolmogorov_smirnov,
    psi_from_counts, psi_from_scores, validate_predictions, HlGrouping, HlSampleMode, PsiBand,
    PsiZeroHandling, ScoreOrientation,
};
use creditscore_core::rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
use creditscore_core::scorecard::{PdoConfig, PointAllocation, Scorecard};
use creditscore_core::special::{
    beta_ppf, chi2_ppf, chi2_sf, erf, erfc, gauss_legendre, ks_survival, ln_gamma, log_sum_exp,
    norm_cdf, norm_ppf, norm_sf, reg_beta_i, reg_gamma_p, reg_gamma_q, sigmoid, sigmoid_variance,
    softplus,
};

fn assert_close(a: f64, b: f64, tol: f64, label: &str) {
    assert!(
        (a - b).abs() <= tol,
        "{label}: expected {b:.16e}, got {a:.16e} (diff={:.3e}, tol={tol:.3e})",
        (a - b).abs()
    );
}

#[test]
fn special_erf_norm_roundtrip_and_tails() {
    assert_close(erf(0.0).unwrap(), 0.0, 1e-15, "erf(0)");
    assert_close(erfc(0.0).unwrap(), 1.0, 1e-15, "erfc(0)");
    // Known value: erf(1) = 0.84270079294971486934
    assert_close(erf(1.0).unwrap(), 0.842_700_792_949_714_9, 1e-15, "erf(1)");
    assert_close(
        erfc(1.0).unwrap(),
        0.157_299_207_050_285_13,
        1e-15,
        "erfc(1)",
    );
    assert_close(
        erfc(5.0).unwrap(),
        1.537_459_794_428_035e-12,
        1e-26,
        "erfc(5)",
    );

    // Symmetry and CDF + SF == 1
    for &x in &[-8.0, -3.5, -1.96, -0.5, 0.0, 0.5, 1.96, 3.5, 8.0] {
        let cdf = norm_cdf(x).unwrap();
        let sf = norm_sf(x).unwrap();
        assert_close(cdf + sf, 1.0, 1e-15, "cdf + sf");
        assert_close(norm_cdf(-x).unwrap(), sf, 1e-15, "norm symmetry");
    }

    // Round-trip norm_cdf(norm_ppf(p)) == p across extreme tails
    for &p in &[
        1e-15,
        1e-10,
        1e-6,
        0.001,
        0.025,
        0.1,
        0.5,
        0.9,
        0.975,
        0.999,
        1.0 - 1e-10,
    ] {
        let z = norm_ppf(p).unwrap();
        let p_back = if p <= 0.5 {
            norm_cdf(z).unwrap()
        } else {
            1.0 - norm_sf(z).unwrap()
        };
        let rel = ((p_back - p) / p.min(1.0 - p)).abs();
        assert!(
            rel < 1e-13,
            "norm_ppf roundtrip p={p}: z={z}, p_back={p_back}, rel={rel:.3e}"
        );
    }
}

#[test]
fn special_gamma_chi2_beta_ks_quadrature() {
    // ln_gamma exact identities
    assert_close(ln_gamma(1.0).unwrap(), 0.0, 1e-15, "ln_gamma(1)");
    assert_close(ln_gamma(2.0).unwrap(), 0.0, 1e-15, "ln_gamma(2)");
    assert_close(
        ln_gamma(6.0).unwrap(),
        120.0_f64.ln(),
        1e-14,
        "ln_gamma(6)=ln(5!)",
    );
    assert_close(
        ln_gamma(0.5).unwrap(),
        0.5 * PI.ln(),
        1e-14,
        "ln_gamma(0.5)",
    );
    assert_close(
        ln_gamma(0.25).unwrap(),
        1.288_022_524_698_077_5,
        1e-14,
        "ln_gamma(0.25)",
    );

    // reg_gamma_p + reg_gamma_q == 1 and exponential exact a = 1
    for &(a, x) in &[
        (1.0, 2.5),
        (0.5, 1.2),
        (5.0, 4.0),
        (5.0, 10.0),
        (500.0, 480.0),
        (500.0, 520.0),
    ] {
        let p = reg_gamma_p(a, x).unwrap();
        let q = reg_gamma_q(a, x).unwrap();
        assert_close(p + q, 1.0, 1e-14, "P + Q");
    }
    assert_close(
        reg_gamma_q(1.0, 2.5).unwrap(),
        (-2.5_f64).exp(),
        1e-15,
        "Q(1, x) = exp(-x)",
    );

    // chi2_sf & chi2_ppf round-trip
    for &df in &[1.0, 2.0, 5.0, 8.0, 10.0, 50.0, 200.0] {
        for &p in &[0.001, 0.05, 0.5, 0.95, 0.999] {
            let x = chi2_ppf(p, df).unwrap();
            let sf = chi2_sf(x, df).unwrap();
            assert_close(1.0 - sf, p, 1e-12, "chi2 roundtrip");
        }
    }

    // reg_beta_i symmetry & beta_ppf round-trip including large-n binomial scale
    for &(a, b) in &[(0.5, 0.5), (2.0, 5.0), (15.0, 85.0), (5000.0, 245_000.0)] {
        for &p in &[0.001, 0.025, 0.5, 0.975, 0.999] {
            let x = beta_ppf(p, a, b).unwrap();
            let p_back = reg_beta_i(x, a, b).unwrap();
            assert_close(p_back, p, 1e-12, "beta_ppf roundtrip");
            let sym = reg_beta_i(1.0 - x, b, a).unwrap();
            assert_close(p_back + sym, 1.0, 1e-12, "beta symmetry");
        }
    }

    // ks_survival seam continuity at lambda = 0.35
    let q_lo = ks_survival(0.35 - 1e-9).unwrap();
    let q_hi = ks_survival(0.35 + 1e-9).unwrap();
    assert_close(q_lo, q_hi, 1e-7, "ks_survival seam");
    assert_close(
        ks_survival(1.358_098_639_322_550_5).unwrap(),
        0.05,
        1e-11,
        "ks 5% critical",
    );

    // Gauss-Legendre integrates x^62 exactly with n=32
    let (nodes, weights) = gauss_legendre(32).unwrap();
    let w_sum = kahan_sum(&weights);
    assert_close(w_sum, 2.0, 1e-14, "GL32 weight sum");
    let int_x62: f64 = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&x, &w)| w * x.powi(62))
        .sum();
    assert_close(int_x62, 2.0 / 63.0, 1e-14, "GL32 x^62 exact");

    // Logistic helpers
    assert_close(sigmoid(0.0), 0.5, 1e-15, "sigmoid(0)");
    assert_close(sigmoid_variance(0.0), 0.25, 1e-15, "sigmoid_var(0)");
    assert!(sigmoid_variance(40.0) > 0.0 && sigmoid_variance(40.0).is_finite());
    assert_close(softplus(100.0), 100.0, 1e-14, "softplus large");
    assert_close(
        log_sum_exp(&[1000.0, 1000.0]).unwrap(),
        1000.0 + 2.0_f64.ln(),
        1e-13,
        "lse",
    );
}

#[test]
fn linalg_cholesky_lu_pcg_exactness() {
    // Symmetric PD 4x4 matrix
    let a = Matrix::from_vec(
        4,
        4,
        vec![
            10.0, 2.0, 1.0, 0.5, 2.0, 8.0, -1.0, 1.5, 1.0, -1.0, 6.0, 0.25, 0.5, 1.5, 0.25, 5.0,
        ],
    )
    .unwrap();
    let b = vec![1.0, -2.0, 3.0, 0.5];

    let chol = cholesky(&a).unwrap();
    let x_chol = cholesky_solve(&chol, &b).unwrap();
    let ax = a.matvec(&x_chol).unwrap();
    for i in 0..4 {
        assert_close(ax[i], b[i], 1e-13, "cholesky_solve residual");
    }

    let inv_chol = cholesky_inverse(&chol).unwrap();
    let prod = a.matmul(&inv_chol).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(prod.get(i, j).unwrap(), expected, 1e-13, "A * A^-1 (chol)");
        }
    }

    // General non-symmetric matrix for LU with partial pivoting (zero leading pivot!)
    let g = Matrix::from_vec(3, 3, vec![0.0, 2.0, 1.0, 3.0, -1.0, 2.0, 1.0, 4.0, -3.0]).unwrap();
    let bg = vec![5.0, 2.0, -4.0];
    let lu = lu_decompose(&g).unwrap();
    let x_lu = lu_solve(&lu, &bg).unwrap();
    let gx = g.matvec(&x_lu).unwrap();
    for i in 0..3 {
        assert_close(gx[i], bg[i], 1e-13, "lu_solve residual");
    }
    let inv_lu = lu_inverse(&lu).unwrap();
    let gprod = g.matmul(&inv_lu).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_close(gprod.get(i, j).unwrap(), expected, 1e-13, "G * G^-1 (lu)");
        }
    }

    // Matrix-free PCG vs Cholesky
    let diag: Vec<f64> = (0..4).map(|i| a.get(i, i).unwrap()).collect();
    let pcg_sol = pcg_solve(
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
    assert!(!pcg_sol.hit_non_positive_curvature);
    for (&px, &cx) in pcg_sol.x.iter().zip(x_chol.iter()) {
        assert_close(px, cx, 1e-12, "pcg vs cholesky");
    }

    // Welford & Kahan
    let mut w = WelfordAccumulator::new();
    for &v in &[1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0] {
        w.push(v);
    }
    assert_close(w.mean(), 1e9 + 2.5, 1e-9, "welford mean");
    assert_close(
        w.sample_variance().unwrap(),
        5.0 / 3.0,
        1e-12,
        "welford var",
    );
    assert_close(
        dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(),
        32.0,
        1e-15,
        "dot",
    );
}

#[test]
fn rng_determinism_and_samplers() {
    let mut sm1 = SplitMix64::new(12345);
    let mut sm2 = SplitMix64::new(12345);
    assert_eq!(sm1.next_u64(), sm2.next_u64());

    let mut ss = Xoshiro256StarStar::seed_from_u64(99);
    let u = ss.next_f64();
    assert!((0.0..1.0).contains(&u));

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut g_acc = WelfordAccumulator::new();
    let mut b_acc = WelfordAccumulator::new();
    for _ in 0..20_000 {
        g_acc.push(rng.next_gamma(2.5, 2.0).unwrap());
        b_acc.push(rng.next_beta(2.0, 5.0).unwrap());
    }
    // E[Gamma(2.5, 2)] = 5.0, Var = 10.0
    assert_close(g_acc.mean(), 5.0, 0.1, "gamma mean");
    // E[Beta(2, 5)] = 2/7
    assert_close(b_acc.mean(), 2.0 / 7.0, 0.01, "beta mean");

    let g_small = rng.next_gamma(0.4, 1.5).unwrap();
    assert!(g_small > 0.0 && g_small.is_finite());
    let t_val = rng.next_student_t(5.0).unwrap();
    assert!(t_val.is_finite());
    let dir = rng.next_dirichlet(&[1.5, 2.5, 3.0]).unwrap();
    assert_close(kahan_sum(&dir), 1.0, 1e-14, "dirichlet simplex sum");
}

/// Brute-force enumerate all monotonic partitions of `m` unique pre-bins into `k` bins
/// to prove `OptimalBinner` achieves the EXACT global maximum IV.
fn brute_force_optimal_iv(
    goods: &[usize],
    bads: &[usize],
    k_bins: usize,
    min_n: usize,
    ascending: bool,
    alpha: f64,
) -> Option<f64> {
    let m = goods.len();
    let tot_g: usize = goods.iter().sum();
    let tot_b: usize = bads.iter().sum();
    let denom_g = (tot_g as f64) + (k_bins as f64) * alpha;
    let denom_b = (tot_b as f64) + (k_bins as f64) * alpha;

    let mut best: Option<f64> = None;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        start: usize,
        bins_left: usize,
        m: usize,
        goods: &[usize],
        bads: &[usize],
        min_n: usize,
        ascending: bool,
        alpha: f64,
        denom_g: f64,
        denom_b: f64,
        prev_woe: Option<f64>,
        acc_iv: f64,
        best: &mut Option<f64>,
    ) {
        if bins_left == 1 {
            let g: usize = goods[start..m].iter().sum();
            let b: usize = bads[start..m].iter().sum();
            let n = g + b;
            if n < min_n || g < 1 || b < 1 {
                return;
            }
            let p0 = (g as f64 + alpha) / denom_g;
            let p1 = (b as f64 + alpha) / denom_b;
            let woe = (p0 / p1).ln();
            if let Some(pw) = prev_woe {
                if ascending && woe <= pw {
                    return;
                }
                if !ascending && woe >= pw {
                    return;
                }
            }
            let total = acc_iv + (p0 - p1) * woe;
            if best.map_or(true, |cur| total > cur) {
                *best = Some(total);
            }
            return;
        }
        for end in (start + 1)..=(m - bins_left + 1) {
            let g: usize = goods[start..end].iter().sum();
            let b: usize = bads[start..end].iter().sum();
            let n = g + b;
            if n < min_n || g < 1 || b < 1 {
                continue;
            }
            let p0 = (g as f64 + alpha) / denom_g;
            let p1 = (b as f64 + alpha) / denom_b;
            let woe = (p0 / p1).ln();
            if let Some(pw) = prev_woe {
                if ascending && woe <= pw {
                    continue;
                }
                if !ascending && woe >= pw {
                    continue;
                }
            }
            let iv = (p0 - p1) * woe;
            dfs(
                end,
                bins_left - 1,
                m,
                goods,
                bads,
                min_n,
                ascending,
                alpha,
                denom_g,
                denom_b,
                Some(woe),
                acc_iv + iv,
                best,
            );
        }
    }

    dfs(
        0, k_bins, m, goods, bads, min_n, ascending, alpha, denom_g, denom_b, None, 0.0, &mut best,
    );
    best
}

#[test]
fn binning_exact_global_optimality_against_brute_force() {
    // 12 unique support points with non-monotonic noise where greedy binning fails!
    let goods = [18, 22, 15, 25, 30, 20, 35, 28, 42, 38, 50, 55];
    let bads = [20, 14, 19, 15, 11, 14, 10, 12, 8, 9, 6, 4];
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (u, (&g, &b)) in goods.iter().zip(bads.iter()).enumerate() {
        let xv = (u as f64) * 10.0;
        for _ in 0..g {
            x.push(xv);
            y.push(0u8);
        }
        for _ in 0..b {
            x.push(xv);
            y.push(1u8);
        }
    }

    for &alpha in &[0.0, 0.5] {
        for k in 2..=5 {
            let cfg = BinningConfig {
                min_bins: k,
                max_bins: k,
                min_bin_size: 0.0,
                min_bin_count: 25,
                min_bin_goods: 1,
                min_bin_bads: 1,
                max_prebins: None,
                monotonic_trend: MonotonicTrend::Increasing,
                strict_monotonic: true,
                smoothing_alpha: alpha,
                ..BinningConfig::default()
            };
            let binner = OptimalBinner::new(cfg).unwrap();
            let res = binner.fit("noisy_score", &x, &y).unwrap();
            let bf = brute_force_optimal_iv(&goods, &bads, k, 25, true, alpha).unwrap();
            assert_close(
                res.total_iv,
                bf,
                1e-13,
                &format!("DP vs brute-force k={k} alpha={alpha}"),
            );
            // Verify strict WoE monotonicity
            for w in res.bins.windows(2) {
                assert!(w[1].woe > w[0].woe, "strictly increasing WoE violated");
            }
        }
    }

    // Verify GoodOverBad vs BadOverGood sign convention invariance of IV
    let res_gb = OptimalBinner::new(BinningConfig {
        max_prebins: None,
        monotonic_trend: MonotonicTrend::Auto,
        woe_convention: WoeConvention::GoodOverBad,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("f", &x, &y)
    .unwrap();
    let res_bg = OptimalBinner::new(BinningConfig {
        max_prebins: None,
        monotonic_trend: MonotonicTrend::Auto,
        woe_convention: WoeConvention::BadOverGood,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("f", &x, &y)
    .unwrap();
    assert_close(
        res_gb.total_iv,
        res_bg.total_iv,
        1e-14,
        "IV sign invariance",
    );
    assert_eq!(res_gb.bins.len(), res_bg.bins.len());
    for (b1, b2) in res_gb.bins.iter().zip(res_bg.bins.iter()) {
        assert_close(b1.woe, -b2.woe, 1e-14, "WoE exact negation");
    }

    // Verify Peak / Valley unimodal binning on U-shaped risk
    let g_peak = [10, 20, 40, 60, 40, 20, 10];
    let b_peak = [30, 20, 10, 5, 10, 20, 30];
    let mut xp = Vec::new();
    let mut yp = Vec::new();
    for (u, (&g, &b)) in g_peak.iter().zip(b_peak.iter()).enumerate() {
        for _ in 0..g {
            xp.push(u as f64);
            yp.push(0);
        }
        for _ in 0..b {
            xp.push(u as f64);
            yp.push(1);
        }
    }
    let peak_res = OptimalBinner::new(BinningConfig {
        min_bins: 3,
        max_bins: 5,
        min_bin_size: 0.05,
        max_prebins: None,
        monotonic_trend: MonotonicTrend::Peak,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("age_peak", &xp, &yp)
    .unwrap();
    assert!(peak_res.total_iv > 0.8);
    // Check unimodal peak: at most one sign change from increasing to decreasing
    let mut descended = false;
    for w in peak_res.bins.windows(2) {
        if w[1].woe < w[0].woe {
            descended = true;
        } else {
            assert!(!descended, "Peak WoE ascended after descending!");
        }
    }
}

#[test]
fn logistic_univariate_woe_identity_and_pdo_scorecard_end_to_end() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
    let n = 4_000usize;
    let p = 4usize;
    let mut raw_data = vec![0.0_f64; n * p];
    let mut y = vec![0u8; n];

    for i in 0..n {
        let f0 = rng.next_standard_normal(); // higher => safer
        let f1 = rng.next_standard_normal(); // higher => riskier
        let f2 = rng.next_standard_normal();
        let f3 = rng.next_standard_normal();
        raw_data[i * p] = f0 * 50.0 + 680.0;
        raw_data[i * p + 1] = (f1 * 0.15 + 0.35).clamp(0.01, 0.99);
        raw_data[i * p + 2] = (f2 * 10.0 + 30.0).max(0.0);
        raw_data[i * p + 3] = f3;
        let logit = -1.6 - 0.9 * f0 + 0.7 * f1 - 0.4 * f2 + 0.25 * f3;
        let prob = sigmoid(logit);
        y[i] = u8::from(rng.next_f64() < prob);
    }

    let x_mat = Matrix::from_vec(n, p, raw_data).unwrap();
    let names: Vec<String> = vec![
        "fico".into(),
        "dti".into(),
        "tenure".into(),
        "util_z".into(),
    ];

    // 1. Exact univariate WoE calibration identity at lambda = 0: beta_0 = ln(B/G), beta_1 = -1.
    let col0 = x_mat.column(0).unwrap();
    let bin0 = OptimalBinner::new(BinningConfig::default())
        .unwrap()
        .fit("fico", &col0, &y)
        .unwrap();
    let woe0 = bin0.transform(&col0).unwrap();
    let woe0_mat = Matrix::from_vec(n, 1, woe0).unwrap();
    let fit_uni = LogisticRegression::new(LogisticConfig {
        l2_lambda: 0.0,
        ..LogisticConfig::default()
    })
    .unwrap()
    .fit(&woe0_mat, &y)
    .unwrap();
    let n_bads: usize = y.iter().map(|&v| v as usize).sum();
    let n_goods = n - n_bads;
    assert_close(
        fit_uni.intercept,
        ((n_bads as f64) / (n_goods as f64)).ln(),
        1e-11,
        "univariate WoE beta_0 = ln(B/G)",
    );
    assert_close(
        fit_uni.coefficients[0],
        -1.0,
        1e-11,
        "univariate WoE beta_1 = -1",
    );
    assert_close(
        fit_uni.effective_df,
        2.0,
        1e-12,
        "unpenalized effective_df == d",
    );

    // 2. Full multivariate pipeline: BasePlusAttributes vs DistributedIntercept equivalence
    let bin_cfg = BinningConfig {
        n_threads: 4,
        ..BinningConfig::default()
    };
    let log_cfg_1 = LogisticConfig {
        l2_lambda: 1.5,
        covariance_type: CovarianceType::Sandwich,
        n_threads: 1,
        ..LogisticConfig::default()
    };
    let log_cfg_4 = LogisticConfig {
        l2_lambda: 1.5,
        covariance_type: CovarianceType::Sandwich,
        n_threads: 4,
        ..LogisticConfig::default()
    };

    let pdo_base = PdoConfig {
        target_score: 600.0,
        target_odds: 50.0,
        pdo: 20.0,
        allocation: PointAllocation::BasePlusAttributes,
    };
    let pdo_dist = PdoConfig {
        allocation: PointAllocation::DistributedIntercept,
        ..pdo_base
    };

    let sc_base =
        Scorecard::fit_pipeline(&names, &x_mat, &y, &bin_cfg, &log_cfg_1, pdo_base).unwrap();
    let sc_dist =
        Scorecard::fit_pipeline(&names, &x_mat, &y, &bin_cfg, &log_cfg_4, pdo_dist).unwrap();

    assert!(sc_base.logistic_fit.converged);
    assert!(sc_base.logistic_fit.grad_norm_inf <= 1e-12);
    assert!(sc_base.logistic_fit.effective_df < (p + 1) as f64);

    // Verify 1-thread vs 4-thread logistic parity to < 1e-12
    assert_close(
        sc_base.logistic_fit.intercept,
        sc_dist.logistic_fit.intercept,
        1e-12,
        "thread-invariant intercept",
    );
    for j in 0..p {
        assert_close(
            sc_base.logistic_fit.coefficients[j],
            sc_dist.logistic_fit.coefficients[j],
            1e-12,
            "thread-invariant beta",
        );
    }

    // Verify exact PDO score equality between allocation modes and PD inversion identity
    let scores_base = sc_base.score_exact(&x_mat).unwrap();
    let scores_dist = sc_dist.score_exact(&x_mat).unwrap();
    let scores_rnd = sc_base.score_rounded(&x_mat).unwrap();
    let pds_sc = sc_base.predict_pd(&x_mat).unwrap();

    let binnings = OptimalBinner::new(bin_cfg)
        .unwrap()
        .fit_all(&names, &x_mat, &y)
        .unwrap();
    let woe_mat = OptimalBinner::transform_matrix(&binnings, &x_mat).unwrap();
    let pds_lr = sc_base.logistic_fit.predict_proba(&woe_mat).unwrap();

    for i in 0..n {
        assert_close(
            scores_base[i],
            scores_dist[i],
            1e-11,
            "BasePlus vs Distributed score",
        );
        assert_close(pds_sc[i], pds_lr[i], 1e-12, "Scorecard PD vs Logistic PD");
        assert!(
            ((scores_rnd[i] as f64) - scores_base[i]).abs() <= 0.5 * ((p + 1) as f64) + 1e-12,
            "rounded score bound"
        );
    }

    // Verify anchor odds & PDO doubling property
    let pd_at_target = sc_base.pd_from_score(600.0).unwrap();
    assert_close(
        pd_at_target,
        1.0 / 51.0,
        1e-14,
        "PD at target score 600 == 1/(1+50)",
    );
    let pd_plus_pdo = sc_base.pd_from_score(620.0).unwrap();
    assert_close(
        pd_plus_pdo,
        1.0 / 101.0,
        1e-14,
        "PD at 600+PDO == 1/(1+100)",
    );

    // Verify discrimination & calibration on fitted scorecard
    let val = validate_predictions(
        &pds_sc,
        &y,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
        0.95,
    )
    .unwrap();
    assert!(
        val.auroc.auroc > 0.75,
        "expected strong AUROC, got {}",
        val.auroc.auroc
    );
    assert_close(
        val.auroc.gini,
        2.0 * val.auroc.auroc - 1.0,
        1e-15,
        "Gini = 2*AUC - 1",
    );
    assert!(val.ks.ks > 0.35);
    assert_eq!(val.hosmer_lemeshow.df, 8);

    // Verify ScoreOrientation symmetry: HigherMeansSafer on PDO scores == HigherMeansRiskier on PDs
    let auc_from_score =
        auroc_gini(&scores_base, &y, ScoreOrientation::HigherMeansSafer, 0.95).unwrap();
    let ks_from_score =
        kolmogorov_smirnov(&scores_base, &y, ScoreOrientation::HigherMeansSafer).unwrap();
    assert_close(
        auc_from_score.auroc,
        val.auroc.auroc,
        1e-13,
        "AUROC score vs PD",
    );
    assert_close(
        auc_from_score.delong_se_auroc.unwrap(),
        val.auroc.delong_se_auroc.unwrap(),
        1e-13,
        "DeLong SE score vs PD",
    );
    assert_close(ks_from_score.ks, val.ks.ks, 1e-13, "KS score vs PD");

    // Verify CSI sum of score shifts matches actual mean score shift exactly!
    let x_shift_vec: Vec<f64> = x_mat
        .as_slice()
        .iter()
        .enumerate()
        .map(|(idx, &v)| if idx % p == 0 { v - 25.0 } else { v })
        .collect();
    let x_shift = Matrix::from_vec(n, p, x_shift_vec).unwrap();
    let csis = csi_for_scorecard(
        &sc_base,
        &x_mat,
        &x_shift,
        PsiZeroHandling::LaplaceSmooth { alpha: 0.0 + 1e-12 },
    )
    .unwrap();
    let sum_shifts: f64 = csis.iter().map(|c| c.expected_score_shift).sum();
    let s_exp = sc_base.score_exact(&x_mat).unwrap();
    let s_act = sc_base.score_exact(&x_shift).unwrap();
    let actual_mean_shift = (kahan_sum(&s_act) - kahan_sum(&s_exp)) / (n as f64);
    assert_close(
        sum_shifts,
        actual_mean_shift,
        1e-9,
        "CSI sum of shifts == mean score drift",
    );
}

#[test]
fn metrics_exact_delong_and_ks_with_ties_and_psi() {
    // Small tied dataset where we verify O(N log N) DeLong against O(N0 * N1) textbook formula.
    let scores = [0.1, 0.2, 0.2, 0.4, 0.5, 0.5, 0.5, 0.8, 0.9, 0.95];
    let y = [0u8, 0, 1, 0, 0, 1, 0, 1, 1, 1];
    let res = auroc_gini(&scores, &y, ScoreOrientation::HigherMeansRiskier, 0.95).unwrap();

    let goods: Vec<f64> = scores
        .iter()
        .zip(&y)
        .filter(|(_, &yi)| yi == 0)
        .map(|(&s, _)| s)
        .collect();
    let bads: Vec<f64> = scores
        .iter()
        .zip(&y)
        .filter(|(_, &yi)| yi == 1)
        .map(|(&s, _)| s)
        .collect();
    let ng = goods.len() as f64;
    let nb = bads.len() as f64;

    let mut v10 = Vec::new();
    for &sb in &bads {
        let mut s = 0.0;
        for &sg in &goods {
            if sb > sg {
                s += 1.0;
            } else if sb == sg {
                s += 0.5;
            }
        }
        v10.push(s / ng);
    }
    let mut v01 = Vec::new();
    for &sg in &goods {
        let mut s = 0.0;
        for &sb in &bads {
            if sb > sg {
                s += 1.0;
            } else if sb == sg {
                s += 0.5;
            }
        }
        v01.push(s / nb);
    }
    let auc_ref = v10.iter().sum::<f64>() / nb;
    let s10_sq = v10.iter().map(|&v| (v - auc_ref).powi(2)).sum::<f64>() / (nb - 1.0);
    let s01_sq = v01.iter().map(|&v| (v - auc_ref).powi(2)).sum::<f64>() / (ng - 1.0);
    let se_ref = (s10_sq / nb + s01_sq / ng).sqrt();

    assert_close(res.auroc, auc_ref, 1e-15, "AUROC vs O(N0*N1)");
    assert_close(
        res.delong_se_auroc.unwrap(),
        se_ref,
        1e-15,
        "DeLong SE vs O(N0*N1)",
    );

    // KS on tied block at 0.5: after 0.5, cum0 = 5/5 = 1.0, cum1 = 2/5 = 0.4 => KS = 0.6
    let ks = kolmogorov_smirnov(&scores, &y, ScoreOrientation::HigherMeansRiskier).unwrap();
    assert_close(ks.ks, 0.6, 1e-15, "KS at tie-block endpoint");
    assert_close(ks.threshold, 0.5, 1e-15, "KS threshold");

    // PSI exact zero on identical counts and known positive value on shifted counts
    let psi_zero =
        psi_from_counts(&[100, 200, 300], &[50, 100, 150], PsiZeroHandling::Error).unwrap();
    assert_close(psi_zero.psi, 0.0, 1e-15, "PSI identical proportions");
    assert_eq!(psi_zero.band, PsiBand::Stable);
    assert_close(psi_zero.p_value, 1.0, 1e-15, "PSI p-value identical");

    let psi_shift = psi_from_counts(&[500, 500], &[200, 800], PsiZeroHandling::Error).unwrap();
    let expected_psi = (0.2 - 0.5) * (0.2_f64 / 0.5).ln() + (0.8 - 0.5) * (0.8_f64 / 0.5).ln();
    assert_close(psi_shift.psi, expected_psi, 1e-14, "PSI exact formula");
    assert_eq!(psi_shift.band, PsiBand::SignificantShift);

    // Brier score
    let br = brier_score(&scores, &y).unwrap();
    assert!(br.brier_score > 0.0 && br.brier_score < 0.25);
    assert!(br.spiegelhalter_p_value >= 0.0 && br.spiegelhalter_p_value <= 1.0);

    // psi_from_scores
    let psi_s = psi_from_scores(
        &scores,
        &scores,
        4,
        None,
        PsiZeroHandling::LaplaceSmooth { alpha: 0.5 },
    )
    .unwrap();
    assert_close(psi_s.psi, 0.0, 1e-15, "psi_from_scores identical");
}

#[test]
fn backtest_binomial_vasicek_and_multi_period_exactness() {
    let cfg = TrafficLightConfig::default();

    // Exact binomial check for n = 20, d = 4, p = 0.05 via direct combinatorial sum.
    let bin = binomial_backtest(20, 4, 0.05, &cfg).unwrap();
    let mut exact_upper = 0.0_f64;
    let mut binom_c = 1.0_f64;
    for k in 0..=20 {
        if k > 0 {
            binom_c *= ((20 - k + 1) as f64) / (k as f64);
        }
        if k >= 4 {
            exact_upper += binom_c * 0.05_f64.powi(k) * 0.95_f64.powi(20 - k);
        }
    }
    assert_close(
        bin.p_value_upper,
        exact_upper,
        1e-14,
        "binomial exact upper tail",
    );
    // Clopper-Pearson boundary identity
    assert_close(
        reg_beta_i(bin.clopper_pearson_lower, 4.0, 17.0).unwrap(),
        0.025,
        1e-12,
        "CP lower",
    );
    assert_close(
        reg_beta_i(bin.clopper_pearson_upper, 5.0, 16.0).unwrap(),
        0.975,
        1e-12,
        "CP upper",
    );
    assert_eq!(bin.zone, TrafficLightZone::Yellow); // p_upper ~ 0.0159 < 0.05

    // Vasicek rho -> 0+ converges to exact binomial p-value!
    let bin_small = binomial_backtest(500, 15, 0.02, &cfg).unwrap();
    let vas_tiny_rho =
        vasicek_backtest(500, 15, 0.02, BaselCorrelation::Fixed(1e-6), &cfg).unwrap();
    assert_close(
        vas_tiny_rho.p_value_exact_upper,
        bin_small.p_value_upper,
        1e-3,
        "Vasicek rho->0 matches binomial",
    );

    // Vasicek large-n (n = 250,000) exact integral matches asymptotic LHP Vasicek closely!
    let vas_large =
        vasicek_backtest(250_000, 6_250, 0.02, BaselCorrelation::CorporateIrb, &cfg).unwrap();
    let asymp = vas_large.p_value_asymptotic_upper.unwrap();
    assert_close(
        vas_large.p_value_exact_upper,
        asymp,
        1e-3,
        "Vasicek exact vs LHP at n=250k",
    );
    assert!(vas_large.worst_case_dr_red > vas_large.worst_case_dr_yellow);
    assert!(vas_large.worst_case_dr_yellow > vas_large.forecast_pd);

    // Basel correlation bounds
    let rho_corp = BaselCorrelation::CorporateIrb.evaluate(0.01).unwrap();
    assert!(rho_corp > 0.12 && rho_corp < 0.24);
    let rho_sme = BaselCorrelation::SmeIrb {
        annual_sales_meur: 5.0,
    }
    .evaluate(0.01)
    .unwrap();
    assert_close(
        rho_corp - rho_sme,
        0.04,
        1e-15,
        "SME max size adjustment = 0.04",
    );

    // Multi-period Vasicek backtest
    let periods = vec![
        PeriodObservation {
            period_label: "2021".into(),
            n_obligors: 5000,
            n_defaults: 110,
            forecast_pd: 0.02,
        },
        PeriodObservation {
            period_label: "2022".into(),
            n_obligors: 5200,
            n_defaults: 125,
            forecast_pd: 0.02,
        },
        PeriodObservation {
            period_label: "2023".into(),
            n_obligors: 4800,
            n_defaults: 90,
            forecast_pd: 0.02,
        },
    ];
    let mp = multi_period_vasicek_backtest(&periods, 0.12, &cfg).unwrap();
    assert_eq!(mp.n_periods, 3);
    assert!(mp.p_value_tasche_finite_n > 0.0 && mp.p_value_tasche_finite_n < 1.0);
    assert!(mp.p_value_normal_transform > 0.0 && mp.p_value_normal_transform < 1.0);

    // Portfolio backtest
    let grades = vec![
        GradeBacktestInput {
            grade_id: "A".into(),
            n_obligors: 2000,
            n_defaults: 12,
            forecast_pd: 0.005,
        },
        GradeBacktestInput {
            grade_id: "B".into(),
            n_obligors: 1500,
            n_defaults: 33,
            forecast_pd: 0.02,
        },
        GradeBacktestInput {
            grade_id: "C".into(),
            n_obligors: 500,
            n_defaults: 42,
            forecast_pd: 0.08,
        },
    ];
    let port = portfolio_backtest(&grades, BaselCorrelation::RetailOtherIrb, &cfg).unwrap();
    assert_eq!(port.aggregate_df, 3);
    assert_eq!(port.total_obligors, 4000);
    assert_eq!(port.total_defaults, 87);
    assert!(port.aggregate_p_value > 0.0 && port.aggregate_p_value <= 1.0);
}

#[test]
fn bootstrap_thread_count_invariance_and_bca() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
    let n = 400usize;
    let mut probs = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let z = rng.next_standard_normal();
        let p = sigmoid(-1.2 + 1.1 * z);
        probs.push(p);
        y.push(u8::from(rng.next_f64() < p));
    }

    let cfg_1 = BootstrapConfig {
        n_replicates: 80,
        seed: 1234,
        strategy: BootstrapStrategy::Stratified,
        ci_method: CiMethod::BCa,
        n_threads: 1,
        hl_groups: 5,
        ..BootstrapConfig::default()
    };
    let cfg_4 = BootstrapConfig {
        n_threads: 4,
        ..cfg_1.clone()
    };

    let r1 = bootstrap_validation_metrics(&probs, &y, Some(&probs), &cfg_1).unwrap();
    let r4 = bootstrap_validation_metrics(&probs, &y, Some(&probs), &cfg_4).unwrap();

    // Bit-for-bit invariance across thread counts!
    assert_eq!(
        r1, r4,
        "bootstrap must be bit-for-bit identical regardless of thread count"
    );
    assert_eq!(r1.n_valid, 80);
    assert!(r1.auroc.ci.lower <= r1.auroc.point_estimate);
    assert!(r1.auroc.point_estimate <= r1.auroc.ci.upper);
    assert!(r1.psi.is_some());

    // Type-7 quantile check matching numpy.quantile([10, 20, 30, 40], 0.25) == 17.5
    assert_close(
        quantile_type7_sorted(&[10.0, 20.0, 30.0, 40.0], 0.25).unwrap(),
        17.5,
        1e-15,
        "Type7 Q0.25",
    );
}

#[test]
fn io_csv_roundtrip_and_json() {
    let tmp = std::env::temp_dir().join("creditscore_rs_io_test.csv");
    let mat = Matrix::from_vec(
        4,
        2,
        vec![720.0, 0.22, f64::NAN, 0.45, 610.5, f64::NAN, 580.0, 0.61],
    )
    .unwrap();
    let ds = Dataset::new(
        vec!["fico_score".into(), "debt,ratio".into()],
        mat,
        vec![0, 1, 0, 1],
        None,
    )
    .unwrap();

    write_csv_dataset(&tmp, &ds, "default").unwrap();
    let loaded = read_csv_dataset(&tmp, &CsvOptions::default()).unwrap();
    let _ = std::fs::remove_file(&tmp);

    assert_eq!(loaded.feature_names, ds.feature_names);
    assert_eq!(loaded.targets, ds.targets);
    assert_eq!(loaded.n_obs(), 4);
    assert_eq!(loaded.n_features(), 2);
    assert_close(
        loaded.features.get(0, 0).unwrap(),
        720.0,
        1e-15,
        "csv (0,0)",
    );
    assert!(loaded.features.get(1, 0).unwrap().is_nan());
    assert!(loaded.features.get(2, 1).unwrap().is_nan());
    assert_close(loaded.features.get(3, 1).unwrap(), 0.61, 1e-15, "csv (3,1)");

    let json = JsonValue::Object(vec![
        ("ok".into(), JsonValue::Bool(true)),
        ("val".into(), JsonValue::Float(1.25)),
        ("nan".into(), JsonValue::Float(f64::NAN)),
    ])
    .to_json_string();
    assert_eq!(json, r#"{"ok":true,"val":1.25,"nan":null}"#);
}

#[test]
fn edge_cases_hosmer_lemeshow_missing_bins_and_error_guards() {
    use creditscore_core::CreditscoreError;

    // 1. Hosmer-Lemeshow across all 3 groupings and both sample modes
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(555);
    let n = 600usize;
    let mut probs = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        // Introduce intentional ties every 5 observations
        let p = 0.05 + 0.85 * (((i / 5) as f64) / ((n / 5) as f64));
        probs.push(p);
        y.push(u8::from(rng.next_f64() < p));
    }
    let hl_eq = hosmer_lemeshow(
        &probs,
        &y,
        10,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
    )
    .unwrap();
    let hl_tie = hosmer_lemeshow(
        &probs,
        &y,
        10,
        HlGrouping::TieAwareQuantile,
        HlSampleMode::OutOfSample,
    )
    .unwrap();
    let hl_fix = hosmer_lemeshow(
        &probs,
        &y,
        10,
        HlGrouping::FixedIntervals,
        HlSampleMode::OutOfSample,
    )
    .unwrap();
    assert_eq!(hl_eq.df, hl_eq.n_groups_effective - 2);
    assert_eq!(hl_tie.df, hl_tie.n_groups_effective);
    assert_eq!(hl_fix.df, hl_fix.n_groups_effective);
    assert!(hl_eq.statistic >= 0.0 && hl_eq.p_value > 0.0 && hl_eq.p_value <= 1.0);
    assert!(hl_tie.statistic >= 0.0 && hl_tie.p_value > 0.0 && hl_tie.p_value <= 1.0);
    assert!(hl_fix.statistic >= 0.0 && hl_fix.p_value > 0.0 && hl_fix.p_value <= 1.0);

    // 2. Missing bin isolation and unseen-NaN error vs fallback
    let mut x = Vec::new();
    let mut y_bin = Vec::new();
    for i in 0..200 {
        let v = (i as f64) / 200.0;
        x.push(v);
        y_bin.push(u8::from(v > 0.65 || (i % 9 == 0)));
    }
    // Add 20 missing values with both goods and bads
    for i in 0..20 {
        x.push(f64::NAN);
        y_bin.push(u8::from(i < 8));
    }
    let bres_with_miss = OptimalBinner::new(BinningConfig::default())
        .unwrap()
        .fit("with_miss", &x, &y_bin)
        .unwrap();
    assert!(bres_with_miss.missing_bin.is_some());
    let woe_miss = bres_with_miss.transform(&[0.2, f64::NAN, 0.9]).unwrap();
    assert_close(
        woe_miss[1],
        bres_with_miss.missing_bin.as_ref().unwrap().woe,
        1e-15,
        "missing bin WoE transform",
    );

    // Without missing values during training: unseen NaN errors by default, or maps to 0.0 if fallback enabled.
    let x_clean = &x[..200];
    let y_clean = &y_bin[..200];
    let bres_strict = OptimalBinner::new(BinningConfig::default())
        .unwrap()
        .fit("clean", x_clean, y_clean)
        .unwrap();
    assert!(matches!(
        bres_strict.transform(&[0.5, f64::NAN]),
        Err(CreditscoreError::UnseenMissingValue { .. })
    ));

    let bres_fallback = OptimalBinner::new(BinningConfig {
        missing_fallback_zero: true,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("clean_fb", x_clean, y_clean)
    .unwrap();
    assert_close(
        bres_fallback.transform(&[f64::NAN]).unwrap()[0],
        0.0,
        1e-15,
        "NaN fallback 0",
    );

    // 3. Unconstrained & Valley binning
    let uncons = OptimalBinner::new(BinningConfig {
        monotonic_trend: MonotonicTrend::Unconstrained,
        ..BinningConfig::default()
    })
    .unwrap()
    .fit("u", x_clean, y_clean)
    .unwrap();
    assert!(uncons.total_iv >= bres_strict.total_iv - 1e-14);

    // 4. Error guards: singular matrix, non-PD Cholesky, degenerate target
    let sing = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    assert!(matches!(
        lu_decompose(&sing),
        Err(CreditscoreError::SingularMatrix { .. })
    ));
    let non_pd = Matrix::from_vec(2, 2, vec![1.0, 2.0, 2.0, 1.0]).unwrap();
    assert!(matches!(
        cholesky(&non_pd),
        Err(CreditscoreError::SingularMatrix { .. })
    ));

    assert!(matches!(
        auroc_gini(
            &[0.1, 0.2, 0.3],
            &[0, 0, 0],
            ScoreOrientation::HigherMeansRiskier,
            0.95
        ),
        Err(CreditscoreError::DegenerateTarget { .. })
    ));

    // 5. Unstratified Basic & Percentile bootstrap
    for &method in &[CiMethod::Percentile, CiMethod::Basic] {
        let rep = bootstrap_validation_metrics(
            &probs,
            &y,
            None,
            &BootstrapConfig {
                n_replicates: 40,
                strategy: BootstrapStrategy::Unstratified,
                ci_method: method,
                n_threads: 2,
                hl_groups: 5,
                ..BootstrapConfig::default()
            },
        )
        .unwrap();
        assert_eq!(rep.n_valid, 40);
        assert!(rep.auroc.ci.lower <= rep.auroc.ci.upper);
    }
}

#[test]
fn large_n_radix_sort_and_multithreaded_bootstrap_invariance() {
    // N = 2,500 exercises the O(N) radix-sort path (>= 1024) in binning, metrics, and bootstrap.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9001);
    let n = 2_500usize;
    let p = 5usize;
    let mut raw = vec![0.0_f64; n * p];
    let mut y = vec![0u8; n];
    for i in 0..n {
        let z0 = rng.next_standard_normal();
        let z1 = rng.next_standard_normal();
        let z2 = rng.next_standard_normal();
        let z3 = rng.next_standard_normal();
        let z4 = rng.next_standard_normal();
        // Mix negative, exact zero, and positive values including ties.
        raw[i * p] = (z0 * 10.0).round() / 2.0;
        raw[i * p + 1] = if i % 17 == 0 { -0.0 } else { z1 };
        raw[i * p + 2] = z2 * 100.0 - 50.0;
        raw[i * p + 3] = z3;
        raw[i * p + 4] = z4;
        let pd = sigmoid(-1.8 - 0.8 * z0 + 0.6 * z1 - 0.4 * z2 + 0.3 * z3 - 0.2 * z4);
        y[i] = u8::from(rng.next_f64() < pd);
    }

    let x = Matrix::from_vec(n, p, raw).unwrap();
    let names: Vec<String> = (0..p).map(|j| format!("f{j}")).collect();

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
        "radix pipeline 1t vs 4t intercept",
    );
    for j in 0..p {
        assert_close(
            sc1.logistic_fit.coefficients[j],
            sc4.logistic_fit.coefficients[j],
            1e-12,
            "radix pipeline 1t vs 4t beta",
        );
    }

    let pds1 = sc1.predict_pd_with_threads(&x, 1).unwrap();
    let pds4 = sc4.predict_pd_with_threads(&x, 4).unwrap();
    for (&a, &b) in pds1.iter().zip(pds4.iter()) {
        assert_close(a, b, 1e-12, "predict_pd 1t vs 4t");
    }

    // Verify validate_predictions matches standalone calls across all HL groupings.
    for &grp in &[
        HlGrouping::EqualCount,
        HlGrouping::TieAwareQuantile,
        HlGrouping::FixedIntervals,
    ] {
        let v = validate_predictions(&pds1, &y, 8, grp, HlSampleMode::InSample, 0.95).unwrap();
        let hl_direct = hosmer_lemeshow(&pds1, &y, 8, grp, HlSampleMode::InSample).unwrap();
        assert_close(
            v.hosmer_lemeshow.statistic,
            hl_direct.statistic,
            1e-13,
            "validate_predictions vs standalone HL",
        );
        let br_direct = brier_score(&pds1, &y).unwrap();
        assert_close(
            v.brier.brier_score,
            br_direct.brier_score,
            1e-15,
            "validate_predictions vs standalone Brier",
        );
    }

    // Verify 1t vs 4t bit-for-bit bootstrap invariance across all HL groupings + PSI + BCa.
    for &grp in &[
        HlGrouping::EqualCount,
        HlGrouping::TieAwareQuantile,
        HlGrouping::FixedIntervals,
    ] {
        let cfg1 = BootstrapConfig {
            n_replicates: 40,
            seed: 31415,
            ci_method: CiMethod::BCa,
            n_threads: 1,
            hl_groups: 5,
            hl_grouping: grp,
            ..BootstrapConfig::default()
        };
        let cfg4 = BootstrapConfig {
            n_threads: 4,
            ..cfg1.clone()
        };
        let r1 = bootstrap_validation_metrics(&pds1, &y, Some(&pds1), &cfg1).unwrap();
        let r4 = bootstrap_validation_metrics(&pds1, &y, Some(&pds1), &cfg4).unwrap();
        assert_eq!(r1, r4, "1t vs 4t bootstrap invariance failed for {grp:?}");
    }
}
