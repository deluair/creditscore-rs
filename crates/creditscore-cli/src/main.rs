//! Zero-dependency production command-line interface for `creditscore-core`.
//!
//! Supports `estimate`, `parity`, `bench`, `demo`, `version`, and `help`
//! using strictly Rust `std` and `creditscore-core`.

#![forbid(unsafe_code)]

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use creditscore_core::backtest::{
    binomial_backtest, portfolio_backtest, vasicek_backtest, BaselCorrelation, GradeBacktestInput,
    PortfolioBacktestReport, TrafficLightConfig, TrafficLightZone,
};
use creditscore_core::binning::{BinningConfig, BinningResult, MonotonicTrend, OptimalBinner};
use creditscore_core::bootstrap::{
    bootstrap_validation_metrics, BootstrapConfig, BootstrapMetricSummary, BootstrapStrategy,
    CiMethod, ScorecardBootstrapReport,
};
use creditscore_core::io::{read_csv_dataset, CsvOptions, Dataset, JsonValue};
use creditscore_core::linalg::{Matrix, WelfordAccumulator};
use creditscore_core::logistic::{CovarianceType, LogisticConfig, LogisticFit, LogisticRegression};
use creditscore_core::metrics::{
    psi_from_scores, validate_predictions, HlGrouping, HlSampleMode, PsiBand, PsiResult,
    PsiZeroHandling, ScoreOrientation, ValidationSummary,
};
use creditscore_core::rng::Xoshiro256PlusPlus;
use creditscore_core::scorecard::{PdoConfig, PointAllocation, Scorecard};
use creditscore_core::special::sigmoid;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Parsed common modeling & runtime options.
#[derive(Debug, Clone)]
struct CliConfig {
    input: Option<PathBuf>,
    expected: Option<PathBuf>,
    output: Option<PathBuf>,
    target: Option<String>,
    threads: usize,
    lambda: f64,
    min_bins: usize,
    max_bins: usize,
    min_bin_size: f64,
    max_prebins: Option<usize>,
    bootstrap_reps: usize,
    seed: u64,
    target_score: f64,
    target_odds: f64,
    pdo: f64,
    hl_groups: usize,
    rho: Option<f64>,
    runs: usize,
    warmup: usize,
    demo_n: usize,
    demo_features: usize,
    json_output: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            input: None,
            expected: None,
            output: None,
            target: None,
            threads: 0,
            lambda: 1.0,
            min_bins: 2,
            max_bins: 6,
            min_bin_size: 0.05,
            max_prebins: Some(64),
            bootstrap_reps: 200,
            seed: 42,
            target_score: 600.0,
            target_odds: 50.0,
            pdo: 20.0,
            hl_groups: 10,
            rho: None,
            runs: 3,
            warmup: 0,
            demo_n: 10_000,
            demo_features: 8,
            json_output: false,
        }
    }
}

/// Per-stage wall-clock timings in milliseconds.
#[derive(Debug, Clone, Copy)]
struct PipelineTimings {
    binning_ms: f64,
    transform_ms: f64,
    logistic_ms: f64,
    scoring_ms: f64,
    validation_ms: f64,
    psi_ms: f64,
    backtest_ms: f64,
    bootstrap_ms: f64,
    total_ms: f64,
}

/// Complete output bundle of one pipeline execution.
struct PipelineOutput {
    binnings: Vec<BinningResult>,
    scorecard: Scorecard,
    scores_exact: Vec<f64>,
    scores_rounded: Vec<i64>,
    pds: Vec<f64>,
    validation: ValidationSummary,
    psi: Option<PsiResult>,
    backtest: PortfolioBacktestReport,
    bootstrap: Option<ScorecardBootstrapReport>,
    timings: PipelineTimings,
    threads_used: usize,
}

fn print_usage() {
    println!(
        "\
creditscore {VERSION} — Pure Base Rust Credit Risk Scorecard Engine

USAGE:
    creditscore <COMMAND> [OPTIONS]

COMMANDS:
    estimate    Fit WoE binning, L2 Newton-CG logistic scorecard, validation, Basel backtest & bootstrap CIs
    parity      Run exact numerical parity suite on a parity CSV and emit machine-readable JSON
    bench       Run cold + warm end-to-end benchmark timings and print median ms + key estimates
    demo        Run self-contained synthetic credit portfolio example and print formatted summary
    version     Print version and default PDO scaling metadata as JSON
    help        Display this help message

COMMON OPTIONS:
    --input <csv>            Input CSV file path (required for estimate, parity, bench)
    --output <json>          Output JSON file path (writes file and prints JSON to stdout)
    --expected <csv>         Optional baseline CSV for out-of-sample PSI calculation
    --target <col>           Target binary column name or 0-based index (auto-detected if omitted)
    --threads <N>            Worker threads (0 = available parallelism, default 0)
    --lambda <f64>           L2 ridge regularization strength (default 1.0)
    --min-bins <usize>       Minimum monotonic bins per feature (default 2)
    --max-bins <usize>       Maximum monotonic bins per feature (default 6)
    --min-bin-size <f64>     Minimum population share per bin (default 0.05)
    --max-prebins <usize>    Max tie-aware pre-bins; 0 = exact all unique values (default 64)
    --bootstrap-reps <usize> Bootstrap replicates; 0 = disable bootstrap (default 200)
    --seed <u64>             Deterministic PRNG seed (default 42)
    --target-score <f64>     PDO anchor score (default 600.0)
    --target-odds <f64>      PDO anchor Good:Bad odds (default 50.0)
    --pdo <f64>              Points to Double the Odds (default 20.0)
    --hl-groups <usize>      Hosmer-Lemeshow risk deciles/groups (default 10)
    --rho <f64>              Fixed Vasicek asset correlation in (0, 1); default Basel Corporate IRB
    --runs <usize>           Number of warm timing runs for `bench` (default 3)
    --warmup <usize>         Extra warmup runs before timed `bench` runs (default 0)
    --n <usize>              Sample size for `demo` (default 10000)
    --features <usize>       Feature count for `demo` (default 8)
    --json                   Emit JSON instead of formatted table in `demo`"
    );
}

fn next_arg<'a>(args: &'a [String], idx: &mut usize, flag: &str) -> Result<&'a str, String> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for option `{flag}`"))
}

fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid integer `{val}` for `{flag}`"))
}

fn parse_u64(val: &str, flag: &str) -> Result<u64, String> {
    val.parse::<u64>()
        .map_err(|_| format!("invalid u64 `{val}` for `{flag}`"))
}

fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    let parsed = val
        .parse::<f64>()
        .map_err(|_| format!("invalid float `{val}` for `{flag}`"))?;
    if !parsed.is_finite() {
        return Err(format!("non-finite float `{val}` for `{flag}`"));
    }
    Ok(parsed)
}

fn parse_options(args: &[String]) -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--input" | "-i" => {
                cfg.input = Some(PathBuf::from(next_arg(args, &mut i, arg)?));
            }
            "--expected" => {
                cfg.expected = Some(PathBuf::from(next_arg(args, &mut i, arg)?));
            }
            "--output" | "-o" => {
                cfg.output = Some(PathBuf::from(next_arg(args, &mut i, arg)?));
            }
            "--target" | "-t" => {
                cfg.target = Some(next_arg(args, &mut i, arg)?.to_string());
            }
            "--threads" | "-j" => {
                cfg.threads = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--lambda" => {
                cfg.lambda = parse_f64(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--min-bins" => {
                cfg.min_bins = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--max-bins" => {
                cfg.max_bins = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--min-bin-size" => {
                cfg.min_bin_size = parse_f64(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--max-prebins" => {
                let m = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
                cfg.max_prebins = if m == 0 { None } else { Some(m) };
            }
            "--bootstrap-reps" | "--reps" => {
                let reps = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
                if reps == 1 {
                    return Err("--bootstrap-reps must be 0 (disabled) or >= 2".to_string());
                }
                cfg.bootstrap_reps = reps;
            }
            "--seed" => {
                cfg.seed = parse_u64(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--target-score" => {
                cfg.target_score = parse_f64(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--target-odds" => {
                cfg.target_odds = parse_f64(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--pdo" => {
                cfg.pdo = parse_f64(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--hl-groups" => {
                cfg.hl_groups = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--rho" => {
                cfg.rho = Some(parse_f64(next_arg(args, &mut i, arg)?, arg)?);
            }
            "--runs" => {
                let r = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
                if r == 0 {
                    return Err("--runs must be >= 1".to_string());
                }
                cfg.runs = r;
            }
            "--warmup" => {
                cfg.warmup = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
            }
            "--n" => {
                let n = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
                if n < 50 {
                    return Err("--n must be >= 50".to_string());
                }
                cfg.demo_n = n;
            }
            "--features" => {
                let p = parse_usize(next_arg(args, &mut i, arg)?, arg)?;
                if p == 0 {
                    return Err("--features must be >= 1".to_string());
                }
                cfg.demo_features = p;
            }
            "--json" => {
                cfg.json_output = true;
            }
            other => {
                return Err(format!(
                    "unrecognized option `{other}`; run `creditscore help` for usage"
                ));
            }
        }
        i += 1;
    }
    Ok(cfg)
}

/// Parse an RFC-4180 CSV header line respecting double-quoted fields and escaped quotes.
fn parse_header_fields(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut fields = Vec::new();
    let mut i = 0usize;
    loop {
        if i < n && bytes[i] == b'"' {
            i += 1;
            let mut cur = Vec::new();
            while i < n {
                if bytes[i] == b'"' {
                    if i + 1 < n && bytes[i + 1] == b'"' {
                        cur.push(b'"');
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    cur.push(bytes[i]);
                    i += 1;
                }
            }
            fields.push(String::from_utf8_lossy(&cur).trim().to_string());
            while i < n && bytes[i] != b',' {
                i += 1;
            }
            if i < n && bytes[i] == b',' {
                i += 1;
                continue;
            }
            break;
        } else {
            let start = i;
            while i < n && bytes[i] != b',' {
                i += 1;
            }
            fields.push(line[start..i].trim().to_string());
            if i < n && bytes[i] == b',' {
                i += 1;
                continue;
            }
            break;
        }
    }
    fields
}

/// Inspect the CSV header to auto-detect the binary target column when `--target` is omitted.
fn detect_target_column(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut header = String::new();
    loop {
        header.clear();
        let n = reader
            .read_line(&mut header)
            .map_err(|e| format!("failed reading header of {}: {e}", path.display()))?;
        if n == 0 {
            return Err(format!("CSV file {} is empty", path.display()));
        }
        let trimmed = header.trim();
        if !trimmed.is_empty() {
            let clean = trimmed.strip_prefix('\u{feff}').unwrap_or(trimmed);
            let cols = parse_header_fields(clean);
            if cols.len() < 2 {
                return Err(format!(
                    "CSV file {} has fewer than 2 columns",
                    path.display()
                ));
            }
            const CANDIDATES: &[&str] = &[
                "default",
                "y",
                "target",
                "bad",
                "is_default",
                "default_flag",
                "label",
                "charge_off",
                "status",
            ];
            for cand in CANDIDATES {
                if let Some(found) = cols.iter().find(|c| c.eq_ignore_ascii_case(cand)) {
                    return Ok(found.clone());
                }
            }
            return Ok(cols[cols.len() - 1].clone());
        }
    }
}

fn load_dataset(path: &Path, target_override: Option<&str>) -> Result<Dataset, String> {
    let target_col = match target_override {
        Some(t) => t.to_string(),
        None => detect_target_column(path)?,
    };
    let opts = CsvOptions {
        target_column: target_col,
        ..CsvOptions::default()
    };
    read_csv_dataset(path, &opts).map_err(|e| format!("failed loading {}: {e}", path.display()))
}

fn resolve_threads(requested: usize) -> usize {
    if requested == 0 {
        thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
    } else {
        requested
    }
    .max(1)
}

fn resolve_correlation(rho: Option<f64>) -> BaselCorrelation {
    match rho {
        Some(r) => BaselCorrelation::Fixed(r),
        None => BaselCorrelation::CorporateIrb,
    }
}

fn run_pipeline(
    dataset: &Dataset,
    expected_dataset: Option<&Dataset>,
    cfg: &CliConfig,
) -> Result<PipelineOutput, String> {
    let threads_used = resolve_threads(cfg.threads);
    let t_total = Instant::now();

    let bin_cfg = BinningConfig {
        min_bins: cfg.min_bins,
        max_bins: cfg.max_bins,
        min_bin_size: cfg.min_bin_size,
        max_prebins: cfg.max_prebins,
        monotonic_trend: MonotonicTrend::Auto,
        missing_fallback_zero: true,
        n_threads: threads_used,
        ..BinningConfig::default()
    };
    let log_cfg = LogisticConfig {
        l2_lambda: cfg.lambda,
        fit_intercept: true,
        covariance_type: CovarianceType::InverseHessian,
        n_threads: threads_used,
        ..LogisticConfig::default()
    };
    let pdo_cfg = PdoConfig {
        target_score: cfg.target_score,
        target_odds: cfg.target_odds,
        pdo: cfg.pdo,
        allocation: PointAllocation::BasePlusAttributes,
    };

    // 1. Optimal monotonic WoE/IV binning.
    let t0 = Instant::now();
    let binner = OptimalBinner::new(bin_cfg).map_err(|e| e.to_string())?;
    let binnings = binner
        .fit_all(&dataset.feature_names, &dataset.features, &dataset.targets)
        .map_err(|e| e.to_string())?;
    let binning_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 2. WoE matrix transform.
    let t0 = Instant::now();
    let woe_x =
        OptimalBinner::transform_matrix_with_threads(&binnings, &dataset.features, threads_used)
            .map_err(|e| e.to_string())?;
    let transform_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 3. L2 Newton-CG logistic regression.
    let t0 = Instant::now();
    let logreg = LogisticRegression::new(log_cfg).map_err(|e| e.to_string())?;
    let logistic_fit = logreg
        .fit(&woe_x, &dataset.targets)
        .map_err(|e| e.to_string())?;
    let logistic_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 4. PDO scorecard construction & single-pass fused scoring.
    let t0 = Instant::now();
    let scorecard = Scorecard::from_binning_and_logistic(binnings.clone(), logistic_fit, pdo_cfg)
        .map_err(|e| e.to_string())?;
    let (scores_exact, scores_rounded, pds) = scorecard
        .score_all_with_threads(&dataset.features, threads_used)
        .map_err(|e| e.to_string())?;
    let scoring_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 5. Discrimination & calibration validation.
    let t0 = Instant::now();
    let validation = validate_predictions(
        &pds,
        &dataset.targets,
        cfg.hl_groups,
        HlGrouping::EqualCount,
        HlSampleMode::InSample,
        0.95,
    )
    .map_err(|e| e.to_string())?;
    let validation_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 6. Population Stability Index (out-of-sample vs --expected, or temporal 50/50 split).
    let t0 = Instant::now();
    let psi_handling = PsiZeroHandling::ClipFloor {
        eps: 1e-4,
        renormalize: false,
    };
    let psi = if let Some(exp_ds) = expected_dataset {
        let exp_scores = scorecard
            .score_exact_with_threads(&exp_ds.features, threads_used)
            .map_err(|e| e.to_string())?;
        psi_from_scores(&exp_scores, &scores_exact, 10, None, psi_handling).ok()
    } else if scores_exact.len() >= 20 {
        let mid = scores_exact.len() / 2;
        psi_from_scores(
            &scores_exact[..mid],
            &scores_exact[mid..],
            10,
            None,
            psi_handling,
        )
        .ok()
    } else {
        None
    };
    let psi_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 7. Basel portfolio PD backtest across Hosmer-Lemeshow risk deciles.
    let t0 = Instant::now();
    let grade_inputs: Vec<GradeBacktestInput> = validation
        .hosmer_lemeshow
        .bins
        .iter()
        .map(|b| GradeBacktestInput {
            grade_id: format!("D{:02}", b.group_index + 1),
            n_obligors: b.count,
            n_defaults: b.observed_bads,
            forecast_pd: b.mean_prob.clamp(1e-9, 1.0 - 1e-9),
        })
        .collect();
    let backtest = portfolio_backtest(
        &grade_inputs,
        resolve_correlation(cfg.rho),
        &TrafficLightConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    let backtest_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // 8. Parallel deterministic bootstrap confidence intervals.
    let t0 = Instant::now();
    let bootstrap = if cfg.bootstrap_reps >= 2 {
        let boot_cfg = BootstrapConfig {
            n_replicates: cfg.bootstrap_reps,
            confidence_level: 0.95,
            seed: cfg.seed,
            strategy: BootstrapStrategy::Stratified,
            ci_method: CiMethod::Percentile,
            n_threads: threads_used,
            hl_groups: cfg.hl_groups,
            hl_grouping: HlGrouping::EqualCount,
            hl_sample_mode: HlSampleMode::InSample,
            orientation: ScoreOrientation::HigherMeansRiskier,
            ..BootstrapConfig::default()
        };
        Some(
            bootstrap_validation_metrics(&pds, &dataset.targets, None, &boot_cfg)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let bootstrap_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1_000.0;

    Ok(PipelineOutput {
        binnings,
        scorecard,
        scores_exact,
        scores_rounded,
        pds,
        validation,
        psi,
        backtest,
        bootstrap,
        timings: PipelineTimings {
            binning_ms,
            transform_ms,
            logistic_ms,
            scoring_ms,
            validation_ms,
            psi_ms,
            backtest_ms,
            bootstrap_ms,
            total_ms,
        },
        threads_used,
    })
}

fn zone_str(z: TrafficLightZone) -> &'static str {
    match z {
        TrafficLightZone::Green => "Green",
        TrafficLightZone::Yellow => "Yellow",
        TrafficLightZone::Red => "Red",
    }
}

fn psi_band_str(b: PsiBand) -> &'static str {
    match b {
        PsiBand::Stable => "Stable",
        PsiBand::ModerateShift => "ModerateShift",
        PsiBand::SignificantShift => "SignificantShift",
    }
}

fn trend_str(t: MonotonicTrend) -> &'static str {
    match t {
        MonotonicTrend::Auto => "Auto",
        MonotonicTrend::Increasing => "Increasing",
        MonotonicTrend::Decreasing => "Decreasing",
        MonotonicTrend::Peak => "Peak",
        MonotonicTrend::Valley => "Valley",
        MonotonicTrend::Unconstrained => "Unconstrained",
    }
}

fn json_f64_vec(vals: &[f64]) -> JsonValue {
    JsonValue::Array(vals.iter().map(|&v| JsonValue::Float(v)).collect())
}

fn json_opt_f64(val: Option<f64>) -> JsonValue {
    match val {
        Some(v) => JsonValue::Float(v),
        None => JsonValue::Null,
    }
}

fn json_opt_usize(val: Option<usize>) -> JsonValue {
    match val {
        Some(v) => JsonValue::UInt(v as u64),
        None => JsonValue::Null,
    }
}

fn json_bootstrap_metric(m: &BootstrapMetricSummary) -> JsonValue {
    JsonValue::Object(vec![
        ("point_estimate".into(), JsonValue::Float(m.point_estimate)),
        ("bootstrap_mean".into(), JsonValue::Float(m.bootstrap_mean)),
        ("bootstrap_se".into(), JsonValue::Float(m.bootstrap_se)),
        ("bias".into(), JsonValue::Float(m.bias)),
        ("ci_lower".into(), JsonValue::Float(m.ci.lower)),
        ("ci_upper".into(), JsonValue::Float(m.ci.upper)),
        (
            "confidence_level".into(),
            JsonValue::Float(m.ci.confidence_level),
        ),
        (
            "n_valid_replicates".into(),
            JsonValue::UInt(m.n_valid_replicates as u64),
        ),
    ])
}

fn json_logistic_fit(fit: &LogisticFit, include_cov: bool) -> JsonValue {
    let mut fields = vec![
        ("intercept".into(), JsonValue::Float(fit.intercept)),
        ("coefficients".into(), json_f64_vec(&fit.coefficients)),
        ("std_errors".into(), json_f64_vec(&fit.std_errors)),
        ("z_stats".into(), json_f64_vec(&fit.z_stats)),
        ("p_values".into(), json_f64_vec(&fit.p_values)),
        (
            "log_likelihood".into(),
            JsonValue::Float(fit.log_likelihood),
        ),
        (
            "null_log_likelihood".into(),
            JsonValue::Float(fit.null_log_likelihood),
        ),
        ("deviance".into(), JsonValue::Float(fit.deviance)),
        ("null_deviance".into(), JsonValue::Float(fit.null_deviance)),
        ("lr_stat".into(), JsonValue::Float(fit.lr_stat)),
        ("lr_p_value".into(), JsonValue::Float(fit.lr_p_value)),
        ("effective_df".into(), JsonValue::Float(fit.effective_df)),
        ("aic".into(), JsonValue::Float(fit.aic)),
        ("bic".into(), JsonValue::Float(fit.bic)),
        ("mcfadden_r2".into(), JsonValue::Float(fit.mcfadden_r2)),
        ("n_obs".into(), JsonValue::UInt(fit.n_obs as u64)),
        ("n_iter".into(), JsonValue::UInt(fit.n_iter as u64)),
        (
            "cg_iters_total".into(),
            JsonValue::UInt(fit.cg_iters_total as u64),
        ),
        ("grad_norm_inf".into(), JsonValue::Float(fit.grad_norm_inf)),
        ("converged".into(), JsonValue::Bool(fit.converged)),
        ("l2_lambda".into(), JsonValue::Float(fit.l2_lambda)),
    ];
    if include_cov {
        fields.push((
            "covariance_flat".into(),
            json_f64_vec(fit.covariance.as_slice()),
        ));
    }
    JsonValue::Object(fields)
}

fn json_score_summary(scores: &[f64]) -> JsonValue {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut acc = WelfordAccumulator::new();
    for &s in scores {
        if s < min_v {
            min_v = s;
        }
        if s > max_v {
            max_v = s;
        }
        acc.push(s);
    }
    let std_v = acc.sample_variance().unwrap_or(0.0).max(0.0).sqrt();
    JsonValue::Object(vec![
        ("min".into(), JsonValue::Float(min_v)),
        ("max".into(), JsonValue::Float(max_v)),
        ("mean".into(), JsonValue::Float(acc.mean())),
        ("std".into(), JsonValue::Float(std_v)),
    ])
}

fn json_timings(t: PipelineTimings, io_load_ms: Option<f64>) -> JsonValue {
    let mut fields = Vec::new();
    if let Some(io_ms) = io_load_ms {
        fields.push(("io_load_ms".into(), JsonValue::Float(io_ms)));
    }
    fields.extend([
        ("binning_ms".into(), JsonValue::Float(t.binning_ms)),
        ("transform_ms".into(), JsonValue::Float(t.transform_ms)),
        ("logistic_ms".into(), JsonValue::Float(t.logistic_ms)),
        ("scoring_ms".into(), JsonValue::Float(t.scoring_ms)),
        ("validation_ms".into(), JsonValue::Float(t.validation_ms)),
        ("psi_ms".into(), JsonValue::Float(t.psi_ms)),
        ("backtest_ms".into(), JsonValue::Float(t.backtest_ms)),
        ("bootstrap_ms".into(), JsonValue::Float(t.bootstrap_ms)),
        ("compute_total_ms".into(), JsonValue::Float(t.total_ms)),
    ]);
    JsonValue::Object(fields)
}

fn json_binning_and_scorecard(out: &PipelineOutput) -> (JsonValue, JsonValue) {
    let features_json: Vec<JsonValue> = out
        .binnings
        .iter()
        .zip(out.scorecard.features.iter())
        .map(|(bres, fsc)| {
            let bins_json: Vec<JsonValue> = fsc
                .bins
                .iter()
                .map(|fb| {
                    JsonValue::Object(vec![
                        (
                            "bin_index".into(),
                            JsonValue::UInt(fb.stats.bin_index as u64),
                        ),
                        ("lower_bound".into(), JsonValue::Float(fb.stats.lower_bound)),
                        ("upper_bound".into(), JsonValue::Float(fb.stats.upper_bound)),
                        ("count".into(), JsonValue::UInt(fb.stats.count as u64)),
                        ("goods".into(), JsonValue::UInt(fb.stats.goods as u64)),
                        ("bads".into(), JsonValue::UInt(fb.stats.bads as u64)),
                        ("event_rate".into(), JsonValue::Float(fb.stats.event_rate)),
                        ("good_share".into(), JsonValue::Float(fb.stats.good_share)),
                        ("bad_share".into(), JsonValue::Float(fb.stats.bad_share)),
                        ("woe".into(), JsonValue::Float(fb.stats.woe)),
                        (
                            "iv_contribution".into(),
                            JsonValue::Float(fb.stats.iv_contribution),
                        ),
                        ("exact_points".into(), JsonValue::Float(fb.exact_points)),
                        ("rounded_points".into(), JsonValue::Int(fb.rounded_points)),
                    ])
                })
                .collect();

            let miss_json = match fsc.missing_bin {
                Some(ref mb) => JsonValue::Object(vec![
                    ("count".into(), JsonValue::UInt(mb.stats.count as u64)),
                    ("goods".into(), JsonValue::UInt(mb.stats.goods as u64)),
                    ("bads".into(), JsonValue::UInt(mb.stats.bads as u64)),
                    ("event_rate".into(), JsonValue::Float(mb.stats.event_rate)),
                    ("woe".into(), JsonValue::Float(mb.stats.woe)),
                    (
                        "iv_contribution".into(),
                        JsonValue::Float(mb.stats.iv_contribution),
                    ),
                    ("exact_points".into(), JsonValue::Float(mb.exact_points)),
                    ("rounded_points".into(), JsonValue::Int(mb.rounded_points)),
                ]),
                None => JsonValue::Null,
            };

            JsonValue::Object(vec![
                ("feature".into(), JsonValue::Str(bres.feature_name.clone())),
                (
                    "resolved_trend".into(),
                    JsonValue::Str(trend_str(bres.resolved_trend).to_string()),
                ),
                ("n_bins".into(), JsonValue::UInt(bres.bins.len() as u64)),
                ("n_prebins".into(), JsonValue::UInt(bres.n_prebins as u64)),
                ("total_iv".into(), JsonValue::Float(bres.total_iv)),
                ("beta".into(), JsonValue::Float(fsc.beta)),
                ("cutpoints".into(), json_f64_vec(&bres.cutpoints)),
                ("bins".into(), JsonValue::Array(bins_json)),
                ("missing_bin".into(), miss_json),
            ])
        })
        .collect();

    let scorecard_json = JsonValue::Object(vec![
        (
            "target_score".into(),
            JsonValue::Float(out.scorecard.pdo.target_score),
        ),
        (
            "target_odds".into(),
            JsonValue::Float(out.scorecard.pdo.target_odds),
        ),
        ("pdo".into(), JsonValue::Float(out.scorecard.pdo.pdo)),
        ("factor".into(), JsonValue::Float(out.scorecard.factor)),
        ("offset".into(), JsonValue::Float(out.scorecard.offset)),
        (
            "base_points_exact".into(),
            JsonValue::Float(out.scorecard.base_points_exact),
        ),
        (
            "base_points_rounded".into(),
            JsonValue::Int(out.scorecard.base_points_rounded),
        ),
        (
            "score_summary".into(),
            json_score_summary(&out.scores_exact),
        ),
    ]);

    (JsonValue::Array(features_json), scorecard_json)
}

fn json_validation_and_psi(val: &ValidationSummary, psi: Option<&PsiResult>) -> JsonValue {
    let hl_bins: Vec<JsonValue> = val
        .hosmer_lemeshow
        .bins
        .iter()
        .map(|b| {
            JsonValue::Object(vec![
                ("group".into(), JsonValue::UInt(b.group_index as u64)),
                ("count".into(), JsonValue::UInt(b.count as u64)),
                ("mean_prob".into(), JsonValue::Float(b.mean_prob)),
                (
                    "observed_bads".into(),
                    JsonValue::UInt(b.observed_bads as u64),
                ),
                ("expected_bads".into(), JsonValue::Float(b.expected_bads)),
                (
                    "chi2_contribution".into(),
                    JsonValue::Float(b.chi2_contribution),
                ),
            ])
        })
        .collect();

    let psi_json = match psi {
        Some(p) => JsonValue::Object(vec![
            ("psi".into(), JsonValue::Float(p.psi)),
            ("band".into(), JsonValue::Str(psi_band_str(p.band).into())),
            ("chi2_stat".into(), JsonValue::Float(p.chi2_stat)),
            ("df".into(), JsonValue::UInt(p.df as u64)),
            ("p_value".into(), JsonValue::Float(p.p_value)),
            (
                "critical_value_95".into(),
                JsonValue::Float(p.critical_value_95),
            ),
            ("n_expected".into(), JsonValue::UInt(p.n_expected as u64)),
            ("n_actual".into(), JsonValue::UInt(p.n_actual as u64)),
        ]),
        None => JsonValue::Null,
    };

    JsonValue::Object(vec![
        ("auroc".into(), JsonValue::Float(val.auroc.auroc)),
        ("gini".into(), JsonValue::Float(val.auroc.gini)),
        (
            "delong_se_auroc".into(),
            json_opt_f64(val.auroc.delong_se_auroc),
        ),
        (
            "delong_se_gini".into(),
            json_opt_f64(val.auroc.delong_se_gini),
        ),
        ("delong_ci_lower".into(), json_opt_f64(val.auroc.ci_lower)),
        ("delong_ci_upper".into(), json_opt_f64(val.auroc.ci_upper)),
        ("ks".into(), JsonValue::Float(val.ks.ks)),
        ("ks_threshold".into(), JsonValue::Float(val.ks.threshold)),
        (
            "ks_p_value_asymptotic".into(),
            JsonValue::Float(val.ks.p_value_asymptotic),
        ),
        (
            "ks_p_value_stephens".into(),
            JsonValue::Float(val.ks.p_value_stephens),
        ),
        (
            "hosmer_lemeshow_chi2".into(),
            JsonValue::Float(val.hosmer_lemeshow.statistic),
        ),
        (
            "hosmer_lemeshow_df".into(),
            JsonValue::UInt(val.hosmer_lemeshow.df as u64),
        ),
        (
            "hosmer_lemeshow_p_value".into(),
            JsonValue::Float(val.hosmer_lemeshow.p_value),
        ),
        ("hosmer_lemeshow_bins".into(), JsonValue::Array(hl_bins)),
        (
            "brier_score".into(),
            JsonValue::Float(val.brier.brier_score),
        ),
        (
            "expected_brier_under_h0".into(),
            JsonValue::Float(val.brier.expected_brier_under_h0),
        ),
        (
            "spiegelhalter_z".into(),
            JsonValue::Float(val.brier.spiegelhalter_z),
        ),
        (
            "spiegelhalter_p_value".into(),
            JsonValue::Float(val.brier.spiegelhalter_p_value),
        ),
        ("psi".into(), psi_json),
    ])
}

fn json_backtest(bt: &PortfolioBacktestReport) -> JsonValue {
    let grades: Vec<JsonValue> = bt
        .grades
        .iter()
        .map(|g| {
            JsonValue::Object(vec![
                ("grade_id".into(), JsonValue::Str(g.grade_id.clone())),
                (
                    "n_obligors".into(),
                    JsonValue::UInt(g.binomial.n_obligors as u64),
                ),
                (
                    "n_defaults".into(),
                    JsonValue::UInt(g.binomial.n_defaults as u64),
                ),
                (
                    "forecast_pd".into(),
                    JsonValue::Float(g.binomial.forecast_pd),
                ),
                (
                    "observed_dr".into(),
                    JsonValue::Float(g.binomial.observed_dr),
                ),
                (
                    "binomial_p_upper".into(),
                    JsonValue::Float(g.binomial.p_value_upper),
                ),
                (
                    "binomial_p_two_sided".into(),
                    JsonValue::Float(g.binomial.p_value_two_sided),
                ),
                (
                    "clopper_pearson_lower".into(),
                    JsonValue::Float(g.binomial.clopper_pearson_lower),
                ),
                (
                    "clopper_pearson_upper".into(),
                    JsonValue::Float(g.binomial.clopper_pearson_upper),
                ),
                (
                    "binomial_zone".into(),
                    JsonValue::Str(zone_str(g.binomial.zone).into()),
                ),
                (
                    "asset_correlation".into(),
                    JsonValue::Float(g.vasicek.asset_correlation),
                ),
                (
                    "vasicek_p_exact_upper".into(),
                    JsonValue::Float(g.vasicek.p_value_exact_upper),
                ),
                (
                    "vasicek_p_asymptotic_upper".into(),
                    json_opt_f64(g.vasicek.p_value_asymptotic_upper),
                ),
                (
                    "vasicek_worst_case_dr_yellow".into(),
                    JsonValue::Float(g.vasicek.worst_case_dr_yellow),
                ),
                (
                    "vasicek_worst_case_dr_red".into(),
                    JsonValue::Float(g.vasicek.worst_case_dr_red),
                ),
                (
                    "vasicek_zone".into(),
                    JsonValue::Str(zone_str(g.vasicek.zone).into()),
                ),
            ])
        })
        .collect();

    JsonValue::Object(vec![
        (
            "total_obligors".into(),
            JsonValue::UInt(bt.total_obligors as u64),
        ),
        (
            "total_defaults".into(),
            JsonValue::UInt(bt.total_defaults as u64),
        ),
        (
            "portfolio_forecast_pd".into(),
            JsonValue::Float(bt.portfolio_forecast_pd),
        ),
        (
            "portfolio_observed_dr".into(),
            JsonValue::Float(bt.portfolio_observed_dr),
        ),
        ("aggregate_chi2".into(), JsonValue::Float(bt.aggregate_chi2)),
        (
            "aggregate_df".into(),
            JsonValue::UInt(bt.aggregate_df as u64),
        ),
        (
            "aggregate_p_value".into(),
            JsonValue::Float(bt.aggregate_p_value),
        ),
        ("grades".into(), JsonValue::Array(grades)),
    ])
}

fn json_bootstrap_report(rep: Option<&ScorecardBootstrapReport>) -> JsonValue {
    match rep {
        Some(r) => JsonValue::Object(vec![
            ("n_requested".into(), JsonValue::UInt(r.n_requested as u64)),
            ("n_valid".into(), JsonValue::UInt(r.n_valid as u64)),
            ("seed".into(), JsonValue::UInt(r.seed)),
            ("auroc".into(), json_bootstrap_metric(&r.auroc)),
            ("gini".into(), json_bootstrap_metric(&r.gini)),
            ("ks".into(), json_bootstrap_metric(&r.ks)),
            ("brier".into(), json_bootstrap_metric(&r.brier)),
            (
                "hosmer_lemeshow_chi2".into(),
                json_bootstrap_metric(&r.hosmer_lemeshow_chi2),
            ),
            (
                "observed_default_rate".into(),
                json_bootstrap_metric(&r.observed_default_rate),
            ),
        ]),
        None => JsonValue::Null,
    }
}

fn emit_json(payload: &JsonValue, output_path: Option<&Path>) -> Result<(), String> {
    let text = payload.to_json_pretty();
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating directory {}: {e}", parent.display()))?;
            }
        }
        fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
    }
    println!("{text}");
    Ok(())
}

fn cmd_estimate(args: &[String]) -> Result<(), String> {
    let cfg = parse_options(args)?;
    let input_path = cfg
        .input
        .as_ref()
        .ok_or_else(|| "estimate requires --input <csv>".to_string())?;

    let t_io = Instant::now();
    let dataset = load_dataset(input_path, cfg.target.as_deref())?;
    let expected_ds = match cfg.expected {
        Some(ref p) => Some(load_dataset(p, cfg.target.as_deref())?),
        None => None,
    };
    let io_load_ms = t_io.elapsed().as_secs_f64() * 1_000.0;

    let out = run_pipeline(&dataset, expected_ds.as_ref(), &cfg)?;
    let elapsed_ms = io_load_ms + out.timings.total_ms;

    let n_obs = dataset.n_obs();
    let n_bads: usize = dataset.targets.iter().map(|&y| usize::from(y == 1)).sum();
    let n_goods = n_obs - n_bads;
    let total_iv_sum: f64 = out.binnings.iter().map(|b| b.total_iv).sum();
    let (features_json, scorecard_json) = json_binning_and_scorecard(&out);

    let payload = JsonValue::Object(vec![
        ("command".into(), JsonValue::Str("estimate".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        (
            "input".into(),
            JsonValue::Str(input_path.display().to_string()),
        ),
        ("n_obs".into(), JsonValue::UInt(n_obs as u64)),
        (
            "n_features".into(),
            JsonValue::UInt(dataset.n_features() as u64),
        ),
        ("n_goods".into(), JsonValue::UInt(n_goods as u64)),
        ("n_bads".into(), JsonValue::UInt(n_bads as u64)),
        (
            "observed_default_rate".into(),
            JsonValue::Float((n_bads as f64) / (n_obs as f64)),
        ),
        ("threads".into(), JsonValue::UInt(out.threads_used as u64)),
        ("elapsed_ms".into(), JsonValue::Float(elapsed_ms)),
        (
            "timings_ms".into(),
            json_timings(out.timings, Some(io_load_ms)),
        ),
        ("total_iv_sum".into(), JsonValue::Float(total_iv_sum)),
        ("binning".into(), features_json),
        (
            "logistic".into(),
            json_logistic_fit(&out.scorecard.logistic_fit, false),
        ),
        ("scorecard".into(), scorecard_json),
        (
            "validation".into(),
            json_validation_and_psi(&out.validation, out.psi.as_ref()),
        ),
        ("backtest".into(), json_backtest(&out.backtest)),
        (
            "bootstrap".into(),
            json_bootstrap_report(out.bootstrap.as_ref()),
        ),
    ]);

    emit_json(&payload, cfg.output.as_deref())
}

fn cmd_parity(args: &[String]) -> Result<(), String> {
    let cfg = parse_options(args)?;
    let input_path = cfg
        .input
        .as_ref()
        .ok_or_else(|| "parity requires --input <csv>".to_string())?;

    let t_start = Instant::now();
    let dataset = load_dataset(input_path, cfg.target.as_deref())?;
    let expected_ds = match cfg.expected {
        Some(ref p) => Some(load_dataset(p, cfg.target.as_deref())?),
        None => None,
    };
    let out = run_pipeline(&dataset, expected_ds.as_ref(), &cfg)?;

    // Also fit direct raw-feature L2 logistic regression when the feature matrix is finite
    // so cross-language parity harnesses can independently verify logistic betas/SEs/Hessian.
    let has_nan = dataset.features.as_slice().iter().any(|v| !v.is_finite());
    let raw_logistic_l2 = if !has_nan {
        let logreg = LogisticRegression::new(LogisticConfig {
            l2_lambda: cfg.lambda,
            fit_intercept: true,
            covariance_type: CovarianceType::InverseHessian,
            n_threads: out.threads_used,
            ..LogisticConfig::default()
        })
        .map_err(|e| e.to_string())?;
        let fit = logreg
            .fit(&dataset.features, &dataset.targets)
            .map_err(|e| format!("raw_logistic_l2 failed: {e}"))?;
        json_logistic_fit(&fit, true)
    } else {
        JsonValue::Null
    };

    let raw_logistic_mle = if !has_nan {
        let logreg = LogisticRegression::new(LogisticConfig {
            l2_lambda: 0.0,
            fit_intercept: true,
            covariance_type: CovarianceType::InverseHessian,
            n_threads: out.threads_used,
            ..LogisticConfig::default()
        })
        .map_err(|e| e.to_string())?;
        let fit = logreg
            .fit(&dataset.features, &dataset.targets)
            .map_err(|e| format!("raw_logistic_mle failed: {e}"))?;
        json_logistic_fit(&fit, true)
    } else {
        JsonValue::Null
    };

    // Deterministic single-grade Basel reference backtest (n=1000, d=25, p=0.02, rho=0.12)
    // for exact mathematical parity checks against SciPy/R.
    let tl_cfg = TrafficLightConfig::default();
    let ref_binom = binomial_backtest(1_000, 25, 0.02, &tl_cfg).map_err(|e| e.to_string())?;
    let ref_vas = vasicek_backtest(1_000, 25, 0.02, BaselCorrelation::Fixed(0.12), &tl_cfg)
        .map_err(|e| e.to_string())?;

    let sample_k = out.scores_exact.len().min(10);
    let sample_exact_scores = json_f64_vec(&out.scores_exact[..sample_k]);
    let sample_rounded_scores = JsonValue::Array(
        out.scores_rounded[..sample_k]
            .iter()
            .map(|&s| JsonValue::Int(s))
            .collect(),
    );
    let sample_pds = json_f64_vec(&out.pds[..sample_k]);

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1_000.0;
    let n_obs = dataset.n_obs();
    let n_bads: usize = dataset.targets.iter().map(|&y| usize::from(y == 1)).sum();
    let (features_json, scorecard_json) = json_binning_and_scorecard(&out);

    let payload = JsonValue::Object(vec![
        ("command".into(), JsonValue::Str("parity".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        (
            "input".into(),
            JsonValue::Str(input_path.display().to_string()),
        ),
        ("n_obs".into(), JsonValue::UInt(n_obs as u64)),
        (
            "n_features".into(),
            JsonValue::UInt(dataset.n_features() as u64),
        ),
        ("n_goods".into(), JsonValue::UInt((n_obs - n_bads) as u64)),
        ("n_bads".into(), JsonValue::UInt(n_bads as u64)),
        ("threads".into(), JsonValue::UInt(out.threads_used as u64)),
        ("elapsed_ms".into(), JsonValue::Float(elapsed_ms)),
        ("binning".into(), features_json),
        (
            "woe_logistic".into(),
            json_logistic_fit(&out.scorecard.logistic_fit, true),
        ),
        ("raw_logistic_l2".into(), raw_logistic_l2),
        ("raw_logistic_mle".into(), raw_logistic_mle),
        ("scorecard".into(), scorecard_json),
        ("sample_exact_scores".into(), sample_exact_scores),
        ("sample_rounded_scores".into(), sample_rounded_scores),
        ("sample_pds".into(), sample_pds),
        (
            "validation".into(),
            json_validation_and_psi(&out.validation, out.psi.as_ref()),
        ),
        ("backtest".into(), json_backtest(&out.backtest)),
        (
            "reference_backtest".into(),
            JsonValue::Object(vec![
                ("n_obligors".into(), JsonValue::UInt(1_000)),
                ("n_defaults".into(), JsonValue::UInt(25)),
                ("forecast_pd".into(), JsonValue::Float(0.02)),
                ("rho".into(), JsonValue::Float(0.12)),
                (
                    "binomial_p_upper".into(),
                    JsonValue::Float(ref_binom.p_value_upper),
                ),
                (
                    "binomial_p_lower".into(),
                    JsonValue::Float(ref_binom.p_value_lower),
                ),
                (
                    "binomial_p_two_sided".into(),
                    JsonValue::Float(ref_binom.p_value_two_sided),
                ),
                (
                    "clopper_pearson_lower".into(),
                    JsonValue::Float(ref_binom.clopper_pearson_lower),
                ),
                (
                    "clopper_pearson_upper".into(),
                    JsonValue::Float(ref_binom.clopper_pearson_upper),
                ),
                (
                    "critical_defaults_yellow".into(),
                    json_opt_usize(ref_binom.critical_defaults_yellow),
                ),
                (
                    "critical_defaults_red".into(),
                    json_opt_usize(ref_binom.critical_defaults_red),
                ),
                (
                    "vasicek_p_exact_upper".into(),
                    JsonValue::Float(ref_vas.p_value_exact_upper),
                ),
                (
                    "vasicek_p_asymptotic_upper".into(),
                    json_opt_f64(ref_vas.p_value_asymptotic_upper),
                ),
                (
                    "vasicek_worst_case_dr_yellow".into(),
                    JsonValue::Float(ref_vas.worst_case_dr_yellow),
                ),
                (
                    "vasicek_worst_case_dr_red".into(),
                    JsonValue::Float(ref_vas.worst_case_dr_red),
                ),
            ]),
        ),
        (
            "bootstrap".into(),
            json_bootstrap_report(out.bootstrap.as_ref()),
        ),
    ]);

    emit_json(&payload, cfg.output.as_deref())
}

fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut s = vals.to_vec();
    s.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        0.5 * (s[mid - 1] + s[mid])
    }
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let cfg = parse_options(args)?;
    let input_path = cfg
        .input
        .as_ref()
        .ok_or_else(|| "bench requires --input <csv>".to_string())?;

    // Cold end-to-end pass (includes CSV disk ingestion + full pipeline).
    let t_cold_all = Instant::now();
    let t_io = Instant::now();
    let dataset = load_dataset(input_path, cfg.target.as_deref())?;
    let expected_ds = match cfg.expected {
        Some(ref p) => Some(load_dataset(p, cfg.target.as_deref())?),
        None => None,
    };
    let io_load_ms = t_io.elapsed().as_secs_f64() * 1_000.0;
    let cold_out = run_pipeline(&dataset, expected_ds.as_ref(), &cfg)?;
    let cold_end_to_end_ms = t_cold_all.elapsed().as_secs_f64() * 1_000.0;
    let cold_compute_ms = cold_out.timings.total_ms;

    // Optional extra warmup runs.
    for _ in 0..cfg.warmup {
        let _ = run_pipeline(&dataset, expected_ds.as_ref(), &cfg)?;
    }

    // Warm timed runs.
    let mut run_times_ms = Vec::with_capacity(cfg.runs);
    let mut stage_bin = Vec::with_capacity(cfg.runs);
    let mut stage_tr = Vec::with_capacity(cfg.runs);
    let mut stage_lr = Vec::with_capacity(cfg.runs);
    let mut stage_sc = Vec::with_capacity(cfg.runs);
    let mut stage_val = Vec::with_capacity(cfg.runs);
    let mut stage_psi = Vec::with_capacity(cfg.runs);
    let mut stage_bt = Vec::with_capacity(cfg.runs);
    let mut stage_boot = Vec::with_capacity(cfg.runs);

    let mut last_out = cold_out;
    for _ in 0..cfg.runs {
        let out = run_pipeline(&dataset, expected_ds.as_ref(), &cfg)?;
        run_times_ms.push(out.timings.total_ms);
        stage_bin.push(out.timings.binning_ms);
        stage_tr.push(out.timings.transform_ms);
        stage_lr.push(out.timings.logistic_ms);
        stage_sc.push(out.timings.scoring_ms);
        stage_val.push(out.timings.validation_ms);
        stage_psi.push(out.timings.psi_ms);
        stage_bt.push(out.timings.backtest_ms);
        stage_boot.push(out.timings.bootstrap_ms);
        last_out = out;
    }

    let median_ms = median_f64(&run_times_ms);
    let min_ms = run_times_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = run_times_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = run_times_ms.iter().sum::<f64>() / (run_times_ms.len() as f64);

    // Measure 1-thread vs N-thread scaling on the exact same dataset & run count.
    let threads_n = last_out.threads_used;
    let threads_1_ms = if threads_n == 1 {
        median_ms
    } else {
        let mut cfg_1t = cfg.clone();
        cfg_1t.threads = 1;
        let mut runs_1t = Vec::with_capacity(cfg.runs);
        for _ in 0..cfg.runs {
            let out_1t = run_pipeline(&dataset, expected_ds.as_ref(), &cfg_1t)?;
            runs_1t.push(out_1t.timings.total_ms);
        }
        median_f64(&runs_1t)
    };
    let scaling_speedup = if median_ms > 0.0 {
        threads_1_ms / median_ms
    } else {
        1.0
    };

    let total_iv_sum: f64 = last_out.binnings.iter().map(|b| b.total_iv).sum();
    let n_obs = dataset.n_obs();
    let n_bads: usize = dataset.targets.iter().map(|&y| usize::from(y == 1)).sum();

    let boot_ci = last_out
        .bootstrap
        .as_ref()
        .map(|b| (b.auroc.ci.lower, b.auroc.ci.upper));

    let payload = JsonValue::Object(vec![
        ("command".into(), JsonValue::Str("bench".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        (
            "input".into(),
            JsonValue::Str(input_path.display().to_string()),
        ),
        ("n_obs".into(), JsonValue::UInt(n_obs as u64)),
        (
            "n_features".into(),
            JsonValue::UInt(dataset.n_features() as u64),
        ),
        ("n_bads".into(), JsonValue::UInt(n_bads as u64)),
        (
            "observed_default_rate".into(),
            JsonValue::Float((n_bads as f64) / (n_obs as f64)),
        ),
        ("threads".into(), JsonValue::UInt(threads_n as u64)),
        ("runs".into(), JsonValue::UInt(cfg.runs as u64)),
        (
            "bootstrap_reps".into(),
            JsonValue::UInt(cfg.bootstrap_reps as u64),
        ),
        ("median_ms".into(), JsonValue::Float(median_ms)),
        ("scale_ms_median".into(), JsonValue::Float(median_ms)),
        (
            "threads_scaling".into(),
            JsonValue::Object(vec![
                ("threads_1".into(), JsonValue::UInt(1)),
                ("threads_1_ms".into(), JsonValue::Float(threads_1_ms)),
                ("threads_n".into(), JsonValue::UInt(threads_n as u64)),
                ("threads_n_ms".into(), JsonValue::Float(median_ms)),
                ("speedup_x".into(), JsonValue::Float(scaling_speedup)),
            ]),
        ),
        ("min_ms".into(), JsonValue::Float(min_ms)),
        ("max_ms".into(), JsonValue::Float(max_ms)),
        ("mean_ms".into(), JsonValue::Float(mean_ms)),
        (
            "cold_end_to_end_ms".into(),
            JsonValue::Float(cold_end_to_end_ms),
        ),
        ("cold_compute_ms".into(), JsonValue::Float(cold_compute_ms)),
        ("io_load_ms".into(), JsonValue::Float(io_load_ms)),
        ("run_times_ms".into(), json_f64_vec(&run_times_ms)),
        (
            "stage_medians_ms".into(),
            JsonValue::Object(vec![
                (
                    "binning_ms".into(),
                    JsonValue::Float(median_f64(&stage_bin)),
                ),
                (
                    "transform_ms".into(),
                    JsonValue::Float(median_f64(&stage_tr)),
                ),
                (
                    "logistic_ms".into(),
                    JsonValue::Float(median_f64(&stage_lr)),
                ),
                ("scoring_ms".into(), JsonValue::Float(median_f64(&stage_sc))),
                (
                    "validation_ms".into(),
                    JsonValue::Float(median_f64(&stage_val)),
                ),
                ("psi_ms".into(), JsonValue::Float(median_f64(&stage_psi))),
                (
                    "backtest_ms".into(),
                    JsonValue::Float(median_f64(&stage_bt)),
                ),
                (
                    "bootstrap_ms".into(),
                    JsonValue::Float(median_f64(&stage_boot)),
                ),
            ]),
        ),
        (
            "estimates".into(),
            JsonValue::Object(vec![
                ("total_iv_sum".into(), JsonValue::Float(total_iv_sum)),
                (
                    "intercept".into(),
                    JsonValue::Float(last_out.scorecard.logistic_fit.intercept),
                ),
                (
                    "coefficients".into(),
                    json_f64_vec(&last_out.scorecard.logistic_fit.coefficients),
                ),
                (
                    "log_likelihood".into(),
                    JsonValue::Float(last_out.scorecard.logistic_fit.log_likelihood),
                ),
                (
                    "mcfadden_r2".into(),
                    JsonValue::Float(last_out.scorecard.logistic_fit.mcfadden_r2),
                ),
                (
                    "n_iter".into(),
                    JsonValue::UInt(last_out.scorecard.logistic_fit.n_iter as u64),
                ),
                (
                    "cg_iters_total".into(),
                    JsonValue::UInt(last_out.scorecard.logistic_fit.cg_iters_total as u64),
                ),
                (
                    "grad_norm_inf".into(),
                    JsonValue::Float(last_out.scorecard.logistic_fit.grad_norm_inf),
                ),
                (
                    "auroc".into(),
                    JsonValue::Float(last_out.validation.auroc.auroc),
                ),
                (
                    "gini".into(),
                    JsonValue::Float(last_out.validation.auroc.gini),
                ),
                (
                    "delong_se_auroc".into(),
                    json_opt_f64(last_out.validation.auroc.delong_se_auroc),
                ),
                ("ks".into(), JsonValue::Float(last_out.validation.ks.ks)),
                (
                    "hosmer_lemeshow_chi2".into(),
                    JsonValue::Float(last_out.validation.hosmer_lemeshow.statistic),
                ),
                (
                    "hosmer_lemeshow_p_value".into(),
                    JsonValue::Float(last_out.validation.hosmer_lemeshow.p_value),
                ),
                (
                    "brier_score".into(),
                    JsonValue::Float(last_out.validation.brier.brier_score),
                ),
                (
                    "psi".into(),
                    json_opt_f64(last_out.psi.as_ref().map(|p| p.psi)),
                ),
                (
                    "bootstrap_auroc_ci_lower".into(),
                    json_opt_f64(boot_ci.map(|c| c.0)),
                ),
                (
                    "bootstrap_auroc_ci_upper".into(),
                    json_opt_f64(boot_ci.map(|c| c.1)),
                ),
            ]),
        ),
    ]);

    emit_json(&payload, cfg.output.as_deref())
}

/// Generate a deterministic synthetic banking loan portfolio for `demo`.
fn generate_demo_dataset(n: usize, p: usize, seed: u64) -> Result<Dataset, String> {
    let base_names = [
        "fico_score",
        "dti_ratio",
        "ltv_ratio",
        "credit_utilization",
        "log_loan_amount",
        "credit_history_mos",
        "income_to_loan",
        "prior_delinq_score",
    ];
    let feature_names: Vec<String> = (0..p)
        .map(|j| {
            if j < base_names.len() {
                base_names[j].to_string()
            } else {
                format!("risk_factor_{}", j + 1)
            }
        })
        .collect();

    let true_weights = [-0.85, 0.65, 0.50, 0.55, 0.30, -0.45, -0.40, 0.35];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut data = vec![0.0_f64; n * p];
    let mut targets = vec![0u8; n];

    for i in 0..n {
        let mut eta = -2.25;
        let row = &mut data[i * p..(i + 1) * p];
        for (j, slot) in row.iter_mut().enumerate() {
            let z = rng.next_standard_normal();
            let w = if j < true_weights.len() {
                true_weights[j]
            } else if j % 2 == 0 {
                -0.20
            } else {
                0.20
            };
            eta += w * z;

            *slot = match j {
                0 => (685.0 + 55.0 * z).clamp(480.0, 850.0),
                1 => (0.34 + 0.14 * z).clamp(0.02, 0.95),
                2 => (0.72 + 0.16 * z).clamp(0.10, 1.25),
                3 => (0.42 + 0.22 * z).clamp(0.0, 1.0),
                4 => (11.2 + 0.85 * z).clamp(8.5, 14.5),
                5 => (96.0 + 48.0 * z).clamp(6.0, 360.0),
                6 => {
                    // Introduce ~2% realistic missing income ratios.
                    if rng.next_f64() < 0.02 {
                        f64::NAN
                    } else {
                        (1.8 + 0.7 * z).clamp(0.2, 8.0)
                    }
                }
                7 => (0.5 + 1.0 * z).max(-2.5),
                _ => z,
            };
        }
        let pd = sigmoid(eta);
        targets[i] = u8::from(rng.next_f64() < pd);
    }

    let mat = Matrix::from_vec(n, p, data).map_err(|e| e.to_string())?;
    Dataset::new(feature_names, mat, targets, None).map_err(|e| e.to_string())
}

fn cmd_demo(args: &[String]) -> Result<(), String> {
    let cfg = parse_options(args)?;
    let t_gen = Instant::now();
    let dataset = generate_demo_dataset(cfg.demo_n, cfg.demo_features, cfg.seed)?;
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1_000.0;

    let out = run_pipeline(&dataset, None, &cfg)?;
    let n_obs = dataset.n_obs();
    let n_bads: usize = dataset.targets.iter().map(|&y| usize::from(y == 1)).sum();
    let n_goods = n_obs - n_bads;
    let dr = (n_bads as f64) / (n_obs as f64);

    if cfg.json_output || cfg.output.is_some() {
        let (features_json, scorecard_json) = json_binning_and_scorecard(&out);
        let payload = JsonValue::Object(vec![
            ("command".into(), JsonValue::Str("demo".into())),
            ("version".into(), JsonValue::Str(VERSION.into())),
            ("n_obs".into(), JsonValue::UInt(n_obs as u64)),
            (
                "n_features".into(),
                JsonValue::UInt(dataset.n_features() as u64),
            ),
            ("n_goods".into(), JsonValue::UInt(n_goods as u64)),
            ("n_bads".into(), JsonValue::UInt(n_bads as u64)),
            ("observed_default_rate".into(), JsonValue::Float(dr)),
            ("threads".into(), JsonValue::UInt(out.threads_used as u64)),
            ("data_gen_ms".into(), JsonValue::Float(gen_ms)),
            ("elapsed_ms".into(), JsonValue::Float(out.timings.total_ms)),
            ("timings_ms".into(), json_timings(out.timings, None)),
            ("binning".into(), features_json),
            (
                "logistic".into(),
                json_logistic_fit(&out.scorecard.logistic_fit, false),
            ),
            ("scorecard".into(), scorecard_json),
            (
                "validation".into(),
                json_validation_and_psi(&out.validation, out.psi.as_ref()),
            ),
            ("backtest".into(), json_backtest(&out.backtest)),
            (
                "bootstrap".into(),
                json_bootstrap_report(out.bootstrap.as_ref()),
            ),
        ]);
        return emit_json(&payload, cfg.output.as_deref());
    }

    println!(
        "creditscore {VERSION} — Synthetic Credit Risk Scorecard Demo (N={n_obs}, p={}, threads={})",
        dataset.n_features(),
        out.threads_used
    );
    println!(
        "Portfolio: {} goods, {} defaults (observed DR = {:.2}%)",
        n_goods,
        n_bads,
        100.0 * dr
    );
    println!(
        "PDO Scaling: Target Score = {:.1} at {:.1}:1 Good:Bad odds, PDO = {:.1} (Base Points = {:.2}, rounded = {})",
        out.scorecard.pdo.target_score,
        out.scorecard.pdo.target_odds,
        out.scorecard.pdo.pdo,
        out.scorecard.base_points_exact,
        out.scorecard.base_points_rounded
    );
    println!();
    println!(
        "{:<22} {:>10} {:>5} {:>10} {:>10} {:>10} {:>10}",
        "Feature", "Trend", "Bins", "IV", "Beta", "SE", "Wald z"
    );
    println!("{}", "-".repeat(83));
    for (j, (bres, fsc)) in out
        .binnings
        .iter()
        .zip(out.scorecard.features.iter())
        .enumerate()
    {
        let se = out.scorecard.logistic_fit.std_errors[j + 1];
        let z = out.scorecard.logistic_fit.z_stats[j + 1];
        println!(
            "{:<22} {:>10} {:>5} {:>10.5} {:>10.5} {:>10.5} {:>10.2}",
            bres.feature_name,
            trend_str(bres.resolved_trend),
            bres.bins.len(),
            bres.total_iv,
            fsc.beta,
            se,
            z
        );
    }
    println!();
    let fit = &out.scorecard.logistic_fit;
    println!(
        "Logistic Fit (L2 lambda={:.3}): intercept={:.5}, LL={:.3}, McFadden R2={:.4}, AIC={:.2}, iters={} (CG={}), ||g||_inf={:.2e}",
        fit.l2_lambda,
        fit.intercept,
        fit.log_likelihood,
        fit.mcfadden_r2,
        fit.aic,
        fit.n_iter,
        fit.cg_iters_total,
        fit.grad_norm_inf
    );
    let val = &out.validation;
    println!(
        "Discrimination: AUROC = {:.5} (DeLong SE = {:.5}), Gini = {:.5}, KS = {:.5} (Stephens p = {:.3e})",
        val.auroc.auroc,
        val.auroc.delong_se_auroc.unwrap_or(0.0),
        val.auroc.gini,
        val.ks.ks,
        val.ks.p_value_stephens
    );
    println!(
        "Calibration:    HL chi2({}) = {:.4} (p = {:.4}), Brier = {:.5} (Spiegelhalter z = {:.3}, p = {:.4})",
        val.hosmer_lemeshow.df,
        val.hosmer_lemeshow.statistic,
        val.hosmer_lemeshow.p_value,
        val.brier.brier_score,
        val.brier.spiegelhalter_z,
        val.brier.spiegelhalter_p_value
    );
    if let Some(ref p) = out.psi {
        println!(
            "Stability:      50/50 Split PSI = {:.5} ({}, chi2({}) = {:.4}, p = {:.4})",
            p.psi,
            psi_band_str(p.band),
            p.df,
            p.chi2_stat,
            p.p_value
        );
    }
    let green_v = out
        .backtest
        .grades
        .iter()
        .filter(|g| g.vasicek.zone == TrafficLightZone::Green)
        .count();
    let yellow_v = out
        .backtest
        .grades
        .iter()
        .filter(|g| g.vasicek.zone == TrafficLightZone::Yellow)
        .count();
    let red_v = out
        .backtest
        .grades
        .iter()
        .filter(|g| g.vasicek.zone == TrafficLightZone::Red)
        .count();
    println!(
        "Basel Backtest: Portfolio Forecast PD = {:.2}% vs Observed DR = {:.2}%, Aggregate chi2({}) = {:.3} (p = {:.4}), Vasicek zones: {}G/{}Y/{}R",
        100.0 * out.backtest.portfolio_forecast_pd,
        100.0 * out.backtest.portfolio_observed_dr,
        out.backtest.aggregate_df,
        out.backtest.aggregate_chi2,
        out.backtest.aggregate_p_value,
        green_v,
        yellow_v,
        red_v
    );
    if let Some(ref b) = out.bootstrap {
        println!(
            "Bootstrap (B={}, seed={}): AUROC 95% CI = [{:.5}, {:.5}], KS 95% CI = [{:.5}, {:.5}], Brier 95% CI = [{:.5}, {:.5}]",
            b.n_valid,
            b.seed,
            b.auroc.ci.lower,
            b.auroc.ci.upper,
            b.ks.ci.lower,
            b.ks.ci.upper,
            b.brier.ci.lower,
            b.brier.ci.upper
        );
    }
    println!();
    println!(
        "Timings (ms): total={:.2} | bin={:.2} | woe={:.2} | newton-cg={:.2} | score={:.2} | val={:.2} | psi={:.2} | backtest={:.2} | boot={:.2} (data gen={:.2})",
        out.timings.total_ms,
        out.timings.binning_ms,
        out.timings.transform_ms,
        out.timings.logistic_ms,
        out.timings.scoring_ms,
        out.timings.validation_ms,
        out.timings.psi_ms,
        out.timings.backtest_ms,
        out.timings.bootstrap_ms,
        gen_ms
    );

    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let command = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match command {
        "help" | "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        "version" | "-V" | "--version" => {
            let pdo = PdoConfig::default();
            let factor = pdo.factor().map_err(|e| e.to_string())?;
            let offset = pdo.offset().map_err(|e| e.to_string())?;
            let payload = JsonValue::Object(vec![
                (
                    "crate".to_string(),
                    JsonValue::Str("creditscore-cli".to_string()),
                ),
                ("version".to_string(), JsonValue::Str(VERSION.to_string())),
                (
                    "default_target_score".to_string(),
                    JsonValue::Float(pdo.target_score),
                ),
                (
                    "default_target_odds".to_string(),
                    JsonValue::Float(pdo.target_odds),
                ),
                ("default_pdo".to_string(), JsonValue::Float(pdo.pdo)),
                ("default_factor".to_string(), JsonValue::Float(factor)),
                ("default_offset".to_string(), JsonValue::Float(offset)),
            ]);
            println!("{}", payload.to_json_pretty());
            Ok(())
        }
        "estimate" => cmd_estimate(rest),
        "parity" => cmd_parity(rest),
        "bench" => cmd_bench(rest),
        "demo" => cmd_demo(rest),
        other => Err(format!(
            "unknown command `{other}`; run `creditscore help` for usage"
        )),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
