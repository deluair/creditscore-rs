//! `creditscore-core`: Pure base Rust credit risk scorecard and PD validation engine.
//!
//! Zero external crate dependencies (`std` only, including `std::thread::scope`
//! for multi-core parallelism). All fallible APIs return [`Result<T>`] without
//! panicking via `unwrap()` or `expect()`.
//!
//! # Modules
//! - [`binning`]: Exact dynamic-programming optimal monotonic WoE & IV binning.
//! - [`logistic`]: L2-regularized Jacobi-preconditioned Newton-CG logistic regression.
//! - [`scorecard`]: Points-to-Double-the-Odds (PDO) scaling and end-to-end pipeline.
//! - [`metrics`]: Exact $O(N \log N)$ AUROC/Gini/DeLong, KS, Hosmer-Lemeshow $\chi^2$, Brier, PSI/CSI.
//! - [`backtest`]: Basel binomial and exact/asymptotic Vasicek correlated PD backtesting.
//! - [`bootstrap`]: Thread-count-invariant parallel nonparametric bootstrap confidence intervals.
//! - [`linalg`]: Dense matrices, compensated summation, Welford variance, Cholesky/LU, matrix-free PCG.
//! - [`special`]: Pure-`std` IEEE-754 special functions and Gauss-Legendre quadrature.
//! - [`rng`]: Deterministic `SplitMix64` and `Xoshiro256PlusPlus` PRNGs.
//! - [`io`]: Zero-dependency CSV dataset I/O and structured JSON serialization.
//! - [`error`]: Structured [`CreditscoreError`] and [`Result`] alias.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod backtest;
pub mod binning;
pub mod bootstrap;
pub mod error;
pub mod io;
pub mod linalg;
pub mod logistic;
pub mod metrics;
pub mod rng;
pub mod scorecard;
pub mod special;

pub use backtest::{
    binomial_backtest, multi_period_vasicek_backtest, portfolio_backtest, vasicek_backtest,
    BaselCorrelation, BinomialBacktestResult, GradeBacktestInput, GradeBacktestRow,
    MultiPeriodVasicekResult, PeriodObservation, PortfolioBacktestReport, TrafficLightConfig,
    TrafficLightZone, VasicekBacktestResult,
};
pub use binning::{
    BinStats, BinningConfig, BinningResult, MonotonicTrend, OptimalBinner, WoeConvention,
};
pub use bootstrap::{
    bootstrap_validation_metrics, BootstrapConfig, BootstrapMetricSummary, BootstrapStrategy,
    CiMethod, ConfidenceInterval, ScorecardBootstrapReport,
};
pub use error::{CreditscoreError, Result};
pub use io::{read_csv_dataset, write_csv_dataset, CsvOptions, Dataset, JsonValue};
pub use linalg::{
    pcg_solve_in_place, CholeskyFactor, LuFactor, Matrix, PcgConfig, PcgSolution, PcgWorkspace,
    WelfordAccumulator,
};
pub use logistic::{CovarianceType, LogisticConfig, LogisticFit, LogisticRegression};
pub use metrics::{
    auroc_gini, brier_score, csi_for_scorecard, hosmer_lemeshow, kolmogorov_smirnov,
    psi_from_counts, psi_from_scores, validate_predictions, AurocResult, BrierResult, CsiResult,
    HlGrouping, HlSampleMode, HosmerLemeshowBin, HosmerLemeshowResult, KsResult, PsiBand,
    PsiBinDetail, PsiResult, PsiZeroHandling, ScoreOrientation, ValidationSummary,
};
pub use rng::{SplitMix64, Xoshiro256PlusPlus, Xoshiro256StarStar};
pub use scorecard::{FeatureScoreBin, FeatureScorecard, PdoConfig, PointAllocation, Scorecard};
