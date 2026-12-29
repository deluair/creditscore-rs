//! Error types for `creditscore-core`.
//!
//! All fallible operations in `creditscore-core` return [`Result<T>`] using
//! [`CreditscoreError`]. Library code never invokes `unwrap()` or `expect()`.

use std::fmt;

/// Convenience result alias for `creditscore-core`.
pub type Result<T> = std::result::Result<T, CreditscoreError>;

/// Structured error enumeration for credit scorecard estimation, validation,
/// backtesting, linear algebra, and I/O operations.
#[derive(Debug)]
pub enum CreditscoreError {
    /// Input vectors or matrices are empty where non-empty data is required.
    EmptyInput {
        /// Contextual operation or parameter name.
        context: String,
    },
    /// Dimension mismatch between matrices, feature vectors, targets, or labels.
    DimensionMismatch {
        /// Human-readable description of expected vs. actual dimensions.
        detail: String,
    },
    /// An invalid configuration parameter or domain argument was supplied.
    InvalidParameter {
        /// Parameter name.
        name: String,
        /// Explanation of the violated constraint.
        detail: String,
    },
    /// A non-finite (`NaN` or `±inf`) value appeared where finite `f64` input is required.
    NonFiniteValue {
        /// Location or parameter name where the non-finite value occurred.
        context: String,
    },
    /// Binary target vector contains values outside `{0, 1}` or lacks both classes.
    DegenerateTarget {
        /// Description of the target defect (e.g., all zeros, all ones, invalid code).
        detail: String,
    },
    /// No feasible binning partition exists under the requested monotonicity and size constraints.
    InfeasibleBinning {
        /// Feature name or index context.
        feature: String,
        /// Explanation of why no feasible partition exists.
        reason: String,
    },
    /// Out-of-sample observation contained `NaN` when no missing bin was fitted and fallback is disabled.
    UnseenMissingValue {
        /// Feature name or index context.
        feature: String,
    },
    /// A bin or group is empty or has zero expected events/non-events, causing division by zero.
    DegenerateBin {
        /// Diagnostic context identifying the bin and metric.
        detail: String,
    },
    /// Matrix is singular, not positive definite, or numerically rank-deficient.
    SingularMatrix {
        /// Factorization or solver context.
        context: String,
    },
    /// Iterative optimizer or root finder failed to converge within the iteration budget.
    ConvergenceFailure {
        /// Algorithm name (e.g., `"Newton-CG"`, `"beta_ppf"`).
        algorithm: String,
        /// Iterations completed before aborting.
        iterations: usize,
        /// Final residual or gradient norm.
        residual: f64,
    },
    /// Too few non-degenerate bootstrap replicates succeeded to form a valid confidence interval.
    InsufficientBootstrapReplicates {
        /// Number of valid replicates observed.
        valid: usize,
        /// Minimum required valid replicates.
        required: usize,
    },
    /// CSV parsing or schema validation error.
    ParseError {
        /// 1-based line number, if applicable.
        line: usize,
        /// Parse error message.
        detail: String,
    },
    /// Underlying filesystem or stream I/O error.
    Io(std::io::Error),
    /// Placeholder error for Stage 1 architectural stubs prior to Stage 2 implementation.
    NotImplemented {
        /// Function or method identifier.
        item: &'static str,
    },
}

impl fmt::Display for CreditscoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput { context } => write!(f, "empty input in {context}"),
            Self::DimensionMismatch { detail } => write!(f, "dimension mismatch: {detail}"),
            Self::InvalidParameter { name, detail } => {
                write!(f, "invalid parameter `{name}`: {detail}")
            }
            Self::NonFiniteValue { context } => {
                write!(f, "non-finite floating-point value in {context}")
            }
            Self::DegenerateTarget { detail } => write!(f, "degenerate binary target: {detail}"),
            Self::InfeasibleBinning { feature, reason } => {
                write!(f, "infeasible binning for feature `{feature}`: {reason}")
            }
            Self::UnseenMissingValue { feature } => {
                write!(
                    f,
                    "unseen NaN value in feature `{feature}` without fitted missing bin"
                )
            }
            Self::DegenerateBin { detail } => write!(f, "degenerate bin: {detail}"),
            Self::SingularMatrix { context } => write!(f, "singular or non-PD matrix in {context}"),
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                residual,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::InsufficientBootstrapReplicates { valid, required } => write!(
                f,
                "insufficient valid bootstrap replicates: got {valid}, need at least {required}"
            ),
            Self::ParseError { line, detail } => {
                write!(f, "parse error at line {line}: {detail}")
            }
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::NotImplemented { item } => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for CreditscoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CreditscoreError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
