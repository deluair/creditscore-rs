//! Points-to-Double-the-Odds (PDO) credit scorecard construction, scoring, and PD inversion.
//!
//! Reference: `docs/MATH_SPEC.md` §3.5; Siddiqi (2017) Ch. 10; Thomas, Crook & Edelman (2017) Ch. 1.

use std::thread;

use crate::binning::{locate_cutpoint, BinStats, BinningConfig, BinningResult, OptimalBinner};
use crate::error::{CreditscoreError, Result};
use crate::linalg::Matrix;
use crate::logistic::{LogisticConfig, LogisticFit, LogisticRegression};
use crate::special::sigmoid;

/// Strategy for allocating the scorecard intercept and offset across points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointAllocation {
    /// Separate base points $B_0 = \mathrm{Offset} - \mathrm{Factor}\cdot\beta_0$ plus per-bin attribute points $-\mathrm{Factor}\cdot\beta_j\cdot\mathrm{WoE}_{j,k}$.
    BasePlusAttributes,
    /// Absorb $B_0 / p$ evenly into every characteristic's bin points (Siddiqi, 2017, Ch. 10).
    DistributedIntercept,
}

/// Points-to-Double-the-Odds (PDO) affine scaling configuration.
#[derive(Debug, Clone, Copy)]
pub struct PdoConfig {
    /// Anchor score $S_0$ achieved at `target_odds` (default `600.0`).
    pub target_score: f64,
    /// Anchor Good:Bad odds $O_0 = (1 - \mathrm{PD}_0)/\mathrm{PD}_0 > 0$ at `target_score` (default `50.0`).
    pub target_odds: f64,
    /// Points added whenever Good:Bad odds double (default `20.0`).
    pub pdo: f64,
    /// Allocation convention for intercept and offset (default [`PointAllocation::BasePlusAttributes`]).
    pub allocation: PointAllocation,
}

impl Default for PdoConfig {
    fn default() -> Self {
        Self {
            target_score: 600.0,
            target_odds: 50.0,
            pdo: 20.0,
            allocation: PointAllocation::BasePlusAttributes,
        }
    }
}

impl PdoConfig {
    /// Validate scaling parameters and return `Factor = PDO / ln(2)`.
    pub fn factor(&self) -> Result<f64> {
        if !self.pdo.is_finite() || self.pdo <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "pdo".to_string(),
                detail: "must be finite and > 0.0".to_string(),
            });
        }
        Ok(self.pdo / std::f64::consts::LN_2)
    }

    /// Validate scaling parameters and return `Offset = target_score - Factor * ln(target_odds)`.
    pub fn offset(&self) -> Result<f64> {
        if !self.target_score.is_finite() {
            return Err(CreditscoreError::InvalidParameter {
                name: "target_score".to_string(),
                detail: "must be finite".to_string(),
            });
        }
        if !self.target_odds.is_finite() || self.target_odds <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "target_odds".to_string(),
                detail: "must be finite and > 0.0".to_string(),
            });
        }
        let factor = self.factor()?;
        Ok(self.target_score - factor * self.target_odds.ln())
    }
}

/// Scored bin entry inside a [`FeatureScorecard`].
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureScoreBin {
    /// Underlying WoE/IV bin statistics.
    pub stats: BinStats,
    /// Exact double-precision scorecard points for this bin.
    pub exact_points: f64,
    /// Nearest-integer operational scorecard points for this bin.
    pub rounded_points: i64,
}

/// Scorecard point table for a single binned characteristic.
#[derive(Debug, Clone)]
pub struct FeatureScorecard {
    /// Feature name.
    pub feature_name: String,
    /// Logistic regression slope $\hat{\beta}_j$.
    pub beta: f64,
    /// Feature total Information Value.
    pub iv: f64,
    /// Sorted interior split cutpoints $c_1 < \dots < c_{K-1}$.
    pub cutpoints: Vec<f64>,
    /// Scored finite bins (length $K$).
    pub bins: Vec<FeatureScoreBin>,
    /// Scored missing (`NaN`) bin, if present during fitting.
    pub missing_bin: Option<FeatureScoreBin>,
    /// Whether unseen `NaN` values map to `WoE = 0.0` at scoring time.
    pub missing_fallback_zero: bool,
}

/// Complete calibrated PDO credit risk scorecard.
#[derive(Debug, Clone)]
pub struct Scorecard {
    /// Scaling configuration.
    pub pdo: PdoConfig,
    /// Scaling constant $\mathrm{Factor} = \mathrm{PDO} / \ln 2$.
    pub factor: f64,
    /// Scaling constant $\mathrm{Offset} = S_0 - \mathrm{Factor}\cdot\ln O_0$.
    pub offset: f64,
    /// Exact base points (`Offset - Factor * beta_0` under `BasePlusAttributes`, `0.0` under `DistributedIntercept`).
    pub base_points_exact: f64,
    /// Rounded base points (`round(base_points_exact)` under `BasePlusAttributes`, `0` under `DistributedIntercept`).
    pub base_points_rounded: i64,
    /// Fitted logistic regression intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Per-feature scorecard tables.
    pub features: Vec<FeatureScorecard>,
    /// Full underlying [`LogisticFit`] for inference and diagnostics.
    pub logistic_fit: LogisticFit,
}

impl Scorecard {
    /// Assemble a [`Scorecard`] from pre-fitted [`BinningResult`]s and a [`LogisticFit`].
    pub fn from_binning_and_logistic(
        binnings: Vec<BinningResult>,
        logistic_fit: LogisticFit,
        pdo: PdoConfig,
    ) -> Result<Self> {
        let p = binnings.len();
        if p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "Scorecard::from_binning_and_logistic".to_string(),
            });
        }
        if p != logistic_fit.coefficients.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "binnings len {p} != logistic_fit coefficients len {}",
                    logistic_fit.coefficients.len()
                ),
            });
        }

        let factor = pdo.factor()?;
        let offset = pdo.offset()?;
        let intercept = logistic_fit.intercept;
        let raw_base = offset - factor * intercept;

        let (base_points_exact, base_points_rounded, distributed_share) = match pdo.allocation {
            PointAllocation::BasePlusAttributes => (raw_base, raw_base.round() as i64, 0.0),
            PointAllocation::DistributedIntercept => (0.0, 0, raw_base / (p as f64)),
        };

        let mut features = Vec::with_capacity(p);
        for (j, bres) in binnings.into_iter().enumerate() {
            if bres.bins.is_empty() || bres.cutpoints.len() + 1 != bres.bins.len() {
                return Err(CreditscoreError::InvalidParameter {
                    name: "binnings".to_string(),
                    detail: format!(
                        "feature `{}` has inconsistent bins ({}) and cutpoints ({})",
                        bres.feature_name,
                        bres.bins.len(),
                        bres.cutpoints.len()
                    ),
                });
            }
            let beta = logistic_fit.coefficients[j];
            let bins = bres
                .bins
                .into_iter()
                .map(|stats| {
                    let exact = distributed_share - factor * beta * stats.woe;
                    let rounded = exact.round() as i64;
                    FeatureScoreBin {
                        stats,
                        exact_points: exact,
                        rounded_points: rounded,
                    }
                })
                .collect();

            let missing_bin = bres.missing_bin.map(|stats| {
                let exact = distributed_share - factor * beta * stats.woe;
                let rounded = exact.round() as i64;
                FeatureScoreBin {
                    stats,
                    exact_points: exact,
                    rounded_points: rounded,
                }
            });

            features.push(FeatureScorecard {
                feature_name: bres.feature_name,
                beta,
                iv: bres.total_iv,
                cutpoints: bres.cutpoints,
                bins,
                missing_bin,
                missing_fallback_zero: bres.missing_fallback_zero,
            });
        }

        Ok(Self {
            pdo,
            factor,
            offset,
            base_points_exact,
            base_points_rounded,
            intercept,
            features,
            logistic_fit,
        })
    }

    /// End-to-end scorecard training: optimal monotonic WoE binning $\to$ WoE transform $\to$
    /// L2 Newton-CG logistic regression $\to$ PDO scaling.
    pub fn fit_pipeline(
        feature_names: &[String],
        x: &Matrix,
        y: &[u8],
        binning_config: &BinningConfig,
        logistic_config: &LogisticConfig,
        pdo: PdoConfig,
    ) -> Result<Self> {
        let binner = OptimalBinner::new(binning_config.clone())?;
        let binnings = binner.fit_all(feature_names, x, y)?;
        let woe_x =
            OptimalBinner::transform_matrix_with_threads(&binnings, x, binning_config.n_threads)?;
        let logreg = LogisticRegression::new(logistic_config.clone())?;
        let fit = logreg.fit(&woe_x, y)?;
        Self::from_binning_and_logistic(binnings, fit, pdo)
    }

    /// Compute exact continuous PDO scores for each row of raw feature matrix `x`.
    pub fn score_exact(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.score_exact_with_threads(x, 0)
    }

    /// Compute exact continuous PDO scores for each row of raw feature matrix `x` using `n_threads`
    /// (`0` = available parallelism).
    pub fn score_exact_with_threads(&self, x: &Matrix, n_threads: usize) -> Result<Vec<f64>> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "Scorecard::score_exact".to_string(),
            });
        }
        if p != self.features.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature matrix ncols {p} != scorecard features len {}",
                    self.features.len()
                ),
            });
        }

        let fallback_share = match self.pdo.allocation {
            PointAllocation::BasePlusAttributes => 0.0,
            PointAllocation::DistributedIntercept => {
                (self.offset - self.factor * self.intercept) / (p as f64)
            }
        };

        // Flatten exact bin points into a single contiguous array across all features.
        for f in &self.features {
            if f.bins.is_empty() || f.cutpoints.len() + 1 != f.bins.len() {
                return Err(CreditscoreError::InvalidParameter {
                    name: "features".to_string(),
                    detail: format!(
                        "feature `{}` has inconsistent bins ({}) and cutpoints ({})",
                        f.feature_name,
                        f.bins.len(),
                        f.cutpoints.len()
                    ),
                });
            }
        }
        let total_bins: usize = self.features.iter().map(|f| f.bins.len()).sum();
        let mut flat_pts = Vec::with_capacity(total_bins);
        let mut offsets = Vec::with_capacity(p + 1);
        offsets.push(0usize);
        for f in &self.features {
            for b in &f.bins {
                flat_pts.push(b.exact_points);
            }
            offsets.push(flat_pts.len());
        }

        let data = x.as_slice();
        let mut scores = vec![0.0_f64; n];

        let score_chunk = |row_start: usize, out_slice: &mut [f64]| -> Result<()> {
            for (local_i, slot) in out_slice.iter_mut().enumerate() {
                let i = row_start + local_i;
                let row = &data[i * p..(i + 1) * p];
                let mut sum = self.base_points_exact;
                let mut comp = 0.0_f64;
                for (j, feat) in self.features.iter().enumerate() {
                    let v = row[j];
                    let pts = if v.is_nan() {
                        if let Some(ref mb) = feat.missing_bin {
                            mb.exact_points
                        } else if feat.missing_fallback_zero {
                            fallback_share
                        } else {
                            return Err(CreditscoreError::UnseenMissingValue {
                                feature: feat.feature_name.clone(),
                            });
                        }
                    } else if v.is_infinite() {
                        return Err(CreditscoreError::NonFiniteValue {
                            context: format!(
                                "Scorecard::score_exact feature `{}` row {i}",
                                feat.feature_name
                            ),
                        });
                    } else {
                        let bin_idx = locate_cutpoint(&feat.cutpoints, v);
                        flat_pts[offsets[j] + bin_idx]
                    };
                    let t = sum + pts;
                    if sum.abs() >= pts.abs() {
                        comp += (sum - t) + pts;
                    } else {
                        comp += (pts - t) + sum;
                    }
                    sum = t;
                }
                *slot = sum + comp;
            }
            Ok(())
        };

        let threads = if n_threads == 0 {
            thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .max(1);

        if threads <= 1 || n < 4096 {
            score_chunk(0, &mut scores)?;
        } else {
            let chunk = n.div_ceil(threads);
            let mut results = Vec::with_capacity(threads);
            thread::scope(|sc| {
                let mut handles = Vec::new();
                let mut row_start = 0usize;
                for out_chunk in scores.chunks_mut(chunk) {
                    let cur = row_start;
                    row_start += out_chunk.len();
                    handles.push(sc.spawn(move || score_chunk(cur, out_chunk)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(CreditscoreError::InvalidParameter {
                            name: "n_threads".to_string(),
                            detail: "worker thread panicked in score_exact".to_string(),
                        })),
                    }
                }
            });
            for r in results {
                r?;
            }
        }

        Ok(scores)
    }

    /// Compute rounded integer operational scorecard points for each row of raw feature matrix `x`.
    pub fn score_rounded(&self, x: &Matrix) -> Result<Vec<i64>> {
        self.score_rounded_with_threads(x, 0)
    }

    /// Compute rounded integer operational scorecard points using `n_threads` (`0` = available parallelism).
    pub fn score_rounded_with_threads(&self, x: &Matrix, n_threads: usize) -> Result<Vec<i64>> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "Scorecard::score_rounded".to_string(),
            });
        }
        if p != self.features.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature matrix ncols {p} != scorecard features len {}",
                    self.features.len()
                ),
            });
        }

        let fallback_share_rounded = match self.pdo.allocation {
            PointAllocation::BasePlusAttributes => 0i64,
            PointAllocation::DistributedIntercept => {
                ((self.offset - self.factor * self.intercept) / (p as f64)).round() as i64
            }
        };

        for f in &self.features {
            if f.bins.is_empty() || f.cutpoints.len() + 1 != f.bins.len() {
                return Err(CreditscoreError::InvalidParameter {
                    name: "features".to_string(),
                    detail: format!(
                        "feature `{}` has inconsistent bins ({}) and cutpoints ({})",
                        f.feature_name,
                        f.bins.len(),
                        f.cutpoints.len()
                    ),
                });
            }
        }
        let total_bins: usize = self.features.iter().map(|f| f.bins.len()).sum();
        let mut flat_pts = Vec::with_capacity(total_bins);
        let mut offsets = Vec::with_capacity(p + 1);
        offsets.push(0usize);
        for f in &self.features {
            for b in &f.bins {
                flat_pts.push(b.rounded_points);
            }
            offsets.push(flat_pts.len());
        }

        let data = x.as_slice();
        let mut scores = vec![0i64; n];

        let score_chunk = |row_start: usize, out_slice: &mut [i64]| -> Result<()> {
            for (local_i, slot) in out_slice.iter_mut().enumerate() {
                let i = row_start + local_i;
                let row = &data[i * p..(i + 1) * p];
                let mut total = self.base_points_rounded;
                for (j, feat) in self.features.iter().enumerate() {
                    let v = row[j];
                    let pts = if v.is_nan() {
                        if let Some(ref mb) = feat.missing_bin {
                            mb.rounded_points
                        } else if feat.missing_fallback_zero {
                            fallback_share_rounded
                        } else {
                            return Err(CreditscoreError::UnseenMissingValue {
                                feature: feat.feature_name.clone(),
                            });
                        }
                    } else if v.is_infinite() {
                        return Err(CreditscoreError::NonFiniteValue {
                            context: format!(
                                "Scorecard::score_rounded feature `{}` row {i}",
                                feat.feature_name
                            ),
                        });
                    } else {
                        let bin_idx = locate_cutpoint(&feat.cutpoints, v);
                        flat_pts[offsets[j] + bin_idx]
                    };
                    total += pts;
                }
                *slot = total;
            }
            Ok(())
        };

        let threads = if n_threads == 0 {
            thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .max(1);

        if threads <= 1 || n < 4096 {
            score_chunk(0, &mut scores)?;
        } else {
            let chunk = n.div_ceil(threads);
            let mut results = Vec::with_capacity(threads);
            thread::scope(|sc| {
                let mut handles = Vec::new();
                let mut row_start = 0usize;
                for out_chunk in scores.chunks_mut(chunk) {
                    let cur = row_start;
                    row_start += out_chunk.len();
                    handles.push(sc.spawn(move || score_chunk(cur, out_chunk)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(CreditscoreError::InvalidParameter {
                            name: "n_threads".to_string(),
                            detail: "worker thread panicked in score_rounded".to_string(),
                        })),
                    }
                }
            });
            for r in results {
                r?;
            }
        }

        Ok(scores)
    }

    /// Invert an exact scorecard point value $S$ back to calibrated default probability $\mathrm{PD}(S)$.
    pub fn pd_from_score(&self, score: f64) -> Result<f64> {
        if !score.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "Scorecard::pd_from_score".to_string(),
            });
        }
        let eta = (self.offset - score) / self.factor;
        Ok(sigmoid(eta))
    }

    /// Predict calibrated default probabilities directly from raw feature matrix `x`.
    pub fn predict_pd(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.predict_pd_with_threads(x, 0)
    }

    /// Compute exact PDO scores, rounded integer scores, and calibrated PDs in a single
    /// cache-hot pass over `x` (3x less memory traffic than calling the three methods separately).
    pub fn score_all_with_threads(
        &self,
        x: &Matrix,
        n_threads: usize,
    ) -> Result<(Vec<f64>, Vec<i64>, Vec<f64>)> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "Scorecard::score_all_with_threads".to_string(),
            });
        }
        if p != self.features.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature matrix ncols {p} != scorecard features len {}",
                    self.features.len()
                ),
            });
        }

        let (fallback_exact, fallback_rounded) = match self.pdo.allocation {
            PointAllocation::BasePlusAttributes => (0.0, 0i64),
            PointAllocation::DistributedIntercept => {
                let share = (self.offset - self.factor * self.intercept) / (p as f64);
                (share, share.round() as i64)
            }
        };

        for f in &self.features {
            if f.bins.is_empty() || f.cutpoints.len() + 1 != f.bins.len() {
                return Err(CreditscoreError::InvalidParameter {
                    name: "features".to_string(),
                    detail: format!(
                        "feature `{}` has inconsistent bins ({}) and cutpoints ({})",
                        f.feature_name,
                        f.bins.len(),
                        f.cutpoints.len()
                    ),
                });
            }
        }
        let total_bins: usize = self.features.iter().map(|f| f.bins.len()).sum();
        let mut flat_exact = Vec::with_capacity(total_bins);
        let mut flat_round = Vec::with_capacity(total_bins);
        let mut offsets = Vec::with_capacity(p + 1);
        offsets.push(0usize);
        for f in &self.features {
            for b in &f.bins {
                flat_exact.push(b.exact_points);
                flat_round.push(b.rounded_points);
            }
            offsets.push(flat_exact.len());
        }

        let data = x.as_slice();
        let mut scores_exact = vec![0.0_f64; n];
        let mut scores_rounded = vec![0i64; n];
        let mut pds = vec![0.0_f64; n];
        let inv_factor = 1.0 / self.factor;
        let offset = self.offset;
        let base_exact = self.base_points_exact;
        let base_round = self.base_points_rounded;

        let score_chunk = |row_start: usize,
                           ex_out: &mut [f64],
                           rd_out: &mut [i64],
                           pd_out: &mut [f64]|
         -> Result<()> {
            for local_i in 0..ex_out.len() {
                let i = row_start + local_i;
                let row = &data[i * p..(i + 1) * p];
                let mut sum = base_exact;
                let mut comp = 0.0_f64;
                let mut total_r = base_round;
                for (j, feat) in self.features.iter().enumerate() {
                    let v = row[j];
                    let (pts_e, pts_r) = if v.is_nan() {
                        if let Some(ref mb) = feat.missing_bin {
                            (mb.exact_points, mb.rounded_points)
                        } else if feat.missing_fallback_zero {
                            (fallback_exact, fallback_rounded)
                        } else {
                            return Err(CreditscoreError::UnseenMissingValue {
                                feature: feat.feature_name.clone(),
                            });
                        }
                    } else if v.is_infinite() {
                        return Err(CreditscoreError::NonFiniteValue {
                            context: format!(
                                "Scorecard::score_all feature `{}` row {i}",
                                feat.feature_name
                            ),
                        });
                    } else {
                        let slot = offsets[j] + locate_cutpoint(&feat.cutpoints, v);
                        (flat_exact[slot], flat_round[slot])
                    };
                    let t = sum + pts_e;
                    if sum.abs() >= pts_e.abs() {
                        comp += (sum - t) + pts_e;
                    } else {
                        comp += (pts_e - t) + sum;
                    }
                    sum = t;
                    total_r += pts_r;
                }
                let s = sum + comp;
                ex_out[local_i] = s;
                rd_out[local_i] = total_r;
                pd_out[local_i] = sigmoid((offset - s) * inv_factor);
            }
            Ok(())
        };

        let threads = if n_threads == 0 {
            thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .max(1);

        if threads <= 1 || n < 4096 {
            score_chunk(0, &mut scores_exact, &mut scores_rounded, &mut pds)?;
        } else {
            let chunk = n.div_ceil(threads);
            let mut results = Vec::with_capacity(threads);
            thread::scope(|sc| {
                let mut handles = Vec::new();
                let mut row_start = 0usize;
                for ((ex_c, rd_c), pd_c) in scores_exact
                    .chunks_mut(chunk)
                    .zip(scores_rounded.chunks_mut(chunk))
                    .zip(pds.chunks_mut(chunk))
                {
                    let cur = row_start;
                    row_start += ex_c.len();
                    handles.push(sc.spawn(move || score_chunk(cur, ex_c, rd_c, pd_c)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => results.push(Err(CreditscoreError::InvalidParameter {
                            name: "n_threads".to_string(),
                            detail: "worker thread panicked in score_all_with_threads".to_string(),
                        })),
                    }
                }
            });
            for r in results {
                r?;
            }
        }

        Ok((scores_exact, scores_rounded, pds))
    }

    /// Predict calibrated default probabilities directly from raw feature matrix `x` using `n_threads`.
    pub fn predict_pd_with_threads(&self, x: &Matrix, n_threads: usize) -> Result<Vec<f64>> {
        let mut scores = self.score_exact_with_threads(x, n_threads)?;
        let inv_factor = 1.0 / self.factor;
        let offset = self.offset;
        let threads = if n_threads == 0 {
            thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
        } else {
            n_threads
        }
        .max(1);

        if threads <= 1 || scores.len() < 8192 {
            for s in &mut scores {
                *s = sigmoid((offset - *s) * inv_factor);
            }
        } else {
            let chunk = scores.len().div_ceil(threads);
            thread::scope(|sc| {
                for slice in scores.chunks_mut(chunk) {
                    sc.spawn(move || {
                        for s in slice {
                            *s = sigmoid((offset - *s) * inv_factor);
                        }
                    });
                }
            });
        }
        Ok(scores)
    }
}
