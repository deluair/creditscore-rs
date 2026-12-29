//! Exact $O(N \log N)$ discrimination, calibration, and stability metrics:
//! AUROC, Gini/AR, DeLong variance, Kolmogorov-Smirnov (KS), Hosmer-Lemeshow $\chi^2$,
//! Brier score / Spiegelhalter $z$, and Population / Characteristic Stability Index (PSI / CSI).
//!
//! Reference: `docs/MATH_SPEC.md` §4; BCBS WP14 (2005); Siddiqi (2017) Ch. 13;
//! DeLong, DeLong & Clarke-Pearson (1988); Hosmer, Lemeshow & Sturdivant (2013); Yurdakul (2018).

use crate::binning::locate_cutpoint;
use crate::bootstrap::quantile_type7_sorted;
use crate::error::{CreditscoreError, Result};
use crate::linalg::{
    f64_to_ord_u64, kahan_sum, neumaier_add, ord_u64_to_f64, stable_radix_sort_u64_u8, Matrix,
};
use crate::scorecard::{PointAllocation, Scorecard};
use crate::special::{chi2_ppf, chi2_sf, ks_survival, norm_ppf, norm_sf};

/// Direction of a score vector relative to default risk ($y = 1$).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoreOrientation {
    /// Higher score indicates higher probability of default (e.g., $\hat{p}_i$ or log-odds $\hat{\eta}_i$).
    HigherMeansRiskier,
    /// Higher score indicates lower probability of default (e.g., PDO credit scorecard points).
    HigherMeansSafer,
}

/// Exact $O(N \log N)$ AUROC, Gini (Accuracy Ratio), and DeLong analytic standard error.
#[derive(Debug, Clone, PartialEq)]
pub struct AurocResult {
    /// Area under the ROC curve $\widehat{\mathrm{AUROC}} \in [0, 1]$.
    pub auroc: f64,
    /// Gini coefficient / Accuracy Ratio $2\,\widehat{\mathrm{AUROC}} - 1 \in [-1, 1]$.
    pub gini: f64,
    /// Exact $O(N \log N)$ DeLong standard error of $\widehat{\mathrm{AUROC}}$ (`None` if $N_0 < 2$ or $N_1 < 2$).
    pub delong_se_auroc: Option<f64>,
    /// Exact DeLong standard error of $\widehat{\mathrm{Gini}}$ ($2\,\mathrm{SE}(\mathrm{AUROC})$).
    pub delong_se_gini: Option<f64>,
    /// Lower bound of asymptotic DeLong Wald confidence interval for AUROC.
    pub ci_lower: Option<f64>,
    /// Upper bound of asymptotic DeLong Wald confidence interval for AUROC.
    pub ci_upper: Option<f64>,
    /// Confidence level used for the asymptotic DeLong CI (e.g., `0.95`).
    pub confidence_level: f64,
    /// Number of goods ($y = 0$).
    pub n_goods: usize,
    /// Number of bads ($y = 1$).
    pub n_bads: usize,
    /// Exact integer $2U$ Mann-Whitney concordance numerator.
    pub concordant_twice: u128,
}

/// Exact $O(N \log N)$ two-sample Kolmogorov-Smirnov (KS) separation statistic.
#[derive(Debug, Clone, PartialEq)]
pub struct KsResult {
    /// Maximum vertical CDF separation $\mathrm{KS} = \sup_t |F_0(t) - F_1(t)| \in [0, 1]$.
    pub ks: f64,
    /// Score threshold $t^*$ (on the original score scale) attaining the maximum.
    pub threshold: f64,
    /// Signed CDF difference $F_0(t^*) - F_1(t^*)$ evaluated under `HigherMeansRiskier` ordering.
    pub signed_diff: f64,
    /// Empirical CDF of goods at $t^*$.
    pub cdf_good_at_max: f64,
    /// Empirical CDF of bads at $t^*$.
    pub cdf_bad_at_max: f64,
    /// Asymptotic Kolmogorov $p$-value $Q_{\mathrm{KS}}(\mathrm{KS}\sqrt{n_{\text{eff}}})$.
    pub p_value_asymptotic: f64,
    /// Stephens (1970) finite-sample adjusted Kolmogorov $p$-value.
    pub p_value_stephens: f64,
    /// Number of goods ($y = 0$).
    pub n_goods: usize,
    /// Number of bads ($y = 1$).
    pub n_bads: usize,
}

/// Grouping strategy for the Hosmer-Lemeshow goodness-of-fit test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlGrouping {
    /// Equal-count index deciles/quantiles ($\hat{C}$ statistic, Hosmer & Lemeshow, 1980).
    EqualCount,
    /// Tie-aware quantile grouping keeping equal predicted probabilities in the same bin.
    TieAwareQuantile,
    /// Fixed probability intervals $(g-1)/G \dots g/G$ ($\hat{H}$ statistic).
    FixedIntervals,
}

/// Sample provenance determining exact Hosmer-Lemeshow degrees of freedom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HlSampleMode {
    /// Development / training sample: $\mathrm{df} = G_{\text{eff}} - 2$.
    InSample,
    /// External / out-of-sample validation sample: $\mathrm{df} = G_{\text{eff}}$.
    OutOfSample,
}

/// Per-group detail row in a [`HosmerLemeshowResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct HosmerLemeshowBin {
    /// 0-based group index.
    pub group_index: usize,
    /// Group observation count $n_g$.
    pub count: usize,
    /// Minimum predicted probability in group $g$.
    pub min_prob: f64,
    /// Maximum predicted probability in group $g$.
    pub max_prob: f64,
    /// Mean predicted probability $\bar{p}_g = E_{g,1} / n_g$.
    pub mean_prob: f64,
    /// Observed bads $O_{g,1}$.
    pub observed_bads: usize,
    /// Expected bads $E_{g,1} = \sum_{i \in g} \hat{p}_i$.
    pub expected_bads: f64,
    /// Observed goods $O_{g,0} = n_g - O_{g,1}$.
    pub observed_goods: usize,
    /// Expected goods $E_{g,0} = n_g - E_{g,1}$.
    pub expected_goods: f64,
    /// Group contribution to $H_{\mathrm{HL}}$.
    pub chi2_contribution: f64,
}

/// Hosmer-Lemeshow $\chi^2$ calibration test output.
#[derive(Debug, Clone, PartialEq)]
pub struct HosmerLemeshowResult {
    /// Test statistic $H_{\mathrm{HL}} \ge 0$.
    pub statistic: f64,
    /// Degrees of freedom ($G_{\text{eff}} - 2$ in-sample, $G_{\text{eff}}$ out-of-sample).
    pub df: usize,
    /// Upper-tail $\chi^2_{\mathrm{df}}$ $p$-value.
    pub p_value: f64,
    /// Effective number of non-empty groups $G_{\text{eff}}$.
    pub n_groups_effective: usize,
    /// Grouping method applied.
    pub grouping: HlGrouping,
    /// In-sample vs. out-of-sample DOF convention.
    pub sample_mode: HlSampleMode,
    /// Per-group calibration breakdown.
    pub bins: Vec<HosmerLemeshowBin>,
}

/// Brier score and Spiegelhalter (1986) calibration $z$-test output.
#[derive(Debug, Clone, PartialEq)]
pub struct BrierResult {
    /// Mean squared probability error $\frac{1}{N}\sum (\hat{p}_i - y_i)^2$.
    pub brier_score: f64,
    /// Expected Brier score under perfect calibration $\frac{1}{N}\sum \hat{p}_i(1 - \hat{p}_i)$.
    pub expected_brier_under_h0: f64,
    /// Spiegelhalter standardized calibration statistic $Z_{\text{Spiegel}}$.
    pub spiegelhalter_z: f64,
    /// Two-sided Spiegelhalter calibration $p$-value.
    pub spiegelhalter_p_value: f64,
    /// Sample size $N$.
    pub n_obs: usize,
}

/// Zero-count handling protocol for Population Stability Index (PSI) and CSI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PsiZeroHandling {
    /// Strict mode: fail with [`CreditscoreError::DegenerateBin`] if any bin has zero expected or actual count.
    Error,
    /// Replace proportions below `eps` with `eps` (optionally renormalizing bin shares to sum to `1.0`).
    ClipFloor {
        /// Floor proportion $\varepsilon \in (0, 10^{-2}]$.
        eps: f64,
        /// Whether to renormalize shares to sum to `1.0` after clipping.
        renormalize: bool,
    },
    /// Dirichlet/Laplace additive count smoothing $(n_k + \alpha) / (N + K\alpha)$.
    LaplaceSmooth {
        /// Additive count $\alpha > 0$.
        alpha: f64,
    },
}

/// Industry PSI stability band (Siddiqi, 2017, Ch. 13).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsiBand {
    /// $\mathrm{PSI} < 0.10$: no significant population shift.
    Stable,
    /// $0.10 \le \mathrm{PSI} < 0.25$: moderate population shift requiring investigation.
    ModerateShift,
    /// $\mathrm{PSI} \ge 0.25$: significant shift; scorecard recalibration or redevelopment warranted.
    SignificantShift,
}

/// Per-bin breakdown of a [`PsiResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct PsiBinDetail {
    /// 0-based bin index.
    pub bin_index: usize,
    /// Lower bin edge (if numeric continuous binning was used).
    pub lower_bound: Option<f64>,
    /// Upper bin edge (if numeric continuous binning was used).
    pub upper_bound: Option<f64>,
    /// Expected (baseline) count $n_k^{(E)}$.
    pub expected_count: usize,
    /// Actual (monitoring) count $n_k^{(A)}$.
    pub actual_count: usize,
    /// Expected bin proportion $E_k$.
    pub expected_share: f64,
    /// Actual bin proportion $A_k$.
    pub actual_share: f64,
    /// Bin PSI contribution $(A_k - E_k) \ln(A_k / E_k) \ge 0$.
    pub psi_contribution: f64,
}

/// Population Stability Index (PSI) and asymptotic $\chi^2_{K-1}$ test result (Yurdakul, 2018).
#[derive(Debug, Clone, PartialEq)]
pub struct PsiResult {
    /// Total Population Stability Index $\mathrm{PSI} \ge 0$.
    pub psi: f64,
    /// Industry threshold band ([`PsiBand`]).
    pub band: PsiBand,
    /// Asymptotic test statistic $T_{\mathrm{PSI}} = \frac{N_E N_A}{N_E + N_A} \mathrm{PSI}$.
    pub chi2_stat: f64,
    /// Degrees of freedom $K - 1$.
    pub df: usize,
    /// Asymptotic $\chi^2_{K-1}$ upper-tail $p$-value.
    pub p_value: f64,
    /// 95% asymptotic critical PSI threshold $\left(\frac{1}{N_E} + \frac{1}{N_A}\right)\chi^2_{K-1,\,0.95}$.
    pub critical_value_95: f64,
    /// Total expected (baseline) sample size $N_E$.
    pub n_expected: usize,
    /// Total actual (monitoring) sample size $N_A$.
    pub n_actual: usize,
    /// Per-bin PSI contributions.
    pub bins: Vec<PsiBinDetail>,
}

/// Characteristic Stability Index (CSI) and expected score shift for a single scorecard feature.
#[derive(Debug, Clone, PartialEq)]
pub struct CsiResult {
    /// Feature name.
    pub feature_name: String,
    /// Feature-level PSI computation across scorecard bins.
    pub psi: PsiResult,
    /// Scorecard-weighted mean score drift $\sum_k (A_{j,k} - E_{j,k}) a_{j,k}$.
    pub expected_score_shift: f64,
}

/// Bundled discrimination and calibration validation summary.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidationSummary {
    /// Exact AUROC, Gini, and DeLong SE.
    pub auroc: AurocResult,
    /// Exact Kolmogorov-Smirnov separation.
    pub ks: KsResult,
    /// Hosmer-Lemeshow $\chi^2$ calibration test.
    pub hosmer_lemeshow: HosmerLemeshowResult,
    /// Brier score and Spiegelhalter test.
    pub brier: BrierResult,
}

/// Sorted tie-block representation shared across AUROC, DeLong, and KS.
#[derive(Debug, Clone, Copy)]
struct TieBlock {
    score_eff: f64,
    m0: usize,
    m1: usize,
}

/// Validate score/target vectors, stable radix-sort ascending under `HigherMeansRiskier`,
/// and build tie blocks.
fn build_tie_blocks(
    scores: &[f64],
    y: &[u8],
    orientation: ScoreOrientation,
    context: &str,
) -> Result<(Vec<TieBlock>, usize, usize)> {
    let (keys, ys, n_goods, n_bads) = sort_scores_with_targets(scores, y, orientation, context)?;
    let blocks = tie_blocks_from_sorted(&keys, &ys);
    Ok((blocks, n_goods, n_bads))
}

fn sort_scores_with_targets(
    scores: &[f64],
    y: &[u8],
    orientation: ScoreOrientation,
    context: &str,
) -> Result<(Vec<u64>, Vec<u8>, usize, usize)> {
    if scores.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: context.to_string(),
        });
    }
    if scores.len() != y.len() {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "{context}: scores len {} != y len {}",
                scores.len(),
                y.len()
            ),
        });
    }

    let sign = match orientation {
        ScoreOrientation::HigherMeansRiskier => 1.0,
        ScoreOrientation::HigherMeansSafer => -1.0,
    };

    let n = scores.len();
    let mut keys = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut n_goods = 0usize;
    let mut n_bads = 0usize;
    for (i, (&s, &yi)) in scores.iter().zip(y.iter()).enumerate() {
        if !s.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("{context} score[{i}]"),
            });
        }
        if yi > 1 {
            return Err(CreditscoreError::DegenerateTarget {
                detail: format!("{context}: target[{i}] = {yi} outside {{0, 1}}"),
            });
        }
        if yi == 0 {
            n_goods += 1;
        } else {
            n_bads += 1;
        }
        keys.push(f64_to_ord_u64(sign * s));
        ys.push(yi);
    }

    if n_goods == 0 || n_bads == 0 {
        return Err(CreditscoreError::DegenerateTarget {
            detail: format!(
                "{context} requires both goods and bads (goods={n_goods}, bads={n_bads})"
            ),
        });
    }

    stable_radix_sort_u64_u8(&mut keys, &mut ys);
    Ok((keys, ys, n_goods, n_bads))
}

fn tie_blocks_from_sorted(keys: &[u64], ys: &[u8]) -> Vec<TieBlock> {
    let mut blocks: Vec<TieBlock> = Vec::new();
    let mut idx = 0usize;
    let n = keys.len();
    while idx < n {
        let k = keys[idx];
        let mut m0 = 0usize;
        let mut m1 = 0usize;
        while idx < n && keys[idx] == k {
            if ys[idx] == 0 {
                m0 += 1;
            } else {
                m1 += 1;
            }
            idx += 1;
        }
        blocks.push(TieBlock {
            score_eff: ord_u64_to_f64(k),
            m0,
            m1,
        });
    }
    blocks
}

fn auroc_from_blocks(
    blocks: &[TieBlock],
    n_goods: usize,
    n_bads: usize,
    confidence_level: f64,
) -> Result<AurocResult> {
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "confidence_level".to_string(),
            detail: format!("must be finite and in (0, 1), got {confidence_level}"),
        });
    }

    let mut c0: u128 = 0;
    let mut concordant_twice: u128 = 0;
    for blk in blocks {
        let m0 = blk.m0 as u128;
        let m1 = blk.m1 as u128;
        if m1 > 0 {
            concordant_twice += m1 * (2 * c0 + m0);
        }
        c0 += m0;
    }

    let denom: u128 = (n_bads as u128) * (n_goods as u128);
    let auroc = (concordant_twice as f64) / ((2u128 * denom) as f64);
    let gini_num: i128 = (concordant_twice as i128) - (denom as i128);
    let gini = (gini_num as f64) / (denom as f64);

    let (delong_se_auroc, delong_se_gini, ci_lower, ci_upper) = if n_goods >= 2 && n_bads >= 2 {
        let ng_f = n_goods as f64;
        let nb_f = n_bads as f64;
        let mut cum0 = 0usize;
        let mut cum1 = 0usize;
        let mut s10_s = 0.0_f64;
        let mut s10_c = 0.0_f64;
        let mut s01_s = 0.0_f64;
        let mut s01_c = 0.0_f64;

        for blk in blocks {
            let cum1_after = cum1 + blk.m1;
            if blk.m1 > 0 {
                let v10 = ((cum0 as f64) + 0.5 * (blk.m0 as f64)) / ng_f;
                let diff = v10 - auroc;
                neumaier_add(&mut s10_s, &mut s10_c, (blk.m1 as f64) * diff * diff);
            }
            if blk.m0 > 0 {
                let v01 = (((n_bads - cum1_after) as f64) + 0.5 * (blk.m1 as f64)) / nb_f;
                let diff = v01 - auroc;
                neumaier_add(&mut s01_s, &mut s01_c, (blk.m0 as f64) * diff * diff);
            }
            cum0 += blk.m0;
            cum1 = cum1_after;
        }

        let s10_sq = (s10_s + s10_c) / ((n_bads - 1) as f64);
        let s01_sq = (s01_s + s01_c) / ((n_goods - 1) as f64);
        let var_delong = (s10_sq / nb_f) + (s01_sq / ng_f);
        let se_auc = var_delong.max(0.0).sqrt();
        let se_gini = 2.0 * se_auc;
        // Avoid cancellation in 0.5 + 0.5 * cl for confidence levels near 1.0.
        let z = -norm_ppf(0.5 * (1.0 - confidence_level))?;
        let lo = (auroc - z * se_auc).clamp(0.0, 1.0);
        let hi = (auroc + z * se_auc).clamp(0.0, 1.0);
        (Some(se_auc), Some(se_gini), Some(lo), Some(hi))
    } else {
        (None, None, None, None)
    };

    Ok(AurocResult {
        auroc,
        gini,
        delong_se_auroc,
        delong_se_gini,
        ci_lower,
        ci_upper,
        confidence_level,
        n_goods,
        n_bads,
        concordant_twice,
    })
}

fn ks_from_blocks(
    blocks: &[TieBlock],
    n_goods: usize,
    n_bads: usize,
    orientation: ScoreOrientation,
) -> Result<KsResult> {
    let ng_f = n_goods as f64;
    let nb_f = n_bads as f64;
    let mut cum0 = 0usize;
    let mut cum1 = 0usize;

    let mut best_ks = -1.0_f64;
    let mut best_signed = 0.0_f64;
    let mut best_f0 = 0.0_f64;
    let mut best_f1 = 0.0_f64;
    let mut best_score_eff = 0.0_f64;

    for blk in blocks {
        cum0 += blk.m0;
        cum1 += blk.m1;
        let f0 = (cum0 as f64) / ng_f;
        let f1 = (cum1 as f64) / nb_f;
        let diff = f0 - f1;
        let abs_diff = diff.abs();
        if abs_diff > best_ks {
            best_ks = abs_diff;
            best_signed = diff;
            best_f0 = f0;
            best_f1 = f1;
            best_score_eff = blk.score_eff;
        }
    }

    let threshold = match orientation {
        ScoreOrientation::HigherMeansRiskier => best_score_eff,
        ScoreOrientation::HigherMeansSafer => -best_score_eff,
    };

    let n_eff = (ng_f * nb_f) / (ng_f + nb_f);
    let sqrt_neff = n_eff.sqrt();
    let lambda_asymp = best_ks * sqrt_neff;
    let lambda_stephens = best_ks * (sqrt_neff + 0.12 + 0.11 / sqrt_neff);
    let p_value_asymptotic = ks_survival(lambda_asymp)?;
    let p_value_stephens = ks_survival(lambda_stephens)?;

    Ok(KsResult {
        ks: best_ks,
        threshold,
        signed_diff: best_signed,
        cdf_good_at_max: best_f0,
        cdf_bad_at_max: best_f1,
        p_value_asymptotic,
        p_value_stephens,
        n_goods,
        n_bads,
    })
}

/// Compute exact $O(N \log N)$ AUROC, Gini/AR, and DeLong standard error / CI.
pub fn auroc_gini(
    scores: &[f64],
    y: &[u8],
    orientation: ScoreOrientation,
    confidence_level: f64,
) -> Result<AurocResult> {
    let (blocks, n_goods, n_bads) =
        build_tie_blocks(scores, y, orientation, "metrics::auroc_gini")?;
    auroc_from_blocks(&blocks, n_goods, n_bads, confidence_level)
}

/// Compute exact $O(N \log N)$ Kolmogorov-Smirnov (KS) separation at tie-block boundaries.
pub fn kolmogorov_smirnov(
    scores: &[f64],
    y: &[u8],
    orientation: ScoreOrientation,
) -> Result<KsResult> {
    let (blocks, n_goods, n_bads) =
        build_tie_blocks(scores, y, orientation, "metrics::kolmogorov_smirnov")?;
    ks_from_blocks(&blocks, n_goods, n_bads, orientation)
}

/// Finalize a [`HosmerLemeshowResult`] from per-group bin stats.
fn finalize_hl(
    bins: Vec<HosmerLemeshowBin>,
    chi2_terms: &[f64],
    grouping: HlGrouping,
    sample_mode: HlSampleMode,
) -> Result<HosmerLemeshowResult> {
    let g_eff = bins.len();
    let df = match sample_mode {
        HlSampleMode::InSample => {
            if g_eff < 3 {
                return Err(CreditscoreError::DegenerateBin {
                    detail: format!(
                        "Hosmer-Lemeshow InSample mode requires at least 3 effective groups, got {g_eff}"
                    ),
                });
            }
            g_eff - 2
        }
        HlSampleMode::OutOfSample => {
            if g_eff < 1 {
                return Err(CreditscoreError::DegenerateBin {
                    detail: "Hosmer-Lemeshow requires at least 1 effective group".to_string(),
                });
            }
            g_eff
        }
    };

    let statistic = kahan_sum(chi2_terms);
    let p_value = chi2_sf(statistic, df as f64)?;

    Ok(HosmerLemeshowResult {
        statistic,
        df,
        p_value,
        n_groups_effective: g_eff,
        grouping,
        sample_mode,
        bins,
    })
}

/// Grouping modes requiring sorted predicted probabilities (makes `FixedIntervals`
/// unrepresentable in [`hosmer_lemeshow_from_sorted_u64`] without `unreachable!()`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SortedHlGrouping {
    EqualCount,
    TieAwareQuantile,
}

impl SortedHlGrouping {
    const fn to_hl_grouping(self) -> HlGrouping {
        match self {
            Self::EqualCount => HlGrouping::EqualCount,
            Self::TieAwareQuantile => HlGrouping::TieAwareQuantile,
        }
    }
}

/// Compute Hosmer-Lemeshow directly from pre-sorted `(keys, ys)` for `EqualCount` or `TieAwareQuantile`
/// (zero `Vec<Vec>` group copies, zero per-group temporary vectors).
fn hosmer_lemeshow_from_sorted_u64(
    keys: &[u64],
    ys: &[u8],
    n_groups: usize,
    grouping: SortedHlGrouping,
    sample_mode: HlSampleMode,
) -> Result<HosmerLemeshowResult> {
    let n = keys.len();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_groups);

    match grouping {
        SortedHlGrouping::EqualCount => {
            for g in 0..n_groups {
                let start = (g * n) / n_groups;
                let end = ((g + 1) * n) / n_groups;
                if end > start {
                    ranges.push((start, end));
                }
            }
        }
        SortedHlGrouping::TieAwareQuantile => {
            let mut g_idx = 1usize;
            let mut cur_start = 0usize;
            let mut idx = 0usize;
            while idx < n {
                let k_val = keys[idx];
                let mut r_end = idx + 1;
                while r_end < n && keys[r_end] == k_val {
                    r_end += 1;
                }
                let is_last = r_end == n;
                if is_last {
                    ranges.push((cur_start, r_end));
                } else if g_idx < n_groups {
                    let target = (g_idx * n).div_ceil(n_groups);
                    if r_end >= target {
                        ranges.push((cur_start, r_end));
                        cur_start = r_end;
                        while g_idx < n_groups && r_end >= (g_idx * n).div_ceil(n_groups) {
                            g_idx += 1;
                        }
                    }
                }
                idx = r_end;
            }
        }
    }

    let mut bins = Vec::with_capacity(ranges.len());
    let mut chi2_terms = Vec::with_capacity(ranges.len());

    for (g_idx, &(start, end)) in ranges.iter().enumerate() {
        let count = end - start;
        let min_p = ord_u64_to_f64(keys[start]);
        let max_p = ord_u64_to_f64(keys[end - 1]);
        let mut obs_bads = 0usize;
        let mut exp_bads_s = 0.0_f64;
        let mut exp_bads_c = 0.0_f64;
        let mut exp_goods_s = 0.0_f64;
        let mut exp_goods_c = 0.0_f64;

        for (&k, &yi) in keys[start..end].iter().zip(ys[start..end].iter()) {
            let p = ord_u64_to_f64(k);
            obs_bads += usize::from(yi == 1);
            neumaier_add(&mut exp_bads_s, &mut exp_bads_c, p);
            neumaier_add(&mut exp_goods_s, &mut exp_goods_c, 1.0 - p);
        }

        let obs_goods = count - obs_bads;
        let exp_bads = exp_bads_s + exp_bads_c;
        let exp_goods = exp_goods_s + exp_goods_c;
        if exp_bads <= 0.0 || exp_goods <= 0.0 {
            return Err(CreditscoreError::DegenerateBin {
                detail: format!(
                    "Hosmer-Lemeshow group {g_idx} has zero expected bads ({exp_bads}) or goods ({exp_goods})"
                ),
            });
        }
        let mean_prob = exp_bads / (count as f64);
        let diff_bads = (obs_bads as f64) - exp_bads;
        let diff_goods = (obs_goods as f64) - exp_goods;
        let contrib = (diff_bads * diff_bads) / exp_bads + (diff_goods * diff_goods) / exp_goods;
        chi2_terms.push(contrib);

        bins.push(HosmerLemeshowBin {
            group_index: g_idx,
            count,
            min_prob: min_p,
            max_prob: max_p,
            mean_prob,
            observed_bads: obs_bads,
            expected_bads: exp_bads,
            observed_goods: obs_goods,
            expected_goods: exp_goods,
            chi2_contribution: contrib,
        });
    }

    finalize_hl(bins, &chi2_terms, grouping.to_hl_grouping(), sample_mode)
}

/// Compute the Hosmer-Lemeshow $\chi^2$ goodness-of-fit statistic and exact $\chi^2$ $p$-value.
pub fn hosmer_lemeshow(
    probs: &[f64],
    y: &[u8],
    n_groups: usize,
    grouping: HlGrouping,
    sample_mode: HlSampleMode,
) -> Result<HosmerLemeshowResult> {
    if probs.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "metrics::hosmer_lemeshow".to_string(),
        });
    }
    if probs.len() != y.len() {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "metrics::hosmer_lemeshow: probs len {} != y len {}",
                probs.len(),
                y.len()
            ),
        });
    }
    if n_groups == 0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "n_groups".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }

    let n = probs.len();
    if grouping == HlGrouping::FixedIntervals {
        // Single O(N) pass with flat per-group accumulators (no sorting, no Vec<Vec>).
        let mut counts = vec![0usize; n_groups];
        let mut min_ps = vec![f64::INFINITY; n_groups];
        let mut max_ps = vec![f64::NEG_INFINITY; n_groups];
        let mut obs_bads = vec![0usize; n_groups];
        let mut exp_bads_s = vec![0.0_f64; n_groups];
        let mut exp_bads_c = vec![0.0_f64; n_groups];
        let mut exp_goods_s = vec![0.0_f64; n_groups];
        let mut exp_goods_c = vec![0.0_f64; n_groups];
        let gf = n_groups as f64;

        for (i, (&p, &yi)) in probs.iter().zip(y.iter()).enumerate() {
            if !p.is_finite() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!("metrics::hosmer_lemeshow probs[{i}]"),
                });
            }
            if !(0.0..=1.0).contains(&p) {
                return Err(CreditscoreError::InvalidParameter {
                    name: "probs".to_string(),
                    detail: format!("probs[{i}] = {p} outside [0, 1]"),
                });
            }
            if yi > 1 {
                return Err(CreditscoreError::DegenerateTarget {
                    detail: format!("metrics::hosmer_lemeshow target[{i}] = {yi} outside {{0, 1}}"),
                });
            }
            let b = if p == 0.0 {
                0
            } else {
                let mut idx = ((p * gf).ceil() as usize)
                    .saturating_sub(1)
                    .min(n_groups - 1);
                // Guard against 1-ULP upward rounding in p * gf at exact k / G boundaries.
                if idx > 0 && p <= (idx as f64) / gf {
                    idx -= 1;
                }
                idx
            };
            counts[b] += 1;
            if p < min_ps[b] {
                min_ps[b] = p;
            }
            if p > max_ps[b] {
                max_ps[b] = p;
            }
            obs_bads[b] += usize::from(yi == 1);
            neumaier_add(&mut exp_bads_s[b], &mut exp_bads_c[b], p);
            neumaier_add(&mut exp_goods_s[b], &mut exp_goods_c[b], 1.0 - p);
        }

        let mut bins = Vec::with_capacity(n_groups);
        let mut chi2_terms = Vec::with_capacity(n_groups);
        for b in 0..n_groups {
            if counts[b] == 0 {
                continue;
            }
            let g_idx = bins.len();
            let count = counts[b];
            let ob = obs_bads[b];
            let og = count - ob;
            let eb = exp_bads_s[b] + exp_bads_c[b];
            let eg = exp_goods_s[b] + exp_goods_c[b];
            if eb <= 0.0 || eg <= 0.0 {
                return Err(CreditscoreError::DegenerateBin {
                    detail: format!(
                        "Hosmer-Lemeshow group {g_idx} has zero expected bads ({eb}) or goods ({eg})"
                    ),
                });
            }
            let diff_b = (ob as f64) - eb;
            let diff_g = (og as f64) - eg;
            let contrib = (diff_b * diff_b) / eb + (diff_g * diff_g) / eg;
            chi2_terms.push(contrib);
            bins.push(HosmerLemeshowBin {
                group_index: g_idx,
                count,
                min_prob: min_ps[b],
                max_prob: max_ps[b],
                mean_prob: eb / (count as f64),
                observed_bads: ob,
                expected_bads: eb,
                observed_goods: og,
                expected_goods: eg,
                chi2_contribution: contrib,
            });
        }
        return finalize_hl(bins, &chi2_terms, grouping, sample_mode);
    }

    let sorted_grouping = match grouping {
        HlGrouping::EqualCount => SortedHlGrouping::EqualCount,
        HlGrouping::TieAwareQuantile => SortedHlGrouping::TieAwareQuantile,
        HlGrouping::FixedIntervals => {
            return Err(CreditscoreError::InvalidParameter {
                name: "grouping".to_string(),
                detail: "FixedIntervals already handled".to_string(),
            });
        }
    };
    let mut keys = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for (i, (&p, &yi)) in probs.iter().zip(y.iter()).enumerate() {
        if !p.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("metrics::hosmer_lemeshow probs[{i}]"),
            });
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(CreditscoreError::InvalidParameter {
                name: "probs".to_string(),
                detail: format!("probs[{i}] = {p} outside [0, 1]"),
            });
        }
        if yi > 1 {
            return Err(CreditscoreError::DegenerateTarget {
                detail: format!("metrics::hosmer_lemeshow target[{i}] = {yi} outside {{0, 1}}"),
            });
        }
        keys.push(f64_to_ord_u64(p));
        ys.push(yi);
    }
    stable_radix_sort_u64_u8(&mut keys, &mut ys);
    hosmer_lemeshow_from_sorted_u64(&keys, &ys, n_groups, sorted_grouping, sample_mode)
}

/// Streaming two-pass exact AUROC, Gini/AR, DeLong SE/CI, and KS directly over
/// pre-sorted `(keys, ys)` without allocating a `Vec<TieBlock>` (saves ~6 MB at N=250k).
fn auroc_and_ks_from_sorted_u64(
    keys: &[u64],
    ys: &[u8],
    n_goods: usize,
    n_bads: usize,
    orientation: ScoreOrientation,
    confidence_level: f64,
) -> Result<(AurocResult, KsResult)> {
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "confidence_level".to_string(),
            detail: format!("must be finite and in (0, 1), got {confidence_level}"),
        });
    }

    let n = keys.len();
    let ng_f = n_goods as f64;
    let nb_f = n_bads as f64;
    let inv_ng = 1.0 / ng_f;
    let inv_nb = 1.0 / nb_f;

    // Pass 1: exact integer 2U concordance and exact tie-block KS simultaneously.
    let mut c0: u128 = 0;
    let mut concordant_twice: u128 = 0;
    let mut cum0 = 0usize;
    let mut cum1 = 0usize;
    let mut best_ks = -1.0_f64;
    let mut best_signed = 0.0_f64;
    let mut best_f0 = 0.0_f64;
    let mut best_f1 = 0.0_f64;
    let mut best_key = 0u64;

    let mut idx = 0usize;
    while idx < n {
        let k = keys[idx];
        let mut m0 = 0usize;
        let mut m1 = 0usize;
        while idx < n && keys[idx] == k {
            if ys[idx] == 0 {
                m0 += 1;
            } else {
                m1 += 1;
            }
            idx += 1;
        }
        let m0_128 = m0 as u128;
        let m1_128 = m1 as u128;
        if m1_128 > 0 {
            concordant_twice += m1_128 * (2 * c0 + m0_128);
        }
        c0 += m0_128;

        cum0 += m0;
        cum1 += m1;
        let f0 = (cum0 as f64) * inv_ng;
        let f1 = (cum1 as f64) * inv_nb;
        let diff = f0 - f1;
        let abs_diff = diff.abs();
        if abs_diff > best_ks {
            best_ks = abs_diff;
            best_signed = diff;
            best_f0 = f0;
            best_f1 = f1;
            best_key = k;
        }
    }

    let denom: u128 = (n_bads as u128) * (n_goods as u128);
    let auroc = (concordant_twice as f64) / ((2u128 * denom) as f64);
    let gini_num: i128 = (concordant_twice as i128) - (denom as i128);
    let gini = (gini_num as f64) / (denom as f64);

    // Pass 2: exact DeLong variance over tie blocks (zero heap allocations).
    let (delong_se_auroc, delong_se_gini, ci_lower, ci_upper) = if n_goods >= 2 && n_bads >= 2 {
        let mut d_cum0 = 0usize;
        let mut d_cum1 = 0usize;
        let mut s10_s = 0.0_f64;
        let mut s10_c = 0.0_f64;
        let mut s01_s = 0.0_f64;
        let mut s01_c = 0.0_f64;

        let mut i = 0usize;
        while i < n {
            let k = keys[i];
            let mut m0 = 0usize;
            let mut m1 = 0usize;
            while i < n && keys[i] == k {
                if ys[i] == 0 {
                    m0 += 1;
                } else {
                    m1 += 1;
                }
                i += 1;
            }
            let cum1_after = d_cum1 + m1;
            if m1 > 0 {
                let v10 = ((d_cum0 as f64) + 0.5 * (m0 as f64)) * inv_ng;
                let diff = v10 - auroc;
                neumaier_add(&mut s10_s, &mut s10_c, (m1 as f64) * diff * diff);
            }
            if m0 > 0 {
                let v01 = (((n_bads - cum1_after) as f64) + 0.5 * (m1 as f64)) * inv_nb;
                let diff = v01 - auroc;
                neumaier_add(&mut s01_s, &mut s01_c, (m0 as f64) * diff * diff);
            }
            d_cum0 += m0;
            d_cum1 = cum1_after;
        }

        let s10_sq = (s10_s + s10_c) / ((n_bads - 1) as f64);
        let s01_sq = (s01_s + s01_c) / ((n_goods - 1) as f64);
        let var_delong = (s10_sq * inv_nb) + (s01_sq * inv_ng);
        let se_auc = var_delong.max(0.0).sqrt();
        let se_gini = 2.0 * se_auc;
        let z = -norm_ppf(0.5 * (1.0 - confidence_level))?;
        let lo = (auroc - z * se_auc).clamp(0.0, 1.0);
        let hi = (auroc + z * se_auc).clamp(0.0, 1.0);
        (Some(se_auc), Some(se_gini), Some(lo), Some(hi))
    } else {
        (None, None, None, None)
    };

    let best_score_eff = ord_u64_to_f64(best_key);
    let threshold = match orientation {
        ScoreOrientation::HigherMeansRiskier => best_score_eff,
        ScoreOrientation::HigherMeansSafer => -best_score_eff,
    };
    let n_eff = (ng_f * nb_f) / (ng_f + nb_f);
    let sqrt_neff = n_eff.sqrt();
    let p_value_asymptotic = ks_survival(best_ks * sqrt_neff)?;
    let p_value_stephens = ks_survival(best_ks * (sqrt_neff + 0.12 + 0.11 / sqrt_neff))?;

    Ok((
        AurocResult {
            auroc,
            gini,
            delong_se_auroc,
            delong_se_gini,
            ci_lower,
            ci_upper,
            confidence_level,
            n_goods,
            n_bads,
            concordant_twice,
        },
        KsResult {
            ks: best_ks,
            threshold,
            signed_diff: best_signed,
            cdf_good_at_max: best_f0,
            cdf_bad_at_max: best_f1,
            p_value_asymptotic,
            p_value_stephens,
            n_goods,
            n_bads,
        },
    ))
}

/// Compute Brier score and Spiegelhalter z-test assuming `probs` and `y` are already validated.
fn brier_score_unchecked(probs: &[f64], y: &[u8]) -> Result<BrierResult> {
    let n = probs.len();
    const BLOCK: usize = 128;
    let mut sq_s = 0.0_f64;
    let mut sq_c = 0.0_f64;
    let mut h0_s = 0.0_f64;
    let mut h0_c = 0.0_f64;
    let mut var_s = 0.0_f64;
    let mut var_c = 0.0_f64;

    let mut idx = 0usize;
    while idx < n {
        let end = (idx + BLOCK).min(n);
        let mut sq0 = 0.0_f64;
        let mut sq1 = 0.0_f64;
        let mut sq2 = 0.0_f64;
        let mut sq3 = 0.0_f64;
        let mut h0 = 0.0_f64;
        let mut h1 = 0.0_f64;
        let mut h2 = 0.0_f64;
        let mut h3 = 0.0_f64;
        let mut v0 = 0.0_f64;
        let mut v1 = 0.0_f64;
        let mut v2 = 0.0_f64;
        let mut v3 = 0.0_f64;

        let mut i = idx;
        while i + 4 <= end {
            let p0 = probs[i];
            let p1 = probs[i + 1];
            let p2 = probs[i + 2];
            let p3 = probs[i + 3];
            let d0 = p0 - (y[i] as f64);
            let d1 = p1 - (y[i + 1] as f64);
            let d2 = p2 - (y[i + 2] as f64);
            let d3 = p3 - (y[i + 3] as f64);
            let pq0 = p0 * (1.0 - p0);
            let pq1 = p1 * (1.0 - p1);
            let pq2 = p2 * (1.0 - p2);
            let pq3 = p3 * (1.0 - p3);
            let t0 = 1.0 - 2.0 * p0;
            let t1 = 1.0 - 2.0 * p1;
            let t2 = 1.0 - 2.0 * p2;
            let t3 = 1.0 - 2.0 * p3;
            sq0 += d0 * d0;
            sq1 += d1 * d1;
            sq2 += d2 * d2;
            sq3 += d3 * d3;
            h0 += pq0;
            h1 += pq1;
            h2 += pq2;
            h3 += pq3;
            v0 += t0 * t0 * pq0;
            v1 += t1 * t1 * pq1;
            v2 += t2 * t2 * pq2;
            v3 += t3 * t3 * pq3;
            i += 4;
        }
        let mut sq_rem = 0.0_f64;
        let mut h_rem = 0.0_f64;
        let mut v_rem = 0.0_f64;
        while i < end {
            let p = probs[i];
            let d = p - (y[i] as f64);
            let pq = p * (1.0 - p);
            let t = 1.0 - 2.0 * p;
            sq_rem += d * d;
            h_rem += pq;
            v_rem += t * t * pq;
            i += 1;
        }
        neumaier_add(&mut sq_s, &mut sq_c, (sq0 + sq1) + (sq2 + sq3) + sq_rem);
        neumaier_add(&mut h0_s, &mut h0_c, (h0 + h1) + (h2 + h3) + h_rem);
        neumaier_add(&mut var_s, &mut var_c, (v0 + v1) + (v2 + v3) + v_rem);
        idx = end;
    }

    let nf = n as f64;
    let bs = (sq_s + sq_c) / nf;
    let e_bs = (h0_s + h0_c) / nf;
    let var_bs = (var_s + var_c) / (nf * nf);

    let z = if var_bs > 0.0 {
        (bs - e_bs) / var_bs.sqrt()
    } else {
        0.0
    };
    let p_val = (2.0 * norm_sf(z.abs())?).clamp(0.0, 1.0);

    Ok(BrierResult {
        brier_score: bs,
        expected_brier_under_h0: e_bs,
        spiegelhalter_z: z,
        spiegelhalter_p_value: p_val,
        n_obs: n,
    })
}

/// Compute the Brier score and Spiegelhalter (1986) calibration $z$-test
/// with zero heap allocations and 128-row blocked 4x-unrolled accumulators.
pub fn brier_score(probs: &[f64], y: &[u8]) -> Result<BrierResult> {
    if probs.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "metrics::brier_score".to_string(),
        });
    }
    if probs.len() != y.len() {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "metrics::brier_score: probs len {} != y len {}",
                probs.len(),
                y.len()
            ),
        });
    }

    for (i, (&p, &yi)) in probs.iter().zip(y.iter()).enumerate() {
        if !p.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("metrics::brier_score probs[{i}]"),
            });
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(CreditscoreError::InvalidParameter {
                name: "probs".to_string(),
                detail: format!("probs[{i}] = {p} outside [0, 1]"),
            });
        }
        if yi > 1 {
            return Err(CreditscoreError::DegenerateTarget {
                detail: format!("metrics::brier_score target[{i}] = {yi} outside {{0, 1}}"),
            });
        }
    }

    brier_score_unchecked(probs, y)
}

/// Compute PSI directly from aligned expected and actual bin counts.
pub fn psi_from_counts(
    expected_counts: &[usize],
    actual_counts: &[usize],
    zero_handling: PsiZeroHandling,
) -> Result<PsiResult> {
    if expected_counts.len() != actual_counts.len() {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "metrics::psi_from_counts: expected len {} != actual len {}",
                expected_counts.len(),
                actual_counts.len()
            ),
        });
    }
    let k = expected_counts.len();
    if k < 2 {
        return Err(CreditscoreError::InvalidParameter {
            name: "bins".to_string(),
            detail: format!("PSI requires at least 2 bins, got {k}"),
        });
    }
    let n_expected: usize = expected_counts.iter().sum();
    let n_actual: usize = actual_counts.iter().sum();
    if n_expected == 0 || n_actual == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "metrics::psi_from_counts (zero total expected or actual count)".to_string(),
        });
    }

    let mut exp_shares = vec![0.0_f64; k];
    let mut act_shares = vec![0.0_f64; k];
    let ne_f = n_expected as f64;
    let na_f = n_actual as f64;

    match zero_handling {
        PsiZeroHandling::Error => {
            for idx in 0..k {
                if expected_counts[idx] == 0 || actual_counts[idx] == 0 {
                    return Err(CreditscoreError::DegenerateBin {
                        detail: format!(
                            "PSI bin {idx} has zero count (expected={}, actual={})",
                            expected_counts[idx], actual_counts[idx]
                        ),
                    });
                }
                exp_shares[idx] = (expected_counts[idx] as f64) / ne_f;
                act_shares[idx] = (actual_counts[idx] as f64) / na_f;
            }
        }
        PsiZeroHandling::ClipFloor { eps, renormalize } => {
            if !eps.is_finite() || eps <= 0.0 || eps > 1e-2 {
                return Err(CreditscoreError::InvalidParameter {
                    name: "eps".to_string(),
                    detail: format!("ClipFloor eps ({eps}) must be finite and in (0, 1e-2]"),
                });
            }
            for idx in 0..k {
                exp_shares[idx] = ((expected_counts[idx] as f64) / ne_f).max(eps);
                act_shares[idx] = ((actual_counts[idx] as f64) / na_f).max(eps);
            }
            if renormalize {
                let sum_e = kahan_sum(&exp_shares);
                let sum_a = kahan_sum(&act_shares);
                for idx in 0..k {
                    exp_shares[idx] /= sum_e;
                    act_shares[idx] /= sum_a;
                }
            }
        }
        PsiZeroHandling::LaplaceSmooth { alpha } => {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(CreditscoreError::InvalidParameter {
                    name: "alpha".to_string(),
                    detail: format!("LaplaceSmooth alpha ({alpha}) must be finite and > 0"),
                });
            }
            let kf = k as f64;
            let denom_e = ne_f + kf * alpha;
            let denom_a = na_f + kf * alpha;
            for idx in 0..k {
                exp_shares[idx] = ((expected_counts[idx] as f64) + alpha) / denom_e;
                act_shares[idx] = ((actual_counts[idx] as f64) + alpha) / denom_a;
            }
        }
    }

    let mut bins = Vec::with_capacity(k);
    let mut contribs = Vec::with_capacity(k);
    for idx in 0..k {
        let e_k = exp_shares[idx];
        let a_k = act_shares[idx];
        let c_k = ((a_k - e_k) * (a_k / e_k).ln()).max(0.0);
        contribs.push(c_k);
        bins.push(PsiBinDetail {
            bin_index: idx,
            lower_bound: None,
            upper_bound: None,
            expected_count: expected_counts[idx],
            actual_count: actual_counts[idx],
            expected_share: e_k,
            actual_share: a_k,
            psi_contribution: c_k,
        });
    }

    let psi = kahan_sum(&contribs);
    let band = if psi < 0.10 {
        PsiBand::Stable
    } else if psi < 0.25 {
        PsiBand::ModerateShift
    } else {
        PsiBand::SignificantShift
    };
    let df = k - 1;
    let chi2_stat = ((ne_f * na_f) / (ne_f + na_f)) * psi;
    let p_value = chi2_sf(chi2_stat, df as f64)?;
    let chi2_crit_95 = chi2_ppf(0.95, df as f64)?;
    let critical_value_95 = (1.0 / ne_f + 1.0 / na_f) * chi2_crit_95;

    Ok(PsiResult {
        psi,
        band,
        chi2_stat,
        df,
        p_value,
        critical_value_95,
        n_expected,
        n_actual,
        bins,
    })
}

/// Compute PSI from continuous baseline and monitoring score vectors using baseline quantile cutpoints
/// (or caller-supplied sorted interior `cutpoints`).
pub fn psi_from_scores(
    expected_scores: &[f64],
    actual_scores: &[f64],
    n_bins: usize,
    cutpoints: Option<&[f64]>,
    zero_handling: PsiZeroHandling,
) -> Result<PsiResult> {
    if expected_scores.is_empty() || actual_scores.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "metrics::psi_from_scores".to_string(),
        });
    }
    for (i, &s) in expected_scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("metrics::psi_from_scores expected_scores[{i}]"),
            });
        }
    }
    for (i, &s) in actual_scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("metrics::psi_from_scores actual_scores[{i}]"),
            });
        }
    }

    let cuts: Vec<f64> = match cutpoints {
        Some(user_cuts) => {
            if user_cuts.is_empty() {
                return Err(CreditscoreError::InvalidParameter {
                    name: "cutpoints".to_string(),
                    detail: "must contain at least 1 interior cutpoint".to_string(),
                });
            }
            for (i, &c) in user_cuts.iter().enumerate() {
                if !c.is_finite() {
                    return Err(CreditscoreError::NonFiniteValue {
                        context: format!("metrics::psi_from_scores cutpoints[{i}]"),
                    });
                }
                if i > 0 && c <= user_cuts[i - 1] {
                    return Err(CreditscoreError::InvalidParameter {
                        name: "cutpoints".to_string(),
                        detail: "cutpoints must be strictly increasing".to_string(),
                    });
                }
            }
            user_cuts.to_vec()
        }
        None => {
            if n_bins < 2 {
                return Err(CreditscoreError::InvalidParameter {
                    name: "n_bins".to_string(),
                    detail: "must be >= 2 when cutpoints is None".to_string(),
                });
            }
            let mut buf = expected_scores.to_vec();
            let ne = buf.len();
            let mut derived = Vec::with_capacity(n_bins - 1);
            if n_bins <= 64 && ne > 1 {
                // O(N) incremental selection for Type-7 quantiles (bit-for-bit identical to sorting).
                let mut slice_start = 0usize;
                for b in 1..n_bins {
                    let q = (b as f64) / (n_bins as f64);
                    let h = q * ((ne - 1) as f64);
                    let lo = (h.floor() as usize).min(ne - 1);
                    let hi = (h.ceil() as usize).min(ne - 1);
                    let frac = h - (lo as f64);
                    let local_lo = lo - slice_start;
                    let (_, lo_val, after) =
                        buf[slice_start..].select_nth_unstable_by(local_lo, |a, b| a.total_cmp(b));
                    let v_lo = *lo_val;
                    let val = if hi == lo {
                        v_lo
                    } else {
                        let v_hi = after.iter().copied().fold(f64::INFINITY, |acc, x| {
                            if x < acc {
                                x
                            } else {
                                acc
                            }
                        });
                        v_lo + frac * (v_hi - v_lo)
                    };
                    slice_start = lo;
                    if derived.last().map_or(true, |&prev| val > prev) {
                        derived.push(val);
                    }
                }
            } else {
                buf.sort_unstable_by(|a, b| a.total_cmp(b));
                for b in 1..n_bins {
                    let q = (b as f64) / (n_bins as f64);
                    let val = quantile_type7_sorted(&buf, q)?;
                    if derived.last().map_or(true, |&prev| val > prev) {
                        derived.push(val);
                    }
                }
            }
            if derived.is_empty() {
                return Err(CreditscoreError::DegenerateBin {
                    detail: "expected_scores are constant; cannot form >= 2 quantile bins"
                        .to_string(),
                });
            }
            derived
        }
    };

    let k = cuts.len() + 1;
    let mut exp_counts = vec![0usize; k];
    let mut act_counts = vec![0usize; k];

    for &s in expected_scores {
        let idx = locate_cutpoint(&cuts, s);
        exp_counts[idx] += 1;
    }
    for &s in actual_scores {
        let idx = locate_cutpoint(&cuts, s);
        act_counts[idx] += 1;
    }

    let mut res = psi_from_counts(&exp_counts, &act_counts, zero_handling)?;
    for (idx, bin) in res.bins.iter_mut().enumerate() {
        bin.lower_bound = Some(if idx == 0 {
            f64::NEG_INFINITY
        } else {
            cuts[idx - 1]
        });
        bin.upper_bound = Some(if idx + 1 == k {
            f64::INFINITY
        } else {
            cuts[idx]
        });
    }
    Ok(res)
}

/// Compute Characteristic Stability Index (CSI) and score-shift attribution across all features of a [`Scorecard`].
pub fn csi_for_scorecard(
    scorecard: &Scorecard,
    expected_x: &Matrix,
    actual_x: &Matrix,
    zero_handling: PsiZeroHandling,
) -> Result<Vec<CsiResult>> {
    let p = scorecard.features.len();
    if expected_x.nrows() == 0 || actual_x.nrows() == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "metrics::csi_for_scorecard".to_string(),
        });
    }
    if expected_x.ncols() != p || actual_x.ncols() != p {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "CSI feature count mismatch: scorecard has {p}, expected_x has {}, actual_x has {}",
                expected_x.ncols(),
                actual_x.ncols()
            ),
        });
    }

    let fallback_share = match scorecard.pdo.allocation {
        PointAllocation::BasePlusAttributes => 0.0,
        PointAllocation::DistributedIntercept => {
            (scorecard.offset - scorecard.factor * scorecard.intercept) / (p as f64)
        }
    };

    // Single cache-friendly row-major pass over expected_x and actual_x into flat count buffers
    // (zero per-feature column copies).
    let mut offsets = Vec::with_capacity(p + 1);
    let mut k_fins = Vec::with_capacity(p);
    offsets.push(0usize);
    for feat in &scorecard.features {
        let k_fin = feat.bins.len();
        k_fins.push(k_fin);
        // Reserve one trailing slot per feature for potential missing values.
        offsets.push(offsets.last().copied().unwrap_or(0) + k_fin + 1);
    }
    let total_slots = offsets[p];
    let mut exp_counts_flat = vec![0usize; total_slots];
    let mut act_counts_flat = vec![0usize; total_slots];

    let exp_data = expected_x.as_slice();
    for i in 0..expected_x.nrows() {
        let row = &exp_data[i * p..(i + 1) * p];
        for (j, feat) in scorecard.features.iter().enumerate() {
            let v = row[j];
            let base = offsets[j];
            if v.is_nan() {
                if feat.missing_bin.is_none() && !feat.missing_fallback_zero {
                    return Err(CreditscoreError::UnseenMissingValue {
                        feature: feat.feature_name.clone(),
                    });
                }
                exp_counts_flat[base + k_fins[j]] += 1;
            } else if v.is_infinite() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!(
                        "metrics::csi_for_scorecard expected feature `{}` row {i}",
                        feat.feature_name
                    ),
                });
            } else {
                let idx = locate_cutpoint(&feat.cutpoints, v);
                exp_counts_flat[base + idx] += 1;
            }
        }
    }

    let act_data = actual_x.as_slice();
    for i in 0..actual_x.nrows() {
        let row = &act_data[i * p..(i + 1) * p];
        for (j, feat) in scorecard.features.iter().enumerate() {
            let v = row[j];
            let base = offsets[j];
            if v.is_nan() {
                if feat.missing_bin.is_none() && !feat.missing_fallback_zero {
                    return Err(CreditscoreError::UnseenMissingValue {
                        feature: feat.feature_name.clone(),
                    });
                }
                act_counts_flat[base + k_fins[j]] += 1;
            } else if v.is_infinite() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!(
                        "metrics::csi_for_scorecard actual feature `{}` row {i}",
                        feat.feature_name
                    ),
                });
            } else {
                let idx = locate_cutpoint(&feat.cutpoints, v);
                act_counts_flat[base + idx] += 1;
            }
        }
    }

    let mut results = Vec::with_capacity(p);
    for (j, feat) in scorecard.features.iter().enumerate() {
        let base = offsets[j];
        let k_fin = k_fins[j];
        let has_nan_any = exp_counts_flat[base + k_fin] > 0 || act_counts_flat[base + k_fin] > 0;
        let include_miss = feat.missing_bin.is_some() || has_nan_any;
        let k_tot = k_fin + usize::from(include_miss);

        let mut psi = psi_from_counts(
            &exp_counts_flat[base..base + k_tot],
            &act_counts_flat[base..base + k_tot],
            zero_handling,
        )?;
        let mut shift_s = 0.0_f64;
        let mut shift_c = 0.0_f64;

        let ne_f = psi.n_expected as f64;
        let na_f = psi.n_actual as f64;
        for (idx, bin) in psi.bins.iter_mut().enumerate() {
            let pts = if idx < k_fin {
                bin.lower_bound = Some(feat.bins[idx].stats.lower_bound);
                bin.upper_bound = Some(feat.bins[idx].stats.upper_bound);
                feat.bins[idx].exact_points
            } else {
                bin.lower_bound = None;
                bin.upper_bound = None;
                feat.missing_bin
                    .as_ref()
                    .map_or(fallback_share, |mb| mb.exact_points)
            };
            // Use exact empirical bin shares for score-drift attribution so sum_j Delta S_j
            // equals mean(score_actual) - mean(score_expected) identically under all PSI
            // zero-handling modes (including ClipFloor and LaplaceSmooth with empty bins).
            let emp_act = (bin.actual_count as f64) / na_f;
            let emp_exp = (bin.expected_count as f64) / ne_f;
            neumaier_add(&mut shift_s, &mut shift_c, (emp_act - emp_exp) * pts);
        }

        results.push(CsiResult {
            feature_name: feat.feature_name.clone(),
            psi,
            expected_score_shift: shift_s + shift_c,
        });
    }

    Ok(results)
}

/// Compute all discrimination and calibration metrics in a single validation pass
/// (single $O(N)$ radix sort shared across AUROC, DeLong, KS, and Hosmer-Lemeshow).
pub fn validate_predictions(
    probs: &[f64],
    y: &[u8],
    hl_groups: usize,
    hl_grouping: HlGrouping,
    hl_sample_mode: HlSampleMode,
    confidence_level: f64,
) -> Result<ValidationSummary> {
    if hl_groups == 0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "hl_groups".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    for (i, &p) in probs.iter().enumerate() {
        if !p.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("metrics::validate_predictions probs[{i}]"),
            });
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(CreditscoreError::InvalidParameter {
                name: "probs".to_string(),
                detail: format!("probs[{i}] = {p} outside [0, 1]"),
            });
        }
    }

    let (keys, ys, n_goods, n_bads) = sort_scores_with_targets(
        probs,
        y,
        ScoreOrientation::HigherMeansRiskier,
        "metrics::validate_predictions",
    )?;
    let (auroc, ks) = auroc_and_ks_from_sorted_u64(
        &keys,
        &ys,
        n_goods,
        n_bads,
        ScoreOrientation::HigherMeansRiskier,
        confidence_level,
    )?;
    let hosmer_lemeshow = match hl_grouping {
        HlGrouping::FixedIntervals => {
            hosmer_lemeshow(probs, y, hl_groups, hl_grouping, hl_sample_mode)?
        }
        HlGrouping::EqualCount => hosmer_lemeshow_from_sorted_u64(
            &keys,
            &ys,
            hl_groups,
            SortedHlGrouping::EqualCount,
            hl_sample_mode,
        )?,
        HlGrouping::TieAwareQuantile => hosmer_lemeshow_from_sorted_u64(
            &keys,
            &ys,
            hl_groups,
            SortedHlGrouping::TieAwareQuantile,
            hl_sample_mode,
        )?,
    };
    let brier = brier_score_unchecked(probs, y)?;

    Ok(ValidationSummary {
        auroc,
        ks,
        hosmer_lemeshow,
        brier,
    })
}
