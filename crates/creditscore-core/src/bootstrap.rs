//! Deterministic multi-threaded nonparametric bootstrap confidence intervals
//! for credit scorecard discrimination, calibration, stability, and PD metrics.
//!
//! Parallelized via `std::thread::scope` with per-replicate deterministic PRNG
//! seeding (`Xoshiro256PlusPlus::derive_stream`) so results are bit-for-bit
//! invariant to thread count.
//!
//! Reference: `docs/MATH_SPEC.md` §6; Efron & Tibshirani (1993); Hyndman & Fan (1996).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::binning::locate_cutpoint;
use crate::error::{CreditscoreError, Result};
use crate::linalg::{kahan_sum, neumaier_add, WelfordAccumulator};
use crate::metrics::{
    auroc_gini, brier_score, hosmer_lemeshow, kolmogorov_smirnov, psi_from_scores,
    validate_predictions, HlGrouping, HlSampleMode, PsiZeroHandling, ScoreOrientation,
};
use crate::rng::Xoshiro256PlusPlus;
use crate::special::{norm_cdf, norm_ppf};

/// Nonparametric resampling scheme for binary credit datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootstrapStrategy {
    /// Resample goods and bads separately to preserve exact $(N_0, N_1)$ class counts (default).
    Stratified,
    /// Draw $N$ observations uniformly with replacement from the pooled sample.
    Unstratified,
}

/// Bootstrap confidence interval construction method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CiMethod {
    /// Percentile interval $[Q_{\alpha/2}(\hat{\theta}^*),\, Q_{1-\alpha/2}(\hat{\theta}^*)]$.
    Percentile,
    /// Pivotal / basic interval $[2\hat{\theta} - Q_{1-\alpha/2}(\hat{\theta}^*),\, 2\hat{\theta} - Q_{\alpha/2}(\hat{\theta}^*)]$.
    Basic,
    /// Bias-Corrected and Accelerated (BCa) interval (Efron & Tibshirani, 1993, Ch. 14).
    BCa,
}

/// Configuration for parallel deterministic bootstrap validation.
#[derive(Debug, Clone)]
pub struct BootstrapConfig {
    /// Number of bootstrap replicates $B_{\text{rep}}$ (default `200`).
    pub n_replicates: usize,
    /// Two-sided confidence level $1 - \alpha \in (0, 1)$ (default `0.95`).
    pub confidence_level: f64,
    /// Base 64-bit seed for thread-count-invariant deterministic streams (default `42`).
    pub seed: u64,
    /// Stratified vs. unstratified resampling (default [`BootstrapStrategy::Stratified`]).
    pub strategy: BootstrapStrategy,
    /// Confidence interval method (default [`CiMethod::Percentile`]).
    pub ci_method: CiMethod,
    /// Worker thread count (`0` = available parallelism).
    pub n_threads: usize,
    /// Number of Hosmer-Lemeshow risk groups (default `10`).
    pub hl_groups: usize,
    /// Hosmer-Lemeshow grouping strategy.
    pub hl_grouping: HlGrouping,
    /// Hosmer-Lemeshow in-sample vs. out-of-sample DOF convention.
    pub hl_sample_mode: HlSampleMode,
    /// Score orientation relative to default ($y = 1$).
    pub orientation: ScoreOrientation,
    /// Number of bins used if baseline scores are provided for PSI bootstrapping (default `10`).
    pub psi_bins: usize,
    /// Zero-count handling for PSI bootstrapping.
    pub psi_zero_handling: PsiZeroHandling,
}

impl Default for BootstrapConfig {
    fn default() -> Self {
        Self {
            n_replicates: 200,
            confidence_level: 0.95,
            seed: 42,
            strategy: BootstrapStrategy::Stratified,
            ci_method: CiMethod::Percentile,
            n_threads: 0,
            hl_groups: 10,
            hl_grouping: HlGrouping::EqualCount,
            hl_sample_mode: HlSampleMode::OutOfSample,
            orientation: ScoreOrientation::HigherMeansRiskier,
            psi_bins: 10,
            psi_zero_handling: PsiZeroHandling::ClipFloor {
                eps: 1e-4,
                renormalize: false,
            },
        }
    }
}

/// Two-sided bootstrap confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceInterval {
    /// Lower confidence bound.
    pub lower: f64,
    /// Upper confidence bound.
    pub upper: f64,
    /// Nominal two-sided coverage $1 - \alpha$.
    pub confidence_level: f64,
    /// Method used to construct the interval.
    pub method: CiMethod,
}

/// Summary of the bootstrap sampling distribution for one scalar metric.
#[derive(Debug, Clone, PartialEq)]
pub struct BootstrapMetricSummary {
    /// Full-sample point estimate $\hat{\theta}$.
    pub point_estimate: f64,
    /// Mean of bootstrap replicates $\bar{\theta}^*$.
    pub bootstrap_mean: f64,
    /// Bootstrap standard error (unbiased sample SD of $\hat{\theta}^*_1, \dots, \hat{\theta}^*_B$).
    pub bootstrap_se: f64,
    /// Estimated finite-sample bias $\bar{\theta}^* - \hat{\theta}$.
    pub bias: f64,
    /// Two-sided confidence interval.
    pub ci: ConfidenceInterval,
    /// Number of valid replicates included in this metric's summary.
    pub n_valid_replicates: usize,
}

/// Joint bootstrap report across discrimination, calibration, PD, and stability metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct ScorecardBootstrapReport {
    /// Bootstrap summary for AUROC.
    pub auroc: BootstrapMetricSummary,
    /// Bootstrap summary for Gini / Accuracy Ratio.
    pub gini: BootstrapMetricSummary,
    /// Bootstrap summary for Kolmogorov-Smirnov (KS) separation.
    pub ks: BootstrapMetricSummary,
    /// Bootstrap summary for Brier score.
    pub brier: BootstrapMetricSummary,
    /// Bootstrap summary for Hosmer-Lemeshow $\chi^2$ statistic.
    pub hosmer_lemeshow_chi2: BootstrapMetricSummary,
    /// Bootstrap summary for realized portfolio default rate $\bar{y}$.
    pub observed_default_rate: BootstrapMetricSummary,
    /// Bootstrap summary for Population Stability Index (present when baseline scores are supplied).
    pub psi: Option<BootstrapMetricSummary>,
    /// Requested replicate count $B_{\text{rep}}$.
    pub n_requested: usize,
    /// Valid replicates completed without single-class degeneracy.
    pub n_valid: usize,
    /// Resampling strategy used.
    pub strategy: BootstrapStrategy,
    /// Base seed used for reproducibility.
    pub seed: u64,
}

/// Compute Hyndman & Fan (1996) Type 7 sample quantile $Q_q$ on a **pre-sorted** non-empty slice.
pub fn quantile_type7_sorted(sorted: &[f64], q: f64) -> Result<f64> {
    if sorted.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "bootstrap::quantile_type7_sorted".to_string(),
        });
    }
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(CreditscoreError::InvalidParameter {
            name: "q".to_string(),
            detail: format!("quantile probability ({q}) must be in [0.0, 1.0]"),
        });
    }
    let n = sorted.len();
    if n == 1 {
        return Ok(sorted[0]);
    }
    let h = q * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let frac = h - (lo as f64);
    Ok(sorted[lo] + frac * (sorted[hi] - sorted[lo]))
}

/// Scalar metrics computed on a single (original, bootstrap, or jackknife) sample.
#[derive(Debug, Clone, Copy)]
struct SampleMetrics {
    auroc: f64,
    gini: f64,
    ks: f64,
    brier: f64,
    hl_chi2: Option<f64>,
    obs_dr: f64,
    psi: Option<f64>,
}

/// Pre-indexed sorted representation of the full sample `(probs, y)` shared read-only
/// across all worker threads for $O(N)$ zero-sort bootstrap and jackknife evaluation.
struct IndexedBootstrapData {
    /// Strictly ascending unique probability values of length `m <= n`.
    unique_p: Vec<f64>,
    /// Mapping `orig_idx -> block_idx` (length `n`).
    orig_to_block: Vec<u32>,
    /// Block index for each good observation (length `n_goods`).
    good_blocks: Vec<u32>,
    /// Block index for each bad observation (length `n_bads`).
    bad_blocks: Vec<u32>,
    /// Full-sample good counts per unique block (length `m`).
    full_m0: Vec<u32>,
    /// Full-sample bad counts per unique block (length `m`).
    full_m1: Vec<u32>,
    /// Precomputed PSI bin index for each unique block (empty if PSI not requested).
    block_psi_bin: Vec<usize>,
    /// Precomputed expected PSI counts across baseline scores (empty if PSI not requested).
    psi_expected_counts: Vec<usize>,
    /// Total expected sample size for PSI.
    psi_n_expected: usize,
    /// Precomputed `FixedIntervals` HL bin index for each unique block (empty unless `FixedIntervals`).
    block_hl_fixed: Vec<usize>,
    /// Sorted probability values for goods (used by cache-compact direct stratified fast path).
    good_p_sorted: Vec<f64>,
    /// Sorted probability values for bads (used by cache-compact direct stratified fast path).
    bad_p_sorted: Vec<f64>,
    /// Class flag in ascending probability order (populated only when all `n` probabilities are unique).
    is_bad_unique: Vec<u8>,
}

/// Per-thread reusable workspace for zero-allocation bootstrap & jackknife evaluation.
struct BootstrapWorkspace {
    m0: Vec<u32>,
    m1: Vec<u32>,
    g_cnt_u8: Vec<u8>,
    b_cnt_u8: Vec<u8>,
    act_psi_counts: Vec<usize>,
    psi_exp_shares: Vec<f64>,
    psi_act_shares: Vec<f64>,
    hl_counts: Vec<usize>,
    hl_obs_bads: Vec<usize>,
    hl_eb_s: Vec<f64>,
    hl_eb_c: Vec<f64>,
    hl_eg_s: Vec<f64>,
    hl_eg_c: Vec<f64>,
}

impl BootstrapWorkspace {
    fn new(
        n_blocks: usize,
        n_psi_bins: usize,
        n_hl_groups: usize,
        direct_ng: usize,
        direct_nb: usize,
    ) -> Self {
        let block_len = if direct_ng > 0 { 0 } else { n_blocks };
        Self {
            m0: vec![0u32; block_len],
            m1: vec![0u32; block_len],
            g_cnt_u8: vec![0u8; direct_ng],
            b_cnt_u8: vec![0u8; direct_nb],
            act_psi_counts: vec![0usize; n_psi_bins],
            psi_exp_shares: vec![0.0_f64; n_psi_bins],
            psi_act_shares: vec![0.0_f64; n_psi_bins],
            hl_counts: vec![0usize; n_hl_groups],
            hl_obs_bads: vec![0usize; n_hl_groups],
            hl_eb_s: vec![0.0_f64; n_hl_groups],
            hl_eb_c: vec![0.0_f64; n_hl_groups],
            hl_eg_s: vec![0.0_f64; n_hl_groups],
            hl_eg_c: vec![0.0_f64; n_hl_groups],
        }
    }

    fn ensure_block_bufs(&mut self, n_blocks: usize) {
        if self.m0.len() != n_blocks {
            self.m0.resize(n_blocks, 0);
            self.m1.resize(n_blocks, 0);
        }
    }
}

/// Zero-tie fast-path single-pass stratified bootstrap evaluation over `unique_p` and
/// `is_bad_unique`, eliminating float merge comparisons and replacing per-row Neumaier
/// branches with per-decile Neumaier folding (25,000x fewer branches).
fn evaluate_direct_unique_eq_hl(
    unique_p: &[f64],
    is_bad_unique: &[u8],
    g_cnt: &[u8],
    b_cnt: &[u8],
    config: &BootstrapConfig,
) -> SampleMetrics {
    let n = unique_p.len();
    let ng = g_cnt.len();
    let nb = b_cnt.len();
    let ng_f = ng as f64;
    let nb_f = nb as f64;
    let inv_ng = 1.0 / ng_f;
    let inv_nb = 1.0 / nb_f;
    let g_req = config.hl_groups;

    let mut c0: u128 = 0;
    let mut concordant_twice: u128 = 0;
    let mut cum0 = 0usize;
    let mut cum1 = 0usize;
    let mut best_ks = 0.0_f64;
    let mut brier_s = 0.0_f64;
    let mut brier_c = 0.0_f64;
    let mut dec_brier = 0.0_f64;

    let mut chi2_s = 0.0_f64;
    let mut chi2_c = 0.0_f64;
    let mut g_eff = 0usize;
    let mut hl_valid = g_req > 0 && n > 0;
    let mut cur_g = 0usize;
    let mut cur_group_n = 0usize;
    let mut g_need = 0usize;
    if hl_valid {
        while cur_g < g_req {
            let gn = (((cur_g + 1) * n) / g_req) - ((cur_g * n) / g_req);
            if gn > 0 {
                cur_group_n = gn;
                g_need = gn;
                break;
            }
            cur_g += 1;
        }
    }
    let mut dec_obs_bads = 0.0_f64;
    let mut dec_eb = 0.0_f64;
    let mut dec_eg = 0.0_f64;

    let mut gi = 0usize;
    let mut bi = 0usize;
    for (&p_val, &is_bad) in unique_p.iter().zip(is_bad_unique.iter()) {
        let cnt = if is_bad == 0 {
            let c = g_cnt[gi] as usize;
            gi += 1;
            if c == 0 {
                continue;
            }
            c0 += c as u128;
            cum0 += c;
            dec_brier += (c as f64) * (p_val * p_val);
            c
        } else {
            let c = b_cnt[bi] as usize;
            bi += 1;
            if c == 0 {
                continue;
            }
            concordant_twice += (c as u128) * (2 * c0);
            cum1 += c;
            let q = 1.0 - p_val;
            dec_brier += (c as f64) * (q * q);
            c
        };

        let diff = ((cum0 as f64) * inv_ng - (cum1 as f64) * inv_nb).abs();
        if diff > best_ks {
            best_ks = diff;
        }

        if hl_valid {
            if cnt < g_need {
                let cf = cnt as f64;
                if is_bad != 0 {
                    dec_obs_bads += cf;
                }
                dec_eb += cf * p_val;
                dec_eg += cf * (1.0 - p_val);
                g_need -= cnt;
            } else {
                // Rare decile boundary (~10 times per 250,000 rows).
                let mut blk_rem = cnt;
                let q_val = 1.0 - p_val;
                while blk_rem > 0 && cur_g < g_req {
                    let take = blk_rem.min(g_need);
                    let tf = take as f64;
                    if is_bad != 0 {
                        dec_obs_bads += tf;
                    }
                    dec_eb += tf * p_val;
                    dec_eg += tf * q_val;
                    blk_rem -= take;
                    g_need -= take;

                    if g_need == 0 {
                        if dec_eb <= 0.0 || dec_eg <= 0.0 {
                            hl_valid = false;
                            break;
                        }
                        let obs_goods = (cur_group_n as f64) - dec_obs_bads;
                        let db = dec_obs_bads - dec_eb;
                        let dg = obs_goods - dec_eg;
                        neumaier_add(
                            &mut chi2_s,
                            &mut chi2_c,
                            (db * db) / dec_eb + (dg * dg) / dec_eg,
                        );
                        neumaier_add(&mut brier_s, &mut brier_c, dec_brier);
                        dec_brier = 0.0;
                        g_eff += 1;

                        cur_g += 1;
                        while cur_g < g_req {
                            let gn = (((cur_g + 1) * n) / g_req) - ((cur_g * n) / g_req);
                            if gn > 0 {
                                cur_group_n = gn;
                                g_need = gn;
                                break;
                            }
                            cur_g += 1;
                        }
                        dec_obs_bads = 0.0;
                        dec_eb = 0.0;
                        dec_eg = 0.0;
                    }
                }
            }
        }
    }
    if dec_brier != 0.0 {
        neumaier_add(&mut brier_s, &mut brier_c, dec_brier);
    }

    let denom: u128 = (nb as u128) * (ng as u128);
    let auroc = (concordant_twice as f64) / ((2u128 * denom) as f64);
    let gini_num: i128 = (concordant_twice as i128) - (denom as i128);
    let gini = (gini_num as f64) / (denom as f64);
    let brier = (brier_s + brier_c) / (n as f64);
    let obs_dr = nb_f / (n as f64);
    let hl_chi2 = if !hl_valid {
        None
    } else {
        match config.hl_sample_mode {
            HlSampleMode::InSample if g_eff < 3 => None,
            HlSampleMode::OutOfSample if g_eff < 1 => None,
            _ => Some(chi2_s + chi2_c),
        }
    };

    SampleMetrics {
        auroc,
        gini,
        ks: best_ks,
        brier,
        hl_chi2,
        obs_dr,
        psi: None,
    }
}

/// Fused single-pass stratified bootstrap evaluation directly over sorted `good_p_sorted` /
/// `bad_p_sorted` and L1/L2-compact `u8` count arrays (`AUROC + Gini + KS + Brier + HL EqualCount`).
/// Exact tie handling matches `evaluate_from_block_counts` identically.
fn evaluate_direct_stratified_eq_hl(
    good_p: &[f64],
    bad_p: &[f64],
    g_cnt: &[u8],
    b_cnt: &[u8],
    config: &BootstrapConfig,
) -> SampleMetrics {
    let ng = good_p.len();
    let nb = bad_p.len();
    let n_total = ng + nb;
    let ng_f = ng as f64;
    let nb_f = nb as f64;
    let inv_ng = 1.0 / ng_f;
    let inv_nb = 1.0 / nb_f;
    let g_req = config.hl_groups;

    let mut c0: u128 = 0;
    let mut concordant_twice: u128 = 0;
    let mut cum0 = 0usize;
    let mut cum1 = 0usize;
    let mut best_ks = 0.0_f64;
    let mut brier_s = 0.0_f64;
    let mut brier_c = 0.0_f64;

    // EqualCount HL state fused into the single merge-scan pass.
    let mut chi2_s = 0.0_f64;
    let mut chi2_c = 0.0_f64;
    let mut g_eff = 0usize;
    let mut hl_valid = g_req > 0 && n_total > 0;
    let mut cur_g = 0usize;
    let mut cur_group_n = 0usize;
    let mut g_need = 0usize;
    if hl_valid {
        while cur_g < g_req {
            let gn = (((cur_g + 1) * n_total) / g_req) - ((cur_g * n_total) / g_req);
            if gn > 0 {
                cur_group_n = gn;
                g_need = gn;
                break;
            }
            cur_g += 1;
        }
    }
    let mut obs_bads_s = 0.0_f64;
    let mut obs_bads_c = 0.0_f64;
    let mut eb_s = 0.0_f64;
    let mut eb_c = 0.0_f64;
    let mut eg_s = 0.0_f64;
    let mut eg_c = 0.0_f64;

    let mut gi = 0usize;
    let mut bi = 0usize;
    while gi < ng || bi < nb {
        let p_val = if gi < ng && bi < nb {
            let gp = good_p[gi];
            let bp = bad_p[bi];
            if gp <= bp {
                gp
            } else {
                bp
            }
        } else if gi < ng {
            good_p[gi]
        } else {
            bad_p[bi]
        };

        let mut m0_u = 0usize;
        while gi < ng && good_p[gi] == p_val {
            m0_u += g_cnt[gi] as usize;
            gi += 1;
        }
        let mut m1_u = 0usize;
        while bi < nb && bad_p[bi] == p_val {
            m1_u += b_cnt[bi] as usize;
            bi += 1;
        }
        let blk_tot = m0_u + m1_u;
        if blk_tot == 0 {
            continue;
        }

        let m0_128 = m0_u as u128;
        let m1_128 = m1_u as u128;
        if m1_128 > 0 {
            concordant_twice += m1_128 * (2 * c0 + m0_128);
        }
        c0 += m0_128;

        cum0 += m0_u;
        cum1 += m1_u;
        let diff = ((cum0 as f64) * inv_ng - (cum1 as f64) * inv_nb).abs();
        if diff > best_ks {
            best_ks = diff;
        }

        let q_val = 1.0 - p_val;
        let sq = (m0_u as f64) * (p_val * p_val) + (m1_u as f64) * (q_val * q_val);
        neumaier_add(&mut brier_s, &mut brier_c, sq);

        if hl_valid {
            let mut blk_rem = blk_tot;
            while blk_rem > 0 && cur_g < g_req {
                let take = blk_rem.min(g_need);
                let take_bads = if take == blk_tot {
                    m1_u as f64
                } else {
                    (take as f64) * ((m1_u as f64) / (blk_tot as f64))
                };
                let tf = take as f64;
                neumaier_add(&mut obs_bads_s, &mut obs_bads_c, take_bads);
                neumaier_add(&mut eb_s, &mut eb_c, tf * p_val);
                neumaier_add(&mut eg_s, &mut eg_c, tf * q_val);
                blk_rem -= take;
                g_need -= take;

                if g_need == 0 {
                    let eb = eb_s + eb_c;
                    let eg = eg_s + eg_c;
                    if eb <= 0.0 || eg <= 0.0 {
                        hl_valid = false;
                        break;
                    }
                    let obs_bads = obs_bads_s + obs_bads_c;
                    let obs_goods = (cur_group_n as f64) - obs_bads;
                    let db = obs_bads - eb;
                    let dg = obs_goods - eg;
                    neumaier_add(&mut chi2_s, &mut chi2_c, (db * db) / eb + (dg * dg) / eg);
                    g_eff += 1;

                    cur_g += 1;
                    while cur_g < g_req {
                        let gn = (((cur_g + 1) * n_total) / g_req) - ((cur_g * n_total) / g_req);
                        if gn > 0 {
                            cur_group_n = gn;
                            g_need = gn;
                            break;
                        }
                        cur_g += 1;
                    }
                    obs_bads_s = 0.0;
                    obs_bads_c = 0.0;
                    eb_s = 0.0;
                    eb_c = 0.0;
                    eg_s = 0.0;
                    eg_c = 0.0;
                }
            }
        }
    }

    let denom: u128 = (nb as u128) * (ng as u128);
    let auroc = (concordant_twice as f64) / ((2u128 * denom) as f64);
    let gini_num: i128 = (concordant_twice as i128) - (denom as i128);
    let gini = (gini_num as f64) / (denom as f64);
    let brier = (brier_s + brier_c) / (n_total as f64);
    let obs_dr = nb_f / (n_total as f64);
    let hl_chi2 = if !hl_valid {
        None
    } else {
        match config.hl_sample_mode {
            HlSampleMode::InSample if g_eff < 3 => None,
            HlSampleMode::OutOfSample if g_eff < 1 => None,
            _ => Some(chi2_s + chi2_c),
        }
    };

    SampleMetrics {
        auroc,
        gini,
        ks: best_ks,
        brier,
        hl_chi2,
        obs_dr,
        psi: None,
    }
}

/// Fast allocation-free scalar PSI calculation from bin counts using reusable share buffers.
fn psi_scalar_from_counts(
    expected_counts: &[usize],
    actual_counts: &[usize],
    n_expected: usize,
    n_actual: usize,
    zero_handling: PsiZeroHandling,
    exp_shares: &mut [f64],
    act_shares: &mut [f64],
) -> Result<f64> {
    let k = expected_counts.len();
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
            for idx in 0..k {
                exp_shares[idx] = ((expected_counts[idx] as f64) / ne_f).max(eps);
                act_shares[idx] = ((actual_counts[idx] as f64) / na_f).max(eps);
            }
            if renormalize {
                let sum_e = kahan_sum(exp_shares);
                let sum_a = kahan_sum(act_shares);
                for idx in 0..k {
                    exp_shares[idx] /= sum_e;
                    act_shares[idx] /= sum_a;
                }
            }
        }
        PsiZeroHandling::LaplaceSmooth { alpha } => {
            let kf = k as f64;
            let denom_e = ne_f + kf * alpha;
            let denom_a = na_f + kf * alpha;
            for idx in 0..k {
                exp_shares[idx] = ((expected_counts[idx] as f64) + alpha) / denom_e;
                act_shares[idx] = ((actual_counts[idx] as f64) + alpha) / denom_a;
            }
        }
    }

    let mut psi_s = 0.0_f64;
    let mut psi_c = 0.0_f64;
    for idx in 0..k {
        let e_k = exp_shares[idx];
        let a_k = act_shares[idx];
        let c_k = ((a_k - e_k) * (a_k / e_k).ln()).max(0.0);
        neumaier_add(&mut psi_s, &mut psi_c, c_k);
    }
    Ok(psi_s + psi_c)
}

/// Allocation-free Hosmer-Lemeshow $\chi^2$ scalar evaluation directly from pre-sorted block counts.
fn hl_chi2_from_blocks(
    indexed: &IndexedBootstrapData,
    ws: &mut BootstrapWorkspace,
    n_total: usize,
    last_active_blk: usize,
    config: &BootstrapConfig,
) -> Option<f64> {
    let g_req = config.hl_groups;
    if g_req == 0 || n_total == 0 {
        return None;
    }
    let m = indexed.unique_p.len();
    let mut chi2_s = 0.0_f64;
    let mut chi2_c = 0.0_f64;
    let mut g_eff = 0usize;

    match config.hl_grouping {
        HlGrouping::EqualCount => {
            let mut blk = 0usize;
            let mut blk_rem = (ws.m0[0] + ws.m1[0]) as usize;

            for g in 0..g_req {
                let g_start = (g * n_total) / g_req;
                let g_end = ((g + 1) * n_total) / g_req;
                let mut need = g_end - g_start;
                if need == 0 {
                    continue;
                }
                let group_n = need;
                let mut obs_bads_s = 0.0_f64;
                let mut obs_bads_c = 0.0_f64;
                let mut eb_s = 0.0_f64;
                let mut eb_c = 0.0_f64;
                let mut eg_s = 0.0_f64;
                let mut eg_c = 0.0_f64;

                while need > 0 {
                    while blk < m && blk_rem == 0 {
                        blk += 1;
                        if blk < m {
                            blk_rem = (ws.m0[blk] + ws.m1[blk]) as usize;
                        }
                    }
                    if blk >= m {
                        return None;
                    }
                    let blk_m0 = ws.m0[blk] as usize;
                    let blk_m1 = ws.m1[blk] as usize;
                    let blk_tot = blk_m0 + blk_m1;
                    let take = need.min(blk_rem);
                    // Unbiased proportional allocation within split tie blocks (exact
                    // expectation under uniform random tie ordering, avoiding the upward
                    // HL chi2 bias caused by placing all goods before all bads).
                    let take_bads = if take == blk_tot {
                        blk_m1 as f64
                    } else {
                        (take as f64) * ((blk_m1 as f64) / (blk_tot as f64))
                    };
                    let p = indexed.unique_p[blk];
                    let tf = take as f64;
                    neumaier_add(&mut obs_bads_s, &mut obs_bads_c, take_bads);
                    neumaier_add(&mut eb_s, &mut eb_c, tf * p);
                    neumaier_add(&mut eg_s, &mut eg_c, tf * (1.0 - p));
                    blk_rem -= take;
                    need -= take;
                }

                let eb = eb_s + eb_c;
                let eg = eg_s + eg_c;
                if eb <= 0.0 || eg <= 0.0 {
                    return None;
                }
                let obs_bads = obs_bads_s + obs_bads_c;
                let obs_goods = (group_n as f64) - obs_bads;
                let db = obs_bads - eb;
                let dg = obs_goods - eg;
                neumaier_add(&mut chi2_s, &mut chi2_c, (db * db) / eb + (dg * dg) / eg);
                g_eff += 1;
            }
        }
        HlGrouping::TieAwareQuantile => {
            let mut g_idx = 1usize;
            let mut cum_n = 0usize;
            let mut group_n = 0usize;
            let mut obs_bads = 0usize;
            let mut eb_s = 0.0_f64;
            let mut eb_c = 0.0_f64;
            let mut eg_s = 0.0_f64;
            let mut eg_c = 0.0_f64;

            for b in 0..=last_active_blk {
                let c0 = ws.m0[b] as usize;
                let c1 = ws.m1[b] as usize;
                let cnt = c0 + c1;
                if cnt == 0 {
                    continue;
                }
                let p = indexed.unique_p[b];
                let cf = cnt as f64;
                cum_n += cnt;
                group_n += cnt;
                obs_bads += c1;
                neumaier_add(&mut eb_s, &mut eb_c, cf * p);
                neumaier_add(&mut eg_s, &mut eg_c, cf * (1.0 - p));

                let is_last = b == last_active_blk;
                let hit_target =
                    !is_last && g_idx < g_req && cum_n >= (g_idx * n_total).div_ceil(g_req);
                if is_last || hit_target {
                    let eb = eb_s + eb_c;
                    let eg = eg_s + eg_c;
                    if eb <= 0.0 || eg <= 0.0 {
                        return None;
                    }
                    let obs_goods = group_n - obs_bads;
                    let db = (obs_bads as f64) - eb;
                    let dg = (obs_goods as f64) - eg;
                    neumaier_add(&mut chi2_s, &mut chi2_c, (db * db) / eb + (dg * dg) / eg);
                    g_eff += 1;
                    group_n = 0;
                    obs_bads = 0;
                    eb_s = 0.0;
                    eb_c = 0.0;
                    eg_s = 0.0;
                    eg_c = 0.0;
                    while g_idx < g_req && cum_n >= (g_idx * n_total).div_ceil(g_req) {
                        g_idx += 1;
                    }
                }
            }
        }
        HlGrouping::FixedIntervals => {
            ws.hl_counts.fill(0);
            ws.hl_obs_bads.fill(0);
            ws.hl_eb_s.fill(0.0);
            ws.hl_eb_c.fill(0.0);
            ws.hl_eg_s.fill(0.0);
            ws.hl_eg_c.fill(0.0);

            for b in 0..m {
                let c0 = ws.m0[b] as usize;
                let c1 = ws.m1[b] as usize;
                let cnt = c0 + c1;
                if cnt == 0 {
                    continue;
                }
                let g = indexed.block_hl_fixed[b];
                let p = indexed.unique_p[b];
                let cf = cnt as f64;
                ws.hl_counts[g] += cnt;
                ws.hl_obs_bads[g] += c1;
                neumaier_add(&mut ws.hl_eb_s[g], &mut ws.hl_eb_c[g], cf * p);
                neumaier_add(&mut ws.hl_eg_s[g], &mut ws.hl_eg_c[g], cf * (1.0 - p));
            }

            for g in 0..g_req {
                let cnt = ws.hl_counts[g];
                if cnt == 0 {
                    continue;
                }
                let eb = ws.hl_eb_s[g] + ws.hl_eb_c[g];
                let eg = ws.hl_eg_s[g] + ws.hl_eg_c[g];
                if eb <= 0.0 || eg <= 0.0 {
                    return None;
                }
                let ob = ws.hl_obs_bads[g];
                let og = cnt - ob;
                let db = (ob as f64) - eb;
                let dg = (og as f64) - eg;
                neumaier_add(&mut chi2_s, &mut chi2_c, (db * db) / eb + (dg * dg) / eg);
                g_eff += 1;
            }
        }
    }

    match config.hl_sample_mode {
        HlSampleMode::InSample if g_eff < 3 => None,
        HlSampleMode::OutOfSample if g_eff < 1 => None,
        _ => Some(chi2_s + chi2_c),
    }
}

/// Evaluate all bootstrap/jackknife scalar metrics directly from pre-sorted block counts
/// `(ws.m0, ws.m1)` in $O(M_{\text{unique}})$ with zero sorting and zero heap allocations.
fn evaluate_from_block_counts(
    indexed: &IndexedBootstrapData,
    ws: &mut BootstrapWorkspace,
    n0: usize,
    n1: usize,
    config: &BootstrapConfig,
) -> Result<SampleMetrics> {
    let m = indexed.unique_p.len();
    let n_total = n0 + n1;
    let ng_f = n0 as f64;
    let nb_f = n1 as f64;
    let has_psi = !indexed.psi_expected_counts.is_empty();
    if has_psi {
        ws.act_psi_counts.fill(0);
    }

    let mut c0: u128 = 0;
    let mut concordant_twice: u128 = 0;
    let mut cum0 = 0usize;
    let mut cum1 = 0usize;
    let mut best_ks = 0.0_f64;
    let mut brier_s = 0.0_f64;
    let mut brier_c = 0.0_f64;
    let mut last_active = 0usize;

    match config.orientation {
        ScoreOrientation::HigherMeansRiskier => {
            for b in 0..m {
                let m0_u = ws.m0[b] as usize;
                let m1_u = ws.m1[b] as usize;
                let cnt = m0_u + m1_u;
                if cnt == 0 {
                    continue;
                }
                last_active = b;
                let m0_128 = m0_u as u128;
                let m1_128 = m1_u as u128;
                if m1_128 > 0 {
                    concordant_twice += m1_128 * (2 * c0 + m0_128);
                }
                c0 += m0_128;

                cum0 += m0_u;
                cum1 += m1_u;
                let diff = ((cum0 as f64) / ng_f - (cum1 as f64) / nb_f).abs();
                if diff > best_ks {
                    best_ks = diff;
                }

                let p = indexed.unique_p[b];
                let q = 1.0 - p;
                let sq = (m0_u as f64) * (p * p) + (m1_u as f64) * (q * q);
                neumaier_add(&mut brier_s, &mut brier_c, sq);

                if has_psi {
                    ws.act_psi_counts[indexed.block_psi_bin[b]] += cnt;
                }
            }
        }
        ScoreOrientation::HigherMeansSafer => {
            let mut found_last = false;
            for b in (0..m).rev() {
                let m0_u = ws.m0[b] as usize;
                let m1_u = ws.m1[b] as usize;
                let cnt = m0_u + m1_u;
                if cnt == 0 {
                    continue;
                }
                if !found_last {
                    last_active = b;
                    found_last = true;
                }
                let m0_128 = m0_u as u128;
                let m1_128 = m1_u as u128;
                if m1_128 > 0 {
                    concordant_twice += m1_128 * (2 * c0 + m0_128);
                }
                c0 += m0_128;

                cum0 += m0_u;
                cum1 += m1_u;
                let diff = ((cum0 as f64) / ng_f - (cum1 as f64) / nb_f).abs();
                if diff > best_ks {
                    best_ks = diff;
                }

                let p = indexed.unique_p[b];
                let q = 1.0 - p;
                let sq = (m0_u as f64) * (p * p) + (m1_u as f64) * (q * q);
                neumaier_add(&mut brier_s, &mut brier_c, sq);

                if has_psi {
                    ws.act_psi_counts[indexed.block_psi_bin[b]] += cnt;
                }
            }
        }
    }

    let denom: u128 = (n1 as u128) * (n0 as u128);
    let auroc = (concordant_twice as f64) / ((2u128 * denom) as f64);
    let gini_num: i128 = (concordant_twice as i128) - (denom as i128);
    let gini = (gini_num as f64) / (denom as f64);
    let brier = (brier_s + brier_c) / (n_total as f64);
    let obs_dr = nb_f / (n_total as f64);

    let hl_chi2 = hl_chi2_from_blocks(indexed, ws, n_total, last_active, config);
    let psi = if has_psi {
        Some(psi_scalar_from_counts(
            &indexed.psi_expected_counts,
            &ws.act_psi_counts,
            indexed.psi_n_expected,
            n_total,
            config.psi_zero_handling,
            &mut ws.psi_exp_shares,
            &mut ws.psi_act_shares,
        )?)
    } else {
        None
    };

    Ok(SampleMetrics {
        auroc,
        gini,
        ks: best_ks,
        brier,
        hl_chi2,
        obs_dr,
        psi,
    })
}

fn evaluate_sample_metrics(
    probs: &[f64],
    y: &[u8],
    expected_scores: Option<&[f64]>,
    psi_cutpoints: Option<&[f64]>,
    config: &BootstrapConfig,
) -> Result<SampleMetrics> {
    let auc_res = auroc_gini(probs, y, config.orientation, config.confidence_level)?;
    let ks_res = kolmogorov_smirnov(probs, y, config.orientation)?;
    let brier_res = brier_score(probs, y)?;
    let hl_chi2 = hosmer_lemeshow(
        probs,
        y,
        config.hl_groups,
        config.hl_grouping,
        config.hl_sample_mode,
    )
    .ok()
    .map(|r| r.statistic);

    let n_bads = auc_res.n_bads;
    let obs_dr = (n_bads as f64) / (y.len() as f64);

    let psi = match expected_scores {
        Some(exp) => Some(
            psi_from_scores(
                exp,
                probs,
                config.psi_bins,
                psi_cutpoints,
                config.psi_zero_handling,
            )?
            .psi,
        ),
        None => None,
    };

    Ok(SampleMetrics {
        auroc: auc_res.auroc,
        gini: auc_res.gini,
        ks: ks_res.ks,
        brier: brier_res.brier_score,
        hl_chi2,
        obs_dr,
        psi,
    })
}

/// Compute acceleration $\hat{a}$ from jackknife estimates $\{\hat{\theta}_{(-m)}\}_{m=1}^{M_{\text{jack}}}$.
fn jackknife_acceleration(jack_values: &[f64]) -> f64 {
    if jack_values.len() < 2 {
        return 0.0;
    }
    let mean = kahan_sum(jack_values) / (jack_values.len() as f64);
    let mut s2_s = 0.0_f64;
    let mut s2_c = 0.0_f64;
    let mut s3_s = 0.0_f64;
    let mut s3_c = 0.0_f64;
    for &v in jack_values {
        let u = mean - v;
        let u2 = u * u;
        neumaier_add(&mut s2_s, &mut s2_c, u2);
        neumaier_add(&mut s3_s, &mut s3_c, u2 * u);
    }
    let s2 = s2_s + s2_c;
    if s2 <= 0.0 || !s2.is_finite() {
        return 0.0;
    }
    let s3 = s3_s + s3_c;
    s3 / (6.0 * s2.powf(1.5))
}

/// Summarize one metric's bootstrap distribution and construct Percentile, Basic, or BCa CI.
fn summarize_metric(
    point_estimate: f64,
    replicates: &[f64],
    jack_values: Option<&[f64]>,
    confidence_level: f64,
    method: CiMethod,
) -> Result<BootstrapMetricSummary> {
    if replicates.len() < 2 {
        return Err(CreditscoreError::InsufficientBootstrapReplicates {
            valid: replicates.len(),
            required: 2,
        });
    }

    let mut acc = WelfordAccumulator::new();
    for &v in replicates {
        acc.push(v);
    }
    let bootstrap_mean = acc.mean();
    let bootstrap_se = acc.sample_variance().unwrap_or(0.0).max(0.0).sqrt();
    let bias = bootstrap_mean - point_estimate;

    let mut sorted = replicates.to_vec();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));

    let alpha = 1.0 - confidence_level;
    let q_lo = 0.5 * alpha;
    let q_hi = 1.0 - 0.5 * alpha;

    let (lower, upper) = match method {
        CiMethod::Percentile => (
            quantile_type7_sorted(&sorted, q_lo)?,
            quantile_type7_sorted(&sorted, q_hi)?,
        ),
        CiMethod::Basic => {
            let hi_q = quantile_type7_sorted(&sorted, q_hi)?;
            let lo_q = quantile_type7_sorted(&sorted, q_lo)?;
            (2.0 * point_estimate - hi_q, 2.0 * point_estimate - lo_q)
        }
        CiMethod::BCa => {
            let b = sorted.len() as f64;
            let mut less = 0usize;
            let mut equal = 0usize;
            for &v in &sorted {
                if v < point_estimate {
                    less += 1;
                } else if v == point_estimate {
                    equal += 1;
                }
            }
            let raw_prop = ((less as f64) + 0.5 * (equal as f64)) / b;
            let eps = 0.5 / b;
            let prop = raw_prop.clamp(eps, 1.0 - eps);
            let z0 = norm_ppf(prop)?;
            let a_hat = jack_values.map_or(0.0, jackknife_acceleration);

            let z_lo = norm_ppf(q_lo)?;
            // Exact normal symmetry avoids cancellation in 1 - 0.5 * alpha near CL -> 1.
            let z_hi = -z_lo;

            let adjust = |z: f64| -> Result<f64> {
                let num = z0 + z;
                let denom = 1.0 - a_hat * num;
                if denom <= 1e-12 {
                    Ok(if num >= 0.0 { 1.0 } else { 0.0 })
                } else {
                    Ok(norm_cdf(z0 + num / denom)?.clamp(0.0, 1.0))
                }
            };

            let a1 = adjust(z_lo)?;
            let a2 = adjust(z_hi)?;
            let l = quantile_type7_sorted(&sorted, a1)?;
            let u = quantile_type7_sorted(&sorted, a2)?;
            if l <= u {
                (l, u)
            } else {
                (u, l)
            }
        }
    };

    Ok(BootstrapMetricSummary {
        point_estimate,
        bootstrap_mean,
        bootstrap_se,
        bias,
        ci: ConfidenceInterval {
            lower,
            upper,
            confidence_level,
            method,
        },
        n_valid_replicates: replicates.len(),
    })
}

/// Compute jackknife estimates across all metrics for BCa acceleration using O(1) incremental
/// block-count subtraction/restoration on pre-sorted blocks (zero sorting, zero per-block allocs).
struct JackknifeOutputs {
    auroc: Vec<f64>,
    gini: Vec<f64>,
    ks: Vec<f64>,
    brier: Vec<f64>,
    hl_chi2: Vec<f64>,
    obs_dr: Vec<f64>,
    psi: Vec<f64>,
}

fn compute_jackknife(
    indexed: &IndexedBootstrapData,
    y: &[u8],
    config: &BootstrapConfig,
    n_threads: usize,
) -> Result<JackknifeOutputs> {
    let n = y.len();
    let m_jack = if n <= 2000 { n } else { 200 };
    let total_goods = indexed.good_blocks.len();
    let total_bads = indexed.bad_blocks.len();

    // Build flat CSR membership table: jackknife block `blk` owns entries `jk_offsets[blk]..jk_offsets[blk+1]`.
    let mut jk_counts = vec![0usize; m_jack];
    let mut obs_jk = vec![0usize; n];
    if m_jack == n {
        for i in 0..n {
            obs_jk[i] = i;
            jk_counts[i] = 1;
        }
    } else {
        let mut g_cnt = 0usize;
        let mut b_cnt = 0usize;
        for (i, &yi) in y.iter().enumerate() {
            let blk = if yi == 0 {
                let b = g_cnt % m_jack;
                g_cnt += 1;
                b
            } else {
                let b = b_cnt % m_jack;
                b_cnt += 1;
                b
            };
            obs_jk[i] = blk;
            jk_counts[blk] += 1;
        }
    }

    let mut jk_offsets = vec![0usize; m_jack + 1];
    for blk in 0..m_jack {
        jk_offsets[blk + 1] = jk_offsets[blk] + jk_counts[blk];
    }
    let mut jk_cursor = jk_offsets[..m_jack].to_vec();
    let mut jk_blocks = vec![0u32; n];
    let mut jk_ys = vec![0u8; n];
    for i in 0..n {
        let blk = obs_jk[i];
        let pos = jk_cursor[blk];
        jk_cursor[blk] = pos + 1;
        jk_blocks[pos] = indexed.orig_to_block[i];
        jk_ys[pos] = y[i];
    }

    let n_blocks = indexed.unique_p.len();
    let n_psi = indexed.psi_expected_counts.len();

    let eval_range = |start: usize, end: usize| -> Vec<Option<SampleMetrics>> {
        let mut ws = BootstrapWorkspace::new(n_blocks, n_psi, config.hl_groups, 0, 0);
        ws.m0.copy_from_slice(&indexed.full_m0);
        ws.m1.copy_from_slice(&indexed.full_m1);
        let mut local = Vec::with_capacity(end - start);

        for blk in start..end {
            let lo = jk_offsets[blk];
            let hi = jk_offsets[blk + 1];
            let mut rem_g = 0usize;
            let mut rem_b = 0usize;
            for idx in lo..hi {
                let b = jk_blocks[idx] as usize;
                if jk_ys[idx] == 0 {
                    ws.m0[b] -= 1;
                    rem_g += 1;
                } else {
                    ws.m1[b] -= 1;
                    rem_b += 1;
                }
            }

            let sub_g = total_goods - rem_g;
            let sub_b = total_bads - rem_b;
            let sample = if sub_g > 0 && sub_b > 0 {
                evaluate_from_block_counts(indexed, &mut ws, sub_g, sub_b, config).ok()
            } else {
                None
            };
            local.push(sample);

            for idx in lo..hi {
                let b = jk_blocks[idx] as usize;
                if jk_ys[idx] == 0 {
                    ws.m0[b] += 1;
                } else {
                    ws.m1[b] += 1;
                }
            }
        }
        local
    };

    let mut samples: Vec<Option<SampleMetrics>> = Vec::with_capacity(m_jack);
    if n_threads <= 1 || m_jack < 16 {
        samples = eval_range(0, m_jack);
    } else {
        let chunk = m_jack.div_ceil(n_threads);
        let mut chunk_results: Vec<Result<Vec<Option<SampleMetrics>>>> =
            Vec::with_capacity(n_threads);
        thread::scope(|sc| {
            let mut handles = Vec::new();
            for start in (0..m_jack).step_by(chunk) {
                let end = (start + chunk).min(m_jack);
                handles.push(sc.spawn(move || eval_range(start, end)));
            }
            for h in handles {
                match h.join() {
                    Ok(v) => chunk_results.push(Ok(v)),
                    Err(_) => chunk_results.push(Err(CreditscoreError::InvalidParameter {
                        name: "n_threads".to_string(),
                        detail: "worker thread panicked during BCa jackknife".to_string(),
                    })),
                }
            }
        });
        for chunk_res in chunk_results {
            samples.extend(chunk_res?);
        }
    }

    let mut out = JackknifeOutputs {
        auroc: Vec::with_capacity(m_jack),
        gini: Vec::with_capacity(m_jack),
        ks: Vec::with_capacity(m_jack),
        brier: Vec::with_capacity(m_jack),
        hl_chi2: Vec::with_capacity(m_jack),
        obs_dr: Vec::with_capacity(m_jack),
        psi: Vec::with_capacity(m_jack),
    };
    for s in samples.into_iter().flatten() {
        out.auroc.push(s.auroc);
        out.gini.push(s.gini);
        out.ks.push(s.ks);
        out.brier.push(s.brier);
        if let Some(hl) = s.hl_chi2 {
            out.hl_chi2.push(hl);
        }
        out.obs_dr.push(s.obs_dr);
        if let Some(p) = s.psi {
            out.psi.push(p);
        }
    }
    Ok(out)
}

/// Run parallel deterministic bootstrap validation for predicted default probabilities `probs`
/// and binary targets `y`, optionally including baseline scores `expected_scores` for PSI CIs.
pub fn bootstrap_validation_metrics(
    probs: &[f64],
    y: &[u8],
    expected_scores: Option<&[f64]>,
    config: &BootstrapConfig,
) -> Result<ScorecardBootstrapReport> {
    if probs.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "bootstrap::bootstrap_validation_metrics".to_string(),
        });
    }
    if probs.len() != y.len() {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!("bootstrap: probs len {} != y len {}", probs.len(), y.len()),
        });
    }
    if config.n_replicates < 2 {
        return Err(CreditscoreError::InvalidParameter {
            name: "n_replicates".to_string(),
            detail: format!("must be >= 2, got {}", config.n_replicates),
        });
    }
    if !config.confidence_level.is_finite()
        || config.confidence_level <= 0.0
        || config.confidence_level >= 1.0
    {
        return Err(CreditscoreError::InvalidParameter {
            name: "confidence_level".to_string(),
            detail: format!(
                "must be finite and in (0, 1), got {}",
                config.confidence_level
            ),
        });
    }

    let n = probs.len();
    if n > (u32::MAX as usize) {
        return Err(CreditscoreError::InvalidParameter {
            name: "probs".to_string(),
            detail: format!("sample size {n} exceeds u32 index capacity"),
        });
    }
    let mut good_idx = Vec::new();
    let mut bad_idx = Vec::new();
    let mut order: Vec<(f64, u32)> = Vec::with_capacity(n);
    for (i, (&p, &yi)) in probs.iter().zip(y.iter()).enumerate() {
        if !p.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("bootstrap probs[{i}]"),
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
                detail: format!("bootstrap target[{i}] = {yi} outside {{0, 1}}"),
            });
        }
        if yi == 0 {
            good_idx.push(i);
        } else {
            bad_idx.push(i);
        }
        let p_canon = if p == 0.0 { 0.0 } else { p };
        order.push((p_canon, i as u32));
    }
    if good_idx.is_empty() || bad_idx.is_empty() {
        return Err(CreditscoreError::DegenerateTarget {
            detail: format!(
                "bootstrap requires both classes (goods={}, bads={})",
                good_idx.len(),
                bad_idx.len()
            ),
        });
    }

    // Precompute baseline quantile cutpoints and expected counts for PSI once if provided.
    let (psi_cutpoints_owned, psi_expected_counts, psi_n_expected): (
        Option<Vec<f64>>,
        Vec<usize>,
        usize,
    ) = match expected_scores {
        Some(exp) => {
            let full_psi =
                psi_from_scores(exp, probs, config.psi_bins, None, config.psi_zero_handling)?;
            let cuts: Vec<f64> = full_psi
                .bins
                .iter()
                .take(full_psi.bins.len().saturating_sub(1))
                .filter_map(|b| b.upper_bound)
                .collect();
            let exp_counts: Vec<usize> = full_psi.bins.iter().map(|b| b.expected_count).collect();
            (Some(cuts), exp_counts, full_psi.n_expected)
        }
        None => (None, Vec::new(), 0),
    };
    let psi_cutpoints = psi_cutpoints_owned.as_deref();

    // Full-sample point estimates (single radix sort on HigherMeansRiskier path).
    let point = if config.orientation == ScoreOrientation::HigherMeansRiskier {
        let val = validate_predictions(
            probs,
            y,
            config.hl_groups,
            config.hl_grouping,
            config.hl_sample_mode,
            config.confidence_level,
        );
        if let Ok(v) = val {
            let psi = match expected_scores {
                Some(exp) => Some(
                    psi_from_scores(
                        exp,
                        probs,
                        config.psi_bins,
                        psi_cutpoints,
                        config.psi_zero_handling,
                    )?
                    .psi,
                ),
                None => None,
            };
            SampleMetrics {
                auroc: v.auroc.auroc,
                gini: v.auroc.gini,
                ks: v.ks.ks,
                brier: v.brier.brier_score,
                hl_chi2: Some(v.hosmer_lemeshow.statistic),
                obs_dr: (v.auroc.n_bads as f64) / (n as f64),
                psi,
            }
        } else {
            evaluate_sample_metrics(probs, y, expected_scores, psi_cutpoints, config)?
        }
    } else {
        evaluate_sample_metrics(probs, y, expected_scores, psi_cutpoints, config)?
    };
    let point_hl = match point.hl_chi2 {
        Some(v) => v,
        None => {
            // Re-invoke to surface the exact Hosmer-Lemeshow error on the full sample.
            hosmer_lemeshow(
                probs,
                y,
                config.hl_groups,
                config.hl_grouping,
                config.hl_sample_mode,
            )?
            .statistic
        }
    };

    // Build pre-sorted unique probability blocks ONCE for O(N) zero-sort replicates & jackknife.
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut unique_p: Vec<f64> = Vec::new();
    let mut orig_to_block: Vec<u32> = vec![0u32; n];
    let mut full_m0: Vec<u32> = Vec::new();
    let mut full_m1: Vec<u32> = Vec::new();
    let mut good_p_sorted: Vec<f64> = Vec::with_capacity(good_idx.len());
    let mut bad_p_sorted: Vec<f64> = Vec::with_capacity(bad_idx.len());

    for &(p_val, orig_u32) in &order {
        let orig = orig_u32 as usize;
        let blk = if let Some(&last_p) = unique_p.last() {
            if last_p == p_val {
                unique_p.len() - 1
            } else {
                unique_p.push(p_val);
                full_m0.push(0);
                full_m1.push(0);
                unique_p.len() - 1
            }
        } else {
            unique_p.push(p_val);
            full_m0.push(0);
            full_m1.push(0);
            0
        };
        orig_to_block[orig] = blk as u32;
        if y[orig] == 0 {
            full_m0[blk] += 1;
            good_p_sorted.push(p_val);
        } else {
            full_m1[blk] += 1;
            bad_p_sorted.push(p_val);
        }
    }

    let good_blocks: Vec<u32> = good_idx.iter().map(|&i| orig_to_block[i]).collect();
    let bad_blocks: Vec<u32> = bad_idx.iter().map(|&i| orig_to_block[i]).collect();

    let block_psi_bin: Vec<usize> = match psi_cutpoints {
        Some(cuts) => unique_p.iter().map(|&p| locate_cutpoint(cuts, p)).collect(),
        None => Vec::new(),
    };
    let block_hl_fixed: Vec<usize> = if config.hl_grouping == HlGrouping::FixedIntervals {
        let gf = config.hl_groups as f64;
        unique_p
            .iter()
            .map(|&p| {
                if p == 0.0 {
                    0
                } else {
                    let mut b = ((p * gf).ceil() as usize)
                        .saturating_sub(1)
                        .min(config.hl_groups - 1);
                    // Guard against 1-ULP upward rounding in p * gf at exact k / G boundaries.
                    if b > 0 && p <= (b as f64) / gf {
                        b -= 1;
                    }
                    b
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let is_all_unique = unique_p.len() == n;
    let is_bad_unique: Vec<u8> = if is_all_unique {
        order.iter().map(|&(_, orig)| y[orig as usize]).collect()
    } else {
        Vec::new()
    };

    let indexed = IndexedBootstrapData {
        unique_p,
        orig_to_block,
        good_blocks,
        bad_blocks,
        full_m0,
        full_m1,
        block_psi_bin,
        psi_expected_counts,
        psi_n_expected,
        block_hl_fixed,
        good_p_sorted,
        bad_p_sorted,
        is_bad_unique,
    };

    let n_threads = if config.n_threads == 0 {
        thread::available_parallelism()
            .map(|t| t.get())
            .unwrap_or(1)
    } else {
        config.n_threads
    }
    .min(config.n_replicates)
    .max(1);

    let n_blocks = indexed.unique_p.len();
    let n_psi_bins = indexed.psi_expected_counts.len();
    let indexed_ref = &indexed;
    let use_direct = config.strategy == BootstrapStrategy::Stratified
        && config.orientation == ScoreOrientation::HigherMeansRiskier
        && config.hl_grouping == HlGrouping::EqualCount
        && n_psi_bins == 0
        && n_blocks.saturating_mul(4) >= n;
    let direct_ng = if use_direct {
        indexed.good_p_sorted.len()
    } else {
        0
    };
    let direct_nb = if use_direct {
        indexed.bad_p_sorted.len()
    } else {
        0
    };

    let run_one_replicate = |r: usize,
                             ws: &mut BootstrapWorkspace|
     -> Result<Option<SampleMetrics>> {
        let mut rng = Xoshiro256PlusPlus::derive_stream(config.seed, r as u64);
        let ng = indexed_ref.good_blocks.len();
        let nb = indexed_ref.bad_blocks.len();

        if use_direct {
            ws.g_cnt_u8.fill(0);
            ws.b_cnt_u8.fill(0);
            let mut overflow = false;
            let ng_u32 = ng as u32;
            let nb_u32 = nb as u32;

            // 4x-unrolled divisionless Lemire resampling (2 indices per 64-bit RNG draw).
            let mut rem_g = ng;
            while rem_g >= 4 {
                let r0 = rng.next_u64();
                let r1 = rng.next_u64();
                let i0 = rng.map_u32_range(r0 as u32, ng_u32);
                let i1 = rng.map_u32_range((r0 >> 32) as u32, ng_u32);
                let i2 = rng.map_u32_range(r1 as u32, ng_u32);
                let i3 = rng.map_u32_range((r1 >> 32) as u32, ng_u32);
                let v0 = ws.g_cnt_u8[i0];
                let v1 = ws.g_cnt_u8[i1];
                let v2 = ws.g_cnt_u8[i2];
                let v3 = ws.g_cnt_u8[i3];
                if v0 >= u8::MAX - 3 || v1 >= u8::MAX - 3 || v2 >= u8::MAX - 3 || v3 >= u8::MAX - 3
                {
                    overflow = true;
                    break;
                }
                ws.g_cnt_u8[i0] += 1;
                ws.g_cnt_u8[i1] += 1;
                ws.g_cnt_u8[i2] += 1;
                ws.g_cnt_u8[i3] += 1;
                rem_g -= 4;
            }
            if !overflow {
                while rem_g > 0 {
                    let x = rng.next_u64();
                    let i0 = rng.map_u32_range(x as u32, ng_u32);
                    if let Some(nv) = ws.g_cnt_u8[i0].checked_add(1) {
                        ws.g_cnt_u8[i0] = nv;
                    } else {
                        overflow = true;
                        break;
                    }
                    rem_g -= 1;
                    if rem_g > 0 {
                        let i1 = rng.map_u32_range((x >> 32) as u32, ng_u32);
                        if let Some(nv) = ws.g_cnt_u8[i1].checked_add(1) {
                            ws.g_cnt_u8[i1] = nv;
                        } else {
                            overflow = true;
                            break;
                        }
                        rem_g -= 1;
                    }
                }
            }
            if !overflow {
                let mut rem_b = nb;
                while rem_b >= 4 {
                    let r0 = rng.next_u64();
                    let r1 = rng.next_u64();
                    let i0 = rng.map_u32_range(r0 as u32, nb_u32);
                    let i1 = rng.map_u32_range((r0 >> 32) as u32, nb_u32);
                    let i2 = rng.map_u32_range(r1 as u32, nb_u32);
                    let i3 = rng.map_u32_range((r1 >> 32) as u32, nb_u32);
                    if ws.b_cnt_u8[i0] >= u8::MAX - 3
                        || ws.b_cnt_u8[i1] >= u8::MAX - 3
                        || ws.b_cnt_u8[i2] >= u8::MAX - 3
                        || ws.b_cnt_u8[i3] >= u8::MAX - 3
                    {
                        overflow = true;
                        break;
                    }
                    ws.b_cnt_u8[i0] += 1;
                    ws.b_cnt_u8[i1] += 1;
                    ws.b_cnt_u8[i2] += 1;
                    ws.b_cnt_u8[i3] += 1;
                    rem_b -= 4;
                }
                if !overflow {
                    while rem_b > 0 {
                        let x = rng.next_u64();
                        let i0 = rng.map_u32_range(x as u32, nb_u32);
                        if let Some(nv) = ws.b_cnt_u8[i0].checked_add(1) {
                            ws.b_cnt_u8[i0] = nv;
                        } else {
                            overflow = true;
                            break;
                        }
                        rem_b -= 1;
                        if rem_b > 0 {
                            let i1 = rng.map_u32_range((x >> 32) as u32, nb_u32);
                            if let Some(nv) = ws.b_cnt_u8[i1].checked_add(1) {
                                ws.b_cnt_u8[i1] = nv;
                            } else {
                                overflow = true;
                                break;
                            }
                            rem_b -= 1;
                        }
                    }
                }
            }

            if !overflow {
                if !indexed_ref.is_bad_unique.is_empty() {
                    return Ok(Some(evaluate_direct_unique_eq_hl(
                        &indexed_ref.unique_p,
                        &indexed_ref.is_bad_unique,
                        &ws.g_cnt_u8,
                        &ws.b_cnt_u8,
                        config,
                    )));
                }
                return Ok(Some(evaluate_direct_stratified_eq_hl(
                    &indexed_ref.good_p_sorted,
                    &indexed_ref.bad_p_sorted,
                    &ws.g_cnt_u8,
                    &ws.b_cnt_u8,
                    config,
                )));
            }
            // Extremely rare u8 overflow fallback: replay same seed with exact u32 counters.
            rng = Xoshiro256PlusPlus::derive_stream(config.seed, r as u64);
            ws.ensure_block_bufs(n_blocks);
        }

        ws.m0.fill(0);
        ws.m1.fill(0);
        let (n0, n1) = match config.strategy {
            BootstrapStrategy::Stratified => {
                let ng_u32 = ng as u32;
                let nb_u32 = nb as u32;
                let mut rem_g = ng;
                while rem_g > 0 {
                    let x = rng.next_u64();
                    let blk0 =
                        indexed_ref.good_blocks[rng.map_u32_range(x as u32, ng_u32)] as usize;
                    ws.m0[blk0] += 1;
                    rem_g -= 1;
                    if rem_g > 0 {
                        let blk1 = indexed_ref.good_blocks
                            [rng.map_u32_range((x >> 32) as u32, ng_u32)]
                            as usize;
                        ws.m0[blk1] += 1;
                        rem_g -= 1;
                    }
                }
                let mut rem_b = nb;
                while rem_b > 0 {
                    let x = rng.next_u64();
                    let blk0 = indexed_ref.bad_blocks[rng.map_u32_range(x as u32, nb_u32)] as usize;
                    ws.m1[blk0] += 1;
                    rem_b -= 1;
                    if rem_b > 0 {
                        let blk1 = indexed_ref.bad_blocks
                            [rng.map_u32_range((x >> 32) as u32, nb_u32)]
                            as usize;
                        ws.m1[blk1] += 1;
                        rem_b -= 1;
                    }
                }
                (ng, nb)
            }
            BootstrapStrategy::Unstratified => {
                let mut c0 = 0usize;
                let mut c1 = 0usize;
                let n_u32 = n as u32;
                let mut rem = n;
                while rem > 0 {
                    let x = rng.next_u64();
                    let pick0 = rng.map_u32_range(x as u32, n_u32);
                    let blk0 = indexed_ref.orig_to_block[pick0] as usize;
                    if y[pick0] == 0 {
                        ws.m0[blk0] += 1;
                        c0 += 1;
                    } else {
                        ws.m1[blk0] += 1;
                        c1 += 1;
                    }
                    rem -= 1;
                    if rem > 0 {
                        let pick1 = rng.map_u32_range((x >> 32) as u32, n_u32);
                        let blk1 = indexed_ref.orig_to_block[pick1] as usize;
                        if y[pick1] == 0 {
                            ws.m0[blk1] += 1;
                            c0 += 1;
                        } else {
                            ws.m1[blk1] += 1;
                            c1 += 1;
                        }
                        rem -= 1;
                    }
                }
                if c0 == 0 || c1 == 0 {
                    return Ok(None);
                }
                (c0, c1)
            }
        };

        Ok(Some(evaluate_from_block_counts(
            indexed_ref,
            ws,
            n0,
            n1,
            config,
        )?))
    };

    let all_reps: Vec<Option<SampleMetrics>> = if n_threads == 1 {
        let mut ws =
            BootstrapWorkspace::new(n_blocks, n_psi_bins, config.hl_groups, direct_ng, direct_nb);
        let mut flat = Vec::with_capacity(config.n_replicates);
        for r in 0..config.n_replicates {
            flat.push(run_one_replicate(r, &mut ws)?);
        }
        flat
    } else {
        // Dynamic work-stealing across heterogeneous P/E cores while storing `(r, sample)`
        // to preserve exact replicate ordering and bit-for-bit thread-count invariance.
        type WorkerRepResult = Result<Vec<(usize, Option<SampleMetrics>)>>;
        let next_rep = AtomicUsize::new(0);
        let next_rep_ref = &next_rep;
        let total_reps = config.n_replicates;
        let mut worker_outs: Vec<WorkerRepResult> = Vec::with_capacity(n_threads);
        thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_threads);
            for _ in 0..n_threads {
                handles.push(sc.spawn(move || {
                    let mut ws = BootstrapWorkspace::new(
                        n_blocks,
                        n_psi_bins,
                        config.hl_groups,
                        direct_ng,
                        direct_nb,
                    );
                    let mut local = Vec::new();
                    loop {
                        let r = next_rep_ref.fetch_add(1, Ordering::Relaxed);
                        if r >= total_reps {
                            break;
                        }
                        local.push((r, run_one_replicate(r, &mut ws)?));
                    }
                    Ok(local)
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(res) => worker_outs.push(res),
                    Err(_) => worker_outs.push(Err(CreditscoreError::InvalidParameter {
                        name: "n_threads".to_string(),
                        detail: "worker thread panicked during bootstrap".to_string(),
                    })),
                }
            }
        });
        let mut flat: Vec<Option<SampleMetrics>> = vec![None; total_reps];
        for w_res in worker_outs {
            for (r, m) in w_res? {
                flat[r] = m;
            }
        }
        flat
    };

    let mut rep_auroc = Vec::with_capacity(config.n_replicates);
    let mut rep_gini = Vec::with_capacity(config.n_replicates);
    let mut rep_ks = Vec::with_capacity(config.n_replicates);
    let mut rep_brier = Vec::with_capacity(config.n_replicates);
    let mut rep_hl = Vec::with_capacity(config.n_replicates);
    let mut rep_dr = Vec::with_capacity(config.n_replicates);
    let mut rep_psi = Vec::with_capacity(config.n_replicates);

    for m in all_reps.into_iter().flatten() {
        rep_auroc.push(m.auroc);
        rep_gini.push(m.gini);
        rep_ks.push(m.ks);
        rep_brier.push(m.brier);
        if let Some(hl) = m.hl_chi2 {
            rep_hl.push(hl);
        }
        rep_dr.push(m.obs_dr);
        if let Some(p) = m.psi {
            rep_psi.push(p);
        }
    }

    let n_valid = rep_auroc.len();
    if n_valid < 2 {
        return Err(CreditscoreError::InsufficientBootstrapReplicates {
            valid: n_valid,
            required: 2,
        });
    }

    let jack = if config.ci_method == CiMethod::BCa {
        Some(compute_jackknife(&indexed, y, config, n_threads)?)
    } else {
        None
    };

    let cl = config.confidence_level;
    let method = config.ci_method;

    let auroc = summarize_metric(
        point.auroc,
        &rep_auroc,
        jack.as_ref().map(|j| j.auroc.as_slice()),
        cl,
        method,
    )?;
    let gini = summarize_metric(
        point.gini,
        &rep_gini,
        jack.as_ref().map(|j| j.gini.as_slice()),
        cl,
        method,
    )?;
    let ks = summarize_metric(
        point.ks,
        &rep_ks,
        jack.as_ref().map(|j| j.ks.as_slice()),
        cl,
        method,
    )?;
    let brier = summarize_metric(
        point.brier,
        &rep_brier,
        jack.as_ref().map(|j| j.brier.as_slice()),
        cl,
        method,
    )?;
    let hosmer_lemeshow_chi2 = summarize_metric(
        point_hl,
        &rep_hl,
        jack.as_ref().map(|j| j.hl_chi2.as_slice()),
        cl,
        method,
    )?;
    let observed_default_rate = summarize_metric(
        point.obs_dr,
        &rep_dr,
        jack.as_ref().map(|j| j.obs_dr.as_slice()),
        cl,
        method,
    )?;
    let psi = match point.psi {
        Some(p_pt) => Some(summarize_metric(
            p_pt,
            &rep_psi,
            jack.as_ref().map(|j| j.psi.as_slice()),
            cl,
            method,
        )?),
        None => None,
    };

    Ok(ScorecardBootstrapReport {
        auroc,
        gini,
        ks,
        brier,
        hosmer_lemeshow_chi2,
        observed_default_rate,
        psi,
        n_requested: config.n_replicates,
        n_valid,
        strategy: config.strategy,
        seed: config.seed,
    })
}
