//! Exact dynamic-programming optimal monotonic Weight-of-Evidence (WoE)
//! and Information Value (IV) binning.
//!
//! Reference: `docs/MATH_SPEC.md` §2; Siddiqi (2017) Ch. 6; Thomas, Crook & Edelman (2017).

use std::thread;

use crate::error::{CreditscoreError, Result};
use crate::linalg::{
    f64_to_ord_u64, kahan_sum, ord_u64_to_f64, stable_radix_sort_u64_u8_with_scratch, Matrix,
};

/// Monotonicity constraint on WoE across ordered numeric bins.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonotonicTrend {
    /// Evaluate both [`Increasing`](Self::Increasing) and [`Decreasing`](Self::Decreasing)
    /// exactly and choose the direction maximizing total IV.
    Auto,
    /// Non-decreasing (or strictly increasing) WoE across bins (equivalent to decreasing default rate under [`WoeConvention::GoodOverBad`]).
    Increasing,
    /// Non-increasing (or strictly decreasing) WoE across bins (equivalent to increasing default rate under [`WoeConvention::GoodOverBad`]).
    Decreasing,
    /// Unimodal concave WoE (increasing up to a single peak, then decreasing).
    Peak,
    /// Unimodal convex WoE (decreasing down to a single valley, then increasing).
    Valley,
    /// No monotonicity constraint (maximizes IV across arbitrary contiguous partitions).
    Unconstrained,
}

/// Sign convention for Weight of Evidence (WoE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WoeConvention {
    /// $\mathrm{WoE}_k = \ln(p_k^{(0)} / p_k^{(1)})$ (Siddiqi, 2017; higher WoE = lower risk).
    GoodOverBad,
    /// $\mathrm{WoE}_k = \ln(p_k^{(1)} / p_k^{(0)})$ (higher WoE = higher risk).
    BadOverGood,
}

/// Configuration for [`OptimalBinner`].
#[derive(Debug, Clone)]
pub struct BinningConfig {
    /// Minimum number of finite numeric bins $K_{\min} \ge 1$ (default `2`).
    pub min_bins: usize,
    /// Maximum number of finite numeric bins $K_{\max} \ge K_{\min}$ (default `6`).
    pub max_bins: usize,
    /// Minimum population fraction $\phi_{\min} \in [0, 1)$ per finite bin (default `0.05`).
    pub min_bin_size: f64,
    /// Minimum absolute observation count $n_{\min} \ge 1$ per finite bin (default `1`).
    pub min_bin_count: usize,
    /// Minimum non-event (good) count $g_{\min}$ per finite bin (default `1`).
    pub min_bin_goods: usize,
    /// Minimum event (bad) count $b_{\min}$ per finite bin (default `1`).
    pub min_bin_bads: usize,
    /// Maximum number of tie-aware atomic pre-bins $M_{\max}$ (`None` = exact all unique values; default `Some(64)`).
    pub max_prebins: Option<usize>,
    /// Requested monotonicity trend (default [`MonotonicTrend::Auto`]).
    pub monotonic_trend: MonotonicTrend,
    /// When `true` and `min_woe_gap == 0.0`, require strict inequality between adjacent bins (default `true`).
    pub strict_monotonic: bool,
    /// Minimum absolute WoE separation $\delta_{\min} \ge 0$ between adjacent bins (default `0.0`).
    pub min_woe_gap: f64,
    /// Minimum marginal IV gain $\gamma_{\min} \ge 0$ required to accept an extra bin (default `0.0`).
    pub min_iv_gain: f64,
    /// Additive Dirichlet smoothing $\alpha \ge 0$ (`0.0` = exact unsmoothed WoE; default `0.0`).
    pub smoothing_alpha: f64,
    /// WoE sign convention (default [`WoeConvention::GoodOverBad`]).
    pub woe_convention: WoeConvention,
    /// If `true`, unseen `NaN` values at transform time map to `WoE = 0.0` instead of returning an error (default `false`).
    pub missing_fallback_zero: bool,
    /// Worker thread count for parallel multi-feature fitting (`0` = available parallelism).
    pub n_threads: usize,
}

impl Default for BinningConfig {
    fn default() -> Self {
        Self {
            min_bins: 2,
            max_bins: 6,
            min_bin_size: 0.05,
            min_bin_count: 1,
            min_bin_goods: 1,
            min_bin_bads: 1,
            max_prebins: Some(64),
            monotonic_trend: MonotonicTrend::Auto,
            strict_monotonic: true,
            min_woe_gap: 0.0,
            min_iv_gain: 0.0,
            smoothing_alpha: 0.0,
            woe_convention: WoeConvention::GoodOverBad,
            missing_fallback_zero: false,
            n_threads: 0,
        }
    }
}

/// Summary statistics for a single fitted numeric or missing bin.
#[derive(Debug, Clone, PartialEq)]
pub struct BinStats {
    /// 0-based bin index (`0..K` for finite bins; `K` for missing bin if present).
    pub bin_index: usize,
    /// Exclusive lower bound $c_{k-1}$ (`f64::NEG_INFINITY` for first bin, `NaN` for missing bin).
    pub lower_bound: f64,
    /// Inclusive upper bound $c_k$ (`f64::INFINITY` for last bin, `NaN` for missing bin).
    pub upper_bound: f64,
    /// `true` if this bin captures missing (`NaN`) values.
    pub is_missing: bool,
    /// Total observations $n_k = g_k + b_k$.
    pub count: usize,
    /// Count of goods ($y = 0$).
    pub goods: usize,
    /// Count of bads ($y = 1$).
    pub bads: usize,
    /// Empirical event (default) rate $r_k = b_k / n_k$.
    pub event_rate: f64,
    /// Share of total goods $p_k^{(0)}(\alpha)$.
    pub good_share: f64,
    /// Share of total bads $p_k^{(1)}(\alpha)$.
    pub bad_share: f64,
    /// Weight of Evidence $\mathrm{WoE}_k$.
    pub woe: f64,
    /// Bin Information Value contribution $\mathrm{IV}_k \ge 0$.
    pub iv_contribution: f64,
}

/// Fitted optimal monotonic WoE binning specification for a single feature.
#[derive(Debug, Clone)]
pub struct BinningResult {
    /// Feature name.
    pub feature_name: String,
    /// Resolved monotonicity trend (e.g., [`MonotonicTrend::Auto`] resolves to `Increasing` or `Decreasing`).
    pub resolved_trend: MonotonicTrend,
    /// WoE sign convention applied.
    pub convention: WoeConvention,
    /// Sorted interior split thresholds $c_1 < \dots < c_{K-1}$ defining intervals $(-\infty, c_1], \dots, (c_{K-1}, +\infty)$.
    pub cutpoints: Vec<f64>,
    /// Ordered finite numeric bins (length $K = \text{cutpoints.len()} + 1$).
    pub bins: Vec<BinStats>,
    /// Separate statistics for missing (`NaN`) observations, if any occurred during training.
    pub missing_bin: Option<BinStats>,
    /// Total Information Value across all finite bins (plus missing bin if present).
    pub total_iv: f64,
    /// Total training observations $N$.
    pub n_obs: usize,
    /// Total training goods $N_0$.
    pub n_goods: usize,
    /// Total training bads $N_1$.
    pub n_bads: usize,
    /// Number of atomic pre-bins $M$ solved by the dynamic program.
    pub n_prebins: usize,
    /// Whether unseen `NaN` values fall back to `WoE = 0.0`.
    pub missing_fallback_zero: bool,
}

/// Fast branchless cutpoint index lookup for small bin tables (`len <= 8`),
/// falling back to binary search for larger cutpoint arrays.
#[inline(always)]
pub(crate) fn locate_cutpoint(cutpoints: &[f64], v: f64) -> usize {
    if cutpoints.len() <= 8 {
        let mut idx = 0usize;
        for &c in cutpoints {
            idx += usize::from(v > c);
        }
        idx
    } else {
        cutpoints.partition_point(|&c| v > c)
    }
}

impl BinningResult {
    /// Assign a raw numeric observation `x` to its bin index (`None` if `x` is `NaN`).
    pub fn assign_finite_bin(&self, x: f64) -> Option<usize> {
        if x.is_nan() {
            return None;
        }
        Some(locate_cutpoint(&self.cutpoints, x))
    }

    /// Transform a slice of raw feature values into their WoE-encoded values.
    pub fn transform(&self, values: &[f64]) -> Result<Vec<f64>> {
        if self.bins.is_empty() {
            return Err(CreditscoreError::EmptyInput {
                context: format!("BinningResult::transform({})", self.feature_name),
            });
        }
        let mut out = Vec::with_capacity(values.len());
        for (idx, &v) in values.iter().enumerate() {
            if v.is_nan() {
                if let Some(ref mb) = self.missing_bin {
                    out.push(mb.woe);
                } else if self.missing_fallback_zero {
                    out.push(0.0);
                } else {
                    return Err(CreditscoreError::UnseenMissingValue {
                        feature: self.feature_name.clone(),
                    });
                }
            } else if v.is_infinite() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!(
                        "BinningResult::transform({}) at row {idx}",
                        self.feature_name
                    ),
                });
            } else {
                let bin_idx = locate_cutpoint(&self.cutpoints, v);
                out.push(self.bins[bin_idx].woe);
            }
        }
        Ok(out)
    }
}

/// Internal atomic pre-bin representation.
#[derive(Debug, Clone, Copy)]
struct PreBin {
    u_min: f64,
    u_max: f64,
    goods: usize,
    bads: usize,
}

/// Precomputed prefix-sum structure over $M$ atomic pre-bins.
struct PrefixTable {
    prebins: Vec<PreBin>,
    pref_g: Vec<usize>,
    pref_b: Vec<usize>,
    pref_n: Vec<usize>,
    total_goods: usize,
    total_bads: usize,
    miss_goods: usize,
    miss_bads: usize,
    min_n: usize,
    min_g: usize,
    min_b: usize,
    alpha: f64,
    sign: f64,
}

impl PrefixTable {
    fn m(&self) -> usize {
        self.prebins.len()
    }

    #[inline]
    fn counts(&self, i: usize, j: usize) -> (usize, usize, usize) {
        (
            self.pref_g[j] - self.pref_g[i],
            self.pref_b[j] - self.pref_b[i],
            self.pref_n[j] - self.pref_n[i],
        )
    }

    #[inline]
    fn is_feasible(&self, i: usize, j: usize) -> bool {
        let (g, b, n) = self.counts(i, j);
        if n < self.min_n || g < self.min_g || b < self.min_b {
            return false;
        }
        if self.alpha == 0.0 && (g == 0 || b == 0) {
            return false;
        }
        true
    }

    #[inline]
    fn bin_woe_iv(&self, g: usize, b: usize, k_tot: usize) -> (f64, f64, f64, f64) {
        let denom_g = (self.total_goods as f64) + (k_tot as f64) * self.alpha;
        let denom_b = (self.total_bads as f64) + (k_tot as f64) * self.alpha;
        let p0 = (g as f64 + self.alpha) / denom_g;
        let p1 = (b as f64 + self.alpha) / denom_b;
        let ln_ratio = (p0 / p1).ln();
        let woe = self.sign * ln_ratio;
        let iv = ((p0 - p1) * ln_ratio).max(0.0);
        (p0, p1, woe, iv)
    }

    #[inline]
    fn missing_iv(&self, k_tot: usize) -> f64 {
        let miss_n = self.miss_goods + self.miss_bads;
        if miss_n == 0 {
            return 0.0;
        }
        if self.alpha == 0.0 && (self.miss_goods == 0 || self.miss_bads == 0) {
            return 0.0;
        }
        let (_, _, _, iv) = self.bin_woe_iv(self.miss_goods, self.miss_bads, k_tot);
        iv
    }
}

/// Candidate partition returned by a single-direction DP solve.
#[derive(Debug, Clone)]
struct DpPartition {
    /// Boundary indices `0 = s_0 < s_1 < ... < s_K = M`.
    boundaries: Vec<usize>,
    /// Total IV (finite bins + missing bin if present).
    total_iv: f64,
}

#[derive(Debug, Clone, Copy)]
struct PredEntry {
    woe: f64,
    val: f64,
    h: usize,
    prev_phase: u8,
}

/// Populate reusable prefix-max workspace buffers over sorted predecessor entries (zero allocations).
#[inline]
fn build_prefix_max_into(
    entries: &[PredEntry],
    pref_val: &mut Vec<f64>,
    pref_h: &mut Vec<usize>,
    pref_phase: &mut Vec<u8>,
) {
    pref_val.clear();
    pref_h.clear();
    pref_phase.clear();
    let mut best_val = f64::NEG_INFINITY;
    let mut best_h = 0usize;
    let mut best_phase = 0u8;
    for e in entries {
        if e.val > best_val {
            best_val = e.val;
            best_h = e.h;
            best_phase = e.prev_phase;
        }
        pref_val.push(best_val);
        pref_h.push(best_h);
        pref_phase.push(best_phase);
    }
}

/// Exact DP solver for `Unconstrained` trend for a fixed denominator `k_tot` up to `k_target`.
/// Returns `best_by_k[k]` for `1 <= k <= k_target`.
fn solve_unconstrained(
    tbl: &PrefixTable,
    k_target: usize,
    k_tot_for_denom: usize,
) -> Vec<Option<DpPartition>> {
    let m = tbl.m();
    let k_max = k_target.min(m);
    let mut out = vec![None; k_target + 1];
    if k_max == 0 {
        return out;
    }

    let stride = m + 1;
    let mut prev_layer = vec![f64::NEG_INFINITY; stride];
    let mut curr_layer = vec![f64::NEG_INFINITY; stride];
    let mut back = vec![u32::MAX; (k_max + 1) * stride];

    // k = 1
    for j in 1..=m {
        if tbl.is_feasible(0, j) {
            let (g, b, _) = tbl.counts(0, j);
            let (_, _, _, iv) = tbl.bin_woe_iv(g, b, k_tot_for_denom);
            prev_layer[j] = iv;
            back[stride + j] = 0;
        }
    }
    if prev_layer[m].is_finite() {
        out[1] = Some(DpPartition {
            boundaries: vec![0, m],
            total_iv: prev_layer[m] + tbl.missing_iv(k_tot_for_denom),
        });
    }

    // k = 2..=k_max
    for k in 2..=k_max {
        curr_layer.fill(f64::NEG_INFINITY);
        for j in k..=m {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_i = u32::MAX;
            for (i, &pv) in prev_layer.iter().enumerate().take(j).skip(k - 1) {
                if !pv.is_finite() || !tbl.is_feasible(i, j) {
                    continue;
                }
                let (g, b, _) = tbl.counts(i, j);
                let (_, _, _, iv) = tbl.bin_woe_iv(g, b, k_tot_for_denom);
                let cand = pv + iv;
                if cand > best_v {
                    best_v = cand;
                    best_i = i as u32;
                }
            }
            curr_layer[j] = best_v;
            back[k * stride + j] = best_i;
        }
        if curr_layer[m].is_finite() {
            let mut bounds = vec![0usize; k + 1];
            bounds[k] = m;
            let mut cur = m;
            for step in (1..=k).rev() {
                let p = back[step * stride + cur] as usize;
                bounds[step - 1] = p;
                cur = p;
            }
            out[k] = Some(DpPartition {
                boundaries: bounds,
                total_iv: curr_layer[m] + tbl.missing_iv(k_tot_for_denom),
            });
        }
        std::mem::swap(&mut prev_layer, &mut curr_layer);
    }

    out
}

/// Exact $O(K M^2 \log M)$ DP solver for `Increasing` (`ascending = true`) or `Decreasing` (`ascending = false`).
fn solve_monotone(
    tbl: &PrefixTable,
    k_target: usize,
    k_tot_for_denom: usize,
    ascending: bool,
    strict: bool,
    min_woe_gap: f64,
) -> Vec<Option<DpPartition>> {
    let m = tbl.m();
    let k_max = k_target.min(m);
    let mut out = vec![None; k_target + 1];
    if k_max == 0 {
        return out;
    }

    let s = m + 1;
    // Precompute feasibility, WoE, and IV for all pairs (i, j) with 0 <= i < j <= m.
    let mut feas = vec![false; s * s];
    let mut woe_mat = vec![0.0_f64; s * s];
    let mut iv_mat = vec![0.0_f64; s * s];
    for i in 0..m {
        for j in (i + 1)..=m {
            if tbl.is_feasible(i, j) {
                let (g, b, _) = tbl.counts(i, j);
                let (_, _, w, iv) = tbl.bin_woe_iv(g, b, k_tot_for_denom);
                let idx = i * s + j;
                feas[idx] = true;
                woe_mat[idx] = w;
                iv_mat[idx] = iv;
            }
        }
    }

    let mut prev_v = vec![f64::NEG_INFINITY; s * s];
    let mut curr_v = vec![f64::NEG_INFINITY; s * s];
    // Backpointer back[(k, i, j)] = h (penultimate predecessor before i).
    let layer_sz = s * s;
    let mut back = vec![u32::MAX; (k_max + 1) * layer_sz];

    // k = 1: only i = 0 is valid.
    for j in 1..=m {
        if feas[j] {
            prev_v[j] = iv_mat[j];
            back[layer_sz + j] = 0;
        }
    }
    if prev_v[m].is_finite() {
        out[1] = Some(DpPartition {
            boundaries: vec![0, m],
            total_iv: prev_v[m] + tbl.missing_iv(k_tot_for_denom),
        });
    }

    let use_strict = strict && min_woe_gap == 0.0;
    let mut preds = Vec::with_capacity(m);
    let mut pref_val = Vec::with_capacity(m);
    let mut pref_h = Vec::with_capacity(m);
    let mut pref_dummy_phase = Vec::with_capacity(m);

    for k in 2..=k_max {
        curr_v.fill(f64::NEG_INFINITY);

        for i in (k - 1)..m {
            preds.clear();
            let h_start = if k == 2 { 0 } else { k - 2 };
            for h in h_start..i {
                let pv = prev_v[h * s + i];
                if pv.is_finite() {
                    preds.push(PredEntry {
                        woe: woe_mat[h * s + i],
                        val: pv,
                        h,
                        prev_phase: 0,
                    });
                }
            }
            if preds.is_empty() {
                continue;
            }

            if ascending {
                preds.sort_unstable_by(|a, b| {
                    a.woe
                        .total_cmp(&b.woe)
                        .then_with(|| b.val.total_cmp(&a.val))
                        .then_with(|| a.h.cmp(&b.h))
                });
            } else {
                preds.sort_unstable_by(|a, b| {
                    b.woe
                        .total_cmp(&a.woe)
                        .then_with(|| b.val.total_cmp(&a.val))
                        .then_with(|| a.h.cmp(&b.h))
                });
            }
            build_prefix_max_into(&preds, &mut pref_val, &mut pref_h, &mut pref_dummy_phase);

            for j in (i + 1)..=m {
                let ij = i * s + j;
                if !feas[ij] {
                    continue;
                }
                let w_curr = woe_mat[ij];
                let count_ok = if ascending {
                    if use_strict {
                        preds.partition_point(|e| e.woe < w_curr)
                    } else {
                        preds.partition_point(|e| w_curr - e.woe >= min_woe_gap)
                    }
                } else if use_strict {
                    preds.partition_point(|e| e.woe > w_curr)
                } else {
                    preds.partition_point(|e| e.woe - w_curr >= min_woe_gap)
                };

                if count_ok > 0 {
                    let best_idx = count_ok - 1;
                    curr_v[ij] = iv_mat[ij] + pref_val[best_idx];
                    back[k * layer_sz + ij] = pref_h[best_idx] as u32;
                }
            }
        }

        // Extract best partition ending at j = m for this k.
        let mut best_val = f64::NEG_INFINITY;
        let mut best_i = usize::MAX;
        for i in (k - 1)..m {
            let v = curr_v[i * s + m];
            if v > best_val {
                best_val = v;
                best_i = i;
            }
        }
        if best_val.is_finite() {
            let mut bounds = vec![0usize; k + 1];
            bounds[k] = m;
            bounds[k - 1] = best_i;
            let mut cur_j = m;
            let mut cur_i = best_i;
            for step in (2..=k).rev() {
                let h = back[step * layer_sz + cur_i * s + cur_j] as usize;
                bounds[step - 2] = h;
                cur_j = cur_i;
                cur_i = h;
            }
            out[k] = Some(DpPartition {
                boundaries: bounds,
                total_iv: best_val + tbl.missing_iv(k_tot_for_denom),
            });
        }

        std::mem::swap(&mut prev_v, &mut curr_v);
    }

    out
}

/// Exact $O(K M^2 \log M)$ DP solver for unimodal `Peak` (`is_peak = true`) or `Valley` (`is_peak = false`).
/// Phase `0` = pre-extremum leg (ascending for Peak, descending for Valley).
/// Phase `1` = post-extremum leg (descending for Peak, ascending for Valley); at most one `0 -> 1` transition.
fn solve_unimodal(
    tbl: &PrefixTable,
    k_target: usize,
    k_tot_for_denom: usize,
    is_peak: bool,
    strict: bool,
    min_woe_gap: f64,
) -> Vec<Option<DpPartition>> {
    let m = tbl.m();
    let k_max = k_target.min(m);
    let mut out = vec![None; k_target + 1];
    if k_max == 0 {
        return out;
    }

    let s = m + 1;
    let layer_sz = s * s;
    let mut feas = vec![false; layer_sz];
    let mut woe_mat = vec![0.0_f64; layer_sz];
    let mut iv_mat = vec![0.0_f64; layer_sz];
    for i in 0..m {
        for j in (i + 1)..=m {
            if tbl.is_feasible(i, j) {
                let (g, b, _) = tbl.counts(i, j);
                let (_, _, w, iv) = tbl.bin_woe_iv(g, b, k_tot_for_denom);
                let idx = i * s + j;
                feas[idx] = true;
                woe_mat[idx] = w;
                iv_mat[idx] = iv;
            }
        }
    }

    let mut prev_v0 = vec![f64::NEG_INFINITY; layer_sz];
    let mut prev_v1 = vec![f64::NEG_INFINITY; layer_sz];
    let mut curr_v0 = vec![f64::NEG_INFINITY; layer_sz];
    let mut curr_v1 = vec![f64::NEG_INFINITY; layer_sz];

    let mut back_h0 = vec![u32::MAX; (k_max + 1) * layer_sz];
    let mut back_h1 = vec![u32::MAX; (k_max + 1) * layer_sz];
    let mut back_p1 = vec![0u8; (k_max + 1) * layer_sz];

    // k = 1 starts in phase 0.
    for j in 1..=m {
        if feas[j] {
            prev_v0[j] = iv_mat[j];
            back_h0[layer_sz + j] = 0;
        }
    }
    if prev_v0[m].is_finite() {
        out[1] = Some(DpPartition {
            boundaries: vec![0, m],
            total_iv: prev_v0[m] + tbl.missing_iv(k_tot_for_denom),
        });
    }

    let use_strict = strict && min_woe_gap == 0.0;
    let phase0_asc = is_peak;
    let phase1_asc = !is_peak;
    let mut preds0 = Vec::with_capacity(m);
    let mut preds1 = Vec::with_capacity(m);
    let mut pref_val0 = Vec::with_capacity(m);
    let mut pref_h0 = Vec::with_capacity(m);
    let mut pref_p0 = Vec::with_capacity(m);
    let mut pref_val1 = Vec::with_capacity(m);
    let mut pref_h1 = Vec::with_capacity(m);
    let mut pref_p1 = Vec::with_capacity(m);

    for k in 2..=k_max {
        curr_v0.fill(f64::NEG_INFINITY);
        curr_v1.fill(f64::NEG_INFINITY);

        for i in (k - 1)..m {
            preds0.clear();
            preds1.clear();
            let h_start = if k == 2 { 0 } else { k - 2 };
            for h in h_start..i {
                let hi = h * s + i;
                let v0 = prev_v0[hi];
                let v1 = prev_v1[hi];
                let w = woe_mat[hi];
                if v0.is_finite() {
                    preds0.push(PredEntry {
                        woe: w,
                        val: v0,
                        h,
                        prev_phase: 0,
                    });
                }
                if v0.is_finite() || v1.is_finite() {
                    let (best_val, best_p) = if v1 > v0 { (v1, 1u8) } else { (v0, 0u8) };
                    preds1.push(PredEntry {
                        woe: w,
                        val: best_val,
                        h,
                        prev_phase: best_p,
                    });
                }
            }

            // Update phase 0 (stays in phase 0 with direction `phase0_asc`).
            if !preds0.is_empty() {
                if phase0_asc {
                    preds0.sort_unstable_by(|a, b| {
                        a.woe
                            .total_cmp(&b.woe)
                            .then_with(|| b.val.total_cmp(&a.val))
                            .then_with(|| a.h.cmp(&b.h))
                    });
                } else {
                    preds0.sort_unstable_by(|a, b| {
                        b.woe
                            .total_cmp(&a.woe)
                            .then_with(|| b.val.total_cmp(&a.val))
                            .then_with(|| a.h.cmp(&b.h))
                    });
                }
                build_prefix_max_into(&preds0, &mut pref_val0, &mut pref_h0, &mut pref_p0);
                for j in (i + 1)..=m {
                    let ij = i * s + j;
                    if !feas[ij] {
                        continue;
                    }
                    let w_curr = woe_mat[ij];
                    let cnt = if phase0_asc {
                        if use_strict {
                            preds0.partition_point(|e| e.woe < w_curr)
                        } else {
                            preds0.partition_point(|e| w_curr - e.woe >= min_woe_gap)
                        }
                    } else if use_strict {
                        preds0.partition_point(|e| e.woe > w_curr)
                    } else {
                        preds0.partition_point(|e| e.woe - w_curr >= min_woe_gap)
                    };
                    if cnt > 0 {
                        let idx = cnt - 1;
                        curr_v0[ij] = iv_mat[ij] + pref_val0[idx];
                        back_h0[k * layer_sz + ij] = pref_h0[idx] as u32;
                    }
                }
            }

            // Update phase 1 (from phase 0 or phase 1 with direction `phase1_asc`).
            if !preds1.is_empty() {
                if phase1_asc {
                    preds1.sort_unstable_by(|a, b| {
                        a.woe
                            .total_cmp(&b.woe)
                            .then_with(|| b.val.total_cmp(&a.val))
                            .then_with(|| a.h.cmp(&b.h))
                    });
                } else {
                    preds1.sort_unstable_by(|a, b| {
                        b.woe
                            .total_cmp(&a.woe)
                            .then_with(|| b.val.total_cmp(&a.val))
                            .then_with(|| a.h.cmp(&b.h))
                    });
                }
                build_prefix_max_into(&preds1, &mut pref_val1, &mut pref_h1, &mut pref_p1);
                for j in (i + 1)..=m {
                    let ij = i * s + j;
                    if !feas[ij] {
                        continue;
                    }
                    let w_curr = woe_mat[ij];
                    let cnt = if phase1_asc {
                        if use_strict {
                            preds1.partition_point(|e| e.woe < w_curr)
                        } else {
                            preds1.partition_point(|e| w_curr - e.woe >= min_woe_gap)
                        }
                    } else if use_strict {
                        preds1.partition_point(|e| e.woe > w_curr)
                    } else {
                        preds1.partition_point(|e| e.woe - w_curr >= min_woe_gap)
                    };
                    if cnt > 0 {
                        let idx = cnt - 1;
                        curr_v1[ij] = iv_mat[ij] + pref_val1[idx];
                        back_h1[k * layer_sz + ij] = pref_h1[idx] as u32;
                        back_p1[k * layer_sz + ij] = pref_p1[idx];
                    }
                }
            }
        }

        // Extract best ending at j = m across both phases.
        let mut best_val = f64::NEG_INFINITY;
        let mut best_i = usize::MAX;
        let mut best_phase = 0u8;
        for i in (k - 1)..m {
            let im = i * s + m;
            if curr_v0[im] > best_val {
                best_val = curr_v0[im];
                best_i = i;
                best_phase = 0;
            }
            if curr_v1[im] > best_val {
                best_val = curr_v1[im];
                best_i = i;
                best_phase = 1;
            }
        }

        if best_val.is_finite() {
            let mut bounds = vec![0usize; k + 1];
            bounds[k] = m;
            bounds[k - 1] = best_i;
            let mut cur_j = m;
            let mut cur_i = best_i;
            let mut cur_phase = best_phase;
            for step in (2..=k).rev() {
                let offset = step * layer_sz + cur_i * s + cur_j;
                let (h, next_phase) = if cur_phase == 0 {
                    (back_h0[offset] as usize, 0u8)
                } else {
                    (back_h1[offset] as usize, back_p1[offset])
                };
                bounds[step - 2] = h;
                cur_j = cur_i;
                cur_i = h;
                cur_phase = next_phase;
            }
            out[k] = Some(DpPartition {
                boundaries: bounds,
                total_iv: best_val + tbl.missing_iv(k_tot_for_denom),
            });
        }

        std::mem::swap(&mut prev_v0, &mut curr_v0);
        std::mem::swap(&mut prev_v1, &mut curr_v1);
    }

    out
}

/// Concrete (non-`Auto`) monotonicity trend passed to [`solve_trend_range`],
/// making invalid `Auto` dispatch unrepresentable without `unreachable!()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcreteTrend {
    Increasing,
    Decreasing,
    Peak,
    Valley,
    Unconstrained,
}

impl ConcreteTrend {
    const fn to_monotonic_trend(self) -> MonotonicTrend {
        match self {
            Self::Increasing => MonotonicTrend::Increasing,
            Self::Decreasing => MonotonicTrend::Decreasing,
            Self::Peak => MonotonicTrend::Peak,
            Self::Valley => MonotonicTrend::Valley,
            Self::Unconstrained => MonotonicTrend::Unconstrained,
        }
    }
}

/// Select the optimal partition across `k in [min_bins, max_bins]` for a single concrete trend.
fn solve_trend_range(
    tbl: &PrefixTable,
    trend: ConcreteTrend,
    config: &BinningConfig,
) -> Option<DpPartition> {
    let has_missing = tbl.miss_goods + tbl.miss_bads > 0;
    let k_lo = config.min_bins;
    let k_hi = config.max_bins.min(tbl.m());
    if k_lo > k_hi {
        return None;
    }

    let mut candidates: Vec<Option<DpPartition>> = vec![None; k_hi + 1];

    if tbl.alpha == 0.0 {
        // Denominators are independent of K; a single DP pass yields all K in [1, k_hi].
        let k_tot_dummy = k_hi + usize::from(has_missing);
        let all_k = match trend {
            ConcreteTrend::Unconstrained => solve_unconstrained(tbl, k_hi, k_tot_dummy),
            ConcreteTrend::Increasing => solve_monotone(
                tbl,
                k_hi,
                k_tot_dummy,
                true,
                config.strict_monotonic,
                config.min_woe_gap,
            ),
            ConcreteTrend::Decreasing => solve_monotone(
                tbl,
                k_hi,
                k_tot_dummy,
                false,
                config.strict_monotonic,
                config.min_woe_gap,
            ),
            ConcreteTrend::Peak => solve_unimodal(
                tbl,
                k_hi,
                k_tot_dummy,
                true,
                config.strict_monotonic,
                config.min_woe_gap,
            ),
            ConcreteTrend::Valley => solve_unimodal(
                tbl,
                k_hi,
                k_tot_dummy,
                false,
                config.strict_monotonic,
                config.min_woe_gap,
            ),
        };
        candidates[k_lo..=k_hi].clone_from_slice(&all_k[k_lo..=k_hi]);
    } else {
        // Per-K Dirichlet smoothing denominators for exact global optimality.
        for (k, slot) in candidates.iter_mut().enumerate().take(k_hi + 1).skip(k_lo) {
            let k_tot = k + usize::from(has_missing);
            let sol_k = match trend {
                ConcreteTrend::Unconstrained => solve_unconstrained(tbl, k, k_tot),
                ConcreteTrend::Increasing => solve_monotone(
                    tbl,
                    k,
                    k_tot,
                    true,
                    config.strict_monotonic,
                    config.min_woe_gap,
                ),
                ConcreteTrend::Decreasing => solve_monotone(
                    tbl,
                    k,
                    k_tot,
                    false,
                    config.strict_monotonic,
                    config.min_woe_gap,
                ),
                ConcreteTrend::Peak => solve_unimodal(
                    tbl,
                    k,
                    k_tot,
                    true,
                    config.strict_monotonic,
                    config.min_woe_gap,
                ),
                ConcreteTrend::Valley => solve_unimodal(
                    tbl,
                    k,
                    k_tot,
                    false,
                    config.strict_monotonic,
                    config.min_woe_gap,
                ),
            };
            *slot = sol_k[k].clone();
        }
    }

    // Optimal K selection honoring `min_iv_gain`.
    let mut best: Option<DpPartition> = None;
    for cand in candidates.into_iter().skip(k_lo).flatten() {
        match best {
            None => best = Some(cand),
            Some(ref cur) => {
                if config.min_iv_gain > 0.0 {
                    if cand.total_iv - cur.total_iv >= config.min_iv_gain {
                        best = Some(cand);
                    }
                } else if cand.total_iv > cur.total_iv + 1e-15 {
                    best = Some(cand);
                }
            }
        }
    }
    best
}

/// Compute overflow-safe midpoint cutpoint between pre-bin `j_left` (0-based) and `j_left + 1`.
fn midpoint_cutpoint(u_max_left: f64, u_min_right: f64) -> f64 {
    let diff = u_min_right - u_max_left;
    let mid = if diff.is_finite() {
        u_max_left + 0.5 * diff
    } else {
        0.5 * u_max_left + 0.5 * u_min_right
    };
    if mid > u_max_left && mid < u_min_right {
        mid
    } else {
        u_max_left
    }
}

/// Sample covariance sign $\sum (x_i - \bar{x})(y_i - \bar{y})$ computed directly over unique pre-bins
/// (zero allocations, independent of tie order).
fn finite_cov_sign_unique(unique_bins: &[PreBin], n_fin: usize, fin_bads: usize) -> f64 {
    if unique_bins.is_empty() || n_fin == 0 {
        return 0.0;
    }
    let nf = n_fin as f64;
    let mut sum_x = 0.0_f64;
    let mut comp_x = 0.0_f64;
    for ub in unique_bins {
        let nu = (ub.goods + ub.bads) as f64;
        let term = nu * ub.u_min;
        let t = sum_x + term;
        if sum_x.abs() >= term.abs() {
            comp_x += (sum_x - t) + term;
        } else {
            comp_x += (term - t) + sum_x;
        }
        sum_x = t;
    }
    let mean_x = (sum_x + comp_x) / nf;
    let mean_y = (fin_bads as f64) / nf;

    let mut cov_s = 0.0_f64;
    let mut cov_c = 0.0_f64;
    for ub in unique_bins {
        let nu = (ub.goods + ub.bads) as f64;
        let term = (ub.u_min - mean_x) * ((ub.bads as f64) - nu * mean_y);
        let t = cov_s + term;
        if cov_s.abs() >= term.abs() {
            cov_c += (cov_s - t) + term;
        } else {
            cov_c += (term - t) + cov_s;
        }
        cov_s = t;
    }
    cov_s + cov_c
}

/// Reusable per-worker scratch workspace for zero-allocation feature fitting in `fit_all`.
struct BinningWorkspace {
    finite_keys: Vec<u64>,
    finite_ys: Vec<u8>,
    keys_buf: Vec<u64>,
    tags_buf: Vec<u8>,
    unique_bins: Vec<PreBin>,
}

impl BinningWorkspace {
    fn with_capacity(n: usize) -> Self {
        Self {
            finite_keys: Vec::with_capacity(n),
            finite_ys: Vec::with_capacity(n),
            keys_buf: Vec::with_capacity(n),
            tags_buf: Vec::with_capacity(n),
            unique_bins: Vec::new(),
        }
    }
}

/// Exact dynamic-programming optimal monotonic WoE/IV binner.
#[derive(Debug, Clone)]
pub struct OptimalBinner {
    config: BinningConfig,
}

impl OptimalBinner {
    /// Construct a new [`OptimalBinner`] after validating configuration constraints.
    pub fn new(config: BinningConfig) -> Result<Self> {
        if config.min_bins == 0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "min_bins".to_string(),
                detail: "must be >= 1".to_string(),
            });
        }
        if config.max_bins < config.min_bins {
            return Err(CreditscoreError::InvalidParameter {
                name: "max_bins".to_string(),
                detail: format!(
                    "max_bins ({}) must be >= min_bins ({})",
                    config.max_bins, config.min_bins
                ),
            });
        }
        if !config.min_bin_size.is_finite()
            || config.min_bin_size < 0.0
            || config.min_bin_size >= 1.0
        {
            return Err(CreditscoreError::InvalidParameter {
                name: "min_bin_size".to_string(),
                detail: "must be finite and in [0.0, 1.0)".to_string(),
            });
        }
        if !config.smoothing_alpha.is_finite() || config.smoothing_alpha < 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "smoothing_alpha".to_string(),
                detail: "must be finite and >= 0.0".to_string(),
            });
        }
        if !config.min_woe_gap.is_finite() || config.min_woe_gap < 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "min_woe_gap".to_string(),
                detail: "must be finite and >= 0.0".to_string(),
            });
        }
        if !config.min_iv_gain.is_finite() || config.min_iv_gain < 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "min_iv_gain".to_string(),
                detail: "must be finite and >= 0.0".to_string(),
            });
        }
        if let Some(0) = config.max_prebins {
            return Err(CreditscoreError::InvalidParameter {
                name: "max_prebins".to_string(),
                detail: "when Some, must be >= 1".to_string(),
            });
        }
        Ok(Self { config })
    }

    /// Borrow the active [`BinningConfig`].
    pub fn config(&self) -> &BinningConfig {
        &self.config
    }

    /// Fit exact optimal monotonic WoE binning for a single feature vector `x` and binary targets `y`.
    pub fn fit(&self, feature_name: &str, x: &[f64], y: &[u8]) -> Result<BinningResult> {
        let mut ws = BinningWorkspace::with_capacity(x.len());
        self.fit_strided_with_workspace(feature_name, x, 1, 0, x.len(), y, &mut ws)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_strided_with_workspace(
        &self,
        feature_name: &str,
        data: &[f64],
        stride: usize,
        col_offset: usize,
        n_rows: usize,
        y: &[u8],
        ws: &mut BinningWorkspace,
    ) -> Result<BinningResult> {
        if n_rows == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: format!("OptimalBinner::fit({feature_name})"),
            });
        }
        if n_rows != y.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature `{feature_name}` length {n_rows} != target length {}",
                    y.len()
                ),
            });
        }

        let mut total_goods = 0usize;
        let mut total_bads = 0usize;
        let mut miss_goods = 0usize;
        let mut miss_bads = 0usize;
        ws.finite_keys.clear();
        ws.finite_ys.clear();

        if stride == 1 && col_offset == 0 {
            for (i, (&xi, &yi)) in data[..n_rows].iter().zip(y.iter()).enumerate() {
                if yi > 1 {
                    return Err(CreditscoreError::DegenerateTarget {
                        detail: format!("target[{i}] = {yi} is outside {{0, 1}}"),
                    });
                }
                if yi == 0 {
                    total_goods += 1;
                } else {
                    total_bads += 1;
                }
                if xi.is_nan() {
                    if yi == 0 {
                        miss_goods += 1;
                    } else {
                        miss_bads += 1;
                    }
                } else if xi.is_infinite() {
                    return Err(CreditscoreError::NonFiniteValue {
                        context: format!("OptimalBinner::fit({feature_name}) at row {i}"),
                    });
                } else {
                    ws.finite_keys.push(f64_to_ord_u64(xi));
                    ws.finite_ys.push(yi);
                }
            }
        } else {
            for (i, &yi) in y.iter().enumerate() {
                let xi = data[i * stride + col_offset];
                if yi > 1 {
                    return Err(CreditscoreError::DegenerateTarget {
                        detail: format!("target[{i}] = {yi} is outside {{0, 1}}"),
                    });
                }
                if yi == 0 {
                    total_goods += 1;
                } else {
                    total_bads += 1;
                }
                if xi.is_nan() {
                    if yi == 0 {
                        miss_goods += 1;
                    } else {
                        miss_bads += 1;
                    }
                } else if xi.is_infinite() {
                    return Err(CreditscoreError::NonFiniteValue {
                        context: format!("OptimalBinner::fit({feature_name}) at row {i}"),
                    });
                } else {
                    ws.finite_keys.push(f64_to_ord_u64(xi));
                    ws.finite_ys.push(yi);
                }
            }
        }

        if total_goods == 0 || total_bads == 0 {
            return Err(CreditscoreError::DegenerateTarget {
                detail: format!(
                    "feature `{feature_name}` requires both goods and bads (got goods={total_goods}, bads={total_bads})"
                ),
            });
        }

        let n_fin = ws.finite_keys.len();
        if n_fin == 0 {
            return Err(CreditscoreError::InfeasibleBinning {
                feature: feature_name.to_string(),
                reason: "all observations are NaN; no finite numeric bins possible".to_string(),
            });
        }

        // Step 1: O(N) single-pass-histogram radix-sort using reusable worker scratch buffers.
        stable_radix_sort_u64_u8_with_scratch(
            &mut ws.finite_keys,
            &mut ws.finite_ys,
            &mut ws.keys_buf,
            &mut ws.tags_buf,
        );

        ws.unique_bins.clear();
        let mut idx = 0usize;
        while idx < n_fin {
            let k = ws.finite_keys[idx];
            let mut g_cnt = 0usize;
            let mut b_cnt = 0usize;
            while idx < n_fin && ws.finite_keys[idx] == k {
                if ws.finite_ys[idx] == 0 {
                    g_cnt += 1;
                } else {
                    b_cnt += 1;
                }
                idx += 1;
            }
            let xv = ord_u64_to_f64(k);
            ws.unique_bins.push(PreBin {
                u_min: xv,
                u_max: xv,
                goods: g_cnt,
                bads: b_cnt,
            });
        }

        let fin_bads = total_bads - miss_bads;
        let lazy_cov_xy = finite_cov_sign_unique(&ws.unique_bins, n_fin, fin_bads);

        // Step 2: Tie-aware quantile pre-binning if unique support exceeds max_prebins.
        let prebins: Vec<PreBin> = match self.config.max_prebins {
            Some(m_max) if ws.unique_bins.len() > m_max => {
                let mut merged = Vec::with_capacity(m_max);
                let mut m_idx = 1usize;
                let mut cum_n = 0usize;
                let mut cur: Option<PreBin> = None;

                for (u_idx, ub) in ws.unique_bins.iter().enumerate() {
                    let u_n = ub.goods + ub.bads;
                    cum_n += u_n;
                    match cur {
                        None => cur = Some(*ub),
                        Some(ref mut c) => {
                            c.u_max = ub.u_max;
                            c.goods += ub.goods;
                            c.bads += ub.bads;
                        }
                    }

                    let is_last = u_idx + 1 == ws.unique_bins.len();
                    if !is_last && m_idx < m_max {
                        let threshold = (m_idx * n_fin).div_ceil(m_max);
                        if cum_n >= threshold {
                            if let Some(finished) = cur.take() {
                                merged.push(finished);
                            }
                            while m_idx < m_max && cum_n >= (m_idx * n_fin).div_ceil(m_max) {
                                m_idx += 1;
                            }
                        }
                    }
                }
                if let Some(finished) = cur.take() {
                    merged.push(finished);
                }
                merged
            }
            _ => ws.unique_bins.clone(),
        };

        let m = prebins.len();
        if m >= (u32::MAX as usize) {
            return Err(CreditscoreError::InvalidParameter {
                name: "max_prebins".to_string(),
                detail: format!("pre-bin count {m} exceeds u32 backpointer capacity"),
            });
        }
        let s_dim = m + 1;
        let k_hi_chk = self.config.max_bins.min(m);
        if s_dim
            .checked_mul(s_dim)
            .and_then(|sz| sz.checked_mul(k_hi_chk + 1))
            .is_none()
        {
            return Err(CreditscoreError::InvalidParameter {
                name: "max_prebins".to_string(),
                detail: format!(
                    "DP table size for m={m}, max_bins={k_hi_chk} overflows address space; set max_prebins"
                ),
            });
        }
        let mut pref_g = vec![0usize; m + 1];
        let mut pref_b = vec![0usize; m + 1];
        let mut pref_n = vec![0usize; m + 1];
        for (idx, pb) in prebins.iter().enumerate() {
            pref_g[idx + 1] = pref_g[idx] + pb.goods;
            pref_b[idx + 1] = pref_b[idx] + pb.bads;
            pref_n[idx + 1] = pref_n[idx] + pb.goods + pb.bads;
        }

        let min_size_count = (self.config.min_bin_size * (n_fin as f64)).ceil() as usize;
        let min_n = self.config.min_bin_count.max(min_size_count).max(1);
        let sign = match self.config.woe_convention {
            WoeConvention::GoodOverBad => 1.0,
            WoeConvention::BadOverGood => -1.0,
        };

        let tbl = PrefixTable {
            prebins,
            pref_g,
            pref_b,
            pref_n,
            total_goods,
            total_bads,
            miss_goods,
            miss_bads,
            min_n,
            min_g: self.config.min_bin_goods,
            min_b: self.config.min_bin_bads,
            alpha: self.config.smoothing_alpha,
            sign,
        };

        // Constant feature edge case: U == 1.
        if m == 1 && self.config.min_bins > 1 {
            return Err(CreditscoreError::InfeasibleBinning {
                feature: feature_name.to_string(),
                reason: format!(
                    "constant feature (1 unique value) cannot satisfy min_bins={}",
                    self.config.min_bins
                ),
            });
        }

        // Step 3: Solve exact DP under requested trend.
        let (resolved_trend, best_part) = match self.config.monotonic_trend {
            MonotonicTrend::Auto => {
                let sol_inc = solve_trend_range(&tbl, ConcreteTrend::Increasing, &self.config);
                let sol_dec = solve_trend_range(&tbl, ConcreteTrend::Decreasing, &self.config);
                match (sol_inc, sol_dec) {
                    (Some(inc), Some(dec)) => {
                        let diff = (dec.total_iv - inc.total_iv).abs();
                        if diff <= 1e-15 {
                            // Under GoodOverBad, positive Cov(x, y) => decreasing WoE.
                            let prefer_dec = match self.config.woe_convention {
                                WoeConvention::GoodOverBad => lazy_cov_xy >= 0.0,
                                WoeConvention::BadOverGood => lazy_cov_xy < 0.0,
                            };
                            if prefer_dec {
                                (MonotonicTrend::Decreasing, dec)
                            } else {
                                (MonotonicTrend::Increasing, inc)
                            }
                        } else if dec.total_iv > inc.total_iv {
                            (MonotonicTrend::Decreasing, dec)
                        } else {
                            (MonotonicTrend::Increasing, inc)
                        }
                    }
                    (Some(inc), None) => (MonotonicTrend::Increasing, inc),
                    (None, Some(dec)) => (MonotonicTrend::Decreasing, dec),
                    (None, None) => {
                        return Err(CreditscoreError::InfeasibleBinning {
                            feature: feature_name.to_string(),
                            reason: format!(
                                "no feasible monotonic partition in [{}..={}] bins with min_n={min_n}, min_g={}, min_b={}",
                                self.config.min_bins,
                                self.config.max_bins,
                                self.config.min_bin_goods,
                                self.config.min_bin_bads
                            ),
                        });
                    }
                }
            }
            concrete => {
                let ct = match concrete {
                    MonotonicTrend::Increasing => ConcreteTrend::Increasing,
                    MonotonicTrend::Decreasing => ConcreteTrend::Decreasing,
                    MonotonicTrend::Peak => ConcreteTrend::Peak,
                    MonotonicTrend::Valley => ConcreteTrend::Valley,
                    MonotonicTrend::Unconstrained => ConcreteTrend::Unconstrained,
                    MonotonicTrend::Auto => ConcreteTrend::Increasing,
                };
                match solve_trend_range(&tbl, ct, &self.config) {
                    Some(part) => (ct.to_monotonic_trend(), part),
                    None => {
                        return Err(CreditscoreError::InfeasibleBinning {
                            feature: feature_name.to_string(),
                            reason: format!(
                                "no feasible {concrete:?} partition in [{}..={}] bins with min_n={min_n}, min_g={}, min_b={}",
                                self.config.min_bins,
                                self.config.max_bins,
                                self.config.min_bin_goods,
                                self.config.min_bin_bads
                            ),
                        });
                    }
                }
            }
        };

        // Step 4: Construct cutpoints, BinStats, missing bin, and total IV.
        let k_bins = best_part.boundaries.len() - 1;
        let has_missing = miss_goods + miss_bads > 0;
        let k_tot = k_bins + usize::from(has_missing);

        let mut cutpoints = Vec::with_capacity(k_bins.saturating_sub(1));
        for b_idx in 1..k_bins {
            let split = best_part.boundaries[b_idx];
            let left_max = tbl.prebins[split - 1].u_max;
            let right_min = tbl.prebins[split].u_min;
            cutpoints.push(midpoint_cutpoint(left_max, right_min));
        }

        let mut bins = Vec::with_capacity(k_bins);
        let mut iv_terms = Vec::with_capacity(k_tot);

        for b_idx in 0..k_bins {
            let i = best_part.boundaries[b_idx];
            let j = best_part.boundaries[b_idx + 1];
            let (g, b, n) = tbl.counts(i, j);
            let (p0, p1, woe, iv) = tbl.bin_woe_iv(g, b, k_tot);
            let lower_bound = if b_idx == 0 {
                f64::NEG_INFINITY
            } else {
                cutpoints[b_idx - 1]
            };
            let upper_bound = if b_idx + 1 == k_bins {
                f64::INFINITY
            } else {
                cutpoints[b_idx]
            };
            iv_terms.push(iv);
            bins.push(BinStats {
                bin_index: b_idx,
                lower_bound,
                upper_bound,
                is_missing: false,
                count: n,
                goods: g,
                bads: b,
                event_rate: (b as f64) / (n as f64),
                good_share: p0,
                bad_share: p1,
                woe,
                iv_contribution: iv,
            });
        }

        let missing_bin = if has_missing {
            let miss_n = miss_goods + miss_bads;
            if self.config.smoothing_alpha == 0.0 && (miss_goods == 0 || miss_bads == 0) {
                // Missing bin has single class with alpha=0; WoE=0.0 fallback to keep finite,
                // or should we check? Using 0.0 when unsmoothed single-class missing bin occurs
                // avoids NaN/inf while preserving exact counts.
                let p0 = (miss_goods as f64) / (total_goods as f64);
                let p1 = (miss_bads as f64) / (total_bads as f64);
                Some(BinStats {
                    bin_index: k_bins,
                    lower_bound: f64::NAN,
                    upper_bound: f64::NAN,
                    is_missing: true,
                    count: miss_n,
                    goods: miss_goods,
                    bads: miss_bads,
                    event_rate: (miss_bads as f64) / (miss_n as f64),
                    good_share: p0,
                    bad_share: p1,
                    woe: 0.0,
                    iv_contribution: 0.0,
                })
            } else {
                let (p0, p1, woe, iv) = tbl.bin_woe_iv(miss_goods, miss_bads, k_tot);
                iv_terms.push(iv);
                Some(BinStats {
                    bin_index: k_bins,
                    lower_bound: f64::NAN,
                    upper_bound: f64::NAN,
                    is_missing: true,
                    count: miss_n,
                    goods: miss_goods,
                    bads: miss_bads,
                    event_rate: (miss_bads as f64) / (miss_n as f64),
                    good_share: p0,
                    bad_share: p1,
                    woe,
                    iv_contribution: iv,
                })
            }
        } else {
            None
        };

        let total_iv = kahan_sum(&iv_terms);

        Ok(BinningResult {
            feature_name: feature_name.to_string(),
            resolved_trend,
            convention: self.config.woe_convention,
            cutpoints,
            bins,
            missing_bin,
            total_iv,
            n_obs: n_rows,
            n_goods: total_goods,
            n_bads: total_bads,
            n_prebins: m,
            missing_fallback_zero: self.config.missing_fallback_zero,
        })
    }

    /// Fit optimal monotonic WoE binning across all columns of `x` in parallel via `std::thread::scope`.
    ///
    /// Uses a single contiguous flat column-major buffer (no `Vec<Vec<f64>>`) and
    /// atomic work-stealing across features for load balance across uneven feature cardinalities.
    pub fn fit_all(
        &self,
        feature_names: &[String],
        x: &Matrix,
        y: &[u8],
    ) -> Result<Vec<BinningResult>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let n = x.nrows();
        let p = x.ncols();
        if p == 0 || n == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "OptimalBinner::fit_all".to_string(),
            });
        }
        if feature_names.len() != p {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature_names len {} != matrix ncols {p}",
                    feature_names.len()
                ),
            });
        }
        if y.len() != n {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!("target len {} != matrix nrows {n}", y.len()),
            });
        }

        let n_threads = if self.config.n_threads == 0 {
            thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
        } else {
            self.config.n_threads
        }
        .min(p)
        .max(1);

        // Read columns directly with stride `p` (zero 30 MB col-major transpose allocation)
        // when `p <= 32`, or use cache-tiled transpose when `p` is wide.
        let src = x.as_slice();
        if n_threads == 1 || p == 1 {
            let mut ws = BinningWorkspace::with_capacity(n);
            let mut results = Vec::with_capacity(p);
            if p <= 32 {
                for (col, name) in feature_names.iter().enumerate() {
                    results
                        .push(self.fit_strided_with_workspace(name, src, p, col, n, y, &mut ws)?);
                }
            } else {
                let mut col_major = vec![0.0_f64; n * p];
                const TILE: usize = 64;
                for r0 in (0..n).step_by(TILE) {
                    let r_end = (r0 + TILE).min(n);
                    for c0 in (0..p).step_by(TILE) {
                        let c_end = (c0 + TILE).min(p);
                        for r in r0..r_end {
                            let src_row = &src[r * p..r * p + c_end];
                            for (c, &val) in src_row.iter().enumerate().skip(c0) {
                                col_major[c * n + r] = val;
                            }
                        }
                    }
                }
                for (col, name) in feature_names.iter().enumerate() {
                    let col_slice = &col_major[col * n..(col + 1) * n];
                    results.push(
                        self.fit_strided_with_workspace(name, col_slice, 1, 0, n, y, &mut ws)?,
                    );
                }
            }
            return Ok(results);
        }

        let next_col = AtomicUsize::new(0);
        let next_col_ref = &next_col;
        let mut worker_outputs: Vec<Result<Vec<(usize, BinningResult)>>> =
            Vec::with_capacity(n_threads);

        if p <= 32 {
            // Zero-copy parallel direct strided extraction + atomic work-stealing across cores.
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for _ in 0..n_threads {
                    handles.push(s.spawn(move || {
                        let mut ws = BinningWorkspace::with_capacity(n);
                        let mut local = Vec::new();
                        loop {
                            let col = next_col_ref.fetch_add(1, Ordering::Relaxed);
                            if col >= p {
                                break;
                            }
                            let res = self.fit_strided_with_workspace(
                                &feature_names[col],
                                src,
                                p,
                                col,
                                n,
                                y,
                                &mut ws,
                            )?;
                            local.push((col, res));
                        }
                        Ok(local)
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(res) => worker_outputs.push(res),
                        Err(_) => worker_outputs.push(Err(CreditscoreError::InvalidParameter {
                            name: "n_threads".to_string(),
                            detail: "worker thread panicked during OptimalBinner::fit_all"
                                .to_string(),
                        })),
                    }
                }
            });
        } else {
            let mut col_major = vec![0.0_f64; n * p];
            let cols_per_worker = p.div_ceil(n_threads);
            thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                let mut col_start = 0usize;
                for col_buf in col_major.chunks_mut(cols_per_worker * n) {
                    let c_lo = col_start;
                    let c_cnt = col_buf.len() / n;
                    col_start += c_cnt;
                    handles.push(s.spawn(move || {
                        let mut ws = BinningWorkspace::with_capacity(n);
                        let mut local = Vec::with_capacity(c_cnt);
                        for offset_c in 0..c_cnt {
                            let col = c_lo + offset_c;
                            let dst_col = &mut col_buf[offset_c * n..(offset_c + 1) * n];
                            for (r, dst) in dst_col.iter_mut().enumerate() {
                                *dst = src[r * p + col];
                            }
                            let res = self.fit_strided_with_workspace(
                                &feature_names[col],
                                dst_col,
                                1,
                                0,
                                n,
                                y,
                                &mut ws,
                            )?;
                            local.push((col, res));
                        }
                        Ok(local)
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(res) => worker_outputs.push(res),
                        Err(_) => worker_outputs.push(Err(CreditscoreError::InvalidParameter {
                            name: "n_threads".to_string(),
                            detail: "worker thread panicked during OptimalBinner::fit_all"
                                .to_string(),
                        })),
                    }
                }
            });
        }

        let mut indexed: Vec<(usize, BinningResult)> = Vec::with_capacity(p);
        for w_res in worker_outputs {
            indexed.extend(w_res?);
        }
        indexed.sort_unstable_by_key(|pair| pair.0);
        Ok(indexed.into_iter().map(|(_, r)| r).collect())
    }

    /// Transform a raw feature matrix `x` into a WoE-encoded [`Matrix`] using fitted [`BinningResult`]s.
    pub fn transform_matrix(results: &[BinningResult], x: &Matrix) -> Result<Matrix> {
        Self::transform_matrix_with_threads(results, x, 0)
    }

    /// Transform a raw feature matrix `x` into a WoE-encoded [`Matrix`] using `n_threads`
    /// (`0` = `std::thread::available_parallelism()`) over contiguous row chunks.
    pub fn transform_matrix_with_threads(
        results: &[BinningResult],
        x: &Matrix,
        n_threads: usize,
    ) -> Result<Matrix> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "OptimalBinner::transform_matrix".to_string(),
            });
        }
        if results.len() != p {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!("binning results len {} != matrix ncols {p}", results.len()),
            });
        }
        for bres in results {
            if bres.bins.is_empty() {
                return Err(CreditscoreError::EmptyInput {
                    context: format!("BinningResult::transform({})", bres.feature_name),
                });
            }
        }

        // Flatten bin WoE values into a single contiguous buffer across all features (no Vec<Vec<f64>>).
        let total_woe_entries: usize = results.iter().map(|r| r.bins.len()).sum();
        let mut flat_woes = Vec::with_capacity(total_woe_entries);
        let mut woe_offsets = Vec::with_capacity(p + 1);
        woe_offsets.push(0usize);
        for bres in results {
            for b in &bres.bins {
                flat_woes.push(b.woe);
            }
            woe_offsets.push(flat_woes.len());
        }

        let src = x.as_slice();
        let mut out = vec![0.0_f64; n * p];

        let transform_chunk = |row_start: usize, out_slice: &mut [f64]| -> Result<()> {
            let n_chunk = out_slice.len() / p;
            let src_slice = &src[row_start * p..(row_start + n_chunk) * p];
            for local_r in 0..n_chunk {
                let in_row = &src_slice[local_r * p..(local_r + 1) * p];
                let out_row = &mut out_slice[local_r * p..(local_r + 1) * p];
                for col in 0..p {
                    let v = in_row[col];
                    let bres = &results[col];
                    out_row[col] = if v.is_nan() {
                        if let Some(ref mb) = bres.missing_bin {
                            mb.woe
                        } else if bres.missing_fallback_zero {
                            0.0
                        } else {
                            return Err(CreditscoreError::UnseenMissingValue {
                                feature: bres.feature_name.clone(),
                            });
                        }
                    } else if v.is_infinite() {
                        return Err(CreditscoreError::NonFiniteValue {
                            context: format!(
                                "BinningResult::transform({}) at row {}",
                                bres.feature_name,
                                row_start + local_r
                            ),
                        });
                    } else {
                        let bin_idx = locate_cutpoint(&bres.cutpoints, v);
                        flat_woes[woe_offsets[col] + bin_idx]
                    };
                }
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
            transform_chunk(0, &mut out)?;
        } else {
            let rows_per_chunk = n.div_ceil(threads);
            let elems_per_chunk = rows_per_chunk * p;
            let mut errs: Vec<Result<()>> = Vec::with_capacity(threads);
            thread::scope(|sc| {
                let mut handles = Vec::new();
                let mut row_start = 0usize;
                for out_chunk in out.chunks_mut(elems_per_chunk) {
                    let cur_start = row_start;
                    row_start += out_chunk.len() / p;
                    handles.push(sc.spawn(move || transform_chunk(cur_start, out_chunk)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => errs.push(r),
                        Err(_) => errs.push(Err(CreditscoreError::InvalidParameter {
                            name: "n_threads".to_string(),
                            detail: "worker thread panicked in transform_matrix".to_string(),
                        })),
                    }
                }
            });
            for r in errs {
                r?;
            }
        }

        Matrix::from_vec(n, p, out)
    }
}
