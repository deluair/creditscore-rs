//! L2-regularized Newton-CG Logistic Regression with exact Hessian inference.
//!
//! Reference: `docs/MATH_SPEC.md` §3.1–3.4; Nocedal & Wright (2006) Ch. 7;
//! Lin, Weng & Keerthi (2008); Hosmer, Lemeshow & Sturdivant (2013).

use std::thread;

use crate::error::{CreditscoreError, Result};
use crate::linalg::{
    axpy_f64_unrolled4, cholesky, cholesky_inverse, dot, dot_f64_unrolled4, kahan_sum,
    lu_decompose, lu_inverse, neumaier_add, norm2, norm_inf, pcg_solve_in_place, Matrix, PcgConfig,
    PcgWorkspace, WelfordAccumulator,
};
use crate::special::{chi2_sf, norm_sf, sigmoid, softplus};

/// Covariance estimator for parameter standard errors and Wald tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceType {
    /// Inverse penalized Hessian $H_\lambda^{-1}$ (exact Fisher inverse when $\lambda = 0$).
    InverseHessian,
    /// Frequentist sandwich covariance $H_\lambda^{-1} (\tilde{X}^\top \hat{W} \tilde{X}) H_\lambda^{-1}$.
    Sandwich,
}

/// Configuration for L2-regularized Newton-CG [`LogisticRegression`].
#[derive(Debug, Clone)]
pub struct LogisticConfig {
    /// L2 ridge penalty $\lambda \ge 0$ applied to slope coefficients (intercept unpenalized).
    pub l2_lambda: f64,
    /// Whether to include an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Maximum outer Newton iterations (default `100`).
    pub max_iter: usize,
    /// Infinity-norm gradient convergence tolerance $\|g\|_\infty \le \epsilon_{\text{grad}}$ (default `1e-12`).
    pub grad_tol: f64,
    /// Relative step tolerance $\|\alpha \mathbf{d}\|_\infty \le \epsilon_{\text{step}}(1 + \|\boldsymbol{\theta}\|_\infty)$ (default `1e-13`).
    pub step_tol: f64,
    /// Maximum inner PCG iterations per Newton step (`0` = `max(50, 2 * d)`).
    pub cg_max_iter: usize,
    /// Armijo sufficient-decrease constant $c_1 \in (0, 0.5)$ (default `1e-4`).
    pub armijo_c1: f64,
    /// Armijo backtracking shrink factor $\rho \in (0, 1)$ (default `0.5`).
    pub armijo_rho: f64,
    /// Covariance estimator used for standard errors and Wald statistics.
    pub covariance_type: CovarianceType,
    /// Worker thread count for row-chunk parallelism (`0` = available parallelism).
    pub n_threads: usize,
}

impl Default for LogisticConfig {
    fn default() -> Self {
        Self {
            l2_lambda: 1.0,
            fit_intercept: true,
            max_iter: 100,
            grad_tol: 1e-12,
            step_tol: 1e-13,
            cg_max_iter: 0,
            armijo_c1: 1e-4,
            armijo_rho: 0.5,
            covariance_type: CovarianceType::InverseHessian,
            n_threads: 0,
        }
    }
}

/// Fitted L2-regularized logistic regression model and inferential diagnostics.
#[derive(Debug, Clone)]
pub struct LogisticFit {
    /// Fitted intercept $\hat{\beta}_0$ (`0.0` when `fit_intercept == false`).
    pub intercept: f64,
    /// Fitted slope vector $\hat{\boldsymbol{\beta}} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Standard errors for the full parameter vector $\hat{\boldsymbol{\theta}}$ (`[se(beta_0), se(beta_1), ...]` if `fit_intercept`).
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics $\hat{\theta}_j / \mathrm{SE}(\hat{\theta}_j)$.
    pub z_stats: Vec<f64>,
    /// Two-sided Wald $p$-values $2(1 - \Phi(|z_j|))$.
    pub p_values: Vec<f64>,
    /// Parameter covariance matrix $\widehat{\Sigma} \in \mathbb{R}^{d \times d}$.
    pub covariance: Matrix,
    /// Unpenalized log-likelihood $\ell(\hat{\boldsymbol{\theta}})$.
    pub log_likelihood: f64,
    /// Intercept-only null log-likelihood $\ell_0$.
    pub null_log_likelihood: f64,
    /// Residual deviance $D = -2\ell(\hat{\boldsymbol{\theta}})$.
    pub deviance: f64,
    /// Null deviance $D_0 = -2\ell_0$.
    pub null_deviance: f64,
    /// Likelihood-ratio test statistic $G^2 = D_0 - D$.
    pub lr_stat: f64,
    /// Likelihood-ratio test $p$-value ($\chi^2_p$).
    pub lr_p_value: f64,
    /// Effective degrees of freedom $\mathrm{tr}(H_\lambda^{-1} I_{\text{obs}})$.
    pub effective_df: f64,
    /// Akaike Information Criterion $-2\ell(\hat{\boldsymbol{\theta}}) + 2\,\mathrm{df}_{\text{eff}}$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell(\hat{\boldsymbol{\theta}}) + \mathrm{df}_{\text{eff}} \ln N$.
    pub bic: f64,
    /// McFadden pseudo-$R^2 = 1 - \ell(\hat{\boldsymbol{\theta}}) / \ell_0$.
    pub mcfadden_r2: f64,
    /// Number of training observations $N$.
    pub n_obs: usize,
    /// Number of outer Newton iterations executed.
    pub n_iter: usize,
    /// Total inner PCG iterations across all outer Newton steps.
    pub cg_iters_total: usize,
    /// Final gradient infinity norm $\|g(\hat{\boldsymbol{\theta}})\|_\infty$.
    pub grad_norm_inf: f64,
    /// Whether the gradient convergence criterion was met.
    pub converged: bool,
    /// L2 regularization strength $\lambda$ used in fitting.
    pub l2_lambda: f64,
    /// Whether an intercept was fitted.
    pub fit_intercept: bool,
    /// Covariance estimator used.
    pub covariance_type: CovarianceType,
}

impl LogisticFit {
    /// Compute linear predictors (log default odds) $\hat{\boldsymbol{\eta}} = \hat{\beta}_0 + X \hat{\boldsymbol{\beta}}$.
    pub fn predict_log_odds(&self, x: &Matrix) -> Result<Vec<f64>> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "LogisticFit::predict_log_odds".to_string(),
            });
        }
        if p != self.coefficients.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature matrix ncols {p} != coefficients len {}",
                    self.coefficients.len()
                ),
            });
        }
        let data = x.as_slice();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let row = &data[i * p..(i + 1) * p];
            if row.iter().any(|v| !v.is_finite()) {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!("LogisticFit::predict_log_odds row {i}"),
                });
            }
            out.push(self.intercept + dot_f64_unrolled4(row, &self.coefficients));
        }
        Ok(out)
    }

    /// Compute predicted default probabilities $\hat{p}_i = \sigma(\hat{\eta}_i)$.
    pub fn predict_proba(&self, x: &Matrix) -> Result<Vec<f64>> {
        let eta = self.predict_log_odds(x)?;
        Ok(eta.into_iter().map(sigmoid).collect())
    }
}

/// Block size for branchless 4x-unrolled accumulation followed by Neumaier outer folding.
const ACCUM_BLOCK: usize = 128;

/// Pre-allocated flat workspace buffers reused across all outer Newton, inner PCG,
/// and Armijo backtracking line-search iterations (zero heap allocations in the hot loop).
struct NewtonWorkspace {
    weights: Vec<f64>,
    grad: Vec<f64>,
    diag_h: Vec<f64>,
    rhs: Vec<f64>,
    step_dir: Vec<f64>,
    theta_next: Vec<f64>,
    pcg_ws: PcgWorkspace,
    /// Flat per-thread objective partials (len `n_threads`).
    obj_partials: Vec<f64>,
    /// Flat per-thread `(nll, grad[d], diag_h[d])` outputs (len `n_threads * (1 + 2 * d)`).
    ogw_partials: Vec<f64>,
    /// Flat per-thread scratch `[g_s, g_c, h_s, h_c, blk_g, blk_h]` (len `n_threads * 6 * d`).
    ogw_scratch: Vec<f64>,
    /// Flat per-thread `H * v` outputs (len `n_threads * d`).
    hv_partials: Vec<f64>,
    /// Flat per-thread scratch `[acc_s, acc_c, blk_acc]` (len `n_threads * 3 * d`).
    hv_scratch: Vec<f64>,
}

impl NewtonWorkspace {
    fn new(n: usize, d: usize, n_threads: usize) -> Self {
        let nt = n_threads.max(1);
        Self {
            weights: vec![0.0_f64; n],
            grad: vec![0.0_f64; d],
            diag_h: vec![0.0_f64; d],
            rhs: vec![0.0_f64; d],
            step_dir: vec![0.0_f64; d],
            theta_next: vec![0.0_f64; d],
            pcg_ws: PcgWorkspace::with_dim(d),
            obj_partials: vec![0.0_f64; nt],
            ogw_partials: vec![0.0_f64; nt * (1 + 2 * d)],
            ogw_scratch: vec![0.0_f64; nt * 6 * d],
            hv_partials: vec![0.0_f64; nt * d],
            hv_scratch: vec![0.0_f64; nt * 3 * d],
        }
    }
}

/// 4x-unrolled squared-feature diagonal update `h[j] += w * x[j] * x[j]`.
#[inline(always)]
fn add_weighted_sq_unrolled4(h: &mut [f64], w: f64, x: &[f64]) {
    debug_assert_eq!(h.len(), x.len());
    let mut hc = h.chunks_exact_mut(4);
    let mut xc = x.chunks_exact(4);
    for (ch, cx) in (&mut hc).zip(&mut xc) {
        ch[0] += w * (cx[0] * cx[0]);
        ch[1] += w * (cx[1] * cx[1]);
        ch[2] += w * (cx[2] * cx[2]);
        ch[3] += w * (cx[3] * cx[3]);
    }
    for (hj, &xj) in hc.into_remainder().iter_mut().zip(xc.remainder().iter()) {
        *hj += w * (xj * xj);
    }
}

/// Evaluate objective $J(\theta)$ alone (used in Armijo backtracking line search)
/// using blocked 4x-unrolled accumulators and pre-allocated partials (zero allocations).
#[allow(clippy::too_many_arguments)]
fn eval_objective_into(
    data: &[f64],
    y: &[u8],
    n: usize,
    p: usize,
    theta: &[f64],
    fit_intercept: bool,
    lambdas: &[f64],
    n_threads: usize,
    partials: &mut [f64],
) -> f64 {
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = if fit_intercept { &theta[1..] } else { theta };

    let row_chunk_nll = |start: usize, end: usize| -> f64 {
        let mut s = 0.0_f64;
        let mut c = 0.0_f64;
        for i in start..end {
            let row = &data[i * p..(i + 1) * p];
            let eta = b0 + dot_f64_unrolled4(row, betas);
            let term = softplus(eta) - (y[i] as f64) * eta;
            neumaier_add(&mut s, &mut c, term);
        }
        s + c
    };

    let nll = if n_threads <= 1 || n < 4096 {
        row_chunk_nll(0, n)
    } else {
        let chunk = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk);
        let active_partials = &mut partials[..active_threads];
        thread::scope(|sc| {
            for (tid, slot) in active_partials.iter_mut().enumerate() {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                sc.spawn(move || {
                    *slot = row_chunk_nll(start, end);
                });
            }
        });
        kahan_sum(active_partials)
    };

    let mut pen_s = 0.0_f64;
    let mut pen_c = 0.0_f64;
    for (&bj, &lj) in betas.iter().zip(lambdas.iter()) {
        neumaier_add(&mut pen_s, &mut pen_c, lj * bj * bj);
    }
    nll + 0.5 * (pen_s + pen_c)
}

/// Evaluate `(unpenalized_nll, penalized_obj)`, gradient $g(\theta)$, Jacobi diagonal
/// preconditioner, and per-row Bernoulli variance weights $w_i = p_i(1 - p_i)$ into
/// pre-allocated workspace buffers using single-`exp()` fused sigmoid/variance/softplus
/// and 128-row blocked 4x-unrolled accumulators (zero heap allocations).
///
/// Returning `nll` directly alongside `obj` prevents catastrophic cancellation in
/// `log_likelihood = -(obj - pen)` when the L2 penalty $\lambda$ is very large.
#[allow(clippy::too_many_arguments)]
fn eval_obj_grad_weights_into(
    data: &[f64],
    y: &[u8],
    n: usize,
    p: usize,
    theta: &[f64],
    fit_intercept: bool,
    lambdas: &[f64],
    n_threads: usize,
    ws: &mut NewtonWorkspace,
) -> (f64, f64) {
    let d = theta.len();
    let offset = usize::from(fit_intercept);
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = &theta[offset..];
    let stride_out = 1 + 2 * d;
    let stride_scratch = 6 * d;

    let process_chunk = |start: usize,
                         end: usize,
                         w_slice: &mut [f64],
                         out_slot: &mut [f64],
                         scratch: &mut [f64]| {
        scratch.fill(0.0);
        let (g_s, rest) = scratch.split_at_mut(d);
        let (g_c, rest) = rest.split_at_mut(d);
        let (h_s, rest) = rest.split_at_mut(d);
        let (h_c, rest) = rest.split_at_mut(d);
        let (blk_g, blk_h) = rest.split_at_mut(d);

        let mut nll_s = 0.0_f64;
        let mut nll_c = 0.0_f64;
        let mut idx = start;
        while idx < end {
            let blk_end = (idx + ACCUM_BLOCK).min(end);
            blk_g.fill(0.0);
            blk_h.fill(0.0);

            for i in idx..blk_end {
                let row = &data[i * p..(i + 1) * p];
                let eta = b0 + dot_f64_unrolled4(row, betas);
                let yi = y[i] as f64;

                // Single exp() fused evaluation of sigmoid, variance, and softplus.
                let e = (-eta.abs()).exp();
                let inv_denom = 1.0 / (1.0 + e);
                let pi = if eta >= 0.0 { inv_denom } else { e * inv_denom };
                let wi = e * inv_denom * inv_denom;
                w_slice[i - start] = wi;

                let diff = pi - yi;
                neumaier_add(
                    &mut nll_s,
                    &mut nll_c,
                    (eta.max(0.0) + e.ln_1p()) - yi * eta,
                );

                if fit_intercept {
                    blk_g[0] += diff;
                    blk_h[0] += wi;
                }
                axpy_f64_unrolled4(&mut blk_g[offset..], diff, row);
                add_weighted_sq_unrolled4(&mut blk_h[offset..], wi, row);
            }

            for j in 0..d {
                neumaier_add(&mut g_s[j], &mut g_c[j], blk_g[j]);
                neumaier_add(&mut h_s[j], &mut h_c[j], blk_h[j]);
            }
            idx = blk_end;
        }

        out_slot[0] = nll_s + nll_c;
        for j in 0..d {
            out_slot[1 + j] = g_s[j] + g_c[j];
            out_slot[1 + d + j] = h_s[j] + h_c[j];
        }
    };

    let nll = if n_threads <= 1 || n < 4096 {
        process_chunk(
            0,
            n,
            &mut ws.weights,
            &mut ws.ogw_partials[..stride_out],
            &mut ws.ogw_scratch[..stride_scratch],
        );
        ws.grad.copy_from_slice(&ws.ogw_partials[1..1 + d]);
        ws.diag_h
            .copy_from_slice(&ws.ogw_partials[1 + d..1 + 2 * d]);
        ws.ogw_partials[0]
    } else {
        let chunk = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk);
        let partials_active = &mut ws.ogw_partials[..active_threads * stride_out];
        let scratch_active = &mut ws.ogw_scratch[..active_threads * stride_scratch];
        thread::scope(|sc| {
            let mut row_start = 0usize;
            for ((w_chunk, out_slot), sc_slot) in ws
                .weights
                .chunks_mut(chunk)
                .zip(partials_active.chunks_mut(stride_out))
                .zip(scratch_active.chunks_mut(stride_scratch))
            {
                let start = row_start;
                let end = start + w_chunk.len();
                row_start = end;
                sc.spawn(move || process_chunk(start, end, w_chunk, out_slot, sc_slot));
            }
        });

        let mut nll_s = 0.0_f64;
        let mut nll_c = 0.0_f64;
        ws.grad.fill(0.0);
        ws.diag_h.fill(0.0);
        for slot in partials_active.chunks_exact(stride_out) {
            neumaier_add(&mut nll_s, &mut nll_c, slot[0]);
            for j in 0..d {
                ws.grad[j] += slot[1 + j];
                ws.diag_h[j] += slot[1 + d + j];
            }
        }
        nll_s + nll_c
    };

    let mut pen_s = 0.0_f64;
    let mut pen_c = 0.0_f64;
    for (j, (&bj, &lj)) in betas.iter().zip(lambdas.iter()).enumerate() {
        neumaier_add(&mut pen_s, &mut pen_c, lj * bj * bj);
        ws.grad[offset + j] += lj * bj;
        ws.diag_h[offset + j] += lj;
    }
    for m in &mut ws.diag_h {
        if *m < 1e-15 {
            *m = 1e-15;
        }
    }

    (nll, nll + 0.5 * (pen_s + pen_c))
}

/// Matrix-free Hessian-vector product $H \mathbf{v} = \tilde{X}^\top (W (\tilde{X} \mathbf{v})) + \mathrm{diag}(\boldsymbol{\lambda}) P \mathbf{v}$
/// using pre-allocated flat workspace slices and 128-row blocked 4x-unrolled dot/AXPY kernels
/// (zero heap allocations per PCG iteration).
#[allow(clippy::too_many_arguments)]
fn hessian_vec_into(
    data: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    fit_intercept: bool,
    lambdas: &[f64],
    n_threads: usize,
    v: &[f64],
    out: &mut [f64],
    hv_partials: &mut [f64],
    hv_scratch: &mut [f64],
) {
    let d = v.len();
    let offset = usize::from(fit_intercept);
    let v0 = if fit_intercept { v[0] } else { 0.0 };
    let v_slopes = &v[offset..];
    let stride_scratch = 3 * d;

    let chunk_hv = |start: usize, end: usize, dst: &mut [f64], scratch: &mut [f64]| {
        scratch.fill(0.0);
        let (acc_s, rest) = scratch.split_at_mut(d);
        let (acc_c, blk_acc) = rest.split_at_mut(d);

        let mut idx = start;
        while idx < end {
            let blk_end = (idx + ACCUM_BLOCK).min(end);
            blk_acc.fill(0.0);
            for i in idx..blk_end {
                let row = &data[i * p..(i + 1) * p];
                let xv = v0 + dot_f64_unrolled4(row, v_slopes);
                let wxv = weights[i] * xv;
                if fit_intercept {
                    blk_acc[0] += wxv;
                }
                axpy_f64_unrolled4(&mut blk_acc[offset..], wxv, row);
            }
            for j in 0..d {
                neumaier_add(&mut acc_s[j], &mut acc_c[j], blk_acc[j]);
            }
            idx = blk_end;
        }
        for j in 0..d {
            dst[j] = acc_s[j] + acc_c[j];
        }
    };

    if n_threads <= 1 || n < 4096 {
        chunk_hv(0, n, out, &mut hv_scratch[..stride_scratch]);
    } else {
        let chunk = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk);
        let partials_active = &mut hv_partials[..active_threads * d];
        let scratch_active = &mut hv_scratch[..active_threads * stride_scratch];
        thread::scope(|sc| {
            for (tid, (dst, sc_slot)) in partials_active
                .chunks_mut(d)
                .zip(scratch_active.chunks_mut(stride_scratch))
                .enumerate()
            {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                sc.spawn(move || chunk_hv(start, end, dst, sc_slot));
            }
        });
        out.fill(0.0);
        for part in partials_active.chunks_exact(d) {
            for j in 0..d {
                out[j] += part[j];
            }
        }
    }

    for (j, &lj) in lambdas.iter().enumerate() {
        out[offset + j] += lj * v_slopes[j];
    }
}

/// Compute column centering/scaling `(means, scales, needs_scaling)`.
///
/// When `fit_intercept == true`, centers columns by their mean and scales by population std.
/// When `fit_intercept == false`, uses `mean = 0` and RMS column scale.
/// Activates only when features are off-center or span wide scales, keeping WoE inputs zero-copy.
fn compute_column_scaling(
    data: &[f64],
    n: usize,
    p: usize,
    fit_intercept: bool,
) -> (Vec<f64>, Vec<f64>, bool) {
    let mut means = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut min_scale = f64::INFINITY;
    let mut max_scale = 0.0_f64;
    let mut trigger = false;

    if fit_intercept {
        let mut accs = vec![WelfordAccumulator::new(); p];
        for row in data.chunks_exact(p) {
            for j in 0..p {
                accs[j].push(row[j]);
            }
        }
        for j in 0..p {
            let mu = accs[j].mean();
            let var = accs[j].population_variance().unwrap_or(0.0).max(0.0);
            let sd = var.sqrt();
            if sd > 0.0 && sd.is_finite() {
                means[j] = mu;
                scales[j] = sd;
                min_scale = min_scale.min(sd);
                max_scale = max_scale.max(sd);
                if mu.abs() > 3.0 * sd || sd > 10.0 || sd < 0.05 {
                    trigger = true;
                }
            } else {
                means[j] = mu;
                scales[j] = 1.0;
            }
        }
    } else {
        let mut sq_s = vec![0.0_f64; p];
        let mut sq_c = vec![0.0_f64; p];
        for row in data.chunks_exact(p) {
            for j in 0..p {
                neumaier_add(&mut sq_s[j], &mut sq_c[j], row[j] * row[j]);
            }
        }
        let inv_n = 1.0 / (n as f64);
        for j in 0..p {
            let rms = ((sq_s[j] + sq_c[j]) * inv_n).max(0.0).sqrt();
            if rms > 0.0 && rms.is_finite() {
                scales[j] = rms;
                min_scale = min_scale.min(rms);
                max_scale = max_scale.max(rms);
                if rms > 10.0 || rms < 0.05 {
                    trigger = true;
                }
            }
        }
    }

    if min_scale.is_finite() && min_scale > 0.0 && max_scale / min_scale > 20.0 {
        trigger = true;
    }

    (means, scales, trigger)
}

/// Build the upper-triangular coordinate map $T$ such that $\theta_{\text{orig}} = T \theta_{\text{cs}}$.
fn build_unscale_matrix(means: &[f64], scales: &[f64], fit_intercept: bool) -> Result<Matrix> {
    let p = scales.len();
    let offset = usize::from(fit_intercept);
    let d = p + offset;
    let mut t_mat = Matrix::zeros(d, d)?;
    if fit_intercept {
        t_mat.set(0, 0, 1.0)?;
        for j in 0..p {
            t_mat.set(0, 1 + j, -means[j] / scales[j])?;
            t_mat.set(1 + j, 1 + j, 1.0 / scales[j])?;
        }
    } else {
        for (j, &sj) in scales.iter().enumerate() {
            t_mat.set(j, j, 1.0 / sj)?;
        }
    }
    Ok(t_mat)
}

/// Assemble exact observed Fisher information matrix $I_{\text{obs}} = \tilde{X}^\top W \tilde{X}$
/// using flat contiguous per-thread buffers and 128-row blocked 4x-unrolled outer updates.
fn assemble_fisher_info(
    data: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    fit_intercept: bool,
    n_threads: usize,
) -> Result<Matrix> {
    let offset = usize::from(fit_intercept);
    let d = p + offset;
    let dd = d * d;

    let chunk_info = |start: usize, end: usize, out_slot: &mut [f64]| {
        let mut mat_s = vec![0.0_f64; dd];
        let mut mat_c = vec![0.0_f64; dd];
        let mut blk = vec![0.0_f64; dd];
        let mut xtilde = vec![0.0_f64; d];
        if fit_intercept {
            xtilde[0] = 1.0;
        }

        let mut idx = start;
        while idx < end {
            let blk_end = (idx + ACCUM_BLOCK).min(end);
            blk.fill(0.0);
            for i in idx..blk_end {
                let row = &data[i * p..(i + 1) * p];
                let wi = weights[i];
                xtilde[offset..].copy_from_slice(row);
                for a in 0..d {
                    let w_xa = wi * xtilde[a];
                    axpy_f64_unrolled4(&mut blk[a * d + a..a * d + d], w_xa, &xtilde[a..d]);
                }
            }
            for a in 0..d {
                for b in a..d {
                    let pos = a * d + b;
                    neumaier_add(&mut mat_s[pos], &mut mat_c[pos], blk[pos]);
                }
            }
            idx = blk_end;
        }

        for a in 0..d {
            for b in a..d {
                let val = mat_s[a * d + b] + mat_c[a * d + b];
                out_slot[a * d + b] = val;
                out_slot[b * d + a] = val;
            }
        }
    };

    let flat = if n_threads <= 1 || n < 4096 {
        let mut out = vec![0.0_f64; dd];
        chunk_info(0, n, &mut out);
        out
    } else {
        let chunk = n.div_ceil(n_threads);
        let active_threads = n.div_ceil(chunk);
        let mut partials = vec![0.0_f64; active_threads * dd];
        thread::scope(|sc| {
            for (tid, out_slot) in partials.chunks_mut(dd).enumerate() {
                let start = tid * chunk;
                let end = (start + chunk).min(n);
                sc.spawn(move || chunk_info(start, end, out_slot));
            }
        });
        let mut total = vec![0.0_f64; dd];
        for part in partials.chunks_exact(dd) {
            for idx in 0..dd {
                total[idx] += part[idx];
            }
        }
        total
    };

    Matrix::from_vec(d, d, flat)
}

/// Compute exact original-coordinate gradient infinity norm from scaled-frame gradient `g_cs`.
///
/// Since $z_j = (x_j - \mu_j) / s_j$, the chain rule gives:
/// - $g_{\text{orig}, 0} = g_{\text{cs}, 0}$ (when `fit_intercept`),
/// - $g_{\text{orig}, 1+j} = s_j g_{\text{cs}, 1+j} + \mu_j g_{\text{cs}, 0}$ (or $s_j g_{\text{cs}, j}$ when `!fit_intercept`).
fn orig_grad_norm_inf(
    g_cs: &[f64],
    col_means: &[f64],
    col_scales: &[f64],
    fit_intercept: bool,
    use_scaling: bool,
) -> f64 {
    if !use_scaling {
        return norm_inf(g_cs);
    }
    if fit_intercept {
        let g0 = g_cs[0];
        let mut max_abs = g0.abs();
        if max_abs.is_nan() {
            return f64::NAN;
        }
        for (j, (&mu, &s)) in col_means.iter().zip(col_scales.iter()).enumerate() {
            let gj = (s * g_cs[1 + j] + mu * g0).abs();
            if gj.is_nan() {
                return f64::NAN;
            }
            if gj > max_abs {
                max_abs = gj;
            }
        }
        max_abs
    } else {
        let mut max_abs = 0.0_f64;
        for (j, &s) in col_scales.iter().enumerate() {
            let gj = (s * g_cs[j]).abs();
            if gj.is_nan() {
                return f64::NAN;
            }
            if gj > max_abs {
                max_abs = gj;
            }
        }
        max_abs
    }
}

/// L2-regularized Newton-CG logistic regression estimator.
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    config: LogisticConfig,
}

impl LogisticRegression {
    /// Construct a new [`LogisticRegression`] estimator after validating hyperparameters.
    pub fn new(config: LogisticConfig) -> Result<Self> {
        if !config.l2_lambda.is_finite() || config.l2_lambda < 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "l2_lambda".to_string(),
                detail: "must be finite and >= 0.0".to_string(),
            });
        }
        if config.max_iter == 0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "max_iter".to_string(),
                detail: "must be >= 1".to_string(),
            });
        }
        if !config.grad_tol.is_finite() || config.grad_tol <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "grad_tol".to_string(),
                detail: "must be finite and > 0.0".to_string(),
            });
        }
        if !config.step_tol.is_finite() || config.step_tol <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "step_tol".to_string(),
                detail: "must be finite and > 0.0".to_string(),
            });
        }
        if !config.armijo_c1.is_finite() || config.armijo_c1 <= 0.0 || config.armijo_c1 >= 0.5 {
            return Err(CreditscoreError::InvalidParameter {
                name: "armijo_c1".to_string(),
                detail: "must be in (0.0, 0.5)".to_string(),
            });
        }
        if !config.armijo_rho.is_finite() || config.armijo_rho <= 0.0 || config.armijo_rho >= 1.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "armijo_rho".to_string(),
                detail: "must be in (0.0, 1.0)".to_string(),
            });
        }
        Ok(Self { config })
    }

    /// Borrow the active [`LogisticConfig`].
    pub fn config(&self) -> &LogisticConfig {
        &self.config
    }

    /// Fit L2-regularized logistic regression via Jacobi-preconditioned Newton-CG.
    pub fn fit(&self, x: &Matrix, y: &[u8]) -> Result<LogisticFit> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "LogisticRegression::fit".to_string(),
            });
        }
        if y.len() != n {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!("target length {} != nrows {n}", y.len()),
            });
        }

        let data = x.as_slice();
        for (idx, &v) in data.iter().enumerate() {
            if !v.is_finite() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!("LogisticRegression::fit X flat index {idx}"),
                });
            }
        }

        let mut n_goods = 0usize;
        let mut n_bads = 0usize;
        for (i, &yi) in y.iter().enumerate() {
            if yi > 1 {
                return Err(CreditscoreError::DegenerateTarget {
                    detail: format!("target[{i}] = {yi} is not in {{0, 1}}"),
                });
            }
            if yi == 0 {
                n_goods += 1;
            } else {
                n_bads += 1;
            }
        }
        if n_goods == 0 || n_bads == 0 {
            return Err(CreditscoreError::DegenerateTarget {
                detail: format!(
                    "logistic regression requires both classes (goods={n_goods}, bads={n_bads})"
                ),
            });
        }

        let fit_intercept = self.config.fit_intercept;
        let offset = usize::from(fit_intercept);
        let d = p + offset;
        let lambda = self.config.l2_lambda;

        let n_threads = if self.config.n_threads == 0 {
            thread::available_parallelism()
                .map(|t| t.get())
                .unwrap_or(1)
        } else {
            self.config.n_threads
        }
        .max(1);

        let (col_means, col_scales, use_scaling) =
            compute_column_scaling(data, n, p, fit_intercept);
        let scaled_storage: Option<Vec<f64>> = if use_scaling {
            let mut buf = vec![0.0_f64; n * p];
            let inv_scales: Vec<f64> = col_scales.iter().map(|&s| 1.0 / s).collect();
            for (dst_row, src_row) in buf.chunks_exact_mut(p).zip(data.chunks_exact(p)) {
                for j in 0..p {
                    dst_row[j] = (src_row[j] - col_means[j]) * inv_scales[j];
                }
            }
            Some(buf)
        } else {
            None
        };
        let solve_data: &[f64] = scaled_storage.as_deref().unwrap_or(data);
        let lambdas: Vec<f64> = if use_scaling {
            col_scales.iter().map(|&s| lambda / (s * s)).collect()
        } else {
            vec![lambda; p]
        };

        let mut theta = vec![0.0_f64; d];
        if fit_intercept {
            theta[0] = ((n_bads as f64) / (n_goods as f64)).ln();
        }

        let mut ws = NewtonWorkspace::new(n, d, n_threads);
        let mut n_iter = 0usize;
        let mut cg_iters_total = 0usize;
        let mut converged = false;

        let cg_max = if self.config.cg_max_iter == 0 {
            50.max(2 * d)
        } else {
            self.config.cg_max_iter
        };

        for iter in 0..self.config.max_iter {
            let (_, j_val) = eval_obj_grad_weights_into(
                solve_data,
                y,
                n,
                p,
                &theta,
                fit_intercept,
                &lambdas,
                n_threads,
                &mut ws,
            );

            let g_inf = norm_inf(&ws.grad);
            let g_orig_inf = orig_grad_norm_inf(
                &ws.grad,
                &col_means,
                &col_scales,
                fit_intercept,
                use_scaling,
            );
            if g_inf <= self.config.grad_tol && g_orig_inf <= self.config.grad_tol {
                converged = true;
                n_iter = iter;
                break;
            }

            let g_norm2 = norm2(&ws.grad);
            let forcing = if g_norm2 < 1e-2 {
                0.1_f64.min(g_norm2) * g_norm2
            } else {
                0.5_f64.min(g_norm2.sqrt()) * g_norm2
            };
            let pcg_cfg = PcgConfig {
                max_iter: cg_max,
                tol: forcing.max(1e-15 * g_norm2),
                curvature_floor: 1e-30,
            };

            for j in 0..d {
                ws.rhs[j] = -ws.grad[j];
            }

            let weights_ref = &ws.weights;
            let hv_partials = &mut ws.hv_partials;
            let hv_scratch = &mut ws.hv_scratch;
            let (cg_iters, _, _) = pcg_solve_in_place(
                |v, out| {
                    hessian_vec_into(
                        solve_data,
                        weights_ref,
                        n,
                        p,
                        fit_intercept,
                        &lambdas,
                        n_threads,
                        v,
                        out,
                        hv_partials,
                        hv_scratch,
                    );
                    Ok(())
                },
                &ws.diag_h,
                &ws.rhs,
                &pcg_cfg,
                &mut ws.pcg_ws,
                &mut ws.step_dir,
            )?;
            cg_iters_total += cg_iters;

            let mut g_dot_d = dot(&ws.grad, &ws.step_dir)?;
            if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
                // Descent safeguard: preconditioned steepest descent.
                for j in 0..d {
                    ws.step_dir[j] = -ws.grad[j] / ws.diag_h[j];
                }
                g_dot_d = dot(&ws.grad, &ws.step_dir)?;
            }

            // Backtracking Armijo line search (zero allocations).
            // Near the floating-point floor of J(theta), 1-ULP rounding in J can mask
            // the quadratic decrease of an exact full Newton step; when that happens,
            // accept alpha = 1.0 if it strictly decreases ||g||_inf.
            let j_tol = 16.0 * f64::EPSILON * (1.0 + j_val.abs());
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for ls_step in 0..60 {
                for ((tn, &th), &sd) in ws
                    .theta_next
                    .iter_mut()
                    .zip(theta.iter())
                    .zip(ws.step_dir.iter())
                {
                    *tn = th + alpha * sd;
                }
                let j_next = eval_objective_into(
                    solve_data,
                    y,
                    n,
                    p,
                    &ws.theta_next,
                    fit_intercept,
                    &lambdas,
                    n_threads,
                    &mut ws.obj_partials,
                );
                if j_next.is_finite() && j_next <= j_val + self.config.armijo_c1 * alpha * g_dot_d {
                    accepted = true;
                    break;
                }
                if ls_step == 0
                    && j_next.is_finite()
                    && j_next <= j_val + j_tol
                    && -g_dot_d <= 1e3 * j_tol
                {
                    let cand = ws.theta_next.clone();
                    eval_obj_grad_weights_into(
                        solve_data,
                        y,
                        n,
                        p,
                        &cand,
                        fit_intercept,
                        &lambdas,
                        n_threads,
                        &mut ws,
                    );
                    let cand_g_inf = norm_inf(&ws.grad);
                    if cand_g_inf < g_inf {
                        accepted = true;
                        break;
                    }
                }
                alpha *= self.config.armijo_rho;
            }

            if !accepted {
                if g_inf <= 10.0 * self.config.grad_tol {
                    converged = true;
                    n_iter = iter + 1;
                    break;
                }
                return Err(CreditscoreError::ConvergenceFailure {
                    algorithm: "Newton-CG".to_string(),
                    iterations: iter + 1,
                    residual: g_orig_inf,
                });
            }

            let step_inf = alpha * norm_inf(&ws.step_dir);
            let theta_inf = norm_inf(&theta);
            theta.copy_from_slice(&ws.theta_next);
            n_iter = iter + 1;

            if g_inf <= 10.0 * self.config.grad_tol
                && step_inf <= self.config.step_tol * (1.0 + theta_inf)
            {
                eval_obj_grad_weights_into(
                    solve_data,
                    y,
                    n,
                    p,
                    &theta,
                    fit_intercept,
                    &lambdas,
                    n_threads,
                    &mut ws,
                );
                let post_grad_inf = norm_inf(&ws.grad);
                if post_grad_inf <= 10.0 * self.config.grad_tol {
                    converged = true;
                    break;
                }
            }
        }

        // Final evaluation at converged parameters to refresh weights, gradient, and exact NLL.
        let (final_nll, _final_j) = eval_obj_grad_weights_into(
            solve_data,
            y,
            n,
            p,
            &theta,
            fit_intercept,
            &lambdas,
            n_threads,
            &mut ws,
        );
        let final_grad_cs_inf = norm_inf(&ws.grad);
        let final_grad_inf = orig_grad_norm_inf(
            &ws.grad,
            &col_means,
            &col_scales,
            fit_intercept,
            use_scaling,
        );
        if final_grad_cs_inf <= self.config.grad_tol {
            converged = true;
        }
        if !converged {
            return Err(CreditscoreError::ConvergenceFailure {
                algorithm: "Newton-CG".to_string(),
                iterations: n_iter,
                residual: final_grad_inf,
            });
        }

        // Post-convergence Hessian assembly and inversion in the well-conditioned solve frame,
        // then exact congruence transformation back to original coordinates when scaled.
        let i_obs = assemble_fisher_info(solve_data, &ws.weights, n, p, fit_intercept, n_threads)?;
        let mut h_mat = i_obs.clone();
        for (j, &lj) in lambdas.iter().enumerate() {
            let idx = offset + j;
            let cur = h_mat.get(idx, idx)?;
            h_mat.set(idx, idx, cur + lj)?;
        }

        let h_inv = match cholesky(&h_mat) {
            Ok(chol) => cholesky_inverse(&chol)?,
            Err(_) => {
                let lu = lu_decompose(&h_mat)?;
                lu_inverse(&lu)?
            }
        };

        let cov_solve = match self.config.covariance_type {
            CovarianceType::InverseHessian => h_inv.clone(),
            CovarianceType::Sandwich => {
                let mut sand = h_inv.matmul(&i_obs)?.matmul(&h_inv)?;
                // Symmetrize exact rounding residuals.
                for a in 0..d {
                    for b in (a + 1)..d {
                        let avg = 0.5 * (sand.get(a, b)? + sand.get(b, a)?);
                        sand.set(a, b, avg)?;
                        sand.set(b, a, avg)?;
                    }
                }
                sand
            }
        };

        // Effective degrees of freedom is similarity-invariant: tr(H_raw^{-1} I_raw) = tr(H_cs^{-1} I_cs).
        let mut df_terms = Vec::with_capacity(d * d);
        let h_inv_slice = h_inv.as_slice();
        let i_obs_slice = i_obs.as_slice();
        for a in 0..d {
            for b in 0..d {
                df_terms.push(h_inv_slice[a * d + b] * i_obs_slice[b * d + a]);
            }
        }
        let effective_df = kahan_sum(&df_terms);

        let (theta_orig, covariance) = if use_scaling {
            let mut orig = vec![0.0_f64; d];
            if fit_intercept {
                let mut shift_s = 0.0_f64;
                let mut shift_c = 0.0_f64;
                for j in 0..p {
                    let bj = theta[1 + j] / col_scales[j];
                    orig[1 + j] = bj;
                    neumaier_add(&mut shift_s, &mut shift_c, col_means[j] * bj);
                }
                orig[0] = theta[0] - (shift_s + shift_c);
            } else {
                for j in 0..p {
                    orig[j] = theta[j] / col_scales[j];
                }
            }
            let t_mat = build_unscale_matrix(&col_means, &col_scales, fit_intercept)?;
            let t_trans = t_mat.transpose()?;
            let mut cov_raw = t_mat.matmul(&cov_solve)?.matmul(&t_trans)?;
            for a in 0..d {
                for b in (a + 1)..d {
                    let avg = 0.5 * (cov_raw.get(a, b)? + cov_raw.get(b, a)?);
                    cov_raw.set(a, b, avg)?;
                    cov_raw.set(b, a, avg)?;
                }
            }
            (orig, cov_raw)
        } else {
            (theta, cov_solve)
        };

        let mut std_errors = Vec::with_capacity(d);
        let mut z_stats = Vec::with_capacity(d);
        let mut p_values = Vec::with_capacity(d);
        for (j, &th_j) in theta_orig.iter().enumerate() {
            let var_j = covariance.get(j, j)?;
            if !var_j.is_finite() || var_j < -1e-12 {
                return Err(CreditscoreError::SingularMatrix {
                    context: format!(
                        "LogisticRegression::fit negative variance at parameter {j} ({var_j:.3e})"
                    ),
                });
            }
            let se = var_j.max(0.0).sqrt();
            let z = if se > 0.0 { th_j / se } else { 0.0 };
            let pv = (2.0 * norm_sf(z.abs())?).clamp(0.0, 1.0);
            std_errors.push(se);
            z_stats.push(z);
            p_values.push(pv);
        }

        let intercept = if fit_intercept { theta_orig[0] } else { 0.0 };
        let coefficients = theta_orig[offset..].to_vec();

        // Direct unpenalized log-likelihood avoids catastrophic cancellation at large lambda.
        // Nested null model is intercept-only when `fit_intercept == true`, or p_i = 0.5
        // (theta = 0 => l_0 = -N * ln 2) when `fit_intercept == false`.
        let log_likelihood = -final_nll;
        let null_log_likelihood = if fit_intercept {
            let y_bar = (n_bads as f64) / (n as f64);
            (n_bads as f64) * y_bar.ln() + (n_goods as f64) * (1.0 - y_bar).ln()
        } else {
            -(n as f64) * std::f64::consts::LN_2
        };
        let deviance = -2.0 * log_likelihood;
        let null_deviance = -2.0 * null_log_likelihood;
        let lr_stat = null_deviance - deviance;
        let lr_p_value = chi2_sf(lr_stat.max(0.0), p as f64)?;
        let aic = deviance + 2.0 * effective_df;
        let bic = deviance + effective_df * (n as f64).ln();
        let mcfadden_r2 = 1.0 - (log_likelihood / null_log_likelihood);

        Ok(LogisticFit {
            intercept,
            coefficients,
            std_errors,
            z_stats,
            p_values,
            covariance,
            log_likelihood,
            null_log_likelihood,
            deviance,
            null_deviance,
            lr_stat,
            lr_p_value,
            effective_df,
            aic,
            bic,
            mcfadden_r2,
            n_obs: n,
            n_iter,
            cg_iters_total,
            grad_norm_inf: final_grad_inf,
            converged,
            l2_lambda: lambda,
            fit_intercept,
            covariance_type: self.config.covariance_type,
        })
    }
}
