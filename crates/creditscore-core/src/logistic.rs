//! L2-regularized Newton-CG Logistic Regression with exact Hessian inference.
//!
//! Reference: `docs/MATH_SPEC.md` §3.1–3.4; Nocedal & Wright (2006) Ch. 7;
//! Lin, Weng & Keerthi (2008); Hosmer, Lemeshow & Sturdivant (2013).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use crate::error::{CreditscoreError, Result};
use crate::linalg::{
    axpy_f64_unrolled4, cholesky, cholesky_inverse, cholesky_solve, dot, dot_f64_unrolled4,
    kahan_sum, lu_decompose, lu_inverse, neumaier_add, norm2, norm_inf, pcg_solve_in_place, Matrix,
    PcgConfig, PcgWorkspace, WelfordAccumulator,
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

/// Dimension threshold below which exact Newton-Cholesky steps (single fused
/// gradient+Hessian pass per iteration) are used instead of matrix-free PCG.
const DIRECT_NEWTON_MAX_DIM: usize = 128;

/// Pre-allocated flat workspace buffers reused across all outer Newton, inner PCG,
/// and Armijo backtracking line-search iterations (zero heap allocations in the hot loop).
struct NewtonWorkspace {
    weights: Vec<f64>,
    grad: Vec<f64>,
    cand_grad: Vec<f64>,
    diag_h: Vec<f64>,
    rhs: Vec<f64>,
    step_dir: Vec<f64>,
    theta_next: Vec<f64>,
    i_obs: Vec<f64>,
    cand_i_obs: Vec<f64>,
    pcg_ws: PcgWorkspace,
    /// Flat per-thread objective partials (len `n_threads`).
    obj_partials: Vec<f64>,
    /// Flat per-thread `(nll, grad[d], diag_h[d])` outputs (len `n_threads * (1 + 2 * d)`).
    ogw_partials: Vec<f64>,
    /// Flat per-thread scratch `[g_s, g_c, h_s, h_c, blk_g, blk_h]` (len `n_threads * 6 * d`).
    ogw_scratch: Vec<f64>,
    /// Flat per-thread `(nll, grad[d], hess[d * d])` outputs (len `n_threads * (1 + d + d * d)`).
    ogh_partials: Vec<f64>,
    /// Flat per-thread scratch for fused grad+Hessian chunk accumulation.
    ogh_scratch: Vec<f64>,
    /// Flat per-thread `H * v` outputs (len `n_threads * d`).
    hv_partials: Vec<f64>,
    /// Flat per-thread scratch `[acc_s, acc_c, blk_acc]` (len `n_threads * 3 * d`).
    hv_scratch: Vec<f64>,
}

impl NewtonWorkspace {
    fn new(n: usize, d: usize, n_threads: usize, use_direct: bool) -> Self {
        let nt = n_threads.max(1);
        let dd = if use_direct { d * d } else { 0 };
        let ogh_part_len = if use_direct { nt * (1 + d + dd) } else { 0 };
        // Scratch per thread: g_s[d], g_c[d], blk_g[d], h_s[dd], h_c[dd], blk_h[dd].
        let ogh_scratch_len = if use_direct { nt * (3 * d + 3 * dd) } else { 0 };
        Self {
            weights: vec![0.0_f64; if use_direct { 0 } else { n }],
            grad: vec![0.0_f64; d],
            cand_grad: vec![0.0_f64; if use_direct { d } else { 0 }],
            diag_h: vec![0.0_f64; d],
            rhs: vec![0.0_f64; d],
            step_dir: vec![0.0_f64; d],
            theta_next: vec![0.0_f64; d],
            i_obs: vec![0.0_f64; dd],
            cand_i_obs: vec![0.0_f64; dd],
            pcg_ws: PcgWorkspace::with_dim(if use_direct { 0 } else { d }),
            obj_partials: vec![0.0_f64; nt],
            ogw_partials: vec![0.0_f64; if use_direct { 0 } else { nt * (1 + 2 * d) }],
            ogw_scratch: vec![0.0_f64; if use_direct { 0 } else { nt * 6 * d }],
            ogh_partials: vec![0.0_f64; ogh_part_len],
            ogh_scratch: vec![0.0_f64; ogh_scratch_len],
            hv_partials: vec![0.0_f64; if use_direct { 0 } else { nt * d }],
            hv_scratch: vec![0.0_f64; if use_direct { 0 } else { nt * 3 * d }],
        }
    }
}

/// Chunk kernel for objective $J(\theta)$ alone (zero heap allocations).
#[inline]
fn eval_objective_chunk(
    data: &[f64],
    y: &[u8],
    start: usize,
    end: usize,
    p: usize,
    theta: &[f64],
    fit_intercept: bool,
) -> f64 {
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = if fit_intercept { &theta[1..] } else { theta };
    let mut s = 0.0_f64;
    let mut c = 0.0_f64;
    for i in start..end {
        let row = &data[i * p..(i + 1) * p];
        let eta = b0 + dot_f64_unrolled4(row, betas);
        let term = softplus(eta) - (y[i] as f64) * eta;
        neumaier_add(&mut s, &mut c, term);
    }
    s + c
}

/// Chunk kernel for fused `(nll, grad, I_obs)` accumulation over rows `start..end`
/// using 128-row blocked 4x-unrolled FMA-friendly updates and Neumaier outer folding.
/// Avoids copying `xtilde` per row and skips writing the `N`-element weight vector.
#[allow(clippy::too_many_arguments)]
fn eval_ogh_chunk(
    data: &[f64],
    y: &[u8],
    start: usize,
    end: usize,
    p: usize,
    theta: &[f64],
    fit_intercept: bool,
    out_slot: &mut [f64],
    scratch: &mut [f64],
) {
    let offset = usize::from(fit_intercept);
    let d = p + offset;
    let dd = d * d;
    let b0 = if fit_intercept { theta[0] } else { 0.0 };
    let betas = &theta[offset..];

    scratch.fill(0.0);
    let (g_s, rest) = scratch.split_at_mut(d);
    let (g_c, rest) = rest.split_at_mut(d);
    let (blk_g, rest) = rest.split_at_mut(d);
    let (h_s, rest) = rest.split_at_mut(dd);
    let (h_c, blk_h) = rest.split_at_mut(dd);

    let mut nll_s = 0.0_f64;
    let mut nll_c = 0.0_f64;
    let mut idx = start;
    while idx < end {
        let blk_end = (idx + ACCUM_BLOCK).min(end);
        let mut blk_nll = 0.0_f64;
        blk_g.fill(0.0);
        blk_h.fill(0.0);

        for i in idx..blk_end {
            let row = &data[i * p..(i + 1) * p];
            let eta = b0 + dot_f64_unrolled4(row, betas);
            let yi = y[i] as f64;

            // Single exp() fused evaluation of sigmoid, variance, and softplus.
            let abs_eta = eta.abs();
            let e = (-abs_eta).exp();
            let inv_denom = 1.0 / (1.0 + e);
            let pi = if eta >= 0.0 { inv_denom } else { e * inv_denom };
            let wi = e * inv_denom * inv_denom;
            let diff = pi - yi;

            let sp_tail = if abs_eta > 36.0 { 0.0 } else { e.ln_1p() };
            blk_nll += (eta.max(0.0) + sp_tail) - yi * eta;

            // Branchless 128-row block accumulation (folded via Neumaier once per block).
            if fit_intercept {
                blk_g[0] += diff;
                blk_h[0] += wi;
                axpy_f64_unrolled4(&mut blk_h[1..d], wi, row);
            }
            axpy_f64_unrolled4(&mut blk_g[offset..], diff, row);
            for a in 0..p {
                let w_xa = wi * row[a];
                let row_off = (offset + a) * d + offset + a;
                let dst = &mut blk_h[row_off..row_off + (p - a)];
                for (h_cell, &rb) in dst.iter_mut().zip(&row[a..p]) {
                    *h_cell += w_xa * rb;
                }
            }
        }

        neumaier_add(&mut nll_s, &mut nll_c, blk_nll);
        for j in 0..d {
            neumaier_add(&mut g_s[j], &mut g_c[j], blk_g[j]);
        }
        for a in 0..d {
            for b in a..d {
                let pos = a * d + b;
                neumaier_add(&mut h_s[pos], &mut h_c[pos], blk_h[pos]);
            }
        }
        idx = blk_end;
    }

    out_slot[0] = nll_s + nll_c;
    for j in 0..d {
        out_slot[1 + j] = g_s[j] + g_c[j];
    }
    let h_out = &mut out_slot[1 + d..1 + d + dd];
    for a in 0..d {
        for b in a..d {
            let val = h_s[a * d + b] + h_c[a * d + b];
            h_out[a * d + b] = val;
            h_out[b * d + a] = val;
        }
    }
}

#[derive(Clone, Copy)]
enum DirectJobKind {
    Idle,
    EvalOgh,
    EvalObj,
    Shutdown,
}

struct DirectSharedJob {
    kind: DirectJobKind,
    theta: Vec<f64>,
    ogh_partials: Vec<f64>,
    obj_partials: Vec<f64>,
}

/// Signal workers to shut down on drop (including early error returns or panics).
struct DirectShutdownGuard<'a> {
    job: &'a Mutex<DirectSharedJob>,
    epoch: &'a AtomicU64,
}

impl Drop for DirectShutdownGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.job.lock() {
            g.kind = DirectJobKind::Shutdown;
        }
        self.epoch.fetch_add(1, Ordering::Release);
    }
}

type DirectNewtonOutcome = (usize, f64, f64, f64, bool);
type OghDispatch<'a> = dyn FnMut(&[f64], &mut [f64], &mut [f64]) -> (f64, f64) + 'a;

/// Solve L2-regularized logistic regression for `d <= DIRECT_NEWTON_MAX_DIM` using
/// exact Newton-Cholesky steps inside ONE persistent `std::thread::scope` worker pool
/// (1 OS thread spawn wave for the entire fit, zero per-iteration spawning overhead,
/// speculative full-step `(nll, obj, grad, I_obs)` evaluation, zero heap allocations
/// inside the optimization loop).
///
/// Returns `Ok(None)` if the Hessian is indefinite/singular so the caller can fall back
/// cleanly to the safeguarded Newton-PCG solver.
#[allow(clippy::too_many_arguments)]
fn fit_direct_newton_cholesky(
    solve_data: &[f64],
    y: &[u8],
    n: usize,
    p: usize,
    fit_intercept: bool,
    lambdas: &[f64],
    col_means: &[f64],
    col_scales: &[f64],
    use_scaling: bool,
    n_threads: usize,
    cfg: &LogisticConfig,
    theta: &mut [f64],
    ws: &mut NewtonWorkspace,
) -> Result<Option<DirectNewtonOutcome>> {
    let offset = usize::from(fit_intercept);
    let d = p + offset;
    let dd = d * d;
    let stride_ogh_out = 1 + d + dd;
    let stride_ogh_scratch = 3 * d + 3 * dd;

    let use_pool = n_threads > 1 && n >= 4096;
    let chunk = if use_pool { n.div_ceil(n_threads) } else { n };
    let active_threads = if use_pool { n.div_ceil(chunk) } else { 1 };

    let apply_penalty = |th: &[f64], nll: f64, grad_out: &mut [f64]| -> f64 {
        let betas = &th[offset..];
        let mut pen_s = 0.0_f64;
        let mut pen_c = 0.0_f64;
        for (j, (&bj, &lj)) in betas.iter().zip(lambdas.iter()).enumerate() {
            neumaier_add(&mut pen_s, &mut pen_c, lj * bj * bj);
            grad_out[offset + j] += lj * bj;
        }
        nll + 0.5 * (pen_s + pen_c)
    };

    let penalty_only = |th: &[f64]| -> f64 {
        let betas = &th[offset..];
        let mut pen_s = 0.0_f64;
        let mut pen_c = 0.0_f64;
        for (&bj, &lj) in betas.iter().zip(lambdas.iter()) {
            neumaier_add(&mut pen_s, &mut pen_c, lj * bj * bj);
        }
        0.5 * (pen_s + pen_c)
    };

    let run_optimization = |dispatch_ogh: &mut OghDispatch<'_>,
                            dispatch_obj: &mut dyn FnMut(&[f64]) -> f64,
                            theta: &mut [f64],
                            grad: &mut Vec<f64>,
                            cand_grad: &mut Vec<f64>,
                            rhs: &mut [f64],
                            step_dir: &mut [f64],
                            theta_next: &mut [f64],
                            i_obs: &mut Vec<f64>,
                            cand_i_obs: &mut Vec<f64>|
     -> Result<Option<DirectNewtonOutcome>> {
        let (mut nll, mut j_val) = dispatch_ogh(theta, grad, i_obs);
        let mut n_iter = 0usize;
        let mut converged = false;
        let mut h_mat_buf = vec![0.0_f64; dd];

        for iter in 0..cfg.max_iter {
            let g_inf = norm_inf(grad);
            let g_orig_inf =
                orig_grad_norm_inf(grad, col_means, col_scales, fit_intercept, use_scaling);
            if g_inf <= cfg.grad_tol && g_orig_inf <= cfg.grad_tol {
                converged = true;
                n_iter = iter;
                break;
            }

            h_mat_buf.copy_from_slice(i_obs);
            for (j, &lj) in lambdas.iter().enumerate() {
                let idx = offset + j;
                h_mat_buf[idx * d + idx] += lj;
            }
            let h_mat = Matrix::from_vec(d, d, h_mat_buf)?;
            let chol = match cholesky(&h_mat) {
                Ok(c) => c,
                Err(_) => return Ok(None),
            };
            h_mat_buf = h_mat.into_vec_internal();
            for j in 0..d {
                rhs[j] = -grad[j];
            }
            let step_vec = match cholesky_solve(&chol, rhs) {
                Ok(s) => s,
                Err(_) => return Ok(None),
            };
            step_dir.copy_from_slice(&step_vec);

            let mut g_dot_d = dot(grad, step_dir)?;
            if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
                for j in 0..d {
                    let diag = h_mat_buf[j * d + j].max(1e-15);
                    step_dir[j] = -grad[j] / diag;
                }
                g_dot_d = dot(grad, step_dir)?;
            }

            let j_tol = 16.0 * f64::EPSILON * (1.0 + j_val.abs());

            // Speculative full Newton step (alpha = 1.0): evaluates (nll, obj, grad, I_obs)
            // in one fused pass so accepted steps reuse grad and I_obs for the next iteration.
            for ((tn, &th), &sd) in theta_next.iter_mut().zip(theta.iter()).zip(step_dir.iter()) {
                *tn = th + sd;
            }
            let (cand_nll, cand_j) = dispatch_ogh(theta_next, cand_grad, cand_i_obs);
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            let mut have_cand_ogh = false;

            if cand_j.is_finite() && cand_j <= j_val + cfg.armijo_c1 * g_dot_d {
                accepted = true;
                have_cand_ogh = true;
            } else if cand_j.is_finite() && cand_j <= j_val + j_tol && -g_dot_d <= 1e3 * j_tol {
                let cand_g_inf = norm_inf(cand_grad);
                if cand_g_inf < g_inf {
                    accepted = true;
                    have_cand_ogh = true;
                }
            }

            if !accepted {
                // Rare backtracking fallback uses cheap objective-only passes.
                alpha = cfg.armijo_rho;
                for _ in 1..60 {
                    for ((tn, &th), &sd) in
                        theta_next.iter_mut().zip(theta.iter()).zip(step_dir.iter())
                    {
                        *tn = th + alpha * sd;
                    }
                    let j_next = dispatch_obj(theta_next);
                    if j_next.is_finite() && j_next <= j_val + cfg.armijo_c1 * alpha * g_dot_d {
                        accepted = true;
                        break;
                    }
                    alpha *= cfg.armijo_rho;
                }
            }

            if !accepted {
                if g_inf <= 10.0 * cfg.grad_tol {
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

            let step_inf = alpha * norm_inf(step_dir);
            let theta_inf = norm_inf(theta);
            theta.copy_from_slice(theta_next);
            n_iter = iter + 1;

            if have_cand_ogh {
                nll = cand_nll;
                j_val = cand_j;
                std::mem::swap(grad, cand_grad);
                std::mem::swap(i_obs, cand_i_obs);
            } else {
                let (rn, rj) = dispatch_ogh(theta, grad, i_obs);
                nll = rn;
                j_val = rj;
            }

            if g_inf <= 10.0 * cfg.grad_tol && step_inf <= cfg.step_tol * (1.0 + theta_inf) {
                converged = true;
                break;
            }
        }

        let final_grad_cs_inf = norm_inf(grad);
        let final_grad_inf =
            orig_grad_norm_inf(grad, col_means, col_scales, fit_intercept, use_scaling);
        if final_grad_cs_inf <= cfg.grad_tol {
            converged = true;
        }
        // If column scaling amplifies the irreducible binary64 gradient floor above grad_tol,
        // hand off to the PCG polishing loop to satisfy the original-coordinate KKT check.
        if use_scaling && final_grad_inf > cfg.grad_tol {
            return Ok(None);
        }
        Ok(Some((n_iter, nll, j_val, final_grad_inf, converged)))
    };

    if active_threads <= 1 {
        let ogh_p = &mut ws.ogh_partials[..stride_ogh_out];
        let ogh_s = &mut ws.ogh_scratch[..stride_ogh_scratch];
        let mut dispatch_ogh =
            |th: &[f64], grad_out: &mut [f64], i_obs_out: &mut [f64]| -> (f64, f64) {
                eval_ogh_chunk(solve_data, y, 0, n, p, th, fit_intercept, ogh_p, ogh_s);
                let nll = ogh_p[0];
                grad_out.copy_from_slice(&ogh_p[1..1 + d]);
                i_obs_out.copy_from_slice(&ogh_p[1 + d..1 + d + dd]);
                let obj = apply_penalty(th, nll, grad_out);
                (nll, obj)
            };
        let mut dispatch_obj = |th: &[f64]| -> f64 {
            let nll = eval_objective_chunk(solve_data, y, 0, n, p, th, fit_intercept);
            nll + penalty_only(th)
        };
        return run_optimization(
            &mut dispatch_ogh,
            &mut dispatch_obj,
            theta,
            &mut ws.grad,
            &mut ws.cand_grad,
            &mut ws.rhs,
            &mut ws.step_dir,
            &mut ws.theta_next,
            &mut ws.i_obs,
            &mut ws.cand_i_obs,
        );
    }

    // Persistent scoped worker pool with dynamic tile work-stealing across heterogeneous
    // P/E cores: spawns (active_threads - 1) OS threads ONCE for the entire fit() call.
    const TILE_ROWS: usize = 4096;
    let n_tiles = n.div_ceil(TILE_ROWS);
    let job = Mutex::new(DirectSharedJob {
        kind: DirectJobKind::Idle,
        theta: vec![0.0_f64; d],
        ogh_partials: std::mem::take(&mut ws.ogh_partials),
        obj_partials: std::mem::take(&mut ws.obj_partials),
    });
    let epoch = AtomicU64::new(0);
    let next_tile = AtomicUsize::new(n_tiles);
    let done = AtomicUsize::new(0);

    let ogh_scratch_active = &mut ws.ogh_scratch[..active_threads * stride_ogh_scratch];
    let (ogh_s0, ogh_s_rest) = ogh_scratch_active.split_at_mut(stride_ogh_scratch);
    let mut main_ogh_out = vec![0.0_f64; stride_ogh_out];
    let mut main_tile_ogh = vec![0.0_f64; stride_ogh_out];

    let accumulate_ogh_tile = |dst: &mut [f64], tile: &[f64]| {
        for (a, &b) in dst.iter_mut().zip(tile.iter()) {
            *a += b;
        }
    };

    let result = thread::scope(|sc| {
        let _guard = DirectShutdownGuard {
            job: &job,
            epoch: &epoch,
        };
        let n_workers = active_threads - 1;
        let mut handles = Vec::with_capacity(n_workers);

        for (w_idx, sc_slot) in ogh_s_rest.chunks_mut(stride_ogh_scratch).enumerate() {
            let tid = w_idx + 1;
            let job_ref = &job;
            let epoch_ref = &epoch;
            let next_tile_ref = &next_tile;
            let done_ref = &done;
            handles.push(sc.spawn(move || {
                let mut seen_epoch = 0u64;
                let mut local_theta = vec![0.0_f64; d];
                let mut local_ogh = vec![0.0_f64; stride_ogh_out];
                let mut tile_ogh = vec![0.0_f64; stride_ogh_out];
                loop {
                    let mut spins = 0u32;
                    let cur = loop {
                        let e = epoch_ref.load(Ordering::Acquire);
                        if e != seen_epoch {
                            break e;
                        }
                        if spins < 4096 {
                            std::hint::spin_loop();
                            spins += 1;
                        } else {
                            thread::yield_now();
                        }
                    };
                    seen_epoch = cur;

                    let kind = match job_ref.lock() {
                        Ok(g) => {
                            if matches!(g.kind, DirectJobKind::Shutdown) {
                                break;
                            }
                            local_theta.copy_from_slice(&g.theta);
                            g.kind
                        }
                        Err(_) => break,
                    };

                    match kind {
                        DirectJobKind::EvalOgh => {
                            local_ogh.fill(0.0);
                            loop {
                                let t_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                                if t_idx >= n_tiles {
                                    break;
                                }
                                let start = t_idx * TILE_ROWS;
                                let end = (start + TILE_ROWS).min(n);
                                eval_ogh_chunk(
                                    solve_data,
                                    y,
                                    start,
                                    end,
                                    p,
                                    &local_theta,
                                    fit_intercept,
                                    &mut tile_ogh,
                                    sc_slot,
                                );
                                for (a, &b) in local_ogh.iter_mut().zip(tile_ogh.iter()) {
                                    *a += b;
                                }
                            }
                            if let Ok(mut g) = job_ref.lock() {
                                let lo = tid * stride_ogh_out;
                                g.ogh_partials[lo..lo + stride_ogh_out].copy_from_slice(&local_ogh);
                            }
                        }
                        DirectJobKind::EvalObj => {
                            let mut val = 0.0_f64;
                            loop {
                                let t_idx = next_tile_ref.fetch_add(1, Ordering::Relaxed);
                                if t_idx >= n_tiles {
                                    break;
                                }
                                let start = t_idx * TILE_ROWS;
                                let end = (start + TILE_ROWS).min(n);
                                val += eval_objective_chunk(
                                    solve_data,
                                    y,
                                    start,
                                    end,
                                    p,
                                    &local_theta,
                                    fit_intercept,
                                );
                            }
                            if let Ok(mut g) = job_ref.lock() {
                                g.obj_partials[tid] = val;
                            }
                        }
                        DirectJobKind::Idle | DirectJobKind::Shutdown => {}
                    }
                    done_ref.fetch_add(1, Ordering::Release);
                }
            }));
        }

        let wait_workers = |done_ref: &AtomicUsize| {
            let mut spins = 0u32;
            while done_ref.load(Ordering::Acquire) < n_workers {
                if spins < 4096 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
        };

        let mut dispatch_ogh =
            |th: &[f64], grad_out: &mut [f64], i_obs_out: &mut [f64]| -> (f64, f64) {
                if let Ok(mut g) = job.lock() {
                    g.kind = DirectJobKind::EvalOgh;
                    g.theta.copy_from_slice(th);
                }
                next_tile.store(0, Ordering::Release);
                done.store(0, Ordering::Release);
                epoch.fetch_add(1, Ordering::Release);

                main_ogh_out.fill(0.0);
                loop {
                    let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= n_tiles {
                        break;
                    }
                    let start = t_idx * TILE_ROWS;
                    let end = (start + TILE_ROWS).min(n);
                    eval_ogh_chunk(
                        solve_data,
                        y,
                        start,
                        end,
                        p,
                        th,
                        fit_intercept,
                        &mut main_tile_ogh,
                        ogh_s0,
                    );
                    accumulate_ogh_tile(&mut main_ogh_out, &main_tile_ogh);
                }
                wait_workers(&done);

                let mut nll_s = 0.0_f64;
                let mut nll_c = 0.0_f64;
                grad_out.fill(0.0);
                i_obs_out.fill(0.0);

                neumaier_add(&mut nll_s, &mut nll_c, main_ogh_out[0]);
                for j in 0..d {
                    grad_out[j] += main_ogh_out[1 + j];
                }
                let h0 = &main_ogh_out[1 + d..1 + d + dd];
                for idx in 0..dd {
                    i_obs_out[idx] += h0[idx];
                }

                if let Ok(g) = job.lock() {
                    for slot in g.ogh_partials[stride_ogh_out..active_threads * stride_ogh_out]
                        .chunks_exact(stride_ogh_out)
                    {
                        neumaier_add(&mut nll_s, &mut nll_c, slot[0]);
                        for j in 0..d {
                            grad_out[j] += slot[1 + j];
                        }
                        let h_part = &slot[1 + d..1 + d + dd];
                        for idx in 0..dd {
                            i_obs_out[idx] += h_part[idx];
                        }
                    }
                }
                let nll = nll_s + nll_c;
                let obj = apply_penalty(th, nll, grad_out);
                (nll, obj)
            };

        let mut dispatch_obj = |th: &[f64]| -> f64 {
            if let Ok(mut g) = job.lock() {
                g.kind = DirectJobKind::EvalObj;
                g.theta.copy_from_slice(th);
            }
            next_tile.store(0, Ordering::Release);
            done.store(0, Ordering::Release);
            epoch.fetch_add(1, Ordering::Release);

            let mut p0 = 0.0_f64;
            loop {
                let t_idx = next_tile.fetch_add(1, Ordering::Relaxed);
                if t_idx >= n_tiles {
                    break;
                }
                let start = t_idx * TILE_ROWS;
                let end = (start + TILE_ROWS).min(n);
                p0 += eval_objective_chunk(solve_data, y, start, end, p, th, fit_intercept);
            }
            wait_workers(&done);

            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            neumaier_add(&mut s, &mut c, p0);
            if let Ok(g) = job.lock() {
                for &pv in &g.obj_partials[1..active_threads] {
                    neumaier_add(&mut s, &mut c, pv);
                }
            }
            (s + c) + penalty_only(th)
        };

        let out = run_optimization(
            &mut dispatch_ogh,
            &mut dispatch_obj,
            theta,
            &mut ws.grad,
            &mut ws.cand_grad,
            &mut ws.rhs,
            &mut ws.step_dir,
            &mut ws.theta_next,
            &mut ws.i_obs,
            &mut ws.cand_i_obs,
        );

        // Explicit shutdown + join all workers before exiting scope.
        if let Ok(mut g) = job.lock() {
            g.kind = DirectJobKind::Shutdown;
        }
        epoch.fetch_add(1, Ordering::Release);
        for h in handles {
            let _ = h.join();
        }
        out
    });

    if let Ok(mut g) = job.into_inner() {
        ws.ogh_partials = std::mem::take(&mut g.ogh_partials);
        ws.obj_partials = std::mem::take(&mut g.obj_partials);
    }
    result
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

        let use_direct = d <= DIRECT_NEWTON_MAX_DIM;
        let mut ws = NewtonWorkspace::new(n, d, n_threads, use_direct);
        let mut n_iter = 0usize;
        let mut cg_iters_total = 0usize;
        let mut converged = false;
        let mut direct_done: Option<(f64, f64, Matrix)> = None;

        if use_direct {
            let theta_init = if use_scaling {
                Some(theta.clone())
            } else {
                None
            };
            if let Some((d_iter, d_nll, _d_j, d_grad_inf, d_conv)) = fit_direct_newton_cholesky(
                solve_data,
                y,
                n,
                p,
                fit_intercept,
                &lambdas,
                &col_means,
                &col_scales,
                use_scaling,
                n_threads,
                &self.config,
                &mut theta,
                &mut ws,
            )? {
                if !d_conv {
                    return Err(CreditscoreError::ConvergenceFailure {
                        algorithm: "Newton-CG".to_string(),
                        iterations: d_iter,
                        residual: d_grad_inf,
                    });
                }
                n_iter = d_iter;
                converged = true;
                let i_obs = Matrix::from_vec(d, d, std::mem::take(&mut ws.i_obs))?;
                direct_done = Some((d_nll, d_grad_inf, i_obs));
            } else {
                // Rare indefinite/singular Hessian or scaled-gradient floor fallback:
                // restore initial iterate and allocate PCG workspace slices.
                if let Some(orig_init) = theta_init {
                    theta = orig_init;
                }
                ws = NewtonWorkspace::new(n, d, n_threads, false);
            }
        }

        let (final_nll, final_grad_inf, i_obs) = if let Some(done) = direct_done {
            done
        } else {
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
                    if j_next.is_finite()
                        && j_next <= j_val + self.config.armijo_c1 * alpha * g_dot_d
                    {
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
            let (fnll, _final_j) = eval_obj_grad_weights_into(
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
            let fgrad_inf = orig_grad_norm_inf(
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
                    residual: fgrad_inf,
                });
            }

            // Post-convergence Hessian assembly in the well-conditioned solve frame.
            let fisher =
                assemble_fisher_info(solve_data, &ws.weights, n, p, fit_intercept, n_threads)?;
            (fnll, fgrad_inf, fisher)
        };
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
