#!/usr/bin/env python3
"""Independent Python benchmark & numerical parity oracle for creditscore-rs.

Uses idiomatic vectorized NumPy / SciPy / scikit-learn / statsmodels routines:
  - Optimal monotonic WoE/IV DP binning (vectorized NumPy prefix tables)
  - L2 logistic regression via scikit-learn `LogisticRegression(solver="newton-cg")`
    (plus `statsmodels.api.Logit` for unpenalized MLE inference parity)
  - AUROC via `sklearn.metrics.roc_auc_score` + exact tie-block DeLong SE
  - KS via `scipy.stats.ks_2samp` + `scipy.stats.kstwobign`
  - Hosmer-Lemeshow chi2 via `scipy.stats.chi2.sf`
  - Brier score via `sklearn.metrics.brier_score_loss` + Spiegelhalter z
  - PSI & asymptotic chi2 test via `scipy.stats.chi2`
  - Basel binomial exact backtest via `scipy.stats.binomtest` / `scipy.stats.beta`
  - Basel Vasicek correlated exact integral via `scipy.integrate.quad`
  - Stratified bootstrap (200 replicates) using vectorized NumPy unique-block counting

Modes:
  --mode bench   (default) Runs parity.csv (median of 3 runs) and scale.csv (median of 3 runs),
                 writes benchmarks/python_results.json.
  --mode parity  Runs exhaustive numerical parity payload on --input CSV and writes JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import integrate, special, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "python_results.json"


def peak_rss_mb() -> float:
    """Return process peak RSS in MiB (macOS reports bytes; Linux reports KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def load_csv(path: Path, target: str = "default") -> tuple[list[str], np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column `{target}` not found in {path}")
    feature_names = [c for c in df.columns if c != target]
    x = df[feature_names].to_numpy(dtype=np.float64, copy=True)
    y = df[target].to_numpy(dtype=np.int64, copy=True)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError(f"Target column `{target}` must be binary 0/1")
    return feature_names, x, y


# ---------------------------------------------------------------------------
# 1. Exact DP Optimal Monotonic WoE/IV Binning (vectorized NumPy reference)
# ---------------------------------------------------------------------------


def _build_prebins(
    col: np.ndarray,
    y: np.ndarray,
    max_prebins: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, float]:
    """Return (u_min, u_max, goods, bads, miss_g, miss_b, cov_xy_sign)."""
    nan_mask = np.isnan(col)
    miss_g = int(np.sum(y[nan_mask] == 0))
    miss_b = int(np.sum(y[nan_mask] == 1))

    xf = col[~nan_mask]
    yf = y[~nan_mask]
    n_fin = xf.shape[0]
    if n_fin == 0:
        raise ValueError("All observations are NaN")

    # Sort unique finite values and aggregate goods/bads cleanly with bincount.
    order = np.argsort(xf, kind="mergesort")
    xs = xf[order]
    ys = yf[order]
    uniq_vals, start_idx = np.unique(xs, return_index=True)
    counts_u = np.diff(np.append(start_idx, n_fin))
    bads_u = np.add.reduceat(ys, start_idx).astype(np.int64)
    goods_u = counts_u - bads_u

    mean_x = float(np.sum(counts_u * uniq_vals) / n_fin)
    mean_y = float(np.sum(bads_u) / n_fin)
    cov_xy = float(np.sum((uniq_vals - mean_x) * (bads_u - counts_u * mean_y)))

    if max_prebins is None or uniq_vals.shape[0] <= max_prebins:
        return uniq_vals, uniq_vals.copy(), goods_u, bads_u, miss_g, miss_b, cov_xy

    # Tie-aware quantile merging: split strictly between unique values when cumulative count
    # crosses ceil(m_idx * n_fin / max_prebins), using O(max_prebins * log U) binary search
    # over cumulative counts (idiomatic vectorized NumPy, identical to R's findInterval).
    m_max = int(max_prebins)
    n_uniq = uniq_vals.shape[0]
    cum_n = np.cumsum(counts_u)
    cs_g = np.concatenate(([0], np.cumsum(goods_u)))
    cs_b = np.concatenate(([0], np.cumsum(bads_u)))

    u_min_list: list[float] = []
    u_max_list: list[float] = []
    g_list: list[int] = []
    b_list: list[int] = []

    start_u = 0
    m_idx = 1
    while start_u < n_uniq and m_idx < m_max:
        thr = (m_idx * n_fin + m_max - 1) // m_max
        pos = int(np.searchsorted(cum_n, thr, side="left"))
        if pos >= n_uniq - 1:
            break
        pos = max(pos, start_u)
        u_min_list.append(float(uniq_vals[start_u]))
        u_max_list.append(float(uniq_vals[pos]))
        g_list.append(int(cs_g[pos + 1] - cs_g[start_u]))
        b_list.append(int(cs_b[pos + 1] - cs_b[start_u]))
        cur_cum = int(cum_n[pos])
        start_u = pos + 1
        while m_idx < m_max and cur_cum >= (m_idx * n_fin + m_max - 1) // m_max:
            m_idx += 1

    if start_u < n_uniq:
        u_min_list.append(float(uniq_vals[start_u]))
        u_max_list.append(float(uniq_vals[n_uniq - 1]))
        g_list.append(int(cs_g[n_uniq] - cs_g[start_u]))
        b_list.append(int(cs_b[n_uniq] - cs_b[start_u]))

    return (
        np.asarray(u_min_list, dtype=np.float64),
        np.asarray(u_max_list, dtype=np.float64),
        np.asarray(g_list, dtype=np.int64),
        np.asarray(b_list, dtype=np.int64),
        miss_g,
        miss_b,
        cov_xy,
    )


def _solve_monotone_dp(
    feas: np.ndarray,
    woe_mat: np.ndarray,
    iv_mat: np.ndarray,
    k_max: int,
    ascending: bool,
    miss_iv: float,
) -> dict[int, tuple[list[int], float]]:
    """Exact augmented-state DP V(k, i, j) with vectorized binary-search prefix-max."""
    m = feas.shape[0] - 1
    k_lim = min(k_max, m)
    solutions: dict[int, tuple[list[int], float]] = {}
    if k_lim == 0:
        return solutions

    neg_inf = -math.inf
    prev_v = np.full((m + 1, m + 1), neg_inf, dtype=np.float64)
    back = np.full((k_lim + 1, m + 1, m + 1), -1, dtype=np.int32)

    # k = 1: only i = 0 valid.
    valid_j = feas[0, 1 : m + 1]
    prev_v[0, 1 : m + 1] = np.where(valid_j, iv_mat[0, 1 : m + 1], neg_inf)
    back[1, 0, 1 : m + 1] = np.where(valid_j, 0, -1)
    if math.isfinite(prev_v[0, m]):
        solutions[1] = ([0, m], float(prev_v[0, m] + miss_iv))

    for k in range(2, k_lim + 1):
        curr_v = np.full((m + 1, m + 1), neg_inf, dtype=np.float64)
        h_start = 0 if k == 2 else k - 2

        for i in range(k - 1, m):
            h_slice = prev_v[h_start:i, i]
            ok_h = np.isfinite(h_slice)
            if not np.any(ok_h):
                continue
            hs = np.nonzero(ok_h)[0] + h_start
            ws = woe_mat[hs, i]
            vs = prev_v[hs, i]

            # Deterministic sort matching Rust tie-break: woe, then -val, then h.
            if ascending:
                order = np.lexsort((hs, -vs, ws))
            else:
                order = np.lexsort((hs, -vs, -ws))
            ws_s = ws[order]
            vs_s = vs[order]
            hs_s = hs[order]

            pref_val = np.maximum.accumulate(vs_s)
            # Vectorized argmax preserving first occurrence (strict >).
            n_s = vs_s.shape[0]
            if n_s == 1:
                pref_h = hs_s
            else:
                is_new_max = np.empty(n_s, dtype=bool)
                is_new_max[0] = True
                is_new_max[1:] = vs_s[1:] > pref_val[:-1]
                pref_h = hs_s[np.maximum.accumulate(np.where(is_new_max, np.arange(n_s), 0))]

            js = np.nonzero(feas[i, i + 1 : m + 1])[0] + (i + 1)
            if js.size == 0:
                continue
            w_curr = woe_mat[i, js]
            if ascending:
                # Strict ascending: count of predecessors with ws_s < w_curr.
                counts = np.searchsorted(ws_s, w_curr, side="left")
            else:
                # Strict descending: ws_s is descending, so negate to search (-ws_s) < (-w_curr).
                counts = np.searchsorted(-ws_s, -w_curr, side="left")

            valid = counts > 0
            if not np.any(valid):
                continue
            js_v = js[valid]
            idx_v = counts[valid] - 1
            curr_v[i, js_v] = iv_mat[i, js_v] + pref_val[idx_v]
            back[k, i, js_v] = pref_h[idx_v]

        col_m = curr_v[k - 1 : m, m]
        best_offset = int(np.argmax(col_m))
        best_val = float(col_m[best_offset])
        if math.isfinite(best_val):
            best_i = (k - 1) + best_offset
            bounds = [0] * (k + 1)
            bounds[k] = m
            bounds[k - 1] = best_i
            cur_j = m
            cur_i = best_i
            for step in range(k, 1, -1):
                h = int(back[step, cur_i, cur_j])
                bounds[step - 2] = h
                cur_j = cur_i
                cur_i = h
            solutions[k] = (bounds, float(best_val + miss_iv))
        prev_v = curr_v

    return solutions


def fit_woe_feature(
    name: str,
    col: np.ndarray,
    y: np.ndarray,
    min_bins: int = 2,
    max_bins: int = 6,
    min_bin_size: float = 0.05,
    max_prebins: int | None = 64,
) -> dict[str, Any]:
    total_goods = int(np.sum(y == 0))
    total_bads = int(np.sum(y == 1))
    u_min, u_max, g_pre, b_pre, miss_g, miss_b, cov_xy = _build_prebins(col, y, max_prebins)
    m = g_pre.shape[0]
    n_fin = int(np.sum(g_pre + b_pre))
    min_n = max(1, math.ceil(min_bin_size * n_fin))

    pref_g = np.concatenate(([0], np.cumsum(g_pre)))
    pref_b = np.concatenate(([0], np.cumsum(b_pre)))
    pref_n = pref_g + pref_b

    g_mat = pref_g[None, :] - pref_g[:, None]
    b_mat = pref_b[None, :] - pref_b[:, None]
    n_mat = pref_n[None, :] - pref_n[:, None]

    upper = np.triu(np.ones((m + 1, m + 1), dtype=bool), k=1)
    feas = upper & (n_mat >= min_n) & (g_mat >= 1) & (b_mat >= 1)

    woe_mat = np.zeros((m + 1, m + 1), dtype=np.float64)
    iv_mat = np.zeros((m + 1, m + 1), dtype=np.float64)
    p0 = np.where(feas, g_mat / total_goods, 1.0)
    p1 = np.where(feas, b_mat / total_bads, 1.0)
    ln_ratio = np.log(p0 / p1)
    woe_mat = np.where(feas, ln_ratio, 0.0)
    iv_mat = np.where(feas, np.maximum((p0 - p1) * ln_ratio, 0.0), 0.0)

    miss_iv = 0.0
    miss_woe = 0.0
    if miss_g > 0 and miss_b > 0:
        mp0 = miss_g / total_goods
        mp1 = miss_b / total_bads
        miss_woe = math.log(mp0 / mp1)
        miss_iv = max((mp0 - mp1) * miss_woe, 0.0)

    k_hi = min(max_bins, m)
    sol_inc = _solve_monotone_dp(feas, woe_mat, iv_mat, k_hi, ascending=True, miss_iv=miss_iv)
    sol_dec = _solve_monotone_dp(feas, woe_mat, iv_mat, k_hi, ascending=False, miss_iv=miss_iv)

    def pick_best(sols: dict[int, tuple[list[int], float]]) -> tuple[list[int], float] | None:
        best = None
        for k in range(min_bins, k_hi + 1):
            if k not in sols:
                continue
            cand = sols[k]
            if best is None or cand[1] > best[1] + 1e-15:
                best = cand
        return best

    best_inc = pick_best(sol_inc)
    best_dec = pick_best(sol_dec)
    if best_inc is None and best_dec is None:
        raise ValueError(f"No feasible monotonic partition for feature `{name}`")
    if best_inc is not None and best_dec is not None:
        if abs(best_dec[1] - best_inc[1]) <= 1e-15:
            if cov_xy >= 0.0:
                trend, best_part = "Decreasing", best_dec
            else:
                trend, best_part = "Increasing", best_inc
        elif best_dec[1] > best_inc[1]:
            trend, best_part = "Decreasing", best_dec
        else:
            trend, best_part = "Increasing", best_inc
    elif best_inc is not None:
        trend, best_part = "Increasing", best_inc
    else:
        trend, best_part = "Decreasing", best_dec  # type: ignore[assignment]

    bounds, _ = best_part
    k_bins = len(bounds) - 1
    cutpoints: list[float] = []
    for idx in range(1, k_bins):
        split = bounds[idx]
        left_max = float(u_max[split - 1])
        right_min = float(u_min[split])
        mid = left_max + 0.5 * (right_min - left_max)
        cutpoints.append(mid if left_max < mid < right_min else left_max)

    bins: list[dict[str, Any]] = []
    iv_terms: list[float] = []
    for idx in range(k_bins):
        i, j = bounds[idx], bounds[idx + 1]
        g = int(pref_g[j] - pref_g[i])
        b = int(pref_b[j] - pref_b[i])
        n_b = g + b
        bp0 = g / total_goods
        bp1 = b / total_bads
        lr = math.log(bp0 / bp1)
        b_iv = max((bp0 - bp1) * lr, 0.0)
        iv_terms.append(b_iv)
        bins.append(
            {
                "bin_index": idx,
                "lower_bound": -math.inf if idx == 0 else cutpoints[idx - 1],
                "upper_bound": math.inf if idx + 1 == k_bins else cutpoints[idx],
                "count": n_b,
                "goods": g,
                "bads": b,
                "event_rate": b / n_b,
                "good_share": bp0,
                "bad_share": bp1,
                "woe": lr,
                "iv_contribution": b_iv,
            }
        )

    total_iv = float(math.fsum(iv_terms))
    if miss_g > 0 and miss_b > 0:
        total_iv += miss_iv

    return {
        "feature": name,
        "resolved_trend": trend,
        "n_bins": k_bins,
        "n_prebins": m,
        "total_iv": total_iv,
        "cutpoints": cutpoints,
        "bins": bins,
        "missing_woe": miss_woe,
    }


def transform_woe(binnings: list[dict[str, Any]], x: np.ndarray) -> np.ndarray:
    n, p = x.shape
    woe_x = np.empty((n, p), dtype=np.float64)
    for j, bres in enumerate(binnings):
        cuts = np.asarray(bres["cutpoints"], dtype=np.float64)
        woes = np.asarray([b["woe"] for b in bres["bins"]], dtype=np.float64)
        col = x[:, j]
        nan_mask = np.isnan(col)
        idxs = np.searchsorted(cuts, col, side="left")
        out_col = woes[np.minimum(idxs, woes.shape[0] - 1)]
        if np.any(nan_mask):
            out_col = np.where(nan_mask, float(bres.get("missing_woe", 0.0)), out_col)
        woe_x[:, j] = out_col
    return woe_x


# ---------------------------------------------------------------------------
# 2. Logistic Regression (scikit-learn L2 Newton-CG + statsmodels MLE)
# ---------------------------------------------------------------------------


def fit_logistic_l2_sklearn(x: np.ndarray, y: np.ndarray, l2_lambda: float) -> dict[str, Any]:
    """Fit L2-regularized logistic regression using scikit-learn Newton-CG.

    Verifies optimality via the exact penalized gradient infinity norm; if sklearn's
    internal stopping rule exits early above 1e-12, performs polishing Newton steps.
    """
    n, p = x.shape
    d = p + 1
    y_f = y.astype(np.float64)

    clf = LogisticRegression(
        alpha=l2_lambda,
        solver="newton-cg",
        fit_intercept=True,
        tol=1e-14,
        max_iter=500,
    )
    clf.fit(x, y)
    theta = np.empty(d, dtype=np.float64)
    theta[0] = float(clf.intercept_[0])
    theta[1:] = clf.coef_[0]

    # Build augmented design matrix once and reuse Hessian -> i_obs (no redundant dsyrk).
    xt = np.column_stack((np.ones(n, dtype=np.float64), x))

    def eval_grad_hess(th: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
        eta = th[0] + x @ th[1:]
        e = np.exp(-np.abs(eta))
        inv_denom = 1.0 / (1.0 + e)
        prob = np.where(eta >= 0.0, inv_denom, e * inv_denom)
        w = e * inv_denom * inv_denom
        nll = float(np.sum(np.maximum(eta, 0.0) + np.log1p(e) - y_f * eta))
        obj = nll + 0.5 * l2_lambda * float(np.dot(th[1:], th[1:]))
        diff = prob - y_f
        grad = np.empty(d, dtype=np.float64)
        grad[0] = float(np.sum(diff))
        grad[1:] = x.T @ diff + l2_lambda * th[1:]
        i_obs = (xt * w[:, None]).T @ xt
        hess = i_obs.copy()
        hess[1:, 1:] += np.eye(p) * l2_lambda
        return nll, obj, grad, hess, i_obs

    nll, obj, grad, hess, i_obs = eval_grad_hess(theta)
    eps = np.finfo(np.float64).eps
    if float(np.max(np.abs(grad))) > 1e-12:
        for _ in range(15):
            g_inf = float(np.max(np.abs(grad)))
            if g_inf <= 1e-13:
                break
            step = np.linalg.solve(hess, -grad)
            alpha = 1.0
            gd = float(np.dot(grad, step))
            j_tol = 64.0 * eps * (1.0 + abs(obj))
            accepted = False
            while alpha > 1e-12:
                cand = theta + alpha * step
                eta_c = cand[0] + x @ cand[1:]
                ec = np.exp(-np.abs(eta_c))
                obj_c = float(
                    np.sum(np.maximum(eta_c, 0.0) + np.log1p(ec) - y_f * eta_c)
                    + 0.5 * l2_lambda * np.dot(cand[1:], cand[1:])
                )
                if obj_c <= obj + 1e-4 * alpha * gd:
                    theta = cand
                    accepted = True
                    break
                # Near the floating-point floor of J(theta), 1-ULP rounding can mask
                # quadratic decrease; accept alpha=1.0 if it strictly reduces ||g||_inf.
                if alpha == 1.0 and obj_c <= obj + j_tol:
                    inv_dc = 1.0 / (1.0 + ec)
                    prob_c = np.where(eta_c >= 0.0, inv_dc, ec * inv_dc)
                    diff_c = prob_c - y_f
                    g_c0 = abs(float(np.sum(diff_c)))
                    g_cs = float(np.max(np.abs(x.T @ diff_c + l2_lambda * cand[1:])))
                    if max(g_c0, g_cs) < g_inf:
                        theta = cand
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                break
            nll, obj, grad, hess, i_obs = eval_grad_hess(theta)

    ll = -nll
    n_bads = int(np.sum(y == 1))
    n_goods = n - n_bads
    p_bar = n_bads / n
    ll_null = n_bads * math.log(p_bar) + n_goods * math.log(1.0 - p_bar)
    deviance = -2.0 * ll
    null_deviance = -2.0 * ll_null
    lr_stat = null_deviance - deviance
    lr_p = float(stats.chi2.sf(lr_stat, df=p))

    cov = np.linalg.inv(hess)
    eff_df = float(np.trace(cov @ i_obs))
    aic = deviance + 2.0 * eff_df
    bic = deviance + eff_df * math.log(n)
    mcfadden_r2 = 1.0 - ll / ll_null
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z_stats = theta / se
    p_vals = 2.0 * stats.norm.sf(np.abs(z_stats))

    return {
        "intercept": float(theta[0]),
        "coefficients": theta[1:].tolist(),
        "std_errors": se.tolist(),
        "z_stats": z_stats.tolist(),
        "p_values": p_vals.tolist(),
        "covariance_flat": cov.ravel().tolist(),
        "log_likelihood": ll,
        "null_log_likelihood": ll_null,
        "deviance": deviance,
        "null_deviance": null_deviance,
        "lr_stat": lr_stat,
        "lr_p_value": lr_p,
        "effective_df": eff_df,
        "aic": aic,
        "bic": bic,
        "mcfadden_r2": mcfadden_r2,
        "n_obs": n,
        "grad_norm_inf": float(np.max(np.abs(grad))),
        "l2_lambda": float(l2_lambda),
    }


def fit_logistic_mle_statsmodels(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Independent unpenalized MLE reference via statsmodels.api.Logit."""
    n, p = x.shape
    xt = sm.add_constant(x, prepend=True, has_constant="add")
    model = sm.Logit(y, xt)
    res = model.fit(method="newton", tol=1e-13, maxiter=200, disp=False)
    theta = np.asarray(res.params, dtype=np.float64)
    cov = np.asarray(res.cov_params(), dtype=np.float64)
    se = np.asarray(res.bse, dtype=np.float64)
    z_stats = np.asarray(res.tvalues, dtype=np.float64)
    p_vals = np.asarray(res.pvalues, dtype=np.float64)
    ll = float(res.llf)
    n_bads = int(np.sum(y == 1))
    n_goods = n - n_bads
    p_bar = n_bads / n
    ll_null = n_bads * math.log(p_bar) + n_goods * math.log(1.0 - p_bar)
    deviance = -2.0 * ll
    null_deviance = -2.0 * ll_null
    lr_stat = null_deviance - deviance
    lr_p = float(stats.chi2.sf(lr_stat, df=p))
    eff_df = float(p + 1)
    aic = deviance + 2.0 * eff_df
    bic = deviance + eff_df * math.log(n)
    mcfadden_r2 = 1.0 - ll / ll_null
    return {
        "intercept": float(theta[0]),
        "coefficients": theta[1:].tolist(),
        "std_errors": se.tolist(),
        "z_stats": z_stats.tolist(),
        "p_values": p_vals.tolist(),
        "covariance_flat": cov.ravel().tolist(),
        "log_likelihood": ll,
        "null_log_likelihood": ll_null,
        "deviance": deviance,
        "null_deviance": null_deviance,
        "lr_stat": lr_stat,
        "lr_p_value": lr_p,
        "effective_df": eff_df,
        "aic": aic,
        "bic": bic,
        "mcfadden_r2": mcfadden_r2,
        "n_obs": n,
        "l2_lambda": 0.0,
    }


# ---------------------------------------------------------------------------
# 3. PDO Scorecard Scaling
# ---------------------------------------------------------------------------


def build_and_score_scorecard(
    binnings: list[dict[str, Any]],
    logistic_fit: dict[str, Any],
    x: np.ndarray,
    target_score: float = 600.0,
    target_odds: float = 50.0,
    pdo: float = 20.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    factor = pdo / math.log(2.0)
    offset = target_score - factor * math.log(target_odds)
    intercept = logistic_fit["intercept"]
    betas = logistic_fit["coefficients"]
    base_exact = offset - factor * intercept
    base_rounded = round(base_exact)

    n = x.shape[0]
    scores_exact = np.full(n, base_exact, dtype=np.float64)
    scores_rounded = np.full(n, base_rounded, dtype=np.int64)

    for j, bres in enumerate(binnings):
        beta = betas[j]
        exact_pts = []
        round_pts = []
        for b in bres["bins"]:
            ep = -factor * beta * b["woe"]
            rp = round(ep)
            b["exact_points"] = ep
            b["rounded_points"] = rp
            exact_pts.append(ep)
            round_pts.append(rp)
        bres["beta"] = beta

        cuts = np.asarray(bres["cutpoints"], dtype=np.float64)
        col = x[:, j]
        nan_mask = np.isnan(col)
        idxs = np.minimum(np.searchsorted(cuts, col, side="left"), len(exact_pts) - 1)
        ep_col = np.asarray(exact_pts, dtype=np.float64)[idxs]
        rp_col = np.asarray(round_pts, dtype=np.int64)[idxs]
        if np.any(nan_mask):
            miss_ep = -factor * beta * float(bres.get("missing_woe", 0.0))
            ep_col = np.where(nan_mask, miss_ep, ep_col)
            rp_col = np.where(nan_mask, round(miss_ep), rp_col)
        scores_exact += ep_col
        scores_rounded += rp_col

    pds = special.expit((offset - scores_exact) / factor)

    sc_meta = {
        "target_score": target_score,
        "target_odds": target_odds,
        "pdo": pdo,
        "factor": factor,
        "offset": offset,
        "base_points_exact": base_exact,
        "base_points_rounded": base_rounded,
        "score_summary": {
            "min": float(np.min(scores_exact)),
            "max": float(np.max(scores_exact)),
            "mean": float(np.mean(scores_exact)),
            "std": float(np.std(scores_exact, ddof=1)),
        },
    }
    return sc_meta, scores_exact, scores_rounded, pds


# ---------------------------------------------------------------------------
# 4. Discrimination, Calibration & PSI
# ---------------------------------------------------------------------------


def delong_se_from_tie_blocks(
    u_scores: np.ndarray,
    m0: np.ndarray,
    m1: np.ndarray,
    auroc: float,
) -> tuple[float, float]:
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))
    cum0_before = np.cumsum(m0) - m0
    cum1_after = np.cumsum(m1)
    v10 = (cum0_before + 0.5 * m0) / n0
    v01 = ((n1 - cum1_after) + 0.5 * m1) / n1
    s10_sq = float(np.sum(m1 * (v10 - auroc) ** 2)) / (n1 - 1)
    s01_sq = float(np.sum(m0 * (v01 - auroc) ** 2)) / (n0 - 1)
    se_auc = math.sqrt(max(s10_sq / n1 + s01_sq / n0, 0.0))
    return se_auc, 2.0 * se_auc


def compute_validation(
    pds: np.ndarray,
    y: np.ndarray,
    hl_groups: int = 10,
) -> dict[str, Any]:
    n = y.shape[0]
    auroc = float(roc_auc_score(y, pds))
    gini = 2.0 * auroc - 1.0

    # Shared sort for DeLong SE, KS threshold, and Hosmer-Lemeshow EqualCount deciles.
    order = np.argsort(pds, kind="mergesort")
    ps = pds[order]
    ys = y[order]
    uniq_p, start_idx = np.unique(ps, return_index=True)
    counts = np.diff(np.append(start_idx, n))
    m1 = np.add.reduceat(ys, start_idx).astype(np.int64)
    m0 = counts - m1
    n0 = int(np.sum(m0))
    n1 = int(np.sum(m1))

    se_auc, se_gini = delong_se_from_tie_blocks(uniq_p, m0, m1, auroc)
    z95 = float(stats.norm.ppf(0.975))
    ci_lo = max(0.0, min(1.0, auroc - z95 * se_auc))
    ci_hi = max(0.0, min(1.0, auroc + z95 * se_auc))

    # KS via scipy.stats.ks_2samp (independent reference) + threshold at tie-block max.
    ks_res = stats.ks_2samp(pds[y == 0], pds[y == 1], method="asymp")
    ks_stat = float(ks_res.statistic)
    f0 = np.cumsum(m0) / n0
    f1 = np.cumsum(m1) / n1
    max_idx = int(np.argmax(np.abs(f0 - f1)))
    ks_threshold = float(uniq_p[max_idx])

    n_eff = (n0 * n1) / (n0 + n1)
    sqrt_neff = math.sqrt(n_eff)
    ks_p_asymp = float(stats.kstwobign.sf(ks_stat * sqrt_neff))
    ks_p_stephens = float(stats.kstwobign.sf(ks_stat * (sqrt_neff + 0.12 + 0.11 / sqrt_neff)))

    # Hosmer-Lemeshow EqualCount (in-sample df = G - 2).
    hl_bins: list[dict[str, Any]] = []
    hl_stat = 0.0
    for g in range(hl_groups):
        s_idx = (g * n) // hl_groups
        e_idx = ((g + 1) * n) // hl_groups
        cnt = e_idx - s_idx
        p_grp = ps[s_idx:e_idx]
        y_grp = ys[s_idx:e_idx]
        obs1 = int(np.sum(y_grp))
        obs0 = cnt - obs1
        exp1 = float(np.sum(p_grp))
        exp0 = float(np.sum(1.0 - p_grp))
        contrib = (obs1 - exp1) ** 2 / exp1 + (obs0 - exp0) ** 2 / exp0
        hl_stat += contrib
        hl_bins.append(
            {
                "group": g,
                "count": cnt,
                "mean_prob": exp1 / cnt,
                "observed_bads": obs1,
                "expected_bads": exp1,
                "chi2_contribution": contrib,
            }
        )
    hl_df = hl_groups - 2
    hl_p = float(stats.chi2.sf(hl_stat, df=hl_df))

    # Brier score via sklearn + Spiegelhalter z-test.
    brier = float(brier_score_loss(y, pds))
    pq = pds * (1.0 - pds)
    e_bs = float(np.mean(pq))
    var_bs = float(np.sum(((1.0 - 2.0 * pds) ** 2) * pq)) / (n * n)
    sp_z = (brier - e_bs) / math.sqrt(var_bs) if var_bs > 0.0 else 0.0
    sp_p = float(2.0 * stats.norm.sf(abs(sp_z)))

    return {
        "auroc": auroc,
        "gini": gini,
        "delong_se_auroc": se_auc,
        "delong_se_gini": se_gini,
        "delong_ci_lower": ci_lo,
        "delong_ci_upper": ci_hi,
        "ks": ks_stat,
        "ks_threshold": ks_threshold,
        "ks_p_value_asymptotic": ks_p_asymp,
        "ks_p_value_stephens": ks_p_stephens,
        "hosmer_lemeshow_chi2": hl_stat,
        "hosmer_lemeshow_df": hl_df,
        "hosmer_lemeshow_p_value": hl_p,
        "hosmer_lemeshow_bins": hl_bins,
        "brier_score": brier,
        "expected_brier_under_h0": e_bs,
        "spiegelhalter_z": sp_z,
        "spiegelhalter_p_value": sp_p,
    }


def compute_psi_split(
    scores: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> dict[str, Any]:
    mid = scores.shape[0] // 2
    exp_s = scores[:mid]
    act_s = scores[mid:]
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    raw_cuts = np.quantile(exp_s, qs, method="linear")
    cuts = []
    for v in raw_cuts:
        vf = float(v)
        if not cuts or vf > cuts[-1]:
            cuts.append(vf)
    cuts_arr = np.asarray(cuts, dtype=np.float64)
    k = cuts_arr.shape[0] + 1
    e_cnt = np.bincount(np.searchsorted(cuts_arr, exp_s, side="left"), minlength=k)
    a_cnt = np.bincount(np.searchsorted(cuts_arr, act_s, side="left"), minlength=k)

    ne = exp_s.shape[0]
    na = act_s.shape[0]
    e_sh = np.maximum(e_cnt / ne, eps)
    a_sh = np.maximum(a_cnt / na, eps)
    psi = float(np.sum(np.maximum((a_sh - e_sh) * np.log(a_sh / e_sh), 0.0)))
    df = k - 1
    chi2_stat = ((ne * na) / (ne + na)) * psi
    p_val = float(stats.chi2.sf(chi2_stat, df=df))
    crit95 = float((1.0 / ne + 1.0 / na) * stats.chi2.ppf(0.95, df=df))
    return {
        "psi": psi,
        "chi2_stat": chi2_stat,
        "df": df,
        "p_value": p_val,
        "critical_value_95": crit95,
        "n_expected": ne,
        "n_actual": na,
    }


# ---------------------------------------------------------------------------
# 5. Basel Binomial & Vasicek Correlated PD Backtesting
# ---------------------------------------------------------------------------


def corporate_irb_rho(pd: float) -> float:
    w = (1.0 - math.exp(-50.0 * pd)) / (1.0 - math.exp(-50.0))
    return 0.12 * w + 0.24 * (1.0 - w)


def binomial_bt(
    n: int,
    d: int,
    p: float,
    alpha_yellow: float = 0.05,
    alpha_red: float = 0.001,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    p_upper = 1.0 if d == 0 else float(stats.beta.cdf(p, d, n - d + 1))
    p_lower = 1.0 if d == n else float(stats.beta.cdf(1.0 - p, n - d, d + 1))
    p_two = min(1.0, 2.0 * min(p_upper, p_lower))
    bt = stats.binomtest(d, n, p)
    ci = bt.proportion_ci(confidence_level=ci_level, method="exact")

    def crit_k(alpha: float) -> int | None:
        if float(stats.beta.cdf(p, n, 1.0)) > alpha:
            return None
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if float(stats.beta.cdf(p, mid, n - mid + 1)) <= alpha:
                hi = mid
            else:
                lo = mid + 1
        return lo

    return {
        "n_obligors": n,
        "n_defaults": d,
        "forecast_pd": p,
        "observed_dr": d / n,
        "binomial_p_upper": p_upper,
        "binomial_p_lower": p_lower,
        "binomial_p_two_sided": p_two,
        "clopper_pearson_lower": float(ci.low),
        "clopper_pearson_upper": float(ci.high),
        "critical_defaults_yellow": crit_k(alpha_yellow),
        "critical_defaults_red": crit_k(alpha_red),
    }


def vasicek_bt(
    n: int,
    d: int,
    p: float,
    rho: float,
    alpha_yellow: float = 0.05,
    alpha_red: float = 0.001,
) -> dict[str, Any]:
    sr = math.sqrt(rho)
    s1r = math.sqrt(1.0 - rho)
    z_p = float(stats.norm.ppf(p))

    if d == 0:
        p_exact = 1.0
    else:
        p_hat_star = max(1e-12, min(1.0 - 1e-12, (d - 0.5) / n))
        z_hat_star = float(stats.norm.ppf(p_hat_star))
        z_star = (z_p - s1r * z_hat_star) / sr
        pdf_hat = max(float(stats.norm.pdf(z_hat_star)), 1e-300)
        sigma_z = (s1r / sr) * math.sqrt(p_hat_star * (1.0 - p_hat_star) / n) / pdf_hat
        hw = max(10.0, 10.0 * sigma_z) if (n <= 100 or d == 1 or d == n) else max(10.0 * sigma_z, 1e-4)
        a = max(-37.0, min(37.0, z_star - hw))
        b = max(-37.0, min(37.0, z_star + hw))

        def cond_tail(z: float) -> float:
            pz = float(stats.norm.cdf((z_p - sr * z) / s1r))
            if pz <= 0.0:
                return 0.0
            if pz >= 1.0:
                return 1.0
            return float(stats.beta.cdf(pz, d, n - d + 1))

        # Expand brackets if tails are non-negligible.
        step_l = max(hw, 0.25)
        tail_a = cond_tail(a)
        while a > -37.0 and (1.0 - tail_a > 1e-15) and (float(stats.norm.cdf(a)) > 1e-300):
            a = max(-37.0, a - step_l)
            step_l *= 2.0
            tail_a = cond_tail(a)
        step_r = max(hw, 0.25)
        while b < 37.0 and (cond_tail(b) > 1e-15) and (float(stats.norm.sf(b)) > 1e-300):
            b = min(37.0, b + step_r)
            step_r *= 2.0

        left = float(stats.norm.cdf(a)) * tail_a
        mid, _ = integrate.quad(
            lambda z: cond_tail(z) * float(stats.norm.pdf(z)),
            a,
            b,
            epsabs=1e-14,
            epsrel=1e-13,
            limit=200,
        )
        p_exact = max(0.0, min(1.0, left + mid))

    p_asymp: float | None = None
    if 0 < d < n:
        z_obs = float(stats.norm.ppf(d / n))
        p_asymp = float(stats.norm.cdf((z_p - s1r * z_obs) / sr))

    wc_y = float(stats.norm.cdf((z_p + sr * stats.norm.ppf(1.0 - alpha_yellow)) / s1r))
    wc_r = float(stats.norm.cdf((z_p + sr * stats.norm.ppf(1.0 - alpha_red)) / s1r))
    return {
        "asset_correlation": rho,
        "vasicek_p_exact_upper": p_exact,
        "vasicek_p_asymptotic_upper": p_asymp,
        "vasicek_worst_case_dr_yellow": wc_y,
        "vasicek_worst_case_dr_red": wc_r,
    }


def compute_portfolio_backtest(hl_bins: list[dict[str, Any]]) -> dict[str, Any]:
    grades = []
    chi2_total = 0.0
    tot_n = 0
    tot_d = 0
    exp_d_total = 0.0
    for b in hl_bins:
        ng = int(b["count"])
        dg = int(b["observed_bads"])
        pg = max(1e-9, min(1.0 - 1e-9, float(b["mean_prob"])))
        rho = corporate_irb_rho(pg)
        bt = binomial_bt(ng, dg, pg)
        vas = vasicek_bt(ng, dg, pg, rho)
        chi2_total += (dg - ng * pg) ** 2 / (ng * pg * (1.0 - pg))
        tot_n += ng
        tot_d += dg
        exp_d_total += ng * pg
        row = {"grade_id": f"D{int(b['group']) + 1:02d}"}
        row.update(bt)
        row.update(vas)
        grades.append(row)
    df = len(hl_bins)
    return {
        "total_obligors": tot_n,
        "total_defaults": tot_d,
        "portfolio_forecast_pd": exp_d_total / tot_n,
        "portfolio_observed_dr": tot_d / tot_n,
        "aggregate_chi2": chi2_total,
        "aggregate_df": df,
        "aggregate_p_value": float(stats.chi2.sf(chi2_total, df=df)),
        "grades": grades,
    }


# ---------------------------------------------------------------------------
# 6. Stratified Bootstrap (fair vectorized NumPy unique-block counting)
# ---------------------------------------------------------------------------


def run_stratified_bootstrap(
    pds: np.ndarray,
    y: np.ndarray,
    n_reps: int = 200,
    seed: int = 42,
    hl_groups: int = 10,
) -> dict[str, Any]:
    """Stratified nonparametric bootstrap over unique sorted PD blocks."""
    n = y.shape[0]
    uniq_p, inv = np.unique(pds, return_inverse=True)
    m = uniq_p.shape[0]
    good_blocks = inv[y == 0]
    bad_blocks = inv[y == 1]
    n0 = good_blocks.shape[0]
    n1 = bad_blocks.shape[0]

    rng = np.random.default_rng(seed)
    aucs = np.empty(n_reps, dtype=np.float64)
    ginis = np.empty(n_reps, dtype=np.float64)
    kss = np.empty(n_reps, dtype=np.float64)
    briers = np.empty(n_reps, dtype=np.float64)
    hls = np.empty(n_reps, dtype=np.float64)
    pq_u = uniq_p * uniq_p
    one_m_p_sq_u = (1.0 - uniq_p) ** 2

    # Group boundaries for EqualCount HL.
    g_ends = np.array([((g + 1) * n) // hl_groups for g in range(hl_groups)], dtype=np.int64)

    for r in range(n_reps):
        gb_idx = rng.integers(0, n0, size=n0)
        bb_idx = rng.integers(0, n1, size=n1)
        m0 = np.bincount(good_blocks[gb_idx], minlength=m)
        m1 = np.bincount(bad_blocks[bb_idx], minlength=m)
        c0 = np.cumsum(m0)
        c1 = np.cumsum(m1)
        c0_prev = c0 - m0

        conc2 = float(np.sum(m1.astype(np.float64) * (2.0 * c0_prev + m0)))
        auc = conc2 / (2.0 * n0 * n1)
        aucs[r] = auc
        ginis[r] = 2.0 * auc - 1.0
        kss[r] = float(np.max(np.abs(c0 / n0 - c1 / n1)))
        briers[r] = float(np.sum(m0 * pq_u + m1 * one_m_p_sq_u)) / n

        # Vectorized EqualCount HL across all G decile boundaries in one searchsorted call.
        cnt = m0 + m1
        c_cnt = np.cumsum(cnt)
        c_exp = np.cumsum(cnt * uniq_p)
        b_idxs = np.searchsorted(c_cnt, g_ends, side="left")
        prev_cnt = np.where(b_idxs > 0, c_cnt[np.maximum(b_idxs - 1, 0)], 0)
        prev_bads = np.where(b_idxs > 0, c1[np.maximum(b_idxs - 1, 0)], 0)
        prev_exp = np.where(b_idxs > 0, c_exp[np.maximum(b_idxs - 1, 0)], 0.0)
        rem = g_ends - prev_cnt
        blk_cnt = cnt[b_idxs]
        frac = np.where(blk_cnt > 0, rem / blk_cnt, 0.0)
        cum_b = prev_bads + frac * m1[b_idxs]
        cum_e = prev_exp + rem * uniq_p[b_idxs]
        obs1 = np.diff(np.concatenate(([0.0], cum_b)))
        exp1 = np.diff(np.concatenate(([0.0], cum_e)))
        g_ns = np.diff(np.concatenate(([0], g_ends))).astype(np.float64)
        obs0 = g_ns - obs1
        exp0 = g_ns - exp1
        valid_g = (exp1 > 0.0) & (exp0 > 0.0)
        hls[r] = float(
            np.sum(
                np.where(
                    valid_g,
                    (obs1 - exp1) ** 2 / np.where(valid_g, exp1, 1.0)
                    + (obs0 - exp0) ** 2 / np.where(valid_g, exp0, 1.0),
                    0.0,
                )
            )
        )

    def summarize(arr: np.ndarray) -> dict[str, Any]:
        return {
            "bootstrap_mean": float(np.mean(arr)),
            "bootstrap_se": float(np.std(arr, ddof=1)),
            "ci_lower": float(np.quantile(arr, 0.025, method="linear")),
            "ci_upper": float(np.quantile(arr, 0.975, method="linear")),
        }

    return {
        "n_requested": n_reps,
        "n_valid": n_reps,
        "seed": seed,
        "auroc": summarize(aucs),
        "gini": summarize(ginis),
        "ks": summarize(kss),
        "brier": summarize(briers),
        "hosmer_lemeshow_chi2": summarize(hls),
    }


# ---------------------------------------------------------------------------
# 7. Full Pipeline Orchestrator
# ---------------------------------------------------------------------------


def run_pipeline(
    feature_names: list[str],
    x: np.ndarray,
    y: np.ndarray,
    l2_lambda: float = 1.0,
    min_bins: int = 2,
    max_bins: int = 6,
    min_bin_size: float = 0.05,
    max_prebins: int | None = 64,
    bootstrap_reps: int = 200,
    seed: int = 42,
    target_score: float = 600.0,
    target_odds: float = 50.0,
    pdo: float = 20.0,
    hl_groups: int = 10,
) -> dict[str, Any]:
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    binnings = [
        fit_woe_feature(
            name,
            x[:, j],
            y,
            min_bins=min_bins,
            max_bins=max_bins,
            min_bin_size=min_bin_size,
            max_prebins=max_prebins,
        )
        for j, name in enumerate(feature_names)
    ]
    binning_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    woe_x = transform_woe(binnings, x)
    transform_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    logistic_fit = fit_logistic_l2_sklearn(woe_x, y, l2_lambda=l2_lambda)
    logistic_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    scorecard, scores_exact, scores_rounded, pds = build_and_score_scorecard(
        binnings,
        logistic_fit,
        x,
        target_score=target_score,
        target_odds=target_odds,
        pdo=pdo,
    )
    scoring_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    validation = compute_validation(pds, y, hl_groups=hl_groups)
    validation_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    psi = compute_psi_split(scores_exact, n_bins=10, eps=1e-4)
    validation["psi"] = psi
    psi_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    backtest = compute_portfolio_backtest(validation["hosmer_lemeshow_bins"])
    backtest_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    bootstrap = (
        run_stratified_bootstrap(pds, y, n_reps=bootstrap_reps, seed=seed, hl_groups=hl_groups)
        if bootstrap_reps >= 2
        else None
    )
    bootstrap_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t_total) * 1000.0

    return {
        "n_obs": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "n_bads": int(np.sum(y == 1)),
        "n_goods": int(np.sum(y == 0)),
        "observed_default_rate": float(np.mean(y)),
        "total_iv_sum": float(math.fsum(b["total_iv"] for b in binnings)),
        "binning": binnings,
        "woe_logistic": logistic_fit,
        "scorecard": scorecard,
        "sample_exact_scores": scores_exact[:10].tolist(),
        "sample_rounded_scores": scores_rounded[:10].tolist(),
        "sample_pds": pds[:10].tolist(),
        "validation": validation,
        "backtest": backtest,
        "bootstrap": bootstrap,
        "timings_ms": {
            "binning_ms": binning_ms,
            "transform_ms": transform_ms,
            "logistic_ms": logistic_ms,
            "scoring_ms": scoring_ms,
            "validation_ms": validation_ms,
            "psi_ms": psi_ms,
            "backtest_ms": backtest_ms,
            "bootstrap_ms": bootstrap_ms,
            "compute_total_ms": total_ms,
        },
    }


def run_parity_mode(input_path: Path, target: str, output_path: Path | None) -> dict[str, Any]:
    feature_names, x, y = load_csv(input_path, target=target)
    out = run_pipeline(feature_names, x, y, bootstrap_reps=200, seed=42)
    out["raw_logistic_l2"] = fit_logistic_l2_sklearn(x, y, l2_lambda=1.0)
    out["raw_logistic_mle"] = fit_logistic_mle_statsmodels(x, y)

    ref_bt = binomial_bt(1000, 25, 0.02)
    ref_vas = vasicek_bt(1000, 25, 0.02, 0.12)
    ref_bt.update(ref_vas)
    out["reference_backtest"] = ref_bt
    out["peak_rss_mb"] = peak_rss_mb()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_bench_mode(
    parity_path: Path,
    scale_path: Path,
    target: str,
    scale_runs: int,
    output_path: Path,
) -> dict[str, Any]:
    results: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
    }

    # Parity dataset (median of 3 runs, matching Rust `creditscore bench --runs 3`).
    t_io = time.perf_counter()
    f_p, x_p, y_p = load_csv(parity_path, target=target)
    io_p_ms = (time.perf_counter() - t_io) * 1000.0
    parity_runs = 3
    p_totals: list[float] = []
    p_stage_runs: dict[str, list[float]] = {}
    out_p: dict[str, Any] | None = None
    for _ in range(parity_runs):
        out_p = run_pipeline(f_p, x_p, y_p, bootstrap_reps=200, seed=42)
        p_totals.append(out_p["timings_ms"]["compute_total_ms"])
        for k, v in out_p["timings_ms"].items():
            p_stage_runs.setdefault(k, []).append(v)
    assert out_p is not None
    results["parity"] = {
        "input": str(parity_path),
        "n_obs": out_p["n_obs"],
        "n_features": out_p["n_features"],
        "n_bads": out_p["n_bads"],
        "observed_default_rate": out_p["observed_default_rate"],
        "runs": parity_runs,
        "io_load_ms": io_p_ms,
        "run_times_ms": p_totals,
        "median_ms": float(np.median(p_totals)),
        "cold_end_to_end_ms": io_p_ms + p_totals[0],
        "stage_medians_ms": {k: float(np.median(vs)) for k, vs in p_stage_runs.items()},
        "estimates": {
            "total_iv_sum": out_p["total_iv_sum"],
            "intercept": out_p["woe_logistic"]["intercept"],
            "coefficients": out_p["woe_logistic"]["coefficients"],
            "log_likelihood": out_p["woe_logistic"]["log_likelihood"],
            "mcfadden_r2": out_p["woe_logistic"]["mcfadden_r2"],
            "auroc": out_p["validation"]["auroc"],
            "gini": out_p["validation"]["gini"],
            "delong_se_auroc": out_p["validation"]["delong_se_auroc"],
            "ks": out_p["validation"]["ks"],
            "hosmer_lemeshow_chi2": out_p["validation"]["hosmer_lemeshow_chi2"],
            "hosmer_lemeshow_p_value": out_p["validation"]["hosmer_lemeshow_p_value"],
            "brier_score": out_p["validation"]["brier_score"],
            "psi": out_p["validation"]["psi"]["psi"],
            "bootstrap_auroc_ci_lower": out_p["bootstrap"]["auroc"]["ci_lower"],
            "bootstrap_auroc_ci_upper": out_p["bootstrap"]["auroc"]["ci_upper"],
        },
        "peak_rss_mb": peak_rss_mb(),
    }

    # Scale dataset (median of `scale_runs` warm runs).
    t_io = time.perf_counter()
    f_s, x_s, y_s = load_csv(scale_path, target=target)
    io_s_ms = (time.perf_counter() - t_io) * 1000.0
    run_totals: list[float] = []
    stage_runs: dict[str, list[float]] = {}
    last_s: dict[str, Any] | None = None
    for _ in range(scale_runs):
        out_s = run_pipeline(f_s, x_s, y_s, bootstrap_reps=200, seed=42)
        run_totals.append(out_s["timings_ms"]["compute_total_ms"])
        for k, v in out_s["timings_ms"].items():
            stage_runs.setdefault(k, []).append(v)
        last_s = out_s

    assert last_s is not None
    stage_medians = {k: float(np.median(vs)) for k, vs in stage_runs.items()}
    results["scale"] = {
        "input": str(scale_path),
        "n_obs": last_s["n_obs"],
        "n_features": last_s["n_features"],
        "n_bads": last_s["n_bads"],
        "observed_default_rate": last_s["observed_default_rate"],
        "runs": scale_runs,
        "io_load_ms": io_s_ms,
        "run_times_ms": run_totals,
        "median_ms": float(np.median(run_totals)),
        "min_ms": float(np.min(run_totals)),
        "max_ms": float(np.max(run_totals)),
        "mean_ms": float(np.mean(run_totals)),
        "cold_end_to_end_ms": io_s_ms + run_totals[0],
        "stage_medians_ms": stage_medians,
        "estimates": {
            "total_iv_sum": last_s["total_iv_sum"],
            "intercept": last_s["woe_logistic"]["intercept"],
            "coefficients": last_s["woe_logistic"]["coefficients"],
            "log_likelihood": last_s["woe_logistic"]["log_likelihood"],
            "mcfadden_r2": last_s["woe_logistic"]["mcfadden_r2"],
            "auroc": last_s["validation"]["auroc"],
            "gini": last_s["validation"]["gini"],
            "delong_se_auroc": last_s["validation"]["delong_se_auroc"],
            "ks": last_s["validation"]["ks"],
            "hosmer_lemeshow_chi2": last_s["validation"]["hosmer_lemeshow_chi2"],
            "hosmer_lemeshow_p_value": last_s["validation"]["hosmer_lemeshow_p_value"],
            "brier_score": last_s["validation"]["brier_score"],
            "psi": last_s["validation"]["psi"]["psi"],
            "bootstrap_auroc_ci_lower": last_s["bootstrap"]["auroc"]["ci_lower"],
            "bootstrap_auroc_ci_upper": last_s["bootstrap"]["auroc"]["ci_upper"],
        },
        "peak_rss_mb": peak_rss_mb(),
    }

    results["scale_ms_median"] = float(results["scale"]["median_ms"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Python benchmark & parity oracle for creditscore-rs")
    parser.add_argument("--mode", choices=["bench", "parity"], default="bench")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--target", type=str, default="default")
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.mode == "parity":
        in_path = args.input if args.input is not None else args.parity_csv
        out = run_parity_mode(in_path, args.target, args.output)
        print(json.dumps({
            "mode": "parity",
            "input": str(in_path),
            "n_obs": out["n_obs"],
            "total_iv_sum": out["total_iv_sum"],
            "auroc": out["validation"]["auroc"],
            "ks": out["validation"]["ks"],
            "psi": out["validation"]["psi"]["psi"],
            "compute_total_ms": out["timings_ms"]["compute_total_ms"],
            "peak_rss_mb": out["peak_rss_mb"],
        }, indent=2))
    else:
        res = run_bench_mode(
            args.parity_csv,
            args.scale_csv,
            args.target,
            args.scale_runs,
            args.output,
        )
        print(json.dumps({
            "output": str(args.output),
            "parity_median_ms": res["parity"]["median_ms"],
            "scale_median_ms": res["scale"]["median_ms"],
            "scale_ms_median": res["scale_ms_median"],
            "scale_peak_rss_mb": res["scale"]["peak_rss_mb"],
            "parity_auroc": res["parity"]["estimates"]["auroc"],
            "scale_auroc": res["scale"]["estimates"]["auroc"],
        }, indent=2))


if __name__ == "__main__":
    main()
