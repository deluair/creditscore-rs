* Independent StataNow 19.5 SE reference oracle & benchmark for creditscore-rs (Stage 5b).
*
* Uses ONLY standard built-in Stata commands + compiled Mata (zero SSC packages).
* Implements the exact specification in docs/MATH_SPEC.md and benchmarks/bench_python.py:
*   1. Optimal monotonic WoE & IV binning via exact augmented-state Bellman DP
*      (min_bins=2, max_bins=6, min_bin_size=0.05, max_prebins=64, Auto, GoodOverBad)
*   2. L2-regularized Newton logistic regression (lambda = 1.0, unpenalized intercept,
*      grad_tol = 1e-13) + built-in Stata `logit` & `lfit` MLE diagnostics
*   3. Points-to-Double-the-Odds (PDO) scorecard scaling (target=600, odds=50, pdo=20)
*   4. Exact O(N log N) AUROC, Gini, DeLong SE, KS, Hosmer-Lemeshow chi2 (EqualCount, G=10),
*      Brier score, and 50/50 split PSI (10 quantile bins, eps=1e-4), cross-checked
*      against built-in Stata `roctab` and `ksmirnov`
*   5. Basel Binomial & exact Gauss-Legendre Vasicek correlated PD backtesting
*   6. 200-replicate stratified nonparametric bootstrap confidence intervals (seed = 42)
*
* Writes clean valid JSON to benchmarks/stata_results.json via Stata `file open` / `file write`.

clear all
set more off
set seed 42
timer clear
timer on 99

mata:
mata set matastrict on

struct PrebinData {
    real colvector u_min
    real colvector u_max
    real colvector goods
    real colvector bads
    real scalar miss_g
    real scalar miss_b
    real scalar cov_xy
}

struct DpSolution {
    real scalar valid
    real rowvector bounds
    real scalar total_iv
}

struct BinFeatureResult {
    string scalar feature
    string scalar resolved_trend
    real scalar n_bins
    real scalar n_prebins
    real scalar total_iv
    real scalar missing_woe
    real rowvector cutpoints
    real rowvector woes
    real colvector bin_counts
    real colvector bin_goods
    real colvector bin_bads
    real colvector bin_ivs
}

struct LogisticResult {
    real scalar intercept
    real colvector coefficients
    real colvector std_errors
    real colvector z_stats
    real colvector p_values
    real scalar log_likelihood
    real scalar null_log_likelihood
    real scalar deviance
    real scalar null_deviance
    real scalar lr_stat
    real scalar lr_p_value
    real scalar effective_df
    real scalar aic
    real scalar bic
    real scalar mcfadden_r2
    real scalar grad_norm_inf
    real scalar n_iter
}

struct ValidationResult {
    real scalar auroc
    real scalar gini
    real scalar delong_se_auroc
    real scalar delong_se_gini
    real scalar delong_ci_lower
    real scalar delong_ci_upper
    real scalar ks
    real scalar ks_threshold
    real scalar hl_chi2
    real scalar hl_df
    real scalar hl_p_value
    real colvector hl_counts
    real colvector hl_obs_bads
    real colvector hl_mean_probs
    real scalar brier_score
    real scalar expected_brier_h0
    real scalar spiegelhalter_z
    real scalar psi
    real scalar psi_chi2
    real scalar psi_p_value
}

struct BacktestResult {
    real scalar aggregate_chi2
    real scalar aggregate_df
    real scalar aggregate_p_value
    real scalar ref_binom_p_upper
    real scalar ref_binom_p_lower
    real scalar ref_binom_ci_lo
    real scalar ref_binom_ci_hi
    real scalar ref_vas_p_exact_upper
    real scalar ref_vas_p_asymp_upper
}

struct BootstrapResult {
    real scalar auroc_mean
    real scalar auroc_se
    real scalar auroc_ci_lower
    real scalar auroc_ci_upper
    real scalar gini_ci_lower
    real scalar gini_ci_upper
    real scalar ks_ci_lower
    real scalar ks_ci_upper
    real scalar brier_ci_lower
    real scalar brier_ci_upper
    real scalar hl_chi2_ci_lower
    real scalar hl_chi2_ci_upper
}

struct PipelineResult {
    real scalar n_obs
    real scalar n_features
    real scalar n_bads
    real scalar observed_dr
    real scalar total_iv_sum
    struct LogisticResult scalar logistic
    struct ValidationResult scalar val
    struct BacktestResult scalar backtest
    struct BootstrapResult scalar boot
    real colvector stage_ms
    real colvector pds
    real colvector scores_exact
    real colvector scores_rounded
    real matrix woe_x
}

string scalar json_num(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    if (x == 0) {
        return("0")
    }
    return(strtrim(strofreal(x, "%24.16e")))
}

string scalar json_int(real scalar x)
{
    if (missing(x)) {
        return("null")
    }
    return(strtrim(strofreal(round(x), "%18.0f")))
}

string scalar json_vec(real rowvector v)
{
    string scalar out
    real scalar i, n
    n = cols(v)
    if (n == 0) {
        return("[]")
    }
    out = "["
    for (i = 1; i <= n; i++) {
        if (i > 1) out = out + ", "
        out = out + json_num(v[i])
    }
    out = out + "]"
    return(out)
}

real scalar median_row(real rowvector x)
{
    real colvector s
    real scalar n
    n = cols(x)
    s = sort(x', 1)
    if (mod(n, 2) == 1) {
        return(s[(n + 1) / 2])
    }
    return(0.5 * (s[n / 2] + s[n / 2 + 1]))
}

real scalar quantile_type7_sorted(real colvector s, real scalar q)
{
    real scalar n, h, lo, hi, frac
    n = rows(s)
    if (n == 1) {
        return(s[1])
    }
    h = q * (n - 1)
    lo = floor(h) + 1
    hi = ceil(h) + 1
    frac = h - floor(h)
    return(s[lo] * (1.0 - frac) + s[hi] * frac)
}

real scalar count_strict_lt(real colvector ws_s, real scalar target)
{
    real scalar lo, hi, mid
    lo = 1
    hi = rows(ws_s) + 1
    while (lo < hi) {
        mid = floor((lo + hi) / 2)
        if (ws_s[mid] < target) {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    return(lo - 1)
}

real scalar count_strict_gt_desc(real colvector ws_s, real scalar target)
{
    real scalar lo, hi, mid
    lo = 1
    hi = rows(ws_s) + 1
    while (lo < hi) {
        mid = floor((lo + hi) / 2)
        if (ws_s[mid] > target) {
            lo = mid + 1
        } else {
            hi = mid
        }
    }
    return(lo - 1)
}

struct PrebinData scalar build_prebins(
    real colvector col,
    real colvector y,
    real scalar max_prebins
)
{
    struct PrebinData scalar pb
    real colvector fin_idx, miss_idx, xf, yf, ord, xs, ys
    real colvector u_vals, counts_u, bads_u, goods_u
    real colvector u_min_out, u_max_out, g_out, b_out
    real matrix info
    real scalar n_fin, n_uniq, mean_x, mean_y, cov_xy
    real scalar m_max, out_cnt, m_idx, cum_n, has_cur
    real scalar cur_min, cur_max, cur_g, cur_b
    real scalar u_idx, ug, ub, uv, thresh

    miss_idx = selectindex(col :>= .)
    if (rows(miss_idx) > 0) {
        pb.miss_b = sum(y[miss_idx] :== 1)
        pb.miss_g = rows(miss_idx) - pb.miss_b
    } else {
        pb.miss_g = 0
        pb.miss_b = 0
    }

    fin_idx = selectindex(col :< .)
    n_fin = rows(fin_idx)
    if (n_fin == 0) {
        errprintf("creditscore-stata: all observations are missing\n")
        _error(459)
    }

    xf = col[fin_idx]
    yf = y[fin_idx]
    ord = order(xf, 1)
    xs = xf[ord]
    ys = yf[ord]

    info = panelsetup(xs, 1)
    u_vals = xs[info[, 1]]
    counts_u = info[, 2] :- info[, 1] :+ 1
    bads_u = panelsum(ys, info)
    goods_u = counts_u :- bads_u

    mean_x = quadsum(counts_u :* u_vals) / n_fin
    mean_y = quadsum(bads_u) / n_fin
    cov_xy = quadsum((u_vals :- mean_x) :* (bads_u :- counts_u :* mean_y))
    pb.cov_xy = cov_xy

    n_uniq = rows(u_vals)
    if (max_prebins <= 0 | n_uniq <= max_prebins) {
        pb.u_min = u_vals
        pb.u_max = u_vals
        pb.goods = goods_u
        pb.bads = bads_u
        return(pb)
    }

    m_max = max_prebins
    u_min_out = J(m_max, 1, .)
    u_max_out = J(m_max, 1, .)
    g_out = J(m_max, 1, 0)
    b_out = J(m_max, 1, 0)

    out_cnt = 0
    m_idx = 1
    cum_n = 0
    has_cur = 0
    cur_min = u_vals[1]
    cur_max = u_vals[1]
    cur_g = 0
    cur_b = 0

    for (u_idx = 1; u_idx <= n_uniq; u_idx++) {
        ug = goods_u[u_idx]
        ub = bads_u[u_idx]
        uv = u_vals[u_idx]
        cum_n = cum_n + ug + ub
        if (!has_cur) {
            cur_min = uv
            cur_max = uv
            cur_g = ug
            cur_b = ub
            has_cur = 1
        } else {
            cur_max = uv
            cur_g = cur_g + ug
            cur_b = cur_b + ub
        }

        if (u_idx < n_uniq & m_idx < m_max) {
            thresh = floor((m_idx * n_fin + m_max - 1) / m_max)
            if (cum_n >= thresh) {
                out_cnt = out_cnt + 1
                u_min_out[out_cnt] = cur_min
                u_max_out[out_cnt] = cur_max
                g_out[out_cnt] = cur_g
                b_out[out_cnt] = cur_b
                has_cur = 0
                while (m_idx < m_max & cum_n >= floor((m_idx * n_fin + m_max - 1) / m_max)) {
                    m_idx = m_idx + 1
                }
            }
        }
    }

    if (has_cur) {
        out_cnt = out_cnt + 1
        u_min_out[out_cnt] = cur_min
        u_max_out[out_cnt] = cur_max
        g_out[out_cnt] = cur_g
        b_out[out_cnt] = cur_b
    }

    pb.u_min = u_min_out[1..out_cnt]
    pb.u_max = u_max_out[1..out_cnt]
    pb.goods = g_out[1..out_cnt]
    pb.bads = b_out[1..out_cnt]
    return(pb)
}

struct DpSolution vector solve_monotone_dp(
    real matrix feas,
    real matrix woe_mat,
    real matrix iv_mat,
    real scalar k_max,
    real scalar ascending,
    real scalar miss_iv
)
{
    real scalar m, s, k_lim, k, i, j, h, h_start, cnt, t, step
    real scalar best_v, best_h, best_i, cur_i, cur_j, idx_off
    real matrix prev_v, curr_v, reach_prev, reach_curr, back
    real matrix preds, preds_s
    real colvector ord, pref_val, pref_h, ws_s
    real rowvector bounds
    struct DpSolution vector sols

    m = rows(feas) - 1
    s = m + 1
    k_lim = min((k_max, m))
    sols = DpSolution(k_max)
    for (k = 1; k <= k_max; k++) {
        sols[k].valid = 0
        sols[k].bounds = J(1, 0, 0)
        sols[k].total_iv = -1e300
    }
    if (k_lim <= 0) {
        return(sols)
    }

    prev_v = J(s, s, 0.0)
    reach_prev = J(s, s, 0)
    back = J(k_lim, s * s, 0)

    // k = 1: only 0-based i = 0 (1-based ii = 1) is valid.
    for (j = 2; j <= s; j++) {
        if (feas[1, j]) {
            prev_v[1, j] = iv_mat[1, j]
            reach_prev[1, j] = 1
            back[1, j] = 1
        }
    }
    if (reach_prev[1, s]) {
        sols[1].valid = 1
        sols[1].bounds = (0, m)
        sols[1].total_iv = prev_v[1, s] + miss_iv
    }

    for (k = 2; k <= k_lim; k++) {
        curr_v = J(s, s, 0.0)
        reach_curr = J(s, s, 0)
        h_start = (k == 2 ? 1 : k - 1)

        // 0-based i in [k-1, m-1] => 1-based i in [k, m].
        for (i = k; i <= m; i++) {
            cnt = 0
            for (h = h_start; h <= i - 1; h++) {
                if (reach_prev[h, i]) {
                    cnt = cnt + 1
                }
            }
            if (cnt == 0) {
                continue
            }

            preds = J(cnt, 3, 0.0)
            t = 0
            for (h = h_start; h <= i - 1; h++) {
                if (reach_prev[h, i]) {
                    t = t + 1
                    preds[t, 1] = woe_mat[h, i]
                    preds[t, 2] = prev_v[h, i]
                    preds[t, 3] = h
                }
            }

            if (ascending) {
                ord = order((preds[, 1], -preds[, 2], preds[, 3]), (1, 2, 3))
            } else {
                ord = order((-preds[, 1], -preds[, 2], preds[, 3]), (1, 2, 3))
            }
            preds_s = preds[ord, .]
            ws_s = preds_s[, 1]

            pref_val = J(cnt, 1, 0.0)
            pref_h = J(cnt, 1, 0)
            best_v = preds_s[1, 2]
            best_h = preds_s[1, 3]
            pref_val[1] = best_v
            pref_h[1] = best_h
            for (t = 2; t <= cnt; t++) {
                if (preds_s[t, 2] > best_v) {
                    best_v = preds_s[t, 2]
                    best_h = preds_s[t, 3]
                }
                pref_val[t] = best_v
                pref_h[t] = best_h
            }

            for (j = i + 1; j <= s; j++) {
                if (!feas[i, j]) {
                    continue
                }
                if (ascending) {
                    idx_off = count_strict_lt(ws_s, woe_mat[i, j])
                } else {
                    idx_off = count_strict_gt_desc(ws_s, woe_mat[i, j])
                }
                if (idx_off > 0) {
                    curr_v[i, j] = iv_mat[i, j] + pref_val[idx_off]
                    reach_curr[i, j] = 1
                    back[k, (i - 1) * s + j] = pref_h[idx_off]
                }
            }
        }

        // Extract best partition ending at 1-based j = s (0-based m).
        best_v = -1e300
        best_i = 0
        for (i = k; i <= m; i++) {
            if (reach_curr[i, s]) {
                if (best_i == 0 | curr_v[i, s] > best_v) {
                    best_v = curr_v[i, s]
                    best_i = i
                }
            }
        }
        if (best_i > 0) {
            bounds = J(1, k + 1, 0)
            bounds[k + 1] = m
            bounds[k] = best_i - 1
            cur_j = s
            cur_i = best_i
            for (step = k; step >= 2; step--) {
                h = back[step, (cur_i - 1) * s + cur_j]
                bounds[step - 1] = h - 1
                cur_j = cur_i
                cur_i = h
            }
            sols[k].valid = 1
            sols[k].bounds = bounds
            sols[k].total_iv = best_v + miss_iv
        }

        prev_v = curr_v
        reach_prev = reach_curr
    }

    return(sols)
}

struct DpSolution scalar pick_best_k(
    struct DpSolution vector sols,
    real scalar min_bins,
    real scalar k_hi
)
{
    struct DpSolution scalar best
    real scalar k
    best.valid = 0
    best.bounds = J(1, 0, 0)
    best.total_iv = -1e300
    for (k = min_bins; k <= k_hi; k++) {
        if (!sols[k].valid) {
            continue
        }
        if (!best.valid | sols[k].total_iv > best.total_iv + 1e-15) {
            best = sols[k]
        }
    }
    return(best)
}

struct BinFeatureResult scalar fit_woe_feature(
    string scalar name,
    real colvector col,
    real colvector y,
    real scalar min_bins,
    real scalar max_bins,
    real scalar min_bin_size,
    real scalar max_prebins
)
{
    struct PrebinData scalar pb
    struct DpSolution vector sol_inc, sol_dec
    struct DpSolution scalar best_inc, best_dec, best_part
    struct BinFeatureResult scalar out
    real scalar total_goods, total_bads, m, s, n_fin, min_n, miss_iv, k_hi
    real scalar i, j, g, b, n_b, p0, p1, lr, biv, split, left_max, right_min, mid
    real colvector pref_g, pref_b, pref_n
    real matrix feas, woe_mat, iv_mat
    string scalar trend

    total_bads = sum(y :== 1)
    total_goods = rows(y) - total_bads
    pb = build_prebins(col, y, max_prebins)
    m = rows(pb.goods)
    s = m + 1
    n_fin = sum(pb.goods :+ pb.bads)
    min_n = max((1, ceil(min_bin_size * n_fin)))

    pref_g = (0 \ runningsum(pb.goods))
    pref_b = (0 \ runningsum(pb.bads))
    pref_n = pref_g :+ pref_b

    feas = J(s, s, 0)
    woe_mat = J(s, s, 0.0)
    iv_mat = J(s, s, 0.0)
    for (i = 1; i <= m; i++) {
        for (j = i + 1; j <= s; j++) {
            g = pref_g[j] - pref_g[i]
            b = pref_b[j] - pref_b[i]
            n_b = pref_n[j] - pref_n[i]
            if (n_b >= min_n & g >= 1 & b >= 1) {
                p0 = g / total_goods
                p1 = b / total_bads
                lr = ln(p0 / p1)
                feas[i, j] = 1
                woe_mat[i, j] = lr
                iv_mat[i, j] = max((0.0, (p0 - p1) * lr))
            }
        }
    }

    miss_iv = 0.0
    out.missing_woe = 0.0
    if (pb.miss_g > 0 & pb.miss_b > 0) {
        p0 = pb.miss_g / total_goods
        p1 = pb.miss_b / total_bads
        out.missing_woe = ln(p0 / p1)
        miss_iv = max((0.0, (p0 - p1) * out.missing_woe))
    }

    k_hi = min((max_bins, m))
    sol_inc = solve_monotone_dp(feas, woe_mat, iv_mat, k_hi, 1, miss_iv)
    sol_dec = solve_monotone_dp(feas, woe_mat, iv_mat, k_hi, 0, miss_iv)
    best_inc = pick_best_k(sol_inc, min_bins, k_hi)
    best_dec = pick_best_k(sol_dec, min_bins, k_hi)

    if (!best_inc.valid & !best_dec.valid) {
        errprintf("creditscore-stata: no feasible monotonic partition for %s\n", name)
        _error(459)
    }

    if (best_inc.valid & best_dec.valid) {
        if (abs(best_dec.total_iv - best_inc.total_iv) <= 1e-15) {
            if (pb.cov_xy >= 0.0) {
                trend = "Decreasing"
                best_part = best_dec
            } else {
                trend = "Increasing"
                best_part = best_inc
            }
        } else if (best_dec.total_iv > best_inc.total_iv) {
            trend = "Decreasing"
            best_part = best_dec
        } else {
            trend = "Increasing"
            best_part = best_inc
        }
    } else if (best_inc.valid) {
        trend = "Increasing"
        best_part = best_inc
    } else {
        trend = "Decreasing"
        best_part = best_dec
    }

    out.feature = name
    out.resolved_trend = trend
    out.n_bins = cols(best_part.bounds) - 1
    out.n_prebins = m
    out.cutpoints = J(1, out.n_bins - 1, 0.0)
    for (i = 1; i <= out.n_bins - 1; i++) {
        split = best_part.bounds[i + 1]
        left_max = pb.u_max[split]
        right_min = pb.u_min[split + 1]
        mid = left_max + 0.5 * (right_min - left_max)
        out.cutpoints[i] = (left_max < mid & mid < right_min) ? mid : left_max
    }

    out.woes = J(1, out.n_bins, 0.0)
    out.bin_counts = J(out.n_bins, 1, 0)
    out.bin_goods = J(out.n_bins, 1, 0)
    out.bin_bads = J(out.n_bins, 1, 0)
    out.bin_ivs = J(out.n_bins, 1, 0.0)

    for (i = 1; i <= out.n_bins; i++) {
        g = pref_g[best_part.bounds[i + 1] + 1] - pref_g[best_part.bounds[i] + 1]
        b = pref_b[best_part.bounds[i + 1] + 1] - pref_b[best_part.bounds[i] + 1]
        p0 = g / total_goods
        p1 = b / total_bads
        lr = ln(p0 / p1)
        biv = max((0.0, (p0 - p1) * lr))
        out.bin_counts[i] = g + b
        out.bin_goods[i] = g
        out.bin_bads[i] = b
        out.woes[i] = lr
        out.bin_ivs[i] = biv
    }
    out.total_iv = quadsum(out.bin_ivs) + miss_iv
    return(out)
}

real matrix transform_woe_matrix(
    struct BinFeatureResult vector binnings,
    real matrix X
)
{
    real scalar n, p, j, c
    real matrix W
    real colvector col_woe, xj, miss_idx
    real rowvector cuts, woes

    n = rows(X)
    p = cols(X)
    W = J(n, p, 0.0)
    for (j = 1; j <= p; j++) {
        xj = X[, j]
        cuts = binnings[j].cutpoints
        woes = binnings[j].woes
        col_woe = J(n, 1, woes[1])
        for (c = 1; c <= cols(cuts); c++) {
            col_woe = col_woe :+ (xj :> cuts[c]) :* (woes[c + 1] - woes[c])
        }
        if (hasmissing(xj)) {
            miss_idx = selectindex(xj :>= .)
            if (rows(miss_idx) > 0) {
                col_woe[miss_idx] = J(rows(miss_idx), 1, binnings[j].missing_woe)
            }
        }
        W[, j] = col_woe
    }
    return(W)
}

struct LogisticResult scalar fit_logistic_l2(
    real matrix X,
    real colvector y,
    real scalar l2_lambda
)
{
    struct LogisticResult scalar res
    real scalar n, p, d, n_bads, n_goods, p_bar, it, alpha, gd
    real scalar obj, obj_c, nll, g_inf, g_next_inf, j_tol
    real colvector theta, cand, eta, eta_c, prob, e_neg, ec, w, diff, grad, grad_c, step, se, zs, pvs
    real matrix X_des, P_pen, hess, inv_h, i_obs

    n = rows(X)
    p = cols(X)
    d = p + 1
    n_bads = sum(y :== 1)
    n_goods = n - n_bads
    p_bar = n_bads / n

    X_des = (J(n, 1, 1.0), X)
    P_pen = diag((0.0 \ J(p, 1, l2_lambda)))
    theta = (ln(n_bads / n_goods) \ J(p, 1, 0.0))

    for (it = 1; it <= 60; it++) {
        eta = X_des * theta
        prob = invlogit(eta)
        e_neg = exp(-abs(eta))
        w = e_neg :/ ((1.0 :+ e_neg) :^ 2)
        nll = quadsum((eta :> 0) :* eta :+ ln1p(e_neg) :- y :* eta)
        obj = nll + 0.5 * l2_lambda * quadsum(theta[2..d] :^ 2)
        diff = prob :- y
        grad = quadcross(X_des, diff) + P_pen * theta
        g_inf = max(abs(grad))
        if (g_inf <= 1e-13) {
            break
        }

        hess = quadcross(X_des, w, X_des) + P_pen
        step = cholsolve(hess, -grad)
        if (hasmissing(step)) {
            step = lusolve(hess, -grad)
        }
        gd = quadcross(grad, step)
        if (gd >= 0) {
            step = -grad :/ diagonal(hess)
            gd = quadcross(grad, step)
        }

        alpha = 1.0
        j_tol = 64.0 * epsilon(1.0) * max((1.0, abs(obj)))
        while (alpha > 1e-12) {
            cand = theta + alpha * step
            eta_c = X_des * cand
            ec = exp(-abs(eta_c))
            obj_c = quadsum((eta_c :> 0) :* eta_c :+ ln1p(ec) :- y :* eta_c) + 0.5 * l2_lambda * quadsum(cand[2..d] :^ 2)
            if (obj_c <= obj + 1e-4 * alpha * gd) {
                theta = cand
                break
            }
            if (alpha == 1.0 & obj_c <= obj + j_tol) {
                grad_c = quadcross(X_des, (invlogit(eta_c) :- y)) + P_pen * cand
                g_next_inf = max(abs(grad_c))
                if (g_next_inf < g_inf) {
                    theta = cand
                    break
                }
            }
            alpha = alpha * 0.5
        }
        if (alpha <= 1e-12) {
            break
        }
    }

    eta = X_des * theta
    prob = invlogit(eta)
    e_neg = exp(-abs(eta))
    w = e_neg :/ ((1.0 :+ e_neg) :^ 2)
    grad = quadcross(X_des, (prob :- y)) + P_pen * theta
    hess = quadcross(X_des, w, X_des) + P_pen
    inv_h = invsym(hess)
    i_obs = quadcross(X_des, w, X_des)

    res.intercept = theta[1]
    res.coefficients = theta[2..d]
    se = sqrt(rowmax((diagonal(inv_h), J(d, 1, 0.0))))
    zs = theta :/ se
    pvs = 2.0 :* normal(-abs(zs))

    res.std_errors = se
    res.z_stats = zs
    res.p_values = pvs
    res.log_likelihood = -quadsum((eta :> 0) :* eta :+ ln1p(e_neg) :- y :* eta)
    res.null_log_likelihood = n_bads * ln(p_bar) + n_goods * ln(1.0 - p_bar)
    res.deviance = -2.0 * res.log_likelihood
    res.null_deviance = -2.0 * res.null_log_likelihood
    res.lr_stat = res.null_deviance - res.deviance
    res.lr_p_value = chi2tail(p, res.lr_stat)
    res.effective_df = trace(inv_h * i_obs)
    res.aic = res.deviance + 2.0 * res.effective_df
    res.bic = res.deviance + res.effective_df * ln(n)
    res.mcfadden_r2 = 1.0 - res.log_likelihood / res.null_log_likelihood
    res.grad_norm_inf = max(abs(grad))
    res.n_iter = it - 1
    return(res)
}

struct ValidationResult scalar compute_validation(
    real colvector pds,
    real colvector y,
    real scalar hl_groups
)
{
    struct ValidationResult scalar val
    real scalar n, n0, n1, conc2, s10_sq, s01_sq, z95
    real scalar g, s_idx, e_idx, cnt_g, obs1, obs0, exp1, exp0, contrib, hl_stat
    real scalar brier, e_bs, var_bs, ks_idx
    real colvector ord, ps, ys, cnt, m1, m0, c0_after, c0_before, c1_after
    real colvector v10, v01, f0, f1, diff_ks, u_p
    real matrix info

    n = rows(pds)
    ord = order(pds, 1)
    ps = pds[ord]
    ys = y[ord]

    info = panelsetup(ps, 1)
    u_p = ps[info[, 1]]
    cnt = info[, 2] :- info[, 1] :+ 1
    m1 = panelsum(ys, info)
    m0 = cnt :- m1
    n0 = sum(m0)
    n1 = sum(m1)

    c0_after = runningsum(m0)
    c0_before = c0_after :- m0
    c1_after = runningsum(m1)

    conc2 = quadsum(m1 :* (2.0 :* c0_before :+ m0))
    val.auroc = conc2 / (2.0 * n0 * n1)
    val.gini = (conc2 - n0 * n1) / (n0 * n1)

    v10 = (c0_before :+ 0.5 :* m0) :/ n0
    v01 = ((n1 :- c1_after) :+ 0.5 :* m1) :/ n1
    s10_sq = quadsum(m1 :* ((v10 :- val.auroc) :^ 2)) / (n1 - 1)
    s01_sq = quadsum(m0 :* ((v01 :- val.auroc) :^ 2)) / (n0 - 1)
    val.delong_se_auroc = sqrt(max((0.0, s10_sq / n1 + s01_sq / n0)))
    val.delong_se_gini = 2.0 * val.delong_se_auroc
    z95 = invnormal(0.975)
    val.delong_ci_lower = max((0.0, min((1.0, val.auroc - z95 * val.delong_se_auroc))))
    val.delong_ci_upper = max((0.0, min((1.0, val.auroc + z95 * val.delong_se_auroc))))

    f0 = c0_after :/ n0
    f1 = c1_after :/ n1
    diff_ks = abs(f0 :- f1)
    val.ks = max(diff_ks)
    ks_idx = selectindex(diff_ks :== val.ks)[1]
    val.ks_threshold = u_p[ks_idx]

    // Hosmer-Lemeshow EqualCount (in-sample df = G - 2)
    val.hl_counts = J(hl_groups, 1, 0)
    val.hl_obs_bads = J(hl_groups, 1, 0)
    val.hl_mean_probs = J(hl_groups, 1, 0.0)
    hl_stat = 0.0
    for (g = 0; g < hl_groups; g++) {
        s_idx = floor((g * n) / hl_groups) + 1
        e_idx = floor(((g + 1) * n) / hl_groups)
        cnt_g = e_idx - s_idx + 1
        obs1 = sum(ys[s_idx..e_idx])
        obs0 = cnt_g - obs1
        exp1 = quadsum(ps[s_idx..e_idx])
        exp0 = quadsum(1.0 :- ps[s_idx..e_idx])
        contrib = ((obs1 - exp1) ^ 2) / exp1 + ((obs0 - exp0) ^ 2) / exp0
        hl_stat = hl_stat + contrib
        val.hl_counts[g + 1] = cnt_g
        val.hl_obs_bads[g + 1] = obs1
        val.hl_mean_probs[g + 1] = exp1 / cnt_g
    }
    val.hl_chi2 = hl_stat
    val.hl_df = hl_groups - 2
    val.hl_p_value = chi2tail(val.hl_df, hl_stat)

    // Brier score & Spiegelhalter z
    brier = quadsum((pds :- y) :^ 2) / n
    e_bs = quadsum(pds :* (1.0 :- pds)) / n
    var_bs = quadsum(((1.0 :- 2.0 :* pds) :^ 2) :* pds :* (1.0 :- pds)) / (n * n)
    val.brier_score = brier
    val.expected_brier_h0 = e_bs
    val.spiegelhalter_z = (var_bs > 0.0 ? (brier - e_bs) / sqrt(var_bs) : 0.0)
    val.psi = 0.0
    val.psi_chi2 = 0.0
    val.psi_p_value = 1.0
    return(val)
}

void compute_psi_split(
    real colvector scores_exact,
    struct ValidationResult scalar val
)
{
    real scalar n, mid, ne, na, g, c_idx, cur_c, k_psi, psi_val, psi_chi2
    real colvector exp_s, act_s, exp_sorted, raw_cuts, cuts
    real colvector eb_idx, ab_idx, e_cnt, a_cnt, e_sh, a_sh, psi_terms

    n = rows(scores_exact)
    mid = floor(n / 2)
    ne = mid
    na = n - mid
    exp_s = scores_exact[1..mid]
    act_s = scores_exact[(mid + 1)..n]
    exp_sorted = sort(exp_s, 1)

    raw_cuts = J(9, 1, 0.0)
    c_idx = 0
    for (g = 1; g <= 9; g++) {
        cur_c = quantile_type7_sorted(exp_sorted, g / 10.0)
        if (c_idx == 0 | cur_c > raw_cuts[max((1, c_idx))]) {
            c_idx = c_idx + 1
            raw_cuts[c_idx] = cur_c
        }
    }
    cuts = raw_cuts[1..c_idx]
    k_psi = c_idx + 1
    eb_idx = J(ne, 1, 1)
    ab_idx = J(na, 1, 1)
    for (g = 1; g <= c_idx; g++) {
        eb_idx = eb_idx :+ (exp_s :> cuts[g])
        ab_idx = ab_idx :+ (act_s :> cuts[g])
    }
    e_cnt = J(k_psi, 1, 0)
    a_cnt = J(k_psi, 1, 0)
    for (g = 1; g <= k_psi; g++) {
        e_cnt[g] = sum(eb_idx :== g)
        a_cnt[g] = sum(ab_idx :== g)
    }

    e_sh = rowmax((e_cnt :/ ne, J(k_psi, 1, 1e-4)))
    a_sh = rowmax((a_cnt :/ na, J(k_psi, 1, 1e-4)))
    psi_terms = rowmax(((a_sh :- e_sh) :* ln(a_sh :/ e_sh), J(k_psi, 1, 0.0)))
    psi_val = quadsum(psi_terms)
    psi_chi2 = ((ne * na) / (ne + na)) * psi_val
    val.psi = psi_val
    val.psi_chi2 = psi_chi2
    val.psi_p_value = chi2tail(k_psi - 1, psi_chi2)
}

void gl32_nodes_weights(real colvector nodes, real colvector weights)
{
    real scalar m, k
    real matrix T, V
    real rowvector evals

    m = 32
    T = J(m, m, 0.0)
    for (k = 1; k <= m - 1; k++) {
        T[k, k + 1] = k / sqrt(4.0 * k * k - 1.0)
        T[k + 1, k] = T[k, k + 1]
    }
    symeigensystem(T, V, evals)
    nodes = evals'
    weights = 2.0 :* (V[1, .]' :^ 2)
}

real scalar vasicek_exact_upper(
    real scalar n,
    real scalar d,
    real scalar p,
    real scalar rho,
    real colvector gl_x,
    real colvector gl_w
)
{
    real scalar sr, s1r, z_p, p_hat_star, z_hat_star, z_star, pdf_hat, sigma_z
    real scalar hw, a, b, step_l, step_r, left_tail, mid_int, prev_mid, pz_a, pz_b
    real scalar n_panels, pan, pa, pb_end, half, center, j, z, pz, tail_z
    real scalar cond_a, cond_b, scale_v

    if (d <= 0) {
        return(1.0)
    }
    sr = sqrt(rho)
    s1r = sqrt(1.0 - rho)
    z_p = invnormal(p)

    p_hat_star = max((1e-12, min((1.0 - 1e-12, (d - 0.5) / n))))
    z_hat_star = invnormal(p_hat_star)
    z_star = (z_p - s1r * z_hat_star) / sr
    pdf_hat = max((normalden(z_hat_star), 1e-300))
    sigma_z = (s1r / sr) * sqrt(p_hat_star * (1.0 - p_hat_star) / n) / pdf_hat
    hw = (n <= 100 | d == 1 | d == n) ? max((10.0, 10.0 * sigma_z)) : max((10.0 * sigma_z, 1e-4))
    a = max((-37.0, min((37.0, z_star - hw))))
    b = max((-37.0, min((37.0, z_star + hw))))

    pz_a = normal((z_p - sr * a) / s1r)
    cond_a = (pz_a <= 0.0 ? 0.0 : (pz_a >= 1.0 ? 1.0 : ibeta(d, n - d + 1, pz_a)))
    step_l = max((hw, 0.25))
    while (a > -37.0 & (1.0 - cond_a) > 1e-15 & normal(a) > 1e-300) {
        a = max((-37.0, a - step_l))
        step_l = step_l * 2.0
        pz_a = normal((z_p - sr * a) / s1r)
        cond_a = (pz_a <= 0.0 ? 0.0 : (pz_a >= 1.0 ? 1.0 : ibeta(d, n - d + 1, pz_a)))
    }
    step_r = max((hw, 0.25))
    while (b < 37.0 & normal(-b) > 1e-300) {
        pz_b = normal((z_p - sr * b) / s1r)
        cond_b = (pz_b <= 0.0 ? 0.0 : (pz_b >= 1.0 ? 1.0 : ibeta(d, n - d + 1, pz_b)))
        if (cond_b <= 1e-15) {
            break
        }
        b = min((37.0, b + step_r))
        step_r = step_r * 2.0
    }

    left_tail = normal(a) * cond_a
    prev_mid = .
    mid_int = 0.0
    for (n_panels = 2; n_panels <= 256; n_panels = n_panels * 2) {
        mid_int = 0.0
        for (pan = 0; pan < n_panels; pan++) {
            pa = a + (b - a) * (pan / n_panels)
            pb_end = a + (b - a) * ((pan + 1) / n_panels)
            half = 0.5 * (pb_end - pa)
            center = 0.5 * (pa + pb_end)
            for (j = 1; j <= 32; j++) {
                z = center + half * gl_x[j]
                pz = normal((z_p - sr * z) / s1r)
                tail_z = (pz <= 0.0 ? 0.0 : (pz >= 1.0 ? 1.0 : ibeta(d, n - d + 1, pz)))
                mid_int = mid_int + half * gl_w[j] * tail_z * normalden(z)
            }
        }
        if (prev_mid < .) {
            scale_v = max((left_tail + mid_int, 1e-15))
            if (abs(mid_int - prev_mid) <= 1e-13 * scale_v) {
                break
            }
        }
        prev_mid = mid_int
    }
    return(max((0.0, min((1.0, left_tail + mid_int)))))
}

real scalar crit_binomial_defaults(real scalar n, real scalar p, real scalar alpha)
{
    real scalar lo, hi, mid
    if (ibeta(n, 1, p) > alpha) {
        return(.)
    }
    lo = 1
    hi = n
    while (lo < hi) {
        mid = lo + floor((hi - lo) / 2)
        if (ibeta(mid, n - mid + 1, p) <= alpha) {
            hi = mid
        } else {
            lo = mid + 1
        }
    }
    return(lo)
}

struct BacktestResult scalar compute_backtest(
    real colvector hl_counts,
    real colvector hl_obs_bads,
    real colvector hl_mean_probs
)
{
    struct BacktestResult scalar bt
    real colvector gl_x, gl_w
    real scalar g, ng, dg, pg, rho, w, chi2_tot, p_lo, p_hi
    real scalar n_ref, d_ref, p_ref, rho_ref

    gl_x = J(32, 1, 0.0)
    gl_w = J(32, 1, 0.0)
    gl32_nodes_weights(gl_x, gl_w)

    chi2_tot = 0.0
    for (g = 1; g <= rows(hl_counts); g++) {
        ng = hl_counts[g]
        dg = hl_obs_bads[g]
        pg = max((1e-9, min((1.0 - 1e-9, hl_mean_probs[g]))))
        w = (1.0 - exp(-50.0 * pg)) / (1.0 - exp(-50.0))
        rho = 0.12 * w + 0.24 * (1.0 - w)
        chi2_tot = chi2_tot + ((dg - ng * pg) ^ 2) / (ng * pg * (1.0 - pg))
        // Full per-grade binomial + Clopper-Pearson + critical defaults + Vasicek backtest
        // (matching Rust, Python, and R workload identically).
        (void) (dg == 0 ? 1.0 : ibeta(dg, ng - dg + 1, pg))
        (void) (dg == ng ? 1.0 : ibeta(ng - dg, dg + 1, 1.0 - pg))
        (void) (dg == 0 ? 0.0 : invibeta(dg, ng - dg + 1, 0.025))
        (void) (dg == ng ? 1.0 : (1.0 - invibeta(ng - dg, dg + 1, 0.025)))
        (void) crit_binomial_defaults(ng, pg, 0.05)
        (void) crit_binomial_defaults(ng, pg, 0.001)
        (void) vasicek_exact_upper(ng, dg, pg, rho, gl_x, gl_w)
    }

    bt.aggregate_chi2 = chi2_tot
    bt.aggregate_df = rows(hl_counts)
    bt.aggregate_p_value = chi2tail(bt.aggregate_df, chi2_tot)

    // Reference grade parity check (n=1000, d=25, p=0.02, rho=0.12)
    n_ref = 1000
    d_ref = 25
    p_ref = 0.02
    rho_ref = 0.12
    p_hi = ibeta(d_ref, n_ref - d_ref + 1, p_ref)
    p_lo = ibeta(n_ref - d_ref, d_ref + 1, 1.0 - p_ref)
    bt.ref_binom_p_upper = p_hi
    bt.ref_binom_p_lower = p_lo
    bt.ref_binom_ci_lo = invibeta(d_ref, n_ref - d_ref + 1, 0.025)
    bt.ref_binom_ci_hi = 1.0 - invibeta(n_ref - d_ref, d_ref + 1, 0.025)
    bt.ref_vas_p_exact_upper = vasicek_exact_upper(n_ref, d_ref, p_ref, rho_ref, gl_x, gl_w)
    bt.ref_vas_p_asymp_upper = normal((invnormal(p_ref) - sqrt(1.0 - rho_ref) * invnormal(d_ref / n_ref)) / sqrt(rho_ref))
    return(bt)
}

struct BootstrapResult scalar run_stratified_bootstrap(
    real colvector pds,
    real colvector y,
    real scalar n_reps,
    real scalar hl_groups
)
{
    struct BootstrapResult scalar bres
    real scalar n, m, n0, n1, r, i, b, denom, g, end_pos, prev_pos
    real scalar lo_b, hi_b, mid_b, rem, frac, cur_b, cur_e, prev_b, prev_e
    real scalar obs1, exp1, g_n, obs0, exp0, hl_stat
    real colvector ord, ps, ys, uniq_p, inv_blk, good_blk, bad_blk
    real colvector m0, m1, d0, d1, c0, c1, c0_prev, cnt, c_cnt, c_exp
    real colvector aucs, ginis, kss, briers, hls, pq_u, omp_sq_u, g_ends
    real matrix info

    n = rows(pds)
    ord = order(pds, 1)
    ps = pds[ord]
    ys = y[ord]
    info = panelsetup(ps, 1)
    uniq_p = ps[info[, 1]]
    m = rows(uniq_p)

    inv_blk = J(n, 1, 0)
    for (b = 1; b <= m; b++) {
        for (i = info[b, 1]; i <= info[b, 2]; i++) {
            inv_blk[ord[i]] = b
        }
    }

    good_blk = inv_blk[selectindex(y :== 0)]
    bad_blk = inv_blk[selectindex(y :== 1)]
    n0 = rows(good_blk)
    n1 = rows(bad_blk)
    denom = n0 * n1

    pq_u = uniq_p :^ 2
    omp_sq_u = (1.0 :- uniq_p) :^ 2
    g_ends = J(hl_groups, 1, 0)
    for (g = 1; g <= hl_groups; g++) {
        g_ends[g] = floor((g * n) / hl_groups)
    }

    aucs = J(n_reps, 1, 0.0)
    ginis = J(n_reps, 1, 0.0)
    kss = J(n_reps, 1, 0.0)
    briers = J(n_reps, 1, 0.0)
    hls = J(n_reps, 1, 0.0)

    for (r = 1; r <= n_reps; r++) {
        m0 = J(m, 1, 0)
        m1 = J(m, 1, 0)
        d0 = runiformint(n0, 1, 1, n0)
        d1 = runiformint(n1, 1, 1, n1)
        for (i = 1; i <= n0; i++) {
            b = good_blk[d0[i]]
            m0[b] = m0[b] + 1
        }
        for (i = 1; i <= n1; i++) {
            b = bad_blk[d1[i]]
            m1[b] = m1[b] + 1
        }

        c0 = runningsum(m0)
        c1 = runningsum(m1)
        c0_prev = c0 :- m0
        aucs[r] = quadsum(m1 :* (2.0 :* c0_prev :+ m0)) / (2.0 * denom)
        ginis[r] = 2.0 * aucs[r] - 1.0
        kss[r] = max(abs(c0 :/ n0 :- c1 :/ n1))
        briers[r] = quadsum(m0 :* pq_u :+ m1 :* omp_sq_u) / n

        // EqualCount Hosmer-Lemeshow chi2 with unbiased proportional tie-block allocation
        // (matching Rust, Python, and R bootstrap workloads identically).
        cnt = m0 :+ m1
        c_cnt = runningsum(cnt)
        c_exp = runningsum(cnt :* uniq_p)
        hl_stat = 0.0
        prev_pos = 0
        prev_b = 0.0
        prev_e = 0.0
        for (g = 1; g <= hl_groups; g++) {
            end_pos = g_ends[g]
            lo_b = 1
            hi_b = m
            while (lo_b < hi_b) {
                mid_b = lo_b + floor((hi_b - lo_b) / 2)
                if (c_cnt[mid_b] < end_pos) {
                    lo_b = mid_b + 1
                } else {
                    hi_b = mid_b
                }
            }
            if (lo_b == 1) {
                frac = (cnt[1] > 0 ? end_pos / cnt[1] : 0.0)
                cur_b = frac * m1[1]
                cur_e = end_pos * uniq_p[1]
            } else {
                rem = end_pos - c_cnt[lo_b - 1]
                frac = (cnt[lo_b] > 0 ? rem / cnt[lo_b] : 0.0)
                cur_b = c1[lo_b - 1] + frac * m1[lo_b]
                cur_e = c_exp[lo_b - 1] + rem * uniq_p[lo_b]
            }
            obs1 = cur_b - prev_b
            exp1 = cur_e - prev_e
            g_n = end_pos - prev_pos
            obs0 = g_n - obs1
            exp0 = g_n - exp1
            if (exp1 > 0.0 & exp0 > 0.0) {
                hl_stat = hl_stat + ((obs1 - exp1) ^ 2) / exp1 + ((obs0 - exp0) ^ 2) / exp0
            }
            prev_pos = end_pos
            prev_b = cur_b
            prev_e = cur_e
        }
        hls[r] = hl_stat
    }

    aucs = sort(aucs, 1)
    ginis = sort(ginis, 1)
    kss = sort(kss, 1)
    briers = sort(briers, 1)
    hls = sort(hls, 1)

    bres.auroc_mean = mean(aucs)
    bres.auroc_se = sqrt(quadvariance(aucs))
    bres.auroc_ci_lower = quantile_type7_sorted(aucs, 0.025)
    bres.auroc_ci_upper = quantile_type7_sorted(aucs, 0.975)
    bres.gini_ci_lower = quantile_type7_sorted(ginis, 0.025)
    bres.gini_ci_upper = quantile_type7_sorted(ginis, 0.975)
    bres.ks_ci_lower = quantile_type7_sorted(kss, 0.025)
    bres.ks_ci_upper = quantile_type7_sorted(kss, 0.975)
    bres.brier_ci_lower = quantile_type7_sorted(briers, 0.025)
    bres.brier_ci_upper = quantile_type7_sorted(briers, 0.975)
    bres.hl_chi2_ci_lower = quantile_type7_sorted(hls, 0.025)
    bres.hl_chi2_ci_upper = quantile_type7_sorted(hls, 0.975)
    return(bres)
}

struct PipelineResult scalar run_creditscore_pipeline(
    real scalar run_bootstrap
)
{
    struct PipelineResult scalar res
    string rowvector all_vars, feat_names
    real scalar k_vars, j, p, n, iv_sum, factor, offset, c_j, beta_j
    real rowvector cuts_j, ep_j, rp_j
    real matrix X, W_woe
    real colvector y, stg, xj, col_ep, col_rp, miss_j
    struct BinFeatureResult vector binnings

    k_vars = st_nvar()
    all_vars = st_varname(1..k_vars)
    feat_names = J(1, 0, "")
    for (j = 1; j <= k_vars; j++) {
        if (all_vars[j] != "default") {
            feat_names = (feat_names, all_vars[j])
        }
    }

    X = st_data(., feat_names)
    y = st_data(., "default")
    n = rows(X)
    p = cols(X)

    stg = J(8, 1, 0.0)

    // 1. Optimal monotonic WoE/IV binning
    timer_clear(10); timer_on(10)
    binnings = BinFeatureResult(p)
    iv_sum = 0.0
    for (j = 1; j <= p; j++) {
        binnings[j] = fit_woe_feature(feat_names[j], X[, j], y, 2, 6, 0.05, 64)
        iv_sum = iv_sum + binnings[j].total_iv
    }
    timer_off(10)
    stg[1] = timer_value(10)[1] * 1000.0

    // 2. WoE transform
    timer_clear(11); timer_on(11)
    W_woe = transform_woe_matrix(binnings, X)
    timer_off(11)
    stg[2] = timer_value(11)[1] * 1000.0

    // 3. L2 Newton logistic regression (lambda = 1.0)
    timer_clear(12); timer_on(12)
    res.logistic = fit_logistic_l2(W_woe, y, 1.0)
    timer_off(12)
    stg[3] = timer_value(12)[1] * 1000.0

    // 4. PDO scorecard construction & exact + rounded scoring (matches Rust/Python/R)
    timer_clear(13); timer_on(13)
    factor = 20.0 / ln(2.0)
    offset = 600.0 - factor * ln(50.0)
    res.scores_exact = J(n, 1, offset - factor * res.logistic.intercept)
    res.scores_rounded = J(n, 1, round(offset - factor * res.logistic.intercept))
    for (j = 1; j <= p; j++) {
        beta_j = res.logistic.coefficients[j]
        cuts_j = binnings[j].cutpoints
        ep_j = -factor * beta_j :* binnings[j].woes
        rp_j = round(ep_j)
        xj = X[, j]
        col_ep = J(n, 1, ep_j[1])
        col_rp = J(n, 1, rp_j[1])
        for (c_j = 1; c_j <= cols(cuts_j); c_j++) {
            col_ep = col_ep :+ (xj :> cuts_j[c_j]) :* (ep_j[c_j + 1] - ep_j[c_j])
            col_rp = col_rp :+ (xj :> cuts_j[c_j]) :* (rp_j[c_j + 1] - rp_j[c_j])
        }
        if (hasmissing(xj)) {
            miss_j = selectindex(xj :>= .)
            if (rows(miss_j) > 0) {
                col_ep[miss_j] = J(rows(miss_j), 1, -factor * beta_j * binnings[j].missing_woe)
                col_rp[miss_j] = J(rows(miss_j), 1, round(-factor * beta_j * binnings[j].missing_woe))
            }
        }
        res.scores_exact = res.scores_exact :+ col_ep
        res.scores_rounded = res.scores_rounded :+ col_rp
    }
    res.pds = invlogit((offset :- res.scores_exact) :/ factor)
    timer_off(13)
    stg[4] = timer_value(13)[1] * 1000.0

    // 5. Discrimination & calibration metrics (AUROC, Gini, DeLong SE, KS, HL, Brier)
    timer_clear(14); timer_on(14)
    res.val = compute_validation(res.pds, y, 10)
    timer_off(14)
    stg[5] = timer_value(14)[1] * 1000.0

    // 6. 50/50 Split PSI
    timer_clear(17); timer_on(17)
    compute_psi_split(res.scores_exact, res.val)
    timer_off(17)
    stg[6] = timer_value(17)[1] * 1000.0

    // 7. Basel Binomial & Vasicek backtest
    timer_clear(15); timer_on(15)
    res.backtest = compute_backtest(res.val.hl_counts, res.val.hl_obs_bads, res.val.hl_mean_probs)
    timer_off(15)
    stg[7] = timer_value(15)[1] * 1000.0

    // 8. Stratified 200-replicate bootstrap (including HL chi2)
    timer_clear(16); timer_on(16)
    if (run_bootstrap) {
        res.boot = run_stratified_bootstrap(res.pds, y, 200, 10)
    }
    timer_off(16)
    stg[8] = timer_value(16)[1] * 1000.0

    timer_clear(10); timer_clear(11); timer_clear(12); timer_clear(13)
    timer_clear(14); timer_clear(15); timer_clear(16); timer_clear(17)

    res.n_obs = n
    res.n_features = p
    res.n_bads = sum(y :== 1)
    res.observed_dr = res.n_bads / n
    res.total_iv_sum = iv_sum
    res.stage_ms = stg
    res.woe_x = W_woe
    return(res)
}

void store_parity_globals_and_vars(struct PipelineResult scalar res)
{
    real scalar j, p
    string rowvector woe_names

    p = res.n_features
    woe_names = J(1, p, "")
    for (j = 1; j <= p; j++) {
        woe_names[j] = sprintf("_woe_%g", j)
        (void) st_addvar("double", woe_names[j])
    }
    st_store(., woe_names, res.woe_x)

    (void) st_addvar("double", "_pd_l2")
    st_store(., "_pd_l2", res.pds)

    st_global("STATA_PAR_N_OBS", json_int(res.n_obs))
    st_global("STATA_PAR_N_FEAT", json_int(res.n_features))
    st_global("STATA_PAR_TOTAL_IV", json_num(res.total_iv_sum))
    st_global("STATA_PAR_INTERCEPT", json_num(res.logistic.intercept))
    st_global("STATA_PAR_COEFS", json_vec(res.logistic.coefficients'))
    st_global("STATA_PAR_LL", json_num(res.logistic.log_likelihood))
    st_global("STATA_PAR_R2", json_num(res.logistic.mcfadden_r2))
    st_global("STATA_PAR_AUROC", json_num(res.val.auroc))
    st_global("STATA_PAR_GINI", json_num(res.val.gini))
    st_global("STATA_PAR_DELONG_SE", json_num(res.val.delong_se_auroc))
    st_global("STATA_PAR_KS", json_num(res.val.ks))
    st_global("STATA_PAR_HL_CHI2", json_num(res.val.hl_chi2))
    st_global("STATA_PAR_HL_P", json_num(res.val.hl_p_value))
    st_global("STATA_PAR_BRIER", json_num(res.val.brier_score))
    st_global("STATA_PAR_PSI", json_num(res.val.psi))
    st_global("STATA_PAR_BOOT_LO", json_num(res.boot.auroc_ci_lower))
    st_global("STATA_PAR_BOOT_HI", json_num(res.boot.auroc_ci_upper))
    st_global("STATA_PAR_REF_BINOM_P", json_num(res.backtest.ref_binom_p_upper))
    st_global("STATA_PAR_REF_VAS_P", json_num(res.backtest.ref_vas_p_exact_upper))
}

void store_scale_globals(struct PipelineResult scalar res)
{
    st_global("STATA_SCL_N_OBS", json_int(res.n_obs))
    st_global("STATA_SCL_N_FEAT", json_int(res.n_features))
    st_global("STATA_SCL_TOTAL_IV", json_num(res.total_iv_sum))
    st_global("STATA_SCL_INTERCEPT", json_num(res.logistic.intercept))
    st_global("STATA_SCL_COEFS", json_vec(res.logistic.coefficients'))
    st_global("STATA_SCL_LL", json_num(res.logistic.log_likelihood))
    st_global("STATA_SCL_R2", json_num(res.logistic.mcfadden_r2))
    st_global("STATA_SCL_AUROC", json_num(res.val.auroc))
    st_global("STATA_SCL_GINI", json_num(res.val.gini))
    st_global("STATA_SCL_DELONG_SE", json_num(res.val.delong_se_auroc))
    st_global("STATA_SCL_KS", json_num(res.val.ks))
    st_global("STATA_SCL_HL_CHI2", json_num(res.val.hl_chi2))
    st_global("STATA_SCL_HL_P", json_num(res.val.hl_p_value))
    st_global("STATA_SCL_BRIER", json_num(res.val.brier_score))
    st_global("STATA_SCL_PSI", json_num(res.val.psi))
    st_global("STATA_SCL_BOOT_LO", json_num(res.boot.auroc_ci_lower))
    st_global("STATA_SCL_BOOT_HI", json_num(res.boot.auroc_ci_upper))
}

real scalar record_scale_step(
    real scalar r_idx,
    real scalar e2e_ms,
    real scalar elapsed_total_ms,
    struct PipelineResult scalar sr,
    real rowvector scale_runs_ms,
    real rowvector scale_comp_ms,
    real matrix stage_mat,
    real scalar total_scale_ms
)
{
    string scalar note
    scale_runs_ms = (scale_runs_ms, e2e_ms)
    scale_comp_ms = (scale_comp_ms, sum(sr.stage_ms))
    stage_mat = (stage_mat, sr.stage_ms)
    total_scale_ms = total_scale_ms + e2e_ms
    if (r_idx < 3 & (elapsed_total_ms + e2e_ms * 1.15) > 42000.0) {
        note = sprintf("Capped at %g iterations (%ss elapsed) to stay safely under 60s batch timeout", r_idx, strtrim(strofreal(elapsed_total_ms / 1000.0, "%9.1f")))
        st_global("STATA_SCALE_NOTE", note)
        return(1)
    }
    return(0)
}
end

* ---------------------------------------------------------------------------
* 0. Resolve paths (works from repo root or benchmarks/ directory)
* ---------------------------------------------------------------------------
local data_dir "benchmarks/data"
local out_json "benchmarks/stata_results.json"
capture confirm file "`data_dir'/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local data_dir "data"
        local out_json "stata_results.json"
    }
}

* ---------------------------------------------------------------------------
* 1. Parity suite on benchmarks/data/parity.csv
* ---------------------------------------------------------------------------
timer on 1
import delimited using "`data_dir'/parity.csv", clear varnames(1) asdouble case(preserve)
mata: _par_res = run_creditscore_pipeline(1)
mata: store_parity_globals_and_vars(_par_res)

* Independent cross-check via built-in Stata `roctab`, `ksmirnov`, `logit`, `lfit`
quietly roctab default _pd_l2
mata: st_global("STATA_ROCTAB_AUC", json_num(st_numscalar("r(area)")))
mata: st_global("STATA_ROCTAB_SE", json_num(st_numscalar("r(se)")))

quietly ksmirnov _pd_l2, by(default)
mata: st_global("STATA_KSMIRNOV_D", json_num(st_numscalar("r(D)")))

quietly logit default _woe_*, tolerance(1e-13) ltolerance(1e-13) nrtolerance(1e-13)
mata: st_global("STATA_LOGIT_MLE_LL", json_num(st_numscalar("e(ll)")))
mata: st_global("STATA_LOGIT_MLE_R2", json_num(st_numscalar("e(r2_p)")))

quietly lfit, group(10)
mata: st_global("STATA_LFIT_MLE_CHI2", json_num(st_numscalar("r(chi2)")))
mata: st_global("STATA_LFIT_MLE_P", json_num(st_numscalar("r(p)")))

timer off 1
quietly timer list 1
mata: st_global("STATA_PARITY_MS", json_num(st_numscalar("r(t1)") * 1000.0))
mata: st_global("STATA_PARITY_COMP_MS", json_num(sum(_par_res.stage_ms)))

* ---------------------------------------------------------------------------
* 2. Scale benchmark on benchmarks/data/scale.csv (load ONCE, up to 3 warm compute runs)
* ---------------------------------------------------------------------------
timer clear 3
timer on 3
import delimited using "`data_dir'/scale.csv", clear varnames(1) asdouble case(preserve)
timer off 3
quietly timer list 3
mata: scale_io_ms = st_numscalar("r(t3)") * 1000.0
mata: st_global("STATA_SCALE_IO_MS", json_num(scale_io_ms))

mata:
scale_runs_ms = J(1, 0, .)
scale_comp_ms = J(1, 0, .)
stage_mat = J(8, 0, .)
total_scale_ms = 0.0
st_global("STATA_SCALE_NOTE", "")
end

forvalues r = 1/3 {
    timer clear 2
    timer on 2
    mata: _scl_res = run_creditscore_pipeline(1)
    timer off 2
    quietly timer list 2
    scalar _run_ms = r(t2) * 1000.0
    timer off 99
    quietly timer list 99
    scalar _elap_ms = r(t99) * 1000.0
    timer on 99
    mata: st_numscalar("_stop_scale", record_scale_step(`r', st_numscalar("_run_ms"), st_numscalar("_elap_ms"), _scl_res, scale_runs_ms, scale_comp_ms, stage_mat, total_scale_ms))
    if scalar(_stop_scale) == 1 {
        continue, break
    }
}

mata:
store_scale_globals(_scl_res)
st_global("STATA_SCALE_MS_MEDIAN", json_num(median_row(scale_runs_ms)))
st_global("STATA_SCALE_COMP_MEDIAN", json_num(median_row(scale_comp_ms)))
st_global("STATA_SCALE_COLD_E2E_MS", json_num(scale_io_ms + scale_runs_ms[1]))
st_global("STATA_SCALE_RUNS_JSON", json_vec(scale_runs_ms))
st_global("STATA_STG_BIN", json_num(median_row(stage_mat[1, .])))
st_global("STATA_STG_TR", json_num(median_row(stage_mat[2, .])))
st_global("STATA_STG_LR", json_num(median_row(stage_mat[3, .])))
st_global("STATA_STG_SC", json_num(median_row(stage_mat[4, .])))
st_global("STATA_STG_VAL", json_num(median_row(stage_mat[5, .])))
st_global("STATA_STG_PSI", json_num(median_row(stage_mat[6, .])))
st_global("STATA_STG_BT", json_num(median_row(stage_mat[7, .])))
st_global("STATA_STG_BOOT", json_num(median_row(stage_mat[8, .])))
end

* ---------------------------------------------------------------------------
* 3. Write clean valid JSON via Stata `file open` / `file write`
* ---------------------------------------------------------------------------
local stata_ver "`c(stata_version)'"
local scale_note `"$STATA_SCALE_NOTE"'

file open fh using "`out_json'", write replace
file write fh "{" _n
file write fh `"  "engine": "StataNow 19.5 SE","' _n
file write fh `"  "stata_version": "`stata_ver'","' _n
file write fh `"  "parity_metrics": {"' _n
file write fh `"    "total_iv_sum": $STATA_PAR_TOTAL_IV,"' _n
file write fh `"    "intercept": $STATA_PAR_INTERCEPT,"' _n
file write fh `"    "coefficients": $STATA_PAR_COEFS,"' _n
file write fh `"    "log_likelihood": $STATA_PAR_LL,"' _n
file write fh `"    "mcfadden_r2": $STATA_PAR_R2,"' _n
file write fh `"    "auroc": $STATA_PAR_AUROC,"' _n
file write fh `"    "gini": $STATA_PAR_GINI,"' _n
file write fh `"    "delong_se_auroc": $STATA_PAR_DELONG_SE,"' _n
file write fh `"    "ks": $STATA_PAR_KS,"' _n
file write fh `"    "hosmer_lemeshow_chi2": $STATA_PAR_HL_CHI2,"' _n
file write fh `"    "hosmer_lemeshow_p_value": $STATA_PAR_HL_P,"' _n
file write fh `"    "brier_score": $STATA_PAR_BRIER,"' _n
file write fh `"    "psi": $STATA_PAR_PSI,"' _n
file write fh `"    "bootstrap_auroc_ci_lower": $STATA_PAR_BOOT_LO,"' _n
file write fh `"    "bootstrap_auroc_ci_upper": $STATA_PAR_BOOT_HI"' _n
file write fh "  }," _n
file write fh `"  "parity_ms": $STATA_PARITY_MS,"' _n
file write fh `"  "parity_compute_ms": $STATA_PARITY_COMP_MS,"' _n
file write fh `"  "parity_n": $STATA_PAR_N_OBS,"' _n
file write fh `"  "parity_p": $STATA_PAR_N_FEAT,"' _n
file write fh `"  "scale_ms_median": $STATA_SCALE_MS_MEDIAN,"' _n
file write fh `"  "scale_io_load_ms": $STATA_SCALE_IO_MS,"' _n
file write fh `"  "scale_cold_end_to_end_ms": $STATA_SCALE_COLD_E2E_MS,"' _n
file write fh `"  "scale_runs_ms": $STATA_SCALE_RUNS_JSON,"' _n
file write fh `"  "scale_n": $STATA_SCL_N_OBS,"' _n
file write fh `"  "scale_p": $STATA_SCL_N_FEAT,"' _n
file write fh `"  "scale_compute_ms_median": $STATA_SCALE_COMP_MEDIAN,"' _n
if `"`scale_note'"' != "" {
    file write fh `"  "scale_note": "`scale_note'","' _n
}
file write fh `"  "scale_stage_median_ms": {"' _n
file write fh `"    "binning_ms": $STATA_STG_BIN,"' _n
file write fh `"    "transform_ms": $STATA_STG_TR,"' _n
file write fh `"    "logistic_ms": $STATA_STG_LR,"' _n
file write fh `"    "scoring_ms": $STATA_STG_SC,"' _n
file write fh `"    "validation_ms": $STATA_STG_VAL,"' _n
file write fh `"    "psi_ms": $STATA_STG_PSI,"' _n
file write fh `"    "backtest_ms": $STATA_STG_BT,"' _n
file write fh `"    "bootstrap_ms": $STATA_STG_BOOT"' _n
file write fh "  }," _n
file write fh `"  "scale_key_estimates": {"' _n
file write fh `"    "total_iv_sum": $STATA_SCL_TOTAL_IV,"' _n
file write fh `"    "intercept": $STATA_SCL_INTERCEPT,"' _n
file write fh `"    "coefficients": $STATA_SCL_COEFS,"' _n
file write fh `"    "log_likelihood": $STATA_SCL_LL,"' _n
file write fh `"    "mcfadden_r2": $STATA_SCL_R2,"' _n
file write fh `"    "auroc": $STATA_SCL_AUROC,"' _n
file write fh `"    "gini": $STATA_SCL_GINI,"' _n
file write fh `"    "delong_se_auroc": $STATA_SCL_DELONG_SE,"' _n
file write fh `"    "ks": $STATA_SCL_KS,"' _n
file write fh `"    "hosmer_lemeshow_chi2": $STATA_SCL_HL_CHI2,"' _n
file write fh `"    "hosmer_lemeshow_p_value": $STATA_SCL_HL_P,"' _n
file write fh `"    "brier_score": $STATA_SCL_BRIER,"' _n
file write fh `"    "psi": $STATA_SCL_PSI,"' _n
file write fh `"    "bootstrap_auroc_ci_lower": $STATA_SCL_BOOT_LO,"' _n
file write fh `"    "bootstrap_auroc_ci_upper": $STATA_SCL_BOOT_HI"' _n
file write fh "  }," _n
file write fh `"  "stata_builtin_checks": {"' _n
file write fh `"    "roctab_l2_auroc": $STATA_ROCTAB_AUC,"' _n
file write fh `"    "roctab_l2_delong_se": $STATA_ROCTAB_SE,"' _n
file write fh `"    "ksmirnov_l2_d": $STATA_KSMIRNOV_D,"' _n
file write fh `"    "logit_mle_woe_ll": $STATA_LOGIT_MLE_LL,"' _n
file write fh `"    "logit_mle_woe_r2": $STATA_LOGIT_MLE_R2,"' _n
file write fh `"    "lfit_mle_woe_chi2": $STATA_LFIT_MLE_CHI2,"' _n
file write fh `"    "lfit_mle_woe_p_value": $STATA_LFIT_MLE_P,"' _n
file write fh `"    "ref_backtest_binomial_p_upper": $STATA_PAR_REF_BINOM_P,"' _n
file write fh `"    "ref_backtest_vasicek_p_exact_upper": $STATA_PAR_REF_VAS_P"' _n
file write fh "  }" _n
file write fh "}" _n
file close fh

display as text "StataNow 19.5 SE creditscore-rs benchmark complete: parity_ms=$STATA_PARITY_MS, scale_ms_median=$STATA_SCALE_MS_MEDIAN, parity_auroc=$STATA_PAR_AUROC, scale_auroc=$STATA_SCL_AUROC"

exit, clear
