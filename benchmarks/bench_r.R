#!/usr/bin/env Rscript
# Independent R 4.6.2 benchmark & numerical parity oracle for creditscore-rs.
#
# Uses ONLY base R + stats + utils + data.table (zero install.packages() calls,
# zero jsonlite). Implements the exact mathematical specification in
# docs/MATH_SPEC.md and mirrors benchmarks/bench_python.py:
#   - Exact DP optimal monotonic WoE/IV binning (tie-aware quantile pre-binning)
#   - L2-regularized Newton-IRLS logistic regression (lambda = 1.0, unpenalized
#     intercept, BLAS dsyrk Hessian + Cholesky solve, grad_inf <= 1e-13)
#   - Unpenalized MLE cross-check via stats::glm.fit(family = binomial())
#   - PDO scorecard scaling (target_score = 600, target_odds = 50, pdo = 20)
#   - Exact tie-block O(N log N) AUROC, Gini, DeLong SE, KS (+ dual-series p)
#   - Hosmer-Lemeshow chi2 (EqualCount, G = 10, in-sample df = 8), Brier,
#     Spiegelhalter z-test, and PSI (50/50 split, 10 bins, eps = 1e-4)
#   - Basel binomial exact backtest & Vasicek correlated exact integral
#   - Stratified bootstrap (200 replicates) over unique sorted PD blocks
#
# Outputs valid JSON to benchmarks/r_results.json with exact parity_metrics keys
# matching benchmarks/python_results.json (parity.estimates).

options(scipen = 999, warn = 1)

now_ms <- function() {
  unname(proc.time()[["elapsed"]]) * 1000.0
}

resolve_repo_root <- function() {
  if (file.exists(file.path("benchmarks", "data", "parity.csv"))) {
    return(".")
  }
  if (file.exists(file.path("data", "parity.csv"))) {
    return("..")
  }
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)
    cand <- dirname(dirname(script_path))
    if (file.exists(file.path(cand, "benchmarks", "data", "parity.csv"))) {
      return(cand)
    }
  }
  "."
}

load_csv_data <- function(path, target = "default") {
  if (requireNamespace("data.table", quietly = TRUE)) {
    df <- data.table::fread(path, data.table = FALSE, showProgress = FALSE)
  } else {
    df <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  }
  cols <- names(df)
  if (!(target %in% cols)) {
    stop(sprintf("Target column `%s` not found in %s", target, path))
  }
  feature_names <- cols[cols != target]
  x <- as.matrix(df[, feature_names, drop = FALSE])
  storage.mode(x) <- "double"
  y <- as.numeric(df[[target]])
  if (any(is.na(y) | (y != 0.0 & y != 1.0))) {
    stop(sprintf("Target column `%s` must be binary 0/1", target))
  }
  list(feature_names = feature_names, x = x, y = y)
}

# ---------------------------------------------------------------------------
# 1. Exact DP Optimal Monotonic WoE / IV Binning
# ---------------------------------------------------------------------------

build_prebins <- function(col, y, max_prebins = 64L) {
  nan_mask <- is.na(col)
  miss_g <- sum(y[nan_mask] == 0.0)
  miss_b <- sum(y[nan_mask] == 1.0)

  xf <- col[!nan_mask]
  yf <- y[!nan_mask]
  n_fin <- length(xf)
  if (n_fin == 0L) {
    stop("All observations are NA/NaN")
  }

  ord <- order(xf, method = "radix")
  xs <- xf[ord]
  ys <- yf[ord]

  is_new <- c(TRUE, xs[-1L] != xs[-n_fin])
  starts <- which(is_new)
  ends <- c(starts[-1L] - 1L, n_fin)
  uniq_vals <- xs[starts]
  counts_u <- as.numeric(ends - starts + 1L)
  cs_y <- c(0.0, cumsum(ys))
  bads_u <- cs_y[ends + 1L] - cs_y[starts]
  goods_u <- counts_u - bads_u

  mean_x <- sum(counts_u * uniq_vals) / n_fin
  mean_y <- sum(bads_u) / n_fin
  cov_xy <- sum((uniq_vals - mean_x) * (bads_u - counts_u * mean_y))

  n_uniq <- length(uniq_vals)
  if (is.null(max_prebins) || n_uniq <= max_prebins) {
    return(list(
      u_min = uniq_vals,
      u_max = uniq_vals,
      goods = goods_u,
      bads = bads_u,
      miss_g = miss_g,
      miss_b = miss_b,
      cov_xy = cov_xy
    ))
  }

  m_max <- as.integer(max_prebins)
  cum_n <- cumsum(counts_u)
  cs_g <- c(0.0, cumsum(goods_u))
  cs_b <- c(0.0, cumsum(bads_u))

  u_min_out <- numeric(m_max)
  u_max_out <- numeric(m_max)
  g_out <- numeric(m_max)
  b_out <- numeric(m_max)

  n_grp <- 0L
  start_u <- 1L
  m_idx <- 1L
  n_fin_num <- as.numeric(n_fin)

  while (start_u <= n_uniq && m_idx < m_max) {
    thr <- floor((as.numeric(m_idx) * n_fin_num + m_max - 1.0) / m_max)
    # cum_n is strictly increasing integers; thr - 0.5 finds first index >= thr
    pos <- findInterval(thr - 0.5, cum_n) + 1L
    if (pos >= n_uniq) {
      break
    }
    if (pos < start_u) {
      pos <- start_u
    }
    n_grp <- n_grp + 1L
    u_min_out[n_grp] <- uniq_vals[start_u]
    u_max_out[n_grp] <- uniq_vals[pos]
    g_out[n_grp] <- cs_g[pos + 1L] - cs_g[start_u]
    b_out[n_grp] <- cs_b[pos + 1L] - cs_b[start_u]
    cur_cum <- cum_n[pos]
    start_u <- pos + 1L
    while (m_idx < m_max) {
      next_thr <- floor((as.numeric(m_idx) * n_fin_num + m_max - 1.0) / m_max)
      if (cur_cum >= next_thr) {
        m_idx <- m_idx + 1L
      } else {
        break
      }
    }
  }

  if (start_u <= n_uniq) {
    n_grp <- n_grp + 1L
    u_min_out[n_grp] <- uniq_vals[start_u]
    u_max_out[n_grp] <- uniq_vals[n_uniq]
    g_out[n_grp] <- cs_g[n_uniq + 1L] - cs_g[start_u]
    b_out[n_grp] <- cs_b[n_uniq + 1L] - cs_b[start_u]
  }

  idx_keep <- seq_len(n_grp)
  list(
    u_min = u_min_out[idx_keep],
    u_max = u_max_out[idx_keep],
    goods = g_out[idx_keep],
    bads = b_out[idx_keep],
    miss_g = miss_g,
    miss_b = miss_b,
    cov_xy = cov_xy
  )
}

solve_monotone_dp <- function(feas, woe_mat, iv_mat, k_max, ascending, miss_iv) {
  mp1 <- nrow(feas)
  m <- mp1 - 1L
  k_lim <- min(as.integer(k_max), m)
  solutions <- vector("list", max(k_lim, 1L))
  if (k_lim == 0L) {
    return(solutions)
  }

  prev_v <- matrix(-Inf, nrow = mp1, ncol = mp1)
  back <- array(-1L, dim = c(k_lim, mp1, mp1))

  # k = 1: only start boundary i = 1 (0-indexed 0) is valid
  j_all <- seq.int(2L, mp1)
  valid_j <- feas[1L, j_all]
  prev_v[1L, j_all] <- ifelse(valid_j, iv_mat[1L, j_all], -Inf)
  back[1L, 1L, j_all] <- ifelse(valid_j, 1L, -1L)
  if (is.finite(prev_v[1L, mp1])) {
    solutions[[1L]] <- list(bounds = c(1L, mp1), iv = prev_v[1L, mp1] + miss_iv)
  }

  if (k_lim >= 2L) {
    for (k in seq.int(2L, k_lim)) {
      curr_v <- matrix(-Inf, nrow = mp1, ncol = mp1)
      h_start <- if (k == 2L) 1L else (k - 1L)

      if (k <= m) {
        for (i in seq.int(k, m)) {
          h_seq <- seq.int(h_start, i - 1L)
          ok_h <- is.finite(prev_v[h_seq, i])
          if (!any(ok_h)) {
            next
          }
          hs <- h_seq[ok_h]
          ws <- woe_mat[hs, i]
          vs <- prev_v[hs, i]

          # Deterministic tie-break matching Python/Rust: woe, -val, h
          if (ascending) {
            ord <- order(ws, -vs, hs)
          } else {
            ord <- order(-ws, -vs, hs)
          }
          ws_s <- ws[ord]
          vs_s <- vs[ord]
          hs_s <- hs[ord]

          pref_val <- cummax(vs_s)
          n_s <- length(vs_s)
          if (n_s == 1L) {
            pref_h <- hs_s
          } else {
            is_new_max <- c(TRUE, vs_s[-1L] > pref_val[-n_s])
            imp_idx <- ifelse(is_new_max, seq_len(n_s), 0L)
            pref_h <- hs_s[cummax(imp_idx)]
          }

          j_seq <- seq.int(i + 1L, mp1)
          js <- j_seq[feas[i, j_seq]]
          if (length(js) == 0L) {
            next
          }
          w_curr <- woe_mat[i, js]
          if (ascending) {
            counts <- findInterval(w_curr, ws_s, left.open = TRUE)
          } else {
            counts <- findInterval(-w_curr, -ws_s, left.open = TRUE)
          }
          valid <- counts > 0L
          if (!any(valid)) {
            next
          }
          js_v <- js[valid]
          idx_v <- counts[valid]
          curr_v[i, js_v] <- iv_mat[i, js_v] + pref_val[idx_v]
          back[k, i, js_v] <- pref_h[idx_v]
        }

        i_range <- seq.int(k, m)
        col_m <- curr_v[i_range, mp1]
        best_offset <- which.max(col_m)
        if (length(best_offset) > 0L && is.finite(col_m[best_offset])) {
          best_i <- i_range[best_offset]
          bounds <- integer(k + 1L)
          bounds[k + 1L] <- mp1
          bounds[k] <- best_i
          cur_j <- mp1
          cur_i <- best_i
          for (step in seq.int(k, 2L, by = -1L)) {
            h <- back[step, cur_i, cur_j]
            bounds[step - 1L] <- h
            cur_j <- cur_i
            cur_i <- h
          }
          solutions[[k]] <- list(bounds = bounds, iv = col_m[best_offset] + miss_iv)
        }
      }
      prev_v <- curr_v
    }
  }

  solutions
}

fit_woe_feature <- function(
  name,
  col,
  y,
  total_goods,
  total_bads,
  min_bins = 2L,
  max_bins = 6L,
  min_bin_size = 0.05,
  max_prebins = 64L
) {
  pb <- build_prebins(col, y, max_prebins = max_prebins)
  m <- length(pb$goods)
  mp1 <- m + 1L
  n_fin <- sum(pb$goods + pb$bads)
  min_n <- max(1.0, ceiling(min_bin_size * n_fin))

  pref_g <- c(0.0, cumsum(pb$goods))
  pref_b <- c(0.0, cumsum(pb$bads))
  pref_n <- pref_g + pref_b

  g_mat <- -outer(pref_g, pref_g, "-")
  b_mat <- -outer(pref_b, pref_b, "-")
  n_mat <- -outer(pref_n, pref_n, "-")

  upper <- upper.tri(matrix(FALSE, nrow = mp1, ncol = mp1), diag = FALSE)
  feas <- upper & (n_mat >= min_n) & (g_mat >= 1.0) & (b_mat >= 1.0)

  woe_mat <- matrix(0.0, nrow = mp1, ncol = mp1)
  iv_mat <- matrix(0.0, nrow = mp1, ncol = mp1)
  p0_f <- g_mat[feas] / total_goods
  p1_f <- b_mat[feas] / total_bads
  lr_f <- log(p0_f / p1_f)
  woe_mat[feas] <- lr_f
  iv_mat[feas] <- pmax((p0_f - p1_f) * lr_f, 0.0)

  miss_iv <- 0.0
  miss_woe <- 0.0
  if (pb$miss_g > 0.0 && pb$miss_b > 0.0) {
    mp0 <- pb$miss_g / total_goods
    mp1_s <- pb$miss_b / total_bads
    miss_woe <- log(mp0 / mp1_s)
    miss_iv <- max((mp0 - mp1_s) * miss_woe, 0.0)
  }

  k_hi <- min(as.integer(max_bins), m)
  sol_inc <- solve_monotone_dp(feas, woe_mat, iv_mat, k_hi, ascending = TRUE, miss_iv = miss_iv)
  sol_dec <- solve_monotone_dp(feas, woe_mat, iv_mat, k_hi, ascending = FALSE, miss_iv = miss_iv)

  pick_best <- function(sols) {
    best <- NULL
    if (min_bins <= k_hi) {
      for (k in seq.int(min_bins, k_hi)) {
        cand <- sols[[k]]
        if (is.null(cand)) {
          next
        }
        if (is.null(best) || cand$iv > best$iv + 1e-15) {
          best <- cand
        }
      }
    }
    best
  }

  best_inc <- pick_best(sol_inc)
  best_dec <- pick_best(sol_dec)
  if (is.null(best_inc) && is.null(best_dec)) {
    stop(sprintf("No feasible monotonic partition for feature `%s`", name))
  }
  if (!is.null(best_inc) && !is.null(best_dec)) {
    if (abs(best_dec$iv - best_inc$iv) <= 1e-15) {
      if (pb$cov_xy >= 0.0) {
        trend <- "Decreasing"
        best_part <- best_dec
      } else {
        trend <- "Increasing"
        best_part <- best_inc
      }
    } else if (best_dec$iv > best_inc$iv) {
      trend <- "Decreasing"
      best_part <- best_dec
    } else {
      trend <- "Increasing"
      best_part <- best_inc
    }
  } else if (!is.null(best_inc)) {
    trend <- "Increasing"
    best_part <- best_inc
  } else {
    trend <- "Decreasing"
    best_part <- best_dec
  }

  bounds <- best_part$bounds
  k_bins <- length(bounds) - 1L
  cutpoints <- numeric(max(k_bins - 1L, 0L))
  if (k_bins >= 2L) {
    for (idx in seq_len(k_bins - 1L)) {
      split <- bounds[idx + 1L] - 1L
      left_max <- pb$u_max[split]
      right_min <- pb$u_min[split + 1L]
      mid <- left_max + 0.5 * (right_min - left_max)
      cutpoints[idx] <- if (left_max < mid && mid < right_min) mid else left_max
    }
  }

  woes <- numeric(k_bins)
  iv_terms <- numeric(k_bins)
  for (idx in seq_len(k_bins)) {
    bi <- bounds[idx]
    bj <- bounds[idx + 1L]
    g <- pref_g[bj] - pref_g[bi]
    b <- pref_b[bj] - pref_b[bi]
    bp0 <- g / total_goods
    bp1 <- b / total_bads
    lr <- log(bp0 / bp1)
    woes[idx] <- lr
    iv_terms[idx] <- max((bp0 - bp1) * lr, 0.0)
  }

  total_iv <- sum(iv_terms)
  if (pb$miss_g > 0.0 && pb$miss_b > 0.0) {
    total_iv <- total_iv + miss_iv
  }

  list(
    feature = name,
    resolved_trend = trend,
    n_bins = k_bins,
    n_prebins = m,
    total_iv = total_iv,
    cutpoints = cutpoints,
    woes = woes,
    iv_terms = iv_terms,
    missing_woe = miss_woe
  )
}

transform_woe <- function(binnings, x) {
  n <- nrow(x)
  p <- ncol(x)
  woe_x <- matrix(0.0, nrow = n, ncol = p)
  for (j in seq_len(p)) {
    bres <- binnings[[j]]
    col <- x[, j]
    na_mask <- is.na(col)
    if (any(na_mask)) {
      out_col <- rep(bres$missing_woe, n)
      fin_idx <- which(!na_mask)
      if (length(fin_idx) > 0L) {
        idxs <- findInterval(col[fin_idx], bres$cutpoints, left.open = TRUE) + 1L
        out_col[fin_idx] <- bres$woes[idxs]
      }
      woe_x[, j] <- out_col
    } else {
      idxs <- findInterval(col, bres$cutpoints, left.open = TRUE) + 1L
      woe_x[, j] <- bres$woes[idxs]
    }
  }
  woe_x
}

# ---------------------------------------------------------------------------
# 2. L2-Regularized Newton-IRLS Logistic Regression + stats::glm.fit MLE
# ---------------------------------------------------------------------------

fit_logistic_l2 <- function(x, y, l2_lambda = 1.0, grad_tol = 1e-13, max_iter = 100L) {
  n <- nrow(x)
  p <- ncol(x)
  d <- p + 1L
  Xt <- cbind(1.0, x)

  n_bads <- sum(y)
  n_goods <- as.numeric(n) - n_bads
  p_bar <- n_bads / as.numeric(n)

  theta <- numeric(d)
  theta[1L] <- log(n_bads / n_goods)

  pen_idx <- if (p >= 1L) seq.int(2L, d) else integer(0L)
  R_chol <- NULL
  i_obs <- NULL
  ll <- NA_real_
  grad_inf <- Inf
  n_iter <- 0L
  converged_in_loop <- FALSE

  for (iter in seq_len(max_iter)) {
    n_iter <- iter
    eta <- as.vector(Xt %*% theta)
    abs_eta <- abs(eta)
    exp_neg <- exp(-abs_eta)
    denom <- 1.0 + exp_neg
    prob <- ifelse(eta >= 0.0, 1.0 / denom, exp_neg / denom)
    sqrt_w <- exp(-0.5 * abs_eta) / denom

    nll <- sum(pmax(eta, 0.0) + log1p(exp_neg) - y * eta)
    ll <- -nll
    obj <- nll + 0.5 * l2_lambda * sum(theta[pen_idx]^2)
    diff <- prob - y
    grad <- as.vector(crossprod(Xt, diff))
    if (l2_lambda > 0.0 && length(pen_idx) > 0L) {
      grad[pen_idx] <- grad[pen_idx] + l2_lambda * theta[pen_idx]
    }
    grad_inf <- max(abs(grad))

    # Symmetric positive-definite Hessian via BLAS dsyrk
    i_obs <- crossprod(Xt * sqrt_w)
    hess <- i_obs
    if (l2_lambda > 0.0 && length(pen_idx) > 0L) {
      for (k in pen_idx) {
        hess[k, k] <- hess[k, k] + l2_lambda
      }
    }
    R_chol <- chol(hess)

    if (grad_inf <= grad_tol) {
      converged_in_loop <- TRUE
      break
    }

    step <- backsolve(R_chol, backsolve(R_chol, -grad, transpose = TRUE))
    gd <- sum(grad * step)
    alpha <- 1.0
    j_tol <- 64.0 * .Machine$double.eps * max(1.0, abs(obj))
    accepted <- FALSE
    while (alpha > 1e-12) {
      cand <- theta + alpha * step
      eta_c <- as.vector(Xt %*% cand)
      abs_ec <- abs(eta_c)
      ec <- exp(-abs_ec)
      obj_c <- sum(pmax(eta_c, 0.0) + log1p(ec) - y * eta_c) +
        0.5 * l2_lambda * sum(cand[pen_idx]^2)
      if (is.finite(obj_c) && obj_c <= obj + 1e-4 * alpha * gd) {
        theta <- cand
        accepted <- TRUE
        break
      }
      if (alpha == 1.0 && is.finite(obj_c) && obj_c <= obj + j_tol) {
        prob_c <- ifelse(eta_c >= 0.0, 1.0 / (1.0 + ec), ec / (1.0 + ec))
        grad_c <- as.vector(crossprod(Xt, prob_c - y))
        if (l2_lambda > 0.0 && length(pen_idx) > 0L) {
          grad_c[pen_idx] <- grad_c[pen_idx] + l2_lambda * cand[pen_idx]
        }
        if (max(abs(grad_c)) < grad_inf) {
          theta <- cand
          accepted <- TRUE
          break
        }
      }
      alpha <- alpha * 0.5
    }
    if (!accepted) {
      break
    }
  }

  # Re-evaluate only if the loop exited after a theta update without a fresh Hessian/LL.
  if (!converged_in_loop) {
    eta <- as.vector(Xt %*% theta)
    abs_eta <- abs(eta)
    exp_neg <- exp(-abs_eta)
    denom <- 1.0 + exp_neg
    sqrt_w <- exp(-0.5 * abs_eta) / denom
    ll <- -sum(pmax(eta, 0.0) + log1p(exp_neg) - y * eta)
    i_obs <- crossprod(Xt * sqrt_w)
    hess <- i_obs
    if (l2_lambda > 0.0 && length(pen_idx) > 0L) {
      for (k in pen_idx) {
        hess[k, k] <- hess[k, k] + l2_lambda
      }
    }
    R_chol <- chol(hess)
  }

  ll_null <- n_bads * log(p_bar) + n_goods * log(1.0 - p_bar)
  deviance <- -2.0 * ll
  null_deviance <- -2.0 * ll_null
  lr_stat <- null_deviance - deviance
  lr_p <- pchisq(lr_stat, df = p, lower.tail = FALSE)

  cov <- chol2inv(R_chol)
  eff_df <- sum(diag(cov %*% i_obs))
  aic <- deviance + 2.0 * eff_df
  bic <- deviance + eff_df * log(as.numeric(n))
  mcfadden_r2 <- 1.0 - ll / ll_null
  se <- sqrt(pmax(diag(cov), 0.0))
  z_stats <- theta / se
  p_vals <- 2.0 * pnorm(abs(z_stats), lower.tail = FALSE)

  list(
    intercept = theta[1L],
    coefficients = unname(theta[pen_idx]),
    std_errors = unname(se),
    z_stats = unname(z_stats),
    p_values = unname(p_vals),
    log_likelihood = ll,
    null_log_likelihood = ll_null,
    deviance = deviance,
    null_deviance = null_deviance,
    lr_stat = lr_stat,
    lr_p_value = lr_p,
    effective_df = eff_df,
    aic = aic,
    bic = bic,
    mcfadden_r2 = mcfadden_r2,
    n_iter = n_iter,
    grad_norm_inf = grad_inf,
    l2_lambda = l2_lambda
  )
}

fit_logistic_glm_mle <- function(x, y) {
  Xt <- cbind(1.0, x)
  ctrl <- stats::glm.control(epsilon = 1e-14, maxit = 100L)
  fit <- stats::glm.fit(x = Xt, y = y, intercept = FALSE, family = stats::binomial(link = "logit"), control = ctrl)
  theta <- unname(fit$coefficients)
  ll <- -0.5 * fit$deviance
  eta <- fit$linear.predictors
  abs_eta <- abs(eta)
  ec <- exp(-abs_eta)
  prob <- ifelse(eta >= 0.0, 1.0 / (1.0 + ec), ec / (1.0 + ec))
  grad_inf <- max(abs(as.vector(crossprod(Xt, prob - y))))
  list(
    intercept = theta[1L],
    coefficients = theta[-1L],
    log_likelihood = ll,
    deviance = fit$deviance,
    converged = isTRUE(fit$converged),
    n_iter = as.integer(fit$iter),
    grad_norm_inf = grad_inf
  )
}

# ---------------------------------------------------------------------------
# 3. PDO Scorecard Scaling
# ---------------------------------------------------------------------------

build_and_score_scorecard <- function(
  binnings,
  logistic_fit,
  x,
  target_score = 600.0,
  target_odds = 50.0,
  pdo = 20.0
) {
  factor <- pdo / log(2.0)
  offset <- target_score - factor * log(target_odds)
  base_exact <- offset - factor * logistic_fit$intercept
  base_rounded <- as.integer(round(base_exact))

  n <- nrow(x)
  p <- ncol(x)
  scores_exact <- rep(base_exact, n)
  scores_rounded <- rep(base_rounded, n)

  for (j in seq_len(p)) {
    bres <- binnings[[j]]
    beta <- logistic_fit$coefficients[j]
    exact_pts <- -factor * beta * bres$woes
    round_pts <- as.integer(round(exact_pts))
    col <- x[, j]
    na_mask <- is.na(col)
    if (any(na_mask)) {
      miss_ep <- -factor * beta * bres$missing_woe
      miss_rp <- as.integer(round(miss_ep))
      ep_col <- rep(miss_ep, n)
      rp_col <- rep(miss_rp, n)
      fin_idx <- which(!na_mask)
      if (length(fin_idx) > 0L) {
        idxs <- findInterval(col[fin_idx], bres$cutpoints, left.open = TRUE) + 1L
        ep_col[fin_idx] <- exact_pts[idxs]
        rp_col[fin_idx] <- round_pts[idxs]
      }
      scores_exact <- scores_exact + ep_col
      scores_rounded <- scores_rounded + rp_col
    } else {
      idxs <- findInterval(col, bres$cutpoints, left.open = TRUE) + 1L
      scores_exact <- scores_exact + exact_pts[idxs]
      scores_rounded <- scores_rounded + round_pts[idxs]
    }
  }

  pds <- stats::plogis((offset - scores_exact) / factor)

  list(
    meta = list(
      target_score = target_score,
      target_odds = target_odds,
      pdo = pdo,
      factor = factor,
      offset = offset,
      base_points_exact = base_exact,
      base_points_rounded = base_rounded
    ),
    scores_exact = scores_exact,
    scores_rounded = scores_rounded,
    pds = pds
  )
}

# ---------------------------------------------------------------------------
# 4. Discrimination, Calibration & PSI
# ---------------------------------------------------------------------------

ks_asymp_pvalue <- function(lam) {
  if (!is.finite(lam) || lam <= 0.0) {
    return(1.0)
  }
  if (lam >= 0.35) {
    k <- seq_len(20L)
    val <- 2.0 * sum(((-1.0)^(k - 1.0)) * exp(-2.0 * (k^2) * (lam^2)))
    return(max(0.0, min(1.0, val)))
  }
  k <- seq_len(10L)
  term <- sum(exp(-(((2.0 * k - 1.0)^2) * (pi^2)) / (8.0 * (lam^2))))
  val <- 1.0 - (sqrt(2.0 * pi) / lam) * term
  max(0.0, min(1.0, val))
}

compute_validation <- function(pds, y, hl_groups = 10L) {
  n <- length(y)
  ord <- order(pds, method = "radix")
  ps <- pds[ord]
  ys <- y[ord]

  is_new <- c(TRUE, ps[-1L] != ps[-n])
  starts <- which(is_new)
  ends <- c(starts[-1L] - 1L, n)
  uniq_p <- ps[starts]
  counts <- as.numeric(ends - starts + 1L)
  cs_y <- c(0.0, cumsum(ys))
  m1 <- cs_y[ends + 1L] - cs_y[starts]
  m0 <- counts - m1
  n0 <- sum(m0)
  n1 <- sum(m1)

  c0 <- cumsum(m0)
  c1 <- cumsum(m1)
  c0_prev <- c0 - m0

  # Exact integer Mann-Whitney concordance (exact in double up to N ~ 10^8)
  conc2 <- sum(m1 * (2.0 * c0_prev + m0))
  auroc <- conc2 / (2.0 * n0 * n1)
  gini <- 2.0 * auroc - 1.0

  # Exact O(N log N) DeLong variance from tie blocks
  v10 <- (c0_prev + 0.5 * m0) / n0
  v01 <- ((n1 - c1) + 0.5 * m1) / n1
  s10_sq <- sum(m1 * ((v10 - auroc)^2)) / (n1 - 1.0)
  s01_sq <- sum(m0 * ((v01 - auroc)^2)) / (n0 - 1.0)
  se_auc <- sqrt(max(s10_sq / n1 + s01_sq / n0, 0.0))
  se_gini <- 2.0 * se_auc
  z95 <- qnorm(0.975)
  ci_lo <- max(0.0, min(1.0, auroc - z95 * se_auc))
  ci_hi <- max(0.0, min(1.0, auroc + z95 * se_auc))

  # Exact tie-block KS statistic
  f0 <- c0 / n0
  f1 <- c1 / n1
  diffs <- abs(f0 - f1)
  max_idx <- which.max(diffs)
  ks_stat <- diffs[max_idx]
  ks_threshold <- uniq_p[max_idx]
  n_eff <- (n0 * n1) / (n0 + n1)
  sqrt_neff <- sqrt(n_eff)
  ks_p_asymp <- ks_asymp_pvalue(ks_stat * sqrt_neff)
  ks_p_stephens <- ks_asymp_pvalue(ks_stat * (sqrt_neff + 0.12 + 0.11 / sqrt_neff))

  # Hosmer-Lemeshow EqualCount (in-sample df = G - 2)
  hl_stat <- 0.0
  hl_bins <- vector("list", hl_groups)
  for (g in seq.int(0L, hl_groups - 1L)) {
    s_idx <- floor((as.numeric(g) * as.numeric(n)) / hl_groups) + 1L
    e_idx <- floor((as.numeric(g + 1L) * as.numeric(n)) / hl_groups)
    idx_rng <- seq.int(s_idx, e_idx)
    cnt <- as.numeric(length(idx_rng))
    obs1 <- sum(ys[idx_rng])
    obs0 <- cnt - obs1
    exp1 <- sum(ps[idx_rng])
    exp0 <- sum(1.0 - ps[idx_rng])
    contrib <- ((obs1 - exp1)^2) / exp1 + ((obs0 - exp0)^2) / exp0
    hl_stat <- hl_stat + contrib
    hl_bins[[g + 1L]] <- list(
      group = g,
      count = cnt,
      mean_prob = exp1 / cnt,
      observed_bads = obs1,
      expected_bads = exp1,
      chi2_contribution = contrib
    )
  }
  hl_df <- hl_groups - 2L
  hl_p <- pchisq(hl_stat, df = hl_df, lower.tail = FALSE)

  # Brier score & Spiegelhalter z-test
  brier <- mean((y - pds)^2)
  pq <- pds * (1.0 - pds)
  e_bs <- mean(pq)
  var_bs <- sum(((1.0 - 2.0 * pds)^2) * pq) / (as.numeric(n) * as.numeric(n))
  sp_z <- if (var_bs > 0.0) (brier - e_bs) / sqrt(var_bs) else 0.0
  sp_p <- 2.0 * pnorm(abs(sp_z), lower.tail = FALSE)

  list(
    auroc = auroc,
    gini = gini,
    delong_se_auroc = se_auc,
    delong_se_gini = se_gini,
    delong_ci_lower = ci_lo,
    delong_ci_upper = ci_hi,
    ks = ks_stat,
    ks_threshold = ks_threshold,
    ks_p_value_asymptotic = ks_p_asymp,
    ks_p_value_stephens = ks_p_stephens,
    hosmer_lemeshow_chi2 = hl_stat,
    hosmer_lemeshow_df = hl_df,
    hosmer_lemeshow_p_value = hl_p,
    hosmer_lemeshow_bins = hl_bins,
    brier_score = brier,
    expected_brier_under_h0 = e_bs,
    spiegelhalter_z = sp_z,
    spiegelhalter_p_value = sp_p
  )
}

compute_psi_split <- function(scores, n_bins = 10L, eps = 1e-4) {
  n <- length(scores)
  mid <- n %/% 2L
  exp_s <- scores[seq_len(mid)]
  act_s <- scores[seq.int(mid + 1L, n)]
  qs <- seq(0.0, 1.0, length.out = n_bins + 1L)[-c(1L, n_bins + 1L)]
  raw_cuts <- stats::quantile(exp_s, probs = qs, type = 7L, names = FALSE)
  cuts <- unique(raw_cuts)
  k <- length(cuts) + 1L
  e_cnt <- as.numeric(tabulate(findInterval(exp_s, cuts, left.open = TRUE) + 1L, nbins = k))
  a_cnt <- as.numeric(tabulate(findInterval(act_s, cuts, left.open = TRUE) + 1L, nbins = k))

  ne <- as.numeric(length(exp_s))
  na_cnt <- as.numeric(length(act_s))
  e_sh <- pmax(e_cnt / ne, eps)
  a_sh <- pmax(a_cnt / na_cnt, eps)
  psi_val <- sum(pmax((a_sh - e_sh) * log(a_sh / e_sh), 0.0))
  df <- k - 1L
  chi2_stat <- ((ne * na_cnt) / (ne + na_cnt)) * psi_val
  p_val <- pchisq(chi2_stat, df = df, lower.tail = FALSE)
  crit95 <- (1.0 / ne + 1.0 / na_cnt) * qchisq(0.95, df = df)

  list(
    psi = psi_val,
    chi2_stat = chi2_stat,
    df = df,
    p_value = p_val,
    critical_value_95 = crit95,
    n_expected = ne,
    n_actual = na_cnt
  )
}

# ---------------------------------------------------------------------------
# 5. Basel Binomial & Vasicek Correlated PD Backtesting
# ---------------------------------------------------------------------------

corporate_irb_rho <- function(pd) {
  w <- (1.0 - exp(-50.0 * pd)) / (1.0 - exp(-50.0))
  0.12 * w + 0.24 * (1.0 - w)
}

binomial_bt <- function(n, d, p, alpha_yellow = 0.05, alpha_red = 0.001, ci_level = 0.95) {
  n_num <- as.numeric(n)
  d_num <- as.numeric(d)
  p_upper <- if (d_num == 0.0) 1.0 else pbeta(p, d_num, n_num - d_num + 1.0)
  p_lower <- if (d_num == n_num) 1.0 else pbeta(1.0 - p, n_num - d_num, d_num + 1.0)
  p_two <- min(1.0, 2.0 * min(p_upper, p_lower))
  half_a <- (1.0 - ci_level) / 2.0
  ci_lo <- if (d_num == 0.0) 0.0 else qbeta(half_a, d_num, n_num - d_num + 1.0)
  ci_hi <- if (d_num == n_num) 1.0 else qbeta(1.0 - half_a, d_num + 1.0, n_num - d_num)

  crit_k <- function(alpha) {
    if (pbeta(p, n_num, 1.0) > alpha) {
      return(NA_integer_)
    }
    lo <- 1L
    hi <- as.integer(n)
    while (lo < hi) {
      mid <- lo + (hi - lo) %/% 2L
      if (pbeta(p, as.numeric(mid), n_num - as.numeric(mid) + 1.0) <= alpha) {
        hi <- mid
      } else {
        lo <- mid + 1L
      }
    }
    lo
  }

  list(
    n_obligors = as.integer(n),
    n_defaults = as.integer(d),
    forecast_pd = p,
    observed_dr = d_num / n_num,
    binomial_p_upper = p_upper,
    binomial_p_lower = p_lower,
    binomial_p_two_sided = p_two,
    clopper_pearson_lower = ci_lo,
    clopper_pearson_upper = ci_hi,
    critical_defaults_yellow = crit_k(alpha_yellow),
    critical_defaults_red = crit_k(alpha_red)
  )
}

vasicek_bt <- function(n, d, p, rho, alpha_yellow = 0.05, alpha_red = 0.001) {
  n_num <- as.numeric(n)
  d_num <- as.numeric(d)
  sr <- sqrt(rho)
  s1r <- sqrt(1.0 - rho)
  z_p <- qnorm(p)

  if (d_num == 0.0) {
    p_exact <- 1.0
  } else {
    p_hat_star <- max(1e-12, min(1.0 - 1e-12, (d_num - 0.5) / n_num))
    z_hat_star <- qnorm(p_hat_star)
    z_star <- (z_p - s1r * z_hat_star) / sr
    pdf_hat <- max(dnorm(z_hat_star), 1e-300)
    sigma_z <- (s1r / sr) * sqrt(p_hat_star * (1.0 - p_hat_star) / n_num) / pdf_hat
    hw <- if (n_num <= 100.0 || d_num == 1.0 || d_num == n_num) {
      max(10.0, 10.0 * sigma_z)
    } else {
      max(10.0 * sigma_z, 1e-4)
    }
    a <- max(-37.0, min(37.0, z_star - hw))
    b <- max(-37.0, min(37.0, z_star + hw))

    cond_tail_scalar <- function(z) {
      pz <- pnorm((z_p - sr * z) / s1r)
      if (pz <= 0.0) return(0.0)
      if (pz >= 1.0) return(1.0)
      pbeta(pz, d_num, n_num - d_num + 1.0)
    }

    step_l <- max(hw, 0.25)
    tail_a <- cond_tail_scalar(a)
    while (a > -37.0 && (1.0 - tail_a > 1e-15) && (pnorm(a) > 1e-300)) {
      a <- max(-37.0, a - step_l)
      step_l <- step_l * 2.0
      tail_a <- cond_tail_scalar(a)
    }
    step_r <- max(hw, 0.25)
    while (b < 37.0 && (cond_tail_scalar(b) > 1e-15) && (pnorm(b, lower.tail = FALSE) > 1e-300)) {
      b <- min(37.0, b + step_r)
      step_r <- step_r * 2.0
    }

    integrand <- function(z) {
      pz <- pnorm((z_p - sr * z) / s1r)
      out <- numeric(length(z))
      mid_mask <- pz > 0.0 & pz < 1.0
      if (any(mid_mask)) {
        out[mid_mask] <- pbeta(pz[mid_mask], d_num, n_num - d_num + 1.0)
      }
      out[pz >= 1.0] <- 1.0
      out * dnorm(z)
    }

    left <- pnorm(a) * tail_a
    int_res <- tryCatch(
      stats::integrate(integrand, lower = a, upper = b, rel.tol = 1e-13, abs.tol = 1e-14, subdivisions = 200L),
      error = function(e) {
        stats::integrate(integrand, lower = a, upper = b, rel.tol = 1e-10, abs.tol = 1e-12, subdivisions = 500L)
      }
    )
    p_exact <- max(0.0, min(1.0, left + int_res$value))
  }

  p_asymp <- NA_real_
  if (d_num > 0.0 && d_num < n_num) {
    z_obs <- qnorm(d_num / n_num)
    p_asymp <- pnorm((z_p - s1r * z_obs) / sr)
  }

  wc_y <- pnorm((z_p + sr * qnorm(1.0 - alpha_yellow)) / s1r)
  wc_r <- pnorm((z_p + sr * qnorm(1.0 - alpha_red)) / s1r)

  list(
    asset_correlation = rho,
    vasicek_p_exact_upper = p_exact,
    vasicek_p_asymptotic_upper = p_asymp,
    vasicek_worst_case_dr_yellow = wc_y,
    vasicek_worst_case_dr_red = wc_r
  )
}

compute_portfolio_backtest <- function(hl_bins) {
  chi2_total <- 0.0
  tot_n <- 0.0
  tot_d <- 0.0
  exp_d_total <- 0.0
  for (b in hl_bins) {
    ng <- b$count
    dg <- b$observed_bads
    pg <- max(1e-9, min(1.0 - 1e-9, b$mean_prob))
    rho <- corporate_irb_rho(pg)
    invisible(binomial_bt(ng, dg, pg))
    invisible(vasicek_bt(ng, dg, pg, rho))
    chi2_total <- chi2_total + ((dg - ng * pg)^2) / (ng * pg * (1.0 - pg))
    tot_n <- tot_n + ng
    tot_d <- tot_d + dg
    exp_d_total <- exp_d_total + ng * pg
  }
  df <- length(hl_bins)
  list(
    total_obligors = as.integer(tot_n),
    total_defaults = as.integer(tot_d),
    aggregate_chi2 = chi2_total,
    aggregate_df = df,
    aggregate_p_value = pchisq(chi2_total, df = df, lower.tail = FALSE)
  )
}

# ---------------------------------------------------------------------------
# 6. Stratified Bootstrap (unique sorted PD blocks)
# ---------------------------------------------------------------------------

run_stratified_bootstrap <- function(pds, y, n_reps = 200L, seed = 42L, hl_groups = 10L) {
  n <- length(y)
  ord <- order(pds, method = "radix")
  ps <- pds[ord]
  ys <- y[ord]
  is_new <- c(TRUE, ps[-1L] != ps[-n])
  uniq_p <- ps[is_new]
  m <- length(uniq_p)
  block_id <- cumsum(is_new)

  good_blocks <- block_id[ys == 0.0]
  bad_blocks <- block_id[ys == 1.0]
  n0 <- length(good_blocks)
  n1 <- length(bad_blocks)
  n0_num <- as.numeric(n0)
  n1_num <- as.numeric(n1)
  n_num <- as.numeric(n)

  p_sq <- uniq_p * uniq_p
  one_m_p_sq <- (1.0 - uniq_p)^2
  g_ends <- as.numeric(floor((seq_len(hl_groups) * n_num) / hl_groups))

  set.seed(seed)
  aucs <- numeric(n_reps)
  ginis <- numeric(n_reps)
  kss <- numeric(n_reps)
  briers <- numeric(n_reps)
  hls <- numeric(n_reps)

  for (r in seq_len(n_reps)) {
    gb_idx <- sample.int(n0, n0, replace = TRUE)
    bb_idx <- sample.int(n1, n1, replace = TRUE)
    m0 <- as.numeric(tabulate(good_blocks[gb_idx], nbins = m))
    m1 <- as.numeric(tabulate(bad_blocks[bb_idx], nbins = m))
    c0 <- cumsum(m0)
    c1 <- cumsum(m1)
    c0_prev <- c0 - m0

    auc <- sum(m1 * (2.0 * c0_prev + m0)) / (2.0 * n0_num * n1_num)
    aucs[r] <- auc
    ginis[r] <- 2.0 * auc - 1.0
    kss[r] <- max(abs(c0 / n0_num - c1 / n1_num))
    briers[r] <- sum(m0 * p_sq + m1 * one_m_p_sq) / n_num

    cnt <- m0 + m1
    c_cnt <- cumsum(cnt)
    c_exp <- cumsum(cnt * uniq_p)
    hl_stat <- 0.0
    prev_pos <- 0.0
    prev_b <- 0.0
    prev_e <- 0.0

    for (g_idx in seq_len(hl_groups)) {
      end_pos <- g_ends[g_idx]
      b_pos <- findInterval(end_pos - 1e-9, c_cnt) + 1L
      if (b_pos > m) {
        b_pos <- m
      }
      if (b_pos == 1L) {
        frac <- if (cnt[1L] > 0.0) end_pos / cnt[1L] else 0.0
        cur_b <- frac * m1[1L]
        cur_e <- end_pos * uniq_p[1L]
      } else {
        rem <- end_pos - c_cnt[b_pos - 1L]
        frac <- if (cnt[b_pos] > 0.0) rem / cnt[b_pos] else 0.0
        cur_b <- c1[b_pos - 1L] + frac * m1[b_pos]
        cur_e <- c_exp[b_pos - 1L] + rem * uniq_p[b_pos]
      }
      obs1 <- cur_b - prev_b
      exp1 <- cur_e - prev_e
      g_n <- end_pos - prev_pos
      obs0 <- g_n - obs1
      exp0 <- g_n - exp1
      if (exp1 > 0.0 && exp0 > 0.0) {
        hl_stat <- hl_stat + ((obs1 - exp1)^2) / exp1 + ((obs0 - exp0)^2) / exp0
      }
      prev_pos <- end_pos
      prev_b <- cur_b
      prev_e <- cur_e
    }
    hls[r] <- hl_stat
  }

  summarize <- function(arr) {
    qs <- stats::quantile(arr, probs = c(0.025, 0.975), type = 7L, names = FALSE)
    list(
      bootstrap_mean = mean(arr),
      bootstrap_se = stats::sd(arr),
      ci_lower = qs[1L],
      ci_upper = qs[2L]
    )
  }

  list(
    n_requested = n_reps,
    n_valid = n_reps,
    seed = seed,
    auroc = summarize(aucs),
    gini = summarize(ginis),
    ks = summarize(kss),
    brier = summarize(briers),
    hosmer_lemeshow_chi2 = summarize(hls)
  )
}

# ---------------------------------------------------------------------------
# 7. Pipeline Orchestrator
# ---------------------------------------------------------------------------

run_pipeline <- function(
  feature_names,
  x,
  y,
  l2_lambda = 1.0,
  min_bins = 2L,
  max_bins = 6L,
  min_bin_size = 0.05,
  max_prebins = 64L,
  bootstrap_reps = 200L,
  seed = 42L,
  target_score = 600.0,
  target_odds = 50.0,
  pdo = 20.0,
  hl_groups = 10L
) {
  t_total <- now_ms()
  p <- ncol(x)
  total_bads <- sum(y)
  total_goods <- as.numeric(nrow(x)) - total_bads

  t0 <- now_ms()
  binnings <- vector("list", p)
  for (j in seq_len(p)) {
    binnings[[j]] <- fit_woe_feature(
      feature_names[j],
      x[, j],
      y,
      total_goods = total_goods,
      total_bads = total_bads,
      min_bins = min_bins,
      max_bins = max_bins,
      min_bin_size = min_bin_size,
      max_prebins = max_prebins
    )
  }
  binning_ms <- now_ms() - t0

  t0 <- now_ms()
  woe_x <- transform_woe(binnings, x)
  transform_ms <- now_ms() - t0

  t0 <- now_ms()
  logistic_fit <- fit_logistic_l2(woe_x, y, l2_lambda = l2_lambda)
  logistic_ms <- now_ms() - t0

  t0 <- now_ms()
  sc <- build_and_score_scorecard(
    binnings,
    logistic_fit,
    x,
    target_score = target_score,
    target_odds = target_odds,
    pdo = pdo
  )
  scoring_ms <- now_ms() - t0

  t0 <- now_ms()
  validation <- compute_validation(sc$pds, y, hl_groups = hl_groups)
  validation_ms <- now_ms() - t0

  t0 <- now_ms()
  psi <- compute_psi_split(sc$scores_exact, n_bins = 10L, eps = 1e-4)
  psi_ms <- now_ms() - t0

  t0 <- now_ms()
  backtest <- compute_portfolio_backtest(validation$hosmer_lemeshow_bins)
  backtest_ms <- now_ms() - t0

  t0 <- now_ms()
  bootstrap <- run_stratified_bootstrap(sc$pds, y, n_reps = bootstrap_reps, seed = seed, hl_groups = hl_groups)
  bootstrap_ms <- now_ms() - t0

  compute_total_ms <- now_ms() - t_total
  total_iv_sum <- sum(vapply(binnings, function(b) b$total_iv, numeric(1L)))

  list(
    n_obs = nrow(x),
    n_features = p,
    n_bads = as.integer(total_bads),
    observed_default_rate = total_bads / as.numeric(nrow(x)),
    total_iv_sum = total_iv_sum,
    woe_x = woe_x,
    logistic = logistic_fit,
    scorecard = sc$meta,
    validation = validation,
    psi = psi,
    backtest = backtest,
    bootstrap = bootstrap,
    timings_ms = list(
      binning_ms = binning_ms,
      transform_ms = transform_ms,
      logistic_ms = logistic_ms,
      scoring_ms = scoring_ms,
      validation_ms = validation_ms,
      psi_ms = psi_ms,
      backtest_ms = backtest_ms,
      bootstrap_ms = bootstrap_ms,
      compute_total_ms = compute_total_ms
    )
  )
}

extract_metrics <- function(out) {
  list(
    total_iv_sum = out$total_iv_sum,
    intercept = out$logistic$intercept,
    coefficients = out$logistic$coefficients,
    log_likelihood = out$logistic$log_likelihood,
    mcfadden_r2 = out$logistic$mcfadden_r2,
    auroc = out$validation$auroc,
    gini = out$validation$gini,
    delong_se_auroc = out$validation$delong_se_auroc,
    ks = out$validation$ks,
    hosmer_lemeshow_chi2 = out$validation$hosmer_lemeshow_chi2,
    hosmer_lemeshow_p_value = out$validation$hosmer_lemeshow_p_value,
    brier_score = out$validation$brier_score,
    psi = out$psi$psi,
    bootstrap_auroc_ci_lower = out$bootstrap$auroc$ci_lower,
    bootstrap_auroc_ci_upper = out$bootstrap$auroc$ci_upper
  )
}

# ---------------------------------------------------------------------------
# 8. Minimal Base R JSON Serializer (zero jsonlite dependency)
# ---------------------------------------------------------------------------

json_escape_string <- function(s) {
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

to_json <- function(obj, indent = 0L) {
  pad <- paste(rep("  ", indent), collapse = "")
  pad_in <- paste(rep("  ", indent + 1L), collapse = "")

  if (is.null(obj)) {
    return("null")
  }
  if (is.logical(obj)) {
    if (length(obj) == 1L) {
      if (is.na(obj)) return("null")
      return(if (obj) "true" else "false")
    }
    vals <- vapply(obj, function(v) if (is.na(v)) "null" else if (v) "true" else "false", character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.integer(obj)) {
    if (length(obj) == 1L) {
      if (is.na(obj)) return("null")
      return(sprintf("%d", obj))
    }
    vals <- vapply(obj, function(v) if (is.na(v)) "null" else sprintf("%d", v), character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.numeric(obj)) {
    fmt_num <- function(v) {
      if (!is.finite(v)) return("null")
      if (v == 0.0) return("0")
      sprintf("%.17g", v)
    }
    if (length(obj) == 1L) {
      return(fmt_num(obj))
    }
    vals <- vapply(obj, fmt_num, character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.character(obj)) {
    if (length(obj) == 1L) {
      if (is.na(obj)) return("null")
      return(json_escape_string(obj))
    }
    vals <- vapply(obj, function(v) if (is.na(v)) "null" else json_escape_string(v), character(1L))
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.list(obj)) {
    nm <- names(obj)
    if (length(obj) == 0L) {
      return(if (is.null(nm)) "[]" else "{}")
    }
    if (!is.null(nm)) {
      parts <- vapply(seq_along(obj), function(k) {
        sprintf("%s%s: %s", pad_in, json_escape_string(nm[k]), to_json(obj[[k]], indent + 1L))
      }, character(1L))
      return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad, "}"))
    }
    parts <- vapply(obj, function(el) to_json(el, indent + 1L), character(1L))
    return(paste0("[", paste(parts, collapse = ", "), "]"))
  }
  stop(sprintf("Unsupported type in to_json: %s", paste(class(obj), collapse = ", ")))
}

# ---------------------------------------------------------------------------
# 9. Main Execution
# ---------------------------------------------------------------------------

main <- function() {
  t_script_start <- now_ms()
  repo_root <- resolve_repo_root()
  parity_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  scale_csv <- file.path(repo_root, "benchmarks", "data", "scale.csv")
  out_json <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_csv)) {
    stop(sprintf("Missing parity dataset: %s", parity_csv))
  }
  if (!file.exists(scale_csv)) {
    stop(sprintf("Missing scale dataset: %s", scale_csv))
  }

  # 1. Parity dataset (1 full run + stats::glm.fit MLE cross-checks + ref backtest)
  t_io <- now_ms()
  data_p <- load_csv_data(parity_csv, target = "default")
  io_p_ms <- now_ms() - t_io

  out_p <- run_pipeline(
    data_p$feature_names,
    data_p$x,
    data_p$y,
    l2_lambda = 1.0,
    bootstrap_reps = 200L,
    seed = 42L
  )
  parity_woe_glm <- fit_logistic_glm_mle(out_p$woe_x, data_p$y)
  parity_raw_glm <- fit_logistic_glm_mle(data_p$x, data_p$y)
  ref_bt <- c(binomial_bt(1000L, 25L, 0.02), vasicek_bt(1000L, 25L, 0.02, 0.12))

  # 2. Scale dataset (up to 3 timed runs; cap to 1 if >15s/run so total <60s)
  t_io <- now_ms()
  data_s <- load_csv_data(scale_csv, target = "default")
  io_s_ms <- now_ms() - t_io

  max_runs <- 3L
  run_totals <- numeric(0L)
  stage_runs <- list()
  last_s <- NULL

  for (r_idx in seq_len(max_runs)) {
    out_s <- run_pipeline(
      data_s$feature_names,
      data_s$x,
      data_s$y,
      l2_lambda = 1.0,
      bootstrap_reps = 200L,
      seed = 42L
    )
    run_ms <- out_s$timings_ms$compute_total_ms
    run_totals <- c(run_totals, run_ms)
    for (sname in names(out_s$timings_ms)) {
      stage_runs[[sname]] <- c(stage_runs[[sname]], out_s$timings_ms[[sname]])
    }
    last_s <- out_s

    total_elapsed_s <- (now_ms() - t_script_start) / 1000.0
    if (r_idx == 1L && run_ms > 15000.0) {
      break
    }
    if (r_idx < max_runs && (total_elapsed_s + (run_ms / 1000.0)) > 45.0) {
      break
    }
  }

  stage_medians_s <- lapply(stage_runs, stats::median)
  scale_ms_median <- stats::median(run_totals)

  result <- list(
    engine = "R",
    r_version = R.version.string,
    platform = R.version$platform,
    logistic_solver = "L2 Newton-IRLS (lambda=1.0, unpenalized intercept, dsyrk+Cholesky, grad<=1e-13) + stats::glm.fit(binomial) MLE cross-check",
    parity_n = out_p$n_obs,
    parity_p = out_p$n_features,
    parity_io_load_ms = io_p_ms,
    parity_ms = out_p$timings_ms$compute_total_ms,
    parity_cold_end_to_end_ms = io_p_ms + out_p$timings_ms$compute_total_ms,
    parity_stage_ms = out_p$timings_ms,
    parity_metrics = extract_metrics(out_p),
    parity_woe_glm_mle = parity_woe_glm,
    parity_raw_mle_glm = parity_raw_glm,
    parity_reference_backtest = ref_bt,
    scale_n = last_s$n_obs,
    scale_p = last_s$n_features,
    scale_runs = length(run_totals),
    scale_io_load_ms = io_s_ms,
    scale_runs_ms = as.list(run_totals),
    scale_ms_median = scale_ms_median,
    scale_cold_end_to_end_ms = io_s_ms + run_totals[1L],
    scale_stage_medians_ms = stage_medians_s,
    scale_metrics = extract_metrics(last_s)
  )

  writeLines(to_json(result), con = out_json, useBytes = TRUE)

  cat(sprintf(
    "R %s | parity=%.2f ms (AUROC=%.12f, KS=%.12f, PSI=%.12f) | scale N=%d median=%.2f ms (%d runs)\n",
    R.version.string,
    result$parity_ms,
    result$parity_metrics$auroc,
    result$parity_metrics$ks,
    result$parity_metrics$psi,
    result$scale_n,
    result$scale_ms_median,
    result$scale_runs
  ))
}

main()
