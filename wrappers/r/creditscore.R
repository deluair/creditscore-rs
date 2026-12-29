# Zero-extra-crate R wrapper for the pure-Rust `creditscore` CLI binary.
#
# Uses `data.table::fwrite` for fast lossless CSV marshaling and a built-in
# zero-dependency base-R JSON parser (no `jsonlite` or external R packages
# required beyond `data.table`, with automatic fallback to `utils::write.csv`).
#
# Usage:
#   source("wrappers/r/creditscore.R")
#   fit <- creditscore(df, target = "default", lambda = 1.0, bootstrap_reps = 200)
#   # or formula interface:
#   fit <- creditscore(default ~ fico_score + dti_ratio + ltv_ratio, data = df)
#   print(fit)
#   fit$summary        # 1-row data.frame of headline metrics
#   fit$coefficients   # tidy data.frame (term, estimate, std_error, z_stat, p_value, iv, n_bins)
#   fit$bins           # tidy data.frame of WoE/IV & PDO points per feature bin
#   fit$backtest       # tidy data.frame of Basel binomial & Vasicek grade backtests
#   pds <- predict(fit, newdata = df, type = "pd")

.creditscore_script_dir <- local({
  dir_found <- NULL
  n_frames <- sys.nframe()
  if (n_frames > 0L) {
    for (i in rev(seq_len(n_frames))) {
      ofile <- tryCatch(sys.frame(i)$ofile, error = function(e) NULL)
      if (!is.null(ofile) && is.character(ofile) && length(ofile) == 1L && nzchar(ofile)) {
        dir_found <- dirname(normalizePath(ofile, mustWork = FALSE))
        break
      }
    }
  }
  if (is.null(dir_found)) {
    cmd_args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cmd_args, value = TRUE)
    if (length(file_arg) > 0L) {
      dir_found <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    }
  }
  dir_found
})

.creditscore_is_executable <- function(path) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path)) {
    return(FALSE)
  }
  if (!file.exists(path) || dir.exists(path)) {
    return(FALSE)
  }
  if (.Platform$OS.type == "windows") {
    return(TRUE)
  }
  unname(file.access(path, mode = 1L) == 0L)
}

#' Locate the compiled Rust `creditscore` (`creditscore-cli`) binary.
#'
#' @param binary Optional explicit path to the compiled binary.
#' @return Normalized path to the executable binary.
creditscore_find_binary <- function(binary = NULL) {
  exe_names <- if (.Platform$OS.type == "windows") {
    c("creditscore.exe", "creditscore-cli.exe", "creditscore", "creditscore-cli")
  } else {
    c("creditscore", "creditscore-cli")
  }

  if (!is.null(binary)) {
    p <- path.expand(as.character(binary)[1L])
    if (!.creditscore_is_executable(p)) {
      stop(sprintf("Specified creditscore binary does not exist or is not executable: %s", p),
           call. = FALSE)
    }
    return(normalizePath(p, mustWork = TRUE))
  }

  env_bin <- Sys.getenv("CREDITSCORE_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (.creditscore_is_executable(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("CREDITSCORE_BIN points to a missing or non-executable file: %s", p),
         call. = FALSE)
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    tdir <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(tdir, prof, nm))
      }
    }
  }

  bases <- getwd()
  if (!is.null(.creditscore_script_dir) && nzchar(.creditscore_script_dir)) {
    repo_root <- dirname(dirname(.creditscore_script_dir))
    bases <- unique(c(repo_root, bases))
  }
  for (base in bases) {
    for (prof in c("release", "debug")) {
      for (nm in exe_names) {
        candidates <- c(candidates, file.path(base, "target", prof, nm))
      }
    }
  }

  for (cand in candidates) {
    if (.creditscore_is_executable(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in c("creditscore", "creditscore-cli")) {
    found <- unname(Sys.which(nm))
    if (nzchar(found) && .creditscore_is_executable(found)) {
      return(normalizePath(found, mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate the compiled Rust `creditscore` binary. ",
      "Run `cargo build --release` in creditscore-rs, add `creditscore` to PATH, ",
      "or set Sys.setenv(CREDITSCORE_BIN = '/path/to/creditscore')."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure base-R JSON parser (zero CRAN dependencies)
# ---------------------------------------------------------------------------

.creditscore_unescape_json_string <- function(tok) {
  inner <- substr(tok, 2L, nchar(tok) - 1L)
  if (!grepl("\\", inner, fixed = TRUE)) {
    return(inner)
  }
  chars <- strsplit(inner, "", fixed = TRUE)[[1L]]
  n <- length(chars)
  out <- character(n)
  k <- 0L
  i <- 1L
  while (i <= n) {
    ch <- chars[i]
    if (ch == "\\" && i < n) {
      nxt <- chars[i + 1L]
      k <- k + 1L
      if (nxt == "\"") {
        out[k] <- "\""
        i <- i + 2L
      } else if (nxt == "\\") {
        out[k] <- "\\"
        i <- i + 2L
      } else if (nxt == "/") {
        out[k] <- "/"
        i <- i + 2L
      } else if (nxt == "b") {
        out[k] <- "\b"
        i <- i + 2L
      } else if (nxt == "f") {
        out[k] <- "\f"
        i <- i + 2L
      } else if (nxt == "n") {
        out[k] <- "\n"
        i <- i + 2L
      } else if (nxt == "r") {
        out[k] <- "\r"
        i <- i + 2L
      } else if (nxt == "t") {
        out[k] <- "\t"
        i <- i + 2L
      } else if (nxt == "u" && i + 5L <= n) {
        hex <- paste0(chars[(i + 2L):(i + 5L)], collapse = "")
        code <- strtoi(hex, base = 16L)
        if (!is.na(code) && code >= 0xD800L && code <= 0xDBFFL &&
            i + 11L <= n && chars[i + 6L] == "\\" && chars[i + 7L] == "u") {
          hex2 <- paste0(chars[(i + 8L):(i + 11L)], collapse = "")
          code2 <- strtoi(hex2, base = 16L)
          if (!is.na(code2) && code2 >= 0xDC00L && code2 <= 0xDFFFL) {
            cp <- 0x10000L + (code - 0xD800L) * 1024L + (code2 - 0xDC00L)
            out[k] <- intToUtf8(cp)
            i <- i + 12L
            next
          }
        }
        out[k] <- if (is.na(code)) paste0("\\u", hex) else intToUtf8(code)
        i <- i + 6L
      } else {
        out[k] <- nxt
        i <- i + 2L
      }
    } else {
      k <- k + 1L
      out[k] <- ch
      i <- i + 1L
    }
  }
  paste0(out[seq_len(k)], collapse = "")
}

.creditscore_parse_json <- function(text) {
  if (length(text) > 1L) {
    text <- paste(text, collapse = "\n")
  }
  pattern <- paste0(
    "\"(?:\\\\.|[^\"\\\\])*\"|",
    "-?(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|",
    "\\btrue\\b|\\bfalse\\b|\\bnull\\b|",
    "[{}\\[\\]:,]"
  )
  m <- gregexpr(pattern, text, perl = TRUE)
  tokens <- regmatches(text, m)[[1L]]
  if (length(tokens) == 0L) {
    stop("Empty JSON response from creditscore CLI", call. = FALSE)
  }

  st <- new.env(parent = emptyenv())
  st$tokens <- tokens
  st$pos <- 1L
  st$n <- length(tokens)

  parse_value <- NULL

  parse_object <- function() {
    st$pos <- st$pos + 1L
    if (st$pos <= st$n && st$tokens[st$pos] == "}") {
      st$pos <- st$pos + 1L
      return(stats::setNames(list(), character(0L)))
    }
    keys <- character(0L)
    vals <- list()
    k <- 0L
    repeat {
      if (st$pos > st$n) {
        stop("Unexpected end of JSON inside object", call. = FALSE)
      }
      key_tok <- st$tokens[st$pos]
      if (substr(key_tok, 1L, 1L) != "\"") {
        stop(sprintf("Expected JSON string key, got `%s`", key_tok), call. = FALSE)
      }
      key <- .creditscore_unescape_json_string(key_tok)
      st$pos <- st$pos + 1L
      if (st$pos > st$n || st$tokens[st$pos] != ":") {
        stop("Expected `:` after JSON object key", call. = FALSE)
      }
      st$pos <- st$pos + 1L
      val <- parse_value()
      k <- k + 1L
      keys[k] <- key
      vals[k] <- list(val)
      if (st$pos > st$n) {
        stop("Unexpected end of JSON inside object", call. = FALSE)
      }
      sep <- st$tokens[st$pos]
      if (sep == ",") {
        st$pos <- st$pos + 1L
      } else if (sep == "}") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("Expected `,` or `}` in JSON object, got `%s`", sep), call. = FALSE)
      }
    }
    stats::setNames(vals, keys)
  }

  parse_array <- function() {
    st$pos <- st$pos + 1L
    if (st$pos <= st$n && st$tokens[st$pos] == "]") {
      st$pos <- st$pos + 1L
      return(list())
    }
    vals <- list()
    k <- 0L
    repeat {
      val <- parse_value()
      k <- k + 1L
      vals[k] <- list(val)
      if (st$pos > st$n) {
        stop("Unexpected end of JSON inside array", call. = FALSE)
      }
      sep <- st$tokens[st$pos]
      if (sep == ",") {
        st$pos <- st$pos + 1L
      } else if (sep == "]") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("Expected `,` or `]` in JSON array, got `%s`", sep), call. = FALSE)
      }
    }
    vals
  }

  parse_value <- function() {
    if (st$pos > st$n) {
      stop("Unexpected end of JSON input", call. = FALSE)
    }
    tok <- st$tokens[st$pos]
    if (tok == "{") {
      return(parse_object())
    }
    if (tok == "[") {
      return(parse_array())
    }
    st$pos <- st$pos + 1L
    if (substr(tok, 1L, 1L) == "\"") {
      return(.creditscore_unescape_json_string(tok))
    }
    if (tok == "true") {
      return(TRUE)
    }
    if (tok == "false") {
      return(FALSE)
    }
    if (tok == "null") {
      return(NULL)
    }
    num <- suppressWarnings(as.numeric(tok))
    if (is.na(num)) {
      stop(sprintf("Invalid JSON token `%s`", tok), call. = FALSE)
    }
    num
  }

  res <- parse_value()
  if (st$pos <= st$n) {
    stop(sprintf("Trailing JSON token `%s`", st$tokens[st$pos]), call. = FALSE)
  }
  res
}

# ---------------------------------------------------------------------------
# Helpers: CSV marshaling, CLI invocation, and tidy R object construction
# ---------------------------------------------------------------------------

.creditscore_num_or_na <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.creditscore_int_or_na <- function(x) {
  if (is.null(x)) NA_integer_ else as.integer(x)
}

.creditscore_chr_or_na <- function(x) {
  if (is.null(x)) NA_character_ else as.character(x)
}

.creditscore_num_vec <- function(lst) {
  if (is.null(lst) || length(lst) == 0L) {
    return(numeric(0L))
  }
  vapply(lst, .creditscore_num_or_na, numeric(1L))
}

.creditscore_write_csv <- function(df, path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(df, file = path, na = "", quote = "auto", showProgress = FALSE)
  } else {
    utils::write.csv(df, file = path, row.names = FALSE, na = "")
  }
  invisible(path)
}

.creditscore_build_common_args <- function(
  lambda = 1.0,
  min_bins = 2L,
  max_bins = 6L,
  min_bin_size = 0.05,
  max_prebins = 64L,
  bootstrap_reps = 200L,
  seed = 42L,
  target_score = 600.0,
  target_odds = 50.0,
  pdo = 20.0,
  hl_groups = 10L,
  rho = NULL,
  threads = 0L
) {
  fmt_num <- function(val) formatC(as.numeric(val), digits = 17L, format = "g")
  prebins_val <- if (is.null(max_prebins)) 0L else as.integer(max_prebins)
  args <- c(
    "--lambda", fmt_num(lambda),
    "--min-bins", as.character(as.integer(min_bins)),
    "--max-bins", as.character(as.integer(max_bins)),
    "--min-bin-size", fmt_num(min_bin_size),
    "--max-prebins", as.character(prebins_val),
    "--bootstrap-reps", as.character(as.integer(bootstrap_reps)),
    "--seed", as.character(as.integer(seed)),
    "--target-score", fmt_num(target_score),
    "--target-odds", fmt_num(target_odds),
    "--pdo", fmt_num(pdo),
    "--hl-groups", as.character(as.integer(hl_groups)),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(rho)) {
    args <- c(args, "--rho", fmt_num(rho))
  }
  args
}

.creditscore_run_cli <- function(bin, args, output_json = NULL) {
  out <- suppressWarnings(system2(bin, args = args, stdout = TRUE, stderr = TRUE))
  status <- attr(out, "status")
  if (!is.null(status) && status != 0L) {
    msg <- paste(out, collapse = "\n")
    stop(sprintf("creditscore CLI failed (exit %d): %s", status, msg), call. = FALSE)
  }
  if (!is.null(output_json) && file.exists(output_json)) {
    json_text <- paste(readLines(output_json, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  } else {
    json_text <- paste(out, collapse = "\n")
  }
  .creditscore_parse_json(json_text)
}

.creditscore_to_fit <- function(raw) {
  binning <- raw$binning
  logistic <- raw$logistic
  scorecard <- raw$scorecard
  validation <- raw$validation
  backtest <- raw$backtest
  bootstrap <- raw$bootstrap

  n_feat <- length(binning)
  feat_names <- vapply(binning, function(b) as.character(b$feature), character(1L))
  feat_iv <- vapply(binning, function(b) .creditscore_num_or_na(b$total_iv), numeric(1L))
  feat_nbins <- vapply(binning, function(b) .creditscore_int_or_na(b$n_bins), integer(1L))
  feat_trend <- vapply(binning, function(b) .creditscore_chr_or_na(b$resolved_trend), character(1L))
  total_iv_sum <- if (!is.null(raw$total_iv_sum)) as.numeric(raw$total_iv_sum) else sum(feat_iv)

  # 1. Tidy coefficients data.frame (Intercept + features)
  coef_est <- c(.creditscore_num_or_na(logistic$intercept), .creditscore_num_vec(logistic$coefficients))
  coef_se <- .creditscore_num_vec(logistic$std_errors)
  coef_z <- .creditscore_num_vec(logistic$z_stats)
  coef_p <- .creditscore_num_vec(logistic$p_values)

  coefficients_df <- data.frame(
    term = c("(Intercept)", feat_names),
    estimate = coef_est,
    std_error = coef_se,
    z_stat = coef_z,
    p_value = coef_p,
    iv = c(NA_real_, feat_iv),
    n_bins = c(NA_integer_, feat_nbins),
    resolved_trend = c(NA_character_, feat_trend),
    stringsAsFactors = FALSE
  )

  # 2. Tidy WoE & PDO scorecard bins data.frame
  bin_rows <- list()
  row_k <- 0L
  for (j in seq_len(n_feat)) {
    fobj <- binning[[j]]
    fname <- as.character(fobj$feature)
    for (b in fobj$bins) {
      row_k <- row_k + 1L
      bin_rows[[row_k]] <- data.frame(
        feature = fname,
        bin_index = .creditscore_int_or_na(b$bin_index),
        is_missing = FALSE,
        lower_bound = .creditscore_num_or_na(b$lower_bound),
        upper_bound = .creditscore_num_or_na(b$upper_bound),
        count = .creditscore_int_or_na(b$count),
        goods = .creditscore_int_or_na(b$goods),
        bads = .creditscore_int_or_na(b$bads),
        event_rate = .creditscore_num_or_na(b$event_rate),
        good_share = .creditscore_num_or_na(b$good_share),
        bad_share = .creditscore_num_or_na(b$bad_share),
        woe = .creditscore_num_or_na(b$woe),
        iv_contribution = .creditscore_num_or_na(b$iv_contribution),
        exact_points = .creditscore_num_or_na(b$exact_points),
        rounded_points = .creditscore_int_or_na(b$rounded_points),
        stringsAsFactors = FALSE
      )
    }
    if (!is.null(fobj$missing_bin)) {
      mb <- fobj$missing_bin
      row_k <- row_k + 1L
      bin_rows[[row_k]] <- data.frame(
        feature = fname,
        bin_index = NA_integer_,
        is_missing = TRUE,
        lower_bound = NA_real_,
        upper_bound = NA_real_,
        count = .creditscore_int_or_na(mb$count),
        goods = .creditscore_int_or_na(mb$goods),
        bads = .creditscore_int_or_na(mb$bads),
        event_rate = .creditscore_num_or_na(mb$event_rate),
        good_share = NA_real_,
        bad_share = NA_real_,
        woe = .creditscore_num_or_na(mb$woe),
        iv_contribution = .creditscore_num_or_na(mb$iv_contribution),
        exact_points = .creditscore_num_or_na(mb$exact_points),
        rounded_points = .creditscore_int_or_na(mb$rounded_points),
        stringsAsFactors = FALSE
      )
    }
  }
  bins_df <- if (length(bin_rows) > 0L) do.call(rbind, bin_rows) else data.frame()
  rownames(bins_df) <- NULL

  # 3. Tidy Hosmer-Lemeshow calibration deciles data.frame
  hl_list <- validation$hosmer_lemeshow_bins
  hl_df <- if (length(hl_list) > 0L) {
    data.frame(
      group = vapply(hl_list, function(x) .creditscore_int_or_na(x$group), integer(1L)),
      count = vapply(hl_list, function(x) .creditscore_int_or_na(x$count), integer(1L)),
      mean_prob = vapply(hl_list, function(x) .creditscore_num_or_na(x$mean_prob), numeric(1L)),
      observed_bads = vapply(hl_list, function(x) .creditscore_int_or_na(x$observed_bads), integer(1L)),
      expected_bads = vapply(hl_list, function(x) .creditscore_num_or_na(x$expected_bads), numeric(1L)),
      chi2_contribution = vapply(hl_list, function(x) .creditscore_num_or_na(x$chi2_contribution), numeric(1L)),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame()
  }

  # 4. Tidy Basel PD backtest grades data.frame
  g_list <- backtest$grades
  backtest_df <- if (length(g_list) > 0L) {
    data.frame(
      grade_id = vapply(g_list, function(x) .creditscore_chr_or_na(x$grade_id), character(1L)),
      n_obligors = vapply(g_list, function(x) .creditscore_int_or_na(x$n_obligors), integer(1L)),
      n_defaults = vapply(g_list, function(x) .creditscore_int_or_na(x$n_defaults), integer(1L)),
      forecast_pd = vapply(g_list, function(x) .creditscore_num_or_na(x$forecast_pd), numeric(1L)),
      observed_dr = vapply(g_list, function(x) .creditscore_num_or_na(x$observed_dr), numeric(1L)),
      binomial_p_upper = vapply(g_list, function(x) .creditscore_num_or_na(x$binomial_p_upper), numeric(1L)),
      binomial_p_two_sided = vapply(g_list, function(x) .creditscore_num_or_na(x$binomial_p_two_sided), numeric(1L)),
      clopper_pearson_lower = vapply(g_list, function(x) .creditscore_num_or_na(x$clopper_pearson_lower), numeric(1L)),
      clopper_pearson_upper = vapply(g_list, function(x) .creditscore_num_or_na(x$clopper_pearson_upper), numeric(1L)),
      binomial_zone = vapply(g_list, function(x) .creditscore_chr_or_na(x$binomial_zone), character(1L)),
      asset_correlation = vapply(g_list, function(x) .creditscore_num_or_na(x$asset_correlation), numeric(1L)),
      vasicek_p_exact_upper = vapply(g_list, function(x) .creditscore_num_or_na(x$vasicek_p_exact_upper), numeric(1L)),
      vasicek_p_asymptotic_upper = vapply(g_list, function(x) .creditscore_num_or_na(x$vasicek_p_asymptotic_upper), numeric(1L)),
      vasicek_worst_case_dr_yellow = vapply(g_list, function(x) .creditscore_num_or_na(x$vasicek_worst_case_dr_yellow), numeric(1L)),
      vasicek_worst_case_dr_red = vapply(g_list, function(x) .creditscore_num_or_na(x$vasicek_worst_case_dr_red), numeric(1L)),
      vasicek_zone = vapply(g_list, function(x) .creditscore_chr_or_na(x$vasicek_zone), character(1L)),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame()
  }

  # 5. Tidy bootstrap confidence intervals data.frame (NULL if disabled)
  bootstrap_df <- NULL
  if (!is.null(bootstrap)) {
    metric_keys <- c("auroc", "gini", "ks", "brier", "hosmer_lemeshow_chi2", "observed_default_rate")
    metric_keys <- metric_keys[metric_keys %in% names(bootstrap)]
    bootstrap_df <- data.frame(
      metric = metric_keys,
      point_estimate = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$point_estimate), numeric(1L)),
      bootstrap_mean = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$bootstrap_mean), numeric(1L)),
      bootstrap_se = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$bootstrap_se), numeric(1L)),
      bias = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$bias), numeric(1L)),
      ci_lower = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$ci_lower), numeric(1L)),
      ci_upper = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$ci_upper), numeric(1L)),
      confidence_level = vapply(metric_keys, function(m) .creditscore_num_or_na(bootstrap[[m]]$confidence_level), numeric(1L)),
      n_valid_replicates = vapply(metric_keys, function(m) .creditscore_int_or_na(bootstrap[[m]]$n_valid_replicates), integer(1L)),
      stringsAsFactors = FALSE
    )
  }

  psi_obj <- validation$psi
  psi_val <- if (is.null(psi_obj)) NA_real_ else .creditscore_num_or_na(psi_obj$psi)
  psi_band <- if (is.null(psi_obj)) NA_character_ else .creditscore_chr_or_na(psi_obj$band)

  # 6. Headline 1-row summary data.frame
  summary_df <- data.frame(
    n_obs = .creditscore_int_or_na(raw$n_obs),
    n_features = .creditscore_int_or_na(raw$n_features),
    n_goods = .creditscore_int_or_na(raw$n_goods),
    n_bads = .creditscore_int_or_na(raw$n_bads),
    observed_default_rate = .creditscore_num_or_na(raw$observed_default_rate),
    total_iv_sum = total_iv_sum,
    intercept = .creditscore_num_or_na(logistic$intercept),
    log_likelihood = .creditscore_num_or_na(logistic$log_likelihood),
    null_log_likelihood = .creditscore_num_or_na(logistic$null_log_likelihood),
    mcfadden_r2 = .creditscore_num_or_na(logistic$mcfadden_r2),
    aic = .creditscore_num_or_na(logistic$aic),
    bic = .creditscore_num_or_na(logistic$bic),
    l2_lambda = .creditscore_num_or_na(logistic$l2_lambda),
    auroc = .creditscore_num_or_na(validation$auroc),
    gini = .creditscore_num_or_na(validation$gini),
    delong_se_auroc = .creditscore_num_or_na(validation$delong_se_auroc),
    ks = .creditscore_num_or_na(validation$ks),
    hosmer_lemeshow_chi2 = .creditscore_num_or_na(validation$hosmer_lemeshow_chi2),
    hosmer_lemeshow_df = .creditscore_int_or_na(validation$hosmer_lemeshow_df),
    hosmer_lemeshow_p_value = .creditscore_num_or_na(validation$hosmer_lemeshow_p_value),
    brier_score = .creditscore_num_or_na(validation$brier_score),
    psi = psi_val,
    psi_band = psi_band,
    backtest_aggregate_chi2 = .creditscore_num_or_na(backtest$aggregate_chi2),
    backtest_aggregate_p_value = .creditscore_num_or_na(backtest$aggregate_p_value),
    base_points_exact = .creditscore_num_or_na(scorecard$base_points_exact),
    base_points_rounded = .creditscore_int_or_na(scorecard$base_points_rounded),
    elapsed_ms = .creditscore_num_or_na(raw$elapsed_ms),
    stringsAsFactors = FALSE
  )

  timings_ms <- if (!is.null(raw$timings_ms)) {
    vapply(raw$timings_ms, .creditscore_num_or_na, numeric(1L))
  } else {
    numeric(0L)
  }

  structure(
    list(
      summary = summary_df,
      coefficients = coefficients_df,
      bins = bins_df,
      hosmer_lemeshow = hl_df,
      backtest = backtest_df,
      bootstrap = bootstrap_df,
      feature_names = feat_names,
      scorecard = scorecard,
      validation = validation[setdiff(names(validation), "hosmer_lemeshow_bins")],
      backtest_summary = backtest[setdiff(names(backtest), "grades")],
      timings_ms = timings_ms,
      version = .creditscore_chr_or_na(raw$version),
      raw = raw
    ),
    class = "creditscore_fit"
  )
}

#' Return version and default PDO scaling metadata from the Rust binary.
creditscore_version <- function(binary = NULL) {
  bin <- creditscore_find_binary(binary)
  .creditscore_run_cli(bin, c("version"))
}

#' Run the self-contained Rust synthetic credit portfolio demo.
creditscore_demo <- function(
  n = 10000L,
  features = 8L,
  lambda = 1.0,
  min_bins = 2L,
  max_bins = 6L,
  min_bin_size = 0.05,
  max_prebins = 64L,
  bootstrap_reps = 200L,
  seed = 42L,
  target_score = 600.0,
  target_odds = 50.0,
  pdo = 20.0,
  hl_groups = 10L,
  rho = NULL,
  threads = 0L,
  binary = NULL
) {
  bin <- creditscore_find_binary(binary)
  args <- c(
    "demo",
    "--n", as.character(as.integer(n)),
    "--features", as.character(as.integer(features)),
    "--json",
    .creditscore_build_common_args(
      lambda = lambda,
      min_bins = min_bins,
      max_bins = max_bins,
      min_bin_size = min_bin_size,
      max_prebins = max_prebins,
      bootstrap_reps = bootstrap_reps,
      seed = seed,
      target_score = target_score,
      target_odds = target_odds,
      pdo = pdo,
      hl_groups = hl_groups,
      rho = rho,
      threads = threads
    )
  )
  .creditscore_to_fit(.creditscore_run_cli(bin, args))
}

#' Fit an optimal WoE + L2 logistic PDO credit scorecard via the Rust CLI.
#'
#' Accepts a `data.frame` / `data.table` / `matrix`, an R `formula` (`y ~ x1 + x2`
#' or `y ~ .`) paired with `data`, or a path to an existing CSV file on disk.
#'
#' @param data A `data.frame`, `data.table`, numeric `matrix`, CSV file path,
#'   or an R `formula` (when calling `creditscore(default ~ ., data = df)`).
#' @param target Binary 0/1 target column name (optional when using a formula or
#'   auto-detectable header like `"default"` or `"y"`).
#' @param features Optional character vector of feature column names to include.
#' @param expected Optional baseline `data.frame`/`matrix` or CSV path for PSI.
#' @param lambda L2 ridge penalty on WoE slopes (intercept unpenalized; default `1.0`).
#' @param min_bins Minimum monotonic bins per feature (default `2L`).
#' @param max_bins Maximum monotonic bins per feature (default `6L`).
#' @param min_bin_size Minimum population share per bin (default `0.05`).
#' @param max_prebins Max tie-aware pre-bins (`NULL` or `0L` = exact all unique; default `64L`).
#' @param bootstrap_reps Stratified bootstrap replicates (`0L` disables; default `200L`).
#' @param seed Deterministic PRNG seed (default `42L`).
#' @param target_score PDO anchor score (default `600.0`).
#' @param target_odds PDO anchor Good:Bad odds (default `50.0`).
#' @param pdo Points to Double the Odds (default `20.0`).
#' @param hl_groups Hosmer-Lemeshow calibration groups / backtest deciles (default `10L`).
#' @param rho Fixed Vasicek asset correlation in `(0, 1)`; `NULL` = Basel Corporate IRB.
#' @param threads Worker thread count (`0L` = available hardware concurrency).
#' @param binary Optional explicit path to the compiled `creditscore` binary.
#' @return A tidy S3 `"creditscore_fit"` list containing `summary`, `coefficients`,
#'   `bins`, `hosmer_lemeshow`, `backtest`, `bootstrap`, `scorecard`, `validation`,
#'   `timings_ms`, and `raw`.
creditscore_estimate <- function(
  data,
  target = NULL,
  features = NULL,
  expected = NULL,
  lambda = 1.0,
  min_bins = 2L,
  max_bins = 6L,
  min_bin_size = 0.05,
  max_prebins = 64L,
  bootstrap_reps = 200L,
  seed = 42L,
  target_score = 600.0,
  target_odds = 50.0,
  pdo = 20.0,
  hl_groups = 10L,
  rho = NULL,
  threads = 0L,
  binary = NULL
) {
  bin <- creditscore_find_binary(binary)
  tmp_files <- character(0L)
  on.exit(if (length(tmp_files) > 0L) unlink(tmp_files, force = TRUE), add = TRUE)

  out_json <- tempfile(pattern = "creditscore_out_", fileext = ".json")
  tmp_files <- c(tmp_files, out_json)

  is_csv_path <- is.character(data) && length(data) == 1L
  if (is_csv_path) {
    if (!file.exists(data)) {
      stop(sprintf("Input CSV file not found: %s", data), call. = FALSE)
    }
    in_csv <- normalizePath(data, mustWork = TRUE)
    target_col <- target
    feat_cols <- NULL
  } else {
    df <- if (is.matrix(data)) as.data.frame(data) else as.data.frame(data, check.names = FALSE)
    if (nrow(df) == 0L || ncol(df) < 2L) {
      stop("`data` must have at least 1 row and 2 columns (features + binary target)", call. = FALSE)
    }
    cols <- names(df)
    if (is.null(target)) {
      cands <- c("default", "y", "target", "bad", "is_default", "default_flag", "label")
      matched <- cols[tolower(cols) %in% cands]
      target_col <- if (length(matched) > 0L) matched[1L] else cols[length(cols)]
    } else {
      target_col <- as.character(target)[1L]
      if (!(target_col %in% cols)) {
        stop(sprintf("Target column `%s` not found in `data`", target_col), call. = FALSE)
      }
    }

    if (is.null(features)) {
      feat_cols <- setdiff(cols, target_col)
    } else {
      feat_cols <- as.character(features)
      missing_cols <- setdiff(feat_cols, cols)
      if (length(missing_cols) > 0L) {
        stop(sprintf("Feature column(s) not found in `data`: %s",
                     paste(missing_cols, collapse = ", ")), call. = FALSE)
      }
      if (target_col %in% feat_cols) {
        stop("`features` must not include the `target` column", call. = FALSE)
      }
    }
    if (length(feat_cols) == 0L) {
      stop("At least one numeric feature column is required", call. = FALSE)
    }

    export_df <- df[, c(feat_cols, target_col), drop = FALSE]
    y_vec <- as.numeric(export_df[[target_col]])
    if (any(is.na(y_vec) | (y_vec != 0.0 & y_vec != 1.0))) {
      stop(sprintf("Target column `%s` must contain strictly binary 0/1 values without NA", target_col),
           call. = FALSE)
    }
    export_df[[target_col]] <- as.integer(y_vec)
    for (fc in feat_cols) {
      col_num <- as.numeric(export_df[[fc]])
      if (any(is.infinite(col_num))) {
        stop(sprintf("Feature column `%s` contains +/-Inf values", fc), call. = FALSE)
      }
      export_df[[fc]] <- col_num
    }

    in_csv <- tempfile(pattern = "creditscore_in_", fileext = ".csv")
    tmp_files <- c(tmp_files, in_csv)
    .creditscore_write_csv(export_df, in_csv)
  }

  cli_args <- c(
    "estimate",
    "--input", in_csv,
    "--output", out_json,
    .creditscore_build_common_args(
      lambda = lambda,
      min_bins = min_bins,
      max_bins = max_bins,
      min_bin_size = min_bin_size,
      max_prebins = max_prebins,
      bootstrap_reps = bootstrap_reps,
      seed = seed,
      target_score = target_score,
      target_odds = target_odds,
      pdo = pdo,
      hl_groups = hl_groups,
      rho = rho,
      threads = threads
    )
  )
  if (!is.null(target_col)) {
    cli_args <- c(cli_args, "--target", target_col)
  }

  if (!is.null(expected)) {
    if (is.character(expected) && length(expected) == 1L) {
      if (!file.exists(expected)) {
        stop(sprintf("Expected baseline CSV file not found: %s", expected), call. = FALSE)
      }
      cli_args <- c(cli_args, "--expected", normalizePath(expected, mustWork = TRUE))
    } else {
      exp_df <- if (is.matrix(expected)) as.data.frame(expected) else as.data.frame(expected, check.names = FALSE)
      if (!is.null(feat_cols)) {
        missing_exp <- setdiff(feat_cols, names(exp_df))
        if (length(missing_exp) > 0L) {
          stop(sprintf("Expected data missing feature column(s): %s",
                       paste(missing_exp, collapse = ", ")), call. = FALSE)
        }
        exp_out <- exp_df[, feat_cols, drop = FALSE]
        for (fc in feat_cols) {
          exp_out[[fc]] <- as.numeric(exp_out[[fc]])
        }
        if (!is.null(target_col) && (target_col %in% names(exp_df))) {
          exp_out[[target_col]] <- as.integer(as.numeric(exp_df[[target_col]]))
        } else {
          exp_out[[target_col]] <- integer(nrow(exp_out))
        }
      } else {
        exp_out <- exp_df
      }
      exp_csv <- tempfile(pattern = "creditscore_exp_", fileext = ".csv")
      tmp_files <- c(tmp_files, exp_csv)
      .creditscore_write_csv(exp_out, exp_csv)
      cli_args <- c(cli_args, "--expected", exp_csv)
    }
  }

  .creditscore_to_fit(.creditscore_run_cli(bin, cli_args, output_json = out_json))
}

#' Ergonomic front-end supporting both `creditscore(df, target = "default", ...)`
#' and formula syntax `creditscore(default ~ fico_score + dti_ratio, data = df, ...)`.
creditscore <- function(x, data = NULL, ...) {
  if (inherits(x, "formula")) {
    if (is.null(data)) {
      stop("Formula interface requires `data` (a data.frame or data.table)", call. = FALSE)
    }
    df <- as.data.frame(data, check.names = FALSE)
    tt <- stats::terms(x, data = df)
    resp_idx <- attr(tt, "response")
    if (resp_idx == 0L) {
      stop("Formula must include a left-hand-side binary target variable", call. = FALSE)
    }
    all_vars <- all.vars(x)
    target_col <- all_vars[resp_idx]
    feat_cols <- attr(tt, "term.labels")
    if (length(feat_cols) == 0L) {
      stop("Formula must include at least one right-hand-side feature", call. = FALSE)
    }
    return(creditscore_estimate(data = df, target = target_col, features = feat_cols, ...))
  }
  creditscore_estimate(data = x, ...)
}

#' Print method for `"creditscore_fit"` objects.
print.creditscore_fit <- function(x, ...) {
  s <- x$summary
  cat(sprintf(
    "creditscore %s | N = %d (goods = %d, bads = %d, DR = %.2f%%) | p = %d | lambda = %g | %.2f ms\n",
    x$version, s$n_obs, s$n_goods, s$n_bads, 100.0 * s$observed_default_rate,
    s$n_features, s$l2_lambda, s$elapsed_ms
  ))
  cat(sprintf(
    "Logistic:   LL = %.3f | McFadden R2 = %.4f | AIC = %.2f | BIC = %.2f | Total IV = %.4f\n",
    s$log_likelihood, s$mcfadden_r2, s$aic, s$bic, s$total_iv_sum
  ))
  cat(sprintf(
    "Validation: AUROC = %.5f (DeLong SE = %.5f) | Gini = %.5f | KS = %.5f\n",
    s$auroc, s$delong_se_auroc, s$gini, s$ks
  ))
  cat(sprintf(
    "Calibration: HL chi2(%d) = %.3f (p = %.4f) | Brier = %.5f | PSI = %s\n",
    s$hosmer_lemeshow_df, s$hosmer_lemeshow_chi2, s$hosmer_lemeshow_p_value,
    s$brier_score,
    if (is.na(s$psi)) "NA" else sprintf("%.5f (%s)", s$psi, s$psi_band)
  ))
  cat("\nCoefficients & Information Value:\n")
  print(x$coefficients, row.names = FALSE, digits = 5L)
  invisible(x)
}

#' Vectorized prediction for `"creditscore_fit"` matching `creditscore-core`.
#'
#' @param object A `"creditscore_fit"` object.
#' @param newdata A `data.frame`, `data.table`, or numeric `matrix`.
#' @param type One of `"pd"` (calibrated default probability), `"score"` (exact PDO),
#'   `"rounded_score"` (integer PDO), or `"woe"` (numeric WoE matrix).
#' @param ... Unused.
predict.creditscore_fit <- function(
  object,
  newdata,
  type = c("pd", "score", "rounded_score", "woe"),
  ...
) {
  type <- match.arg(type)
  df <- if (is.matrix(newdata)) as.data.frame(newdata) else as.data.frame(newdata, check.names = FALSE)
  fnames <- object$feature_names
  if (all(fnames %in% names(df))) {
    mat <- as.matrix(df[, fnames, drop = FALSE])
  } else if (ncol(df) == length(fnames)) {
    mat <- as.matrix(df)
  } else {
    stop(sprintf("`newdata` must contain columns: %s", paste(fnames, collapse = ", ")),
         call. = FALSE)
  }
  storage.mode(mat) <- "double"
  if (any(is.infinite(mat))) {
    stop("`newdata` contains +/-Inf values", call. = FALSE)
  }

  n <- nrow(mat)
  p <- ncol(mat)
  binning <- object$raw$binning

  if (type == "woe") {
    out <- matrix(0.0, nrow = n, ncol = p, dimnames = list(NULL, fnames))
    for (j in seq_len(p)) {
      fobj <- binning[[j]]
      col <- mat[, j]
      cuts <- .creditscore_num_vec(fobj$cutpoints)
      woes <- vapply(fobj$bins, function(b) as.numeric(b$woe), numeric(1L))
      na_mask <- is.na(col)
      if (any(!na_mask)) {
        idx <- findInterval(col[!na_mask], cuts, left.open = TRUE) + 1L
        out[!na_mask, j] <- woes[idx]
      }
      if (any(na_mask)) {
        out[na_mask, j] <- if (is.null(fobj$missing_bin)) 0.0 else as.numeric(fobj$missing_bin$woe)
      }
    }
    return(out)
  }

  if (type == "rounded_score") {
    total <- rep(as.integer(object$scorecard$base_points_rounded), n)
    for (j in seq_len(p)) {
      fobj <- binning[[j]]
      col <- mat[, j]
      cuts <- .creditscore_num_vec(fobj$cutpoints)
      pts <- vapply(fobj$bins, function(b) as.integer(b$rounded_points), integer(1L))
      na_mask <- is.na(col)
      if (any(!na_mask)) {
        idx <- findInterval(col[!na_mask], cuts, left.open = TRUE) + 1L
        total[!na_mask] <- total[!na_mask] + pts[idx]
      }
      if (any(na_mask) && !is.null(fobj$missing_bin)) {
        total[na_mask] <- total[na_mask] + as.integer(fobj$missing_bin$rounded_points)
      }
    }
    return(total)
  }

  total <- rep(as.numeric(object$scorecard$base_points_exact), n)
  for (j in seq_len(p)) {
    fobj <- binning[[j]]
    col <- mat[, j]
    cuts <- .creditscore_num_vec(fobj$cutpoints)
    pts <- vapply(fobj$bins, function(b) as.numeric(b$exact_points), numeric(1L))
    na_mask <- is.na(col)
    if (any(!na_mask)) {
      idx <- findInterval(col[!na_mask], cuts, left.open = TRUE) + 1L
      total[!na_mask] <- total[!na_mask] + pts[idx]
    }
    if (any(na_mask) && !is.null(fobj$missing_bin)) {
      total[na_mask] <- total[na_mask] + as.numeric(fobj$missing_bin$exact_points)
    }
  }
  if (type == "score") {
    return(total)
  }
  eta <- (as.numeric(object$scorecard$offset) - total) / as.numeric(object$scorecard$factor)
  stats::plogis(eta)
}
