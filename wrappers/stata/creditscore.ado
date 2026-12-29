*! creditscore 0.1.0 — Zero-dependency Stata wrapper for the pure-Rust `creditscore` CLI
*! Fits optimal monotonic WoE/IV binning, L2 Newton-CG logistic regression,
*! PDO scorecard scaling, AUROC/Gini/DeLong/KS/HL/Brier/PSI validation,
*! Basel binomial/Vasicek PD backtesting, and deterministic parallel bootstrap.
*!
*! Syntax:
*!   creditscore depvar indepvars [if] [in] [,
*!       LAMbda(real 1.0) MINBins(integer 2) MAXBins(integer 6)
*!       MINBinsize(real 0.05) MAXPrebins(integer 64) BOOTstrap(integer 200)
*!       SEED(integer 42) TARGETScore(real 600) TARGETOdds(real 50)
*!       PDO(real 20) HLGroups(integer 10) RHO(string) THReads(integer 0)
*!       BINary(string) EXPected(string) SAVing(string)
*!       GENscore(name) GENpd(name) QUIetly]
*!
*! Stores full estimation results in e() scalars, matrices, and macros,
*! plus headline metrics and coefficient table in r().

program define creditscore, eclass
    version 16.0

    syntax varlist(numeric min=2) [if] [in] [, ///
        LAMbda(real 1.0) ///
        MINBins(integer 2) ///
        MAXBins(integer 6) ///
        MINBinsize(real 0.05) ///
        MAXPrebins(integer 64) ///
        BOOTstrap(integer 200) ///
        SEED(integer 42) ///
        TARGETScore(real 600.0) ///
        TARGETOdds(real 50.0) ///
        PDO(real 20.0) ///
        HLGroups(integer 10) ///
        RHO(string) ///
        THReads(integer 0) ///
        BINary(string) ///
        EXPected(string) ///
        SAVing(string) ///
        GENscore(name) ///
        GENpd(name) ///
        QUIetly ///
    ]

    * Validate generated variable names before doing any work
    if "`genscore'" != "" {
        confirm new variable `genscore'
    }
    if "`genpd'" != "" {
        confirm new variable `genpd'
    }

    * Split depvar and indepvars; keep observations with missing features
    * (creditscore bins missing numeric features into a dedicated missing bin),
    * but exclude missing depvar values.
    gettoken depvar indepvars : varlist
    local n_indep : word count `indepvars'
    if `n_indep' < 1 {
        di as err "creditscore requires a binary dependent variable and at least one feature"
        exit 102
    }

    marksample touse, novarlist
    markout `touse' `depvar'

    quietly count if `touse'
    local n_sample = r(N)
    if `n_sample' == 0 {
        di as err "no observations with non-missing `depvar'"
        exit 2000
    }

    * Verify strictly binary 0/1 target with both goods and bads
    quietly count if `touse' & !inlist(`depvar', 0, 1)
    if r(N) > 0 {
        di as err "`depvar' must be strictly binary (0 or 1)"
        exit 450
    }
    quietly count if `touse' & `depvar' == 1
    if r(N) == 0 | r(N) == `n_sample' {
        di as err "`depvar' must contain both non-defaults (0) and defaults (1)"
        exit 459
    }

    * Locate the compiled Rust `creditscore` binary
    local adopath_file ""
    capture quietly findfile creditscore.ado
    if _rc == 0 {
        local adopath_file "`r(fn)'"
    }
    local env_bin : environment CREDITSCORE_BIN
    local env_cargo : environment CARGO_TARGET_DIR
    local env_path : environment PATH

    local bin_resolved ""
    mata: _cs_find_binary(`"`binary'"', `"`adopath_file'"', `"`env_bin'"', `"`env_cargo'"', `"`env_path'"')
    if `"`bin_resolved'"' == "" {
        di as err "could not locate compiled Rust `creditscore` binary"
        di as err "build with `cargo build --release`, set CREDITSCORE_BIN, or pass binary(path)"
        exit 601
    }

    * Export estimation sample to temporary CSV (empty cells for Stata missing `.`)
    * Note: append explicit extensions so `export delimited` never alters the path.
    tempfile tmpbase
    local tmpcsv  `"`tmpbase'.csv"'
    local tmpjson `"`tmpbase'.json"'
    local tmplog  `"`tmpbase'.log"'
    quietly export delimited `indepvars' `depvar' if `touse' using `"`tmpcsv'"', replace

    * Build CLI flags
    local cli_args `"estimate --input "`tmpcsv'" --target "`depvar'" --output "`tmpjson'""'
    local cli_args `"`cli_args' --lambda `lambda' --min-bins `minbins' --max-bins `maxbins'"'
    local cli_args `"`cli_args' --min-bin-size `minbinsize' --max-prebins `maxprebins'"'
    local cli_args `"`cli_args' --bootstrap-reps `bootstrap' --seed `seed'"'
    local cli_args `"`cli_args' --target-score `targetscore' --target-odds `targetodds' --pdo `pdo'"'
    local cli_args `"`cli_args' --hl-groups `hlgroups' --threads `threads'"'

    if `"`rho'"' != "" {
        confirm number `rho'
        local cli_args `"`cli_args' --rho `rho'"'
    }
    if `"`expected'"' != "" {
        confirm file `"`expected'"'
        local cli_args `"`cli_args' --expected "`expected'""'
    }

    * Invoke Rust binary via shell and capture stdout/stderr log
    if c(os) == "Windows" {
        quietly shell ""`bin_resolved'" `cli_args' > "`tmplog'" 2>&1"
    }
    else {
        quietly shell "`bin_resolved'" `cli_args' > "`tmplog'" 2>&1
    }

    * Verify JSON output exists and is non-empty; print CLI error log on failure
    capture confirm file `"`tmpjson'"'
    if _rc != 0 {
        di as err "creditscore CLI failed to produce output JSON:"
        capture noisily type `"`tmplog'"'
        capture erase `"`tmpcsv'"'
        capture erase `"`tmpjson'"'
        capture erase `"`tmplog'"'
        exit 198
    }

    if `"`saving'"' != "" {
        quietly copy `"`tmpjson'"' `"`saving'"', replace
    }

    * Prepare temporary matrices and score/PD variables if requested
    tempname bmat semat zmat pmat ivmat nbinmat hlmat btmat tblmat
    if "`genscore'" != "" {
        quietly generate double `genscore' = .
    }
    if "`genpd'" != "" {
        quietly generate double `genpd' = .
    }

    * Parse JSON in built-in Mata (zero external packages) and populate temp matrices/scalars
    local cs_ok "0"
    local cs_err ""
    mata: _cs_load_json( ///
        `"`tmpjson'"', ///
        "`indepvars'", ///
        "`touse'", ///
        "`bmat'", ///
        "`semat'", ///
        "`zmat'", ///
        "`pmat'", ///
        "`ivmat'", ///
        "`nbinmat'", ///
        "`hlmat'", ///
        "`btmat'", ///
        "`tblmat'", ///
        "`genscore'", ///
        "`genpd'" ///
    )

    * Always remove temporary files immediately after Mata ingestion
    capture erase `"`tmpcsv'"'
    capture erase `"`tmpjson'"'
    capture erase `"`tmplog'"'

    if "`cs_ok'" != "1" {
        di as err "failed parsing creditscore JSON output: `cs_err'"
        exit 198
    }

    * Label matrices cleanly (Stata convention: features first, _cons last)
    local bcols "`indepvars' _cons"
    matrix colnames `bmat' = `bcols'
    matrix rownames `bmat' = "`depvar'"
    matrix colnames `semat' = `bcols'
    matrix rownames `semat' = "se"
    matrix colnames `zmat' = `bcols'
    matrix rownames `zmat' = "z"
    matrix colnames `pmat' = `bcols'
    matrix rownames `pmat' = "pvalue"
    matrix colnames `ivmat' = `indepvars'
    matrix rownames `ivmat' = "iv"
    matrix colnames `nbinmat' = `indepvars'
    matrix rownames `nbinmat' = "n_bins"
    matrix colnames `tblmat' = `bcols'
    matrix rownames `tblmat' = b se z pvalue iv n_bins

    capture confirm matrix `hlmat'
    if _rc == 0 {
        matrix colnames `hlmat' = group count mean_prob obs_bads exp_bads chi2_contrib
    }
    capture confirm matrix `btmat'
    if _rc == 0 {
        matrix colnames `btmat' = n_obligors n_defaults forecast_pd observed_dr binom_p_upper vasicek_p_upper
    }

    * Post e() results (e(b), e(N), e(depvar), e(sample))
    local n_obs_val = scalar(_cs_n_obs)
    ereturn post `bmat', depname(`depvar') obs(`n_obs_val') esample(`touse')

    * Store e() matrices
    ereturn matrix se = `semat'
    ereturn matrix z = `zmat'
    ereturn matrix p_val = `pmat'
    ereturn matrix iv = `ivmat'
    ereturn matrix n_bins = `nbinmat'
    capture confirm matrix `hlmat'
    if _rc == 0 {
        ereturn matrix hl_table = `hlmat'
    }
    capture confirm matrix `btmat'
    if _rc == 0 {
        ereturn matrix backtest = `btmat'
    }
    tempname tbl_e
    matrix `tbl_e' = `tblmat'
    ereturn matrix table = `tbl_e'

    * Store comprehensive e() scalars
    ereturn scalar N_goods = scalar(_cs_n_goods)
    ereturn scalar N_bads = scalar(_cs_n_bads)
    ereturn scalar n_features = scalar(_cs_n_features)
    ereturn scalar default_rate = scalar(_cs_default_rate)
    ereturn scalar total_iv = scalar(_cs_total_iv)
    ereturn scalar ll = scalar(_cs_ll)
    ereturn scalar ll_0 = scalar(_cs_ll_0)
    ereturn scalar deviance = scalar(_cs_deviance)
    ereturn scalar deviance_0 = scalar(_cs_deviance_0)
    ereturn scalar lr_chi2 = scalar(_cs_lr_chi2)
    ereturn scalar lr_p = scalar(_cs_lr_p)
    ereturn scalar df_eff = scalar(_cs_df_eff)
    ereturn scalar aic = scalar(_cs_aic)
    ereturn scalar bic = scalar(_cs_bic)
    ereturn scalar r2_p = scalar(_cs_r2_p)
    ereturn scalar grad_norm_inf = scalar(_cs_grad_norm_inf)
    ereturn scalar n_iter = scalar(_cs_n_iter)
    ereturn scalar cg_iters = scalar(_cs_cg_iters)
    ereturn scalar converged = scalar(_cs_converged)
    ereturn scalar lambda = scalar(_cs_lambda)

    ereturn scalar target_score = scalar(_cs_target_score)
    ereturn scalar target_odds = scalar(_cs_target_odds)
    ereturn scalar pdo = scalar(_cs_pdo)
    ereturn scalar factor = scalar(_cs_factor)
    ereturn scalar offset = scalar(_cs_offset)
    ereturn scalar base_points = scalar(_cs_base_points)
    ereturn scalar base_points_rounded = scalar(_cs_base_points_rounded)
    ereturn scalar score_min = scalar(_cs_score_min)
    ereturn scalar score_max = scalar(_cs_score_max)
    ereturn scalar score_mean = scalar(_cs_score_mean)
    ereturn scalar score_sd = scalar(_cs_score_sd)

    ereturn scalar auroc = scalar(_cs_auroc)
    ereturn scalar gini = scalar(_cs_gini)
    if !missing(scalar(_cs_delong_se_auroc)) {
        ereturn scalar delong_se_auroc = scalar(_cs_delong_se_auroc)
        ereturn scalar delong_se_gini = scalar(_cs_delong_se_gini)
        ereturn scalar delong_ci_lb = scalar(_cs_delong_ci_lb)
        ereturn scalar delong_ci_ub = scalar(_cs_delong_ci_ub)
    }
    ereturn scalar ks = scalar(_cs_ks)
    ereturn scalar ks_threshold = scalar(_cs_ks_threshold)
    ereturn scalar ks_p_asymp = scalar(_cs_ks_p_asymp)
    ereturn scalar ks_p = scalar(_cs_ks_p_stephens)
    ereturn scalar hl_chi2 = scalar(_cs_hl_chi2)
    ereturn scalar hl_df = scalar(_cs_hl_df)
    ereturn scalar hl_p = scalar(_cs_hl_p)
    ereturn scalar brier = scalar(_cs_brier)
    ereturn scalar brier_h0 = scalar(_cs_brier_h0)
    ereturn scalar spiegelhalter_z = scalar(_cs_spieg_z)
    ereturn scalar spiegelhalter_p = scalar(_cs_spieg_p)
    if !missing(scalar(_cs_psi)) {
        ereturn scalar psi = scalar(_cs_psi)
        ereturn scalar psi_chi2 = scalar(_cs_psi_chi2)
        ereturn scalar psi_p = scalar(_cs_psi_p)
    }

    ereturn scalar backtest_forecast_pd = scalar(_cs_bt_fpd)
    ereturn scalar backtest_observed_dr = scalar(_cs_bt_odr)
    ereturn scalar backtest_chi2 = scalar(_cs_bt_chi2)
    ereturn scalar backtest_df = scalar(_cs_bt_df)
    ereturn scalar backtest_p = scalar(_cs_bt_p)

    if !missing(scalar(_cs_boot_auroc_lb)) {
        ereturn scalar boot_reps = scalar(_cs_boot_n_valid)
        ereturn scalar boot_auroc_se = scalar(_cs_boot_auroc_se)
        ereturn scalar boot_auroc_lb = scalar(_cs_boot_auroc_lb)
        ereturn scalar boot_auroc_ub = scalar(_cs_boot_auroc_ub)
        ereturn scalar boot_gini_lb = scalar(_cs_boot_gini_lb)
        ereturn scalar boot_gini_ub = scalar(_cs_boot_gini_ub)
        ereturn scalar boot_ks_lb = scalar(_cs_boot_ks_lb)
        ereturn scalar boot_ks_ub = scalar(_cs_boot_ks_ub)
        ereturn scalar boot_brier_lb = scalar(_cs_boot_brier_lb)
        ereturn scalar boot_brier_ub = scalar(_cs_boot_brier_ub)
    }

    ereturn scalar threads = scalar(_cs_threads)
    ereturn scalar elapsed_ms = scalar(_cs_elapsed_ms)

    * Store e() macros
    ereturn local cmd "creditscore"
    ereturn local depvar "`depvar'"
    ereturn local indepvars "`indepvars'"
    ereturn local version "`cs_version'"
    ereturn local psi_band "`cs_psi_band'"
    ereturn local binary `"`bin_resolved'"'
    ereturn local cmdline `"creditscore `0'"'

    * Mirror headline metrics + coefficient table into r() for convenience
    _creditscore_post_r `tblmat'

    * Clean up temporary global scalars created by Mata transfer
    foreach s in n_obs n_goods n_bads n_features default_rate total_iv ///
        ll ll_0 deviance deviance_0 lr_chi2 lr_p df_eff aic bic r2_p ///
        grad_norm_inf n_iter cg_iters converged lambda ///
        target_score target_odds pdo factor offset base_points base_points_rounded ///
        score_min score_max score_mean score_sd ///
        auroc gini delong_se_auroc delong_se_gini delong_ci_lb delong_ci_ub ///
        ks ks_threshold ks_p_asymp ks_p_stephens hl_chi2 hl_df hl_p ///
        brier brier_h0 spieg_z spieg_p psi psi_chi2 psi_p ///
        bt_fpd bt_odr bt_chi2 bt_df bt_p ///
        boot_n_valid boot_auroc_se boot_auroc_lb boot_auroc_ub ///
        boot_gini_lb boot_gini_ub boot_ks_lb boot_ks_ub ///
        boot_brier_lb boot_brier_ub threads elapsed_ms {
        capture scalar drop _cs_`s'
    }

    * Display formatted Stata output table unless quietly specified
    if "`quietly'" == "" {
        _creditscore_display
    }
end

program define _creditscore_post_r, rclass
    args tblmat
    return matrix table = `tblmat'
    return scalar N = e(N)
    return scalar N_goods = e(N_goods)
    return scalar N_bads = e(N_bads)
    return scalar default_rate = e(default_rate)
    return scalar total_iv = e(total_iv)
    return scalar ll = e(ll)
    return scalar r2_p = e(r2_p)
    return scalar aic = e(aic)
    return scalar bic = e(bic)
    return scalar auroc = e(auroc)
    return scalar gini = e(gini)
    if !missing(e(delong_se_auroc)) {
        return scalar delong_se_auroc = e(delong_se_auroc)
    }
    return scalar ks = e(ks)
    return scalar hl_chi2 = e(hl_chi2)
    return scalar hl_p = e(hl_p)
    return scalar brier = e(brier)
    if !missing(e(psi)) {
        return scalar psi = e(psi)
    }
    return scalar backtest_chi2 = e(backtest_chi2)
    return scalar backtest_p = e(backtest_p)
    return scalar base_points = e(base_points)
    return scalar elapsed_ms = e(elapsed_ms)
end

program define _creditscore_display
    di ""
    di as txt "Credit Risk Scorecard (Rust creditscore " as res "`e(version)'" as txt ")" ///
       _col(52) "Number of obs   = " as res %10.0fc e(N)
    di as txt "Optimal Monotonic WoE + L2 Newton-CG Logistic" ///
       _col(52) "Defaults (bads) = " as res %10.0fc e(N_bads)
    di as txt "L2 lambda = " as res %6.3f e(lambda) ///
       as txt "  |  Total IV = " as res %7.4f e(total_iv) ///
       _col(52) "McFadden R2     = " as res %10.4f e(r2_p)
    di as txt "Log likelihood = " as res %11.3f e(ll) ///
       _col(52) "AUROC           = " as res %10.5f e(auroc)
    di as txt "Gini = " as res %7.5f e(gini) ///
       as txt "  |  KS = " as res %7.5f e(ks) ///
       _col(52) "Brier score     = " as res %10.5f e(brier)
    di as txt "HL chi2(" as res e(hl_df) as txt ") = " as res %7.3f e(hl_chi2) ///
       as txt " (p = " as res %6.4f e(hl_p) as txt ")" ///
       _col(52) "Elapsed (ms)    = " as res %10.2f e(elapsed_ms)
    if !missing(e(psi)) {
        di as txt "PSI = " as res %7.5f e(psi) as txt " (`e(psi_band)')" ///
           _col(52) "Base PDO points = " as res %10.2f e(base_points)
    }
    if !missing(e(boot_auroc_lb)) {
        di as txt "Bootstrap 95% AUROC CI (B=" as res e(boot_reps) as txt "): [" ///
           as res %7.5f e(boot_auroc_lb) as txt ", " as res %7.5f e(boot_auroc_ub) as txt "]"
    }

    tempname b se z pv iv nb
    matrix `b' = e(b)
    matrix `se' = e(se)
    matrix `z' = e(z)
    matrix `pv' = e(p_val)
    matrix `iv' = e(iv)
    matrix `nb' = e(n_bins)

    local cols : colnames `b'
    local ncols : word count `cols'
    local nfeat = `ncols' - 1

    di ""
    di as txt "{hline 16}{c TT}{hline 58}"
    di as txt %15s abbrev("`e(depvar)'", 15) " {c |}" ///
       %10s "Coef." %10s "Std. Err." %9s "z" %10s "P>|z|" %11s "IV" %8s "Bins"
    di as txt "{hline 16}{c +}{hline 58}"

    forvalues j = 1/`ncols' {
        local cname : word `j' of `cols'
        local bj = `b'[1, `j']
        local sej = `se'[1, `j']
        local zj = `z'[1, `j']
        local pj = `pv'[1, `j']
        if `j' <= `nfeat' {
            local ivj = `iv'[1, `j']
            local nbj = `nb'[1, `j']
            di as txt %15s abbrev("`cname'", 15) " {c |}" ///
               as res %10.5f `bj' %10.5f `sej' %9.2f `zj' %10.4f `pj' ///
               %11.5f `ivj' %8.0f `nbj'
        }
        else {
            di as txt %15s "_cons" " {c |}" ///
               as res %10.5f `bj' %10.5f `sej' %9.2f `zj' %10.4f `pj'
        }
    }
    di as txt "{hline 16}{c BT}{hline 58}"
end

mata:
mata set matastrict on

string scalar _cs_parent_dir(string scalar p)
{
    real scalar n, i
    string scalar s, ch

    s = strtrim(p)
    n = strlen(s)
    while (n > 1 & (substr(s, n, 1) == "/" | substr(s, n, 1) == "\")) {
        n = n - 1
    }
    s = substr(s, 1, n)
    for (i = n; i >= 1; i--) {
        ch = substr(s, i, 1)
        if (ch == "/" | ch == "\") {
            if (i == 1) return(ch)
            return(substr(s, 1, i - 1))
        }
    }
    return(".")
}

string scalar _cs_join_path(string scalar a, string scalar b)
{
    string scalar sep
    if (a == "" | a == ".") return(b)
    sep = (c("os") == "Windows" ? "\" : "/")
    if (substr(a, strlen(a), 1) == "/" | substr(a, strlen(a), 1) == "\") {
        return(a + b)
    }
    return(a + sep + b)
}

void _cs_find_binary(
    string scalar user_bin,
    string scalar ado_file,
    string scalar env_bin,
    string scalar cargo_dir,
    string scalar path_env
)
{
    string rowvector names, profiles
    string scalar base_dir, cand, sep, dir
    string rowvector path_dirs
    real scalar i, j, k

    if (c("os") == "Windows") {
        names = ("creditscore.exe", "creditscore-cli.exe", "creditscore", "creditscore-cli")
        sep = ";"
    }
    else {
        names = ("creditscore", "creditscore-cli")
        sep = ":"
    }
    profiles = ("release", "debug")

    if (strtrim(user_bin) != "") {
        if (fileexists(user_bin)) {
            st_local("bin_resolved", user_bin)
        }
        return
    }

    if (strtrim(env_bin) != "") {
        if (fileexists(env_bin)) {
            st_local("bin_resolved", env_bin)
        }
        return
    }

    if (strtrim(cargo_dir) != "") {
        for (i = 1; i <= cols(profiles); i++) {
            for (j = 1; j <= cols(names); j++) {
                cand = _cs_join_path(_cs_join_path(cargo_dir, profiles[i]), names[j])
                if (fileexists(cand)) {
                    st_local("bin_resolved", cand)
                    return
                }
            }
        }
    }

    if (strtrim(ado_file) != "") {
        base_dir = _cs_parent_dir(_cs_parent_dir(_cs_parent_dir(ado_file)))
        for (i = 1; i <= cols(profiles); i++) {
            for (j = 1; j <= cols(names); j++) {
                cand = _cs_join_path(_cs_join_path(_cs_join_path(base_dir, "target"), profiles[i]), names[j])
                if (fileexists(cand)) {
                    st_local("bin_resolved", cand)
                    return
                }
            }
        }
    }

    base_dir = c("pwd")
    for (i = 1; i <= cols(profiles); i++) {
        for (j = 1; j <= cols(names); j++) {
            cand = _cs_join_path(_cs_join_path(_cs_join_path(base_dir, "target"), profiles[i]), names[j])
            if (fileexists(cand)) {
                st_local("bin_resolved", cand)
                return
            }
        }
    }

    if (strtrim(path_env) != "") {
        path_dirs = tokens(path_env, sep)
        for (k = 1; k <= cols(path_dirs); k++) {
            dir = path_dirs[k]
            if (dir == sep | strtrim(dir) == "") continue
            for (j = 1; j <= cols(names); j++) {
                cand = _cs_join_path(dir, names[j])
                if (fileexists(cand)) {
                    st_local("bin_resolved", cand)
                    return
                }
            }
        }
    }
}

string scalar _cs_read_file(string scalar path)
{
    real scalar fh
    string matrix chunk
    string scalar out

    fh = fopen(path, "r")
    out = ""
    while (1) {
        chunk = fread(fh, 65536)
        if (rows(chunk) == 0 | cols(chunk) == 0) break
        out = out + chunk[1, 1]
    }
    fclose(fh)
    return(out)
}

string colvector _cs_json_tokenize(string scalar text)
{
    real scalar n, i, start, cap, count
    string scalar ch, nxt
    string colvector toks

    n = strlen(text)
    cap = 512
    toks = J(cap, 1, "")
    count = 0
    i = 1

    while (i <= n) {
        ch = substr(text, i, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            i = i + 1
            continue
        }
        if (count >= cap) {
            cap = cap * 2
            toks = toks \ J(cap - rows(toks), 1, "")
        }
        if (ch == "{" | ch == "}" | ch == "[" | ch == "]" | ch == ":" | ch == ",") {
            count = count + 1
            toks[count] = ch
            i = i + 1
            continue
        }
        if (ch == `"""') {
            start = i
            i = i + 1
            while (i <= n) {
                nxt = substr(text, i, 1)
                if (nxt == "\") {
                    i = i + 2
                }
                else if (nxt == `"""') {
                    i = i + 1
                    break
                }
                else {
                    i = i + 1
                }
            }
            count = count + 1
            toks[count] = substr(text, start, i - start)
            continue
        }
        start = i
        while (i <= n) {
            nxt = substr(text, i, 1)
            if (nxt == " " | nxt == char(9) | nxt == char(10) | nxt == char(13) | ///
                nxt == "," | nxt == "}" | nxt == "]" | nxt == ":") {
                break
            }
            i = i + 1
        }
        count = count + 1
        toks[count] = substr(text, start, i - start)
    }

    if (count == 0) return(J(0, 1, ""))
    return(toks[1::count])
}

string scalar _cs_unescape_str(string scalar tok)
{
    real scalar n, i
    string scalar inner, out, ch, nxt

    if (tok == "null") return("")
    n = strlen(tok)
    if (n < 2) return(tok)
    inner = substr(tok, 2, n - 2)
    if (strpos(inner, "\") == 0) return(inner)

    out = ""
    i = 1
    n = strlen(inner)
    while (i <= n) {
        ch = substr(inner, i, 1)
        if (ch == "\" & i < n) {
            nxt = substr(inner, i + 1, 1)
            if (nxt == "n") out = out + char(10)
            else if (nxt == "r") out = out + char(13)
            else if (nxt == "t") out = out + char(9)
            else out = out + nxt
            i = i + 2
        }
        else {
            out = out + ch
            i = i + 1
        }
    }
    return(out)
}

real scalar _cs_read_num(string colvector toks, real scalar pos)
{
    string scalar t
    t = toks[pos]
    pos = pos + 1
    if (t == "null") return(.)
    return(strtoreal(t))
}

real scalar _cs_read_bool(string colvector toks, real scalar pos)
{
    string scalar t
    t = toks[pos]
    pos = pos + 1
    if (t == "true") return(1)
    if (t == "false") return(0)
    return(.)
}

string scalar _cs_read_str(string colvector toks, real scalar pos)
{
    string scalar t
    t = toks[pos]
    pos = pos + 1
    return(_cs_unescape_str(t))
}

void _cs_json_skip(string colvector toks, real scalar pos)
{
    string scalar t
    real scalar depth

    t = toks[pos]
    if (t != "{" & t != "[") {
        pos = pos + 1
        return
    }
    depth = 0
    while (pos <= rows(toks)) {
        t = toks[pos]
        if (t == "{" | t == "[") depth = depth + 1
        else if (t == "}" | t == "]") depth = depth - 1
        pos = pos + 1
        if (depth == 0) return
    }
}

real rowvector _cs_read_num_array(string colvector toks, real scalar pos)
{
    real rowvector out
    real scalar v

    if (toks[pos] == "null") {
        pos = pos + 1
        return(J(1, 0, .))
    }
    pos = pos + 1
    out = J(1, 0, .)
    if (toks[pos] == "]") {
        pos = pos + 1
        return(out)
    }
    while (pos <= rows(toks)) {
        v = _cs_read_num(toks, pos)
        out = (out, v)
        if (toks[pos] == ",") {
            pos = pos + 1
        }
        else if (toks[pos] == "]") {
            pos = pos + 1
            break
        }
        else {
            _error(3498, "malformed JSON numeric array")
        }
    }
    return(out)
}

real scalar _cs_locate_bin(real rowvector cuts, real scalar v)
{
    real scalar k, idx
    idx = 1
    for (k = 1; k <= cols(cuts); k++) {
        if (v > cuts[k]) idx = idx + 1
    }
    return(idx)
}

void _cs_load_json(
    string scalar json_path,
    string scalar indepvars_str,
    string scalar touse_var,
    string scalar bmat_name,
    string scalar semat_name,
    string scalar zmat_name,
    string scalar pmat_name,
    string scalar ivmat_name,
    string scalar nbinmat_name,
    string scalar hlmat_name,
    string scalar btmat_name,
    string scalar tblmat_name,
    string scalar genscore_var,
    string scalar genpd_var
)
{
    string scalar text, key, subkey, subkey2, version_str, psi_band_str
    string colvector toks
    real scalar pos, n_toks
    real scalar n_obs, n_features, n_goods, n_bads, default_rate, threads, elapsed_ms, total_iv
    real scalar intercept, ll, ll_0, deviance, deviance_0, lr_chi2, lr_p, df_eff
    real scalar aic, bic, r2_p, grad_inf, n_iter, cg_iters, converged, lambda_val
    real scalar target_score, target_odds, pdo_val, factor_val, offset_val
    real scalar base_pts, base_pts_rnd, sc_min, sc_max, sc_mean, sc_sd
    real scalar auroc, gini, dl_se_auc, dl_se_gini, dl_ci_lo, dl_ci_hi
    real scalar ks, ks_thr, ks_p_asymp, ks_p_steph, hl_chi2, hl_df, hl_p
    real scalar brier, brier_h0, spieg_z, spieg_p, psi_val, psi_chi2, psi_p
    real scalar bt_fpd, bt_odr, bt_chi2, bt_df, bt_p
    real scalar boot_n_valid, boot_auroc_se, boot_auroc_lb, boot_auroc_ub
    real scalar boot_gini_lb, boot_gini_ub, boot_ks_lb, boot_ks_ub, boot_brier_lb, boot_brier_ub
    real rowvector coefs, ses, zs, pvs, ivs, nbins
    real matrix hl_mat, bt_mat, tbl_mat
    real rowvector b_ord, se_ord, z_ord, pv_ord
    real scalar p, j, i, n_rows
    real scalar b_grp, b_cnt, b_mp, b_ob, b_eb, b_c2
    real scalar g_n, g_d, g_fpd, g_odr, g_bp, g_vp
    real scalar feat_iv, feat_nbins, bin_exact_pts, has_miss, miss_exact_pts, feat_idx
    real rowvector feat_cuts, feat_pts
    transmorphic cuts_map, pts_map
    real rowvector all_miss_pts, all_has_miss
    real matrix X_data
    real colvector sc_vec, pd_vec
    string rowvector indep_names
    real scalar v, bidx, s_val, eta_val

    text = _cs_read_file(json_path)
    toks = _cs_json_tokenize(text)
    n_toks = rows(toks)
    if (n_toks < 2 | toks[1] != "{") {
        st_local("cs_err", "JSON root is not an object")
        return
    }

    /* Initialize scalars to Stata missing */
    version_str = ""
    psi_band_str = ""
    n_obs = .; n_features = .; n_goods = .; n_bads = .; default_rate = .
    threads = .; elapsed_ms = .; total_iv = .
    intercept = .; ll = .; ll_0 = .; deviance = .; deviance_0 = .; lr_chi2 = .; lr_p = .; df_eff = .
    aic = .; bic = .; r2_p = .; grad_inf = .; n_iter = .; cg_iters = .; converged = .; lambda_val = .
    target_score = .; target_odds = .; pdo_val = .; factor_val = .; offset_val = .
    base_pts = .; base_pts_rnd = .; sc_min = .; sc_max = .; sc_mean = .; sc_sd = .
    auroc = .; gini = .; dl_se_auc = .; dl_se_gini = .; dl_ci_lo = .; dl_ci_hi = .
    ks = .; ks_thr = .; ks_p_asymp = .; ks_p_steph = .; hl_chi2 = .; hl_df = .; hl_p = .
    brier = .; brier_h0 = .; spieg_z = .; spieg_p = .; psi_val = .; psi_chi2 = .; psi_p = .
    bt_fpd = .; bt_odr = .; bt_chi2 = .; bt_df = .; bt_p = .
    boot_n_valid = .; boot_auroc_se = .; boot_auroc_lb = .; boot_auroc_ub = .
    boot_gini_lb = .; boot_gini_ub = .; boot_ks_lb = .; boot_ks_ub = .; boot_brier_lb = .; boot_brier_ub = .

    coefs = J(1, 0, .); ses = J(1, 0, .); zs = J(1, 0, .); pvs = J(1, 0, .)
    ivs = J(1, 0, .); nbins = J(1, 0, .)
    hl_mat = J(0, 6, .); bt_mat = J(0, 6, .)

    cuts_map = asarray_create("real", 1)
    pts_map = asarray_create("real", 1)
    all_miss_pts = J(1, 0, .)
    all_has_miss = J(1, 0, 0)
    feat_idx = 0

    pos = 2
    while (pos <= n_toks & toks[pos] != "}") {
        key = _cs_read_str(toks, pos)
        pos = pos + 1 /* skip ':' */

        if (key == "version") version_str = _cs_read_str(toks, pos)
        else if (key == "n_obs") n_obs = _cs_read_num(toks, pos)
        else if (key == "n_features") n_features = _cs_read_num(toks, pos)
        else if (key == "n_goods") n_goods = _cs_read_num(toks, pos)
        else if (key == "n_bads") n_bads = _cs_read_num(toks, pos)
        else if (key == "observed_default_rate") default_rate = _cs_read_num(toks, pos)
        else if (key == "threads") threads = _cs_read_num(toks, pos)
        else if (key == "elapsed_ms") elapsed_ms = _cs_read_num(toks, pos)
        else if (key == "total_iv_sum") total_iv = _cs_read_num(toks, pos)
        else if (key == "binning") {
            pos = pos + 1 /* skip '[' */
            while (pos <= n_toks & toks[pos] != "]") {
                pos = pos + 1 /* skip '{' */
                feat_iv = .; feat_nbins = .
                feat_cuts = J(1, 0, .)
                feat_pts = J(1, 0, .)
                has_miss = 0; miss_exact_pts = 0
                while (pos <= n_toks & toks[pos] != "}") {
                    subkey = _cs_read_str(toks, pos)
                    pos = pos + 1 /* skip ':' */
                    if (subkey == "total_iv") feat_iv = _cs_read_num(toks, pos)
                    else if (subkey == "n_bins") feat_nbins = _cs_read_num(toks, pos)
                    else if (subkey == "cutpoints") feat_cuts = _cs_read_num_array(toks, pos)
                    else if (subkey == "bins") {
                        pos = pos + 1 /* skip '[' */
                        while (pos <= n_toks & toks[pos] != "]") {
                            pos = pos + 1 /* skip '{' */
                            bin_exact_pts = 0
                            while (pos <= n_toks & toks[pos] != "}") {
                                subkey2 = _cs_read_str(toks, pos)
                                pos = pos + 1
                                if (subkey2 == "exact_points") bin_exact_pts = _cs_read_num(toks, pos)
                                else _cs_json_skip(toks, pos)
                                if (toks[pos] == ",") pos = pos + 1
                            }
                            pos = pos + 1 /* skip '}' */
                            feat_pts = (feat_pts, bin_exact_pts)
                            if (toks[pos] == ",") pos = pos + 1
                        }
                        pos = pos + 1 /* skip ']' */
                    }
                    else if (subkey == "missing_bin") {
                        if (toks[pos] == "null") {
                            pos = pos + 1
                        }
                        else {
                            has_miss = 1
                            pos = pos + 1 /* skip '{' */
                            while (pos <= n_toks & toks[pos] != "}") {
                                subkey2 = _cs_read_str(toks, pos)
                                pos = pos + 1
                                if (subkey2 == "exact_points") miss_exact_pts = _cs_read_num(toks, pos)
                                else _cs_json_skip(toks, pos)
                                if (toks[pos] == ",") pos = pos + 1
                            }
                            pos = pos + 1 /* skip '}' */
                        }
                    }
                    else {
                        _cs_json_skip(toks, pos)
                    }
                    if (toks[pos] == ",") pos = pos + 1
                }
                pos = pos + 1 /* skip '}' */
                feat_idx = feat_idx + 1
                ivs = (ivs, feat_iv)
                nbins = (nbins, feat_nbins)
                asarray(cuts_map, feat_idx, feat_cuts)
                asarray(pts_map, feat_idx, feat_pts)
                all_has_miss = (all_has_miss, has_miss)
                all_miss_pts = (all_miss_pts, miss_exact_pts)
                if (toks[pos] == ",") pos = pos + 1
            }
            pos = pos + 1 /* skip ']' */
        }
        else if (key == "logistic") {
            pos = pos + 1 /* skip '{' */
            while (pos <= n_toks & toks[pos] != "}") {
                subkey = _cs_read_str(toks, pos)
                pos = pos + 1
                if (subkey == "intercept") intercept = _cs_read_num(toks, pos)
                else if (subkey == "coefficients") coefs = _cs_read_num_array(toks, pos)
                else if (subkey == "std_errors") ses = _cs_read_num_array(toks, pos)
                else if (subkey == "z_stats") zs = _cs_read_num_array(toks, pos)
                else if (subkey == "p_values") pvs = _cs_read_num_array(toks, pos)
                else if (subkey == "log_likelihood") ll = _cs_read_num(toks, pos)
                else if (subkey == "null_log_likelihood") ll_0 = _cs_read_num(toks, pos)
                else if (subkey == "deviance") deviance = _cs_read_num(toks, pos)
                else if (subkey == "null_deviance") deviance_0 = _cs_read_num(toks, pos)
                else if (subkey == "lr_stat") lr_chi2 = _cs_read_num(toks, pos)
                else if (subkey == "lr_p_value") lr_p = _cs_read_num(toks, pos)
                else if (subkey == "effective_df") df_eff = _cs_read_num(toks, pos)
                else if (subkey == "aic") aic = _cs_read_num(toks, pos)
                else if (subkey == "bic") bic = _cs_read_num(toks, pos)
                else if (subkey == "mcfadden_r2") r2_p = _cs_read_num(toks, pos)
                else if (subkey == "grad_norm_inf") grad_inf = _cs_read_num(toks, pos)
                else if (subkey == "n_iter") n_iter = _cs_read_num(toks, pos)
                else if (subkey == "cg_iters_total") cg_iters = _cs_read_num(toks, pos)
                else if (subkey == "converged") converged = _cs_read_bool(toks, pos)
                else if (subkey == "l2_lambda") lambda_val = _cs_read_num(toks, pos)
                else _cs_json_skip(toks, pos)
                if (toks[pos] == ",") pos = pos + 1
            }
            pos = pos + 1 /* skip '}' */
        }
        else if (key == "scorecard") {
            pos = pos + 1 /* skip '{' */
            while (pos <= n_toks & toks[pos] != "}") {
                subkey = _cs_read_str(toks, pos)
                pos = pos + 1
                if (subkey == "target_score") target_score = _cs_read_num(toks, pos)
                else if (subkey == "target_odds") target_odds = _cs_read_num(toks, pos)
                else if (subkey == "pdo") pdo_val = _cs_read_num(toks, pos)
                else if (subkey == "factor") factor_val = _cs_read_num(toks, pos)
                else if (subkey == "offset") offset_val = _cs_read_num(toks, pos)
                else if (subkey == "base_points_exact") base_pts = _cs_read_num(toks, pos)
                else if (subkey == "base_points_rounded") base_pts_rnd = _cs_read_num(toks, pos)
                else if (subkey == "score_summary") {
                    pos = pos + 1
                    while (pos <= n_toks & toks[pos] != "}") {
                        subkey2 = _cs_read_str(toks, pos)
                        pos = pos + 1
                        if (subkey2 == "min") sc_min = _cs_read_num(toks, pos)
                        else if (subkey2 == "max") sc_max = _cs_read_num(toks, pos)
                        else if (subkey2 == "mean") sc_mean = _cs_read_num(toks, pos)
                        else if (subkey2 == "std") sc_sd = _cs_read_num(toks, pos)
                        else _cs_json_skip(toks, pos)
                        if (toks[pos] == ",") pos = pos + 1
                    }
                    pos = pos + 1
                }
                else _cs_json_skip(toks, pos)
                if (toks[pos] == ",") pos = pos + 1
            }
            pos = pos + 1
        }
        else if (key == "validation") {
            pos = pos + 1 /* skip '{' */
            while (pos <= n_toks & toks[pos] != "}") {
                subkey = _cs_read_str(toks, pos)
                pos = pos + 1
                if (subkey == "auroc") auroc = _cs_read_num(toks, pos)
                else if (subkey == "gini") gini = _cs_read_num(toks, pos)
                else if (subkey == "delong_se_auroc") dl_se_auc = _cs_read_num(toks, pos)
                else if (subkey == "delong_se_gini") dl_se_gini = _cs_read_num(toks, pos)
                else if (subkey == "delong_ci_lower") dl_ci_lo = _cs_read_num(toks, pos)
                else if (subkey == "delong_ci_upper") dl_ci_hi = _cs_read_num(toks, pos)
                else if (subkey == "ks") ks = _cs_read_num(toks, pos)
                else if (subkey == "ks_threshold") ks_thr = _cs_read_num(toks, pos)
                else if (subkey == "ks_p_value_asymptotic") ks_p_asymp = _cs_read_num(toks, pos)
                else if (subkey == "ks_p_value_stephens") ks_p_steph = _cs_read_num(toks, pos)
                else if (subkey == "hosmer_lemeshow_chi2") hl_chi2 = _cs_read_num(toks, pos)
                else if (subkey == "hosmer_lemeshow_df") hl_df = _cs_read_num(toks, pos)
                else if (subkey == "hosmer_lemeshow_p_value") hl_p = _cs_read_num(toks, pos)
                else if (subkey == "brier_score") brier = _cs_read_num(toks, pos)
                else if (subkey == "expected_brier_under_h0") brier_h0 = _cs_read_num(toks, pos)
                else if (subkey == "spiegelhalter_z") spieg_z = _cs_read_num(toks, pos)
                else if (subkey == "spiegelhalter_p_value") spieg_p = _cs_read_num(toks, pos)
                else if (subkey == "hosmer_lemeshow_bins") {
                    pos = pos + 1 /* skip '[' */
                    while (pos <= n_toks & toks[pos] != "]") {
                        pos = pos + 1 /* skip '{' */
                        b_grp = .; b_cnt = .; b_mp = .; b_ob = .; b_eb = .; b_c2 = .
                        while (pos <= n_toks & toks[pos] != "}") {
                            subkey2 = _cs_read_str(toks, pos)
                            pos = pos + 1
                            if (subkey2 == "group") b_grp = _cs_read_num(toks, pos)
                            else if (subkey2 == "count") b_cnt = _cs_read_num(toks, pos)
                            else if (subkey2 == "mean_prob") b_mp = _cs_read_num(toks, pos)
                            else if (subkey2 == "observed_bads") b_ob = _cs_read_num(toks, pos)
                            else if (subkey2 == "expected_bads") b_eb = _cs_read_num(toks, pos)
                            else if (subkey2 == "chi2_contribution") b_c2 = _cs_read_num(toks, pos)
                            else _cs_json_skip(toks, pos)
                            if (toks[pos] == ",") pos = pos + 1
                        }
                        pos = pos + 1 /* skip '}' */
                        hl_mat = hl_mat \ (b_grp, b_cnt, b_mp, b_ob, b_eb, b_c2)
                        if (toks[pos] == ",") pos = pos + 1
                    }
                    pos = pos + 1 /* skip ']' */
                }
                else if (subkey == "psi") {
                    if (toks[pos] == "null") {
                        pos = pos + 1
                    }
                    else {
                        pos = pos + 1 /* skip '{' */
                        while (pos <= n_toks & toks[pos] != "}") {
                            subkey2 = _cs_read_str(toks, pos)
                            pos = pos + 1
                            if (subkey2 == "psi") psi_val = _cs_read_num(toks, pos)
                            else if (subkey2 == "band") psi_band_str = _cs_read_str(toks, pos)
                            else if (subkey2 == "chi2_stat") psi_chi2 = _cs_read_num(toks, pos)
                            else if (subkey2 == "p_value") psi_p = _cs_read_num(toks, pos)
                            else _cs_json_skip(toks, pos)
                            if (toks[pos] == ",") pos = pos + 1
                        }
                        pos = pos + 1
                    }
                }
                else _cs_json_skip(toks, pos)
                if (toks[pos] == ",") pos = pos + 1
            }
            pos = pos + 1
        }
        else if (key == "backtest") {
            pos = pos + 1 /* skip '{' */
            while (pos <= n_toks & toks[pos] != "}") {
                subkey = _cs_read_str(toks, pos)
                pos = pos + 1
                if (subkey == "portfolio_forecast_pd") bt_fpd = _cs_read_num(toks, pos)
                else if (subkey == "portfolio_observed_dr") bt_odr = _cs_read_num(toks, pos)
                else if (subkey == "aggregate_chi2") bt_chi2 = _cs_read_num(toks, pos)
                else if (subkey == "aggregate_df") bt_df = _cs_read_num(toks, pos)
                else if (subkey == "aggregate_p_value") bt_p = _cs_read_num(toks, pos)
                else if (subkey == "grades") {
                    pos = pos + 1 /* skip '[' */
                    while (pos <= n_toks & toks[pos] != "]") {
                        pos = pos + 1 /* skip '{' */
                        g_n = .; g_d = .; g_fpd = .; g_odr = .; g_bp = .; g_vp = .
                        while (pos <= n_toks & toks[pos] != "}") {
                            subkey2 = _cs_read_str(toks, pos)
                            pos = pos + 1
                            if (subkey2 == "n_obligors") g_n = _cs_read_num(toks, pos)
                            else if (subkey2 == "n_defaults") g_d = _cs_read_num(toks, pos)
                            else if (subkey2 == "forecast_pd") g_fpd = _cs_read_num(toks, pos)
                            else if (subkey2 == "observed_dr") g_odr = _cs_read_num(toks, pos)
                            else if (subkey2 == "binomial_p_upper") g_bp = _cs_read_num(toks, pos)
                            else if (subkey2 == "vasicek_p_exact_upper") g_vp = _cs_read_num(toks, pos)
                            else _cs_json_skip(toks, pos)
                            if (toks[pos] == ",") pos = pos + 1
                        }
                        pos = pos + 1 /* skip '}' */
                        bt_mat = bt_mat \ (g_n, g_d, g_fpd, g_odr, g_bp, g_vp)
                        if (toks[pos] == ",") pos = pos + 1
                    }
                    pos = pos + 1 /* skip ']' */
                }
                else _cs_json_skip(toks, pos)
                if (toks[pos] == ",") pos = pos + 1
            }
            pos = pos + 1
        }
        else if (key == "bootstrap") {
            if (toks[pos] == "null") {
                pos = pos + 1
            }
            else {
                pos = pos + 1 /* skip '{' */
                while (pos <= n_toks & toks[pos] != "}") {
                    subkey = _cs_read_str(toks, pos)
                    pos = pos + 1
                    if (subkey == "n_valid") boot_n_valid = _cs_read_num(toks, pos)
                    else if (subkey == "auroc" | subkey == "gini" | subkey == "ks" | subkey == "brier") {
                        pos = pos + 1 /* skip '{' */
                        while (pos <= n_toks & toks[pos] != "}") {
                            subkey2 = _cs_read_str(toks, pos)
                            pos = pos + 1
                            if (subkey == "auroc" & subkey2 == "bootstrap_se") boot_auroc_se = _cs_read_num(toks, pos)
                            else if (subkey == "auroc" & subkey2 == "ci_lower") boot_auroc_lb = _cs_read_num(toks, pos)
                            else if (subkey == "auroc" & subkey2 == "ci_upper") boot_auroc_ub = _cs_read_num(toks, pos)
                            else if (subkey == "gini" & subkey2 == "ci_lower") boot_gini_lb = _cs_read_num(toks, pos)
                            else if (subkey == "gini" & subkey2 == "ci_upper") boot_gini_ub = _cs_read_num(toks, pos)
                            else if (subkey == "ks" & subkey2 == "ci_lower") boot_ks_lb = _cs_read_num(toks, pos)
                            else if (subkey == "ks" & subkey2 == "ci_upper") boot_ks_ub = _cs_read_num(toks, pos)
                            else if (subkey == "brier" & subkey2 == "ci_lower") boot_brier_lb = _cs_read_num(toks, pos)
                            else if (subkey == "brier" & subkey2 == "ci_upper") boot_brier_ub = _cs_read_num(toks, pos)
                            else _cs_json_skip(toks, pos)
                            if (toks[pos] == ",") pos = pos + 1
                        }
                        pos = pos + 1
                    }
                    else _cs_json_skip(toks, pos)
                    if (toks[pos] == ",") pos = pos + 1
                }
                pos = pos + 1
            }
        }
        else {
            _cs_json_skip(toks, pos)
        }
        if (pos <= n_toks & toks[pos] == ",") pos = pos + 1
    }

    p = cols(coefs)
    if (p == 0 | cols(ses) != p + 1) {
        st_local("cs_err", "unexpected logistic coefficient/SE dimensions in JSON")
        return
    }

    /* Reorder to Stata convention: features first (1..p), _cons last (p+1) */
    b_ord = (coefs, intercept)
    se_ord = (ses[1, 2..(p + 1)], ses[1, 1])
    z_ord = (zs[1, 2..(p + 1)], zs[1, 1])
    pv_ord = (pvs[1, 2..(p + 1)], pvs[1, 1])

    tbl_mat = b_ord \ se_ord \ z_ord \ pv_ord \ (ivs, .) \ (nbins, .)

    st_matrix(bmat_name, b_ord)
    st_matrix(semat_name, se_ord)
    st_matrix(zmat_name, z_ord)
    st_matrix(pmat_name, pv_ord)
    st_matrix(ivmat_name, ivs)
    st_matrix(nbinmat_name, nbins)
    if (rows(hl_mat) > 0) st_matrix(hlmat_name, hl_mat)
    if (rows(bt_mat) > 0) st_matrix(btmat_name, bt_mat)
    st_matrix(tblmat_name, tbl_mat)

    st_numscalar("_cs_n_obs", n_obs)
    st_numscalar("_cs_n_goods", n_goods)
    st_numscalar("_cs_n_bads", n_bads)
    st_numscalar("_cs_n_features", n_features)
    st_numscalar("_cs_default_rate", default_rate)
    st_numscalar("_cs_total_iv", total_iv)
    st_numscalar("_cs_ll", ll)
    st_numscalar("_cs_ll_0", ll_0)
    st_numscalar("_cs_deviance", deviance)
    st_numscalar("_cs_deviance_0", deviance_0)
    st_numscalar("_cs_lr_chi2", lr_chi2)
    st_numscalar("_cs_lr_p", lr_p)
    st_numscalar("_cs_df_eff", df_eff)
    st_numscalar("_cs_aic", aic)
    st_numscalar("_cs_bic", bic)
    st_numscalar("_cs_r2_p", r2_p)
    st_numscalar("_cs_grad_norm_inf", grad_inf)
    st_numscalar("_cs_n_iter", n_iter)
    st_numscalar("_cs_cg_iters", cg_iters)
    st_numscalar("_cs_converged", converged)
    st_numscalar("_cs_lambda", lambda_val)

    st_numscalar("_cs_target_score", target_score)
    st_numscalar("_cs_target_odds", target_odds)
    st_numscalar("_cs_pdo", pdo_val)
    st_numscalar("_cs_factor", factor_val)
    st_numscalar("_cs_offset", offset_val)
    st_numscalar("_cs_base_points", base_pts)
    st_numscalar("_cs_base_points_rounded", base_pts_rnd)
    st_numscalar("_cs_score_min", sc_min)
    st_numscalar("_cs_score_max", sc_max)
    st_numscalar("_cs_score_mean", sc_mean)
    st_numscalar("_cs_score_sd", sc_sd)

    st_numscalar("_cs_auroc", auroc)
    st_numscalar("_cs_gini", gini)
    st_numscalar("_cs_delong_se_auroc", dl_se_auc)
    st_numscalar("_cs_delong_se_gini", dl_se_gini)
    st_numscalar("_cs_delong_ci_lb", dl_ci_lo)
    st_numscalar("_cs_delong_ci_ub", dl_ci_hi)
    st_numscalar("_cs_ks", ks)
    st_numscalar("_cs_ks_threshold", ks_thr)
    st_numscalar("_cs_ks_p_asymp", ks_p_asymp)
    st_numscalar("_cs_ks_p_stephens", ks_p_steph)
    st_numscalar("_cs_hl_chi2", hl_chi2)
    st_numscalar("_cs_hl_df", hl_df)
    st_numscalar("_cs_hl_p", hl_p)
    st_numscalar("_cs_brier", brier)
    st_numscalar("_cs_brier_h0", brier_h0)
    st_numscalar("_cs_spieg_z", spieg_z)
    st_numscalar("_cs_spieg_p", spieg_p)
    st_numscalar("_cs_psi", psi_val)
    st_numscalar("_cs_psi_chi2", psi_chi2)
    st_numscalar("_cs_psi_p", psi_p)

    st_numscalar("_cs_bt_fpd", bt_fpd)
    st_numscalar("_cs_bt_odr", bt_odr)
    st_numscalar("_cs_bt_chi2", bt_chi2)
    st_numscalar("_cs_bt_df", bt_df)
    st_numscalar("_cs_bt_p", bt_p)

    st_numscalar("_cs_boot_n_valid", boot_n_valid)
    st_numscalar("_cs_boot_auroc_se", boot_auroc_se)
    st_numscalar("_cs_boot_auroc_lb", boot_auroc_lb)
    st_numscalar("_cs_boot_auroc_ub", boot_auroc_ub)
    st_numscalar("_cs_boot_gini_lb", boot_gini_lb)
    st_numscalar("_cs_boot_gini_ub", boot_gini_ub)
    st_numscalar("_cs_boot_ks_lb", boot_ks_lb)
    st_numscalar("_cs_boot_ks_ub", boot_ks_ub)
    st_numscalar("_cs_boot_brier_lb", boot_brier_lb)
    st_numscalar("_cs_boot_brier_ub", boot_brier_ub)

    st_numscalar("_cs_threads", threads)
    st_numscalar("_cs_elapsed_ms", elapsed_ms)

    st_local("cs_version", version_str)
    st_local("cs_psi_band", psi_band_str)

    /* Optional in-sample PDO score & calibrated PD variable generation */
    if (genscore_var != "" | genpd_var != "") {
        indep_names = tokens(indepvars_str)
        X_data = st_data(., indep_names, touse_var)
        n_rows = rows(X_data)
        sc_vec = J(n_rows, 1, base_pts)
        for (i = 1; i <= n_rows; i++) {
            s_val = base_pts
            for (j = 1; j <= p; j++) {
                v = X_data[i, j]
                if (missing(v)) {
                    if (all_has_miss[j]) {
                        s_val = s_val + all_miss_pts[j]
                    }
                }
                else {
                    feat_cuts = asarray(cuts_map, j)
                    feat_pts = asarray(pts_map, j)
                    bidx = _cs_locate_bin(feat_cuts, v)
                    s_val = s_val + feat_pts[bidx]
                }
            }
            sc_vec[i] = s_val
        }
        if (genscore_var != "") {
            st_store(., genscore_var, touse_var, sc_vec)
        }
        if (genpd_var != "") {
            pd_vec = J(n_rows, 1, .)
            for (i = 1; i <= n_rows; i++) {
                eta_val = (offset_val - sc_vec[i]) / factor_val
                if (eta_val >= 0) {
                    pd_vec[i] = 1 / (1 + exp(-eta_val))
                }
                else {
                    pd_vec[i] = exp(eta_val) / (1 + exp(eta_val))
                }
            }
            st_store(., genpd_var, touse_var, pd_vec)
        }
    }

    st_local("cs_ok", "1")
}

end
