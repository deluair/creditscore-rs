# Empirical Real-Data Replication Results (`creditscore-rs`)

**Generated:** `2026-12-29 17:28 UTC` by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) invoking the compiled pure-Rust `creditscore` CLI binary (`v0.1.0`, zero external crate dependencies).  
**Rule compliance:** Every observation, ratio, coefficient, standard error, calibration diagnostic, Basel Vasicek traffic light, and wall-clock timing below is computed live from real US federal regulatory microdata. Zero synthetic or fabricated observations appear anywhere in this report.

---

## 1. Agency Provenance & Dataset Audit

| Provenance Field | Verified Value |
|---|---|
| Primary Agency / Authority | Federal Financial Institutions Examination Council (FFIEC) & Federal Deposit Insurance Corporation (FDIC) |
| Regulatory Filing Series | Consolidated Reports of Condition and Income (FFIEC 031 / 041 / 051 Call Reports) |
| Local Fleet Source File | `$REAL_DATA_DIR/fdic_call_reports_real.csv` (`2,369,602` bytes / `2.26 MiB`) |
| Raw File Row Count | `20,000` quarterly bank filings (`17` columns) |
| Vintage / Reporting Span | `2006-06-30` through `2026-03-31` (`80` quarterly report dates) |
| Cross-Sectional Scope | `500` unique FDIC-insured institutions (`IDRSSD` `3,448,180`–`6,095,071`, `502` FDIC certificates) across `48` US states/territories |
| Schedule RC-N NPL Coverage | `7,833` filings (`2017-03-31` through `2026-03-31`, `100.0%` populated in that window) |
| Regulatory Missingness (CBLR) | `total_rbc_ratio_pct` missing in `0` filings before `2020-01-01` vs. `1,476 / 5,126` (`28.79%`) in `2020Q1–2026Q1` after the Community Bank Leverage Ratio (CBLR, EGRRCPA §201) opt-in took effect |
| Flow Accounting Verification | Schedule RI income/expense fields (`net_income`, `interest_income`, `interest_expense`) are calendar year-to-date (YTD) flows (verified via `Q1:Q2:Q3:Q4` median NI/Assets scaling `0.13%:0.27%:0.41%:0.52%`) and are annualized by `4, 2, 4/3, 1` respectively |

- Note on `$REAL_DATA_DIR/sba_status_real.csv`: contains only `11` program-by-status aggregate rows (`1,400,048` resolved SBA 7(a) loans, `220,688` charge-offs, `15.7629%` default rate; already documented in [`docs/DATA_PROVENANCE.md`](DATA_PROVENANCE.md) for synthetic benchmark calibration). For **true institution-level empirical microdata**, `fdic_call_reports_real.csv` is the directly relevant public credit-risk panel in `$REAL_DATA_DIR`.

**Sample Frame Transparency:** Because the fleet Call Reports slice spans `IDRSSD` `3,448,180`–`6,095,071`, it represents a panel of 500 post-2005 / newer-charter FDIC-insured commercial and savings institutions (ranging from small community banks to large regional failures/acquisitions). Its five largest institutions by peak assets in the extract are:
- **FIRST REPUBLIC BANK** (CA): peak assets `$232.94B` (`$232,944,161K`) as of `2023-03-31`
- **CIT BANK, NATIONAL ASSOCIATION** (CA): peak assets `$56.74B` (`$56,740,359K`) as of `2020-06-30`
- **BANKUNITED, NATIONAL ASSOCIATION** (FL): peak assets `$37.10B` (`$37,095,206K`) as of `2023-03-31`
- **JPMORGAN BANK AND TRUST COMPANY, NATIONAL ASSOCIATION** (CA): peak assets `$25.97B` (`$25,973,008K`) as of `2011-03-31`
- **AMERIPRISE BANK, FSB** (MN): peak assets `$25.51B` (`$25,514,060K`) as of `2026-03-31`

### Real Empirical Distress & NPL Dynamics by Origin Year

| Origin Year | Study 1 Pairs ($N$) | 1Y-Ahead Financial Distress ($D$, Rate) | Missing `total_rbc_ratio_pct` (CBLR) | Study 2 RC-N Pairs ($N$) | 1Y-Ahead NPL $\ge 2\%$ ($D$, Rate) |
|---:|---:|---:|---:|---:|---:|
| 2006 | 109 | 98 (`89.91%`) | 0 | — | — (pre-RC-N extract) |
| 2007 | 686 | 603 (`87.90%`) | 0 | — | — (pre-RC-N extract) |
| 2008 | 1,178 | 940 (`79.80%`) | 0 | — | — (pre-RC-N extract) |
| 2009 | 1,315 | 709 (`53.92%`) | 0 | — | — (pre-RC-N extract) |
| 2010 | 1,308 | 407 (`31.12%`) | 0 | — | — (pre-RC-N extract) |
| 2011 | 1,289 | 282 (`21.88%`) | 0 | — | — (pre-RC-N extract) |
| 2012 | 1,284 | 207 (`16.12%`) | 0 | — | — (pre-RC-N extract) |
| 2013 | 1,208 | 170 (`14.07%`) | 0 | — | — (pre-RC-N extract) |
| 2014 | 1,126 | 132 (`11.72%`) | 0 | — | — (pre-RC-N extract) |
| 2015 | 1,042 | 119 (`11.42%`) | 0 | — | — (pre-RC-N extract) |
| 2016 | 963 | 98 (`10.18%`) | 0 | — | — (pre-RC-N extract) |
| 2017 | 858 | 76 (`8.86%`) | 0 | 820 | 52 (`6.34%`) |
| 2018 | 799 | 71 (`8.89%`) | 0 | 759 | 44 (`5.80%`) |
| 2019 | 772 | 144 (`18.65%`) | 0 | 723 | 36 (`4.98%`) |
| 2020 | 771 | 137 (`17.77%`) | 176 | 722 | 25 (`3.46%`) |
| 2021 | 758 | 125 (`16.49%`) | 184 | 701 | 28 (`3.99%`) |
| 2022 | 777 | 138 (`17.76%`) | 211 | 709 | 39 (`5.50%`) |
| 2023 | 799 | 152 (`19.02%`) | 253 | 721 | 82 (`11.37%`) |
| 2024 | 790 | 151 (`19.11%`) | 261 | 701 | 103 (`14.69%`) |
| 2025 | 196 | 31 (`15.82%`) | 66 | 172 | 26 (`15.12%`) |

Two macroeconomic credit cycles are directly visible in the raw regulatory filings:
1. **2006–2009 Global Financial Crisis (GFC) de novo / community bank wave:** 1-year-ahead financial distress peaks at `79.8%–89.9%` for `2006–2008` origin filings before declining monotonically to `8.86%–8.89%` in `2017–2018`.
2. **2022–2025 Monetary Tightening & CRE Credit Cycle:** In the Schedule RC-N lending panel, 1-year-ahead severe loan impairment (`NPL / Net Loans >= 2.0%`) falls to `3.46%` during `2020` pandemic liquidity support, then quadruples to `11.37%` (`2023`), `14.69%` (`2024`), and `15.12%` (`2025Q1` predicting `2026Q1`).

---

## 2. Empirical Study 1: CAMELS 1-Year-Ahead Bank Financial Distress Scorecard (`2006Q2–2025Q1`)

- **Sample:** All 1-year-ahead matched bank-quarter pairs $(t \to t+4Q)$ with positive total assets at $t$ and $t+4Q$: **`N = 18,028`** filings (`13,238` non-distressed, **`4,790` distressed**, observed distress rate **`26.57%`**).
- **Target ($y_{i,t+4Q} = 1$):** Bank reports a 1-year-ahead operating loss (`net_income < 0`) OR breaches regulatory capital buffers (`tier1_leverage_ratio_pct < 8.0%` or reported `total_rbc_ratio_pct < 10.0%`) four quarters ahead.
- **Predictors:** 9 strictly predetermined CAMELS financial ratios observed at quarter $t$ (zero lookahead). Real regulatory `NaN` values (`total_rbc_ratio_pct` for CBLR-electing banks since 2020Q1; `loans_to_deposits_pct` for non-deposit trust/specialty banks) are retained and scored natively by `creditscore-rs`'s dedicated missing-value WoE bin.
- **CLI Configuration:** `creditscore estimate --lambda 1.0 --min-bins 2 --max-bins 6 --min-bin-size 0.05 --bootstrap-reps 200 --seed 42 --target-score 600 --target-odds 50 --pdo 20 --hl-groups 10`.

### 2.1 Headline Diagnostics & Pure-Rust Performance

| Diagnostic | Observed Real Value | Notes |
|---|---:|---|
| Sample Size ($N$ / Events / Rate) | `18,028` / `4,790` / `26.57%` | 500 FDIC banks, 2006Q2–2025Q1 origin |
| Total Information Value ($\sum \text{IV}_j$) | `7.6661` | Across 9 monotonic WoE features |
| Logistic Intercept $\hat{\beta}_0$ (SE) | `-1.0024` (`0.0239`) | Converged in `15` Newton / `55` CG iters ($\|g\|_\infty = 1.85e-13$) |
| Log-Likelihood / Null LL | `-6049.68` / `-10437.00` | LR $\chi^2 = 8774.64$, $p = 0.00e+00$ |
| McFadden Pseudo-$R^2$ / AIC / BIC | `0.4204` / `12119.3` / `12196.9` | Effective df = `9.956` |
| AUROC (DeLong SE) | **`0.8947`** (`0.0029`) | DeLong 95% CI: `[0.8891, 0.9004]` |
| 95% Stratified Bootstrap AUROC CI (`B=200`) | `[0.8887, 0.8994]` | Bootstrap SE = `0.0029` |
| Gini (Accuracy Ratio) | **`0.7895`** | DeLong SE = `0.0058` |
| Kolmogorov-Smirnov (KS) | **`0.6444`** | Stephens $p = 0.00e+00$ at PD threshold `0.2888` |
| Brier Score (Spiegelhalter $z$, $p$) | `0.10047` (`+0.596`, `0.5511`) | Expected Brier under $H_0$: `0.09955` |
| Hosmer-Lemeshow $\chi^2_{8}$ ($p$-value) | `29.167` (`0.0003`) | Equal-count risk deciles |
| 50/50 Chronological Split PSI | `0.8339` (`SignificantShift`) | Captures structural shift from GFC (`2006–2013`) to post-GFC (`2014–2025`) |
| PDO Scorecard Range (Base Pts) | `[353.1, 587.0]` (mean `528.6`, base `516`) | Anchor `600` at `50:1` Good:Bad odds, `PDO = 20` |
| Pure-Rust CLI Wall Time (`18`T) | **`24.30 ms`** total | I/O `2.78 ms`, Bin `1.06 ms`, Logit `15.99 ms`, Boot200 `2.65 ms` |

### 2.2 Optimal Monotonic WoE/IV & L2 Logistic Coefficients

| Feature | Economic Meaning | Monotonic Trend | Bins | Total IV | Logistic $\hat{\beta}$ | SE | $z$-stat | $p$-value | Missing Obs (WoE / Pts) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `tier1_leverage_ratio_pct` | Tier 1 Leverage Ratio (%) | Decreasing | 4 | `0.9480` | `+0.0665` | `0.1003` | `+0.66` | `0.5072` | `0` |
| `total_rbc_ratio_pct` | Total Risk-Based Capital Ratio (%) | Decreasing | 4 | `0.7743` | `+0.0045` | `0.0548` | `+0.08` | `0.9350` | `1,151` (`+0.2860` / `+0` pts) |
| `equity_to_assets_pct` | Total Equity / Total Assets (%) | Decreasing | 4 | `0.9050` | `-0.1459` | `0.1026` | `-1.42` | `0.1552` | `0` |
| `annualized_roa_pct` | Annualized ROA (%) | Increasing | 6 | `2.7609` | `-0.8844` | `0.0177` | `-50.04` | `0.00e+00` | `0` |
| `annualized_nim_pct` | Annualized Net Interest Margin / Assets (%) | Increasing | 6 | `0.6541` | `-0.2266` | `0.0344` | `-6.59` | `4.53e-11` | `0` |
| `funding_cost_to_assets_pct` | Annualized Interest Expense / Assets (%) | Decreasing | 5 | `0.1356` | `-0.5614` | `0.0654` | `-8.58` | `9.49e-18` | `0` |
| `loans_to_assets_pct` | Net Loans / Total Assets (%) | Increasing | 6 | `0.3754` | `-0.0078` | `0.0689` | `-0.11` | `0.9099` | `0` |
| `loans_to_deposits_pct` | Net Loans / Total Deposits (%) | Increasing | 6 | `0.1556` | `-0.8953` | `0.0953` | `-9.39` | `5.75e-21` | `646` (`+0.0779` / `+2` pts) |
| `log_total_assets` | Log Total Assets (ln $ thousands) | Increasing | 6 | `0.9572` | `-0.1260` | `0.0321` | `-3.92` | `8.71e-05` | `0` |

**Economic & Informative-Missingness Audit (`total_rbc_ratio_pct` — De Novo J-Curve & CBLR Opt-In):** Two real institutional features emerge directly from the Call Report microdata:
1. *De novo capital J-curve & capital-ratio collinearity:* In the 2006–2025 full panel, newly chartered banks enter with very high startup risk-based capital (`total_rbc_ratio_pct > 29.75%`, Bin 4) while incurring initial operating losses (`64.26%` distress rate). Because `annualized_roa_pct` (`IV = 2.7609`, $z = -50.04$) captures startup unprofitability directly and `tier1_leverage_ratio_pct`, `total_rbc_ratio_pct`, and `equity_to_assets_pct` are collinear capital ratios, multivariate `total_rbc_ratio_pct` shrinks near zero in Study 1 ($\hat{\beta} = +0.0045$, $p = 0.9350$) while remaining statistically significant in the mature post-2017 Study 2 panel ($\hat{\beta} = -0.6017$, $p = 0.0214$).
2. *Native CBLR missing-bin scoring:* Qualifying community banks electing the federal Community Bank Leverage Ratio (CBLR) exemption starting in 2020Q1 have `NaN` for `total_rbc_ratio_pct` (`1,151` bank-quarters in Study 1; `1,078` in Study 2) and exhibit a lower 1-year-ahead financial distress rate (`21.37%` vs. `26.57%` portfolio average, `WoE = +0.2860`). Retaining `NaN` in `creditscore-rs`'s dedicated missing-value bin preserves this real regulatory selection signal without imputation bias.

#### Detailed PDO Bin Schedule: `total_rbc_ratio_pct` (Showing Native CBLR Missing-Bin Scoring)

| Bin | Interval | Obs ($N_k$) | Goods | Bads | Event Rate | WoE | IV Contrib | Exact Pts | Rounded Pts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `(-inf, 19.3531]` | 10,813 | 9,088 | 1,725 | `15.95%` | `+0.6452` | `0.2106` | `-0.08` | `+0` |
| 2 | `(19.3531, 22.7207]` | 1,582 | 1,241 | 341 | `21.55%` | `+0.2752` | `0.0062` | `-0.04` | `+0` |
| 3 | `(22.7207, 29.7548]` | 1,320 | 874 | 446 | `33.79%` | `-0.3438` | `0.0093` | `+0.04` | `+0` |
| 4 | `(29.7548, +inf)` | 3,162 | 1,130 | 2,032 | `64.26%` | `-1.6034` | `0.5433` | `+0.21` | `+0` |
| Missing | `NaN` (CBLR opt-in / unreported) | 1,151 | 905 | 246 | `21.37%` | `+0.2860` | `0.0049` | `-0.04` | `+0` |

#### Detailed PDO Bin Schedule: `annualized_roa_pct` (Strongest CAMELS Predictor)

| Bin | Interval | Obs ($N_k$) | Goods | Bads | Event Rate | WoE | IV Contrib | Exact Pts | Rounded Pts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `(-inf, -4.5673]` | 1,127 | 67 | 1,060 | `94.06%` | `-3.7779` | `0.8169` | `-96.40` | `-96` |
| 2 | `(-4.5673, -2.2280]` | 1,409 | 179 | 1,230 | `87.30%` | `-2.9439` | `0.7162` | `-75.12` | `-75` |
| 3 | `(-2.2280, -0.9244]` | 1,408 | 509 | 899 | `63.85%` | `-1.5854` | `0.2366` | `-40.46` | `-40` |
| 4 | `(-0.9244, 0.1702]` | 2,254 | 1,578 | 676 | `29.99%` | `-0.1688` | `0.0037` | `-4.31` | `-4` |
| 5 | `(0.1702, 0.8764]` | 6,478 | 5,818 | 660 | `10.19%` | `+1.1599` | `0.3500` | `+29.60` | `+30` |
| 6 | `(0.8764, +inf)` | 5,352 | 5,087 | 265 | `4.95%` | `+1.9382` | `0.6376` | `+49.46` | `+49` |

### 2.3 Basel II/III Decile PD Backtest (Binomial vs. Correlated Vasicek Corporate IRB)

| Risk Decile | Obligors ($N_g$) | Observed Events ($D_g$) | Forecast PD | Observed DR | 95% Clopper-Pearson CI | Basel $\rho(PD)$ | Binomial $p_{\text{upper}}$ (Zone) | Vasicek $p_{\text{exact}}$ (Zone) |
|---|---:|---:|---:|---:|---|---:|---|---|
| `D01` | 1,802 | 41 | `3.37%` | `2.28%` | `[1.64%, 3.07%]` | `0.1423` | `0.9973` (Green) | `0.5280` (Green) |
| `D02` | 1,803 | 64 | `4.23%` | `3.55%` | `[2.74%, 4.51%]` | `0.1345` | `0.9350` (Green) | `0.4546` (Green) |
| `D03` | 1,803 | 85 | `6.15%` | `4.71%` | `[3.78%, 5.80%]` | `0.1255` | `0.9964` (Green) | `0.5278` (Green) |
| `D04` | 1,803 | 130 | `6.97%` | `7.21%` | `[6.06%, 8.50%]` | `0.1237` | `0.3578` (Green) | `0.3788` (Green) |
| `D05` | 1,803 | 165 | `8.33%` | `9.15%` | `[7.86%, 10.58%]` | `0.1219` | `0.1110` (Green) | `0.3510` (Green) |
| `D06` | 1,802 | 203 | `10.75%` | `11.27%` | `[9.84%, 12.82%]` | `0.1206` | `0.2483` (Green) | `0.3852` (Green) |
| `D07` | 1,803 | 407 | `19.56%` | `22.57%` | `[20.66%, 24.57%]` | `0.1200` | `0.0008` (Red) | `0.3329` (Green) |
| `D08` | 1,803 | 694 | `38.62%` | `38.49%` | `[36.24%, 40.78%]` | `0.1200` | `0.5530` (Green) | `0.4838` (Green) |
| `D09` | 1,803 | 1,324 | `74.63%` | `73.43%` | `[71.33%, 75.46%]` | `0.1200` | `0.8834` (Green) | `0.5871` (Green) |
| `D10` | 1,803 | 1,677 | `93.08%` | `93.01%` | `[91.74%, 94.15%]` | `0.1200` | `0.5664` (Green) | `0.6111` (Green) |

---

## 3. Empirical Study 2: Schedule RC-N 1-Year-Ahead Severe NPL Impairment Scorecard (`2017Q1–2025Q1`)

- **Sample:** All 1-year-ahead matched lending-bank quarters $(t \to t+4Q)$ where Schedule RC-N nonaccrual and 90+ days past-due loans are reported at both $t$ and $t+4Q$ with positive net loans: **`N = 6,028`** filings (`5,593` performing, **`435` impaired**, observed severe NPL rate **`7.22%`**).
- **Target ($y_{i,t+4Q} = 1$):** Nonperforming Loan ratio $(\text{Nonaccrual}_{t+4Q} + \text{PastDue90+}_{t+4Q}) / \text{Net Loans}_{t+4Q} \ge 2.0\%$.
- **Predictors:** Current NPL ratio (`current_npl_ratio_pct`) plus all 9 predetermined CAMELS ratios (`10` features total).

### 3.1 Headline Diagnostics & Pure-Rust Performance

| Diagnostic | Observed Real Value | Notes |
|---|---:|---|
| Sample Size ($N$ / Impaired / Rate) | `6,028` / `435` / `7.22%` | Schedule RC-N panel, 2017Q1–2025Q1 origin |
| Total Information Value ($\sum \text{IV}_j$) | `3.4918` | Driven by asset-quality persistence (`current_npl_ratio_pct`) + capital/funding |
| Logistic Intercept $\hat{\beta}_0$ (SE) | `-2.5153` (`0.0671`) | Converged in `11` Newton / `35` CG iters ($\|g\|_\infty = 2.18e-13$) |
| Log-Likelihood / Null LL | `-978.21` / `-1562.45` | LR $\chi^2 = 1168.48$, $p = 9.04e-245$ |
| McFadden Pseudo-$R^2$ / AIC / BIC | `0.3739` / `1977.0` / `2046.0` | Effective df = `10.293` |
| AUROC (DeLong SE) | **`0.8907`** (`0.0093`) | DeLong 95% CI: `[0.8725, 0.9090]` |
| 95% Stratified Bootstrap AUROC CI (`B=200`) | `[0.8697, 0.9090]` | Bootstrap SE = `0.0093` |
| Gini (Accuracy Ratio) | **`0.7815`** | DeLong SE = `0.0186` |
| Kolmogorov-Smirnov (KS) | **`0.6503`** | Stephens $p = 1.47e-150$ at PD threshold `0.0846` |
| Brier Score (Spiegelhalter $z$, $p$) | `0.04371` (`-0.053`, `0.9574`) | Expected Brier under $H_0$: `0.04381` |
| Hosmer-Lemeshow $\chi^2_{8}$ ($p$-value) | `19.412` (`0.0128`) | Equal-count risk deciles |
| 50/50 Chronological Split PSI | `0.1067` (`ModerateShift`) | Captures 2022–2025 rate-hike shift in funding costs & credit quality |
| PDO Scorecard Range (Base Pts) | `[406.0, 662.1]` (mean `590.1`, base `560`) | Anchor `600` at `50:1` Good:Bad odds, `PDO = 20` |
| Pure-Rust CLI Wall Time (`18`T) | **`14.09 ms`** total | I/O `1.23 ms`, Bin `0.55 ms`, Logit `9.79 ms`, Boot200 `1.28 ms` |

### 3.2 Optimal Monotonic WoE/IV & L2 Logistic Coefficients

| Feature | Economic Meaning | Monotonic Trend | Bins | Total IV | Logistic $\hat{\beta}$ | SE | $z$-stat | $p$-value | Missing Obs (WoE / Pts) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `current_npl_ratio_pct` | Current NPL / Net Loans (%) | Decreasing | 6 | `2.3430` | `-0.9263` | `0.0368` | `-25.19` | `4.90e-140` | `0` |
| `tier1_leverage_ratio_pct` | Tier 1 Leverage Ratio (%) | Decreasing | 4 | `0.0476` | `-0.0796` | `0.4630` | `-0.17` | `0.8634` | `0` |
| `total_rbc_ratio_pct` | Total Risk-Based Capital Ratio (%) | Decreasing | 4 | `0.0886` | `-0.6017` | `0.2615` | `-2.30` | `0.0214` | `1,078` (`-0.3380` / `-6` pts) |
| `equity_to_assets_pct` | Total Equity / Total Assets (%) | Decreasing | 3 | `0.0544` | `-0.1943` | `0.3908` | `-0.50` | `0.6190` | `0` |
| `annualized_roa_pct` | Annualized ROA (%) | Decreasing | 3 | `0.1105` | `-0.8265` | `0.1856` | `-4.45` | `8.46e-06` | `0` |
| `annualized_nim_pct` | Annualized Net Interest Margin / Assets (%) | Decreasing | 6 | `0.0856` | `-0.5995` | `0.2130` | `-2.81` | `0.0049` | `0` |
| `funding_cost_to_assets_pct` | Annualized Interest Expense / Assets (%) | Decreasing | 6 | `0.4093` | `-0.8565` | `0.1020` | `-8.40` | `4.42e-17` | `0` |
| `loans_to_assets_pct` | Net Loans / Total Assets (%) | Increasing | 5 | `0.1530` | `-0.9768` | `0.1997` | `-4.89` | `1.00e-06` | `0` |
| `loans_to_deposits_pct` | Net Loans / Total Deposits (%) | Increasing | 4 | `0.0478` | `+0.1081` | `0.3408` | `+0.32` | `0.7511` | `0` |
| `log_total_assets` | Log Total Assets (ln $ thousands) | Decreasing | 4 | `0.1520` | `-0.4633` | `0.1551` | `-2.99` | `0.0028` | `0` |

#### Detailed PDO Bin Schedule: `current_npl_ratio_pct`

| Bin | Interval | Obs ($N_k$) | Goods | Bads | Event Rate | WoE | IV Contrib | Exact Pts | Rounded Pts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `(-inf, 0.1125]` | 2,920 | 2,873 | 47 | `1.61%` | `+1.5590` | `0.6324` | `+41.67` | `+42` |
| 2 | `(0.1125, 0.2010]` | 471 | 462 | 9 | `1.91%` | `+1.3844` | `0.0857` | `+37.00` | `+37` |
| 3 | `(0.2010, 0.5913]` | 1,036 | 1,008 | 28 | `2.70%` | `+1.0296` | `0.1193` | `+27.52` | `+28` |
| 4 | `(0.5913, 1.0753]` | 660 | 621 | 39 | `5.91%` | `+0.2138` | `0.0046` | `+5.72` | `+6` |
| 5 | `(1.0753, 1.9832]` | 565 | 473 | 92 | `16.28%` | `-0.9166` | `0.1163` | `-24.50` | `-24` |
| 6 | `(1.9832, +inf)` | 376 | 156 | 220 | `58.51%` | `-2.8977` | `1.3847` | `-77.45` | `-77` |

### 3.3 Basel II/III Decile PD Backtest (Binomial vs. Correlated Vasicek Corporate IRB)

| Risk Decile | Obligors ($N_g$) | Observed Events ($D_g$) | Forecast PD | Observed DR | 95% Clopper-Pearson CI | Basel $\rho(PD)$ | Binomial $p_{\text{upper}}$ (Zone) | Vasicek $p_{\text{exact}}$ (Zone) |
|---|---:|---:|---:|---:|---|---:|---|---|
| `D01` | 602 | 1 | `0.55%` | `0.17%` | `[0.00%, 0.92%]` | `0.2111` | `0.9640` (Green) | `0.6357` (Green) |
| `D02` | 603 | 9 | `0.81%` | `1.49%` | `[0.68%, 2.81%]` | `0.2001` | `0.0598` (Green) | `0.1684` (Green) |
| `D03` | 603 | 6 | `1.01%` | `1.00%` | `[0.37%, 2.15%]` | `0.1924` | `0.5690` (Green) | `0.3275` (Green) |
| `D04` | 603 | 3 | `1.29%` | `0.50%` | `[0.10%, 1.45%]` | `0.1831` | `0.9839` (Green) | `0.6225` (Green) |
| `D05` | 603 | 12 | `1.66%` | `1.99%` | `[1.03%, 3.45%]` | `0.1723` | `0.3042` (Green) | `0.2837` (Green) |
| `D06` | 602 | 13 | `2.15%` | `2.16%` | `[1.15%, 3.66%]` | `0.1610` | `0.5287` (Green) | `0.3500` (Green) |
| `D07` | 603 | 20 | `3.01%` | `3.32%` | `[2.04%, 5.08%]` | `0.1466` | `0.3627` (Green) | `0.3294` (Green) |
| `D08` | 603 | 32 | `4.80%` | `5.31%` | `[3.66%, 7.41%]` | `0.1309` | `0.3049` (Green) | `0.3405` (Green) |
| `D09` | 603 | 40 | `10.19%` | `6.63%` | `[4.78%, 8.92%]` | `0.1207` | `0.9991` (Green) | `0.6579` (Green) |
| `D10` | 603 | 299 | `46.68%` | `49.59%` | `[45.52%, 53.65%]` | `0.1200` | `0.0823` (Green) | `0.4188` (Green) |

---

## 4. Strict Out-of-Time (OOT) Regime-Shift Validation & Population Stability (PSI)

To test real-world temporal stability across distinct US monetary and banking regimes, each scorecard is estimated exclusively on the earlier development period using `creditscore estimate` and evaluated forward on the subsequent out-of-time period. Out-of-time PSI is computed directly by the Rust binary via `creditscore estimate --input <oot.csv> --expected <dev.csv>` (measuring score-distribution shift between the development baseline and OOT cohort). Forward-scoring fidelity is independently verified against the Rust binary on the development sample (max AUROC abs diff: Study 1 `0.00e+00`, Study 2 `0.00e+00`).

| Empirical Study | Dev Window ($N$, Events, Rate) | OOT Window ($N$, Events, Rate) | Dev AUROC (Rust) | OOT AUROC (Forward) | OOT Gini | OOT KS | OOT Mean Pred PD vs. Obs DR | Rust CLI OOT-vs-Dev PSI (Band) |
|---|---|---|---:|---:|---:|---:|---|---:|
| **Study 1: CAMELS Distress** | `2006Q2–2017Q4` (`12,366`, `3,841`, `31.06%`) | `2018Q1–2025Q1` (`5,662`, `949`, `16.76%`) | `0.9071` | **`0.8164`** | `0.6328` | `0.5168` | `17.01%` vs. `16.76%` | `0.4926` (`SignificantShift`) |
| **Study 2: Severe NPL $\ge 2\%$** | `2017Q1–2021Q4` (`3,725`, `185`, `4.97%`) | `2022Q1–2025Q1` (`2,303`, `250`, `10.86%`) | `0.9029` | **`0.8118`** | `0.6236` | `0.5231` | `5.31%` vs. `10.86%` | `0.0476` (`Stable`) |

### Key Econometric Takeaways from OOT Validation
1. **Strong rank-order persistence across regime shifts:** Even when crossing from the 2006–2017 GFC cycle into 2018–2025 (Study 1), or from zero-rate/COVID stimulus into the 2022–2025 Fed tightening cycle (Study 2), both pure-Rust WoE scorecards maintain strong out-of-time discrimination (`OOT AUROC = 0.8164` in Study 1; `0.8118` in Study 2).
2. **Covariate shift vs. macroeconomic concept drift (why PSI alone is insufficient for Basel IRB):** Comparing Study 1 and Study 2 reveals a classic credit-risk governance asymmetry:
   - In **Study 1**, the score distribution shifts sharply (`PSI = 0.4926`, `SignificantShift`) as banks mature past the 2006–2012 GFC/de novo era (strong covariate shift in $P(X)$), yet the conditional distress relationship $P(Y \mid X)$ remains well-calibrated (`OOT Mean Pred PD = 17.01%` vs. `Obs DR = 16.76%`).
   - In **Study 2**, the score distribution barely moves (`PSI = 0.0476`, `Stable`), passing standard PSI monitoring — yet the 2022–2025 monetary tightening cycle induces severe systematic concept drift in $P(Y \mid X)$, pushing realized NPL impairment (`10.86%`) to more than double the predicted PD (`5.31%`). This demonstrates directly on real FDIC filings why Basel IRB validation requires pairing PSI monitoring with Vasicek correlated PD backtesting and periodic Point-in-Time (PiT) intercept recalibration.

---

## 5. Reproduction Instructions & Git Hygiene

```bash
# 1. Build the zero-dependency pure-Rust release binary
cargo build --release --bin creditscore

# 2. Run the real-data FDIC Call Reports empirical replication (reads $REAL_DATA_DIR)
python3 examples/real_data_analysis.py

# 3. Verify all local CI gates (zero .github/workflows, fmt, clippy -D warnings, release tests)
bash scripts/verify.sh
```

All derived empirical CSV slices (`benchmarks/data/fdic_*.csv`) are written inside `benchmarks/data/` and excluded from version control via `.gitignore` (`benchmarks/data/*.csv`), ensuring zero large CSV artifacts are ever committed to Git.
