#!/usr/bin/env python3
"""Deterministic credit risk dataset generator for creditscore-rs benchmarks.

Calibrates portfolio default rate, loan size distributions, and SBA guarantee
shares against the real US SBA 7(a) aggregated status summary in
`$REAL_DATA_DIR/sba_status_real.csv` (derived from `sba_status.parquet` on b1),
then deterministically generates two loan-level CSV datasets (fixed seed = 42):

  - benchmarks/data/parity.csv : N = 10,000, p = 15 features + binary `default`
  - benchmarks/data/scale.csv  : N = 250,000, p = 15 features + binary `default`

Outputs metadata to benchmarks/data/dataset_meta.json.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

SEED = 42
PARITY_N = 10_000
SCALE_N = 250_000

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"

FEATURE_NAMES = [
    "log_gross_approval",
    "sba_guarantee_ratio",
    "term_months",
    "fico_sbss_score",
    "dscr_ratio",
    "dti_ratio",
    "ltv_ratio",
    "credit_utilization",
    "business_age_years",
    "log_employees",
    "cash_to_debt_ratio",
    "profit_margin",
    "prior_delinq_score",
    "local_unemp_rate",
    "interest_spread_bps",
]

# Standardized true logistic slopes (sign matches credit risk economics & SBA 7(a) patterns).
TRUE_BETAS = np.array(
    [
        -0.30,  # log_gross_approval: larger loans default less in SBA 7(a) ($265k PIF vs $174k CHGOFF)
        -0.08,  # sba_guarantee_ratio: PIF 73.9% vs CHGOFF 72.6%
        -0.15,  # term_months: longer secured terms slightly lower default hazard
        -0.65,  # fico_sbss_score: strongest protective credit score signal
        -0.48,  # dscr_ratio: cash flow coverage
        0.38,   # dti_ratio: leverage burden
        0.32,   # ltv_ratio: collateral stretch
        0.34,   # credit_utilization: revolving stress
        -0.28,  # business_age_years: seasoning
        -0.18,  # log_employees: firm scale
        -0.26,  # cash_to_debt_ratio: liquidity cushion
        -0.24,  # profit_margin: profitability
        0.30,   # prior_delinq_score: historical delinquency intensity
        0.16,   # local_unemp_rate: macro-regional stress
        0.22,   # interest_spread_bps: risk-based pricing spread
    ],
    dtype=np.float64,
)


def resolve_real_sba_csv() -> Path:
    candidates = []
    env_dir = os.environ.get("REAL_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "sba_status_real.csv")
    candidates.append(Path("/Volumes/T7/rust-econ-fleet/real_data/sba_status_real.csv"))
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate sba_status_real.csv; checked: "
        + ", ".join(str(c) for c in candidates)
    )


def load_sba_7a_calibration(sba_csv: Path) -> dict[str, float]:
    """Read real SBA 7(a) PIF and CHGOFF aggregates from sba_status_real.csv."""
    rows: dict[str, dict[str, float]] = {}
    with sba_csv.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["program"].strip() != "7(a)":
                continue
            status = row["loan_status"].strip().replace(" ", "")
            rows[status] = {
                "n_loans": float(row["n_loans"]),
                "gross_approval_usd": float(row["gross_approval_usd"]),
                "sba_guaranteed_usd": float(row["sba_guaranteed_usd"]),
                "gross_charge_off_usd": float(row["gross_charge_off_usd"]),
            }

    if "PIF" not in rows or "CHGOFF" not in rows:
        raise ValueError(f"Expected 7(a) PIF and CHGOFF rows in {sba_csv}")

    pif = rows["PIF"]
    chgoff = rows["CHGOFF"]
    n_pif = int(pif["n_loans"])
    n_chgoff = int(chgoff["n_loans"])
    n_resolved = n_pif + n_chgoff
    default_rate = n_chgoff / n_resolved

    avg_loan_pif = pif["gross_approval_usd"] / pif["n_loans"]
    avg_loan_chgoff = chgoff["gross_approval_usd"] / chgoff["n_loans"]
    avg_loan_all = (pif["gross_approval_usd"] + chgoff["gross_approval_usd"]) / n_resolved

    guar_pif = pif["sba_guaranteed_usd"] / pif["gross_approval_usd"]
    guar_chgoff = chgoff["sba_guaranteed_usd"] / chgoff["gross_approval_usd"]
    guar_all = (
        pif["sba_guaranteed_usd"] + chgoff["sba_guaranteed_usd"]
    ) / (pif["gross_approval_usd"] + chgoff["gross_approval_usd"])

    lgd_gross = chgoff["gross_charge_off_usd"] / chgoff["gross_approval_usd"]

    return {
        "source_file": str(sba_csv),
        "n_pif": n_pif,
        "n_chgoff": n_chgoff,
        "n_resolved": n_resolved,
        "resolved_default_rate": default_rate,
        "avg_loan_pif_usd": avg_loan_pif,
        "avg_loan_chgoff_usd": avg_loan_chgoff,
        "avg_loan_all_usd": avg_loan_all,
        "guar_ratio_pif": guar_pif,
        "guar_ratio_chgoff": guar_chgoff,
        "guar_ratio_all": guar_all,
        "chgoff_gross_lgd": lgd_gross,
    }


def generate_correlated_latents(rng: np.random.Generator, n: int, p: int) -> np.ndarray:
    """Generate correlated standard normal factors via a realistic block factor structure."""
    # Common macro/credit-quality factor + idiosyncratic noise so features exhibit realistic collinearity.
    f_macro = rng.standard_normal((n, 1))
    f_size = rng.standard_normal((n, 1))
    f_lev = rng.standard_normal((n, 1))
    eps = rng.standard_normal((n, p))

    z = np.empty((n, p), dtype=np.float64)
    # Loan size & firm scale block
    z[:, 0] = 0.55 * f_size[:, 0] + math.sqrt(1.0 - 0.55**2) * eps[:, 0]
    z[:, 1] = 0.25 * f_size[:, 0] + math.sqrt(1.0 - 0.25**2) * eps[:, 1]
    z[:, 2] = 0.40 * f_size[:, 0] + math.sqrt(1.0 - 0.40**2) * eps[:, 2]
    z[:, 9] = 0.60 * f_size[:, 0] + math.sqrt(1.0 - 0.60**2) * eps[:, 9]
    z[:, 8] = 0.35 * f_size[:, 0] + 0.20 * f_macro[:, 0] + math.sqrt(1.0 - 0.35**2 - 0.20**2) * eps[:, 8]

    # Credit quality & coverage block
    z[:, 3] = 0.50 * f_macro[:, 0] + math.sqrt(1.0 - 0.50**2) * eps[:, 3]
    z[:, 4] = 0.45 * f_macro[:, 0] - 0.30 * f_lev[:, 0] + math.sqrt(1.0 - 0.45**2 - 0.30**2) * eps[:, 4]
    z[:, 10] = 0.35 * f_macro[:, 0] - 0.25 * f_lev[:, 0] + math.sqrt(1.0 - 0.35**2 - 0.25**2) * eps[:, 10]
    z[:, 11] = 0.40 * f_macro[:, 0] + 0.20 * f_size[:, 0] + math.sqrt(1.0 - 0.40**2 - 0.20**2) * eps[:, 11]

    # Leverage, delinquency & pricing stress block
    z[:, 5] = 0.55 * f_lev[:, 0] - 0.15 * f_macro[:, 0] + math.sqrt(1.0 - 0.55**2 - 0.15**2) * eps[:, 5]
    z[:, 6] = 0.45 * f_lev[:, 0] + math.sqrt(1.0 - 0.45**2) * eps[:, 6]
    z[:, 7] = 0.40 * f_lev[:, 0] - 0.30 * f_macro[:, 0] + math.sqrt(1.0 - 0.40**2 - 0.30**2) * eps[:, 7]
    z[:, 12] = -0.40 * f_macro[:, 0] + 0.25 * f_lev[:, 0] + math.sqrt(1.0 - 0.40**2 - 0.25**2) * eps[:, 12]
    z[:, 13] = -0.30 * f_macro[:, 0] + math.sqrt(1.0 - 0.30**2) * eps[:, 13]
    z[:, 14] = -0.45 * f_macro[:, 0] + 0.30 * f_lev[:, 0] + math.sqrt(1.0 - 0.45**2 - 0.30**2) * eps[:, 14]

    return z


def generate_dataset(
    n: int,
    seed: int,
    cal: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(seed)
    p = len(FEATURE_NAMES)
    z = generate_correlated_latents(rng, n, p)

    # Calibrate linear predictor intercept so expected default probability equals SBA 7(a) resolved DR.
    lin_slope = z @ TRUE_BETAS
    target_dr = cal["resolved_default_rate"]
    intercept = brentq(lambda b0: float(np.mean(expit(b0 + lin_slope)) - target_dr), -10.0, 10.0, xtol=1e-13)
    probs = expit(intercept + lin_slope)
    y = (rng.random(n) < probs).astype(np.int64)

    # Map standard normal latents to realistic SBA 7(a) domain units (monotone transforms preserve WoE signal).
    log_mean_loan = math.log(cal["avg_loan_all_usd"]) - 0.5 * 0.90**2
    x = np.empty((n, p), dtype=np.float64)
    x[:, 0] = np.clip(log_mean_loan + 0.90 * z[:, 0], 8.5, 15.5)             # log_gross_approval
    x[:, 1] = np.clip(cal["guar_ratio_all"] + 0.08 * z[:, 1], 0.45, 0.95)    # sba_guarantee_ratio
    # Discrete SBA 7(a) term buckets (months) to exercise tie-aware pre-binning & AUROC/KS tie blocks.
    term_raw = np.clip(120.0 + 60.0 * z[:, 2], 36.0, 300.0)
    x[:, 2] = np.round(term_raw / 12.0) * 12.0                               # term_months (annual multiples)
    x[:, 3] = np.clip(685.0 + 60.0 * z[:, 3], 450.0, 850.0)                  # fico_sbss_score
    x[:, 4] = np.clip(1.45 + 0.42 * z[:, 4], 0.40, 4.00)                     # dscr_ratio
    x[:, 5] = np.clip(0.38 + 0.14 * z[:, 5], 0.03, 0.95)                     # dti_ratio
    x[:, 6] = np.clip(0.76 + 0.16 * z[:, 6], 0.15, 1.35)                     # ltv_ratio
    x[:, 7] = np.clip(0.46 + 0.21 * z[:, 7], 0.01, 0.99)                     # credit_utilization
    x[:, 8] = np.clip(np.exp(1.85 + 0.72 * z[:, 8]), 0.25, 60.0)             # business_age_years
    x[:, 9] = np.clip(2.05 + 0.95 * z[:, 9], 0.0, 6.2)                       # log_employees
    x[:, 10] = np.clip(np.exp(-0.95 + 0.68 * z[:, 10]), 0.02, 5.0)           # cash_to_debt_ratio
    x[:, 11] = np.clip(0.11 + 0.08 * z[:, 11], -0.25, 0.55)                  # profit_margin
    x[:, 12] = np.clip(1.0 + 0.95 * z[:, 12], -2.0, 6.0)                     # prior_delinq_score
    x[:, 13] = np.clip(5.2 + 1.8 * z[:, 13], 1.5, 14.0)                      # local_unemp_rate
    x[:, 14] = np.clip(245.0 + 55.0 * z[:, 14], 75.0, 525.0)                 # interest_spread_bps

    stats = {
        "n_obs": n,
        "n_features": p,
        "n_bads": int(np.sum(y)),
        "n_goods": int(n - np.sum(y)),
        "target_default_rate": float(target_dr),
        "realized_default_rate": float(np.mean(y)),
        "calibrated_intercept": float(intercept),
        "mean_gross_approval_pif_usd": float(np.mean(np.exp(x[y == 0, 0]))),
        "mean_gross_approval_chgoff_usd": float(np.mean(np.exp(x[y == 1, 0]))),
        "mean_guarantee_ratio_pif": float(np.mean(x[y == 0, 1])),
        "mean_guarantee_ratio_chgoff": float(np.mean(x[y == 1, 1])),
    }
    return x, y, stats


def write_csv(path: Path, x: np.ndarray, y: np.ndarray) -> int:
    """Write dataset as clean RFC-4180 CSV matching creditscore-cli schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(FEATURE_NAMES + ["default"])
    # Fixed 8 decimal places keeps file sizes compact while giving exact IEEE-754 parity in Rust & Python.
    fmt = ["%.8f"] * x.shape[1] + ["%d"]
    combined = np.column_stack((x, y))
    np.savetxt(path, combined, delimiter=",", header=header, comments="", fmt=fmt)
    return path.stat().st_size


def main() -> None:
    sba_csv = resolve_real_sba_csv()
    cal = load_sba_7a_calibration(sba_csv)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Distinct deterministic offsets derived from fixed SEED=42 so parity and scale are independent draws.
    x_parity, y_parity, stats_parity = generate_dataset(PARITY_N, SEED, cal)
    parity_path = DATA_DIR / "parity.csv"
    parity_bytes = write_csv(parity_path, x_parity, y_parity)
    stats_parity["path"] = str(parity_path)
    stats_parity["bytes"] = parity_bytes

    x_scale, y_scale, stats_scale = generate_dataset(SCALE_N, SEED + 1000, cal)
    scale_path = DATA_DIR / "scale.csv"
    scale_bytes = write_csv(scale_path, x_scale, y_scale)
    stats_scale["path"] = str(scale_path)
    stats_scale["bytes"] = scale_bytes

    meta = {
        "seed": SEED,
        "sba_7a_calibration": cal,
        "feature_names": FEATURE_NAMES,
        "target_column": "default",
        "parity": stats_parity,
        "scale": stats_scale,
    }
    meta_path = DATA_DIR / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
