#!/usr/bin/env python3
"""Cross-language parity & speedup harness for creditscore-rs vs Python reference.

Runs:
  1. Compiled Rust `--release` CLI (`creditscore parity` + `creditscore bench`)
  2. Independent Python oracle (`benchmarks/bench_python.py --mode parity` & `--mode bench`)
on BOTH `benchmarks/data/parity.csv` and `benchmarks/data/scale.csv`.

Checks every numerical output against target tolerance (default 1e-9) and prints
a structured JSON parity + speedup summary. Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "benchmarks" / "data"
BENCH_DIR = REPO_ROOT / "benchmarks"
TOL = 1e-9


def locate_rust_bin() -> Path:
    env_target = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if env_target:
        candidates.append(Path(env_target) / "release" / "creditscore")
    candidates.append(REPO_ROOT / "target" / "release" / "creditscore")
    candidates.append(Path("/Volumes/T7/rust-econ-fleet/target/release/creditscore"))
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError(
        "Compiled release binary `creditscore` not found; checked: "
        + ", ".join(str(c) for c in candidates)
    )


def run_cmd_json(cmd: list[str], out_file: Path) -> dict[str, Any]:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    if out_file.is_file():
        return json.loads(out_file.read_text(encoding="utf-8"))
    return json.loads(proc.stdout)


def max_abs_diff_seq(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        return float("inf")
    if not a:
        return 0.0
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def compare_parity_payloads(
    rust: dict[str, Any],
    py: dict[str, Any],
    tol: float,
) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, diff: float, exact_match: bool = True, limit: float = tol) -> None:
        passed = bool(exact_match and diff <= limit)
        checks[name] = {
            "max_abs_diff": diff,
            "tolerance": limit,
            "exact_match": exact_match,
            "pass": passed,
        }

    # --- 1. Binning / WoE / IV / Cutpoints / Scorecard points ---
    r_bins = rust["binning"]
    p_bins = py["binning"]
    schema_ok = len(r_bins) == len(p_bins)
    trend_ok = schema_ok
    count_ok = schema_ok
    max_woe = 0.0
    max_iv = 0.0
    max_total_iv = 0.0
    max_cut = 0.0
    max_bin_pts = 0.0
    max_round_pts = 0

    if schema_ok:
        for rb, pb in zip(r_bins, p_bins):
            if rb["feature"] != pb["feature"] or rb["resolved_trend"] != pb["resolved_trend"]:
                trend_ok = False
            if rb["n_bins"] != pb["n_bins"]:
                count_ok = False
                continue
            max_total_iv = max(max_total_iv, abs(rb["total_iv"] - pb["total_iv"]))
            max_cut = max(max_cut, max_abs_diff_seq(rb["cutpoints"], pb["cutpoints"]))
            for rbi, pbi in zip(rb["bins"], pb["bins"]):
                if (
                    rbi["count"] != pbi["count"]
                    or rbi["goods"] != pbi["goods"]
                    or rbi["bads"] != pbi["bads"]
                ):
                    count_ok = False
                max_woe = max(max_woe, abs(rbi["woe"] - pbi["woe"]))
                max_iv = max(max_iv, abs(rbi["iv_contribution"] - pbi["iv_contribution"]))
                max_bin_pts = max(max_bin_pts, abs(rbi["exact_points"] - pbi["exact_points"]))
                max_round_pts = max(max_round_pts, abs(int(rbi["rounded_points"]) - int(pbi["rounded_points"])))

    record("binning_trend_and_counts", 0.0 if (trend_ok and count_ok) else float("inf"), trend_ok and count_ok, 0.0)
    record("binning_cutpoints", max_cut)
    record("binning_woe", max_woe)
    record("binning_iv_per_bin", max_iv)
    record("binning_total_iv", max_total_iv)
    record("scorecard_bin_exact_points", max_bin_pts)
    record("scorecard_bin_rounded_points", float(max_round_pts), max_round_pts == 0, 0.0)

    # --- 2. Logistic regressions (WoE L2, Raw L2, Raw MLE) ---
    for key in ("woe_logistic", "raw_logistic_l2", "raw_logistic_mle"):
        rf = rust.get(key)
        pf = py.get(key)
        if rf is None or pf is None:
            record(f"{key}_present", float("inf"), False, 0.0)
            continue
        record(f"{key}_intercept", abs(rf["intercept"] - pf["intercept"]))
        record(f"{key}_coefficients", max_abs_diff_seq(rf["coefficients"], pf["coefficients"]))
        record(f"{key}_std_errors", max_abs_diff_seq(rf["std_errors"], pf["std_errors"]))
        record(f"{key}_z_stats", max_abs_diff_seq(rf["z_stats"], pf["z_stats"]))
        record(f"{key}_p_values", max_abs_diff_seq(rf["p_values"], pf["p_values"]))
        record(f"{key}_covariance", max_abs_diff_seq(rf["covariance_flat"], pf["covariance_flat"]))
        record(f"{key}_log_likelihood", abs(rf["log_likelihood"] - pf["log_likelihood"]))
        record(f"{key}_deviance", abs(rf["deviance"] - pf["deviance"]))
        record(f"{key}_lr_stat", abs(rf["lr_stat"] - pf["lr_stat"]))
        record(f"{key}_lr_p_value", abs(rf["lr_p_value"] - pf["lr_p_value"]))
        record(f"{key}_effective_df", abs(rf["effective_df"] - pf["effective_df"]))
        record(f"{key}_aic", abs(rf["aic"] - pf["aic"]))
        record(f"{key}_bic", abs(rf["bic"] - pf["bic"]))
        record(f"{key}_mcfadden_r2", abs(rf["mcfadden_r2"] - pf["mcfadden_r2"]))

    # --- 3. Scorecard scaling & sample scores ---
    rsc = rust["scorecard"]
    psc = py["scorecard"]
    record("scorecard_factor", abs(rsc["factor"] - psc["factor"]))
    record("scorecard_offset", abs(rsc["offset"] - psc["offset"]))
    record("scorecard_base_points_exact", abs(rsc["base_points_exact"] - psc["base_points_exact"]))
    record(
        "scorecard_base_points_rounded",
        float(abs(int(rsc["base_points_rounded"]) - int(psc["base_points_rounded"]))),
        int(rsc["base_points_rounded"]) == int(psc["base_points_rounded"]),
        0.0,
    )
    record("sample_exact_scores", max_abs_diff_seq(rust["sample_exact_scores"], py["sample_exact_scores"]))
    record(
        "sample_rounded_scores",
        max_abs_diff_seq(
            [float(v) for v in rust["sample_rounded_scores"]],
            [float(v) for v in py["sample_rounded_scores"]],
        ),
        rust["sample_rounded_scores"] == py["sample_rounded_scores"],
        0.0,
    )
    record("sample_pds", max_abs_diff_seq(rust["sample_pds"], py["sample_pds"]))

    # --- 4. Validation metrics & PSI ---
    rv = rust["validation"]
    pv = py["validation"]
    for mkey in (
        "auroc",
        "gini",
        "delong_se_auroc",
        "delong_se_gini",
        "delong_ci_lower",
        "delong_ci_upper",
        "ks",
        "ks_threshold",
        "ks_p_value_asymptotic",
        "ks_p_value_stephens",
        "hosmer_lemeshow_chi2",
        "hosmer_lemeshow_p_value",
        "brier_score",
        "expected_brier_under_h0",
        "spiegelhalter_z",
        "spiegelhalter_p_value",
    ):
        record(f"validation_{mkey}", abs(float(rv[mkey]) - float(pv[mkey])))
    record(
        "validation_hosmer_lemeshow_df",
        float(abs(int(rv["hosmer_lemeshow_df"]) - int(pv["hosmer_lemeshow_df"]))),
        int(rv["hosmer_lemeshow_df"]) == int(pv["hosmer_lemeshow_df"]),
        0.0,
    )

    rpsi = rv["psi"]
    ppsi = pv["psi"]
    for pkey in ("psi", "chi2_stat", "p_value", "critical_value_95"):
        record(f"psi_{pkey}", abs(float(rpsi[pkey]) - float(ppsi[pkey])))
    record(
        "psi_df",
        float(abs(int(rpsi["df"]) - int(ppsi["df"]))),
        int(rpsi["df"]) == int(ppsi["df"]),
        0.0,
    )

    # --- 5. Basel binomial & Vasicek backtest ---
    rrb = rust["reference_backtest"]
    prb = py["reference_backtest"]
    for bkey in (
        "binomial_p_upper",
        "binomial_p_lower",
        "binomial_p_two_sided",
        "clopper_pearson_lower",
        "clopper_pearson_upper",
        "vasicek_p_exact_upper",
        "vasicek_p_asymptotic_upper",
        "vasicek_worst_case_dr_yellow",
        "vasicek_worst_case_dr_red",
    ):
        record(f"ref_backtest_{bkey}", abs(float(rrb[bkey]) - float(prb[bkey])))
    for ikey in ("critical_defaults_yellow", "critical_defaults_red"):
        ok = rrb[ikey] == prb[ikey]
        record(f"ref_backtest_{ikey}", 0.0 if ok else float("inf"), ok, 0.0)

    rbt = rust["backtest"]
    pbt = py["backtest"]
    record("portfolio_bt_aggregate_chi2", abs(rbt["aggregate_chi2"] - pbt["aggregate_chi2"]))
    record("portfolio_bt_aggregate_p_value", abs(rbt["aggregate_p_value"] - pbt["aggregate_p_value"]))
    max_g_binom = 0.0
    max_g_vas = 0.0
    max_g_asymp = 0.0
    for rg, pg in zip(rbt["grades"], pbt["grades"]):
        max_g_binom = max(max_g_binom, abs(rg["binomial_p_upper"] - pg["binomial_p_upper"]))
        max_g_vas = max(max_g_vas, abs(rg["vasicek_p_exact_upper"] - pg["vasicek_p_exact_upper"]))
        if rg["vasicek_p_asymptotic_upper"] is not None and pg["vasicek_p_asymptotic_upper"] is not None:
            max_g_asymp = max(
                max_g_asymp,
                abs(rg["vasicek_p_asymptotic_upper"] - pg["vasicek_p_asymptotic_upper"]),
            )
    record("portfolio_bt_grade_binomial_p_upper", max_g_binom)
    record("portfolio_bt_grade_vasicek_p_exact", max_g_vas)
    record("portfolio_bt_grade_vasicek_p_asymp", max_g_asymp)

    # Note: Bootstrap PRNG streams differ (Xoshiro256++ vs PCG64); verify point estimates to tol
    # and report CI agreement diagnostically without falsely equating PRNG streams.
    bootstrap_diag: dict[str, Any] = {}
    if rust.get("bootstrap") and py.get("bootstrap"):
        for bm in ("auroc", "gini", "ks", "brier", "hosmer_lemeshow_chi2"):
            rbm = rust["bootstrap"][bm]
            pbm = py["bootstrap"][bm]
            bootstrap_diag[bm] = {
                "rust_ci": [rbm["ci_lower"], rbm["ci_upper"]],
                "python_ci": [pbm["ci_lower"], pbm["ci_upper"]],
                "se_abs_diff": abs(rbm["bootstrap_se"] - pbm["bootstrap_se"]),
            }

    all_pass = all(c["pass"] for c in checks.values())
    max_overall = max(c["max_abs_diff"] for c in checks.values())
    failing = {k: v for k, v in checks.items() if not v["pass"]}
    return {
        "pass": all_pass,
        "tolerance": tol,
        "n_checks": len(checks),
        "n_failed": len(failing),
        "max_abs_diff_overall": max_overall,
        "failing_checks": failing,
        "checks": checks,
        "bootstrap_ci_diagnostic_different_prng": bootstrap_diag,
    }


def compare_cached_engine_estimates(
    rust_est: dict[str, Any],
    other_est: dict[str, Any],
    tol: float,
) -> dict[str, Any]:
    scalar_keys = (
        "total_iv_sum",
        "intercept",
        "log_likelihood",
        "mcfadden_r2",
        "auroc",
        "gini",
        "delong_se_auroc",
        "ks",
        "hosmer_lemeshow_chi2",
        "hosmer_lemeshow_p_value",
        "brier_score",
        "psi",
    )
    diffs: dict[str, float] = {}
    for k in scalar_keys:
        if k in rust_est and k in other_est and other_est[k] is not None:
            diffs[k] = abs(float(rust_est[k]) - float(other_est[k]))
    if "coefficients" in rust_est and "coefficients" in other_est:
        diffs["coefficients"] = max_abs_diff_seq(rust_est["coefficients"], other_est["coefficients"])
    max_diff = max(diffs.values()) if diffs else float("inf")
    return {
        "pass": bool(diffs and max_diff <= tol),
        "max_abs_diff": max_diff,
        "field_diffs": diffs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Rust creditscore CLI vs Python reference")
    parser.add_argument("--parity-csv", type=Path, default=DATA_DIR / "parity.csv")
    parser.add_argument("--scale-csv", type=Path, default=DATA_DIR / "scale.csv")
    parser.add_argument("--target", type=str, default="default")
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--refresh-python", action="store_true")
    parser.add_argument("--output", type=Path, default=BENCH_DIR / "parity_summary.json")
    args = parser.parse_args()

    rust_bin = locate_rust_bin()
    py_exe = sys.executable

    with tempfile.TemporaryDirectory(prefix="creditscore_parity_") as tmp_dir:
        tmp = Path(tmp_dir)

        # 1. Exact numerical parity on parity.csv (N=10,000)
        rust_parity_json = tmp / "rust_parity.json"
        py_parity_json = tmp / "py_parity.json"
        rust_parity = run_cmd_json(
            [
                str(rust_bin),
                "parity",
                "--input",
                str(args.parity_csv),
                "--target",
                args.target,
                "--output",
                str(rust_parity_json),
            ],
            rust_parity_json,
        )
        run_cmd_json(
            [
                py_exe,
                str(BENCH_DIR / "bench_python.py"),
                "--mode",
                "parity",
                "--input",
                str(args.parity_csv),
                "--target",
                args.target,
                "--output",
                str(py_parity_json),
            ],
            py_parity_json,
        )
        py_parity = json.loads(py_parity_json.read_text(encoding="utf-8"))
        parity_report = compare_parity_payloads(rust_parity, py_parity, args.tol)

        # 2. Exact numerical parity on scale.csv (N=250,000)
        rust_scale_parity_json = tmp / "rust_scale_parity.json"
        py_scale_parity_json = tmp / "py_scale_parity.json"
        rust_scale_parity = run_cmd_json(
            [
                str(rust_bin),
                "parity",
                "--input",
                str(args.scale_csv),
                "--target",
                args.target,
                "--output",
                str(rust_scale_parity_json),
            ],
            rust_scale_parity_json,
        )
        run_cmd_json(
            [
                py_exe,
                str(BENCH_DIR / "bench_python.py"),
                "--mode",
                "parity",
                "--input",
                str(args.scale_csv),
                "--target",
                args.target,
                "--output",
                str(py_scale_parity_json),
            ],
            py_scale_parity_json,
        )
        py_scale_parity = json.loads(py_scale_parity_json.read_text(encoding="utf-8"))
        scale_parity_report = compare_parity_payloads(rust_scale_parity, py_scale_parity, args.tol)

        # 3. Fair speed benchmarks (Rust `bench` vs Python `python_results.json`)
        rust_bench_p_json = tmp / "rust_bench_parity.json"
        rust_bench_s_json = tmp / "rust_bench_scale.json"
        rust_bench_p = run_cmd_json(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.parity_csv),
                "--target",
                args.target,
                "--runs",
                "3",
                "--output",
                str(rust_bench_p_json),
            ],
            rust_bench_p_json,
        )
        rust_bench_s = run_cmd_json(
            [
                str(rust_bin),
                "bench",
                "--input",
                str(args.scale_csv),
                "--target",
                args.target,
                "--runs",
                str(args.scale_runs),
                "--output",
                str(rust_bench_s_json),
            ],
            rust_bench_s_json,
        )

    py_bench_path = BENCH_DIR / "python_results.json"
    py_script_path = BENCH_DIR / "bench_python.py"
    need_py_refresh = (
        args.refresh_python
        or not py_bench_path.is_file()
        or py_script_path.stat().st_mtime > py_bench_path.stat().st_mtime
    )
    if need_py_refresh:
        subprocess.run(
            [
                py_exe,
                str(py_script_path),
                "--mode",
                "bench",
                "--parity-csv",
                str(args.parity_csv),
                "--scale-csv",
                str(args.scale_csv),
                "--target",
                args.target,
                "--scale-runs",
                str(args.scale_runs),
                "--output",
                str(py_bench_path),
            ],
            check=True,
        )
    py_bench = json.loads(py_bench_path.read_text(encoding="utf-8"))

    rust_results_path = BENCH_DIR / "rust_results.json"
    rust_results_path.write_text(
        json.dumps({"parity": rust_bench_p, "scale": rust_bench_s}, indent=2) + "\n",
        encoding="utf-8",
    )

    cross_engine_parity: dict[str, Any] = {}
    stata_path = BENCH_DIR / "stata_results.json"
    if stata_path.is_file():
        stata_data = json.loads(stata_path.read_text(encoding="utf-8"))
        cross_engine_parity["stata"] = {
            "parity": compare_cached_engine_estimates(
                rust_bench_p["estimates"], stata_data.get("parity_metrics", {}), args.tol
            ),
            "scale": compare_cached_engine_estimates(
                rust_bench_s["estimates"], stata_data.get("scale_key_estimates", {}), args.tol
            ),
        }
    r_path = BENCH_DIR / "r_results.json"
    if r_path.is_file():
        r_data = json.loads(r_path.read_text(encoding="utf-8"))
        cross_engine_parity["r"] = {
            "parity": compare_cached_engine_estimates(
                rust_bench_p["estimates"], r_data.get("parity_metrics", {}), args.tol
            ),
            "scale": compare_cached_engine_estimates(
                rust_bench_s["estimates"], r_data.get("scale_metrics", {}), args.tol
            ),
        }

    p_speedup = py_bench["parity"]["median_ms"] / rust_bench_p["median_ms"]
    s_speedup = py_bench["scale"]["median_ms"] / rust_bench_s["median_ms"]
    stage_speedups = {}
    for k, py_ms in py_bench["scale"]["stage_medians_ms"].items():
        r_ms = rust_bench_s["stage_medians_ms"].get(k)
        if r_ms and r_ms > 0:
            stage_speedups[k] = {
                "python_ms": py_ms,
                "rust_ms": r_ms,
                "speedup_x": py_ms / r_ms,
            }

    overall_pass = bool(parity_report["pass"] and scale_parity_report["pass"])
    summary = {
        "overall_pass": overall_pass,
        "tolerance": args.tol,
        "rust_binary": str(rust_bin),
        "parity_dataset": {
            "n_obs": rust_bench_p["n_obs"],
            "n_features": rust_bench_p["n_features"],
            "pass": parity_report["pass"],
            "n_checks": parity_report["n_checks"],
            "n_failed": parity_report["n_failed"],
            "max_abs_diff": parity_report["max_abs_diff_overall"],
            "failing_checks": parity_report["failing_checks"],
            "rust_median_ms": rust_bench_p["median_ms"],
            "python_median_ms": py_bench["parity"]["median_ms"],
            "speedup_x": p_speedup,
        },
        "scale_dataset": {
            "n_obs": rust_bench_s["n_obs"],
            "n_features": rust_bench_s["n_features"],
            "pass": scale_parity_report["pass"],
            "n_checks": scale_parity_report["n_checks"],
            "n_failed": scale_parity_report["n_failed"],
            "max_abs_diff": scale_parity_report["max_abs_diff_overall"],
            "failing_checks": scale_parity_report["failing_checks"],
            "rust_median_ms": rust_bench_s["median_ms"],
            "rust_cold_end_to_end_ms": rust_bench_s["cold_end_to_end_ms"],
            "rust_io_load_ms": rust_bench_s["io_load_ms"],
            "python_median_ms": py_bench["scale"]["median_ms"],
            "python_cold_end_to_end_ms": py_bench["scale"]["cold_end_to_end_ms"],
            "python_io_load_ms": py_bench["scale"]["io_load_ms"],
            "python_peak_rss_mb": py_bench["scale"]["peak_rss_mb"],
            "speedup_x": s_speedup,
            "stage_speedups": stage_speedups,
        },
        "bootstrap_ci_diagnostic_scale": scale_parity_report["bootstrap_ci_diagnostic_different_prng"],
        "cross_engine_parity": cross_engine_parity,
        "parity_checks": parity_report["checks"],
        "scale_checks": scale_parity_report["checks"],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    compact = {
        "overall_pass": summary["overall_pass"],
        "tolerance": summary["tolerance"],
        "parity_dataset": {
            k: v for k, v in summary["parity_dataset"].items() if k != "failing_checks"
        },
        "scale_dataset": {
            k: v
            for k, v in summary["scale_dataset"].items()
            if k not in ("failing_checks", "stage_speedups")
        },
        "scale_stage_speedups": {
            k: round(v["speedup_x"], 2) for k, v in stage_speedups.items()
        },
    }
    if not overall_pass:
        compact["parity_failing"] = parity_report["failing_checks"]
        compact["scale_failing"] = scale_parity_report["failing_checks"]
    print(json.dumps(compact, indent=2))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
