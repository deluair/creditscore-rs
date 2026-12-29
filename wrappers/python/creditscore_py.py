"""Zero-extra-crate Python wrapper for the pure-Rust ``creditscore`` CLI binary.

Provides automatic CSV/JSON marshaling and NumPy array return types for optimal
monotonic WoE/IV binning, L2-regularized Newton-CG logistic regression, PDO
scorecard scaling, discrimination/calibration validation (AUROC, Gini, DeLong
SE, KS, Hosmer-Lemeshow, Brier, PSI), Basel binomial/Vasicek PD backtesting,
and deterministic parallel bootstrap confidence intervals.

Requires only the Python standard library and NumPy (optional ``pandas``
``DataFrame`` inputs are accepted automatically via duck typing).

Quick Doctest Example
---------------------
>>> import numpy as np
>>> from creditscore_py import demo, estimate
>>> d = demo(n=400, features=4, bootstrap_reps=20, seed=42, threads=2)
>>> d.n_obs, d.n_features
(400, 4)
>>> d.coefficients.shape, d.std_errors.shape, d.feature_iv.shape
((4,), (5,), (4,))
>>> 0.5 < d.auroc < 1.0 and abs(d.gini - (2.0 * d.auroc - 1.0)) < 1e-12
True
>>> rng = np.random.default_rng(123)
>>> n = 500
>>> x0 = rng.normal(680.0, 55.0, size=n)
>>> x1 = np.clip(rng.normal(0.35, 0.14, size=n), 0.02, 0.95)
>>> x2 = rng.normal(0.70, 0.15, size=n)
>>> x2[rng.random(n) < 0.03] = np.nan  # missing values binned automatically
>>> eta = -2.0 - 0.015 * (x0 - 680.0) + 4.0 * (x1 - 0.35) + 2.5 * np.nan_to_num(x2 - 0.70)
>>> y = (rng.random(n) < 1.0 / (1.0 + np.exp(-eta))).astype(np.int64)
>>> X = np.column_stack([x0, x1, x2])
>>> fit = estimate(
...     X,
...     y,
...     feature_names=["fico_score", "dti_ratio", "ltv_ratio"],
...     l2_lambda=1.0,
...     bootstrap_reps=20,
...     seed=42,
...     threads=2,
... )
>>> fit.feature_names
('fico_score', 'dti_ratio', 'ltv_ratio')
>>> fit.params.shape, fit.feature_iv.dtype
((4,), dtype('float64'))
>>> scores = fit.score(X[:5])
>>> pds = fit.predict_pd(X[:5])
>>> scores.shape, pds.shape, bool(np.all((pds > 0.0) & (pds < 1.0)))
((5,), (5,), True)
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CreditscoreResult",
    "demo",
    "estimate",
    "estimate_csv",
    "find_binary",
    "version",
]

_BINARY_NAMES = ("creditscore", "creditscore-cli")


def _exe_names() -> tuple[str, ...]:
    if os.name == "nt":
        return tuple(f"{name}.exe" for name in _BINARY_NAMES) + _BINARY_NAMES
    return _BINARY_NAMES


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust ``creditscore`` (``creditscore-cli``) binary.

    Search order:
      1. Explicit ``binary`` argument.
      2. ``CREDITSCORE_BIN`` environment variable.
      3. ``$CARGO_TARGET_DIR/{release,debug}/{creditscore,creditscore-cli}``.
      4. Repository-relative ``target/{release,debug}/{creditscore,creditscore-cli}``.
      5. Current working directory ``target/{release,debug}/{creditscore,creditscore-cli}``.
      6. ``PATH`` lookup for ``creditscore`` or ``creditscore-cli``.
    """
    if binary is not None:
        p = Path(binary).expanduser()
        if not _is_executable_file(p):
            raise FileNotFoundError(
                f"Specified creditscore binary does not exist or is not executable: {p}"
            )
        return p.resolve()

    env_bin = os.environ.get("CREDITSCORE_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if _is_executable_file(p):
            return p.resolve()
        raise FileNotFoundError(
            f"CREDITSCORE_BIN points to a missing or non-executable file: {p}"
        )

    candidates: list[Path] = []
    exe_names = _exe_names()

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(tdir / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for base in (repo_root, Path.cwd()):
        for profile in ("release", "debug"):
            for name in exe_names:
                candidates.append(base / "target" / profile / name)

    for cand in candidates:
        if _is_executable_file(cand):
            return cand.resolve()

    for name in _BINARY_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not locate the compiled Rust `creditscore` binary. "
        "Build it with `cargo build --release` in the creditscore-rs repository, "
        "add it to PATH, or set CREDITSCORE_BIN=/path/to/creditscore."
    )


def _extract_matrix_and_names(
    X: Any, feature_names: Sequence[str] | None
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Coerce 2D array-like or duck-typed pandas DataFrame into float64 ndarray."""
    inferred_names: list[str] | None = None
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        inferred_names = [str(c) for c in X.columns]
        arr = np.asarray(X.to_numpy(dtype=np.float64), dtype=np.float64)
    else:
        arr = np.asarray(X, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"X must be 2-dimensional (n_obs, n_features), got shape {arr.shape}")
    n_obs, n_features = arr.shape
    if n_obs == 0 or n_features == 0:
        raise ValueError(f"X must be non-empty, got shape {arr.shape}")
    if np.isinf(arr).any():
        raise ValueError("X contains +/-inf values; only finite floats and NaN are supported")

    if feature_names is not None:
        names = [str(name).strip() for name in feature_names]
    elif inferred_names is not None:
        names = [name.strip() for name in inferred_names]
    else:
        names = [f"x{j}" for j in range(n_features)]

    if len(names) != n_features:
        raise ValueError(
            f"len(feature_names) ({len(names)}) != X.shape[1] ({n_features})"
        )
    if any(not name for name in names):
        raise ValueError("feature_names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"feature_names must be unique, got duplicates in {names}")

    return arr, tuple(names)


def _extract_binary_target(y: Any, n_obs: int, *, require_both_classes: bool) -> np.ndarray:
    """Coerce 1D binary target array-like to int64 vector of {0, 1}."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got shape {arr.shape}")
    if arr.shape[0] != n_obs:
        raise ValueError(f"len(y) ({arr.shape[0]}) != X.shape[0] ({n_obs})")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y contains NaN or infinite values; binary target must be 0 or 1")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("y must contain strictly binary values in {0, 1}")
    y_int = arr.astype(np.int64)
    if require_both_classes:
        n_bads = int(y_int.sum())
        if n_bads == 0 or n_bads == n_obs:
            raise ValueError("y must contain both non-defaults (0) and defaults (1)")
    return y_int


def _choose_target_name(feature_names: Sequence[str], preferred: str = "default") -> str:
    used = set(feature_names)
    if preferred not in used:
        return preferred
    candidate = "__creditscore_target__"
    suffix = 0
    while candidate in used:
        suffix += 1
        candidate = f"__creditscore_target_{suffix}__"
    return candidate


def _write_csv(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    target_name: str,
) -> None:
    """Write feature matrix and binary target to CSV with exact IEEE-754 float precision."""
    n_obs = X.shape[0]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([*feature_names, target_name])
        isnan = math.isnan
        x_list = X.tolist()
        y_list = y.tolist()
        for i in range(n_obs):
            row = ["" if isnan(v) else repr(v) for v in x_list[i]]
            row.append(str(y_list[i]))
            writer.writerow(row)


def _stable_sigmoid(eta: np.ndarray) -> np.ndarray:
    """Overflow-free logistic sigmoid matching creditscore-core::special::sigmoid."""
    eta_arr = np.asarray(eta, dtype=np.float64)
    out = np.empty_like(eta_arr, dtype=np.float64)
    pos = eta_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-eta_arr[pos]))
    exp_neg = np.exp(eta_arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def _build_common_args(
    *,
    l2_lambda: float,
    min_bins: int,
    max_bins: int,
    min_bin_size: float,
    max_prebins: int | None,
    bootstrap_reps: int,
    seed: int,
    target_score: float,
    target_odds: float,
    pdo: float,
    hl_groups: int,
    rho: float | None,
    threads: int,
) -> list[str]:
    prebins_val = 0 if max_prebins is None else int(max_prebins)
    args = [
        "--lambda",
        repr(float(l2_lambda)),
        "--min-bins",
        str(int(min_bins)),
        "--max-bins",
        str(int(max_bins)),
        "--min-bin-size",
        repr(float(min_bin_size)),
        "--max-prebins",
        str(prebins_val),
        "--bootstrap-reps",
        str(int(bootstrap_reps)),
        "--seed",
        str(int(seed)),
        "--target-score",
        repr(float(target_score)),
        "--target-odds",
        repr(float(target_odds)),
        "--pdo",
        repr(float(pdo)),
        "--hl-groups",
        str(int(hl_groups)),
        "--threads",
        str(int(threads)),
    ]
    if rho is not None:
        args.extend(["--rho", repr(float(rho))])
    return args


def _run_cli_json(cmd: Sequence[str], output_json: Path | None = None) -> dict[str, Any]:
    """Execute the compiled Rust binary and parse its JSON payload."""
    proc = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"creditscore CLI failed ({proc.returncode}): {detail}")

    if output_json is not None and output_json.is_file():
        text = output_json.read_text(encoding="utf-8")
    else:
        text = proc.stdout
    return json.loads(text)


@dataclass(frozen=True)
class CreditscoreResult:
    """Structured result returned by ``estimate``, ``estimate_csv``, and ``demo``.

    Vector quantities are exposed as NumPy ``ndarray`` objects alongside full
    binning, logistic regression, PDO scorecard, validation, Basel backtest,
    and bootstrap summaries.
    """

    command: str
    version: str
    n_obs: int
    n_features: int
    n_goods: int
    n_bads: int
    observed_default_rate: float
    threads: int
    elapsed_ms: float
    total_iv_sum: float
    feature_names: tuple[str, ...]

    # Logistic regression (NumPy arrays)
    intercept: float
    coefficients: np.ndarray
    params: np.ndarray
    std_errors: np.ndarray
    z_stats: np.ndarray
    p_values: np.ndarray
    log_likelihood: float
    null_log_likelihood: float
    deviance: float
    null_deviance: float
    lr_stat: float
    lr_p_value: float
    effective_df: float
    aic: float
    bic: float
    mcfadden_r2: float
    grad_norm_inf: float
    n_iter: int
    cg_iters_total: int
    converged: bool
    l2_lambda: float

    # Optimal binning & PDO scorecard (NumPy arrays + scalars)
    feature_iv: np.ndarray
    feature_n_bins: np.ndarray
    cutpoints: tuple[np.ndarray, ...]
    target_score: float
    target_odds: float
    pdo: float
    factor: float
    offset: float
    base_points_exact: float
    base_points_rounded: int
    score_min: float
    score_max: float
    score_mean: float
    score_std: float

    # Discrimination, calibration & stability
    auroc: float
    gini: float
    delong_se_auroc: float | None
    delong_se_gini: float | None
    delong_ci_lower: float | None
    delong_ci_upper: float | None
    ks: float
    ks_threshold: float
    ks_p_value_asymptotic: float
    ks_p_value_stephens: float
    hosmer_lemeshow_chi2: float
    hosmer_lemeshow_df: int
    hosmer_lemeshow_p_value: float
    hl_observed_bads: np.ndarray
    hl_expected_bads: np.ndarray
    hl_mean_prob: np.ndarray
    brier_score: float
    expected_brier_under_h0: float
    spiegelhalter_z: float
    spiegelhalter_p_value: float
    psi: float | None
    psi_band: str | None

    # Basel PD backtest (NumPy arrays + portfolio scalars)
    portfolio_forecast_pd: float
    portfolio_observed_dr: float
    aggregate_chi2: float
    aggregate_df: int
    aggregate_p_value: float
    grade_forecast_pd: np.ndarray
    grade_observed_dr: np.ndarray
    grade_binomial_p_upper: np.ndarray
    grade_vasicek_p_exact_upper: np.ndarray

    # Bootstrap confidence intervals (None when bootstrap_reps == 0)
    bootstrap_auroc_ci: tuple[float, float] | None
    bootstrap_gini_ci: tuple[float, float] | None
    bootstrap_ks_ci: tuple[float, float] | None
    bootstrap_brier_ci: tuple[float, float] | None

    # Full raw JSON sections
    binning: list[dict[str, Any]]
    logistic: dict[str, Any]
    scorecard: dict[str, Any]
    validation: dict[str, Any]
    backtest: dict[str, Any]
    bootstrap: dict[str, Any] | None
    timings_ms: dict[str, float]
    raw: dict[str, Any]

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> CreditscoreResult:
        """Construct a ``CreditscoreResult`` from parsed CLI JSON output."""
        binning = list(payload["binning"])
        logistic = dict(payload["logistic"])
        scorecard = dict(payload["scorecard"])
        validation = dict(payload["validation"])
        backtest = dict(payload["backtest"])
        bootstrap = payload.get("bootstrap")
        timings_ms = {k: float(v) for k, v in payload.get("timings_ms", {}).items()}

        feature_names = tuple(str(f["feature"]) for f in binning)
        intercept = float(logistic["intercept"])
        coefficients = np.asarray(logistic["coefficients"], dtype=np.float64)
        params = np.concatenate([np.array([intercept], dtype=np.float64), coefficients])
        std_errors = np.asarray(logistic["std_errors"], dtype=np.float64)
        z_stats = np.asarray(logistic["z_stats"], dtype=np.float64)
        p_values = np.asarray(logistic["p_values"], dtype=np.float64)

        feature_iv = np.asarray([float(f["total_iv"]) for f in binning], dtype=np.float64)
        feature_n_bins = np.asarray([int(f["n_bins"]) for f in binning], dtype=np.int64)
        cutpoints = tuple(
            np.asarray(f["cutpoints"], dtype=np.float64) for f in binning
        )
        total_iv_sum = float(payload.get("total_iv_sum", float(feature_iv.sum())))

        score_summary = scorecard["score_summary"]
        hl_bins = validation.get("hosmer_lemeshow_bins", [])
        hl_observed_bads = np.asarray(
            [float(b["observed_bads"]) for b in hl_bins], dtype=np.float64
        )
        hl_expected_bads = np.asarray(
            [float(b["expected_bads"]) for b in hl_bins], dtype=np.float64
        )
        hl_mean_prob = np.asarray(
            [float(b["mean_prob"]) for b in hl_bins], dtype=np.float64
        )

        psi_obj = validation.get("psi")
        psi_val = None if psi_obj is None else float(psi_obj["psi"])
        psi_band = None if psi_obj is None else str(psi_obj["band"])

        grades = backtest.get("grades", [])
        grade_forecast_pd = np.asarray(
            [float(g["forecast_pd"]) for g in grades], dtype=np.float64
        )
        grade_observed_dr = np.asarray(
            [float(g["observed_dr"]) for g in grades], dtype=np.float64
        )
        grade_binomial_p_upper = np.asarray(
            [float(g["binomial_p_upper"]) for g in grades], dtype=np.float64
        )
        grade_vasicek_p_exact_upper = np.asarray(
            [float(g["vasicek_p_exact_upper"]) for g in grades], dtype=np.float64
        )

        def _opt_ci(key: str) -> tuple[float, float] | None:
            if bootstrap is None or key not in bootstrap:
                return None
            return (float(bootstrap[key]["ci_lower"]), float(bootstrap[key]["ci_upper"]))

        def _opt_float(val: Any) -> float | None:
            return None if val is None else float(val)

        return cls(
            command=str(payload["command"]),
            version=str(payload["version"]),
            n_obs=int(payload["n_obs"]),
            n_features=int(payload["n_features"]),
            n_goods=int(payload["n_goods"]),
            n_bads=int(payload["n_bads"]),
            observed_default_rate=float(payload["observed_default_rate"]),
            threads=int(payload["threads"]),
            elapsed_ms=float(payload["elapsed_ms"]),
            total_iv_sum=total_iv_sum,
            feature_names=feature_names,
            intercept=intercept,
            coefficients=coefficients,
            params=params,
            std_errors=std_errors,
            z_stats=z_stats,
            p_values=p_values,
            log_likelihood=float(logistic["log_likelihood"]),
            null_log_likelihood=float(logistic["null_log_likelihood"]),
            deviance=float(logistic["deviance"]),
            null_deviance=float(logistic["null_deviance"]),
            lr_stat=float(logistic["lr_stat"]),
            lr_p_value=float(logistic["lr_p_value"]),
            effective_df=float(logistic["effective_df"]),
            aic=float(logistic["aic"]),
            bic=float(logistic["bic"]),
            mcfadden_r2=float(logistic["mcfadden_r2"]),
            grad_norm_inf=float(logistic["grad_norm_inf"]),
            n_iter=int(logistic["n_iter"]),
            cg_iters_total=int(logistic["cg_iters_total"]),
            converged=bool(logistic["converged"]),
            l2_lambda=float(logistic["l2_lambda"]),
            feature_iv=feature_iv,
            feature_n_bins=feature_n_bins,
            cutpoints=cutpoints,
            target_score=float(scorecard["target_score"]),
            target_odds=float(scorecard["target_odds"]),
            pdo=float(scorecard["pdo"]),
            factor=float(scorecard["factor"]),
            offset=float(scorecard["offset"]),
            base_points_exact=float(scorecard["base_points_exact"]),
            base_points_rounded=int(scorecard["base_points_rounded"]),
            score_min=float(score_summary["min"]),
            score_max=float(score_summary["max"]),
            score_mean=float(score_summary["mean"]),
            score_std=float(score_summary["std"]),
            auroc=float(validation["auroc"]),
            gini=float(validation["gini"]),
            delong_se_auroc=_opt_float(validation.get("delong_se_auroc")),
            delong_se_gini=_opt_float(validation.get("delong_se_gini")),
            delong_ci_lower=_opt_float(validation.get("delong_ci_lower")),
            delong_ci_upper=_opt_float(validation.get("delong_ci_upper")),
            ks=float(validation["ks"]),
            ks_threshold=float(validation["ks_threshold"]),
            ks_p_value_asymptotic=float(validation["ks_p_value_asymptotic"]),
            ks_p_value_stephens=float(validation["ks_p_value_stephens"]),
            hosmer_lemeshow_chi2=float(validation["hosmer_lemeshow_chi2"]),
            hosmer_lemeshow_df=int(validation["hosmer_lemeshow_df"]),
            hosmer_lemeshow_p_value=float(validation["hosmer_lemeshow_p_value"]),
            hl_observed_bads=hl_observed_bads,
            hl_expected_bads=hl_expected_bads,
            hl_mean_prob=hl_mean_prob,
            brier_score=float(validation["brier_score"]),
            expected_brier_under_h0=float(validation["expected_brier_under_h0"]),
            spiegelhalter_z=float(validation["spiegelhalter_z"]),
            spiegelhalter_p_value=float(validation["spiegelhalter_p_value"]),
            psi=psi_val,
            psi_band=psi_band,
            portfolio_forecast_pd=float(backtest["portfolio_forecast_pd"]),
            portfolio_observed_dr=float(backtest["portfolio_observed_dr"]),
            aggregate_chi2=float(backtest["aggregate_chi2"]),
            aggregate_df=int(backtest["aggregate_df"]),
            aggregate_p_value=float(backtest["aggregate_p_value"]),
            grade_forecast_pd=grade_forecast_pd,
            grade_observed_dr=grade_observed_dr,
            grade_binomial_p_upper=grade_binomial_p_upper,
            grade_vasicek_p_exact_upper=grade_vasicek_p_exact_upper,
            bootstrap_auroc_ci=_opt_ci("auroc"),
            bootstrap_gini_ci=_opt_ci("gini"),
            bootstrap_ks_ci=_opt_ci("ks"),
            bootstrap_brier_ci=_opt_ci("brier"),
            binning=binning,
            logistic=logistic,
            scorecard=scorecard,
            validation=validation,
            backtest=backtest,
            bootstrap=None if bootstrap is None else dict(bootstrap),
            timings_ms=timings_ms,
            raw=dict(payload),
        )

    def _coerce_new_X(self, X: Any) -> np.ndarray:
        if hasattr(X, "columns") and hasattr(X, "to_numpy"):
            cols = [str(c) for c in X.columns]
            if all(name in cols for name in self.feature_names):
                arr = np.asarray(
                    X[list(self.feature_names)].to_numpy(dtype=np.float64),
                    dtype=np.float64,
                )
            else:
                arr = np.asarray(X.to_numpy(dtype=np.float64), dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_features:
            raise ValueError(
                f"Expected 2D array with {self.n_features} features, got shape {arr.shape}"
            )
        if np.isinf(arr).any():
            raise ValueError("Input X contains +/-inf values")
        return arr

    def transform_woe(self, X: Any) -> np.ndarray:
        """Transform raw numeric features into fitted WoE values (NumPy float64)."""
        arr = self._coerce_new_X(X)
        out = np.empty_like(arr, dtype=np.float64)
        for j, feat in enumerate(self.binning):
            col = arr[:, j]
            cuts = self.cutpoints[j]
            woes = np.asarray([float(b["woe"]) for b in feat["bins"]], dtype=np.float64)
            nan_mask = np.isnan(col)
            mapped = np.empty(arr.shape[0], dtype=np.float64)
            if (~nan_mask).any():
                idx = np.searchsorted(cuts, col[~nan_mask], side="left")
                mapped[~nan_mask] = woes[idx]
            if nan_mask.any():
                mb = feat.get("missing_bin")
                mapped[nan_mask] = 0.0 if mb is None else float(mb["woe"])
            out[:, j] = mapped
        return out

    def score(self, X: Any, *, rounded: bool = False) -> np.ndarray:
        """Compute exact (float64) or rounded integer (int64) PDO scorecard points."""
        arr = self._coerce_new_X(X)
        if rounded:
            total = np.full(arr.shape[0], self.base_points_rounded, dtype=np.int64)
            for j, feat in enumerate(self.binning):
                col = arr[:, j]
                cuts = self.cutpoints[j]
                pts = np.asarray(
                    [int(b["rounded_points"]) for b in feat["bins"]], dtype=np.int64
                )
                nan_mask = np.isnan(col)
                if (~nan_mask).any():
                    idx = np.searchsorted(cuts, col[~nan_mask], side="left")
                    total[~nan_mask] += pts[idx]
                if nan_mask.any():
                    mb = feat.get("missing_bin")
                    if mb is not None:
                        total[nan_mask] += int(mb["rounded_points"])
            return total

        total_f = np.full(arr.shape[0], self.base_points_exact, dtype=np.float64)
        for j, feat in enumerate(self.binning):
            col = arr[:, j]
            cuts = self.cutpoints[j]
            pts = np.asarray(
                [float(b["exact_points"]) for b in feat["bins"]], dtype=np.float64
            )
            nan_mask = np.isnan(col)
            if (~nan_mask).any():
                idx = np.searchsorted(cuts, col[~nan_mask], side="left")
                total_f[~nan_mask] += pts[idx]
            if nan_mask.any():
                mb = feat.get("missing_bin")
                if mb is not None:
                    total_f[nan_mask] += float(mb["exact_points"])
        return total_f

    def predict_pd(self, X: Any) -> np.ndarray:
        """Predict calibrated default probabilities PD(x) in (0, 1) as NumPy float64."""
        scores = self.score(X, rounded=False)
        eta = (self.offset - scores) / self.factor
        return _stable_sigmoid(eta)

    def summary(self) -> str:
        """Format a concise publication-style scorecard estimation table."""
        lines = [
            (
                f"creditscore {self.version} | N={self.n_obs} (goods={self.n_goods}, "
                f"bads={self.n_bads}, DR={100.0 * self.observed_default_rate:.2f}%) | "
                f"p={self.n_features} | lambda={self.l2_lambda:g} | {self.elapsed_ms:.2f} ms"
            ),
            (
                f"Logistic: LL={self.log_likelihood:.3f}, McFadden R2={self.mcfadden_r2:.4f}, "
                f"AIC={self.aic:.2f}, BIC={self.bic:.2f}, Total IV={self.total_iv_sum:.4f}"
            ),
            (
                f"Validation: AUROC={self.auroc:.5f} (DeLong SE="
                f"{self.delong_se_auroc if self.delong_se_auroc is not None else float('nan'):.5f}), "
                f"Gini={self.gini:.5f}, KS={self.ks:.5f}, "
                f"HL chi2({self.hosmer_lemeshow_df})={self.hosmer_lemeshow_chi2:.3f} "
                f"(p={self.hosmer_lemeshow_p_value:.4f}), Brier={self.brier_score:.5f}"
            ),
        ]
        if self.psi is not None:
            lines.append(f"Stability: PSI={self.psi:.5f} ({self.psi_band})")
        if self.bootstrap_auroc_ci is not None:
            lines.append(
                f"Bootstrap 95% AUROC CI: [{self.bootstrap_auroc_ci[0]:.5f}, "
                f"{self.bootstrap_auroc_ci[1]:.5f}]"
            )
        lines.append("")
        lines.append(
            f"{'Term':<22} {'Beta':>10} {'SE':>10} {'z':>8} {'p-value':>10} {'IV':>10} {'Bins':>5}"
        )
        lines.append("-" * 80)
        lines.append(
            f"{'(Intercept)':<22} {self.intercept:>10.5f} {self.std_errors[0]:>10.5f} "
            f"{self.z_stats[0]:>8.2f} {self.p_values[0]:>10.3e} {'':>10} {'':>5}"
        )
        for j, name in enumerate(self.feature_names):
            lines.append(
                f"{name:<22} {self.coefficients[j]:>10.5f} {self.std_errors[j + 1]:>10.5f} "
                f"{self.z_stats[j + 1]:>8.2f} {self.p_values[j + 1]:>10.3e} "
                f"{self.feature_iv[j]:>10.5f} {int(self.feature_n_bins[j]):>5d}"
            )
        return "\n".join(lines)


def version(binary: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Return version and default PDO scaling metadata from the compiled binary."""
    exe = find_binary(binary)
    return _run_cli_json([str(exe), "version"])


def demo(
    *,
    n: int = 10_000,
    features: int = 8,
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
    rho: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> CreditscoreResult:
    """Run the Rust CLI self-contained synthetic credit portfolio demo."""
    exe = find_binary(binary)
    cmd = [
        str(exe),
        "demo",
        "--n",
        str(int(n)),
        "--features",
        str(int(features)),
        "--json",
        *_build_common_args(
            l2_lambda=l2_lambda,
            min_bins=min_bins,
            max_bins=max_bins,
            min_bin_size=min_bin_size,
            max_prebins=max_prebins,
            bootstrap_reps=bootstrap_reps,
            seed=seed,
            target_score=target_score,
            target_odds=target_odds,
            pdo=pdo,
            hl_groups=hl_groups,
            rho=rho,
            threads=threads,
        ),
    ]
    return CreditscoreResult.from_json(_run_cli_json(cmd))


def estimate_csv(
    input_csv: str | os.PathLike[str],
    *,
    target: str | None = None,
    expected_csv: str | os.PathLike[str] | None = None,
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
    rho: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> CreditscoreResult:
    """Run ``creditscore estimate`` directly on an existing CSV file on disk."""
    exe = find_binary(binary)
    in_path = Path(input_csv).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {in_path}")

    with tempfile.TemporaryDirectory(prefix="creditscore_py_") as tmpdir:
        out_json = Path(tmpdir) / "report.json"
        cmd = [
            str(exe),
            "estimate",
            "--input",
            str(in_path),
            "--output",
            str(out_json),
            *_build_common_args(
                l2_lambda=l2_lambda,
                min_bins=min_bins,
                max_bins=max_bins,
                min_bin_size=min_bin_size,
                max_prebins=max_prebins,
                bootstrap_reps=bootstrap_reps,
                seed=seed,
                target_score=target_score,
                target_odds=target_odds,
                pdo=pdo,
                hl_groups=hl_groups,
                rho=rho,
                threads=threads,
            ),
        ]
        if target is not None:
            cmd.extend(["--target", str(target)])
        if expected_csv is not None:
            exp_path = Path(expected_csv).expanduser()
            if not exp_path.is_file():
                raise FileNotFoundError(f"Expected baseline CSV file not found: {exp_path}")
            cmd.extend(["--expected", str(exp_path)])

        payload = _run_cli_json(cmd, output_json=out_json)
    return CreditscoreResult.from_json(payload)


def estimate(
    X: Any,
    y: Any,
    *,
    feature_names: Sequence[str] | None = None,
    expected_X: Any | None = None,
    expected_y: Any | None = None,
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
    rho: float | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> CreditscoreResult:
    """Fit an optimal WoE + L2 logistic PDO scorecard via the Rust ``creditscore`` CLI.

    Parameters
    ----------
    X : array-like or pandas.DataFrame of shape (n_obs, n_features)
        Numeric risk features; ``np.nan`` entries are isolated into a dedicated
        missing bin during optimal monotonic WoE binning.
    y : array-like of shape (n_obs,)
        Binary default indicator (``0`` = good / non-default, ``1`` = bad / default).
    feature_names : sequence of str, optional
        Feature labels; inferred from ``X.columns`` for DataFrames or defaulted
        to ``x0, x1, ...``.
    expected_X : array-like of shape (n_expected, n_features), optional
        Baseline portfolio features for out-of-sample PSI calculation.
    expected_y : array-like of shape (n_expected,), optional
        Optional binary outcomes for ``expected_X`` (zeros filled if omitted).
    l2_lambda : float, default 1.0
        L2 ridge regularization strength (intercept is unpenalized).
    min_bins, max_bins : int, default 2, 6
        Minimum and maximum monotonic numeric bins per feature.
    min_bin_size : float, default 0.05
        Minimum population share per bin.
    max_prebins : int or None, default 64
        Maximum tie-aware pre-bins per feature (``None`` or ``0`` = exact all unique).
    bootstrap_reps : int, default 200
        Deterministic stratified bootstrap replicates (``0`` disables bootstrap).
    seed : int, default 42
        PRNG seed for deterministic bootstrap resampling.
    target_score, target_odds, pdo : float, default 600.0, 50.0, 20.0
        Points-to-Double-the-Odds (PDO) scorecard scaling parameters.
    hl_groups : int, default 10
        Number of Hosmer-Lemeshow calibration groups / backtest deciles.
    rho : float, optional
        Fixed Vasicek asset correlation in ``(0, 1)``; ``None`` uses Basel Corporate IRB.
    threads : int, default 0
        Worker thread count (``0`` uses available hardware concurrency).
    binary : str or Path, optional
        Explicit path to the compiled ``creditscore`` binary.

    Returns
    -------
    CreditscoreResult
        Structured estimation, validation, Basel backtest, and bootstrap result
        with NumPy arrays and vectorized ``transform_woe`` / ``score`` / ``predict_pd``.
    """
    exe = find_binary(binary)
    x_arr, names = _extract_matrix_and_names(X, feature_names)
    y_arr = _extract_binary_target(y, x_arr.shape[0], require_both_classes=True)
    target_name = _choose_target_name(names)

    exp_x_arr: np.ndarray | None = None
    exp_y_arr: np.ndarray | None = None
    if expected_X is not None:
        exp_x_arr, exp_names = _extract_matrix_and_names(expected_X, names)
        if exp_x_arr.shape[1] != x_arr.shape[1]:
            raise ValueError(
                f"expected_X has {exp_x_arr.shape[1]} features, expected {x_arr.shape[1]}"
            )
        _ = exp_names
        if expected_y is not None:
            exp_y_arr = _extract_binary_target(
                expected_y, exp_x_arr.shape[0], require_both_classes=False
            )
        else:
            exp_y_arr = np.zeros(exp_x_arr.shape[0], dtype=np.int64)

    with tempfile.TemporaryDirectory(prefix="creditscore_py_") as tmpdir:
        tmp = Path(tmpdir)
        in_csv = tmp / "input.csv"
        out_json = tmp / "report.json"
        _write_csv(in_csv, x_arr, y_arr, names, target_name)

        cmd = [
            str(exe),
            "estimate",
            "--input",
            str(in_csv),
            "--target",
            target_name,
            "--output",
            str(out_json),
            *_build_common_args(
                l2_lambda=l2_lambda,
                min_bins=min_bins,
                max_bins=max_bins,
                min_bin_size=min_bin_size,
                max_prebins=max_prebins,
                bootstrap_reps=bootstrap_reps,
                seed=seed,
                target_score=target_score,
                target_odds=target_odds,
                pdo=pdo,
                hl_groups=hl_groups,
                rho=rho,
                threads=threads,
            ),
        ]

        if exp_x_arr is not None and exp_y_arr is not None:
            exp_csv = tmp / "expected.csv"
            _write_csv(exp_csv, exp_x_arr, exp_y_arr, names, target_name)
            cmd.extend(["--expected", str(exp_csv)])

        payload = _run_cli_json(cmd, output_json=out_json)

    return CreditscoreResult.from_json(payload)


def _run_example() -> None:
    rng = np.random.default_rng(42)
    n = 2_000
    fico = np.clip(rng.normal(685.0, 55.0, size=n), 480.0, 850.0)
    dti = np.clip(rng.normal(0.34, 0.14, size=n), 0.02, 0.95)
    ltv = np.clip(rng.normal(0.72, 0.16, size=n), 0.10, 1.25)
    util = np.clip(rng.normal(0.42, 0.22, size=n), 0.0, 1.0)
    util[rng.random(n) < 0.02] = np.nan

    eta = (
        -2.2
        - 0.014 * (fico - 685.0)
        + 4.2 * (dti - 0.34)
        + 2.8 * (ltv - 0.72)
        + 2.2 * np.nan_to_num(util - 0.42)
    )
    y = (rng.random(n) < _stable_sigmoid(eta)).astype(np.int64)
    X = np.column_stack([fico, dti, ltv, util])

    fit = estimate(
        X,
        y,
        feature_names=["fico_score", "dti_ratio", "ltv_ratio", "credit_utilization"],
        l2_lambda=1.0,
        bootstrap_reps=50,
        seed=42,
    )
    print(fit.summary())
    sample_scores = fit.score(X[:5])
    sample_pds = fit.predict_pd(X[:5])
    print("\nFirst 5 applicant exact PDO scores:", np.round(sample_scores, 2))
    print("First 5 applicant calibrated PDs:  ", np.round(sample_pds, 5))


if __name__ == "__main__":
    if "--doctest" in sys.argv[1:]:
        import doctest

        failures, tests = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _run_example()
