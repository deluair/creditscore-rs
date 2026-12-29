//! Integration tests for the zero-dependency `creditscore` CLI binary.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use creditscore_core::io::{write_csv_dataset, Dataset};
use creditscore_core::linalg::Matrix;
use creditscore_core::rng::Xoshiro256PlusPlus;
use creditscore_core::special::sigmoid;

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_creditscore")
}

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "creditscore_cli_test_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_synthetic_csv(path: &Path, n: usize, p: usize, seed: u64, target_col: &str) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut data = vec![0.0_f64; n * p];
    let mut y = vec![0u8; n];
    for i in 0..n {
        let mut eta = -1.6;
        for j in 0..p {
            let z = rng.next_standard_normal();
            let w = if j % 2 == 0 { -0.7 } else { 0.55 };
            eta += w * z;
            data[i * p + j] = 100.0 + 15.0 * z + (j as f64) * 5.0;
        }
        y[i] = u8::from(rng.next_f64() < sigmoid(eta));
    }
    let names = (0..p).map(|j| format!("x_{j}")).collect();
    let mat = Matrix::from_vec(n, p, data).unwrap();
    let ds = Dataset::new(names, mat, y, None).unwrap();
    write_csv_dataset(path, &ds, target_col).unwrap();
}

#[test]
fn cli_help_and_version_succeed() {
    let out_help = Command::new(bin_path()).arg("help").output().unwrap();
    assert!(out_help.status.success(), "help failed: {:?}", out_help);
    let stdout_help = String::from_utf8_lossy(&out_help.stdout);
    assert!(stdout_help.contains("USAGE:"));
    assert!(stdout_help.contains("estimate"));
    assert!(stdout_help.contains("parity"));
    assert!(stdout_help.contains("bench"));
    assert!(stdout_help.contains("demo"));

    let out_ver = Command::new(bin_path()).arg("version").output().unwrap();
    assert!(out_ver.status.success(), "version failed: {:?}", out_ver);
    let stdout_ver = String::from_utf8_lossy(&out_ver.stdout);
    assert!(stdout_ver.contains("\"crate\": \"creditscore-cli\""));
    assert!(stdout_ver.contains("\"default_pdo\": 20"));
}

#[test]
fn cli_demo_table_and_json_output() {
    let dir = make_temp_dir("demo");
    let out_json_path = dir.join("demo.json");

    let out_table = Command::new(bin_path())
        .args([
            "demo",
            "--n",
            "300",
            "--features",
            "4",
            "--bootstrap-reps",
            "10",
            "--threads",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        out_table.status.success(),
        "demo table failed: {}",
        String::from_utf8_lossy(&out_table.stderr)
    );
    let txt = String::from_utf8_lossy(&out_table.stdout);
    assert!(txt.contains("PDO Scaling:"));
    assert!(txt.contains("Discrimination: AUROC ="));
    assert!(txt.contains("Basel Backtest:"));
    assert!(txt.contains("Bootstrap (B=10"));

    let out_json = Command::new(bin_path())
        .args([
            "demo",
            "--n",
            "300",
            "--features",
            "4",
            "--bootstrap-reps",
            "10",
            "--json",
            "--output",
            out_json_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_json.status.success(),
        "demo json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_txt = fs::read_to_string(&out_json_path).unwrap();
    assert!(json_txt.contains("\"command\": \"demo\""));
    assert!(json_txt.contains("\"scorecard\":"));
    assert!(json_txt.contains("\"validation\":"));
    assert!(json_txt.contains("\"backtest\":"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_estimate_with_expected_and_custom_target() {
    let dir = make_temp_dir("estimate");
    let train_csv = dir.join("train.csv");
    let baseline_csv = dir.join("baseline.csv");
    let out_json = dir.join("estimate_out.json");

    write_synthetic_csv(&train_csv, 400, 4, 11, "bad_flag");
    write_synthetic_csv(&baseline_csv, 300, 4, 22, "bad_flag");

    let output = Command::new(bin_path())
        .args([
            "estimate",
            "--input",
            train_csv.to_str().unwrap(),
            "--expected",
            baseline_csv.to_str().unwrap(),
            "--target",
            "bad_flag",
            "--lambda",
            "1.5",
            "--bootstrap-reps",
            "12",
            "--threads",
            "2",
            "--output",
            out_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "estimate failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file_text = fs::read_to_string(&out_json).unwrap();
    assert!(file_text.contains("\"command\": \"estimate\""));
    assert!(file_text.contains("\"n_obs\": 400"));
    assert!(file_text.contains("\"n_features\": 4"));
    assert!(file_text.contains("\"psi\":"));
    assert!(file_text.contains("\"bootstrap\":"));

    let stdout_text = String::from_utf8_lossy(&output.stdout);
    assert!(stdout_text.contains("\"command\": \"estimate\""));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_parity_emits_expected_sections() {
    let dir = make_temp_dir("parity");
    let input_csv = dir.join("parity_in.csv");
    let out_json = dir.join("parity_out.json");

    write_synthetic_csv(&input_csv, 450, 4, 42, "default");

    let output = Command::new(bin_path())
        .args([
            "parity",
            "--input",
            input_csv.to_str().unwrap(),
            "--lambda",
            "1.0",
            "--bootstrap-reps",
            "10",
            "--threads",
            "2",
            "--output",
            out_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "parity failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file_text = fs::read_to_string(&out_json).unwrap();
    assert!(file_text.contains("\"command\": \"parity\""));
    assert!(file_text.contains("\"woe_logistic\":"));
    assert!(file_text.contains("\"raw_logistic_l2\":"));
    assert!(file_text.contains("\"raw_logistic_mle\":"));
    assert!(file_text.contains("\"reference_backtest\":"));
    assert!(file_text.contains("\"vasicek_p_exact_upper\":"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_bench_runs_cold_and_warm_timings() {
    let dir = make_temp_dir("bench");
    let input_csv = dir.join("bench_in.csv");
    let out_json = dir.join("bench_out.json");

    write_synthetic_csv(&input_csv, 400, 4, 77, "default");

    let output = Command::new(bin_path())
        .args([
            "bench",
            "--input",
            input_csv.to_str().unwrap(),
            "--runs",
            "2",
            "--warmup",
            "1",
            "--bootstrap-reps",
            "10",
            "--threads",
            "2",
            "--output",
            out_json.to_str().unwrap(),
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "bench failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let file_text = fs::read_to_string(&out_json).unwrap();
    assert!(file_text.contains("\"command\": \"bench\""));
    assert!(file_text.contains("\"median_ms\":"));
    assert!(file_text.contains("\"scale_ms_median\":"));
    assert!(file_text.contains("\"threads_scaling\":"));
    assert!(file_text.contains("\"threads_1_ms\":"));
    assert!(file_text.contains("\"threads_n_ms\":"));
    assert!(file_text.contains("\"cold_end_to_end_ms\":"));
    assert!(file_text.contains("\"stage_medians_ms\":"));
    assert!(file_text.contains("\"estimates\":"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() {
    let bad_cases: &[&[&str]] = &[
        &["nonexistent_cmd"],
        &["estimate"],
        &["parity"],
        &["bench"],
        &["demo", "--unknown-flag"],
        &["demo", "--lambda"],
        &["demo", "--lambda", "not_a_float"],
        &["demo", "--lambda", "nan"],
        &["demo", "--runs", "0"],
        &["demo", "--n", "10"],
        &["demo", "--features", "0"],
        &["demo", "--bootstrap-reps", "1"],
        &["estimate", "--input", "/nonexistent/path/to/missing.csv"],
        &["demo", "--lambda", "-1.0"],
    ];

    for args in bad_cases {
        let out = Command::new(bin_path()).args(*args).output().unwrap();
        assert!(
            !out.status.success(),
            "expected non-zero exit code for args {:?}, got success",
            args
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "expected error message on stderr for args {:?}, got {:?}",
            args,
            stderr
        );
    }
}
