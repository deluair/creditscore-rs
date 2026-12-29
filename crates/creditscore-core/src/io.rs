//! Zero-dependency CSV dataset I/O and structured JSON serialization.
//!
//! Supports RFC-4180 CSV reading/writing with explicit missing-value (`NaN`)
//! handling for empirical credit datasets (e.g., US SBA 7(a), FDIC Call Reports)
//! and deterministic IEEE-754 JSON output for CLI reports and parity harnesses.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{CreditscoreError, Result};
use crate::linalg::Matrix;

/// Options controlling CSV dataset ingestion.
#[derive(Debug, Clone)]
pub struct CsvOptions {
    /// Column delimiter byte (default `b','`).
    pub delimiter: u8,
    /// Whether the first row contains column headers (default `true`).
    pub has_header: bool,
    /// Column name or 0-based index of the binary default target $y \in \{0, 1\}$.
    pub target_column: String,
    /// Optional explicit list of feature columns to load (when `None`, loads all non-target columns).
    pub feature_columns: Option<Vec<String>>,
    /// Case-insensitive tokens interpreted as missing numeric values (`f64::NAN`).
    pub missing_tokens: Vec<String>,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            delimiter: b',',
            has_header: true,
            target_column: "default".to_string(),
            feature_columns: None,
            missing_tokens: vec![
                String::new(),
                "NA".to_string(),
                "NaN".to_string(),
                "NULL".to_string(),
                "null".to_string(),
                ".".to_string(),
            ],
        }
    }
}

/// Tabular credit scoring dataset holding numeric features (possibly with `NaN`)
/// and binary default outcomes $y \in \{0, 1\}$.
#[derive(Debug, Clone)]
pub struct Dataset {
    /// Ordered feature names of length `features.ncols()`.
    pub feature_names: Vec<String>,
    /// Numeric design matrix of shape `(n_obs, n_features)`; missing values encoded as `f64::NAN`.
    pub features: Matrix,
    /// Binary default outcomes of length `n_obs` (`0` = good, `1` = bad).
    pub targets: Vec<u8>,
    /// Optional positive sample weights of length `n_obs`.
    pub weights: Option<Vec<f64>>,
}

impl Dataset {
    /// Construct and validate a [`Dataset`] from its constituent parts.
    pub fn new(
        feature_names: Vec<String>,
        features: Matrix,
        targets: Vec<u8>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self> {
        if features.nrows() == 0 || features.ncols() == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: "Dataset::new".to_string(),
            });
        }
        if feature_names.len() != features.ncols() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "feature_names length {} != ncols {}",
                    feature_names.len(),
                    features.ncols()
                ),
            });
        }
        if targets.len() != features.nrows() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "targets length {} != nrows {}",
                    targets.len(),
                    features.nrows()
                ),
            });
        }
        for (i, &y) in targets.iter().enumerate() {
            if y > 1 {
                return Err(CreditscoreError::DegenerateTarget {
                    detail: format!("target[{i}] = {y} is not in {{0, 1}}"),
                });
            }
        }
        if let Some(ref w) = weights {
            if w.len() != features.nrows() {
                return Err(CreditscoreError::DimensionMismatch {
                    detail: format!("weights length {} != nrows {}", w.len(), features.nrows()),
                });
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi <= 0.0 {
                    return Err(CreditscoreError::InvalidParameter {
                        name: "weights".to_string(),
                        detail: format!("weights[{i}] = {wi} must be finite and > 0"),
                    });
                }
            }
        }
        Ok(Self {
            feature_names,
            features,
            targets,
            weights,
        })
    }

    /// Number of observations $N$.
    pub fn n_obs(&self) -> usize {
        self.features.nrows()
    }

    /// Number of features $p$.
    pub fn n_features(&self) -> usize {
        self.features.ncols()
    }
}

/// Parse a single RFC-4180 CSV line using delimiter byte `delim`.
fn parse_csv_line(line: &str, delim: u8, line_no: usize) -> Result<Vec<String>> {
    let bytes = line.as_bytes();
    let mut fields = Vec::new();
    let mut cur = Vec::new();
    let mut i = 0usize;
    let n = bytes.len();

    loop {
        cur.clear();
        if i < n && bytes[i] == b'"' {
            i += 1;
            let mut closed = false;
            while i < n {
                if bytes[i] == b'"' {
                    if i + 1 < n && bytes[i + 1] == b'"' {
                        cur.push(b'"');
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    cur.push(bytes[i]);
                    i += 1;
                }
            }
            if !closed {
                return Err(CreditscoreError::ParseError {
                    line: line_no,
                    detail: "unterminated quoted CSV field".to_string(),
                });
            }
            let s = String::from_utf8(cur.clone()).map_err(|e| CreditscoreError::ParseError {
                line: line_no,
                detail: format!("invalid UTF-8 in quoted CSV field: {e}"),
            })?;
            fields.push(s);
            if i < n {
                if bytes[i] == delim {
                    i += 1;
                    continue;
                }
                return Err(CreditscoreError::ParseError {
                    line: line_no,
                    detail: format!(
                        "unexpected character '{}' after closing quote",
                        bytes[i] as char
                    ),
                });
            }
            break;
        } else {
            let start = i;
            while i < n && bytes[i] != delim {
                i += 1;
            }
            fields.push(line[start..i].to_string());
            if i < n && bytes[i] == delim {
                i += 1;
                continue;
            }
            break;
        }
    }

    Ok(fields)
}

fn resolve_column_index(
    spec: &str,
    headers: &[String],
    has_header: bool,
    line: usize,
) -> Result<usize> {
    if has_header {
        if let Some(pos) = headers.iter().position(|h| h == spec) {
            return Ok(pos);
        }
    }
    if let Ok(idx) = spec.parse::<usize>() {
        if idx < headers.len() {
            return Ok(idx);
        }
    }
    Err(CreditscoreError::ParseError {
        line,
        detail: format!("column `{spec}` not found in CSV schema"),
    })
}

fn parse_binary_target(raw: &str, line_no: usize) -> Result<u8> {
    let trimmed = raw.trim();
    match trimmed {
        "0" | "0.0" => Ok(0),
        "1" | "1.0" => Ok(1),
        _ => {
            if let Ok(v) = trimmed.parse::<f64>() {
                if v == 0.0 {
                    return Ok(0);
                }
                if v == 1.0 {
                    return Ok(1);
                }
            }
            Err(CreditscoreError::DegenerateTarget {
                detail: format!("line {line_no}: target `{trimmed}` is not binary 0 or 1"),
            })
        }
    }
}

/// Fast zero-allocation span splitter for unquoted CSV rows (`!line.as_bytes().contains(&b'"')`).
#[inline]
fn split_unquoted_csv_ranges(line: &str, delim: u8, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if bytes[i] == delim {
            out.push((start, i));
            start = i + 1;
        }
        i += 1;
    }
    out.push((start, n));
}

#[inline]
fn parse_feature_cell(
    raw_field: &str,
    col_name: &str,
    cur_line: usize,
    empty_is_missing: bool,
    missing_nonempty: &[&str],
    any_missing_starts_numeric: bool,
) -> Result<f64> {
    let raw = raw_field.trim();
    if raw.is_empty() {
        if empty_is_missing {
            return Ok(f64::NAN);
        }
        return Err(CreditscoreError::ParseError {
            line: cur_line,
            detail: format!("empty cell in column `{col_name}`"),
        });
    }
    let first = raw.as_bytes()[0];
    let fast_numeric =
        !any_missing_starts_numeric && (first.is_ascii_digit() || first == b'-' || first == b'+');
    if !fast_numeric
        && missing_nonempty
            .iter()
            .any(|tok| raw.eq_ignore_ascii_case(tok))
    {
        return Ok(f64::NAN);
    }
    let val: f64 = raw.parse().map_err(|_| CreditscoreError::ParseError {
        line: cur_line,
        detail: format!("cannot parse `{raw}` as f64 in column `{col_name}`"),
    })?;
    if val.is_infinite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: format!("CSV line {cur_line} column `{col_name}`"),
        });
    }
    Ok(val)
}

/// Load a [`Dataset`] from a CSV file on disk using reusable line/range buffers
/// (zero per-row or per-cell heap allocations on unquoted numeric data).
pub fn read_csv_dataset(path: &Path, options: &CsvOptions) -> Result<Dataset> {
    if options.delimiter == b'"' || options.delimiter == b'\n' || options.delimiter == b'\r' {
        return Err(CreditscoreError::InvalidParameter {
            name: "delimiter".to_string(),
            detail: "CSV delimiter cannot be quote or newline".to_string(),
        });
    }

    let file = File::open(path)?;
    let approx_bytes = file.metadata().ok().map_or(0usize, |m| m.len() as usize);
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut line_buf = String::with_capacity(1024);

    // Locate first non-empty line.
    let mut line_no = 0usize;
    let first_line = loop {
        line_buf.clear();
        let n_read = reader.read_line(&mut line_buf)?;
        if n_read == 0 {
            return Err(CreditscoreError::EmptyInput {
                context: format!("io::read_csv_dataset({})", path.display()),
            });
        }
        line_no += 1;
        let trimmed = line_buf.trim_end_matches(['\r', '\n']);
        if !trimmed.is_empty() {
            break trimmed.to_string();
        }
    };

    let first_clean = first_line.strip_prefix('\u{feff}').unwrap_or(&first_line);
    let first_fields = parse_csv_line(first_clean, options.delimiter, line_no)?;
    let ncols = first_fields.len();
    if ncols < 2 {
        return Err(CreditscoreError::ParseError {
            line: line_no,
            detail: format!("CSV requires at least 2 columns (features + target), found {ncols}"),
        });
    }

    let headers: Vec<String> = if options.has_header {
        first_fields.iter().map(|s| s.trim().to_string()).collect()
    } else {
        (0..ncols).map(|i| format!("col_{i}")).collect()
    };

    let target_idx = resolve_column_index(
        &options.target_column,
        &headers,
        options.has_header,
        line_no,
    )?;

    let feature_indices: Vec<usize> = match options.feature_columns {
        Some(ref specs) => {
            if specs.is_empty() {
                return Err(CreditscoreError::EmptyInput {
                    context: "CsvOptions::feature_columns".to_string(),
                });
            }
            let mut idxs = Vec::with_capacity(specs.len());
            for spec in specs {
                let idx = resolve_column_index(spec, &headers, options.has_header, line_no)?;
                if idx == target_idx {
                    return Err(CreditscoreError::InvalidParameter {
                        name: "feature_columns".to_string(),
                        detail: format!("feature column `{spec}` overlaps target column"),
                    });
                }
                idxs.push(idx);
            }
            idxs
        }
        None => (0..ncols).filter(|&i| i != target_idx).collect(),
    };

    let feature_names: Vec<String> = feature_indices
        .iter()
        .map(|&i| headers[i].clone())
        .collect();
    let p = feature_names.len();
    if p == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "io::read_csv_dataset (no feature columns selected)".to_string(),
        });
    }

    let empty_is_missing = options.missing_tokens.iter().any(|s| s.trim().is_empty());
    let missing_nonempty: Vec<&str> = options
        .missing_tokens
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let any_missing_starts_numeric = missing_nonempty.iter().any(|tok| {
        let b = tok.as_bytes()[0];
        b.is_ascii_digit() || b == b'-' || b == b'+'
    });

    let est_rows = if approx_bytes > 0 {
        (approx_bytes / (ncols.saturating_mul(6).max(16))).max(16)
    } else {
        64
    };

    let mut flat_features: Vec<f64> = Vec::with_capacity(est_rows.saturating_mul(p));
    let mut targets: Vec<u8> = Vec::with_capacity(est_rows);
    let mut field_ranges: Vec<(usize, usize)> = Vec::with_capacity(ncols);

    if !options.has_header {
        if first_fields.len() != ncols {
            return Err(CreditscoreError::ParseError {
                line: line_no,
                detail: format!("expected {ncols} columns, got {}", first_fields.len()),
            });
        }
        targets.push(parse_binary_target(&first_fields[target_idx], line_no)?);
        for &col_idx in &feature_indices {
            flat_features.push(parse_feature_cell(
                &first_fields[col_idx],
                &headers[col_idx],
                line_no,
                empty_is_missing,
                &missing_nonempty,
                any_missing_starts_numeric,
            )?);
        }
    }

    loop {
        line_buf.clear();
        let n_read = reader.read_line(&mut line_buf)?;
        if n_read == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line_buf.trim_end_matches(['\r', '\n']);
        if trimmed.trim().is_empty() {
            continue;
        }
        if !trimmed.as_bytes().contains(&b'"') {
            split_unquoted_csv_ranges(trimmed, options.delimiter, &mut field_ranges);
            if field_ranges.len() != ncols {
                return Err(CreditscoreError::ParseError {
                    line: line_no,
                    detail: format!("expected {ncols} columns, got {}", field_ranges.len()),
                });
            }
            let (ts, te) = field_ranges[target_idx];
            targets.push(parse_binary_target(&trimmed[ts..te], line_no)?);
            for &col_idx in &feature_indices {
                let (fs, fe) = field_ranges[col_idx];
                flat_features.push(parse_feature_cell(
                    &trimmed[fs..fe],
                    &headers[col_idx],
                    line_no,
                    empty_is_missing,
                    &missing_nonempty,
                    any_missing_starts_numeric,
                )?);
            }
        } else {
            let owned_fields = parse_csv_line(trimmed, options.delimiter, line_no)?;
            if owned_fields.len() != ncols {
                return Err(CreditscoreError::ParseError {
                    line: line_no,
                    detail: format!("expected {ncols} columns, got {}", owned_fields.len()),
                });
            }
            targets.push(parse_binary_target(&owned_fields[target_idx], line_no)?);
            for &col_idx in &feature_indices {
                flat_features.push(parse_feature_cell(
                    &owned_fields[col_idx],
                    &headers[col_idx],
                    line_no,
                    empty_is_missing,
                    &missing_nonempty,
                    any_missing_starts_numeric,
                )?);
            }
        }
    }

    let n_rows = targets.len();
    if n_rows == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: format!("io::read_csv_dataset({}) (no data rows)", path.display()),
        });
    }

    let features = Matrix::from_vec(n_rows, p, flat_features)?;
    Dataset::new(feature_names, features, targets, None)
}

fn write_csv_field<W: Write>(writer: &mut W, field: &str) -> Result<()> {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        writer.write_all(b"\"")?;
        for ch in field.chars() {
            if ch == '"' {
                writer.write_all(b"\"\"")?;
            } else {
                let mut buf = [0u8; 4];
                writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
        }
        writer.write_all(b"\"")?;
    } else {
        writer.write_all(field.as_bytes())?;
    }
    Ok(())
}

/// Write a [`Dataset`] to a CSV file on disk.
pub fn write_csv_dataset(path: &Path, dataset: &Dataset, target_column: &str) -> Result<()> {
    if target_column.trim().is_empty() {
        return Err(CreditscoreError::InvalidParameter {
            name: "target_column".to_string(),
            detail: "target_column header must be non-empty".to_string(),
        });
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    for (idx, name) in dataset.feature_names.iter().enumerate() {
        if idx > 0 {
            writer.write_all(b",")?;
        }
        write_csv_field(&mut writer, name)?;
    }
    writer.write_all(b",")?;
    write_csv_field(&mut writer, target_column)?;
    writer.write_all(b"\n")?;

    let n = dataset.n_obs();
    let p = dataset.n_features();
    let data = dataset.features.as_slice();
    for i in 0..n {
        let row = &data[i * p..(i + 1) * p];
        for (j, &v) in row.iter().enumerate() {
            if j > 0 {
                writer.write_all(b",")?;
            }
            if v.is_infinite() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: format!("io::write_csv_dataset row {i} col {j}"),
                });
            }
            if !v.is_nan() {
                write!(writer, "{v}")?;
            }
        }
        writeln!(writer, ",{}", dataset.targets[i])?;
    }

    writer.flush()?;
    Ok(())
}

/// Lightweight zero-dependency JSON value AST for deterministic report serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON signed integer.
    Int(i64),
    /// JSON unsigned integer.
    UInt(u64),
    /// JSON IEEE-754 floating-point number (non-finite values serialize as `null`).
    Float(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object entries `(key, value)`.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serialize to a compact JSON string.
    pub fn to_json_string(&self) -> String {
        let mut buf = String::new();
        self.write_compact(&mut buf);
        buf
    }

    /// Serialize to a pretty-printed JSON string with 2-space indentation.
    pub fn to_json_pretty(&self) -> String {
        let mut buf = String::new();
        self.write_pretty(&mut buf, 0);
        buf
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => out.push_str(&n.to_string()),
            Self::UInt(n) => out.push_str(&n.to_string()),
            Self::Float(x) => {
                if x.is_finite() {
                    let v = if *x == 0.0 { 0.0 } else { *x };
                    out.push_str(&format!("{v}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::Str(s) => write_escaped_json_str(s, out),
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    write_escaped_json_str(k, out);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (idx, item) in items.iter().enumerate() {
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    item.write_pretty(out, indent + 2);
                    if idx + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(entries) if !entries.is_empty() => {
                out.push_str("{\n");
                for (idx, (k, v)) in entries.iter().enumerate() {
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    write_escaped_json_str(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if idx + 1 < entries.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

fn write_escaped_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
