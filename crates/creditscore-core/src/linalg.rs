//! Pure-Rust dense linear algebra, compensated summation, Welford statistics,
//! Cholesky/LU factorizations, and matrix-free Preconditioned Conjugate Gradient (PCG).
//!
//! Reference: `docs/MATH_SPEC.md` §§1, 3.3, 7.

use crate::error::{CreditscoreError, Result};

/// Dense row-major matrix of IEEE-754 `f64` values with shape `(nrows, ncols)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    nrows: usize,
    ncols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Construct a matrix from a flat row-major buffer, validating `data.len() == nrows * ncols`.
    pub fn from_vec(nrows: usize, ncols: usize, data: Vec<f64>) -> Result<Self> {
        let expected =
            nrows
                .checked_mul(ncols)
                .ok_or_else(|| CreditscoreError::DimensionMismatch {
                    detail: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
                })?;
        if data.len() != expected {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "buffer length {} does not match shape ({nrows}, {ncols})",
                    data.len()
                ),
            });
        }
        Ok(Self { nrows, ncols, data })
    }

    /// Allocate a zero-initialized matrix of shape `(nrows, ncols)`.
    pub fn zeros(nrows: usize, ncols: usize) -> Result<Self> {
        let len = nrows
            .checked_mul(ncols)
            .ok_or_else(|| CreditscoreError::DimensionMismatch {
                detail: format!("matrix dimensions {nrows}x{ncols} overflow usize"),
            })?;
        Ok(Self {
            nrows,
            ncols,
            data: vec![0.0; len],
        })
    }

    /// Construct an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        Ok(mat)
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Immutable view of the underlying row-major buffer.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable view of the underlying row-major buffer.
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Bounds-checked element read at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.nrows || col >= self.ncols {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "index ({row}, {col}) out of bounds for shape ({}, {})",
                    self.nrows, self.ncols
                ),
            });
        }
        Ok(self.data[row * self.ncols + col])
    }

    /// Bounds-checked element write at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.nrows || col >= self.ncols {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "index ({row}, {col}) out of bounds for shape ({}, {})",
                    self.nrows, self.ncols
                ),
            });
        }
        self.data[row * self.ncols + col] = value;
        Ok(())
    }

    /// Borrow row `row` as a contiguous slice of length `ncols`.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.nrows {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!("row index {row} out of bounds for nrows={}", self.nrows),
            });
        }
        let start = row * self.ncols;
        Ok(&self.data[start..start + self.ncols])
    }

    /// Extract column `col` into a newly allocated `Vec<f64>` of length `nrows`.
    pub fn column(&self, col: usize) -> Result<Vec<f64>> {
        if col >= self.ncols {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!("column index {col} out of bounds for ncols={}", self.ncols),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            out.push(self.data[r * self.ncols + col]);
        }
        Ok(out)
    }

    /// Compute dense matrix product $C = A B$ using compensated inner products.
    ///
    /// Transposes the right-hand operand so both inner-product slices are stride-1
    /// contiguous while preserving the exact $t = 0 \dots k-1$ summation order.
    pub fn matmul(&self, rhs: &Matrix) -> Result<Matrix> {
        if self.ncols != rhs.nrows {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "matmul shape mismatch: ({}, {}) x ({}, {})",
                    self.nrows, self.ncols, rhs.nrows, rhs.ncols
                ),
            });
        }
        let mut out = Matrix::zeros(self.nrows, rhs.ncols)?;
        let m = self.nrows;
        let k = self.ncols;
        let n = rhs.ncols;
        if m == 0 || k == 0 || n == 0 {
            return Ok(out);
        }
        let rhs_t = rhs.transpose()?;
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let out_row = &mut out.data[i * n..(i + 1) * n];
            for (j, out_cell) in out_row.iter_mut().enumerate() {
                let b_col = &rhs_t.data[j * k..(j + 1) * k];
                let mut sum = 0.0_f64;
                let mut comp = 0.0_f64;
                for (&a_val, &b_val) in a_row.iter().zip(b_col.iter()) {
                    let prod = a_val * b_val;
                    let s = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - s) + prod;
                    } else {
                        comp += (prod - s) + sum;
                    }
                    sum = s;
                }
                *out_cell = sum + comp;
            }
        }
        Ok(out)
    }

    /// Compute matrix-vector product $\mathbf{y} = A \mathbf{x}$.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.ncols != x.len() {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "matvec dimension mismatch: matrix ncols={} vs vector len={}",
                    self.ncols,
                    x.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(self.nrows);
        for r in 0..self.nrows {
            let row = &self.data[r * self.ncols..(r + 1) * self.ncols];
            out.push(dot(row, x)?);
        }
        Ok(out)
    }

    /// Return the transpose $A^\top$.
    pub fn transpose(&self) -> Result<Matrix> {
        let mut out = Matrix::zeros(self.ncols, self.nrows)?;
        for r in 0..self.nrows {
            for c in 0..self.ncols {
                out.data[c * self.nrows + r] = self.data[r * self.ncols + c];
            }
        }
        Ok(out)
    }

    /// Return the trace $\mathrm{tr}(A)$ of a square matrix.
    pub fn trace(&self) -> Result<f64> {
        if self.nrows != self.ncols {
            return Err(CreditscoreError::DimensionMismatch {
                detail: format!(
                    "trace requires square matrix, got ({}, {})",
                    self.nrows, self.ncols
                ),
            });
        }
        let mut diag = Vec::with_capacity(self.nrows);
        for i in 0..self.nrows {
            diag.push(self.data[i * self.ncols + i]);
        }
        Ok(kahan_sum(&diag))
    }
}

/// Lower-triangular Cholesky factor $L$ satisfying $A = L L^\top$.
#[derive(Debug, Clone)]
pub struct CholeskyFactor {
    /// Dimension $d$ of the symmetric positive-definite matrix $A \in \mathbb{R}^{d \times d}$.
    pub dim: usize,
    /// Lower-triangular matrix $L$ stored row-major.
    pub lower: Matrix,
}

/// LU factorization with partial pivoting satisfying $P A = L U$.
#[derive(Debug, Clone)]
pub struct LuFactor {
    /// Dimension $d$ of the square matrix $A \in \mathbb{R}^{d \times d}$.
    pub dim: usize,
    /// Packed $L$ (unit diagonal implicit) and $U$ stored row-major.
    pub lu: Matrix,
    /// Row permutation indices.
    pub pivot: Vec<usize>,
    /// Sign of the permutation (`+1` or `-1`).
    pub sign: i8,
}

/// Configuration for Jacobi-preconditioned Conjugate Gradient (`pcg_solve`).
#[derive(Debug, Clone, Copy)]
pub struct PcgConfig {
    /// Maximum number of CG iterations.
    pub max_iter: usize,
    /// Target Euclidean residual norm $\|A x - b\|_2 \le \text{tol}$.
    pub tol: f64,
    /// Curvature floor below which negative/zero curvature early-stops CG.
    pub curvature_floor: f64,
}

impl Default for PcgConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-12,
            curvature_floor: 1e-30,
        }
    }
}

/// Output from [`pcg_solve`].
#[derive(Debug, Clone)]
pub struct PcgSolution {
    /// Approximate solution vector $x$.
    pub x: Vec<f64>,
    /// Number of CG iterations performed.
    pub iterations: usize,
    /// Final residual Euclidean norm $\|A x - b\|_2$.
    pub residual_norm: f64,
    /// Whether CG stopped early due to non-positive curvature.
    pub hit_non_positive_curvature: bool,
}

/// Kahan-Babuška-Neumaier compensated sum of `values`.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Online Welford accumulator for numerically stable mean and sample variance.
#[derive(Debug, Clone, Copy, Default)]
pub struct WelfordAccumulator {
    count: u64,
    mean: f64,
    m2: f64,
}

impl WelfordAccumulator {
    /// Create an empty accumulator.
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Push a single observation into the accumulator.
    pub fn push(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    /// Number of observations accumulated.
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Sample mean (returns `0.0` if empty).
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Unbiased sample variance with denominator `count - 1` (returns `None` if `count < 2`).
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Population variance with denominator `count` (returns `None` if `count == 0`).
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }
}

/// Online Neumaier compensated addition `(*sum, *comp) += x`.
#[inline(always)]
pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

/// Map a finite IEEE-754 `f64` (`-0.0` canonicalized to `+0.0`) into an order-preserving `u64`.
#[inline(always)]
pub(crate) fn f64_to_ord_u64(x: f64) -> u64 {
    let v = if x == 0.0 { 0.0 } else { x };
    let bits = v.to_bits();
    let mask = ((bits as i64) >> 63) as u64 | (1u64 << 63);
    bits ^ mask
}

/// Invert [`f64_to_ord_u64`] back into the exact IEEE-754 `f64`.
#[inline(always)]
pub(crate) fn ord_u64_to_f64(ord: u64) -> f64 {
    let mask = (((!(ord as i64)) >> 63) as u64) | (1u64 << 63);
    f64::from_bits(ord ^ mask)
}

/// Stable $O(N)$ 8-bit LSB radix sort on `(keys: Vec<u64>, tags: Vec<u8>)` with
/// automatic skip-pass optimization for constant key bytes. Falls back to comparison sort
/// for small inputs (`len < 1024`).
pub(crate) fn stable_radix_sort_u64_u8(keys: &mut Vec<u64>, tags: &mut Vec<u8>) {
    debug_assert_eq!(keys.len(), tags.len());
    let n = keys.len();
    if n <= 1 {
        return;
    }
    if n < 1024 {
        let mut pairs: Vec<(u64, u8)> = keys.iter().copied().zip(tags.iter().copied()).collect();
        pairs.sort_by_key(|p| p.0);
        for (i, (k, t)) in pairs.into_iter().enumerate() {
            keys[i] = k;
            tags[i] = t;
        }
        return;
    }

    let mut keys_buf = vec![0u64; n];
    let mut tags_buf = vec![0u8; n];

    for pass in 0..8u32 {
        let shift = pass * 8;
        let mut counts = [0usize; 256];
        for &k in keys.iter() {
            counts[((k >> shift) & 0xFF) as usize] += 1;
        }
        // Skip pass if all keys share the same byte.
        let mut single_bucket = false;
        for &c in &counts {
            if c == n {
                single_bucket = true;
                break;
            }
        }
        if single_bucket {
            continue;
        }

        let mut offsets = [0usize; 256];
        let mut sum = 0usize;
        for b in 0..256 {
            offsets[b] = sum;
            sum += counts[b];
        }

        for (&k, &t) in keys.iter().zip(tags.iter()) {
            let bucket = ((k >> shift) & 0xFF) as usize;
            let pos = offsets[bucket];
            offsets[bucket] = pos + 1;
            keys_buf[pos] = k;
            tags_buf[pos] = t;
        }
        std::mem::swap(keys, &mut keys_buf);
        std::mem::swap(tags, &mut tags_buf);
    }
}

/// 4x-unrolled inner product for equal-length slices, enabling LLVM SIMD
/// auto-vectorization on Apple Silicon NEON and x86_64 AVX2 while reducing
/// pairwise rounding error via four independent FMA chains.
#[inline(always)]
pub(crate) fn dot_f64_unrolled4(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    for (ca, cb) in (&mut a_chunks).zip(&mut b_chunks) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut rem = 0.0_f64;
    for (&xa, &xb) in a_chunks.remainder().iter().zip(b_chunks.remainder().iter()) {
        rem += xa * xb;
    }
    (s0 + s1) + (s2 + s3) + rem
}

/// 4x-unrolled AXPY update `y[j] += alpha * x[j]` for equal-length slices.
#[inline(always)]
pub(crate) fn axpy_f64_unrolled4(y: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    let mut y_chunks = y.chunks_exact_mut(4);
    let mut x_chunks = x.chunks_exact(4);
    for (cy, cx) in (&mut y_chunks).zip(&mut x_chunks) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (yj, &xj) in y_chunks
        .into_remainder()
        .iter_mut()
        .zip(x_chunks.remainder().iter())
    {
        *yj += alpha * xj;
    }
}

/// Compensated inner product $\mathbf{a}^\top \mathbf{b}$.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!("dot product lengths differ: {} vs {}", a.len(), b.len()),
        });
    }
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = x * y;
        let t = sum + prod;
        if sum.abs() >= prod.abs() {
            comp += (sum - t) + prod;
        } else {
            comp += (prod - t) + sum;
        }
        sum = t;
    }
    Ok(sum + comp)
}

/// Euclidean $\ell_2$ norm $\|\mathbf{v}\|_2$ scaled against overflow/underflow
/// with 4x-unrolled accumulators.
pub fn norm2(v: &[f64]) -> f64 {
    let max_abs = norm_inf(v);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv_max = 1.0 / max_abs;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut chunks = v.chunks_exact(4);
    for c in &mut chunks {
        let r0 = c[0] * inv_max;
        let r1 = c[1] * inv_max;
        let r2 = c[2] * inv_max;
        let r3 = c[3] * inv_max;
        s0 += r0 * r0;
        s1 += r1 * r1;
        s2 += r2 * r2;
        s3 += r3 * r3;
    }
    let mut rem = 0.0_f64;
    for &x in chunks.remainder() {
        let r = x * inv_max;
        rem += r * r;
    }
    max_abs * ((s0 + s1) + (s2 + s3) + rem).sqrt()
}

/// Infinity norm $\|\mathbf{v}\|_\infty = \max_j |v_j|$ with 4x-unrolled reduction.
pub fn norm_inf(v: &[f64]) -> f64 {
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut chunks = v.chunks_exact(4);
    for c in &mut chunks {
        let a0 = c[0].abs();
        let a1 = c[1].abs();
        let a2 = c[2].abs();
        let a3 = c[3].abs();
        if a0.is_nan() || a1.is_nan() || a2.is_nan() || a3.is_nan() {
            return f64::NAN;
        }
        m0 = m0.max(a0);
        m1 = m1.max(a1);
        m2 = m2.max(a2);
        m3 = m3.max(a3);
    }
    let mut m = m0.max(m1).max(m2.max(m3));
    for &x in chunks.remainder() {
        let a = x.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        m = m.max(a);
    }
    m
}

/// Compute Cholesky factorization $A = L L^\top$ for a symmetric positive-definite matrix $A$.
pub fn cholesky(a: &Matrix) -> Result<CholeskyFactor> {
    if a.nrows == 0 || a.ncols == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::cholesky".to_string(),
        });
    }
    if a.nrows != a.ncols {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "cholesky requires square matrix, got ({}, {})",
                a.nrows, a.ncols
            ),
        });
    }
    let d = a.nrows;
    for &v in &a.data {
        if !v.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "linalg::cholesky".to_string(),
            });
        }
    }
    // Check approximate symmetry and symmetrize exact lower triangle.
    for i in 0..d {
        for j in (i + 1)..d {
            let aij = a.data[i * d + j];
            let aji = a.data[j * d + i];
            let scale = 1.0_f64.max(aij.abs()).max(aji.abs());
            if (aij - aji).abs() > 1e-8 * scale {
                return Err(CreditscoreError::InvalidParameter {
                    name: "a".to_string(),
                    detail: format!("matrix is not symmetric at ({i}, {j}): {aij} vs {aji}"),
                });
            }
        }
    }

    let mut lower = Matrix::zeros(d, d)?;
    for i in 0..d {
        for j in 0..=i {
            let a_ij = 0.5 * (a.data[i * d + j] + a.data[j * d + i]);
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for k in 0..j {
                let prod = lower.data[i * d + k] * lower.data[j * d + k];
                let t = sum + prod;
                if sum.abs() >= prod.abs() {
                    comp += (sum - t) + prod;
                } else {
                    comp += (prod - t) + sum;
                }
                sum = t;
            }
            let residual = a_ij - (sum + comp);
            if i == j {
                if !residual.is_finite() || residual <= 0.0 {
                    return Err(CreditscoreError::SingularMatrix {
                        context: format!(
                            "linalg::cholesky non-positive pivot at index {i} ({residual:.3e})"
                        ),
                    });
                }
                lower.data[i * d + j] = residual.sqrt();
            } else {
                let diag = lower.data[j * d + j];
                let entry = residual / diag;
                if !entry.is_finite() {
                    return Err(CreditscoreError::SingularMatrix {
                        context: format!(
                            "linalg::cholesky non-finite factor entry at ({i}, {j}) with pivot {diag:.3e}"
                        ),
                    });
                }
                lower.data[i * d + j] = entry;
            }
        }
    }

    Ok(CholeskyFactor { dim: d, lower })
}

/// Solve $L L^\top \mathbf{x} = \mathbf{b}$ given a [`CholeskyFactor`].
pub fn cholesky_solve(factor: &CholeskyFactor, b: &[f64]) -> Result<Vec<f64>> {
    let d = factor.dim;
    if d == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::cholesky_solve".to_string(),
        });
    }
    if b.len() != d {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!("cholesky_solve rhs len {} != dim {d}", b.len()),
        });
    }
    for &v in b {
        if !v.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "linalg::cholesky_solve".to_string(),
            });
        }
    }
    let l = &factor.lower.data;

    // Forward substitution: L y = b
    let mut y = vec![0.0_f64; d];
    for i in 0..d {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in 0..i {
            let prod = l[i * d + j] * y[j];
            let t = sum + prod;
            if sum.abs() >= prod.abs() {
                comp += (sum - t) + prod;
            } else {
                comp += (prod - t) + sum;
            }
            sum = t;
        }
        let diag = l[i * d + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(CreditscoreError::SingularMatrix {
                context: "linalg::cholesky_solve".to_string(),
            });
        }
        let val = (b[i] - (sum + comp)) / diag;
        if !val.is_finite() {
            return Err(CreditscoreError::SingularMatrix {
                context: "linalg::cholesky_solve overflow".to_string(),
            });
        }
        y[i] = val;
    }

    // Backward substitution: L^T x = y
    let mut x = vec![0.0_f64; d];
    for i in (0..d).rev() {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in (i + 1)..d {
            let prod = l[j * d + i] * x[j];
            let t = sum + prod;
            if sum.abs() >= prod.abs() {
                comp += (sum - t) + prod;
            } else {
                comp += (prod - t) + sum;
            }
            sum = t;
        }
        let val = (y[i] - (sum + comp)) / l[i * d + i];
        if !val.is_finite() {
            return Err(CreditscoreError::SingularMatrix {
                context: "linalg::cholesky_solve back-substitution overflow".to_string(),
            });
        }
        x[i] = val;
    }

    Ok(x)
}

/// Invert a symmetric positive-definite matrix using its [`CholeskyFactor`].
pub fn cholesky_inverse(factor: &CholeskyFactor) -> Result<Matrix> {
    let d = factor.dim;
    if d == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::cholesky_inverse".to_string(),
        });
    }
    let mut inv = Matrix::zeros(d, d)?;
    let mut ej = vec![0.0_f64; d];
    for j in 0..d {
        ej[j] = 1.0;
        let col = cholesky_solve(factor, &ej)?;
        for (i, &val) in col.iter().enumerate() {
            inv.data[i * d + j] = val;
        }
        ej[j] = 0.0;
    }
    // Enforce exact symmetry on the inverted symmetric matrix.
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = 0.5 * (inv.data[i * d + j] + inv.data[j * d + i]);
            inv.data[i * d + j] = avg;
            inv.data[j * d + i] = avg;
        }
    }
    Ok(inv)
}

/// Compute LU factorization with partial pivoting $P A = L U$.
pub fn lu_decompose(a: &Matrix) -> Result<LuFactor> {
    if a.nrows == 0 || a.ncols == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::lu_decompose".to_string(),
        });
    }
    if a.nrows != a.ncols {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "lu_decompose requires square matrix, got ({}, {})",
                a.nrows, a.ncols
            ),
        });
    }
    let d = a.nrows;
    let mut max_entry = 0.0_f64;
    for &v in &a.data {
        if !v.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "linalg::lu_decompose".to_string(),
            });
        }
        max_entry = max_entry.max(v.abs());
    }
    if max_entry == 0.0 {
        return Err(CreditscoreError::SingularMatrix {
            context: "linalg::lu_decompose zero matrix".to_string(),
        });
    }

    let pivot_tol = 1e-15 * max_entry;
    let mut lu = a.clone();
    let mut pivot: Vec<usize> = (0..d).collect();
    let mut sign: i8 = 1;

    for k in 0..d {
        // Locate row with largest absolute value in column k among rows k..d.
        let mut p_row = k;
        let mut p_val = lu.data[k * d + k].abs();
        for i in (k + 1)..d {
            let v = lu.data[i * d + k].abs();
            if v > p_val {
                p_val = v;
                p_row = i;
            }
        }
        if !p_val.is_finite() || p_val <= pivot_tol {
            return Err(CreditscoreError::SingularMatrix {
                context: format!("linalg::lu_decompose near-zero pivot at col {k} ({p_val:.3e})"),
            });
        }
        if p_row != k {
            pivot.swap(k, p_row);
            sign = -sign;
            for j in 0..d {
                lu.data.swap(k * d + j, p_row * d + j);
            }
        }
        let diag = lu.data[k * d + k];
        for i in (k + 1)..d {
            let mult = lu.data[i * d + k] / diag;
            lu.data[i * d + k] = mult;
            for j in (k + 1)..d {
                lu.data[i * d + j] -= mult * lu.data[k * d + j];
            }
        }
    }

    Ok(LuFactor {
        dim: d,
        lu,
        pivot,
        sign,
    })
}

/// Solve $A \mathbf{x} = \mathbf{b}$ given an [`LuFactor`].
pub fn lu_solve(factor: &LuFactor, b: &[f64]) -> Result<Vec<f64>> {
    let d = factor.dim;
    if d == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::lu_solve".to_string(),
        });
    }
    if b.len() != d {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!("lu_solve rhs len {} != dim {d}", b.len()),
        });
    }
    for &v in b {
        if !v.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "linalg::lu_solve".to_string(),
            });
        }
    }
    let lu = &factor.lu.data;

    // Apply row permutation P b and forward substitute L y = P b (unit diagonal).
    let mut y = vec![0.0_f64; d];
    for i in 0..d {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in 0..i {
            let prod = lu[i * d + j] * y[j];
            let t = sum + prod;
            if sum.abs() >= prod.abs() {
                comp += (sum - t) + prod;
            } else {
                comp += (prod - t) + sum;
            }
            sum = t;
        }
        y[i] = b[factor.pivot[i]] - (sum + comp);
    }

    // Backward substitution: U x = y
    let mut x = vec![0.0_f64; d];
    for i in (0..d).rev() {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in (i + 1)..d {
            let prod = lu[i * d + j] * x[j];
            let t = sum + prod;
            if sum.abs() >= prod.abs() {
                comp += (sum - t) + prod;
            } else {
                comp += (prod - t) + sum;
            }
            sum = t;
        }
        let diag = lu[i * d + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(CreditscoreError::SingularMatrix {
                context: "linalg::lu_solve".to_string(),
            });
        }
        let val = (y[i] - (sum + comp)) / diag;
        if !val.is_finite() {
            return Err(CreditscoreError::SingularMatrix {
                context: "linalg::lu_solve back-substitution overflow".to_string(),
            });
        }
        x[i] = val;
    }

    Ok(x)
}

/// Invert a general nonsingular square matrix using its [`LuFactor`].
pub fn lu_inverse(factor: &LuFactor) -> Result<Matrix> {
    let d = factor.dim;
    if d == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::lu_inverse".to_string(),
        });
    }
    let mut inv = Matrix::zeros(d, d)?;
    let mut ej = vec![0.0_f64; d];
    for j in 0..d {
        ej[j] = 1.0;
        let col = lu_solve(factor, &ej)?;
        for (i, &val) in col.iter().enumerate() {
            inv.data[i * d + j] = val;
        }
        ej[j] = 0.0;
    }
    Ok(inv)
}

/// Reusable flat workspace buffers for zero-allocation [`pcg_solve_in_place`] calls
/// across outer Newton-CG iterations.
#[derive(Debug, Clone)]
pub struct PcgWorkspace {
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl PcgWorkspace {
    /// Pre-allocate a PCG workspace for problem dimension `dim`.
    pub fn with_dim(dim: usize) -> Self {
        Self {
            r: vec![0.0_f64; dim],
            z: vec![0.0_f64; dim],
            p: vec![0.0_f64; dim],
            ap: vec![0.0_f64; dim],
        }
    }

    fn ensure_dim(&mut self, dim: usize) {
        if self.r.len() != dim {
            self.r.resize(dim, 0.0);
            self.z.resize(dim, 0.0);
            self.p.resize(dim, 0.0);
            self.ap.resize(dim, 0.0);
        }
    }
}

/// Matrix-free Jacobi-preconditioned Conjugate Gradient solver writing directly into `x_out`
/// using pre-allocated [`PcgWorkspace`] buffers (zero heap allocations).
pub fn pcg_solve_in_place<F>(
    mut matvec: F,
    diag_precond: &[f64],
    b: &[f64],
    config: &PcgConfig,
    ws: &mut PcgWorkspace,
    x_out: &mut [f64],
) -> Result<(usize, f64, bool)>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let d = b.len();
    if d == 0 {
        return Err(CreditscoreError::EmptyInput {
            context: "linalg::pcg_solve".to_string(),
        });
    }
    if diag_precond.len() != d || x_out.len() != d {
        return Err(CreditscoreError::DimensionMismatch {
            detail: format!(
                "pcg_solve dimension mismatch: diag_precond={}, x_out={}, rhs={d}",
                diag_precond.len(),
                x_out.len()
            ),
        });
    }
    if config.max_iter == 0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "max_iter".to_string(),
            detail: "must be >= 1".to_string(),
        });
    }
    if !config.tol.is_finite() || config.tol < 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "tol".to_string(),
            detail: "must be finite and >= 0.0".to_string(),
        });
    }
    for (j, (&m, &bj)) in diag_precond.iter().zip(b.iter()).enumerate() {
        if !m.is_finite() || m <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "diag_precond".to_string(),
                detail: format!("diag_precond[{j}] = {m} must be finite and > 0.0"),
            });
        }
        if !bj.is_finite() {
            return Err(CreditscoreError::NonFiniteValue {
                context: format!("linalg::pcg_solve b[{j}]"),
            });
        }
    }

    ws.ensure_dim(d);
    x_out.fill(0.0);
    ws.r.copy_from_slice(b);
    let mut residual_norm = norm2(&ws.r);
    if residual_norm <= config.tol {
        return Ok((0, residual_norm, false));
    }

    for ((zj, &rj), &mj) in ws.z.iter_mut().zip(ws.r.iter()).zip(diag_precond.iter()) {
        *zj = rj / mj;
    }
    ws.p.copy_from_slice(&ws.z);
    let mut rz = dot(&ws.r, &ws.z)?;

    for iter in 0..config.max_iter {
        matvec(&ws.p, &mut ws.ap)?;
        let p_ap = dot(&ws.p, &ws.ap)?;
        let p_norm_sq = dot(&ws.p, &ws.p)?;

        if !p_ap.is_finite() || p_ap <= config.curvature_floor * p_norm_sq {
            if iter == 0 {
                // Fall back to preconditioned steepest descent M^{-1} b.
                x_out.copy_from_slice(&ws.z);
            }
            return Ok((iter, residual_norm, true));
        }

        let alpha = rz / p_ap;
        axpy_f64_unrolled4(x_out, alpha, &ws.p);
        axpy_f64_unrolled4(&mut ws.r, -alpha, &ws.ap);

        residual_norm = norm2(&ws.r);
        if residual_norm <= config.tol {
            return Ok((iter + 1, residual_norm, false));
        }

        for ((zj, &rj), &mj) in ws.z.iter_mut().zip(ws.r.iter()).zip(diag_precond.iter()) {
            *zj = rj / mj;
        }
        let rz_new = dot(&ws.r, &ws.z)?;
        if !rz_new.is_finite() || rz_new <= 0.0 {
            return Ok((iter + 1, residual_norm, true));
        }

        let beta = rz_new / rz;
        for j in 0..d {
            ws.p[j] = ws.z[j] + beta * ws.p[j];
        }
        rz = rz_new;
    }

    Ok((config.max_iter, residual_norm, false))
}

/// Matrix-free Jacobi-preconditioned Conjugate Gradient solver for $A \mathbf{x} = \mathbf{b}$.
pub fn pcg_solve<F>(
    matvec: F,
    diag_precond: &[f64],
    b: &[f64],
    config: &PcgConfig,
) -> Result<PcgSolution>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let d = b.len();
    let mut ws = PcgWorkspace::with_dim(d);
    let mut x = vec![0.0_f64; d];
    let (iterations, residual_norm, hit_non_positive_curvature) =
        pcg_solve_in_place(matvec, diag_precond, b, config, &mut ws, &mut x)?;
    Ok(PcgSolution {
        x,
        iterations,
        residual_norm,
        hit_non_positive_curvature,
    })
}
