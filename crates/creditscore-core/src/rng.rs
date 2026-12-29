//! Deterministic pure-Rust pseudorandom number generators (`SplitMix64` and `Xoshiro256PlusPlus`).
//!
//! Designed for thread-count-invariant parallel bootstrap resampling and
//! deterministic simulation datasets with zero external dependencies.

use crate::error::{CreditscoreError, Result};

/// SplitMix64 generator used for state expansion and deterministic sub-stream seeding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a new `SplitMix64` generator from an arbitrary 64-bit seed.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance the generator and return the next uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Xoshiro256++ pseudorandom number generator (Blackman & Vigna, 2021).
///
/// Period $2^{256} - 1$; passes BigCrush and PractRand with zero external dependencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
    cached_normal: Option<f64>,
}

impl Xoshiro256PlusPlus {
    /// Seed a new generator deterministically via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            cached_normal: None,
        }
    }

    /// Derive a deterministic, independent generator for parallel stream `stream_index`.
    ///
    /// Guarantees bit-for-bit identical replicates across single- and multi-threaded runs.
    pub fn derive_stream(base_seed: u64, stream_index: u64) -> Self {
        let mixed = SplitMix64::new(base_seed ^ stream_index.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .next_u64();
        Self::seed_from_u64(mixed)
    }

    /// Return the next uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Return a uniform `f64` in `[0.0, 1.0)` with full 53-bit significand precision.
    pub fn next_f64(&mut self) -> f64 {
        const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_53
    }

    /// Return a uniform `usize` in `[0, upper)` using Lemire's divisionless multiply-high
    /// unbiased rejection sampling (2019).
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "upper".to_string(),
                detail: "range upper bound must be >= 1".to_string(),
            });
        }
        let bound = upper as u64;
        let mut x = self.next_u64();
        let mut m = (x as u128) * (bound as u128);
        let mut l = m as u64;
        if l < bound {
            let t = bound.wrapping_neg() % bound;
            while l < t {
                x = self.next_u64();
                m = (x as u128) * (bound as u128);
                l = m as u64;
            }
        }
        Ok((m >> 64) as usize)
    }

    /// Divisionless unbiased `u32` range draw in `[0, bound)` given a raw 32-bit uniform `r`,
    /// falling back to `self.next_u64()` only in the negligible rejection tail (`P < bound / 2^32`).
    #[inline(always)]
    pub(crate) fn map_u32_range(&mut self, r: u32, bound: u32) -> usize {
        debug_assert!(bound > 0);
        let b64 = bound as u64;
        let mut m = (r as u64) * b64;
        let mut l = m as u32;
        if l < bound {
            let t = bound.wrapping_neg() % bound;
            while l < t {
                let x = self.next_u64() as u32;
                m = (x as u64) * b64;
                l = m as u32;
            }
        }
        (m >> 32) as usize
    }

    /// Return a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia's polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.cached_normal = Some(v * scale);
                return u * scale;
            }
        }
    }

    /// Return a normal $\mathcal{N}(\mu, \sigma^2)$ variate.
    pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
        if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "normal".to_string(),
                detail: "mean must be finite and std_dev must be finite and >= 0".to_string(),
            });
        }
        Ok(mean + std_dev * self.next_standard_normal())
    }

    /// Return a $\mathrm{Gamma}(\text{shape}, \text{scale})$ variate via Marsaglia & Tsang (2000).
    pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
        if !shape.is_finite() || shape <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "shape".to_string(),
                detail: "gamma shape must be finite and > 0".to_string(),
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "scale".to_string(),
                detail: "gamma scale must be finite and > 0".to_string(),
            });
        }
        if shape < 1.0 {
            // Ahrens-Dieter / Marsaglia-Tsang boost for shape < 1.
            let u = loop {
                let v = self.next_f64();
                if v > 0.0 {
                    break v;
                }
            };
            let g = self.next_gamma(shape + 1.0, 1.0)?;
            return Ok(scale * g * u.powf(1.0 / shape));
        }

        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_standard_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = loop {
                let r = self.next_f64();
                if r > 0.0 {
                    break r;
                }
            };
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return Ok(scale * d * v3);
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return Ok(scale * d * v3);
            }
        }
    }

    /// Return a $\mathrm{Beta}(\alpha, \beta)$ variate via independent Gamma draws.
    pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
        let g1 = self.next_gamma(alpha, 1.0)?;
        let g2 = self.next_gamma(beta, 1.0)?;
        let sum = g1 + g2;
        if sum == 0.0 {
            return Ok(0.5);
        }
        Ok(g1 / sum)
    }

    /// Return a $\mathrm{Student\text{-}t}(\nu)$ variate.
    pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
        if !df.is_finite() || df <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "df".to_string(),
                detail: "student_t df must be finite and > 0".to_string(),
            });
        }
        let z = self.next_standard_normal();
        let chi2 = self.next_gamma(0.5 * df, 2.0)?;
        Ok(z / (chi2 / df).sqrt())
    }

    /// Return a $\mathrm{Dirichlet}(\boldsymbol{\alpha})$ sample on the probability simplex.
    pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
        if alphas.is_empty() {
            return Err(CreditscoreError::EmptyInput {
                context: "rng::next_dirichlet".to_string(),
            });
        }
        let mut draws = Vec::with_capacity(alphas.len());
        let mut total = 0.0_f64;
        for &a in alphas {
            let g = self.next_gamma(a, 1.0)?;
            draws.push(g);
            total += g;
        }
        if total <= 0.0 {
            let uniform = 1.0 / (alphas.len() as f64);
            return Ok(vec![uniform; alphas.len()]);
        }
        for v in &mut draws {
            *v /= total;
        }
        Ok(draws)
    }
}

/// Xoshiro256** pseudorandom number generator (Blackman & Vigna, 2021).
///
/// Period $2^{256} - 1$; deterministic pure-Rust generator for Monte Carlo and bootstrap tasks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
    cached_normal: Option<f64>,
}

impl Xoshiro256StarStar {
    /// Seed a new generator deterministically via [`SplitMix64`].
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            cached_normal: None,
        }
    }

    /// Return the next uniformly distributed `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Return a uniform `f64` in `[0.0, 1.0)` with full 53-bit significand precision.
    pub fn next_f64(&mut self) -> f64 {
        const INV_2_53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_53
    }

    /// Return a standard normal $\mathcal{N}(0, 1)$ variate via Marsaglia's polar method.
    pub fn next_standard_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.cached_normal = Some(v * scale);
                return u * scale;
            }
        }
    }
}
