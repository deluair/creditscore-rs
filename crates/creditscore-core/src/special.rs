//! Pure-Rust IEEE-754 `f64` special mathematical functions and numerical quadrature.
//!
//! Implements normal CDF/SF/PPF, error functions, log-gamma, regularized incomplete
//! gamma and beta functions (and inverses), Kolmogorov survival probabilities,
//! overflow-safe logistic primitives, and Gauss-Legendre quadrature nodes/weights.
//!
//! Reference: `docs/MATH_SPEC.md` §§3.1, 4.2, 5, 7.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{CreditscoreError, Result};

/// Overflow-safe logistic sigmoid $\sigma(\eta) = (1 + e^{-\eta})^{-1}$.
pub fn sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// Overflow-safe softplus $\ln(1 + e^\eta) = \max(\eta, 0) + \ln(1 + e^{-|\eta|})$.
pub fn softplus(eta: f64) -> f64 {
    eta.max(0.0) + (-eta.abs()).exp().ln_1p()
}

/// Cancellation-free Bernoulli variance $p(1 - p) = e^{-|\eta|} / (1 + e^{-|\eta|})^2$.
pub fn sigmoid_variance(eta: f64) -> f64 {
    let e = (-eta.abs()).exp();
    let denom = 1.0 + e;
    e / (denom * denom)
}

/// Numerically stable $\ln\left(\sum_i e^{x_i}\right)$.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(CreditscoreError::EmptyInput {
            context: "special::log_sum_exp".to_string(),
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &x in values {
        if x.is_nan() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "special::log_sum_exp".to_string(),
            });
        }
        if x > max_val {
            max_val = x;
        }
    }
    if !max_val.is_finite() {
        return Ok(max_val);
    }
    let sum: f64 = values.iter().map(|&x| (x - max_val).exp()).sum();
    Ok(max_val + sum.ln())
}

/// Standard normal probability density function $\phi(x) = (2\pi)^{-1/2} e^{-x^2 / 2}$.
pub fn norm_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Internal Cody (1969) `calerf` core: computes `(erf(x), erfc(x))` to ~1e-15 relative precision.
#[allow(clippy::excessive_precision)]
fn cody_erf_erfc(x: f64) -> (f64, f64) {
    // Cody (1969) rational Chebyshev coefficients (ACM Algorithm 715, double precision).
    const A: [f64; 5] = [
        3.161_123_743_870_565_60e0,
        1.138_641_541_510_501_56e2,
        3.774_852_376_853_020_21e2,
        3.209_377_589_138_469_47e3,
        1.857_777_061_846_031_53e-1,
    ];
    const B: [f64; 4] = [
        2.360_129_095_234_412_09e1,
        2.440_246_379_344_441_73e2,
        1.282_616_526_077_372_28e3,
        2.844_236_833_439_170_62e3,
    ];
    const C: [f64; 9] = [
        5.641_884_969_886_700_89e-1,
        8.883_149_794_388_375_94e0,
        6.611_919_063_714_162_95e1,
        2.986_351_381_974_001_31e2,
        8.819_522_212_417_690_90e2,
        1.712_047_612_634_070_58e3,
        2.051_078_377_826_071_47e3,
        1.230_339_354_797_997_25e3,
        2.153_115_354_744_038_46e-8,
    ];
    const D: [f64; 8] = [
        1.574_492_611_070_983_47e1,
        1.176_939_508_913_124_99e2,
        5.371_811_018_620_098_58e2,
        1.621_389_574_566_690_19e3,
        3.290_799_235_733_459_63e3,
        4.362_619_090_143_247_16e3,
        3.439_367_674_143_721_64e3,
        1.230_339_354_803_749_42e3,
    ];
    const P: [f64; 6] = [
        3.053_266_349_612_323_44e-1,
        3.603_448_999_498_044_39e-1,
        1.257_817_261_112_292_46e-1,
        1.608_378_514_874_227_66e-2,
        6.587_491_615_298_378_03e-4,
        1.631_538_713_730_209_78e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_42e0,
        1.872_952_849_923_460_47e0,
        5.279_051_029_514_284_12e-1,
        6.051_834_131_244_131_91e-2,
        2.335_204_976_268_691_85e-3,
    ];
    const SQRPI: f64 = 5.641_895_835_477_562_869_5e-1; // 1 / sqrt(pi)
    const THRESH: f64 = 0.46875;

    let y = x.abs();
    if y <= THRESH {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return (erf_val, 1.0 - erf_val);
    }

    let erfc_abs = if y <= 4.0 {
        let mut xnum = C[8] * y;
        let mut xden = y;
        for i in 0..7 {
            xnum = (xnum + C[i]) * y;
            xden = (xden + D[i]) * y;
        }
        let ratio = (xnum + C[7]) / (xden + D[7]);
        let ysq = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq) * (y + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else if y >= 27.3 {
        // Underflows binary64 cleanly for y >= 27.3.
        0.0
    } else {
        let ysq = 1.0 / (y * y);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let result = ysq * (xnum + P[4]) / (xden + Q[4]);
        let result = (SQRPI - result) / y;
        let ysq_split = (y * 16.0).trunc() / 16.0;
        let del = (y - ysq_split) * (y + ysq_split);
        (-ysq_split * ysq_split).exp() * (-del).exp() * result
    };

    if x < 0.0 {
        (-(1.0 - erfc_abs), 2.0 - erfc_abs)
    } else {
        (1.0 - erfc_abs, erfc_abs)
    }
}

/// Error function $\mathrm{erf}(x)$ via Cody (1969) rational Chebyshev approximations.
pub fn erf(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::erf".to_string(),
        });
    }
    if x.is_infinite() {
        return Ok(if x.is_sign_positive() { 1.0 } else { -1.0 });
    }
    Ok(cody_erf_erfc(x).0)
}

/// Complementary error function $\mathrm{erfc}(x) = 1 - \mathrm{erf}(x)$ accurate in the tail.
pub fn erfc(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::erfc".to_string(),
        });
    }
    if x.is_infinite() {
        return Ok(if x.is_sign_positive() { 0.0 } else { 2.0 });
    }
    Ok(cody_erf_erfc(x).1)
}

/// Standard normal cumulative distribution function $\Phi(x) = \frac{1}{2}\mathrm{erfc}(-x/\sqrt{2})$.
pub fn norm_cdf(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::norm_cdf".to_string(),
        });
    }
    if x.is_infinite() {
        return Ok(if x.is_sign_positive() { 1.0 } else { 0.0 });
    }
    Ok(0.5 * cody_erf_erfc(-x * FRAC_1_SQRT_2).1)
}

/// Standard normal survival function $1 - \Phi(x) = \frac{1}{2}\mathrm{erfc}(x/\sqrt{2})$.
pub fn norm_sf(x: f64) -> Result<f64> {
    if x.is_nan() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::norm_sf".to_string(),
        });
    }
    if x.is_infinite() {
        return Ok(if x.is_sign_positive() { 0.0 } else { 1.0 });
    }
    Ok(0.5 * cody_erf_erfc(x * FRAC_1_SQRT_2).1)
}

/// Standard normal quantile function $\Phi^{-1}(p)$ for $p \in (0, 1)$ to full `f64` precision.
#[allow(clippy::excessive_precision)]
pub fn norm_ppf(p: f64) -> Result<f64> {
    if !p.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::norm_ppf".to_string(),
        });
    }
    if p <= 0.0 || p >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "p".to_string(),
            detail: format!("probability ({p}) must lie strictly in (0, 1)"),
        });
    }
    if p == 0.5 {
        return Ok(0.0);
    }

    // Acklam (2003) minimax rational approximation on q = min(p, 1 - p) <= 0.5.
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;

    let upper = p > 0.5;
    let q = if upper { 1.0 - p } else { p };

    let mut x = if q < P_LOW {
        let r = (-2.0 * q.ln()).sqrt();
        (((((C[0] * r + C[1]) * r + C[2]) * r + C[3]) * r + C[4]) * r + C[5])
            / ((((D[0] * r + D[1]) * r + D[2]) * r + D[3]) * r + 1.0)
    } else {
        let r = q - 0.5;
        let r2 = r * r;
        (((((A[0] * r2 + A[1]) * r2 + A[2]) * r2 + A[3]) * r2 + A[4]) * r2 + A[5]) * r
            / (((((B[0] * r2 + B[1]) * r2 + B[2]) * r2 + B[3]) * r2 + B[4]) * r2 + 1.0)
    };

    // Two Halley refinement steps on Phi(x) - q = 0 using exact erfc for full f64 precision.
    for _ in 0..2 {
        let cdf = 0.5 * cody_erf_erfc(-x * FRAC_1_SQRT_2).1;
        let err = cdf - q;
        let pdf = norm_pdf(x);
        if pdf < 1e-300 || !pdf.is_finite() {
            break;
        }
        let u = err / pdf;
        if !u.is_finite() {
            break;
        }
        let denom = 1.0 + 0.5 * x * u;
        let step = if denom.abs() > 1e-12 { u / denom } else { u };
        if !step.is_finite() || step.abs() >= 1.0 {
            break;
        }
        x -= step;
        if step.abs() <= 1e-16 * x.abs().max(1.0) {
            break;
        }
    }

    Ok(if upper { -x } else { x })
}

/// Stirling remainder $\Delta(z) = \ln\Gamma(z) - ((z - 0.5)\ln z - z + 0.5\ln(2\pi))$ for $z \ge 10$.
fn stirling_remainder(z: f64) -> f64 {
    let inv = 1.0 / z;
    let inv2 = inv * inv;
    const C: [f64; 7] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
    ];
    inv * (C[0]
        + inv2
            * (C[1] + inv2 * (C[2] + inv2 * (C[3] + inv2 * (C[4] + inv2 * (C[5] + inv2 * C[6]))))))
}

/// Accurate $\ln(1 + t) - t$ avoiding catastrophic cancellation for small $|t|$.
fn ln1p_minus_x(t: f64) -> f64 {
    if t.abs() < 1e-4 {
        let mut term = -0.5 * t * t;
        let mut sum = term;
        for k in 3..=10 {
            term *= -t * ((k - 1) as f64) / (k as f64);
            sum += term;
            if term.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        sum
    } else {
        t.ln_1p() - t
    }
}

/// Natural logarithm of the Gamma function $\ln \Gamma(x)$ for $x > 0$ (Lanczos approximation).
#[allow(clippy::excessive_precision)]
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::ln_gamma".to_string(),
        });
    }
    if x <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "x".to_string(),
            detail: format!("ln_gamma domain requires x > 0, got {x}"),
        });
    }
    if x == 1.0 || x == 2.0 {
        return Ok(0.0);
    }

    // Lanczos coefficients (g = 7, n = 9, Godfrey / Paul Godfrey double precision).
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_10,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_741_78;

    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        if sin_pi_x <= 0.0 {
            return Err(CreditscoreError::InvalidParameter {
                name: "x".to_string(),
                detail: format!("ln_gamma pole near x = {x}"),
            });
        }
        return Ok(PI.ln() - sin_pi_x.ln() - ln_gamma(1.0 - x)?);
    }

    let z = x - 1.0;
    let mut ag = P[0];
    for (idx, &coef) in P.iter().enumerate().skip(1) {
        ag += coef / (z + idx as f64);
    }
    let t = z + G + 0.5;
    Ok(HALF_LN_2PI + (z + 0.5) * t.ln() - t + ag.ln())
}

/// Cancellation-free evaluation of $a \ln x - x - \ln \Gamma(a)$ for $a > 0, x > 0$.
#[allow(clippy::excessive_precision)]
fn log_gamma_prefactor(a: f64, x: f64) -> Result<f64> {
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_741_78;
    if a >= 10.0 {
        let h = (x - a) / a;
        if h > -1.0 {
            return Ok(a * ln1p_minus_x(h) + 0.5 * a.ln() - HALF_LN_2PI - stirling_remainder(a));
        }
    }
    Ok(a * x.ln() - x - ln_gamma(a)?)
}

/// Cancellation-free evaluation of $a \ln x + b \ln(1 - x) - \ln B(a, b)$ for $x \in (0, 1)$.
#[allow(clippy::excessive_precision)]
fn log_beta_prefactor(x: f64, a: f64, b: f64) -> Result<f64> {
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_741_78;
    if a >= 10.0 && b >= 10.0 {
        let ab = a + b;
        let u = b * x - a * (1.0 - x);
        let h = u / a;
        let k = -u / b;
        if h > -1.0 && k > -1.0 {
            let main = a * ln1p_minus_x(h) + b * ln1p_minus_x(k);
            let sqrt_term = 0.5 * (a.ln() + b.ln() - ab.ln()) - HALF_LN_2PI;
            let corr = stirling_remainder(ab) - stirling_remainder(a) - stirling_remainder(b);
            return Ok(main + sqrt_term + corr);
        }
    }
    let ln_b = ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?;
    Ok(a * x.ln() + b * (-x).ln_1p() - ln_b)
}

/// Lower incomplete gamma $P(a, x)$ via power series (converges rapidly for $x < a + 1$).
fn gamma_p_series(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 50_000;
    const EPS: f64 = 1e-15;

    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * EPS {
            if sum <= 0.0 || !sum.is_finite() {
                return Err(CreditscoreError::ConvergenceFailure {
                    algorithm: "special::gamma_p_series".to_string(),
                    iterations: MAX_ITER,
                    residual: del.abs(),
                });
            }
            let log_pref = log_gamma_prefactor(a, x)?;
            let val = (log_pref + sum.ln()).exp();
            if val.is_nan() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: "special::gamma_p_series".to_string(),
                });
            }
            return Ok(val.clamp(0.0, 1.0));
        }
    }
    Err(CreditscoreError::ConvergenceFailure {
        algorithm: "special::gamma_p_series".to_string(),
        iterations: MAX_ITER,
        residual: del.abs(),
    })
}

/// Upper incomplete gamma $Q(a, x)$ via modified Lentz continued fraction ($x \ge a + 1$).
fn gamma_q_cf(a: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 50_000;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;

    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut last_del = 1.0;

    for i in 1..=MAX_ITER {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_del = (del - 1.0).abs();
        if last_del < EPS {
            if h <= 0.0 || !h.is_finite() {
                return Err(CreditscoreError::ConvergenceFailure {
                    algorithm: "special::gamma_q_cf".to_string(),
                    iterations: i,
                    residual: last_del,
                });
            }
            let log_pref = log_gamma_prefactor(a, x)?;
            let val = (log_pref + h.ln()).exp();
            if val.is_nan() {
                return Err(CreditscoreError::NonFiniteValue {
                    context: "special::gamma_q_cf".to_string(),
                });
            }
            return Ok(val.clamp(0.0, 1.0));
        }
    }
    Err(CreditscoreError::ConvergenceFailure {
        algorithm: "special::gamma_q_cf".to_string(),
        iterations: MAX_ITER,
        residual: last_del,
    })
}

/// Regularized lower incomplete gamma function $P(a, x) = \gamma(a, x) / \Gamma(a)$.
pub fn reg_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::reg_gamma_p".to_string(),
        });
    }
    if a <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "a".to_string(),
            detail: format!("shape parameter ({a}) must be > 0"),
        });
    }
    if x < 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "x".to_string(),
            detail: format!("argument ({x}) must be >= 0"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        Ok((1.0 - gamma_q_cf(a, x)?).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma function $Q(a, x) = \Gamma(a, x) / \Gamma(a)$.
pub fn reg_gamma_q(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || !x.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::reg_gamma_q".to_string(),
        });
    }
    if a <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "a".to_string(),
            detail: format!("shape parameter ({a}) must be > 0"),
        });
    }
    if x < 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "x".to_string(),
            detail: format!("argument ({x}) must be >= 0"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok((1.0 - gamma_p_series(a, x)?).clamp(0.0, 1.0))
    } else {
        gamma_q_cf(a, x)
    }
}

/// Chi-square upper-tail survival probability $\mathbb{P}(\chi^2_{\mathrm{df}} \ge x)$.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::chi2_sf".to_string(),
        });
    }
    if df <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "df".to_string(),
            detail: format!("degrees of freedom ({df}) must be > 0"),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    reg_gamma_q(0.5 * df, 0.5 * x)
}

/// Chi-square quantile $\chi^2_{\mathrm{df},\, p}$ for $p \in (0, 1)$ and $\mathrm{df} > 0$.
pub fn chi2_ppf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || !df.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::chi2_ppf".to_string(),
        });
    }
    if p <= 0.0 || p >= 1.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "p".to_string(),
            detail: format!("probability ({p}) must lie strictly in (0, 1)"),
        });
    }
    if df <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "df".to_string(),
            detail: format!("degrees of freedom ({df}) must be > 0"),
        });
    }

    // Exact closed forms for df = 1 and df = 2.
    if (df - 1.0).abs() == 0.0 {
        // Use upper-tail symmetry 0.5 * (1 - p) to avoid cancellation near p -> 1.
        let z = -norm_ppf(0.5 * (1.0 - p))?;
        return Ok(z * z);
    }
    if (df - 2.0).abs() == 0.0 {
        return Ok(-2.0 * (-p).ln_1p());
    }

    let a = 0.5 * df;
    // Solve P(a, y) = p (for y = x / 2), using upper tail Q(a, y) = 1 - p when p > 0.5.
    let use_upper = p > 0.5;
    let target = if use_upper { 1.0 - p } else { p };

    // Wilson-Hilferty initializer.
    let z = norm_ppf(p)?;
    let two_over_9df = 2.0 / (9.0 * df);
    let wh = 1.0 - two_over_9df + z * two_over_9df.sqrt();
    let mut y = if wh > 0.0 {
        0.5 * df * wh * wh * wh
    } else {
        // Small-p asymptotic: P(a, y) ~ y^a / Gamma(a + 1)
        (p.ln() + ln_gamma(a + 1.0)?).exp().powf(1.0 / a).max(1e-12)
    };
    if !y.is_finite() || y <= 0.0 {
        y = a.max(1e-6);
    }

    // Establish guaranteed bracket [lo, hi] for y.
    let eval_f = |yv: f64| -> Result<f64> {
        if use_upper {
            Ok(target - reg_gamma_q(a, yv)?)
        } else {
            Ok(reg_gamma_p(a, yv)? - target)
        }
    };

    let mut lo = 0.0_f64;
    let mut hi = y;
    while eval_f(hi)? < 0.0 {
        lo = hi;
        hi = (hi * 2.0).max(hi + 1.0);
        if hi > 1e100 {
            return Err(CreditscoreError::ConvergenceFailure {
                algorithm: "special::chi2_ppf".to_string(),
                iterations: 0,
                residual: f64::INFINITY,
            });
        }
    }
    if lo == 0.0 {
        let mut probe = y * 0.5;
        while probe > 1e-300 && eval_f(probe)? > 0.0 {
            hi = probe;
            probe *= 0.5;
        }
        lo = probe;
    }

    y = 0.5 * (lo + hi);
    let mut last_fy = f64::INFINITY;
    for _ in 0..120 {
        let fy = eval_f(y)?;
        last_fy = fy.abs();
        if fy < 0.0 {
            lo = y;
        } else {
            hi = y;
        }
        if (hi - lo) <= 1e-14 * y.max(1.0) || last_fy <= 1e-15 * target.max(1e-300) {
            return Ok(2.0 * y);
        }

        // Derivative dP/dy = exp((a - 1) ln y - y - ln Gamma(a)) = exp(log_gamma_prefactor(a, y)) / y.
        let log_pdf = log_gamma_prefactor(a, y)? - y.ln();
        let pdf = log_pdf.exp();
        let next = if pdf > 1e-300 && pdf.is_finite() {
            let u = fy / pdf;
            // Halley correction: f''/f' = (a - 1)/y - 1.
            let r = (a - 1.0) / y - 1.0;
            let denom = 1.0 - 0.5 * r * u;
            let step = if denom > 0.25 && denom < 4.0 {
                u / denom
            } else {
                u
            };
            y - step
        } else {
            0.5 * (lo + hi)
        };

        if next > lo && next < hi && next.is_finite() {
            y = next;
        } else {
            y = 0.5 * (lo + hi);
        }
    }

    if y.is_finite() && ((hi - lo) <= 1e-12 * y.max(1.0) || last_fy <= 1e-12 * target.max(1e-300)) {
        Ok(2.0 * y)
    } else {
        Err(CreditscoreError::ConvergenceFailure {
            algorithm: "special::chi2_ppf".to_string(),
            iterations: 120,
            residual: last_fy,
        })
    }
}

/// Modified Lentz continued fraction for $I_x(a, b)$ (Press et al., 2007, §6.4).
fn beta_cf(x: f64, a: f64, b: f64) -> Result<f64> {
    const MAX_ITER: usize = 50_000;
    const EPS: f64 = 1e-15;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    let mut last_del = 1.0;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step.
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        last_del = (del - 1.0).abs();
        if last_del < EPS {
            return Ok(h);
        }
    }

    Err(CreditscoreError::ConvergenceFailure {
        algorithm: "special::beta_cf".to_string(),
        iterations: MAX_ITER,
        residual: last_del,
    })
}

/// Regularized incomplete beta function $I_x(a, b)$ for $x \in [0, 1]$, $a > 0$, $b > 0$.
pub fn reg_beta_i(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::reg_beta_i".to_string(),
        });
    }
    if !(0.0..=1.0).contains(&x) {
        return Err(CreditscoreError::InvalidParameter {
            name: "x".to_string(),
            detail: format!("x ({x}) must be in [0, 1]"),
        });
    }
    if a <= 0.0 || b <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "a,b".to_string(),
            detail: format!("shape parameters ({a}, {b}) must be > 0"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let log_bt = log_beta_prefactor(x, a, b)?;
    let threshold = (a + 1.0) / (a + b + 2.0);
    if x < threshold {
        let cf = beta_cf(x, a, b)?;
        if cf <= 0.0 || !cf.is_finite() {
            return Err(CreditscoreError::ConvergenceFailure {
                algorithm: "special::reg_beta_i".to_string(),
                iterations: 0,
                residual: cf,
            });
        }
        let val = (log_bt + cf.ln() - a.ln()).exp();
        if val.is_nan() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "special::reg_beta_i".to_string(),
            });
        }
        Ok(val.clamp(0.0, 1.0))
    } else {
        let cf = beta_cf(1.0 - x, b, a)?;
        if cf <= 0.0 || !cf.is_finite() {
            return Err(CreditscoreError::ConvergenceFailure {
                algorithm: "special::reg_beta_i".to_string(),
                iterations: 0,
                residual: cf,
            });
        }
        let comp = (log_bt + cf.ln() - b.ln()).exp();
        if comp.is_nan() {
            return Err(CreditscoreError::NonFiniteValue {
                context: "special::reg_beta_i".to_string(),
            });
        }
        Ok((1.0 - comp).clamp(0.0, 1.0))
    }
}

/// Inverse regularized incomplete beta $I^{-1}_p(a, b)$ for $p \in [0, 1]$, $a > 0$, $b > 0$.
pub fn beta_ppf(p: f64, a: f64, b: f64) -> Result<f64> {
    if !p.is_finite() || !a.is_finite() || !b.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::beta_ppf".to_string(),
        });
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(CreditscoreError::InvalidParameter {
            name: "p".to_string(),
            detail: format!("probability ({p}) must be in [0, 1]"),
        });
    }
    if a <= 0.0 || b <= 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "a,b".to_string(),
            detail: format!("shape parameters ({a}, {b}) must be > 0"),
        });
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok(1.0);
    }

    // Use symmetry when p > 0.5 for accuracy near 1.0.
    if p > 0.5 {
        return Ok(1.0 - beta_ppf(1.0 - p, b, a)?);
    }

    // Initial approximation (Press et al., 2007, §6.4 / Carter / Abramowitz & Stegun).
    let a1 = a - 1.0;
    let b1 = b - 1.0;
    let mut x = if a >= 1.0 && b >= 1.0 {
        let pp = p;
        let t = (-2.0 * pp.ln()).sqrt();
        let mut x0 = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        x0 = -x0; // since p <= 0.5
        let al = (x0 * x0 - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = (x0 * (al + h).sqrt() / h)
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnb = (b / (a + b)).ln();
        let t = (a * lna).exp() / a;
        let u = (b * lnb).exp() / b;
        let w = t + u;
        if p < t / w {
            (a * w * p).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    };
    if !x.is_finite() || x <= 0.0 || x >= 1.0 {
        x = a / (a + b);
    }

    // Safeguarded Halley-Newton with guaranteed bracketing on [lo, hi].
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut last_fx = f64::INFINITY;

    for _ in 0..120 {
        let fx = reg_beta_i(x, a, b)? - p;
        last_fx = fx.abs();
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if (hi - lo) <= 1e-14 * x.max(1e-15) || last_fx <= 1e-15 * p.max(1e-300) {
            return Ok(x);
        }

        // Exact log-density: log_beta_prefactor(x, a, b) - ln(x) - ln(1 - x).
        let log_pdf = log_beta_prefactor(x, a, b)? - x.ln() - (-x).ln_1p();
        let pdf = log_pdf.exp();
        let next = if pdf > 1e-300 && pdf.is_finite() {
            let u = fx / pdf;
            let r = a1 / x - b1 / (1.0 - x);
            let denom = 1.0 - 0.5 * r * u;
            let step = if denom > 0.25 && denom < 4.0 {
                u / denom
            } else {
                u
            };
            x - step
        } else {
            0.5 * (lo + hi)
        };

        if next > lo && next < hi && next.is_finite() {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
    }

    if x.is_finite() && ((hi - lo) <= 1e-12 * x.max(1e-15) || last_fx <= 1e-12 * p.max(1e-300)) {
        Ok(x)
    } else {
        Err(CreditscoreError::ConvergenceFailure {
            algorithm: "special::beta_ppf".to_string(),
            iterations: 120,
            residual: last_fx,
        })
    }
}

/// Asymptotic Kolmogorov distribution survival function $Q_{\mathrm{KS}}(\lambda)$.
pub fn ks_survival(lambda: f64) -> Result<f64> {
    if !lambda.is_finite() {
        return Err(CreditscoreError::NonFiniteValue {
            context: "special::ks_survival".to_string(),
        });
    }
    if lambda < 0.0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "lambda".to_string(),
            detail: format!("lambda ({lambda}) must be >= 0"),
        });
    }
    if lambda == 0.0 {
        return Ok(1.0);
    }

    if lambda < 0.35 {
        // Jacobi theta dual series: converges in <= 4 terms for lambda < 0.35.
        let c = -(PI * PI) / (8.0 * lambda * lambda);
        let mut sum = 0.0_f64;
        for k in 1..=50 {
            let odd = (2 * k - 1) as f64;
            let term = (c * odd * odd).exp();
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        let cdf = ((2.0 * PI).sqrt() / lambda) * sum;
        Ok((1.0 - cdf).clamp(0.0, 1.0))
    } else {
        // Alternating series: converges in <= 12 terms for lambda >= 0.35.
        let a2 = -2.0 * lambda * lambda;
        let mut sum = 0.0_f64;
        let mut sign = 1.0_f64;
        for k in 1..=200 {
            let kf = k as f64;
            let term = (a2 * kf * kf).exp();
            sum += sign * term;
            if term <= 1e-16 * sum.abs() {
                break;
            }
            sign = -sign;
        }
        Ok((2.0 * sum).clamp(0.0, 1.0))
    }
}

/// Compute $n$-point Gauss-Legendre quadrature nodes and weights on $[-1, 1]$.
pub fn gauss_legendre(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(CreditscoreError::InvalidParameter {
            name: "n".to_string(),
            detail: "quadrature order n must be >= 1".to_string(),
        });
    }

    let mut nodes = vec![0.0_f64; n];
    let mut weights = vec![0.0_f64; n];
    let m = n.div_ceil(2);
    let nf = n as f64;

    for i in 0..m {
        // High-accuracy initial root guess on (0, 1] (decreasing order from +1 toward 0).
        let mut z = (PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
        let mut dp = 0.0_f64;

        for _ in 0..64 {
            let mut p0 = 1.0_f64;
            let mut p1 = z;
            for k in 2..=n {
                let kf = k as f64;
                let pk = ((2.0 * kf - 1.0) * z * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = pk;
            }
            let pn = if n == 1 { z } else { p1 };
            let pn_minus_1 = if n == 1 { 1.0 } else { p0 };
            dp = nf * (z * pn - pn_minus_1) / (z * z - 1.0);
            let dz = pn / dp;
            z -= dz;
            if dz.abs() <= 1e-15 {
                break;
            }
        }

        let w = 2.0 / ((1.0 - z * z) * dp * dp);
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }

    Ok((nodes, weights))
}
