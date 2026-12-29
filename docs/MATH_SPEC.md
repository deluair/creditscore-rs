# Mathematical Specification: `creditscore-rs`

**Version:** 0.1.0  
**Target Parity Tolerance:** $\le 10^{-9}$ absolute / relative error against independent double-precision reference implementations (Python/NumPy/SciPy/`scikit-learn`/`optbinning`) on WoE/IV, L2 logistic $\hat{\boldsymbol{\beta}}$, AUROC/Gini, KS, Hosmer-Lemeshow $\chi^2$, PSI, Basel binomial/Vasicek $p$-values, and PDO scorecard points.  
**Arithmetic Standard:** IEEE-754 binary64 (`f64`), pure Rust standard library (`std`) with zero external crate dependencies.

---

## 1. Notation, Data Model, and Sign Conventions

Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ denote a cross-sectional credit portfolio of $N \ge 2$ obligors/loans, where:
- $\mathbf{x}_i = (x_{i1}, \dots, x_{ip})^\top \in (\mathbb{R} \cup \{\mathrm{NaN}\})^p$ is the $p$-dimensional vector of raw numeric risk characteristics for obligor $i$.
- $y_i \in \{0, 1\}$ is the binary default indicator over a fixed outcome horizon (typically 12 months under Basel IRB, or loan-lifetime charge-off as in US SBA 7(a) `CHGOFF` vs. `PIF`):
  - $y_i = 1$: **Bad** (event / default).
  - $y_i = 0$: **Good** (non-event / non-default).
- Total counts of non-events and events are:
  $$N_0 = G = \sum_{i=1}^{N} (1 - y_i), \qquad N_1 = B = \sum_{i=1}^{N} y_i, \qquad N = G + B.$$
  All supervised estimation and discrimination routines require $G \ge 1$ and $B \ge 1$ (and $G \ge 2, B \ge 2$ for DeLong variance); violating this returns `CreditscoreError::DegenerateTarget`.
- Sample default rate (prior event probability): $\bar{y} = B / N \in (0, 1)$.
- Unless stated otherwise, sums over large $N$ use **Kahan-Babuška-Neumaier compensated summation**, and sample means/variances use **Welford's online algorithm** to suppress $O(N \varepsilon_{\text{mach}})$ rounding drift.

### 1.1 Weight-of-Evidence Sign Convention

Following Siddiqi (2017) and Thomas, Crook & Edelman (2017), the default convention (`WoeConvention::GoodOverBad`) defines WoE for bin $k$ as the log ratio of good share to bad share:
$$\mathrm{WoE}_k = \ln\!\left(\frac{p_k^{(0)}}{p_k^{(1)}}\right) = \ln\!\left(\frac{g_k / G}{b_k / B}\right).$$
Under this convention:
1. Higher $\mathrm{WoE}_k$ indicates **lower default risk** (higher Good:Bad odds).
2. Let $r_k = b_k / (g_k + b_k) \in (0, 1)$ denote the bin event (default) rate. Since
   $$\frac{g_k}{b_k} = \frac{1 - r_k}{r_k}$$
   is strictly decreasing in $r_k$, **increasing WoE across bins is strictly equivalent to decreasing default rate across bins**, and **decreasing WoE is strictly equivalent to increasing default rate**.
3. When default probability $\mathbb{P}(Y = 1 \mid \mathbf{z}) = \sigma(\beta_0 + \mathbf{z}^\top \boldsymbol{\beta})$ is fitted on WoE-encoded features $z_{ij} = \mathrm{WoE}_{j, k(x_{ij})}$, univariate exact calibration yields $\beta_0 = \ln(B/G)$ and $\beta_1 = -1$; in multivariate models, well-behaved predictors typically satisfy $\beta_j < 0$.

An alternative convention (`WoeConvention::BadOverGood`), $\mathrm{WoE}^{\text{bad}}_k = \ln(p_k^{(1)} / p_k^{(0)}) = -\mathrm{WoE}_k$, is also supported. Information Value (IV) is invariant to the sign convention.

---

## 2. Exact Dynamic-Programming Optimal Monotonic WoE & IV Binning

### 2.1 Bin Statistics, Smoothing, and Information Value

Consider a single continuous or ordinal feature $x \in (\mathbb{R} \cup \{\mathrm{NaN}\})^N$. Observations with $x_i = \mathrm{NaN}$ are partitioned into a dedicated **missing bin** $\mathcal{B}_{\text{miss}}$ excluded from the numeric monotonicity constraint (Siddiqi, 2017, Ch. 6). Let $N_{\text{fin}} = N - |\mathcal{B}_{\text{miss}}|$ be the count of finite observations.

Given a partition of the finite domain $\mathbb{R}$ into $K$ contiguous right-closed intervals:
$$\mathcal{B}_1 = (-\infty, c_1], \quad \mathcal{B}_2 = (c_1, c_2], \quad \dots, \quad \mathcal{B}_K = (c_{K-1}, +\infty)$$
with $-\infty = c_0 < c_1 < \dots < c_{K-1} < c_K = +\infty$, let bin $k \in \{1, \dots, K\}$ contain $g_k$ goods, $b_k$ bads, and $n_k = g_k + b_k$ total observations. Let $K_{\text{tot}} = K + \mathbb{I}(|\mathcal{B}_{\text{miss}}| > 0)$.

For smoothing parameter $\alpha \ge 0$ (default $\alpha = 0$, exact unsmoothed WoE with feasibility constraints $g_k \ge 1, b_k \ge 1$):
$$p_k^{(0)}(\alpha) = \frac{g_k + \alpha}{G + K_{\text{tot}} \alpha}, \qquad p_k^{(1)}(\alpha) = \frac{b_k + \alpha}{B + K_{\text{tot}} \alpha}.$$
Notice that $\sum_{k} p_k^{(0)}(\alpha) = \sum_{k} p_k^{(1)}(\alpha) = 1$ (Dirichlet($\alpha, \dots, \alpha$) posterior mean). For a fixed $K_{\text{tot}}$, the constant shift $\ln\!\left(\frac{B + K_{\text{tot}}\alpha}{G + K_{\text{tot}}\alpha}\right)$ cancels in $\mathrm{WoE}_k - \mathrm{WoE}_{k-1}$, so WoE monotonicity depends only on $\frac{g_k + \alpha}{b_k + \alpha}$.

Define the signed convention factor $s \in \{+1, -1\}$ ($s = +1$ for `GoodOverBad`, $s = -1$ for `BadOverGood`):
$$\mathrm{WoE}_k = s \cdot \ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right), \qquad \mathrm{IV}_k = \left(p_k^{(0)}(\alpha) - p_k^{(1)}(\alpha)\right) \ln\!\left(\frac{p_k^{(0)}(\alpha)}{p_k^{(1)}(\alpha)}\right) \ge 0.$$
Total Information Value (Jeffreys divergence between the conditional feature distributions of goods and bads) is:
$$\mathrm{IV} = \sum_{k=1}^{K} \mathrm{IV}_k + \mathbb{I}(|\mathcal{B}_{\text{miss}}| > 0)\, \mathrm{IV}_{\text{miss}}.$$
By the log-sum inequality, $\mathrm{IV}_k \ge 0$ with equality if and only if $p_k^{(0)}(\alpha) = p_k^{(1)}(\alpha)$, and subdividing any bin weakly increases $\mathrm{IV}$.

### 2.2 Tie-Aware Atomic Pre-Binning

1. Sort finite pairs $\{(x_i, y_i) : x_i \text{ finite}\}$ in ascending order of $x_i$ in $O(N_{\text{fin}} \log N_{\text{fin}})$ time.
2. Collapse identical $x$ values into $U$ strictly ordered unique support points $u_1 < u_2 < \dots < u_U$ with aggregated counts $(g_t^{(u)}, b_t^{(u)})$. Identical $x$ values are **never split** across two bins.
3. Let $M_{\max}$ be the configured pre-bin ceiling (default $M_{\max} = 64$; set `None` for exact unique-value support when $U$ is moderate):
   - If $U \le M_{\max}$: set $M = U$ atomic pre-bins directly. The subsequent DP finds the **globally optimal partition over all cutpoints in $\mathbb{R}$**.
   - If $U > M_{\max}$: greedily merge contiguous unique values into $M \le M_{\max}$ tie-aware quantile pre-bins by placing pre-bin boundaries strictly between distinct unique values whenever the cumulative count crosses $\lceil m \cdot N_{\text{fin}} / M_{\max} \rceil$ for $m = 1, \dots, M_{\max} - 1$.
4. Construct prefix-sum arrays of length $M + 1$:
   $$G_0 = B_0 = N_0^{\text{pre}} = 0, \qquad G_j = \sum_{t=1}^{j} g_t^{\text{pre}}, \quad B_j = \sum_{t=1}^{j} b_t^{\text{pre}}, \quad N_j^{\text{pre}} = G_j + B_j.$$
   For any merged contiguous candidate bin $(i, j] \equiv \{i+1, \dots, j\}$ ($0 \le i < j \le M$):
   $$g(i, j) = G_j - G_i, \qquad b(i, j) = B_j - B_i, \qquad n(i, j) = N_j^{\text{pre}} - N_i^{\text{pre}},$$
   computed in $O(1)$ time.
5. **Cutpoint placement:** For a split between pre-bin $j$ (whose largest observed value is $u_{\max, j}$) and pre-bin $j+1$ (whose smallest observed value is $u_{\min, j+1} > u_{\max, j}$), the midpoint cutpoint is:
   $$c = \begin{cases} \frac{1}{2}(u_{\max, j} + u_{\min, j+1}) & \text{if } u_{\max, j} < \frac{1}{2}(u_{\max, j} + u_{\min, j+1}) < u_{\min, j+1} \\ u_{\max, j} & \text{otherwise (adjacent IEEE-754 ULPs).} \end{cases}$$

### 2.3 Feasibility Constraints

A candidate bin $(i, j]$ is feasible ($\mathcal{F}(i, j) = \text{true}$) if and only if:
1. $n(i, j) \ge \max\!\left(n_{\min},\; \lceil \phi_{\min} N_{\text{fin}} \rceil\right)$ where $n_{\min} \ge 1$ is minimum bin count and $\phi_{\min} \in [0, 1)$ is minimum bin population share (default $\phi_{\min} = 0.05$).
2. $g(i, j) \ge g_{\min}$ and $b(i, j) \ge b_{\min}$, where by default $g_{\min} = 1, b_{\min} = 1$ when $\alpha = 0$ (ensuring strictly finite unsmoothed WoE).

### 2.4 Exact Bellman Dynamic Program Under Monotonicity

A naive 2D state $V(k, j)$ violates Bellman's principle of optimality under monotonicity because two $(k-1)$-bin partitions ending at $i$ may have different trailing-bin WoE values, causing a suboptimal prefix with a more favorable trailing WoE to unlock a globally superior $k$-th bin.

To guarantee **exact global optimality**, augment the state with the penultimate boundary $i$:
$$V(k, i, j) = \max \left\{ \sum_{m=1}^{k} v(s_{m-1}, s_m) \;\middle|\; 0 = s_0 < s_1 < \dots < s_{k-1} = i < s_k = j,\; \forall m\, \mathcal{F}(s_{m-1}, s_m),\; \forall m \ge 2\, \mathcal{M}\!\left(w(s_{m-2}, s_{m-1}), w(s_{m-1}, s_m)\right) \right\},$$
where $v(i, j) = \mathrm{IV}(i, j)$ and $w(i, j) = \mathrm{WoE}(i, j)$ (for a fixed $K_{\text{tot}}$ when $\alpha > 0$, or independent of $K$ when $\alpha = 0$).

- **Monotonicity predicate $\mathcal{M}(w_{\text{prev}}, w_{\text{curr}})$** with minimum WoE separation $\delta_{\min} \ge 0$:
  - `Increasing`: $w_{\text{curr}} - w_{\text{prev}} \ge \delta_{\min}$ (and strictly $> 0$ if `strict_monotonic = true` and $\delta_{\min} = 0$).
  - `Decreasing`: $w_{\text{prev}} - w_{\text{curr}} \ge \delta_{\min}$ (strictly $> 0$ if `strict_monotonic = true` and $\delta_{\min} = 0$).
  - `Unconstrained`: always `true` (collapses to 2D state $V(k, j)$ in $O(K_{\max} M^2)$).
  - `Auto`: solves both `Increasing` and `Decreasing` exactly and chooses the direction maximizing total IV (deterministic tie-break: `Decreasing` if $|\mathrm{IV}_{\text{dec}} - \mathrm{IV}_{\text{inc}}| \le 10^{-15}$ and sample covariance $\mathrm{Cov}(x, y) \ge 0$, else `Increasing`).
  - `Peak` / `Valley` (unimodal WoE, e.g., borrower age): adds a 1-bit phase state $d \in \{0, 1\}$ where $d = 0$ is the ascending/descending pre-extremum leg and $d = 1$ is the post-extremum leg, permitting at most one transition $0 \to 1$.

- **Base case ($k = 1$):** For $1 \le j \le M$,
  $$V(1, 0, j) = \begin{cases} v(0, j) & \text{if } \mathcal{F}(0, j) \\ -\infty & \text{otherwise.} \end{cases}$$

- **Exact Recurrence ($2 \le k \le K_{\max}$):** For each $i \in \{k-1, \dots, M-1\}$ and $j \in \{i+1, \dots, M\}$ with $\mathcal{F}(i, j)$:
  $$V(k, i, j) = v(i, j) + \max_{\substack{k-2 \le h < i \\ V(k-1, h, i) > -\infty \\ \mathcal{M}(w(h, i),\, w(i, j))}} V(k - 1, h, i).$$

- **$O(K_{\max} M^2 \log M)$ Exact Acceleration via Sorted Prefix-Max:**  
  For fixed $(k, i)$, collect all reachable predecessors $h \in [k-2, i-1]$ with $V(k-1, h, i) > -\infty$ into a list of triples $\{(w(h, i), V(k-1, h, i), h)\}$ of size $L \le M$.
  1. Sort the list by $w(h, i)$ ascending (for `Increasing`) or descending (for `Decreasing`) in $O(L \log L)$ time, with deterministic tie-break on larger $V$ then smaller $h$.
  2. Build prefix-maximum arrays $P[t] = \max_{0 \le u \le t} V_u$ and $\mathrm{argP}[t]$ in $O(L)$ time.
  3. For each feasible right endpoint $j \in \{i+1, \dots, M\}$, locate the largest index $t^*$ satisfying the threshold $w(h_{t^*}, i) \le w(i, j) - \delta_{\min}$ (or $\ge w(i, j) + \delta_{\min}$) via binary search in $O(\log L)$ time, then set $V(k, i, j) = v(i, j) + P[t^*]$ and backpointer $\mathrm{prev}[k][i][j] = \mathrm{argP}[t^*]$.

- **Optimal Bin Count Selection:** Over $K \in [K_{\min}, K_{\max}]$ with finite $\mathrm{IV}^*(K) = \max_{i < M} V(K, i, M)$, select the largest $K$ such that every marginal step from the best preceding feasible bin count satisfies $\mathrm{IV}^*(K) - \mathrm{IV}^*(K') \ge \gamma_{\min}$ (`min_iv_gain`, default $0.0$, which selects the exact global maximum IV over $[K_{\min}, K_{\max}]$).

- **Complexity:**
  - Time: $O(N \log N + K_{\max} M^2 \log M)$ per feature (or $O(N \log N + K_{\max}^2 M^2 \log M)$ when $\alpha > 0$ requires per-$K$ Dirichlet denominators).
  - Space: $O(N + K_{\max} M^2)$ (using two rolling `f64` $M \times M$ layers and `u16` backpointers: $< 400$ KB at $M = 100, K_{\max} = 10$).
  - Parallelism across $p$ features: $O(p / T)$ wall time via `std::thread::scope`.

- **Edge Cases:**
  - Constant feature ($U = 1$): returns `CreditscoreError::InfeasibleBinning` when $K_{\min} > 1$, or a single bin with $\mathrm{WoE} = 0, \mathrm{IV} = 0$ when $K_{\min} = 1$.
  - No feasible monotonic partition for $[K_{\min}, K_{\max}]$: returns `CreditscoreError::InfeasibleBinning` with diagnostic reason (never silently violates monotonicity or min-bin constraints).
  - Out-of-sample values strictly outside training range map cleanly to $\mathcal{B}_1 = (-\infty, c_1]$ or $\mathcal{B}_K = (c_{K-1}, +\infty)$; out-of-sample `NaN` maps to $\mathcal{B}_{\text{miss}}$ if fitted with missing values, or returns `CreditscoreError::UnseenMissingValue` (configurable fallback to $\mathrm{WoE} = 0.0$ if `missing_fallback_zero = true`).

---

## 3. L2-Regularized Newton-CG Logistic Regression & PDO Scorecard Scaling

### 3.1 Model Formulation and Penalized Objective

Let $X \in \mathbb{R}^{N \times p}$ be the numeric feature matrix (typically the WoE-transformed matrix $Z_{ij} = \mathrm{WoE}_{j, k(x_{ij})}$) and $\mathbf{y} \in \{0, 1\}^N$. Let $d = p + 1$ if `fit_intercept = true` (default) and $d = p$ otherwise. Define the augmented design matrix $\tilde{X} \in \mathbb{R}^{N \times d}$:
$$\tilde{X} = \begin{cases} [\mathbf{1}_N,\; X] & \text{if } \texttt{fit\_intercept = true}, \\ X & \text{if } \texttt{fit\_intercept = false}, \end{cases}$$
and parameter vector $\boldsymbol{\theta} = (\beta_0, \beta_1, \dots, \beta_p)^\top \in \mathbb{R}^{p+1}$ (or $\boldsymbol{\theta} = \boldsymbol{\beta} \in \mathbb{R}^p$).

Linear predictor and predicted default probability:
$$\boldsymbol{\eta} = \tilde{X} \boldsymbol{\theta} \in \mathbb{R}^N, \qquad p_i = \sigma(\eta_i) = \frac{1}{1 + e^{-\eta_i}}.$$

With L2 regularization strength $\lambda \ge 0$ (equivalent to `scikit-learn` inverse regularization $C = 1 / \lambda$ when $\lambda > 0$), the intercept is **unpenalized**: let $P = \mathrm{diag}(0, 1, \dots, 1) \in \mathbb{R}^{(p+1)\times(p+1)}$ (or $I_p$ when `fit_intercept = false`). The penalized negative log-likelihood is:
$$J(\boldsymbol{\theta}) = \sum_{i=1}^{N} \left[\ln\!\left(1 + e^{\eta_i}\right) - y_i \eta_i\right] + \frac{\lambda}{2} \boldsymbol{\theta}^\top P \boldsymbol{\theta}.$$

**Numerically stable evaluation (overflow-free for all finite $\eta_i$):**
$$\sigma(\eta) = \begin{cases} \dfrac{1}{1 + e^{-\eta}} & \eta \ge 0, \\[6pt] \dfrac{e^\eta}{1 + e^\eta} & \eta < 0, \end{cases} \qquad \mathrm{softplus}(\eta) = \max(\eta, 0) + \ln\!\left(1 + e^{-|\eta|}\right),$$
$$w_i = p_i(1 - p_i) = \frac{e^{-|\eta_i|}}{\left(1 + e^{-|\eta_i|}\right)^2} \in \left(0, \tfrac{1}{4}\right].$$
Evaluating $w_i$ via $e^{-|\eta_i|} / (1 + e^{-|\eta_i|})^2$ prevents catastrophic cancellation in $1 - p_i$ when $\eta_i \gg 0$.

### 3.2 Exact Gradient and Hessian

- **Gradient** $g(\boldsymbol{\theta}) \in \mathbb{R}^d$:
  $$g(\boldsymbol{\theta}) = \nabla J(\boldsymbol{\theta}) = \tilde{X}^\top (\mathbf{p} - \mathbf{y}) + \lambda P \boldsymbol{\theta}.$$
- **Hessian** $H(\boldsymbol{\theta}) \in \mathbb{R}^{d \times d}$:
  $$H(\boldsymbol{\theta}) = \nabla^2 J(\boldsymbol{\theta}) = \tilde{X}^\top W(\boldsymbol{\theta}) \tilde{X} + \lambda P, \qquad W(\boldsymbol{\theta}) = \mathrm{diag}(w_1, \dots, w_N).$$

When $\lambda > 0$ and $0 < \bar{y} < 1$, $H(\boldsymbol{\theta}) \succ 0$ everywhere and $J$ is strictly convex with a unique global minimizer $\hat{\boldsymbol{\theta}}$. When $\lambda = 0$, complete or quasi-complete separation can push $\|\boldsymbol{\theta}\| \to \infty$; if the solver reaches `max_iter` without $\|g\|_\infty \le \epsilon_{\text{grad}}$ or encounters a singular Hessian, it returns `CreditscoreError::ConvergenceFailure` or `CreditscoreError::SingularMatrix`.

### 3.3 Preconditioned Truncated Newton-CG Solver

Following Nocedal & Wright (2006, Algorithm 7.1) and Lin, Weng & Keerthi (2008):

1. **Initialization:** $\beta_0^{(0)} = \ln\!\left(\frac{B}{G}\right)$ (exact intercept-only MLE when `fit_intercept = true`), $\beta_j^{(0)} = 0$ for $j = 1, \dots, p$.
2. **Outer Newton Iteration** $t = 0, 1, \dots, T_{\max} - 1$:
   - Compute $J_t = J(\boldsymbol{\theta}^{(t)})$ and $g_t = \nabla J(\boldsymbol{\theta}^{(t)})$ (chunk-parallel over rows via `std::thread::scope`, merged via compensated summation).
   - **Stopping test:** if $\|g_t\|_\infty \le \epsilon_{\text{grad}}$ (default $10^{-12}$), terminate as converged.
   - **Inner Preconditioned Conjugate Gradient (PCG)** for $H_t \mathbf{d}_t = -g_t$:
     - Matrix-free Hessian-vector product (cost $O(Nd)$):
       $$H_t \mathbf{v} = \tilde{X}^\top \!\left(W_t (\tilde{X} \mathbf{v})\right) + \lambda P \mathbf{v}.$$
     - Jacobi diagonal preconditioner $M = \mathrm{diag}(m_1, \dots, m_d)$ where
       $$m_j = \max\!\left(\sum_{i=1}^{N} w_i \tilde{X}_{ij}^2 + \lambda P_{jj},\; 10^{-15}\right).$$
     - Eisenstat-Walker forcing tolerance:
       $$\tau_t = \min\!\left(0.5,\; \sqrt{\|g_t\|_2}\right) \|g_t\|_2, \quad \text{tightened to } \min\!\left(0.1,\; \|g_t\|_2\right) \|g_t\|_2 \text{ when } \|g_t\|_2 < 10^{-2}.$$
     - Iterate PCG up to $K_{\text{cg}} = \max(50, 2d)$ steps. If curvature $\mathbf{q}_k^\top H_t \mathbf{q}_k \le 10^{-30} \|\mathbf{q}_k\|_2^2$, terminate CG early (using $-M^{-1} g_t$ if $k = 0$, else current $\mathbf{d}_k$).
     - Descent safeguard: verify $g_t^\top \mathbf{d}_t < 0$; otherwise reset $\mathbf{d}_t = -M^{-1} g_t$.
   - **Backtracking Armijo Line Search:** Starting from $\alpha = 1.0$, halve $\alpha \leftarrow \rho \alpha$ ($\rho = 0.5$) until
     $$J(\boldsymbol{\theta}^{(t)} + \alpha \mathbf{d}_t) \le J_t + c_1 \alpha\, g_t^\top \mathbf{d}_t, \qquad c_1 = 10^{-4}.$$
   - Update $\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} + \alpha \mathbf{d}_t$. Check relative step tolerance $\|\alpha \mathbf{d}_t\|_\infty \le \epsilon_{\text{step}}(1 + \|\boldsymbol{\theta}^{(t)}\|_\infty)$ only when $\|g_t\|_\infty \le 10 \epsilon_{\text{grad}}$.

### 3.4 Post-Convergence Inference and Goodness-of-Fit

At convergence $\hat{\boldsymbol{\theta}}$, assemble the explicit symmetric Hessian $H = \tilde{X}^\top \hat{W} \tilde{X} + \lambda P \in \mathbb{R}^{d \times d}$ and invert via Cholesky factorization $H = L L^\top$ (with partial-pivoting LU fallback if ill-conditioned at $\lambda = 0$). Let $I_{\text{obs}} = \tilde{X}^\top \hat{W} \tilde{X}$ be the unpenalized observed Fisher information.

- **Covariance estimators:**
  - `CovarianceType::InverseHessian` (Bayesian / Laplace posterior under L2; exact Fisher inverse at $\lambda = 0$):
    $$\widehat{\Sigma}_{\text{inv}} = H^{-1}.$$
  - `CovarianceType::Sandwich` (frequentist ridge covariance, Cessie & van Houwelingen 1992):
    $$\widehat{\Sigma}_{\text{sand}} = H^{-1} I_{\text{obs}} H^{-1}.$$
- **Standard errors, Wald statistics, and two-sided $p$-values:**
  $$\mathrm{SE}(\hat{\theta}_j) = \sqrt{\widehat{\Sigma}_{jj}}, \qquad z_j = \frac{\hat{\theta}_j}{\mathrm{SE}(\hat{\theta}_j)}, \qquad p_j = 2\left(1 - \Phi(|z_j|)\right) = \mathrm{erfc}\!\left(\frac{|z_j|}{\sqrt{2}}\right).$$
- **Log-likelihoods, deviance, effective degrees of freedom, and information criteria:**
  $$\ell(\hat{\boldsymbol{\theta}}) = -\sum_{i=1}^{N} \left[\mathrm{softplus}(\hat{\eta}_i) - y_i \hat{\eta}_i\right], \qquad \ell_0 = \begin{cases} B \ln\bar{y} + G \ln(1 - \bar{y}) & \text{if } \texttt{fit\_intercept = true}, \\ -N \ln 2 & \text{if } \texttt{fit\_intercept = false}, \end{cases}$$
  $$D = -2\ell(\hat{\boldsymbol{\theta}}), \qquad D_0 = -2\ell_0, \qquad G^2_{\text{LR}} = D_0 - D, \qquad R^2_{\text{McFadden}} = 1 - \frac{\ell(\hat{\boldsymbol{\theta}})}{\ell_0},$$
  $$\mathrm{df}_{\text{eff}} = \mathrm{tr}\!\left(H^{-1} I_{\text{obs}}\right) \in (0, d] \quad (\text{equals } d \text{ identically when } \lambda = 0),$$
  $$\mathrm{AIC} = -2\ell(\hat{\boldsymbol{\theta}}) + 2\,\mathrm{df}_{\text{eff}}, \qquad \mathrm{BIC} = -2\ell(\hat{\boldsymbol{\theta}}) + \mathrm{df}_{\text{eff}} \ln N.$$

### 3.5 Points-to-Double-the-Odds (PDO) Scorecard Scaling

Following Siddiqi (2017, Ch. 10) and Thomas, Crook & Edelman (2017, Ch. 1), specify anchor parameters:
- Base score $S_0 \in \mathbb{R}$ (e.g., $600$),
- Base Good:Bad odds $O_0 > 0$ at score $S_0$ (e.g., $50:1$, i.e. $\mathrm{PD}_0 = (1 + O_0)^{-1}$),
- Points to Double the Odds $\Delta = \mathrm{PDO} > 0$ (e.g., $20$).

The affine scaling constants are uniquely determined by $S(O_0) = S_0$ and $S(2O) - S(O) = \Delta$:
$$\mathrm{Factor} = \frac{\Delta}{\ln 2}, \qquad \mathrm{Offset} = S_0 - \mathrm{Factor} \cdot \ln(O_0).$$

Since logistic regression models log default odds $\eta(\mathbf{x}) = \ln\!\left(\frac{\mathrm{PD}(\mathbf{x})}{1 - \mathrm{PD}(\mathbf{x})}\right) = \beta_0 + \sum_{j=1}^{p} \beta_j \mathrm{WoE}_{j, k(x_j)}$, the Good:Bad log-odds is $-\eta(\mathbf{x})$, yielding exact continuous scorecard points:
$$S(\mathbf{x}) = \mathrm{Offset} + \mathrm{Factor} \cdot \ln\!\left(\frac{1 - \mathrm{PD}(\mathbf{x})}{\mathrm{PD}(\mathbf{x})}\right) = \mathrm{Offset} - \mathrm{Factor} \cdot \eta(\mathbf{x}).$$

Two algebraically identical point decompositions are provided (`PointAllocation`):
1. **`BasePlusAttributes`**:
   $$B_0 = \mathrm{Offset} - \mathrm{Factor} \cdot \beta_0, \qquad a_{j, k} = -\mathrm{Factor} \cdot \beta_j \cdot \mathrm{WoE}_{j, k}, \qquad S(\mathbf{x}) = B_0 + \sum_{j=1}^{p} a_{j, k(x_j)}.$$
2. **`DistributedIntercept` (Siddiqi 2017, Ch. 10, $p \ge 1$)**:
   $$s_{j, k} = \frac{\mathrm{Offset} - \mathrm{Factor} \cdot \beta_0}{p} - \mathrm{Factor} \cdot \beta_j \cdot \mathrm{WoE}_{j, k}, \qquad S(\mathbf{x}) = \sum_{j=1}^{p} s_{j, k(x_j)}.$$

**Exact PD inversion from score $S$:**
$$\eta(S) = \frac{\mathrm{Offset} - S}{\mathrm{Factor}}, \qquad \mathrm{PD}(S) = \sigma\!\left(\frac{\mathrm{Offset} - S}{\mathrm{Factor}}\right).$$

**Operational integer rounding:** Rounded attribute points $\tilde{a}_{j,k} = \mathrm{round}(a_{j,k})$ and $\tilde{B}_0 = \mathrm{round}(B_0)$ satisfy $|\tilde{S}(\mathbf{x}) - S(\mathbf{x})| \le \frac{p+1}{2}$ (or $\frac{p}{2}$ under `DistributedIntercept`). Exact `f64` points are always retained for parity verification and PD calibration.

- **Complexity:** $O(T_{\text{outer}} \cdot K_{\text{cg}} \cdot N d + N d^2 + d^3)$ time; $O(N d + d^2)$ memory (typically $< 15$ outer iterations).

---

## 4. Discrimination, Calibration, and Stability Metrics

### 4.1 Exact $O(N \log N)$ AUROC, Gini (Accuracy Ratio), and DeLong Variance

Let $s_i \in \mathbb{R}$ denote risk scores oriented so higher $s_i$ implies higher default risk (`ScoreOrientation::HigherMeansRiskier`; for PDO scorecard points where higher score means safer, negate scores $s_i \leftarrow -S_i$ via `ScoreOrientation::HigherMeansSafer`).

Sort pairs $\{(s_i, y_i)\}_{i=1}^N$ in ascending order of $s_i$ in $O(N \log N)$ time, rejecting any non-finite $s_i$. Partition into $B_{\text{tie}}$ contiguous tie blocks $b = 1, \dots, B_{\text{tie}}$ of identical score values, each having $m_{b,0}$ goods and $m_{b,1}$ bads. Define cumulative counts:
$$C_0^{(0)} = 0, \qquad C_b^{(0)} = \sum_{u=1}^{b} m_{u,0}, \qquad C_b^{(1)} = \sum_{u=1}^{b} m_{u,1}.$$

- **Exact Integer Mann-Whitney Concordance (zero cancellation):**
  $$2U = \sum_{b=1}^{B_{\text{tie}}} m_{b,1} \left(2 C_{b-1}^{(0)} + m_{b,0}\right) \in \mathbb{Z}_{\ge 0},$$
  accumulated in `u128` (exact up to $N > 10^{18}$). Then:
  $$\widehat{\mathrm{AUROC}} = \frac{2U}{2 N_1 N_0}, \qquad \widehat{\mathrm{Gini}} = \widehat{\mathrm{AR}} = 2\,\widehat{\mathrm{AUROC}} - 1 = \frac{2U - N_1 N_0}{N_1 N_0},$$
  with the Gini numerator evaluated in `i128` prior to the single final `f64` division (BCBS WP14, 2005, §2.2; Thomas et al., 2017, Ch. 9).

- **Exact $O(N \log N)$ DeLong Variance (DeLong, DeLong & Clarke-Pearson, 1988; Sun & Xu, 2014):**
  For $N_1 \ge 2$ and $N_0 \ge 2$, every bad in tie block $b$ shares structural placement value $V_{10,b}$, and every good shares $V_{01,b}$:
  $$V_{10,b} = \frac{C_{b-1}^{(0)} + \frac{1}{2} m_{b,0}}{N_0}, \qquad V_{01,b} = \frac{(N_1 - C_b^{(1)}) + \frac{1}{2} m_{b,1}}{N_1}.$$
  Since $\frac{1}{N_1}\sum_b m_{b,1} V_{10,b} = \frac{1}{N_0}\sum_b m_{b,0} V_{01,b} = \widehat{\mathrm{AUROC}}$, the unbiased sample variances across obligors are:
  $$S_{10}^2 = \frac{1}{N_1 - 1} \sum_{b=1}^{B_{\text{tie}}} m_{b,1} \left(V_{10,b} - \widehat{\mathrm{AUROC}}\right)^2, \qquad S_{01}^2 = \frac{1}{N_0 - 1} \sum_{b=1}^{B_{\text{tie}}} m_{b,0} \left(V_{01,b} - \widehat{\mathrm{AUROC}}\right)^2,$$
  $$\widehat{\mathrm{Var}}_{\text{DeLong}}\!\left(\widehat{\mathrm{AUROC}}\right) = \frac{S_{10}^2}{N_1} + \frac{S_{01}^2}{N_0}, \qquad \widehat{\mathrm{SE}}\!\left(\widehat{\mathrm{Gini}}\right) = 2\,\widehat{\mathrm{SE}}_{\text{DeLong}}\!\left(\widehat{\mathrm{AUROC}}\right).$$
  Asymptotic $(1 - \alpha)$ Wald CI: $\widehat{\mathrm{AUROC}} \pm z_{1-\alpha/2}\,\widehat{\mathrm{SE}}_{\text{DeLong}}$ (clamped to $[0, 1]$).

### 4.2 Exact $O(N \log N)$ Kolmogorov-Smirnov (KS) Statistic

Using the same sorted tie blocks $b = 1, \dots, B_{\text{tie}}$ (critical: empirical CDFs are right-continuous step functions jumping only at **tie-block endpoints**, never inside a tie block):
$$F_0(t_b) = \frac{C_b^{(0)}}{N_0}, \qquad F_1(t_b) = \frac{C_b^{(1)}}{N_1},$$
$$\mathrm{KS} = \sup_{t \in \mathbb{R}} \left|F_0(t) - F_1(t)\right| = \max_{1 \le b \le B_{\text{tie}}} \left|\frac{C_b^{(0)}}{N_0} - \frac{C_b^{(1)}}{N_1}\right|.$$
We record the maximizing score threshold $t^* = t_{b^*}$, signed difference $F_0(t^*) - F_1(t^*)$, and $(F_0(t^*), F_1(t^*))$.

- **Asymptotic Two-Sample $p$-Value:** Let $n_{\text{eff}} = \frac{N_0 N_1}{N_0 + N_1}$ and $\lambda_{\text{KS}} = \mathrm{KS}\sqrt{n_{\text{eff}}}$ (with optional Stephens, 1970 finite-sample adjustment $\tilde{\lambda}_{\text{KS}} = \mathrm{KS}(\sqrt{n_{\text{eff}}} + 0.12 + 0.11/\sqrt{n_{\text{eff}}})$; both the exact Kolmogorov asymptotic $p$-value $Q_{\text{KS}}(\lambda_{\text{KS}})$ and Stephens-adjusted $p$-value are clearly distinguished):
  $$Q_{\text{KS}}(\lambda) = 2 \sum_{k=1}^{\infty} (-1)^{k-1} \exp\!\left(-2 k^2 \lambda^2\right) = 1 - \frac{\sqrt{2\pi}}{\lambda} \sum_{k=1}^{\infty} \exp\!\left(-\frac{(2k-1)^2 \pi^2}{8\lambda^2}\right).$$
  For $\lambda \ge 0.35$, the first alternating series converges to $< 10^{-15}$ in $\le 12$ terms; for $0 < \lambda < 0.35$, the Jacobi theta dual series converges in $\le 4$ terms.

### 4.3 Hosmer-Lemeshow $\chi^2$ Calibration Test & Brier Score

Given predicted default probabilities $\hat{p}_i \in (0, 1)$ and outcomes $y_i \in \{0, 1\}$, partition the $N$ observations into $G$ risk groups (default $G = 10$ deciles):
- **`HlGrouping::EqualCount` ($\hat{C}$ statistic, Hosmer & Lemeshow 1980):** Sort by $\hat{p}_i$ ascending and slice into $G$ index blocks $[\lfloor (g-1)N/G \rfloor, \lfloor gN/G \rfloor)$ for $g = 1, \dots, G$.
- **`HlGrouping::TieAwareQuantile`:** Sort by $\hat{p}_i$ ascending, placing quantile boundaries strictly between distinct $\hat{p}$ values so tied predictions remain in the same group (yielding $G_{\text{eff}} \le G$ non-empty groups).
- **`HlGrouping::FixedIntervals` ($\hat{H}$ statistic):** Fixed probability intervals $[0, 1/G], (1/G, 2/G], \dots, ((G-1)/G, 1]$, retaining only non-empty groups $G_{\text{eff}}$.

For each non-empty group $g \in \{1, \dots, G_{\text{eff}}\}$ of size $n_g \ge 1$:
$$O_{g,1} = \sum_{i \in g} y_i, \qquad E_{g,1} = \sum_{i \in g} \hat{p}_i, \qquad \bar{p}_g = \frac{E_{g,1}}{n_g}, \qquad E_{g,0} = n_g - E_{g,1}.$$
If any group has $E_{g,1} \le 0$ or $E_{g,0} \le 0$, return `CreditscoreError::DegenerateBin`. Otherwise:
$$H_{\mathrm{HL}} = \sum_{g=1}^{G_{\text{eff}}} \left[\frac{(O_{g,1} - E_{g,1})^2}{E_{g,1}} + \frac{(O_{g,0} - E_{g,0})^2}{E_{g,0}}\right] = \sum_{g=1}^{G_{\text{eff}}} \frac{(O_{g,1} - n_g \bar{p}_g)^2}{n_g \bar{p}_g (1 - \bar{p}_g)}.$$

- **Exact Degrees of Freedom (Hosmer, Lemeshow & Sturdivant, 2013, §5.2; BCBS WP14, 2005, §3.1):**
  $$\mathrm{df} = \begin{cases} G_{\text{eff}} - 2 & \text{`HlSampleMode::InSample` (development sample; requires } G_{\text{eff}} \ge 3), \\ G_{\text{eff}} & \text{`HlSampleMode::OutOfSample` (external validation sample; requires } G_{\text{eff}} \ge 1). \end{cases}$$
- **Exact $p$-value:** $p_{\mathrm{HL}} = 1 - F_{\chi^2_{\mathrm{df}}}(H_{\mathrm{HL}}) = Q\!\left(\frac{\mathrm{df}}{2},\; \frac{H_{\mathrm{HL}}}{2}\right)$.

- **Brier Score and Spiegelhalter (1986) Calibration Test:**
  $$\mathrm{BS} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \mathbb{E}_0[\mathrm{BS}] = \frac{1}{N} \sum_{i=1}^{N} \hat{p}_i (1 - \hat{p}_i),$$
  $$\mathrm{Var}_0(\mathrm{BS}) = \frac{1}{N^2} \sum_{i=1}^{N} (1 - 2\hat{p}_i)^2 \hat{p}_i (1 - \hat{p}_i), \qquad Z_{\text{Spiegel}} = \frac{\mathrm{BS} - \mathbb{E}_0[\mathrm{BS}]}{\sqrt{\mathrm{Var}_0(\mathrm{BS})}} \xrightarrow{d} \mathcal{N}(0, 1).$$

### 4.4 Population Stability Index (PSI) & Characteristic Stability Index (CSI)

Let a fixed set of $K \ge 2$ bins partition the score (for PSI) or characteristic $j$ (for CSI), with baseline/expected counts $n_k^{(E)}$ ($\sum_k n_k^{(E)} = N_E \ge 1$) and monitoring/actual counts $n_k^{(A)}$ ($\sum_k n_k^{(A)} = N_A \ge 1$).

Zero-count handling (`PsiZeroHandling`):
- `Error`: require $n_k^{(E)} > 0$ and $n_k^{(A)} > 0$ for all $k$; $E_k = n_k^{(E)}/N_E$, $A_k = n_k^{(A)}/N_A$.
- `ClipFloor(eps)` ($\varepsilon \in (0, 10^{-2}]$): replace $E_k = \max(n_k^{(E)}/N_E, \varepsilon)$ and $A_k = \max(n_k^{(A)}/N_A, \varepsilon)$ (default exact Siddiqi operational convention, with optional `renormalize: bool` flag).
- `LaplaceSmooth(alpha)` ($\alpha > 0$): $E_k = \frac{n_k^{(E)} + \alpha}{N_E + K\alpha}$, $A_k = \frac{n_k^{(A)} + \alpha}{N_A + K\alpha}$ (strictly sums to 1).

Definition (Jeffreys symmetric divergence, Siddiqi, 2017, Ch. 13):
$$\mathrm{PSI} = \sum_{k=1}^{K} \mathrm{PSI}_k, \qquad \mathrm{PSI}_k = (A_k - E_k) \ln\!\left(\frac{A_k}{E_k}\right) \ge 0.$$

- **Industry stability bands (Siddiqi, 2017, Ch. 13):**
  - `Stable`: $\mathrm{PSI} < 0.10$.
  - `ModerateShift`: $0.10 \le \mathrm{PSI} < 0.25$.
  - `SignificantShift`: $\mathrm{PSI} \ge 0.25$.
- **Asymptotic $\chi^2$ Hypothesis Test (Yurdakul, 2018):** Under $H_0: \boldsymbol{\pi}_A = \boldsymbol{\pi}_E$ for independent multinomial samples of sizes $N_E, N_A$,
  $$T_{\mathrm{PSI}} = \frac{N_E N_A}{N_E + N_A}\, \mathrm{PSI} \xrightarrow{d} \chi^2_{K - 1}, \qquad p_{\mathrm{PSI}} = Q\!\left(\frac{K - 1}{2},\; \frac{T_{\mathrm{PSI}}}{2}\right),$$
  with critical threshold $\mathrm{PSI}_{\text{crit}}(\alpha) = \left(\frac{1}{N_E} + \frac{1}{N_A}\right) \chi^2_{K-1,\, 1-\alpha}$.
- **CSI Score-Shift Contribution (Siddiqi, 2017, Ch. 13):** For characteristic $j$ with scorecard points $a_{j,k}$, the expected mean score drift attributable to feature $j$ is:
  $$\Delta \bar{S}_j = \sum_{k=1}^{K_j} (A_{j,k} - E_{j,k})\, a_{j,k}.$$

---

## 5. Basel PD Backtesting: Binomial & Vasicek Correlated Default Models

Consider a homogeneous rating grade with $n \ge 1$ obligors, assigned forecast probability of default $p \in (0, 1)$, and $d \in \{0, 1, \dots, n\}$ realized defaults (observed default rate $\hat{p} = d / n$).

### 5.1 Exact Binomial Backtest (Independent Defaults)

Following BCBS WP14 (2005, §3.1.1) and Tasche (2008, §3.1), under $H_0: \mathrm{PD} \le p$ with i.i.d. defaults $D \sim \mathrm{Binomial}(n, p)$:
- **Exact one-sided upper-tail $p$-value** (testing PD underestimation):
  $$p_{\text{binom}}^{(\text{upper})} = \mathbb{P}(D \ge d \mid n, p) = \begin{cases} 1 & d = 0, \\ \displaystyle\sum_{k=d}^{n} \binom{n}{k} p^k (1-p)^{n-k} = I_p(d,\; n - d + 1) & 1 \le d \le n, \end{cases}$$
  where $I_x(a, b)$ is the regularized incomplete beta function.
- **Exact one-sided lower-tail $p$-value** (testing PD overestimation / conservatism):
  $$p_{\text{binom}}^{(\text{lower})} = \mathbb{P}(D \le d \mid n, p) = \begin{cases} 1 & d = n, \\ 1 - I_p(d + 1,\; n - d) = I_{1-p}(n - d,\; d + 1) & 0 \le d < n. \end{cases}$$
- **Central two-sided $p$-value:** $p_{\text{binom}}^{(\text{two})} = \min\!\left(1,\; 2\min\!\left(p_{\text{binom}}^{(\text{lower})},\, p_{\text{binom}}^{(\text{upper})}\right)\right)$.
- **Normal approximation $z$-score (BCBS WP14, 2005):**
  $$z_{\text{binom}} = \frac{d - n p}{\sqrt{n p (1 - p)}}, \qquad p_{\text{norm}}^{(\text{upper})} = 1 - \Phi(z_{\text{binom}}).$$
- **Exact Clopper-Pearson $(1 - \alpha)$ Confidence Interval for true PD:**
  $$\mathrm{PD}_{\text{lo}} = \begin{cases} 0 & d = 0, \\ I^{-1}_{\alpha/2}(d,\; n - d + 1) & d \ge 1, \end{cases} \qquad \mathrm{PD}_{\text{hi}} = \begin{cases} 1 & d = n, \\ I^{-1}_{1-\alpha/2}(d + 1,\; n - d) & d < n. \end{cases}$$
- **Basel Traffic Light Classification** (configurable $\alpha_{\text{yellow}} > \alpha_{\text{red}} > 0$, defaults $\alpha_{\text{yellow}} = 0.05$, $\alpha_{\text{red}} = 0.001$ per Tasche, 2008 / BCBS WP14, 2005):
  - `Green`: $p^{(\text{upper})} \ge \alpha_{\text{yellow}}$,
  - `Yellow`: $\alpha_{\text{red}} \le p^{(\text{upper})} < \alpha_{\text{yellow}}$,
  - `Red`: $p^{(\text{upper})} < \alpha_{\text{red}}$.
  Critical rejection threshold $k_\alpha = \min\{k \in \{0, \dots, n\} : \mathbb{P}(D \ge k) \le \alpha\}$ (found via binary search in $O(\log n)$ evaluations of $I_p$).

### 5.2 Vasicek Single-Factor Correlated Default Model Backtest

Under the one-factor Gaussian copula / Asymptotic Single Risk Factor (ASRF) model (Vasicek, 2002; BCBS WP14, 2005, §3.1.2; Tasche, 2008, §3.2), latent asset return for obligor $i \in \{1, \dots, n\}$ is:
$$R_i = \sqrt{\rho}\, Z + \sqrt{1 - \rho}\, \varepsilon_i, \qquad Z, \varepsilon_1, \dots, \varepsilon_n \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1), \quad \rho \in (0, 1).$$
Obligor $i$ defaults iff $R_i \le \Phi^{-1}(p)$. Conditional on the systematic factor $Z = z$, defaults are mutually independent with conditional default probability:
$$p(z; p, \rho) = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{\rho}\, z}{\sqrt{1 - \rho}}\right).$$

#### 5.2.1 Exact Finite-Sample Vasicek-Binomial Integral (Tasche, 2008, Eq. 11–13)
The exact unconditional upper-tail probability of at least $d$ defaults out of $n$ correlated obligors is:
$$p_{\text{vasicek, exact}}^{(\text{upper})}(d; n, p, \rho) = \mathbb{P}(D \ge d) = \int_{-\infty}^{\infty} I_{p(z; p, \rho)}(d,\; n - d + 1)\, \phi(z)\, dz$$
(for $d = 0$, $p_{\text{vasicek, exact}}^{(\text{upper})} = 1$; in the limit $\rho \to 0^+$, it recovers the exact binomial $p$-value $I_p(d, n-d+1)$).

**Numerical Quadrature Protocol (Uniformly Accurate to $< 10^{-12}$ for $n \in [1, 10^9]$):**  
As $n$ grows large (e.g., $n = 250{,}000$), the conditional tail $I_{p(z)}(d, n-d+1)$ transitions sharply from $1$ to $0$ over a narrow interval of width $O(1/\sqrt{n})$ centered at the asymptotic crossover point:
$$z^* = \frac{\Phi^{-1}(p) - \sqrt{1 - \rho}\, \Phi^{-1}(\hat{p}^*)}{\sqrt{\rho}}, \qquad \hat{p}^* = \mathrm{clamp}\!\left(\frac{d - 0.5}{n},\; 10^{-12},\; 1 - 10^{-12}\right).$$
Naive global Gauss-Hermite quadrature misses this narrow layer for large $n$. Instead:
1. Compute the local standard deviation of $z$ induced by binomial sampling variance via the delta method:
   $$\sigma_z = \sqrt{\frac{1 - \rho}{\rho}}\, \frac{\sqrt{\hat{p}^*(1 - \hat{p}^*) / n}}{\phi(\Phi^{-1}(\hat{p}^*))}.$$
2. Bracket the active transition window $[a, b] = [\max(-12, z^* - 10\sigma_z),\; \min(12, z^* + 10\sigma_z)]$ (for small $n$ or extreme $d \in \{1, n\}$, expand to cover $[-10, 10]$).
3. Partition $(-\infty, \infty)$ into three exact regions:
   - $(-\infty, a]$: since $I_{p(z)}(d, n-d+1) \to 1$ monotonically as $z \to -\infty$, verify $1 - I_{p(a)} < 10^{-15}$ (expanding $a$ leftward if not) and integrate analytically: $\int_{-\infty}^{a} \phi(z)\,dz = \Phi(a)$.
   - $[b, +\infty)$: verify $I_{p(b)} < 10^{-15}$ (expanding $b$ rightward if not), contributing $< 10^{-15}$.
   - $[a, b]$: integrate $\int_a^b I_{p(z)}(d, n-d+1)\phi(z)\,dz$ via **composite 32-point Gauss-Legendre quadrature** (subdividing $[a, b]$ into sub-panels adaptively until adjacent refinements agree to $< 10^{-13}$).

#### 5.2.2 Asymptotic Large Homogeneous Portfolio (LHP) Limit (Vasicek, 2002)
As $n \to \infty$, $\hat{p} = D/n \xrightarrow{d} p(Z)$ with closed-form CDF and upper-tail $p$-value (for $0 < \hat{p} < 1$):
$$F_{\text{Vasicek}}(\hat{p}; p, \rho) = \Phi\!\left(\frac{\sqrt{1 - \rho}\, \Phi^{-1}(\hat{p}) - \Phi^{-1}(p)}{\sqrt{\rho}}\right),$$
$$p_{\text{vasicek, asymp}}^{(\text{upper})}(\hat{p}; p, \rho) = 1 - F_{\text{Vasicek}}(\hat{p}; p, \rho) = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{1 - \rho}\, \Phi^{-1}(\hat{p})}{\sqrt{\rho}}\right).$$
Implied worst-case default rate at confidence level $1 - \alpha$ (Vasicek quantile, Basel II/III IRB UL formula):
$$q_{1-\alpha}(p, \rho) = \Phi\!\left(\frac{\Phi^{-1}(p) + \sqrt{\rho}\, \Phi^{-1}(1 - \alpha)}{\sqrt{1 - \rho}}\right).$$

#### 5.2.3 Basel II/III IRB Asset Correlation Presets (`BaselCorrelation`)
Per BCBS (2006, §§272–273, 328–330) / CRR Art. 153–154:
- **Corporate:** $\rho_{\text{corp}}(p) = 0.12 \frac{1 - e^{-50p}}{1 - e^{-50}} + 0.24 \left(1 - \frac{1 - e^{-50p}}{1 - e^{-50}}\right)$.
- **SME (firm-size adjustment for annual sales $S \in [5, 50]$ million EUR):**
  $$\rho_{\text{SME}}(p, S) = \rho_{\text{corp}}(p) - 0.04 \left(1 - \frac{\mathrm{clamp}(S, 5, 50) - 5}{45}\right).$$
- **Other Retail:** $\rho_{\text{retail}}(p) = 0.03 \frac{1 - e^{-35p}}{1 - e^{-35}} + 0.16 \left(1 - \frac{1 - e^{-35p}}{1 - e^{-35}}\right)$.
- **Residential Mortgage:** $\rho = 0.15$.
- **Qualifying Revolving Retail (QRRE):** $\rho = 0.04$.
- **Fixed:** user-specified $\rho \in (0, 1)$.

#### 5.2.4 Multi-Period Correlated Backtest (Tasche, 2008, §3.3)
Over $T \ge 1$ independent annual observation periods $t = 1, \dots, T$ with $(n_t, d_t, p_t)$ and constant intra-period asset correlation $\rho \in (0, 1)$ (independent systematic factors $Z_1, \dots, Z_T \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$):
- Under the asymptotic normal-transform test (when $0 < d_t < n_t$, with continuity-adjusted $\tilde{p}_t = \mathrm{clamp}(d_t / n_t, \frac{0.5}{n_t}, 1 - \frac{0.5}{n_t})$):
  $$\hat{Z}_t = \frac{\Phi^{-1}(p_t) - \sqrt{1 - \rho}\,\Phi^{-1}(\tilde{p}_t)}{\sqrt{\rho}}, \qquad \bar{Z}_T = \frac{1}{T} \sum_{t=1}^{T} \hat{Z}_t \sim \mathcal{N}\!\left(0, \frac{1}{T}\right),$$
  yielding multi-period upper-tail (underestimation) statistic $Z_{\text{multi}} = -\sqrt{T}\,\bar{Z}_T \sim \mathcal{N}(0, 1)$ and $p_{\text{multi}}^{(\text{upper})} = 1 - \Phi(Z_{\text{multi}}) = \Phi(\sqrt{T}\,\bar{Z}_T)$.
- Exact multi-period mean default rate variance under finite $n_t$ (Tasche, 2008, §3.3.1, normal approximation to $\bar{D}_T = \frac{1}{T} \sum_{t=1}^{T} \hat{p}_t$):
  $$\mathbb{E}[\hat{p}_t] = p_t, \qquad \mathrm{Var}(\hat{p}_t) = \frac{p_t(1 - p_t)}{n_t} + \frac{n_t - 1}{n_t}\left(\Phi_2(\Phi^{-1}(p_t), \Phi^{-1}(p_t); \rho) - p_t^2\right),$$
  where the symmetric bivariate normal quadrant probability $\Phi_2(c, c; \rho) = \int_{-\infty}^{\infty} \left[p(z; p_t, \rho)\right]^2 \phi(z)\,dz$ is evaluated by Gauss-Legendre quadrature to $< 10^{-13}$, giving:
  $$Z_{\text{Tasche}} = \frac{\sum_{t=1}^{T} (\hat{p}_t - p_t)}{\sqrt{\sum_{t=1}^{T} \mathrm{Var}(\hat{p}_t)}}, \qquad p_{\text{Tasche}}^{(\text{upper})} = 1 - \Phi(Z_{\text{Tasche}}).$$

---

## 6. Deterministic Parallel Bootstrap Confidence Intervals

Following Efron & Tibshirani (1993), let $B_{\text{rep}}$ be the number of bootstrap replicates (e.g., $B_{\text{rep}} = 200$ or $1{,}000$) and confidence level $1 - \alpha \in (0, 1)$ (default $0.95$).

### 6.1 Thread-Count-Invariant PRNG Seeding
- PRNG: `Xoshiro256PlusPlus` (Blackman & Vigna, 2021) seeded from `SplitMix64`.
- Replicate $r \in \{0, \dots, B_{\text{rep}} - 1\}$ receives an independent deterministic RNG state initialized from `SplitMix64(base_seed.wrapping_add(r as u64))`.
- Parallel execution across worker threads via `std::thread::scope` partitions replicate indices into disjoint chunks and writes results by replicate index, guaranteeing **bit-for-bit identical output regardless of thread count**.

### 6.2 Resampling Strategies (`BootstrapStrategy`)
- **`Stratified` (default for credit scoring):** Resample $N_0$ indices with replacement from $\{i : y_i = 0\}$ and $N_1$ indices with replacement from $\{i : y_i = 1\}$. Preserves class prevalence exactly and prevents degenerate single-class replicates when $\bar{y}$ is small.
- **`Unstratified`:** Draw $N$ indices uniformly with replacement from $\{0, \dots, N-1\}$. Degenerate single-class replicates are skipped and counted (returning `CreditscoreError::InsufficientBootstrapReplicates` if fewer than 2 valid replicates remain).

### 6.3 Confidence Interval Methods (`CiMethod`)
Let $\hat{\theta}$ be the point estimate on the full sample and $\hat{\theta}^*_{(1)} \le \dots \le \hat{\theta}^*_{(B)}$ be the sorted bootstrap replicates. Quantiles $Q_q(\hat{\theta}^*)$ use Hyndman & Fan (1996) Type 7 linear interpolation (exact parity with `numpy.quantile`): for $h = q(B - 1)$, $j = \lfloor h \rfloor$, $f = h - j$, $Q_q = (1 - f)\hat{\theta}^*_{(j+1)} + f\hat{\theta}^*_{(j+2)}$.

1. **`Percentile`:** $\left[Q_{\alpha/2}(\hat{\theta}^*),\; Q_{1-\alpha/2}(\hat{\theta}^*)\right]$.
2. **`Basic` (Pivotal):** $\left[2\hat{\theta} - Q_{1-\alpha/2}(\hat{\theta}^*),\; 2\hat{\theta} - Q_{\alpha/2}(\hat{\theta}^*)\right]$.
3. **`BCa` (Bias-Corrected and Accelerated, Efron & Tibshirani 1993, Ch. 14):**
   - Bias correction: $\hat{z}_0 = \Phi^{-1}\!\left(\frac{\#\{\hat{\theta}^*_r < \hat{\theta}\} + \frac{1}{2}\#\{\hat{\theta}^*_r = \hat{\theta}\}}{B}\right)$ (clamped away from $\{0, 1\}$ to avoid $\pm\infty$).
   - Acceleration $\hat{a}$: computed from leave-one-out / grouped jackknife influence values $U_m = \bar{\theta}_{(\cdot)} - \hat{\theta}_{(-m)}$ (for $N > 2{,}000$, $M_{\text{jack}} = 200$ stratified delete-$d$ jackknife blocks, exact when $M_{\text{jack}} = N$):
     $$\hat{a} = \frac{\sum_{m=1}^{M_{\text{jack}}} U_m^3}{6 \left(\sum_{m=1}^{M_{\text{jack}}} U_m^2\right)^{3/2}}.$$
   - Adjusted quantile probabilities:
     $$\alpha_1 = \Phi\!\left(\hat{z}_0 + \frac{\hat{z}_0 + z_{\alpha/2}}{1 - \hat{a}(\hat{z}_0 + z_{\alpha/2})}\right), \qquad \alpha_2 = \Phi\!\left(\hat{z}_0 + \frac{\hat{z}_0 + z_{1-\alpha/2}}{1 - \hat{a}(\hat{z}_0 + z_{1-\alpha/2})}\right),$$
     yielding $\left[Q_{\alpha_1}(\hat{\theta}^*),\; Q_{\alpha_2}(\hat{\theta}^*)\right]$.

Metrics jointly bootstrapped: **AUROC, Gini, KS, Brier score, Hosmer-Lemeshow $\chi^2$, observed default rate**, and (when a baseline distribution is supplied) **PSI**.

---

## 7. Pure-`std` Special Functions & Linear Algebra Accuracy Protocols

Because `creditscore-core` has **zero external dependencies**, all special functions and linear algebra primitives are implemented directly in IEEE-754 `f64`:

| Primitive | Method | Accuracy Target |
|---|---|---|
| `erf(x)`, `erfc(x)` | Cody (1969) piecewise rational Chebyshev approximations | $\le 2 \times 10^{-15}$ rel. error |
| $\Phi(x)$, $1 - \Phi(x)$ | $\frac{1}{2}\mathrm{erfc}(-x/\sqrt{2})$, $\frac{1}{2}\mathrm{erfc}(x/\sqrt{2})$ | $\le 2 \times 10^{-15}$ rel. error (no upper-tail cancellation) |
| $\Phi^{-1}(p)$ | Acklam (2003) minimax rational approximation + 1 Halley step using exact `erfc` | $\le 5 \times 10^{-16}$ (full `f64`) |
| $\ln\Gamma(x)$ | Lanczos ($g = 7, n = 9$, Godfrey 2001) + reflection for $x < 0.5$ | $\le 2 \times 10^{-15}$ rel. error |
| $P(a, x), Q(a, x)$ | Power series ($x < a+1$) & modified Lentz continued fraction ($x \ge a+1$) | $\le 10^{-14}$ |
| $I_x(a, b)$ | Symmetry ($x > \frac{a+1}{a+b+2}$) + modified Lentz continued fraction (Press et al., 2007) | $\le 10^{-14}$ |
| $I^{-1}_p(a, b)$, $\chi^2_{\text{ppf}}$ | Asymptotic / Wilson-Hilferty initializer + safeguarded Newton-Halley + bisection fallback | $\le 10^{-13}$ |
| $Q_{\text{KS}}(\lambda)$ | Alternating series ($\lambda \ge 0.35$) & Jacobi theta dual series ($\lambda < 0.35$) | $\le 10^{-15}$ |
| Dense symmetric PD solve/inv | Cholesky $L L^\top$ factorization (`O(d^3/3)`) | Backward stable |
| General dense solve/inv | LU decomposition with partial pivoting (`O(2d^3/3)`) | Backward stable |
| Iterative Hessian solve | Jacobi-preconditioned Conjugate Gradient (matrix-free) | Residual $\le \tau_t$ |

---

## 8. Algorithmic Complexity Summary

| Component | Time Complexity | Space Complexity | Parallelism |
|---|---|---|---|
| Exact DP Monotonic WoE Binning ($p$ features) | $O\!\left(p\,(N \log N + K_{\max} M^2 \log M)\right)$ | $O(N + K_{\max} M^2)$ | `std::thread::scope` over features |
| L2 Newton-CG Logistic Regression | $O\!\left(T_{\text{outer}} K_{\text{cg}} N d + N d^2 + d^3\right)$ | $O(N d + d^2)$ | Row-chunk `std::thread::scope` in $J, g, H\mathbf{v}$ |
| PDO Scorecard Construction & Scoring | $O(p K_{\max} + N p \log K_{\max})$ | $O(p K_{\max} + N)$ | Row-chunk scoring |
| Exact AUROC, Gini, DeLong SE, KS | $O(N \log N)$ | $O(N)$ | Single shared sort for AUROC + DeLong + KS |
| Hosmer-Lemeshow $\chi^2$ & Brier | $O(N \log N)$ | $O(N)$ | Single sort on $\hat{p}$ |
| PSI / CSI | $O((N_E + N_A)\log K)$ | $O(K)$ | Independent per feature |
| Binomial & Exact Vasicek Backtest | $O(\log n + Q)$ per grade ($Q \le 512$ nodes) | $O(1)$ | Independent per grade |
| Stratified Bootstrap ($B_{\text{rep}}$ reps) | $O\!\left(B_{\text{rep}} N \log N / T_{\text{threads}}\right)$ | $O(T_{\text{threads}} N + B_{\text{rep}})$ | Deterministic per-replicate `std::thread::scope` |

---

## 9. Academic References

1. **Basel Committee on Banking Supervision (BCBS) (2005).** *Studies on the Validation of Internal Rating Systems*, Working Paper No. 14, Bank for International Settlements, May 2005.
2. **Basel Committee on Banking Supervision (BCBS) (2006).** *International Convergence of Capital Measurement and Capital Standards: A Revised Framework (Comprehensive Version)*, Bank for International Settlements, June 2006.
3. **Blackman, D., & Vigna, S. (2021).** Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), Article 36, 1–32.
4. **Cody, W. J. (1969).** Rational Chebyshev approximations for the error function. *Mathematics of Computation*, 23(107), 631–637.
5. **DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988).** Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*, 44(3), 837–845.
6. **Efron, B., & Tibshirani, R. J. (1993).** *An Introduction to the Bootstrap*. Chapman & Hall/CRC Monographs on Statistics and Applied Probability.
7. **Hosmer, D. W., & Lemeshow, S. (1980).** Goodness of fit tests for the multiple logistic regression model. *Communications in Statistics — Theory and Methods*, 9(10), 1043–1069.
8. **Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013).** *Applied Logistic Regression* (3rd ed.). John Wiley & Sons.
9. **Hyndman, R. J., & Fan, Y. (1996).** Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
10. **Le Cessie, S., & van Houwelingen, J. C. (1992).** Ridge estimators in logistic regression. *Journal of the Royal Statistical Society: Series C (Applied Statistics)*, 41(1), 191–201.
11. **Lin, C.-J., Weng, R. C., & Keerthi, S. S. (2008).** Trust region Newton method for large-scale logistic regression. *Journal of Machine Learning Research*, 9, 627–650.
12. **Nocedal, J., & Wright, S. J. (2006).** *Numerical Optimization* (2nd ed.). Springer.
13. **Siddiqi, N. (2017).** *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards* (2nd ed.). John Wiley & Sons.
14. **Spiegelhalter, D. J. (1986).** Probabilistic prediction in patient management and clinical trials. *Statistics in Medicine*, 5(5), 421–433.
15. **Stephens, M. A. (1970).** Use of the Kolmogorov-Smirnov, Cramér-von Mises and related statistics without extensive tables. *Journal of the Royal Statistical Society: Series B*, 32(1), 115–122.
16. **Sun, X., & Xu, W. (2014).** Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 1389–1393.
17. **Tasche, D. (2008).** Validation of internal rating systems and PD estimates. In G. Christodoulakis & S. Satchell (Eds.), *The Analytics of Risk Model Validation* (pp. 169–196). Academic Press / Elsevier. (Also arXiv:physics/0606071.)
18. **Thomas, L. C., Crook, J. N., & Edelman, D. B. (2017).** *Credit Scoring and Its Applications* (2nd ed.). SIAM Monographs on Mathematical Modeling and Computation.
19. **Vasicek, O. A. (2002).** The distribution of loan portfolio value. *Risk*, 15(12), 160–162.
20. **Yurdakul, B. (2018).** *Statistical Properties of Population Stability Index*. PhD Dissertation, Western Michigan University.
