# `jasp-bayes` — Shared Bayesian Workflow Specification

`jasp-bayes` (`python/packages/jasp-bayes`) is the shared JASP Bayesian workflow layer for NEO Python modules (`jasp-ttests`, `jasp-anova`, `jasp-regression`, `jasp-frequencies`, `jasp-mixed-models`, `jasp-learn-bayes`).

## Layering Contract

- **Pure statistical math** (BMA log-space posteriors, inclusion BFs, cumulative-mass selection, empirical quantiles/KDE, HPD intervals, and Rayon batch sequential/robustness kernels) lives in **`jaspBayesCore`** (`jaspbayes_rs`). `jasp-bayes` exposes thin typed Python/NumPy wrappers over `jaspbayes_rs`.
- **Visual plots & BF display formatting** (`bf_symbol`, `bf_incl_symbol`, NaN-safe `bf_display_value`, Jeffreys thresholds, Vega-Lite v6 Bayesian plots) live in **`jasp-graphs`**. `jasp-bayes` re-exports `recode_bf`, `bf_header`, and `bf_incl_header` from `jasp-graphs`.
- **Runtime & caching infrastructure** (`@jasp.step`, CAS, `Dataset`, `Report`, CLI) lives in **`jasp-sdk`**, which contains zero statistical code.
- **JASP Bayesian workflow glue** lives natively in **`jasp-bayes`**: cooperative-cancellation sequential & robustness drivers, chart bridges, model-prior option weights, Westfall multiplicity post-hoc tables, and BMA omitted-mass footnotes.

---

## 1. Core Utilities (`jasp_bayes.core`)

| Symbol | Delegates To | Formula / Behavior |
|---|---|---|
| `import_jaspbayes(context)` | `jaspbayes_rs` | Lazy import with clear error message if wheel is missing. |
| `safe_exp(x)` | — | `NaN -> NaN`, `x >= 709.78 -> +inf`, `x <= -745.0 -> 0.0`, else $\exp(x)$. |
| `logsumexp(vals)` | NumPy | $m + \ln \sum_{i \in \text{finite}} \exp(x_i - m)$, $m = \max x_i$; returns $-\infty$ if empty. |
| `normalize_hypothesis(alt)` | — | Maps `"twoSided"` / `"two-sided"` $\to$ `"two-sided"`, `"greater"` $\to$ `"greater"`, `"less"` $\to$ `"less"`. |
| `recode_bf(bf10, bf_type, *, log_bf10)` | `jasp_graphs.bf_display_value` | NaN-safe log-space conversion to `BF10`, `BF01`, or `LogBF10`. |
| `bf_header(bf_type, *, alternative)` | `jasp_graphs.bf_symbol` | Column symbol (`BF₁₀`, `BF₊₀`, `BF₋₀`, `BF₀₁`, `log(BF₁₀)`, etc.). |
| `bf_incl_header(bf_type)` | `jasp_graphs.bf_incl_symbol` | `BFᵢₙcₗ`, `BFₑₓcₗ`, or `log(BFᵢₙcₗ)`. |
| `vovk_sellke_mpr(p)` | — | $\text{MPR}(p) = 1 / (-e p \ln p)$ for $0 < p < e^{-1}$, $1$ for $p \ge e^{-1}$, $+\infty$ for $p = 0$. |

---

## 2. Bayesian Model Averaging & Posteriors (`jasp_bayes.bma`, `jasp_bayes.posterior`)

All mathematical implementations live in `jaspBayesCore` (`crates/jaspbayes-core/src/bma.rs` and `posterior.rs`):

- **`compute_model_posteriors(log_evidence, prior_probs)`** — Log-space posterior normalization and $O(n)$ leave-one-out `logaddexp` model odds (avoiding $1 - P(M_i \mid y)$ cancellation when one model dominates):

```math
\ln \mathrm{BF}_{M_i} = \bigl[\ln P(M_i \mid y) - \ln P(\neg M_i \mid y)\bigr] - \bigl[\ln P(M_i) - \ln P(\neg M_i)\bigr]
```

- **`inclusion_bfs(which_mat, *, log_post_probs, log_prior_probs, forced_mask)`** — All-models log-space $\mathrm{BF}_{\mathrm{incl}}$ over included vs. excluded model partitions ($I_j$ vs. $E_j$); forced terms receive $\mathrm{BF}_{\mathrm{incl}} = 1$.
- **`matched_inclusion_bfs(post_probs, prior_probs, which_mat, *, log_post_probs, log_prior_probs)`** — Matched-models inclusion BFs (Mathôt's rule), normalizing `p_incl_prior`, `p_excl_prior`, `p_incl`, and `p_excl` via `logaddexp` over matched pairs so the odds identity holds in truncated or hereditary model spaces.
- **`select_bma_models(models, get_prob, get_terms, *, target_mass=0.999, min_prob=1e-5, max_models=512)`** — Retains descending-posterior models until cumulative mass reaches `target_mass` and remaining relative mass falls below `min_prob` (capped at `max_models`), guarantees the top model for every effect with inclusion mass $\ge 10^{-4}$, and returns `(selected, normalized_weights, omitted_mass)`.
- **`weighted_empirical_quantiles(draw_arrays, weights, probs)`** — Exact deterministic weighted empirical CDF midpoint interpolation (R Type-7 for a single component), preserving point masses and skewness.
- **`weighted_empirical_kde(grid, draw_arrays, weights, *, reflect_bounds, max_kde_points=2000)`** — Silverman-bandwidth weighted Gaussian KDE using Kish effective sample size $n_{\mathrm{eff}} = 1 / \sum w_i^2$, with optional boundary reflection (e.g., $[0, 1]$ for $R^2$).
- **`hpd_interval(draws, prob)` / `equal_tailed_interval(draws, prob)` / `summarize_posterior_draws(draws, ci_level)`** — Chen–Shao shortest HPD interval and Type-7 equal-tailed credible interval.

---

## 3. Generalized Sequential & Robustness Analysis (`jasp_bayes.sequential`, `jasp_bayes.robustness`)

- **`sequential_checkpoints(n_total, *, min_n=1, max_points=None, dense_prefix=30)`** — Preserves every integer in `[min_n, min_n + dense_prefix - 1]` and smoothly spaces remaining checkpoints up to `n_total` when `max_points` is active.
- **`run_sequential_bf(n_total, eval_prefix, ...)`** — Generic sequential BF driver supporting cooperative UI cancellation (`jasp.check_cancelled()`), optional leading neutral padding (`pad_prefix_bf=1.0`), and degenerate-slice fallback (`on_error_bf`). Built-in analyses with Rayon batch kernels (`sequential_one_sample`, `sequential_independent`, `pearson_sequential`, `kendall_sequential`, `binomial_sequential`) call `jaspbayes_rs` directly and use `build_sequential_chart` for unified plotting.
- **`make_prior_width_grid(low=0.0005, high=1.5, n_points=400, *, include_points=())`** — Sorted unique sweep grid guaranteeing inclusion of user and benchmark widths ($r = \sqrt{2}/2, 1, \sqrt{2}$).
- **`make_correlation_kappa_grid(n_points=50)`** — Matches `bstats:::makeKappas` on $(0, 2]$: $k_i = \sin(\frac{3\pi}{2} + \frac{\pi}{2}\frac{i}{n-1}) + 1$, $k_0 = k_1/10$, $k_{n-1} = 1$, $\kappa = 2k$.
- **`run_robustness_bf(scales, eval_scale, ...)`** — Generic robustness sweep with optional point-null leading unit padding (`pad_initial_unit`), cancellation checks, and $\max \mathrm{BF}_{10}$ tracking.
- **`build_sequential_chart(...)` / `build_robustness_chart(...)`** — Uniform bridges to `jasp_graphs.bf_sequential` and `jasp_graphs.bf_robustness` accepting `SequentialBFResult` / `RobustnessBFResult`, `pl.DataFrame`, or `dict`.

---

## 4. Shared JASP Bayesian Workflows (`jasp_bayes.workflows`)

### Model-Prior Option Weights (`compute_model_prior_weights`)
For $p$ tested (non-nuisance) terms and a candidate model $M$ containing $k = |M|$ tested terms:

| `model_prior` | Unnormalized Model Weight $w_M$ |
|---|---|
| `"uniform"` | $1$ |
| `"betaBinomial"` ($\alpha, \beta$) | $\mathrm{B}(k + \alpha, p - k + \beta) / \mathrm{B}(\alpha, \beta)$ |
| `"Wilson"` ($\lambda$) | $\mathrm{B}(k + 1, p - k + \max(\lambda p, 10^{-6})) / \mathrm{B}(1, \max(\lambda p, 10^{-6}))$ |
| `"Castillo"` ($u$) | $\mathrm{B}(k + 1, p - k + \max(p^u, 10^{-6})) / \mathrm{B}(1, \max(p^u, 10^{-6}))$ |
| `"Bernoulli"` ($p_B$) | $p_B^k (1 - p_B)^{p - k}$ |
| `"custom"` ($\pi_j \in [10^{-6}, 1-10^{-6}]$) | $\prod_{j \in \mathcal{A}(M)} \pi_j^{\mathbf{1}[j \in M]} (1 - \pi_j)^{\mathbf{1}[j \notin M]}$, where $\mathcal{A}(M)$ omits interactions whose strict lower-order terms are absent when `enforce_marginality=True` |

### Westfall Multiplicity Post-Hoc Comparisons (`westfall_prior_odds`, `emit_westfall_post_hoc_table`)
For a factor with $L$ levels (Westfall, Johnson, & Utts, 1997), fixing the global null probability across all $\binom{L}{2}$ pairwise tests to $0.5$ yields per-comparison null probability $p_0 = 0.5^{2/L}$ and pairwise prior odds:
```math
\mathrm{Prior\ Odds} = \begin{cases} 1 & L \le 2 \\ \dfrac{1 - 0.5^{2/L}}{0.5^{2/L}} & L > 2 \end{cases}
```
`emit_westfall_post_hoc_table` formats `Prior Odds`, `Posterior Odds` $= \exp(\ln\text{Prior Odds} + \ln\text{BF}_U)$, uncorrected `BF_U` (appending `, U` to the column header and attaching `WESTFALL_POST_HOC_FOOTNOTE` when `null_control=True`, and inverting both odds and BF cleanly for `BF01`), and `error %`.

### BMA Omitted-Mass Disclosure (`omitted_mass_footnote`)
Emits a standard JASP footnote whenever `omitted_mass > threshold` (default `1e-4`, i.e., `0.01%`), reporting retained/total model counts and the exact omitted posterior mass percentage.
