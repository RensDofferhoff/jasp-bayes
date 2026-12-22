"""Unit tests for the `jasp-bayes` cross-module Bayesian workflow package."""

from __future__ import annotations

import math

import numpy as np
import pytest

import jasp_bayes as jb


def test_core_math_and_bf_recoding() -> None:
    assert jb.safe_exp(1000.0) == float("inf")
    assert jb.safe_exp(-1000.0) == 0.0
    assert math.isnan(jb.safe_exp(float("nan")))
    assert jb.logsumexp([-math.inf, -math.inf]) == -math.inf
    assert math.isclose(jb.logsumexp([0.0, 0.0]), math.log(2.0), rel_tol=1e-12)

    # Huge log BF (e^1000) handled cleanly without overflow/NaN
    assert jb.recode_bf(float("inf"), "LogBF10", log_bf10=1000.0) == 1000.0
    assert jb.recode_bf(float("inf"), "BF01", log_bf10=1000.0) == 0.0
    assert jb.recode_bf(0.0, "BF01", log_bf10=-1000.0) == float("inf")
    assert math.isnan(jb.recode_bf(float("nan"), "BF10"))

    assert jb.normalize_hypothesis("twoSided") == "two-sided"
    assert jb.normalize_hypothesis("greater") == "greater"
    assert jb.normalize_hypothesis("less") == "less"
    assert jb.bf_incl_header("BF10") == "BFᵢₙcₗ"
    assert jb.bf_incl_header("BF01") == "BFₑₓcₗ"
    assert jb.bf_incl_header("LogBF10") == "log(BFᵢₙcₗ)"
    assert jb.vovk_sellke_mpr(0.5) == 1.0
    assert jb.vovk_sellke_mpr(0.01) > 7.9


def test_compute_model_posteriors_no_cancellation() -> None:
    # Even when model 1 has log evidence +100 over model 0 (BF10 = e^100 ~ 2.7e43),
    # BF_M must equal e^100 rather than Inf or NaN from 1 - P(M|data) cancellation.
    res = jb.compute_model_posteriors([0.0, 100.0], [0.5, 0.5])
    assert math.isclose(res.log_bf_m[1], 100.0, rel_tol=1e-12)
    assert math.isclose(res.bf_m[1], math.exp(100.0), rel_tol=1e-12)
    assert math.isclose(res.log_bf_m[0], -100.0, rel_tol=1e-12)
    assert math.isclose(res.post_probs[1], 1.0, rel_tol=1e-12)


def test_select_bma_models_retains_all_64_symmetric_models() -> None:
    models = [{"id": i, "p": 1.0 / 64.0, "terms": [f"f{i % 6}"]} for i in range(64)]
    selected, weights, omitted = jb.select_bma_models(
        models,
        get_prob=lambda m: m["p"],
        get_terms=lambda m: m["terms"],
    )
    assert len(selected) == 64
    assert math.isclose(float(np.sum(weights)), 1.0, rel_tol=1e-12)
    assert math.isclose(omitted, 0.0, abs_tol=1e-12)


def test_weighted_empirical_quantiles_and_kde_preserve_skew_and_point_mass() -> None:
    rng = np.random.default_rng(7)
    r2_draws = rng.beta(1.5, 8.0, size=20_000)
    q_direct = [float(q) for q in np.quantile(r2_draws, [0.025, 0.5, 0.975])]
    q_mix = jb.weighted_empirical_quantiles([r2_draws], [1.0], [0.025, 0.5, 0.975])
    assert np.allclose(q_direct, q_mix, atol=1e-12)

    # 60% point mass at 0 + 40% shifted Normal(10, 0.1)
    q_spike = jb.weighted_empirical_quantiles(
        [np.zeros(100), np.full(100, 10.0)], [0.6, 0.4], [0.25, 0.5, 0.8]
    )
    assert q_spike[0] == 0.0 and q_spike[1] == 0.0 and q_spike[2] == 10.0

    grid = np.linspace(0.0, 1.0, 128)
    dens = jb.weighted_empirical_kde(grid, [r2_draws], [1.0], reflect_bounds=(0.0, 1.0))
    assert dens is not None
    area = float(np.trapezoid(dens, grid))
    assert 0.9 <= area <= 1.1


def test_log_space_inclusion_bfs_no_cancellation() -> None:
    which = np.array([[1, 0], [1, 1]], dtype=np.int64)
    log_prior = np.array([math.log(0.5), math.log(0.5)])
    log_marg = np.array([0.0, 95.0])
    lse = float(np.logaddexp(log_marg[0] + log_prior[0], log_marg[1] + log_prior[1]))
    log_post = log_marg + log_prior - lse

    res_all = jb.inclusion_bfs(
        which,
        log_post_probs=log_post,
        log_prior_probs=log_prior,
        forced_mask=[True, False],
    )
    assert math.isclose(res_all["log_bf_incl"][1], 95.0, rel_tol=1e-12)
    assert math.isclose(res_all["bf_incl"][1], math.exp(95.0), rel_tol=1e-12)
    assert res_all["bf_incl"][0] == 1.0

    res_match = jb.matched_inclusion_bfs(
        np.exp(log_post),
        np.exp(log_prior),
        which,
        log_post_probs=log_post,
        log_prior_probs=log_prior,
    )
    assert math.isclose(res_match["log_bf_incl"][1], 95.0, rel_tol=1e-12)

    # Truncated model space: matched prior/posterior probabilities normalize over matched pairs
    which_t = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=np.int64)
    res_trunc = jb.matched_inclusion_bfs(
        np.array([0.01, 0.09, 0.90]), np.array([0.25, 0.25, 0.50]), which_t
    )
    assert math.isclose(res_trunc["p_incl_prior"][1], 0.5, rel_tol=1e-12)
    assert math.isclose(res_trunc["p_incl"][1], 0.9, rel_tol=1e-12)
    assert math.isclose(res_trunc["bf_incl"][1], 9.0, rel_tol=1e-12)


def test_posterior_hpd_and_summary() -> None:
    rng = np.random.default_rng(123)
    draws = rng.exponential(scale=2.0, size=50_000)
    hpd_lo, hpd_hi = jb.hpd_interval(draws, 0.95)
    et_lo, et_hi = jb.equal_tailed_interval(draws, 0.95)
    # Right-skewed exponential: shortest 95% HPD starts near 0 and is strictly narrower than ET
    assert hpd_lo < et_lo
    assert (hpd_hi - hpd_lo) < (et_hi - et_lo)
    summ = jb.summarize_posterior_draws(draws, 0.95)
    assert math.isclose(summ["mean"], 2.0, rel_tol=0.03)
    assert summ["hpd_lower"] == hpd_lo and summ["hpd_upper"] == hpd_hi


def test_sequential_and_robustness_runners_and_charts() -> None:
    pts = jb.sequential_checkpoints(200, min_n=3, max_points=40, dense_prefix=10)
    assert pts[0] == 3 and pts[-1] == 200 and pts[:10] == list(range(3, 13))

    calls = 0

    def cancel_probe() -> None:
        nonlocal calls
        calls += 1

    seq = jb.run_sequential_bf(
        n_total=12,
        eval_prefix=lambda k: {"bf10": math.exp(0.2 * k), "log_bf10": 0.2 * k},
        min_n=3,
        pad_prefix_bf=1.0,
        check_every=3,
        check_cancelled=cancel_probe,
    )
    assert seq.n == list(range(1, 13))
    assert seq.bf10[:2] == [1.0, 1.0]
    assert math.isclose(seq.log_bf10[-1], 2.4, rel_tol=1e-12)
    assert calls >= 3
    assert seq.to_polars().height == 12

    seq_chart = jb.build_sequential_chart(
        seq,
        hypothesis="twoSided",
        bf_type="BF10",
        robustness_curves={"Wide (r = 1)": seq},
    )
    assert seq_chart is not None

    grid = jb.make_prior_width_grid(0.05, 1.5, 25, include_points=[0.707, 1.0, math.sqrt(2.0)])
    rob = jb.run_robustness_bf(
        grid,
        eval_scale=lambda r: -(r - 0.7) ** 2 + 2.0,
        check_every=5,
        check_cancelled=cancel_probe,
    )
    assert len(rob.scales) == len(grid)
    assert abs(rob.max_scale - 0.7) < 0.05
    assert math.isclose(rob.max_log_bf10, 2.0, abs_tol=0.01)

    rob_chart = jb.build_robustness_chart(
        rob,
        user_rscale=0.707,
        user_bf10=math.exp(2.0),
        user_log_bf10=2.0,
        hypothesis="twoSided",
        bf_type="BF10",
    )
    assert rob_chart is not None

    kappas = jb.make_correlation_kappa_grid(50)
    assert len(kappas) == 50 and math.isclose(float(kappas[-1]), 2.0, rel_tol=1e-12)
    assert float(kappas[0]) > 0.0


def test_sequential_on_error_fallback() -> None:
    def flaky(k: int) -> dict[str, float]:
        if k == 4:
            raise ZeroDivisionError("degenerate slice")
        return {"bf10": float(k), "log_bf10": math.log(k)}

    res = jb.run_sequential_bf(6, flaky, min_n=3, on_error_bf=1.0, check_cancelled=lambda: None)
    assert res.n == [3, 4, 5, 6]
    assert res.bf10 == [3.0, 1.0, 5.0, 6.0]


def test_workflows_model_priors_westfall_and_omitted_mass() -> None:
    import jasp

    tested = [("A", frozenset({"A"})), ("B", frozenset({"B"})), ("A:B", frozenset({"A", "B"}))]
    subsets = [set(), {"A"}, {"B"}, {"A", "B"}, {"A", "B", "A:B"}]
    w_unif = jb.compute_model_prior_weights(subsets, tested, model_prior="uniform")
    assert all(math.isclose(w, 0.2, rel_tol=1e-12) for w in w_unif)

    w_bb = jb.compute_model_prior_weights(
        subsets, tested, model_prior="betaBinomial", alpha=1.0, beta=1.0
    )
    assert math.isclose(sum(w_bb), 1.0, rel_tol=1e-12)

    assert math.isclose(jb.westfall_prior_odds(2), 1.0, rel_tol=1e-12)
    assert math.isclose(jb.westfall_prior_odds(4), (1.0 - math.sqrt(0.5)) / math.sqrt(0.5), rel_tol=1e-12)

    rpt = jasp.Report()
    jb.emit_westfall_post_hoc_table(
        rpt,
        "post_hoc/g",
        "Post Hoc Comparisons — g",
        [
            {
                "level_1": "A",
                "level_2": "B",
                "prior_odds": 0.5874,
                "bf10_uncorrected": 12.0,
                "log_bf10_uncorrected": math.log(12.0),
                "rel_error": 0.001,
            }
        ],
        bf_type="BF10",
        null_control=True,
    )
    tbl = rpt.to_document().nodes[0]
    assert len(tbl.rows) == 1 and math.isclose(tbl.rows[0]["bf_u"], 12.0, rel_tol=1e-9)
    assert len(tbl.footnotes) == 1

    assert jb.omitted_mass_footnote(1e-6) is None
    fn = jb.omitted_mass_footnote(0.015, n_retained=512, n_total=1024)
    assert fn is not None and "1.50%" in fn.text and "512 of 1024" in fn.text


def test_rust_batch_sequential_and_robustness_kernels() -> None:
    rs = jb.import_jaspbayes("batch kernel test")
    rng = np.random.default_rng(42)
    x = rng.normal(0.5, 1.0, size=40)
    y = 0.6 * x + rng.normal(0.0, 0.8, size=40)

    # Independent t-test parallel sequential
    vals = np.concatenate([x[:20], y[:20]]).tolist()
    grps = ([0, 1] * 20)
    seq_ind = rs.sequential_independent(vals, grps, rscale=0.70710678, alternative="two-sided")
    assert len(seq_ind["n"]) > 10 and all(math.isfinite(v) for v in seq_ind["log_bf10"])

    # Pearson & Kendall parallel robustness & sequential
    kappas = jb.make_correlation_kappa_grid(20)[2:].tolist()
    r_val = float(np.corrcoef(x, y)[0, 1])
    rob_p = rs.pearson_robustness_curve(r_val, len(x), kappas, alternative="two-sided")
    assert len(rob_p["bf10"]) == len(kappas)
    seq_p = rs.pearson_sequential(x.tolist(), y.tolist(), kappa=1.0, alternative="two-sided")
    assert seq_p["n"][0] == 3 and seq_p["n"][-1] == len(x)

    rob_k = rs.kendall_robustness_curve(0.35, len(x), kappas, alternative="two-sided")
    assert len(rob_k["bf10"]) == len(kappas)
    seq_k = rs.kendall_sequential(x.tolist(), y.tolist(), kappa=1.0, alternative="two-sided")
    assert seq_k["n"][0] == 3 and seq_k["n"][-1] == len(x)

    # Binomial parallel sequential
    flags = [bool(i % 3 != 0) for i in range(30)]
    seq_b = rs.binomial_sequential(flags, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="two-sided")
    assert seq_b["n"] == list(range(1, 31))
    assert all(math.isfinite(v) for v in seq_b["log_bf10"])
