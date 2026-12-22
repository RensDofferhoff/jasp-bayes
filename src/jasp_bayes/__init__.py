"""Shared Bayesian statistical workflows for NEO JASP Python modules.

Clean layered split:
- Pure statistical math (`bma`, `posterior`, and built-in parallel batch kernels) lives in
  `jaspBayesCore` (`jaspbayes_rs`); `jasp-bayes` provides thin ergonomic Python wrappers.
- Visual BF symbols & NaN-safe display conversion live in `jasp-graphs` (`evidence.py`);
  `jasp-bayes` re-exports them as `recode_bf`, `bf_header`, and `bf_incl_header`.
- JASP-aware Bayesian workflow glue (generic sequential & robustness runners with
  cooperative cancellation, chart bridges, model-prior option weights, Westfall post-hoc
  tables, and BMA omitted-mass footnotes) lives natively in `jasp-bayes`.
"""

from .bma import (
    ModelPosteriors,
    compute_model_posteriors,
    inclusion_bfs,
    matched_inclusion_bfs,
    select_bma_models,
    weighted_empirical_kde,
    weighted_empirical_quantiles,
)
from .core import (
    bf_header,
    bf_incl_header,
    import_jaspbayes,
    logsumexp,
    normalize_hypothesis,
    recode_bf,
    safe_exp,
    vovk_sellke_mpr,
)
from .posterior import (
    equal_tailed_interval,
    hpd_interval,
    summarize_posterior_draws,
)
from .robustness import (
    RobustnessBFResult,
    build_robustness_chart,
    make_correlation_kappa_grid,
    make_prior_width_grid,
    run_robustness_bf,
)
from .sequential import (
    SequentialBFResult,
    build_sequential_chart,
    run_sequential_bf,
    sequential_checkpoints,
)
from .workflows import (
    WESTFALL_POST_HOC_FOOTNOTE,
    compute_model_prior_weights,
    emit_westfall_post_hoc_table,
    omitted_mass_footnote,
    westfall_prior_odds,
)

__all__ = [
    "ModelPosteriors",
    "RobustnessBFResult",
    "SequentialBFResult",
    "WESTFALL_POST_HOC_FOOTNOTE",
    "bf_header",
    "bf_incl_header",
    "build_robustness_chart",
    "build_sequential_chart",
    "compute_model_posteriors",
    "compute_model_prior_weights",
    "emit_westfall_post_hoc_table",
    "equal_tailed_interval",
    "hpd_interval",
    "import_jaspbayes",
    "inclusion_bfs",
    "logsumexp",
    "make_correlation_kappa_grid",
    "make_prior_width_grid",
    "matched_inclusion_bfs",
    "normalize_hypothesis",
    "omitted_mass_footnote",
    "recode_bf",
    "run_robustness_bf",
    "run_sequential_bf",
    "safe_exp",
    "select_bma_models",
    "sequential_checkpoints",
    "summarize_posterior_draws",
    "vovk_sellke_mpr",
    "weighted_empirical_kde",
    "weighted_empirical_quantiles",
    "westfall_prior_odds",
]
