"""Thin ergonomic wrappers over pure-Rust `jaspbayes_rs` BMA & log-space inclusion BF kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .core import import_jaspbayes

__all__ = [
    "ModelPosteriors",
    "compute_model_posteriors",
    "inclusion_bfs",
    "matched_inclusion_bfs",
    "select_bma_models",
    "weighted_empirical_kde",
    "weighted_empirical_quantiles",
]


@dataclass(frozen=True)
class ModelPosteriors:
    """Log-space and probability-scale model comparison quantities (`P(M)`, `P(M|data)`, `BF_M`)."""

    log_prior_probs: np.ndarray
    log_post_probs: np.ndarray
    prior_probs: np.ndarray
    post_probs: np.ndarray
    bf_m: np.ndarray
    log_bf_m: np.ndarray


def compute_model_posteriors(
    log_evidence: Sequence[float] | np.ndarray,
    prior_probs: Sequence[float] | np.ndarray,
) -> ModelPosteriors:
    """Compute exact log-space model posteriors `P(M|data)` and model odds `BF_M` via Rust."""
    jb = import_jaspbayes("BMA model posteriors")
    res = jb.compute_model_posteriors(
        [float(v) for v in log_evidence],
        [float(v) for v in prior_probs],
    )
    return ModelPosteriors(
        log_prior_probs=np.asarray(res["log_prior_probs"], dtype=np.float64),
        log_post_probs=np.asarray(res["log_post_probs"], dtype=np.float64),
        prior_probs=np.asarray(res["prior_probs"], dtype=np.float64),
        post_probs=np.asarray(res["post_probs"], dtype=np.float64),
        bf_m=np.asarray(res["bf_m"], dtype=np.float64),
        log_bf_m=np.asarray(res["log_bf_m"], dtype=np.float64),
    )


def select_bma_models(
    models: Sequence[Any],
    get_prob: Callable[[Any], float],
    get_terms: Callable[[Any], Sequence[Any]] | None = None,
    *,
    target_mass: float = 0.999,
    min_prob: float = 1e-5,
    max_models: int = 512,
) -> tuple[list[Any], np.ndarray, float]:
    """Select BMA models by cumulative posterior mass via Rust with explicit omitted-mass accounting."""
    if not models:
        return [], np.empty(0, dtype=np.float64), 0.0
    jb = import_jaspbayes("BMA model selection")
    probs = [float(get_prob(m)) for m in models]

    term_ids: list[list[int]] | None = None
    if get_terms is not None:
        id_map: dict[Any, int] = {}
        term_ids = []
        for m in models:
            row_ids: list[int] = []
            for tk in get_terms(m):
                tid = id_map.setdefault(tk, len(id_map))
                row_ids.append(tid)
            term_ids.append(row_ids)

    res = jb.select_bma_model_indices(
        probs,
        model_terms=term_ids,
        target_mass=float(target_mass),
        min_prob=float(min_prob),
        max_models=int(max_models),
    )
    selected = [models[int(i)] for i in res["indices"]]
    weights = np.asarray(res["weights"], dtype=np.float64)
    return selected, weights, float(res["omitted_mass"])


def weighted_empirical_quantiles(
    draw_arrays: Sequence[np.ndarray],
    weights: Sequence[float] | np.ndarray,
    probs: Sequence[float],
) -> list[float]:
    """Exact deterministic weighted empirical CDF quantiles via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes("weighted empirical quantiles")
    arrays = [np.asarray(a, dtype=np.float64).ravel().tolist() for a in draw_arrays]
    w_list = [float(w) for w in weights]
    p_list = [float(p) for p in probs]
    return [float(q) for q in jb.weighted_empirical_quantiles(arrays, w_list, p_list)]


def weighted_empirical_kde(
    grid: np.ndarray,
    draw_arrays: Sequence[np.ndarray],
    weights: Sequence[float] | np.ndarray,
    *,
    reflect_bounds: tuple[float, float] | None = None,
    max_kde_points: int = 2000,
) -> np.ndarray | None:
    """Silverman-bandwidth weighted Gaussian KDE via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes("weighted empirical KDE")
    g_list = np.asarray(grid, dtype=np.float64).ravel().tolist()
    arrays = [np.asarray(a, dtype=np.float64).ravel().tolist() for a in draw_arrays]
    w_list = [float(w) for w in weights]
    bounds = (float(reflect_bounds[0]), float(reflect_bounds[1])) if reflect_bounds is not None else None
    out = jb.weighted_empirical_kde(
        g_list, arrays, w_list, reflect_bounds=bounds, max_kde_points=int(max_kde_points)
    )
    return np.asarray(out, dtype=np.float64) if out is not None else None


def _to_incl_arrays(res: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        "p_incl_prior": np.asarray(res["p_incl_prior"], dtype=np.float64),
        "p_excl_prior": np.asarray(res["p_excl_prior"], dtype=np.float64),
        "p_incl": np.asarray(res["p_incl"], dtype=np.float64),
        "p_excl": np.asarray(res["p_excl"], dtype=np.float64),
        "bf_incl": np.asarray(res["bf_incl"], dtype=np.float64),
        "log_bf_incl": np.asarray(res["log_bf_incl"], dtype=np.float64),
    }


def inclusion_bfs(
    which_mat: np.ndarray,
    *,
    log_post_probs: np.ndarray,
    log_prior_probs: np.ndarray,
    forced_mask: Sequence[bool] | None = None,
) -> dict[str, np.ndarray]:
    """All-models log-space inclusion Bayes factors via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes("inclusion Bayes factors")
    wm = np.asarray(which_mat)
    n_models, p = wm.shape
    flat = (wm > 0).astype(np.uint8).ravel().tolist()
    res = jb.inclusion_bfs(
        flat,
        int(n_models),
        int(p),
        np.asarray(log_post_probs, dtype=np.float64).tolist(),
        np.asarray(log_prior_probs, dtype=np.float64).tolist(),
        forced_mask=[bool(f) for f in forced_mask] if forced_mask is not None else None,
    )
    return _to_incl_arrays(res)


def matched_inclusion_bfs(
    post_probs: np.ndarray,
    prior_probs: np.ndarray,
    which_mat: np.ndarray,
    *,
    log_post_probs: np.ndarray | None = None,
    log_prior_probs: np.ndarray | None = None,
    exact_prior_incl: Sequence[float] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Matched-models log-space inclusion Bayes factors via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes("matched-models inclusion Bayes factors")
    wm = np.asarray(which_mat)
    n_models, p = wm.shape
    flat = (wm > 0).astype(np.uint8).ravel().tolist()
    lp_post = (
        np.asarray(log_post_probs, dtype=np.float64)
        if log_post_probs is not None
        else np.where(post_probs > 0.0, np.log(np.maximum(post_probs, 1e-300)), -np.inf)
    )
    lp_prior = (
        np.asarray(log_prior_probs, dtype=np.float64)
        if log_prior_probs is not None
        else np.where(prior_probs > 0.0, np.log(np.maximum(prior_probs, 1e-300)), -np.inf)
    )
    exact_pr_list = (
        [float(v) for v in exact_prior_incl] if exact_prior_incl is not None else None
    )
    res = jb.matched_inclusion_bfs(
        flat,
        int(n_models),
        int(p),
        lp_post.tolist(),
        lp_prior.tolist(),
        exact_prior_incl=exact_pr_list,
    )
    return _to_incl_arrays(res)
