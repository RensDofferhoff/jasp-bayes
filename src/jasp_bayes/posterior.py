"""Thin wrappers over pure-Rust `jaspbayes_rs` posterior draw summarization primitives."""

from __future__ import annotations

import numpy as np

from .core import import_jaspbayes

__all__ = [
    "equal_tailed_interval",
    "hpd_interval",
    "summarize_posterior_draws",
]


def hpd_interval(draws: np.ndarray, prob: float = 0.95) -> tuple[float, float]:
    """Compute the shortest highest posterior density (HPD) interval via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes("HPD interval")
    lo, hi = jb.hpd_interval(np.asarray(draws, dtype=np.float64).ravel().tolist(), float(prob))
    return float(lo), float(hi)


def equal_tailed_interval(draws: np.ndarray, prob: float = 0.95) -> tuple[float, float]:
    """Compute equal-tailed credible interval `(alpha/2, 1 - alpha/2)` via pure-Rust `jaspbayes_rs`."""
    jb = import_jaspbayes("equal-tailed credible interval")
    lo, hi = jb.equal_tailed_interval(
        np.asarray(draws, dtype=np.float64).ravel().tolist(), float(prob)
    )
    return float(lo), float(hi)


def summarize_posterior_draws(draws: np.ndarray, ci_level: float = 0.95) -> dict[str, float]:
    """Summarize 1D posterior draws into mean, SD, median, equal-tailed CI, and HPD via Rust."""
    jb = import_jaspbayes("posterior draw summary")
    res = jb.summarize_draws(np.asarray(draws, dtype=np.float64).ravel().tolist(), float(ci_level))
    return {k: float(v) for k, v in res.items()}
