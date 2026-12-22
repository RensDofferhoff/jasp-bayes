"""Core Bayesian runtime glue, overflow-safe helpers, and `jasp-graphs` evidence re-exports."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

import jasp_graphs as jg

__all__ = [
    "bf_header",
    "bf_incl_header",
    "import_jaspbayes",
    "logsumexp",
    "normalize_hypothesis",
    "recode_bf",
    "safe_exp",
    "vovk_sellke_mpr",
]


def import_jaspbayes(context: str = "Bayesian analyses") -> Any:
    """Import the Rust `jaspbayes_rs` numerical engine with a clear error if absent."""
    try:
        import jaspbayes_rs as jb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(f"jaspbayes_rs is required for {context}.") from exc
    return jb


def safe_exp(x: float) -> float:
    """Overflow/underflow-safe `math.exp` matching IEEE-754 / Rust `f64::exp` semantics."""
    if not math.isfinite(x):
        if math.isnan(x):
            return float("nan")
        return float("inf") if x > 0.0 else 0.0
    if x >= 709.78:
        return float("inf")
    if x <= -745.0:
        return 0.0
    return math.exp(x)


def logsumexp(vals: Sequence[float] | np.ndarray) -> float:
    """Numerically stable log-sum-exp over all finite entries (returns `-inf` if none)."""
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return float("-inf")
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return float("-inf")
    m = float(np.max(fin))
    return m + math.log(float(np.sum(np.exp(fin - m))))


def normalize_hypothesis(alternative: str) -> jg.Hypothesis:
    """Normalize JASP QML/Python alternative strings (`twoSided`, `two-sided`, `greater`, `less`)."""
    if alternative == "greater":
        return "greater"
    if alternative == "less":
        return "less"
    return "two-sided"


def recode_bf(
    bf10: float,
    bf_type: jg.BFType | str = "BF10",
    *,
    log_bf10: float | None = None,
) -> float:
    """Convert a Bayes factor into `BF10`, `BF01`, or `LogBF10` via `jasp-graphs` (NaN-safe)."""
    return jg.bf_display_value(
        float(bf10),
        bf_type,  # type: ignore[arg-type]
        log_bf10=log_bf10,
        allow_nan=True,
    )


def bf_header(bf_type: jg.BFType | str = "BF10", *, alternative: str = "two-sided") -> str:
    """Return formatted Bayes factor column header via `jasp_graphs.bf_symbol`."""
    return jg.bf_symbol(bf_type, normalize_hypothesis(alternative))  # type: ignore[arg-type]


def bf_incl_header(bf_type: jg.BFType | str = "BF10") -> str:
    """Return formatted inclusion Bayes factor header via `jasp_graphs.bf_incl_symbol`."""
    return jg.bf_incl_symbol(bf_type)  # type: ignore[arg-type]


def vovk_sellke_mpr(p: float) -> float:
    """Vovk-Sellke Maximum p-Ratio upper bound on BF₁₀: `1 / (-e * p * ln(p))` for `p < 1/e`."""
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p == 0.0:
        return float("inf")
    if p >= math.exp(-1.0):
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))
