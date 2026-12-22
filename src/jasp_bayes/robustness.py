"""Generalized Bayes factor prior-robustness analysis & plotting bridge across NEO JASP."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp
import jasp_graphs as jg

from .core import normalize_hypothesis, safe_exp

__all__ = [
    "RobustnessBFResult",
    "build_robustness_chart",
    "make_correlation_kappa_grid",
    "make_prior_width_grid",
    "run_robustness_bf",
]


@dataclass(frozen=True)
class RobustnessBFResult:
    """Standard Bayes factor robustness sweep across prior scale values."""

    scales: list[float]
    bf10: list[float]
    log_bf10: list[float]
    max_bf10: float
    max_log_bf10: float
    max_scale: float

    def to_polars(self, scale_col: str = "rscale") -> pl.DataFrame:
        return pl.DataFrame(
            {
                scale_col: pl.Series(scale_col, self.scales, dtype=pl.Float64),
                "bf10": pl.Series("bf10", self.bf10, dtype=pl.Float64),
                "log_bf10": pl.Series("log_bf10", self.log_bf10, dtype=pl.Float64),
            }
        )

    def to_dict(self, scale_key: str = "rscale") -> dict[str, list[float]]:
        return {scale_key: list(self.scales), "bf10": list(self.bf10), "log_bf10": list(self.log_bf10)}


def make_prior_width_grid(
    low: float = 0.0005,
    high: float = 1.5,
    n_points: int = 400,
    *,
    include_points: Sequence[float] = (),
) -> np.ndarray:
    """Build a sorted unique prior-width sweep grid including landmark points (e.g. user, wide, ultrawide)."""
    hi = max(float(high), *(float(p) for p in include_points if math.isfinite(float(p)))) if include_points else float(high)
    parts: list[np.ndarray] = [np.linspace(float(low), hi, max(2, int(n_points)))]
    extras = [float(p) for p in include_points if math.isfinite(float(p)) and float(p) > 0.0]
    if extras:
        parts.append(np.asarray(extras, dtype=np.float64))
    return np.unique(np.concatenate(parts))


def make_correlation_kappa_grid(n_points: int = 50) -> np.ndarray:
    """Build JASP's stretched-beta correlation kappa grid (`bstats:::makeKappas`), spaced in `(0, 2]`."""
    kappas = np.sin(np.linspace(1.5 * math.pi, 2.0 * math.pi, max(3, int(n_points)))) + 1.0
    kappas[0] = kappas[1] / 10.0
    kappas[-1] = 1.0
    return 2.0 * kappas


def _unpack_bf_pair(raw: float | tuple[float, float] | Mapping[str, Any]) -> tuple[float, float]:
    if isinstance(raw, Mapping):
        lbf = float(raw["log_bf10"]) if "log_bf10" in raw else float("nan")
        bf = float(raw["bf10"]) if "bf10" in raw else safe_exp(lbf)
        if not math.isfinite(lbf) and math.isfinite(bf) and bf > 0.0:
            lbf = math.log(bf)
        return bf, lbf
    if isinstance(raw, tuple):
        return float(raw[0]), float(raw[1])
    lbf_v = float(raw)
    return safe_exp(lbf_v), lbf_v


def run_robustness_bf(
    scales: Sequence[float] | np.ndarray,
    eval_scale: Callable[[float], float | tuple[float, float] | Mapping[str, Any] | None],
    *,
    pad_initial_unit: int = 0,
    check_every: int = 16,
    on_error_bf: float | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> RobustnessBFResult:
    """Generic Bayes factor robustness driver sweeping `scales` across any JASP analysis.

    Parameters
    ----------
    scales:
        Prior width / scale grid to evaluate.
    eval_scale:
        Callable `eval_scale(r)` returning `(bf10, log_bf10)`, a `dict` with `bf10`/`log_bf10`,
        a bare `log_bf10` float, or `None` to skip.
    pad_initial_unit:
        Number of leading near-zero grid points to assign the exact point-null limit
        `BF10 = 1.0, log_bf10 = 0.0` (used by correlation kappa sweeps).
    on_error_bf:
        Optional fallback BF10 when `eval_scale(r)` raises or returns non-finite values.
    check_cancelled:
        Cooperative cancellation callback (defaults to `jasp.check_cancelled`).
    """
    cancel_fn = check_cancelled if check_cancelled is not None else jasp.check_cancelled
    grid = [float(s) for s in scales]
    pad_n = max(0, min(int(pad_initial_unit), len(grid)))

    out_s: list[float] = list(grid[:pad_n])
    bfs: list[float] = [1.0] * pad_n
    lbfs: list[float] = [0.0] * pad_n

    stride = max(1, int(check_every))
    for idx, r in enumerate(grid[pad_n:]):
        if idx % stride == 0:
            cancel_fn()
        try:
            raw = eval_scale(r)
        except Exception:
            if on_error_bf is not None:
                err_bf = float(on_error_bf)
                out_s.append(r)
                bfs.append(err_bf)
                lbfs.append(math.log(err_bf) if err_bf > 0.0 else float("-inf"))
                continue
            raise
        if raw is None:
            continue
        bf_v, lbf_v = _unpack_bf_pair(raw)
        if on_error_bf is not None and not math.isfinite(lbf_v):
            bf_v = float(on_error_bf)
            lbf_v = math.log(bf_v) if bf_v > 0.0 else float("-inf")
        out_s.append(r)
        bfs.append(bf_v)
        lbfs.append(lbf_v)

    fin_idx = [i for i, v in enumerate(lbfs) if math.isfinite(v)]
    if fin_idx:
        best_i = max(fin_idx, key=lambda i: lbfs[i])
        max_lbf = lbfs[best_i]
        max_bf = bfs[best_i]
        max_r = out_s[best_i]
    else:
        max_lbf = float("nan")
        max_bf = float("nan")
        max_r = float("nan")

    return RobustnessBFResult(
        scales=out_s,
        bf10=bfs,
        log_bf10=lbfs,
        max_bf10=max_bf,
        max_log_bf10=max_lbf,
        max_scale=max_r,
    )


def _extract_rob_arrays(
    rob: RobustnessBFResult | pl.DataFrame | Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if isinstance(rob, RobustnessBFResult):
        return (
            np.asarray(rob.scales, dtype=np.float64),
            np.asarray(rob.bf10, dtype=np.float64),
            np.asarray(rob.log_bf10, dtype=np.float64),
        )
    if isinstance(rob, pl.DataFrame):
        sc_col = "rscale" if "rscale" in rob.columns else "scales"
        lbf_arr = rob["log_bf10"].to_numpy() if "log_bf10" in rob.columns else None
        return rob[sc_col].to_numpy(), rob["bf10"].to_numpy(), lbf_arr
    sc_key = "rscale" if "rscale" in rob else "scales"
    lbf_raw = rob.get("log_bf10")
    return (
        np.asarray(rob[sc_key], dtype=np.float64),
        np.asarray(rob["bf10"], dtype=np.float64),
        np.asarray(lbf_raw, dtype=np.float64) if lbf_raw is not None else None,
    )


def build_robustness_chart(
    rob: RobustnessBFResult | pl.DataFrame | Mapping[str, Any],
    *,
    user_rscale: float,
    user_bf10: float,
    user_log_bf10: float | None = None,
    hypothesis: str = "two-sided",
    bf_type: jg.BFType = "BF10",
    show_max_bf: bool = True,
    show_pizza: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Build a JASP Bayes Factor Robustness Check chart from any robustness curve payload."""
    scales, bf10, log_bf10 = _extract_rob_arrays(rob)
    return jg.bf_robustness(
        scales,
        bf10,
        log_bf10=log_bf10,
        user_rscale=float(user_rscale),
        user_bf10=float(user_bf10),
        user_log_bf10=float(user_log_bf10) if user_log_bf10 is not None else None,
        hypothesis=normalize_hypothesis(hypothesis),
        bf_type=bf_type,
        show_max_bf=show_max_bf,
        show_pizza=show_pizza,
        width=width,
        height=height,
    )
