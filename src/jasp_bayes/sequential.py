"""Generalized sequential Bayes factor analysis & plotting bridge across NEO JASP analyses."""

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
    "SequentialBFResult",
    "build_sequential_chart",
    "run_sequential_bf",
    "sequential_checkpoints",
]


@dataclass(frozen=True)
class SequentialBFResult:
    """Standard sequential Bayes factor trajectory across increasing sample sizes `n`."""

    n: list[int]
    bf10: list[float]
    log_bf10: list[float]

    def to_polars(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "n": pl.Series("n", self.n, dtype=pl.Int64),
                "bf10": pl.Series("bf10", self.bf10, dtype=pl.Float64),
                "log_bf10": pl.Series("log_bf10", self.log_bf10, dtype=pl.Float64),
            }
        )

    def to_dict(self) -> dict[str, list[Any]]:
        return {"n": list(self.n), "bf10": list(self.bf10), "log_bf10": list(self.log_bf10)}

    def to_curve_dict(self) -> dict[str, list[Any]]:
        """Format compatible with `jasp_graphs.bf_sequential(..., robustness_curves=...)`."""
        return self.to_dict()


def sequential_checkpoints(
    n_total: int,
    *,
    min_n: int = 1,
    max_points: int | None = None,
    dense_prefix: int = 30,
) -> list[int]:
    """Plan increasing integer sample-size checkpoints from `min_n` to `n_total`.

    When `max_points` is set and `n_total - min_n + 1 > max_points`, preserves every
    integer in the initial `dense_prefix` observations and smoothly spaces the remainder
    so the early evidence trajectory stays crisp while large-N runs stay fast.
    """
    start = max(1, int(min_n))
    end = int(n_total)
    if end < start:
        return []
    span = end - start + 1
    if max_points is None or span <= int(max_points):
        return list(range(start, end + 1))

    cap = max(2, int(max_points))
    prefix_end = min(end, start + max(0, int(dense_prefix)) - 1)
    if prefix_end - start + 1 >= cap:
        pts = np.linspace(start, end, cap)
        return sorted({int(round(v)) for v in pts} | {start, end})

    prefix = list(range(start, prefix_end + 1))
    rem = cap - len(prefix)
    tail = [int(round(v)) for v in np.linspace(prefix_end + 1, end, max(1, rem))]
    return sorted(set(prefix) | set(tail) | {end})


def _unpack_bf_pair(raw: float | tuple[float, float] | Mapping[str, Any]) -> tuple[float, float]:
    """Accept `(bf10, log_bf10)`, a dict with `bf10`/`log_bf10`, or a bare `log_bf10` float."""
    if isinstance(raw, Mapping):
        lbf = float(raw["log_bf10"]) if "log_bf10" in raw else float("nan")
        bf = float(raw["bf10"]) if "bf10" in raw else safe_exp(lbf)
        if not math.isfinite(lbf) and math.isfinite(bf) and bf > 0.0:
            lbf = math.log(bf)
        return bf, lbf
    if isinstance(raw, tuple):
        bf_v, lbf_v = float(raw[0]), float(raw[1])
        return bf_v, lbf_v
    lbf_v = float(raw)
    return safe_exp(lbf_v), lbf_v


def run_sequential_bf(
    n_total: int,
    eval_prefix: Callable[[int], float | tuple[float, float] | Mapping[str, Any] | None],
    *,
    min_n: int = 1,
    checkpoints: Sequence[int] | None = None,
    max_points: int | None = None,
    dense_prefix: int = 30,
    pad_prefix_bf: float | None = None,
    check_every: int = 16,
    on_error_bf: float | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> SequentialBFResult:
    """Generic sequential Bayes factor driver reusable across any JASP analysis.

    Parameters
    ----------
    n_total:
        Total number of available observations.
    eval_prefix:
        Callable `eval_prefix(k)` evaluating the BF on the first `k` observations.
        May return a `(bf10, log_bf10)` tuple, a `dict` with `bf10`/`log_bf10` keys
        (such as any `jaspbayes_rs` result), a scalar `log_bf10`, or `None` to skip `k`.
    min_n:
        Smallest sample size at which the test statistic is well-defined.
    checkpoints:
        Explicit sample sizes to evaluate; defaults to `sequential_checkpoints(...)`.
    pad_prefix_bf:
        If set (e.g. `1.0`), prepends `(1..min_n - 1)` with that neutral BF10 value.
    on_error_bf:
        If set (e.g. `1.0`), substitutes this BF10 when `eval_prefix(k)` raises or
        produces a non-finite/non-positive BF instead of propagating or skipping.
    check_cancelled:
        Cooperative cancellation callback (defaults to `jasp.check_cancelled`).
    """
    cancel_fn = check_cancelled if check_cancelled is not None else jasp.check_cancelled
    ns: list[int] = []
    bfs: list[float] = []
    lbfs: list[float] = []

    if pad_prefix_bf is not None and min_n > 1:
        pad_bf = float(pad_prefix_bf)
        pad_lbf = math.log(pad_bf) if pad_bf > 0.0 else float("-inf")
        for k in range(1, min(int(min_n), int(n_total) + 1)):
            ns.append(k)
            bfs.append(pad_bf)
            lbfs.append(pad_lbf)

    pts = (
        list(checkpoints)
        if checkpoints is not None
        else sequential_checkpoints(
            n_total, min_n=min_n, max_points=max_points, dense_prefix=dense_prefix
        )
    )
    stride = max(1, int(check_every))
    for idx, k in enumerate(pts):
        if idx % stride == 0:
            cancel_fn()
        try:
            raw = eval_prefix(int(k))
        except Exception:
            if on_error_bf is not None:
                err_bf = float(on_error_bf)
                ns.append(int(k))
                bfs.append(err_bf)
                lbfs.append(math.log(err_bf) if err_bf > 0.0 else float("-inf"))
                continue
            raise
        if raw is None:
            if on_error_bf is not None:
                err_bf = float(on_error_bf)
                ns.append(int(k))
                bfs.append(err_bf)
                lbfs.append(math.log(err_bf) if err_bf > 0.0 else float("-inf"))
            continue
        bf_v, lbf_v = _unpack_bf_pair(raw)
        if on_error_bf is not None and (not math.isfinite(bf_v) or bf_v <= 0.0):
            bf_v = float(on_error_bf)
            lbf_v = math.log(bf_v) if bf_v > 0.0 else float("-inf")
        ns.append(int(k))
        bfs.append(bf_v)
        lbfs.append(lbf_v)

    return SequentialBFResult(n=ns, bf10=bfs, log_bf10=lbfs)


def _extract_seq_arrays(
    seq: SequentialBFResult | pl.DataFrame | Mapping[str, Any],
) -> tuple[list[int], list[float], list[float] | None]:
    if isinstance(seq, SequentialBFResult):
        return list(seq.n), list(seq.bf10), list(seq.log_bf10)
    if isinstance(seq, pl.DataFrame):
        n_vals = [int(v) for v in seq["n"].to_list()]
        bf_vals = [float(v) for v in seq["bf10"].to_list()]
        lbf_vals = [float(v) for v in seq["log_bf10"].to_list()] if "log_bf10" in seq.columns else None
        return n_vals, bf_vals, lbf_vals
    n_vals = [int(v) for v in seq["n"]]
    bf_vals = [float(v) for v in seq["bf10"]]
    lbf_vals = [float(v) for v in seq["log_bf10"]] if "log_bf10" in seq and seq["log_bf10"] is not None else None
    return n_vals, bf_vals, lbf_vals


def build_sequential_chart(
    seq: SequentialBFResult | pl.DataFrame | Mapping[str, Any],
    *,
    hypothesis: str = "two-sided",
    bf_type: jg.BFType = "BF10",
    robustness_curves: Mapping[str, SequentialBFResult | pl.DataFrame | Mapping[str, Any]] | None = None,
    show_pizza: bool = True,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Build a JASP Sequential Analysis chart (with optional Wide/Ultrawide robustness overlay)."""
    n_vals, bf_vals, lbf_vals = _extract_seq_arrays(seq)
    rob_payload: dict[str, dict[str, Sequence[float] | Sequence[int] | np.ndarray | None]] | None = None
    if robustness_curves:
        rob_payload = {}
        for label, curve in robustness_curves.items():
            cn, cbf, clbf = _extract_seq_arrays(curve)
            rob_payload[label] = {"n": cn, "bf10": cbf, "log_bf10": clbf}

    return jg.bf_sequential(
        n_vals,
        bf_vals,
        log_bf10=lbf_vals,
        hypothesis=normalize_hypothesis(hypothesis),
        bf_type=bf_type,
        robustness_curves=rob_payload,
        show_pizza=show_pizza,
        width=width,
        height=height,
    )
