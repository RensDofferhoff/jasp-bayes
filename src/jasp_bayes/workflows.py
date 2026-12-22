"""Reusable JASP Bayesian workflow helpers (model-prior option weights, Westfall post-hocs, footnotes)."""

from __future__ import annotations

import math
from typing import Any, Callable, Hashable, Mapping, Sequence

import jasp
import jasp_graphs as jg

from .core import safe_exp

__all__ = [
    "WESTFALL_POST_HOC_FOOTNOTE",
    "compute_model_prior_weights",
    "emit_westfall_post_hoc_table",
    "omitted_mass_footnote",
    "westfall_prior_odds",
]

WESTFALL_POST_HOC_FOOTNOTE = (
    "The posterior odds have been corrected for multiple testing by fixing "
    "to 0.5 the prior probability that the null hypothesis holds across all "
    "comparisons (Westfall, Johnson, & Utts, 1997). Individual comparisons "
    "are based on the default t-test with a Cauchy (0, r = 1/√2) prior. "
    "The 'U' in the Bayes factor denotes that it is uncorrected."
)


def compute_model_prior_weights(
    model_term_sets: Sequence[set[Hashable] | frozenset[Hashable]],
    tested_terms: Sequence[tuple[Hashable, frozenset[Any]]],
    *,
    model_prior: str = "uniform",
    alpha: float = 1.0,
    beta: float = 1.0,
    wilson_lambda: float = 1.0,
    castillo_u: float = 1.0,
    bernoulli_p: float = 0.5,
    custom_incl_probs: Mapping[Hashable, float] | None = None,
    enforce_marginality: bool = True,
    normalize: bool = True,
) -> list[float]:
    """Compute JASP model prior weights across `uniform`, `betaBinomial`, `Wilson`, `Castillo`,
    `Bernoulli`, and `custom` (respecting strong marginality when requested).

    Parameters
    ----------
    model_term_sets:
        For each candidate model, the set of non-nuisance term keys present in that model.
    tested_terms:
        Sequence of `(term_key, frozenset_of_components)` for all tested (non-nuisance) terms.
    """
    n_models = len(model_term_sets)
    p = len(tested_terms)
    if n_models == 0:
        return []
    if p == 0 or n_models == 1:
        return [1.0 / n_models] * n_models if normalize else [1.0] * n_models

    incl_map = {
        k: min(max(float(v), 1e-6), 1.0 - 1e-6)
        for k, v in (custom_incl_probs or {}).items()
    }
    descendants_map: dict[Hashable, list[Hashable]] = {
        tk: [
            other_k
            for other_k, other_comps in tested_terms
            if len(other_comps) < len(comps) and other_comps < comps
        ]
        for tk, comps in tested_terms
    }

    raw: list[float] = []
    for present in model_term_sets:
        k = len(present)
        if model_prior == "uniform":
            raw.append(1.0)
        elif model_prior in ("betaBinomial", "Wilson", "Castillo"):
            a = float(alpha) if model_prior == "betaBinomial" else 1.0
            if model_prior == "betaBinomial":
                b = float(beta)
            elif model_prior == "Wilson":
                b = max(float(wilson_lambda) * float(p), 1e-6)
            else:
                b = max(float(p) ** float(castillo_u), 1e-6)
            log_w = (
                math.lgamma(k + a)
                + math.lgamma(p - k + b)
                - math.lgamma(a)
                - math.lgamma(b)
                - math.lgamma(p + a + b)
                + math.lgamma(a + b)
            )
            raw.append(safe_exp(log_w))
        elif model_prior == "Bernoulli":
            bp = float(bernoulli_p)
            raw.append((bp**k) * ((1.0 - bp) ** (p - k)))
        elif model_prior == "custom" and incl_map:
            prob = 1.0
            for tk, _ in tested_terms:
                if enforce_marginality and any(
                    d not in present for d in descendants_map.get(tk, ())
                ):
                    continue
                pi = incl_map.get(tk, 0.5)
                prob *= pi if tk in present else (1.0 - pi)
            raw.append(prob)
        else:
            raw.append(1.0)

    if normalize:
        total = sum(raw)
        return [w / total for w in raw] if total > 0.0 else [1.0 / n_models] * n_models
    return raw


def westfall_prior_odds(n_levels: int) -> float:
    """Westfall, Johnson & Utts (1997) multiplicity-adjusted pairwise prior odds for `n_levels` groups."""
    if n_levels <= 2:
        return 1.0
    p_null = 0.5 ** (2.0 / float(n_levels))
    return (1.0 - p_null) / p_null


def _field(row: Any, key: str) -> Any:
    return row[key] if isinstance(row, Mapping) else getattr(row, key)


def emit_westfall_post_hoc_table(
    report: jasp.Report,
    table_id: str,
    title: str,
    raw_rows: Sequence[Any],
    *,
    bf_type: jg.BFType = "BF10",
    null_control: bool = True,
    footnote_id: str = "fn_post_hoc",
    sanitize_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Emit a standard JASP Bayesian Post Hoc Comparisons table with Westfall multiplicity odds."""
    suffix_u = ", U" if null_control else ""
    if bf_type == "LogBF10":
        bf_label = f"log(BF₁₀{suffix_u})"
    elif bf_type == "BF01":
        bf_label = f"BF₀₁{suffix_u}"
    else:
        bf_label = f"BF₁₀{suffix_u}"

    rows: list[dict[str, Any]] = []
    for r in raw_rows:
        raw_lbf = float(_field(r, "log_bf10_uncorrected"))
        raw_bf10 = float(_field(r, "bf10_uncorrected"))
        raw_prior = float(_field(r, "prior_odds"))
        rel_err = float(_field(r, "rel_error"))

        log_bf_d = -raw_lbf if bf_type == "BF01" else raw_lbf
        prior_odds_d = (1.0 / raw_prior) if (bf_type == "BF01" and raw_prior > 0.0) else raw_prior
        post_odds_d = (
            safe_exp(math.log(prior_odds_d) + log_bf_d) if prior_odds_d > 0.0 else float("nan")
        )
        row_dict: dict[str, Any] = {
            "level_1": _field(r, "level_1"),
            "level_2": _field(r, "level_2"),
            "prior_odds": prior_odds_d,
            "post_odds": post_odds_d,
            "bf_u": jg.bf_display_value(raw_bf10, bf_type, log_bf10=raw_lbf, allow_nan=True),
            "error_pct": rel_err * 100.0,
        }
        rows.append(sanitize_fn(row_dict) if sanitize_fn is not None else row_dict)

    footnotes = (
        [jasp.Footnote(id=footnote_id, text=WESTFALL_POST_HOC_FOOTNOTE)] if null_control else []
    )
    report.table(
        table_id,
        title,
        columns=[
            jasp.TableColumn(key="level_1", label="", type="string", combineAbove=True),
            jasp.TableColumn(key="level_2", label="", type="string"),
            jasp.TableColumn(key="prior_odds", label="Prior Odds", type="number"),
            jasp.TableColumn(key="post_odds", label="Posterior Odds", type="number"),
            jasp.TableColumn(key="bf_u", label=bf_label, type="number"),
            jasp.TableColumn(key="error_pct", label="error %", type="number"),
        ],
        rows=rows,
        footnotes=footnotes,
    )


def omitted_mass_footnote(
    omitted_mass: float,
    *,
    n_retained: int | None = None,
    n_total: int | None = None,
    threshold: float = 1e-4,
    footnote_id: str = "fn_bma_omitted",
) -> jasp.Footnote | None:
    """Return a JASP disclosure footnote whenever BMA omits non-negligible posterior mass."""
    if not math.isfinite(omitted_mass) or omitted_mass <= threshold:
        return None
    pct = omitted_mass * 100.0
    if n_retained is not None and n_total is not None:
        txt = (
            f"Model-averaged posterior summaries are based on {n_retained} of {n_total} models "
            f"(omitted posterior mass: {pct:.2f}%)."
        )
    else:
        txt = f"Model-averaged posterior summaries omitted {pct:.2f}% of posterior model mass."
    return jasp.Footnote(id=footnote_id, text=txt)
