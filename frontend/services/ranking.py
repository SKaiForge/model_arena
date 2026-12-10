from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from services.backend_client import ModelResult

QUALITY_METRICS = (
    "relevance",
    "accuracy",
    "conciseness",
)
LOWER_IS_BETTER_METRICS = (
    "latency",
    "total_tokens",
    "cost",
)
RANKING_METRICS = QUALITY_METRICS + LOWER_IS_BETTER_METRICS


@dataclass(frozen=True)
class RankedResult:
    result: ModelResult
    score: float


def _metric_value(result: ModelResult, metric: str) -> float:
    value = result["metrics"][metric]
    if value is None:
        raise ValueError(f"Cannot rank results while {metric!r} is unavailable")
    return float(value)


def _normalize_lower_is_better(values: list[float]) -> list[float]:
    minimum = min(values)
    maximum = max(values)
    if minimum == maximum:
        return [50.0] * len(values)
    return [
        (maximum - value) / (maximum - minimum) * 100
        for value in values
    ]


def rank_results(
    results: list[ModelResult],
    weights: Mapping[str, int | float],
) -> list[RankedResult]:
    if not results:
        return []

    if any(
        metric not in weights
        or isinstance(weights[metric], bool)
        or not isinstance(weights[metric], (int, float))
        or not isfinite(weights[metric])
        or weights[metric] < 0
        for metric in RANKING_METRICS
    ):
        raise ValueError("Metric weights must be finite non-negative numbers")

    total_weight = sum(weights[metric] for metric in RANKING_METRICS)
    if total_weight == 0:
        raise ValueError("At least one metric weight must be greater than zero")

    normalized: dict[str, list[float]] = {}
    for metric in QUALITY_METRICS:
        normalized[metric] = [_metric_value(result, metric) for result in results]
    for metric in LOWER_IS_BETTER_METRICS:
        normalized[metric] = _normalize_lower_is_better(
            [_metric_value(result, metric) for result in results]
        )

    ranked = [
        RankedResult(
            result=result,
            score=sum(
                weights[metric] * normalized[metric][index]
                for metric in RANKING_METRICS
            )
            / total_weight,
        )
        for index, result in enumerate(results)
    ]
    return sorted(ranked, key=lambda item: item.score, reverse=True)
