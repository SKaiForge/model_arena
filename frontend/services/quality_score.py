from collections.abc import Mapping
from math import isfinite

from services.backend_client import ModelMetrics

QUALITY_METRICS = (
    "relevance",
    "accuracy",
    "conciseness",
)

DEFAULT_QUALITY_WEIGHTS = {
    "relevance": 35,
    "accuracy": 40,
    "conciseness": 25,
}


def answer_quality_score(
    metrics: ModelMetrics,
    weights: Mapping[str, int | float],
) -> float | None:
    if any(
        metric not in weights
        or isinstance(weights[metric], bool)
        or not isinstance(weights[metric], (int, float))
        or not isfinite(weights[metric])
        or weights[metric] < 0
        for metric in QUALITY_METRICS
    ):
        raise ValueError("Quality weights must be finite non-negative numbers")

    total_weight = sum(weights[metric] for metric in QUALITY_METRICS)
    if total_weight == 0:
        raise ValueError("At least one quality weight must be greater than zero")

    weighted_total = 0.0
    for metric in QUALITY_METRICS:
        value = metrics[metric]
        if value is None:
            return None
        weighted_total += weights[metric] * value
    return weighted_total / total_weight
