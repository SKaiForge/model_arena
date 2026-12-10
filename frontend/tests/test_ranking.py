import pytest

from services.backend_client import ModelMetrics, ModelResult
from services.ranking import RANKING_METRICS, rank_results


def make_result(
    model_id: str,
    quality: float,
    latency: float,
    total_tokens: int,
    cost: float,
) -> ModelResult:
    metrics: ModelMetrics = {
        "relevance": quality,
        "accuracy": quality,
        "conciseness": quality,
        "latency": latency,
        "total_tokens": total_tokens,
        "cost": cost,
    }
    return {
        "model_id": model_id,
        "output": "answer",
        "metrics": metrics,
        "error": None,
    }


def test_rank_results_applies_weights_and_lower_is_better_metrics() -> None:
    results = [
        make_result("quality-first", 100, 100, 100, 100),
        make_result("efficient-first", 0, 0, 0, 0),
    ]
    quality_weights = {metric: 1 for metric in RANKING_METRICS}
    for metric in ("latency", "total_tokens", "cost"):
        quality_weights[metric] = 0

    assert [
        ranked.result["model_id"]
        for ranked in rank_results(results, quality_weights)
    ] == ["quality-first", "efficient-first"]

    efficiency_weights = {metric: 1 for metric in RANKING_METRICS}
    for metric in ("relevance", "accuracy", "conciseness"):
        efficiency_weights[metric] = 0

    assert [
        ranked.result["model_id"]
        for ranked in rank_results(results, efficiency_weights)
    ] == ["efficient-first", "quality-first"]


def test_rank_results_uses_neutral_score_when_metric_values_tie() -> None:
    results = [
        make_result("first", 80, 20, 12, 0.01),
        make_result("second", 80, 20, 12, 0.01),
    ]
    weights = {metric: 0 for metric in RANKING_METRICS}
    weights["latency"] = 1

    ranked = rank_results(results, weights)

    assert [item.score for item in ranked] == [50.0, 50.0]
    assert [item.result["model_id"] for item in ranked] == ["first", "second"]


def test_rank_results_requires_a_nonzero_weight() -> None:
    result = make_result("model", 80, 20, 12, 0.01)

    with pytest.raises(ValueError, match="At least one metric weight"):
        rank_results([result], {metric: 0 for metric in RANKING_METRICS})


def test_rank_results_rejects_pending_metrics() -> None:
    result = make_result("model", 80, 20, 12, 0.01)
    result["metrics"]["accuracy"] = None

    with pytest.raises(ValueError, match="accuracy.*unavailable"):
        rank_results([result], {metric: 1 for metric in RANKING_METRICS})
