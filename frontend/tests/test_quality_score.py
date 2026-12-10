import pytest

from services.backend_client import ModelMetrics
from services.quality_score import answer_quality_score


def make_metrics() -> ModelMetrics:
    return {
        "relevance": 90,
        "accuracy": 85,
        "conciseness": 80,
        "latency": 100,
        "total_tokens": 10,
        "cost": None,
    }


def test_answer_quality_score_normalizes_relative_weights() -> None:
    assert answer_quality_score(
        make_metrics(),
        {"relevance": 7, "accuracy": 8, "conciseness": 5},
    ) == pytest.approx(85.5)


def test_answer_quality_score_is_pending_when_a_quality_metric_is_missing() -> None:
    metrics = make_metrics()
    metrics["conciseness"] = None

    assert answer_quality_score(
        metrics,
        {"relevance": 35, "accuracy": 40, "conciseness": 25},
    ) is None


def test_answer_quality_score_requires_a_nonzero_weight() -> None:
    with pytest.raises(ValueError, match="At least one quality weight"):
        answer_quality_score(
            make_metrics(),
            {"relevance": 0, "accuracy": 0, "conciseness": 0},
        )
