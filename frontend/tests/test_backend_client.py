import httpx
import pytest

import services.backend_client as backend_client
from services.backend_client import (
    create_experiment,
    get_models,
    wait_for_experiment,
)


def test_get_models_parses_model_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, timeout: float) -> httpx.Response:
        assert url == "http://backend.test/models"
        assert timeout == 15.0
        return httpx.Response(
            200,
            json={"models": ["model-one", "model-two"]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    assert get_models("http://backend.test/") == ["model-one", "model-two"]


def test_experiment_client_creates_and_polls_until_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result: dict[str, object] = {
        "model_id": "model-one",
        "output": "Live inference answer",
        "metrics": {
            "relevance": None,
            "accuracy": None,
            "faithfulness": None,
            "conciseness": None,
            "latency": 742,
            "total_tokens": 145,
            "cost": None,
        },
        "error": None,
        "evaluation": {
            "judge_model_id": "judge-model",
            "pointwise": {
                "relevance": 90,
                "accuracy": 85,
                "conciseness": 80,
            },
            "listwise": {
                "relevance": 88,
                "accuracy": 82,
                "conciseness": 78,
            },
            "pointwise_error": None,
            "listwise_error": None,
        },
    }
    experiment_id = "experiment-123"
    snapshots = iter(
        [
            {
                "id": experiment_id,
                "status": "queued",
                "results": None,
                "error": None,
                "created_at": "2026-12-09T11:00:00+00:00",
            },
            {
                "id": experiment_id,
                "status": "completed",
                "results": [result, {**result, "model_id": "model-two"}],
                "error": None,
                "created_at": "2026-12-09T11:00:00+00:00",
            },
        ]
    )

    def fake_post(
        url: str, *, json: dict[str, object], timeout: float
    ) -> httpx.Response:
        assert url == "http://backend.test/experiments"
        assert json == {
            "prompt": "Explain gravity",
            "model_ids": ["model-one", "model-two"],
        }
        assert timeout == 15.0
        return httpx.Response(202, json={"id": experiment_id, "status": "queued"},
            request=httpx.Request("POST", url))

    def fake_get(url: str, timeout: float) -> httpx.Response:
        assert url == f"http://backend.test/experiments/{experiment_id}"
        assert timeout == 10.0
        return httpx.Response(
            200,
            json=next(snapshots),
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(backend_client, "sleep", lambda _: None)

    created_id = create_experiment(
        "http://backend.test", "Explain gravity", ["model-one", "model-two"]
    )
    results = wait_for_experiment("http://backend.test", created_id)

    assert created_id == experiment_id
    assert [item["model_id"] for item in results] == [
        "model-one",
        "model-two",
    ]
    assert "faithfulness" not in results[0]["metrics"]
    assert results[0]["metrics"]["latency"] == 742.0
    assert results[0]["evaluation"]["judge_model_id"] == "judge-model"
    assert results[0]["evaluation"]["pointwise"]["accuracy"] == 85.0
    assert results[0]["evaluation"]["listwise"]["relevance"] == 88.0
