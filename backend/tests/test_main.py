import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import OpenAIError

from app.evaluation import EvaluationBreakdown, JudgeScores
from app.inference import DigitalOceanInferenceClient, InferenceResult
from app.main import app


def test_health_returns_ok() -> None:
    async def get_health() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            return await client.get("/health")

    response = asyncio.run(get_health())

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_get_models_returns_provider_model_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inference_client = AsyncMock(spec=DigitalOceanInferenceClient)
    inference_client.list_models.return_value = ["model-one", "model-two"]
    monkeypatch.setattr(
        "app.main.DigitalOceanInferenceClient", lambda: inference_client
    )

    async def get_models() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.get("/models")

    response = asyncio.run(get_models())

    assert response.status_code == 200
    assert response.json() == {"models": ["model-one", "model-two"]}
    inference_client.list_models.assert_awaited_once()
    inference_client.close.assert_awaited_once()


def test_get_models_reports_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DIGITALOCEAN_MODEL_ACCESS_KEY", raising=False)

    async def get_models() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.get("/models")

    response = asyncio.run(get_models())

    assert response.status_code == 503
    assert response.json() == {"detail": "Inference is not configured"}


def test_get_models_reports_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inference_client = AsyncMock(spec=DigitalOceanInferenceClient)
    inference_client.list_models.side_effect = OpenAIError("Provider unavailable")
    monkeypatch.setattr(
        "app.main.DigitalOceanInferenceClient", lambda: inference_client
    )

    async def get_models() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.get("/models")

    response = asyncio.run(get_models())

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Could not retrieve models from inference provider"
    }
    inference_client.close.assert_awaited_once()


def test_experiment_runs_inference_and_persists_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(
        "EXPERIMENTS_DB_PATH", str(tmp_path / "experiments.sqlite3")
    )
    inference_client = AsyncMock(spec=DigitalOceanInferenceClient)
    inference_client.generate.side_effect = [
        InferenceResult(
            model="provider-one",
            text="Answer one",
            latency_ms=742,
            prompt_tokens=12,
            completion_tokens=33,
            total_tokens=45,
            finish_reason="stop",
        ),
        InferenceResult(
            model="provider-two",
            text="Answer two",
            latency_ms=986,
            prompt_tokens=14,
            completion_tokens=50,
            total_tokens=64,
            finish_reason="stop",
        ),
    ]
    evaluations = {
        "one": EvaluationBreakdown(
            judge_model_id="judge-model",
            pointwise=JudgeScores(relevance=91, accuracy=82, conciseness=88),
            listwise=JudgeScores(relevance=85, accuracy=80, conciseness=86),
        ),
        "two": EvaluationBreakdown(
            judge_model_id="judge-model",
            pointwise=JudgeScores(relevance=71, accuracy=72, conciseness=73),
            listwise=JudgeScores(relevance=75, accuracy=76, conciseness=77),
        ),
    }
    evaluate_mock = AsyncMock(return_value=evaluations)
    monkeypatch.setattr("app.main.evaluate_responses", evaluate_mock)
    monkeypatch.setattr(
        "app.main.DigitalOceanInferenceClient", lambda: inference_client
    )

    async def create_and_get_experiment() -> tuple[httpx.Response, httpx.Response]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            accepted = await client.post(
                "/experiments",
                json={"prompt": "Hello", "model_ids": ["one", "two"]},
            )
            experiment_id = accepted.json()["id"]
            status = await client.get(f"/experiments/{experiment_id}")
            return accepted, status

    accepted, response = asyncio.run(create_and_get_experiment())

    assert accepted.status_code == 202
    assert accepted.json()["status"] == "queued"
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert [item["model_id"] for item in body["results"]] == ["one", "two"]
    assert [item["output"] for item in body["results"]] == ["Answer one", "Answer two"]
    assert body["results"][0]["metrics"] == {
        "relevance": 91.0,
        "accuracy": 82.0,
        "faithfulness": None,
        "conciseness": 88.0,
        "latency": 742.0,
        "total_tokens": 45,
        "cost": None,
    }
    assert body["results"][0]["evaluation"] == {
        "judge_model_id": "judge-model",
        "pointwise": {"relevance": 91.0, "accuracy": 82.0, "conciseness": 88.0},
        "listwise": {"relevance": 85.0, "accuracy": 80.0, "conciseness": 86.0},
        "pointwise_error": None,
        "listwise_error": None,
    }
    assert body["results"][0]["error"] is None
    assert body["results"][1]["metrics"]["total_tokens"] == 64
    evaluate_mock.assert_awaited_once()
    assert inference_client.generate.await_count == 2
    assert {
        call.args[0] for call in inference_client.generate.await_args_list
    } == {"one", "two"}
    inference_client.close.assert_awaited_once()


def test_experiment_preserves_per_model_inference_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(
        "EXPERIMENTS_DB_PATH", str(tmp_path / "experiments.sqlite3")
    )
    inference_client = AsyncMock(spec=DigitalOceanInferenceClient)

    async def generate(model_id: str, prompt: str) -> InferenceResult:
        if model_id == "failed":
            raise OpenAIError("Provider unavailable")
        return InferenceResult(
            model=model_id,
            text="Successful response",
            latency_ms=321,
            prompt_tokens=10,
            completion_tokens=15,
            total_tokens=25,
            finish_reason="stop",
        )

    inference_client.generate.side_effect = generate
    monkeypatch.setattr(
        "app.main.evaluate_responses",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        "app.main.DigitalOceanInferenceClient", lambda: inference_client
    )

    async def create_and_get_experiment() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            accepted = await client.post(
                "/experiments",
                json={"prompt": "Hello", "model_ids": ["failed", "good"]},
            )
            return await client.get(
                f"/experiments/{accepted.json()['id']}"
            )

    response = asyncio.run(create_and_get_experiment())
    body = response.json()

    assert response.status_code == 200
    assert body["status"] == "completed"
    assert body["results"][0]["output"] is None
    assert body["results"][0]["error"]
    assert body["results"][1]["output"] == "Successful response"
    assert body["results"][1]["error"] is None


def test_experiment_fails_persistently_when_inference_is_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("DIGITALOCEAN_MODEL_ACCESS_KEY", raising=False)
    monkeypatch.setenv(
        "EXPERIMENTS_DB_PATH", str(tmp_path / "experiments.sqlite3")
    )

    async def create_and_get_experiment() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            accepted = await client.post(
                "/experiments",
                json={"prompt": "Hello", "model_ids": ["one", "two"]},
            )
            return await client.get(
                f"/experiments/{accepted.json()['id']}"
            )

    response = asyncio.run(create_and_get_experiment())

    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["error"] == (
        "Experiment failed; check backend logs for details."
    )


def test_experiment_rejects_more_than_six_models() -> None:
    async def post_experiment() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/experiments",
                json={
                    "prompt": "Hello",
                    "model_ids": [f"model-{index}" for index in range(7)],
                },
            )

    assert asyncio.run(post_experiment()).status_code == 422


def test_legacy_model_endpoints_are_removed() -> None:
    async def get_legacy_models() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.get("/get_models")

    async def post_legacy_compare() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/compare", json={"prompt": "Hello", "model_ids": ["one", "two"]}
            )

    async def post_compare_models() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/compare_models",
                json={"prompt": "Hello", "model_ids": ["one", "two"]},
            )

    assert asyncio.run(get_legacy_models()).status_code == 404
    assert asyncio.run(post_legacy_compare()).status_code == 404
    assert asyncio.run(post_compare_models()).status_code == 404
