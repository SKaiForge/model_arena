import asyncio
from unittest.mock import AsyncMock

import pytest
from openai import OpenAIError
from pydantic import ValidationError

from app.inference import DigitalOceanInferenceClient, InferenceResult
from app.orchestrator import ComparisonRequest, InferenceOrchestrator


def make_result(model: str) -> InferenceResult:
    return InferenceResult(
        model=model,
        text=f"Answer from {model}",
        latency_ms=12.5,
        prompt_tokens=4,
        completion_tokens=8,
        total_tokens=12,
        finish_reason="stop",
    )


def test_comparison_runs_concurrently_and_preserves_input_order() -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)
        both_started = asyncio.Event()
        started: list[str] = []
        completed: list[str] = []
        second_finished = asyncio.Event()

        async def generate(model: str, prompt: str) -> InferenceResult:
            assert prompt == "  Explain gravity  "
            started.append(model)
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=1)
            if model == "first":
                await asyncio.wait_for(second_finished.wait(), timeout=1)
            completed.append(model)
            second_finished.set()
            return make_result(model)

        client.generate.side_effect = generate
        comparison = await InferenceOrchestrator(client).compare(
            ComparisonRequest(
                prompt="  Explain gravity  ", model_ids=["first", "second"]
            )
        )

        assert completed == ["second", "first"]
        assert [item.model_id for item in comparison.results] == ["first", "second"]
        assert [item.result for item in comparison.results] == [
            make_result("first"),
            make_result("second"),
        ]
        assert all(item.error is None for item in comparison.results)
        assert comparison.latency_ms > 0

    asyncio.run(run())


@pytest.mark.parametrize("all_fail", [False, True])
def test_comparison_reports_provider_errors_without_losing_results(
    all_fail: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)

        async def generate(model: str, prompt: str) -> InferenceResult:
            if model == "bad" or all_fail:
                raise OpenAIError("Provider unavailable")
            return make_result(model)

        client.generate.side_effect = generate
        comparison = await InferenceOrchestrator(client).compare(
            ComparisonRequest(prompt="Hello", model_ids=["bad", "good"])
        )
        assert comparison.results[0].result is None
        assert comparison.results[0].error
        if all_fail:
            assert comparison.results[1].error
            assert comparison.results[1].result is None
        else:
            assert comparison.results[1].result == make_result("good")
            assert comparison.results[1].error is None

    asyncio.run(run())
    assert "Inference failed for model bad" in caplog.text


@pytest.mark.parametrize(
    ("prompt", "model_ids"),
    [
        (" \n ", ["first", "second"]),
        ("Hello", []),
        ("Hello", ["first"]),
        ("Hello", ["first", "  "]),
        ("Hello", ["first", " first "]),
        ("Hello", [f"model-{index}" for index in range(7)]),
    ],
)
def test_comparison_rejects_invalid_inputs(
    prompt: str, model_ids: list[str]
) -> None:
    with pytest.raises(ValidationError):
        ComparisonRequest(prompt=prompt, model_ids=model_ids)
