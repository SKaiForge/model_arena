import asyncio
from unittest.mock import AsyncMock

import pytest
from openai import OpenAIError

from app.evaluation import (
    JUDGE_MODEL_CANDIDATES,
    CandidateAnswer,
    ListwiseEvaluator,
    PointwiseEvaluator,
    choose_judge_model,
    evaluate_responses,
)
from app.inference import DigitalOceanInferenceClient, InferenceResult


def make_result(text: str) -> InferenceResult:
    return InferenceResult(
        model="judge",
        text=text,
        latency_ms=10,
        prompt_tokens=4,
        completion_tokens=8,
        total_tokens=12,
        finish_reason="stop",
    )


def test_choose_judge_model_excludes_models_in_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared_model_ids = ["deepseek-v4-flash-0731", "mistral-3-14B"]
    chosen_from: list[str] = []

    def choose(candidates: list[str]) -> str:
        chosen_from.extend(candidates)
        return candidates[0]

    monkeypatch.setattr("app.evaluation.random.choice", choose)

    judge_model_id = choose_judge_model(compared_model_ids)

    assert judge_model_id == "deepseek-v4-pro-0813"
    assert not set(chosen_from).intersection(compared_model_ids)


def test_choose_judge_model_requires_an_uncompared_candidate() -> None:
    with pytest.raises(ValueError, match="No judge model"):
        choose_judge_model(list(JUDGE_MODEL_CANDIDATES))


def test_pointwise_evaluator_parses_json_scores() -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)
        client.generate.return_value = make_result(
            '```json\n{"relevance": 91, "accuracy": 82, "conciseness": 88}\n```'
        )

        scores = await PointwiseEvaluator(client, "judge-model").evaluate(
            "Explain gravity",
            "Gravity attracts objects with mass.",
        )

        assert scores.model_dump() == {
            "relevance": 91,
            "accuracy": 82,
            "conciseness": 88,
        }
        client.generate.assert_awaited_once()
        model_id, judge_prompt = client.generate.await_args.args
        assert model_id == "judge-model"
        assert '"prompt": "Explain gravity"' in judge_prompt
        assert '"answer": "Gravity attracts objects with mass."' in judge_prompt

    asyncio.run(run())


def test_listwise_evaluator_maps_scores_to_model_ids() -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)
        client.generate.return_value = make_result(
            '{"scores":['
            '{"answer_id":"answer_2","relevance":70,"accuracy":75,'
            '"conciseness":80},'
            '{"answer_id":"answer_1","relevance":90,"accuracy":95,'
            '"conciseness":85}]}'
        )

        scores = await ListwiseEvaluator(client, "judge-model").evaluate(
            "Explain gravity",
            [
                CandidateAnswer(model_id="model-one", text="First answer"),
                CandidateAnswer(model_id="model-two", text="Second answer"),
            ],
        )

        assert scores["model-one"].relevance == 90
        assert scores["model-two"].accuracy == 75
        client.generate.assert_awaited_once()

    asyncio.run(run())


def test_evaluate_responses_runs_both_evaluators_with_one_random_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)

        async def generate(model_id: str, prompt: str) -> InferenceResult:
            assert model_id == "deepseek-v4-pro-0813"
            if '"answers":' in prompt:
                text = (
                    '{"scores":['
                    '{"answer_id":"answer_1","relevance":70,"accuracy":75,'
                    '"conciseness":80},'
                    '{"answer_id":"answer_2","relevance":85,"accuracy":90,'
                    '"conciseness":88}]}'
                )
            else:
                text = '{"relevance":91,"accuracy":92,"conciseness":93}'
            return make_result(text)

        client.generate.side_effect = generate
        answers = [
            CandidateAnswer(
                model_id="deepseek-v4-flash-0731",
                text="Answer from first model",
            ),
            CandidateAnswer(
                model_id="mistral-3-14B",
                text="Answer from second model",
            ),
        ]
        monkeypatch.setattr(
            "app.evaluation.random.choice",
            lambda candidates: candidates[0],
        )

        evaluations = await evaluate_responses(
            client,
            "Test prompt",
            answers,
            [answer.model_id for answer in answers],
        )

        assert client.generate.await_count == 3
        assert evaluations["deepseek-v4-flash-0731"].judge_model_id == (
            "deepseek-v4-pro-0813"
        )
        assert evaluations["deepseek-v4-flash-0731"].pointwise is not None
        assert evaluations["deepseek-v4-flash-0731"].pointwise.relevance == 91
        assert evaluations["deepseek-v4-flash-0731"].listwise is not None
        assert evaluations["deepseek-v4-flash-0731"].listwise.relevance == 70
        assert evaluations["mistral-3-14B"].listwise is not None
        assert evaluations["mistral-3-14B"].listwise.relevance == 85

    asyncio.run(run())


def test_listwise_is_skipped_when_only_one_answer_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)
        client.generate.return_value = make_result(
            '{"relevance":91,"accuracy":82,"conciseness":88}'
        )
        monkeypatch.setattr(
            "app.evaluation.random.choice",
            lambda candidates: candidates[0],
        )

        evaluations = await evaluate_responses(
            client,
            "Test prompt",
            [CandidateAnswer(model_id="model-one", text="Answer")],
            [],
        )

        assert evaluations["model-one"].pointwise is not None
        assert evaluations["model-one"].listwise is None
        assert evaluations["model-one"].listwise_error
        assert client.generate.await_count == 1

    asyncio.run(run())


def test_evaluation_provider_errors_are_returned_without_losing_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        client = AsyncMock(spec=DigitalOceanInferenceClient)
        client.generate.side_effect = OpenAIError("Judge model unavailable")
        monkeypatch.setattr(
            "app.evaluation.random.choice",
            lambda candidates: candidates[0],
        )

        evaluations = await evaluate_responses(
            client,
            "Test prompt",
            [
                CandidateAnswer(model_id="model-one", text="First answer"),
                CandidateAnswer(model_id="model-two", text="Second answer"),
            ],
            [],
        )

        assert client.generate.await_count == 3
        assert evaluations["model-one"].pointwise is None
        assert evaluations["model-one"].pointwise_error
        assert evaluations["model-one"].listwise is None
        assert evaluations["model-one"].listwise_error
        assert evaluations["model-two"].pointwise is None
        assert evaluations["model-two"].pointwise_error

    asyncio.run(run())
