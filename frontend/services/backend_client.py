from collections.abc import Mapping
from time import monotonic, sleep
from typing import Literal, TypedDict

import httpx


class ModelMetrics(TypedDict):
    relevance: float | None
    accuracy: float | None
    conciseness: float | None
    latency: float | None
    total_tokens: int | None
    cost: float | None


class JudgeScores(TypedDict):
    relevance: float
    accuracy: float
    conciseness: float


class EvaluationDetails(TypedDict):
    judge_model_id: str
    pointwise: JudgeScores | None
    listwise: JudgeScores | None
    pointwise_error: str | None
    listwise_error: str | None


class ModelResult(TypedDict):
    model_id: str
    output: str | None
    metrics: ModelMetrics
    error: str | None
    evaluation: EvaluationDetails | None


ExperimentState = Literal["queued", "running", "completed", "failed"]


class ExperimentSnapshot(TypedDict):
    id: str
    status: ExperimentState
    prompt: str
    model_ids: list[str]
    results: list[ModelResult] | None
    error: str | None
    created_at: str


class ExperimentHistoryItem(TypedDict):
    id: str
    status: ExperimentState
    prompt: str
    model_ids: list[str]
    error: str | None
    created_at: str


def get_backend_health(base_url: str) -> dict[str, str]:
    response = httpx.get(f"{base_url.rstrip('/')}/health", timeout=5.0)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("status"), str):
        raise ValueError("Backend health response has an invalid format")
    return {"status": payload["status"]}


def get_models(base_url: str) -> list[str]:
    # The backend may spend up to 120 seconds asking the provider for its model
    # catalog. Keep the frontend request open long enough for that request.
    response = httpx.get(f"{base_url.rstrip('/')}/models", timeout=130.0)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Model list response has an invalid format")

    models = payload.get("models")
    if not isinstance(models, list) or not all(
        isinstance(model, str) and model.strip() for model in models
    ):
        raise ValueError("Model list response has an invalid format")
    return models


def _read_optional_number(metrics: Mapping[str, object], name: str) -> float | None:
    if name not in metrics:
        raise ValueError(f"Comparison response is missing metric {name!r}")
    value = metrics.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Comparison response metric {name!r} must be a number")
    return float(value)


def _read_optional_count(metrics: Mapping[str, object], name: str) -> int | None:
    if name not in metrics:
        raise ValueError(f"Comparison response is missing metric {name!r}")
    value = metrics.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Comparison response metric {name!r} must be an integer")
    return value


def _parse_result(item: object) -> ModelResult:
    if not isinstance(item, dict):
        raise ValueError("Comparison response item has an invalid format")

    model_id = item.get("model_id")
    output = item.get("output")
    error = item.get("error")
    raw_metrics = item.get("metrics")
    if not isinstance(model_id, str) or (
        output is not None and not isinstance(output, str)
    ):
        raise ValueError("Comparison response item has an invalid format")
    if error is not None and not isinstance(error, str):
        raise ValueError("Comparison response item error has an invalid format")
    if not isinstance(raw_metrics, dict):
        raise ValueError(f"Comparison metrics for {model_id!r} have an invalid format")

    metrics: ModelMetrics = {
        "relevance": _read_optional_number(raw_metrics, "relevance"),
        "accuracy": _read_optional_number(raw_metrics, "accuracy"),
        "conciseness": _read_optional_number(raw_metrics, "conciseness"),
        "latency": _read_optional_number(raw_metrics, "latency"),
        "total_tokens": _read_optional_count(raw_metrics, "total_tokens"),
        "cost": _read_optional_number(raw_metrics, "cost"),
    }
    evaluation = _parse_evaluation(item.get("evaluation"))
    return {
        "model_id": model_id,
        "output": output,
        "metrics": metrics,
        "error": error,
        "evaluation": evaluation,
    }


def _parse_judge_scores(value: object, evaluator: str) -> JudgeScores | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{evaluator} scores have an invalid format")

    scores: dict[str, float] = {}
    for metric in ("relevance", "accuracy", "conciseness"):
        score = _read_optional_number(value, metric)
        if score is None or not 0 <= score <= 100:
            raise ValueError(f"{evaluator} score {metric!r} must be between 0 and 100")
        scores[metric] = score
    return {
        "relevance": scores["relevance"],
        "accuracy": scores["accuracy"],
        "conciseness": scores["conciseness"],
    }


def _parse_evaluation(value: object) -> EvaluationDetails | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Evaluation details have an invalid format")

    judge_model_id = value.get("judge_model_id")
    pointwise_error = value.get("pointwise_error")
    listwise_error = value.get("listwise_error")
    if not isinstance(judge_model_id, str):
        raise ValueError("Evaluation judge model ID has an invalid format")
    if pointwise_error is not None and not isinstance(pointwise_error, str):
        raise ValueError("Pointwise evaluation error has an invalid format")
    if listwise_error is not None and not isinstance(listwise_error, str):
        raise ValueError("Listwise evaluation error has an invalid format")

    return {
        "judge_model_id": judge_model_id,
        "pointwise": _parse_judge_scores(value.get("pointwise"), "Pointwise"),
        "listwise": _parse_judge_scores(value.get("listwise"), "Listwise"),
        "pointwise_error": pointwise_error,
        "listwise_error": listwise_error,
    }


def create_experiment(base_url: str, prompt: str, model_ids: list[str]) -> str:
    response = httpx.post(
        f"{base_url.rstrip('/')}/experiments",
        json={"prompt": prompt, "model_ids": model_ids},
        timeout=15.0,
    )
    response.raise_for_status()
    payload = response.json()
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("id"), str)
        or payload.get("status") != "queued"
    ):
        raise ValueError("Experiment creation response has an invalid format")
    return payload["id"]


def _parse_experiment(payload: object) -> ExperimentSnapshot:
    if not isinstance(payload, dict):
        raise ValueError("Experiment response has an invalid format")

    experiment_id_value = payload.get("id")
    status = payload.get("status")
    results_payload = payload.get("results")
    error = payload.get("error")
    created_at = payload.get("created_at")
    prompt = payload.get("prompt", "")
    model_ids = payload.get("model_ids", [])
    if not isinstance(experiment_id_value, str):
        raise ValueError("Experiment response has an invalid ID")
    if status not in ("queued", "running", "completed", "failed"):
        raise ValueError("Experiment response has an invalid status")
    if results_payload is None:
        results = None
    elif isinstance(results_payload, list):
        results = [_parse_result(item) for item in results_payload]
    else:
        raise ValueError("Experiment results have an invalid format")
    if error is not None and not isinstance(error, str):
        raise ValueError("Experiment error has an invalid format")
    if not isinstance(created_at, str):
        raise ValueError("Experiment creation time has an invalid format")
    if not isinstance(prompt, str):
        raise ValueError("Experiment prompt has an invalid format")
    if not isinstance(model_ids, list) or not all(
        isinstance(model_id, str) for model_id in model_ids
    ):
        raise ValueError("Experiment model IDs have an invalid format")

    return {
        "id": experiment_id_value,
        "status": status,
        "prompt": prompt,
        "model_ids": model_ids,
        "results": results,
        "error": error,
        "created_at": created_at,
    }


def get_experiment(base_url: str, experiment_id: str) -> ExperimentSnapshot:
    response = httpx.get(
        f"{base_url.rstrip('/')}/experiments/{experiment_id}", timeout=10.0
    )
    response.raise_for_status()
    return _parse_experiment(response.json())


def get_experiments(base_url: str) -> list[ExperimentHistoryItem]:
    response = httpx.get(f"{base_url.rstrip('/')}/experiments", timeout=10.0)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Experiment history response has an invalid format")
    history: list[ExperimentHistoryItem] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Experiment history item has an invalid format")
        status = item.get("status")
        model_ids = item.get("model_ids")
        error = item.get("error")
        if (
            not isinstance(item.get("id"), str)
            or status not in ("queued", "running", "completed", "failed")
            or not isinstance(item.get("prompt"), str)
            or not isinstance(model_ids, list)
            or not all(isinstance(model_id, str) for model_id in model_ids)
            or (error is not None and not isinstance(error, str))
            or not isinstance(item.get("created_at"), str)
        ):
            raise ValueError("Experiment history item has an invalid format")
        history.append(
            {
                "id": item["id"],
                "status": status,
                "prompt": item["prompt"],
                "model_ids": model_ids,
                "error": error,
                "created_at": item["created_at"],
            }
        )
    return history


def wait_for_experiment(
    base_url: str,
    experiment_id: str,
    timeout_seconds: float = 400.0,
    poll_interval: float = 1.0,
) -> list[ModelResult]:
    deadline = monotonic() + timeout_seconds
    while True:
        experiment = get_experiment(base_url, experiment_id)
        if experiment["status"] == "completed":
            if experiment["results"] is None:
                raise ValueError("Completed experiment has no results")
            return experiment["results"]
        if experiment["status"] == "failed":
            raise RuntimeError(
                experiment["error"] or "Experiment failed without an error message"
            )

        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Experiment {experiment_id} did not complete in time")
        sleep(min(poll_interval, remaining))
