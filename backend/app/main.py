import logging
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.evaluation import (
    CandidateAnswer,
    EvaluationBreakdown,
    evaluate_responses,
)
from app.inference import DigitalOceanInferenceClient
from app.experiment_store import ExperimentRecord, ExperimentStatus, ExperimentStore
from app.orchestrator import (
    ComparisonRequest,
    InferenceOrchestrator,
    ModelComparisonResult,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Model Arena API")


class CompareModelsMetrics(BaseModel):
    relevance: float | None = Field(default=None, ge=0, le=100)
    accuracy: float | None = Field(default=None, ge=0, le=100)
    faithfulness: float | None = Field(default=None, ge=0, le=100)
    conciseness: float | None = Field(default=None, ge=0, le=100)
    latency: float | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)


class CompareModelsItem(BaseModel):
    model_id: str
    output: str | None
    metrics: CompareModelsMetrics
    error: str | None = None
    evaluation: EvaluationBreakdown | None = None


class ExperimentAccepted(BaseModel):
    id: str
    status: Literal["queued"]


class ExperimentStatusResponse(BaseModel):
    id: str
    status: ExperimentStatus
    prompt: str
    model_ids: list[str]
    results: list[CompareModelsItem] | None = None
    error: str | None = None
    created_at: str


class ExperimentHistoryItem(BaseModel):
    id: str
    status: ExperimentStatus
    prompt: str
    model_ids: list[str]
    error: str | None = None
    created_at: str


def _compare_models_item(
    item: ModelComparisonResult,
    evaluation: EvaluationBreakdown | None,
) -> CompareModelsItem:
    result = item.result
    pointwise = evaluation.pointwise if evaluation else None
    return CompareModelsItem(
        model_id=item.model_id,
        output=result.text if result else None,
        metrics=CompareModelsMetrics(
            relevance=pointwise.relevance if pointwise else None,
            accuracy=pointwise.accuracy if pointwise else None,
            conciseness=pointwise.conciseness if pointwise else None,
            latency=result.latency_ms if result else None,
            total_tokens=result.total_tokens if result else None,
        ),
        error=item.error,
        evaluation=evaluation,
    )


async def _run_experiment(
    experiment_id: str,
    prompt: str,
    model_ids: list[str],
    database_path: str,
) -> None:
    store = ExperimentStore(database_path)
    store.mark_running(experiment_id)
    client: DigitalOceanInferenceClient | None = None
    try:
        client = DigitalOceanInferenceClient()
        comparison = await InferenceOrchestrator(client).compare(
            ComparisonRequest(prompt=prompt, model_ids=model_ids)
        )
        answers = [
            CandidateAnswer(model_id=item.model_id, text=item.result.text)
            for item in comparison.results
            if item.result is not None
        ]
        evaluations = await evaluate_responses(
            client,
            prompt,
            answers,
            model_ids,
        )
        results = [
            _compare_models_item(
                item,
                evaluations.get(item.model_id),
            ).model_dump(mode="json")
            for item in comparison.results
        ]
        store.mark_completed(experiment_id, results)
    except Exception:
        logger.exception("Experiment %s failed", experiment_id)
        store.mark_failed(
            experiment_id, "Experiment failed; check backend logs for details."
        )
    finally:
        if client is not None:
            await client.close()


def _experiment_response(record: ExperimentRecord) -> ExperimentStatusResponse:
    return ExperimentStatusResponse(
        id=record.id,
        status=record.status,
        prompt=record.prompt,
        model_ids=record.model_ids,
        results=record.results,
        error=record.error,
        created_at=record.created_at,
    )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/models")
async def get_models() -> dict[str, list[str]]:
    try:
        client = DigitalOceanInferenceClient()
    except ValueError as error:
        logger.exception("Inference client configuration is invalid")
        raise HTTPException(
            status_code=503, detail="Inference is not configured"
        ) from error

    try:
        return {"models": await client.list_models()}
    except OpenAIError as error:
        logger.exception("Could not retrieve models from inference provider")
        raise HTTPException(
            status_code=502, detail="Could not retrieve models from inference provider"
        ) from error
    finally:
        await client.close()


@app.post("/experiments", response_model=ExperimentAccepted, status_code=202)
async def create_experiment(
    request: ComparisonRequest,
    background_tasks: BackgroundTasks,
) -> ExperimentAccepted:
    store = ExperimentStore()
    experiment_id = str(uuid4())
    store.create(experiment_id, request.prompt, request.model_ids)
    background_tasks.add_task(
        _run_experiment,
        experiment_id,
        request.prompt,
        request.model_ids,
        str(store.database_path),
    )
    return ExperimentAccepted(id=experiment_id, status="queued")


@app.get("/experiments/{experiment_id}", response_model=ExperimentStatusResponse)
async def get_experiment(experiment_id: str) -> ExperimentStatusResponse:
    record = ExperimentStore().get(experiment_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return _experiment_response(record)


@app.get("/experiments", response_model=list[ExperimentHistoryItem])
async def get_experiments() -> list[ExperimentHistoryItem]:
    return [
        ExperimentHistoryItem(
            id=record.id,
            status=record.status,
            prompt=record.prompt,
            model_ids=record.model_ids,
            error=record.error,
            created_at=record.created_at,
        )
        for record in ExperimentStore().list()
    ]
