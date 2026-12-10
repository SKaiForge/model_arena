import asyncio
import logging
from time import perf_counter
from typing import Annotated

from openai import OpenAIError
from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.inference import DigitalOceanInferenceClient, InferenceResult

logger = logging.getLogger(__name__)

ModelId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ComparisonRequest(BaseModel):
    prompt: str
    model_ids: list[ModelId] = Field(min_length=2, max_length=6)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty")
        return value

    @field_validator("model_ids")
    @classmethod
    def validate_model_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("model_ids must be unique")
        return value


class ModelComparisonResult(BaseModel):
    model_id: str
    result: InferenceResult | None = None
    error: str | None = None


class ComparisonResult(BaseModel):
    results: list[ModelComparisonResult]
    latency_ms: float


class InferenceOrchestrator:
    def __init__(self, client: DigitalOceanInferenceClient) -> None:
        self._client = client

    async def compare(self, request: ComparisonRequest) -> ComparisonResult:
        start = perf_counter()
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(self._generate(model_id, request.prompt))
                for model_id in request.model_ids
            ]

        return ComparisonResult(
            results=[task.result() for task in tasks],
            latency_ms=(perf_counter() - start) * 1000,
        )

    async def _generate(self, model_id: str, prompt: str) -> ModelComparisonResult:
        try:
            result = await self._client.generate(model_id, prompt)
        except (OpenAIError, ValueError):
            logger.exception("Inference failed for model %s", model_id)
            return ModelComparisonResult(
                model_id=model_id,
                error="Inference failed for this model; check backend logs for details.",
            )
        return ModelComparisonResult(model_id=model_id, result=result)
