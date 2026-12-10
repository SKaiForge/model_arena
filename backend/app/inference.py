import os
from dataclasses import dataclass
from time import perf_counter

from openai import AsyncOpenAI


@dataclass(frozen=True)
class InferenceResult:
    model: str
    text: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None


class DigitalOceanInferenceClient:
    def __init__(self) -> None:
        api_key = os.getenv("DIGITALOCEAN_MODEL_ACCESS_KEY")
        if not api_key or not api_key.strip():
            raise ValueError("DIGITALOCEAN_MODEL_ACCESS_KEY must be set")

        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://inference.do-ai.run/v1",
            timeout=120.0,
            max_retries=2,
        )

    async def generate(self, model_name: str, prompt: str) -> InferenceResult:
        if not model_name.strip() or not prompt.strip():
            raise ValueError("model_name and prompt must not be empty")

        start = perf_counter()
        response = await self._client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (perf_counter() - start) * 1000

        if not response.choices or response.choices[0].message.content is None:
            raise ValueError("Inference returned no text response")

        choice = response.choices[0]
        usage = response.usage

        return InferenceResult(
            model=response.model,
            text=choice.message.content,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
            finish_reason=choice.finish_reason,
        )

    async def list_models(self) -> list[str]:
        models = await self._client.models.list()
        return [model.id async for model in models]

    async def close(self) -> None:
        await self._client.close()


InferenceClient = DigitalOceanInferenceClient