import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.inference import DigitalOceanInferenceClient


def test_list_models_returns_all_paginated_model_ids() -> None:
    async def run() -> None:
        async def model_pages():
            yield SimpleNamespace(id="model-one")
            yield SimpleNamespace(id="model-two")

        model_api = SimpleNamespace(list=AsyncMock(return_value=model_pages()))
        client = DigitalOceanInferenceClient.__new__(DigitalOceanInferenceClient)
        client._client = SimpleNamespace(models=model_api)

        assert await client.list_models() == ["model-one", "model-two"]
        model_api.list.assert_awaited_once()

    asyncio.run(run())
