from pathlib import Path

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


def test_compare_flow_renders_inference_metrics_and_expandable_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_ids = ["model-one", "model-two"]
    metrics = {
        "relevance": 90,
        "accuracy": 85,
        "conciseness": 80,
        "latency": 742,
        "total_tokens": 145,
        "cost": None,
    }

    def fake_get(url: str, timeout: float) -> httpx.Response:
        assert timeout in (5.0, 10.0, 15.0)
        payload = (
            {"status": "ok"}
            if url.endswith("/health")
            else (
                {"models": model_ids}
                if url.endswith("/models")
                else {
                    "id": "experiment-test",
                    "status": "completed",
                    "results": [
                        {
                            "model_id": model_id,
                            "output": f"Live inference answer from {model_id}",
                            "metrics": metrics,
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
                        for model_id in model_ids
                    ],
                    "error": None,
                    "created_at": "2026-12-09T11:00:00+00:00",
                }
            )
        )
        return httpx.Response(
            200,
            json=payload,
            request=httpx.Request("GET", url),
        )

    def fake_post(
        url: str, *, json: dict[str, object], timeout: float
    ) -> httpx.Response:
        assert url.endswith("/experiments")
        assert json == {
            "prompt": "Test prompt",
            "model_ids": model_ids,
        }
        assert timeout == 15.0
        return httpx.Response(
            202,
            json={"id": "experiment-test", "status": "queued"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)
    st.cache_data.clear()

    app_file = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(app_file, default_timeout=10).run()
    assert app.multiselect[0].value == []
    assert app.multiselect[0].proto.max_selections == 6
    app.multiselect[0].set_value(model_ids)
    app.text_area[0].set_value("Test prompt")
    app.button[0].click().run()

    assert not app.exception
    assert len(app.dataframe) == 1
    assert len(app.metric) == 0
    assert len(app.expander) == 2
    assert [expander.label for expander in app.expander] == [
        "model-one · Quality 85.5 / 100",
        "model-two · Quality 85.5 / 100",
    ]
    assert any("Judge model: `judge-model`" in caption.value for caption in app.caption)
