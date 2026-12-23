import pytest

from app.llm_router import LLMRouter
from app.config import settings


@pytest.mark.asyncio
async def test_qa_mode_calls_only_configured_free_model(monkeypatch):
    router = LLMRouter()
    router.api_key = "test-key"
    router.test_mode = True
    router.test_model = "provider/test-model:free"

    calls = []

    async def fake_call_model(**kwargs):
        calls.append(kwargs)
        return {"content": "QA response", "model_used": kwargs["model"],
                "cost": 0.0, "usage": {}, "ok": True}

    monkeypatch.setattr(router, "_call_model", fake_call_model)
    result = await router.generate(
        messages=[{"role": "user", "content": "test"}],
        task_type="general",
        max_tokens=500,
    )

    assert result["content"] == "QA response"
    assert len(calls) == 1
    assert calls[0]["model"] == "provider/test-model:free"
    assert calls[0]["max_tokens"] <= settings.openrouter_test_max_tokens


@pytest.mark.asyncio
async def test_qa_mode_refuses_model_without_free_suffix(monkeypatch):
    router = LLMRouter()
    router.api_key = "test-key"
    router.test_mode = True
    router.test_model = "provider/paid-model"

    async def should_not_call(**kwargs):
        pytest.fail("Paid model must never be called in QA mode")

    monkeypatch.setattr(router, "_call_model", should_not_call)
    result = await router.generate(
        messages=[{"role": "user", "content": "test"}],
        task_type="general",
    )

    assert result["ok"] is False
    assert result["model_used"] == "error"
