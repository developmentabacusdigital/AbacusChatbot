import pytest


class FakeVectorStore:
    def __init__(self, public_results=None, client_results=None):
        self.public_results = public_results or []
        self.client_results = client_results or []
        self.public_calls = []
        self.client_calls = []

    async def search(self, **kwargs):
        self.public_calls.append(kwargs)
        return list(self.public_results)

    async def search_client(self, **kwargs):
        self.client_calls.append(kwargs)
        return list(self.client_results)


class FakeLLMRouter:
    def __init__(self, text="draft answer"):
        self.text = text
        self.generate_calls = []
        self.generate_json_calls = []

    async def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return {
            "content": self.text,
            "model_used": "fake/rag",
            "cost": 0.01,
            "usage": {},
            "ok": True,
        }

    async def generate_json(self, **kwargs):
        self.generate_json_calls.append(kwargs)
        return {
            "data": {
                "status": "supported",
                "confidence": 0.95,
                "supported_claims": ["supported claim"],
                "unsupported_claims": [],
                "safe_answer": self.text,
            },
            "model_used": "fake/validator",
            "cost": 0.002,
            "raw": "",
        }


@pytest.mark.asyncio
async def test_public_rag_requires_evidence_validation(monkeypatch):
    from app import rag_engine as mod

    vector = FakeVectorStore([
        {
            "id": "doc-1",
            "text": "Abacus offers web design.",
            "metadata": {"title": "Web Design", "source_url": "https://example.com/web"},
            "score": 0.82,
        }
    ])
    router = FakeLLMRouter("Abacus offers web design.")
    validator = FakeLLMRouter()

    async def validate(**kwargs):
        validator.generate_json_calls.append(kwargs)
        return {
            "status": "supported",
            "confidence": 0.96,
            "supported_claims": ["Abacus offers web design."],
            "unsupported_claims": [],
            "safe_answer": kwargs["draft_answer"],
            "model_used": "fake/validator",
            "cost": 0.002,
        }

    validator_obj = type("Validator", (), {"validate": validate})()

    monkeypatch.setattr(mod, "vector_store", vector)
    monkeypatch.setattr(mod, "llm_router", router)
    monkeypatch.setattr(mod, "evidence_validator", validator_obj)

    result = await mod.RAGEngine().answer("Does Abacus offer web design?")

    assert result["answer"] == "Abacus offers web design."
    assert result["grounded"] is True
    assert result["validation_status"] == "supported"
    assert result["validation_confidence"] == 0.96
    assert result["cost"] == pytest.approx(0.012)
    assert len(validator.generate_json_calls) == 1


@pytest.mark.asyncio
async def test_retrieval_similarity_alone_does_not_make_answer_grounded(monkeypatch):
    from app import rag_engine as mod

    vector = FakeVectorStore([
        {
            "id": "doc-1",
            "text": "We build websites.",
            "metadata": {"title": "Web Design"},
            "score": 0.95,
        }
    ])
    router = FakeLLMRouter("We have offices in London and Berlin.")
    validator_obj = type("Validator", (), {})()

    async def validate(**kwargs):
        return {
            "status": "unsupported",
            "confidence": 0.99,
            "supported_claims": [],
            "unsupported_claims": ["Office locations are not in the evidence."],
            "safe_answer": "",
            "model_used": "fake/validator",
            "cost": 0.002,
        }

    validator_obj.validate = validate

    monkeypatch.setattr(mod, "vector_store", vector)
    monkeypatch.setattr(mod, "llm_router", router)
    monkeypatch.setattr(mod, "evidence_validator", validator_obj)

    result = await mod.RAGEngine().answer("Where are your offices?")

    assert result["grounded"] is False
    assert result["validation_status"] == "unsupported"
    assert result["answer"] == mod.NO_ANSWER_RESPONSE
    assert result["sources"] == []
    assert result["source_link"] is None


@pytest.mark.asyncio
async def test_partial_answer_uses_validator_safe_answer(monkeypatch):
    from app import rag_engine as mod

    vector = FakeVectorStore([
        {
            "id": "doc-1",
            "text": "Web design includes responsive pages.",
            "metadata": {"title": "Web Design"},
            "score": 0.88,
        }
    ])
    router = FakeLLMRouter(
        "Web design includes responsive pages and costs $5000."
    )
    validator_obj = type("Validator", (), {})()

    async def validate(**kwargs):
        return {
            "status": "partial",
            "confidence": 0.91,
            "supported_claims": ["Responsive pages are included."],
            "unsupported_claims": ["The price is not in the evidence."],
            "safe_answer": (
                "Web design includes responsive pages. The retrieved information "
                "does not cover pricing."
            ),
            "model_used": "fake/validator",
            "cost": 0.002,
        }

    validator_obj.validate = validate

    monkeypatch.setattr(mod, "vector_store", vector)
    monkeypatch.setattr(mod, "llm_router", router)
    monkeypatch.setattr(mod, "evidence_validator", validator_obj)

    result = await mod.RAGEngine().answer("What does web design include and what does it cost?")

    assert result["validation_status"] == "partial"
    assert result["grounded"] is True
    assert "$5000" not in result["answer"]
    assert "does not cover pricing" in result["answer"]


@pytest.mark.asyncio
async def test_validator_failure_fails_closed(monkeypatch):
    from app import rag_engine as mod

    vector = FakeVectorStore([
        {
            "id": "doc-1",
            "text": "Abacus offers AI automation.",
            "metadata": {"title": "AI Automation"},
            "score": 0.84,
        }
    ])
    router = FakeLLMRouter("Abacus offers AI automation.")
    validator_obj = type("Validator", (), {})()

    async def validate(**kwargs):
        raise RuntimeError("validator unavailable")

    validator_obj.validate = validate

    monkeypatch.setattr(mod, "vector_store", vector)
    monkeypatch.setattr(mod, "llm_router", router)
    monkeypatch.setattr(mod, "evidence_validator", validator_obj)

    result = await mod.RAGEngine().answer("Do you offer AI automation?")

    assert result["grounded"] is False
    assert result["validation_status"] == "unsupported"
    assert result["answer"] == mod.NO_ANSWER_RESPONSE


@pytest.mark.asyncio
async def test_no_retrieval_skips_generation_and_validation(monkeypatch):
    from app import rag_engine as mod

    vector = FakeVectorStore([])
    router = FakeLLMRouter()
    validator_obj = type("Validator", (), {})()

    async def validate(**kwargs):
        raise AssertionError("validator should not run without evidence")

    validator_obj.validate = validate

    monkeypatch.setattr(mod, "vector_store", vector)
    monkeypatch.setattr(mod, "llm_router", router)
    monkeypatch.setattr(mod, "evidence_validator", validator_obj)

    result = await mod.RAGEngine().answer("What is something absent from the KB?")

    assert result["grounded"] is False
    assert result["validation_status"] == "unsupported"
    assert router.generate_calls == []


@pytest.mark.asyncio
async def test_client_rag_is_also_evidence_validated(monkeypatch):
    from app import rag_engine as mod

    vector = FakeVectorStore(client_results=[
        {
            "id": "client-doc-1",
            "text": "Project Alpha is scheduled for September.",
            "metadata": {"project_name": "Project Alpha"},
            "score": 0.9,
        }
    ])
    router = FakeLLMRouter("Project Alpha is scheduled for September.")
    validator_obj = type("Validator", (), {})()

    async def validate(**kwargs):
        assert kwargs["query"] == "When is Project Alpha scheduled?"
        assert kwargs["evidence"][0]["id"] == "client-doc-1"
        return {
            "status": "supported",
            "confidence": 0.98,
            "supported_claims": ["September schedule"],
            "unsupported_claims": [],
            "safe_answer": kwargs["draft_answer"],
            "model_used": "fake/validator",
            "cost": 0.002,
        }

    validator_obj.validate = validate

    monkeypatch.setattr(mod, "vector_store", vector)
    monkeypatch.setattr(mod, "llm_router", router)
    monkeypatch.setattr(mod, "evidence_validator", validator_obj)

    result = await mod.RAGEngine().answer_for_client(
        query="When is Project Alpha scheduled?",
        client_id="client-123",
        client_name="Jane",
        client_company="Acme",
    )

    assert result["grounded"] is True
    assert result["validation_status"] == "supported"
    assert vector.client_calls[0]["client_id"] == "client-123"
