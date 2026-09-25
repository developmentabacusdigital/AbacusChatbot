import pytest


class FakeValidatorRouter:
    def __init__(self, data):
        self.data = data
        self.calls = []

    async def generate_json(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "data": self.data,
            "model_used": "fake/validator",
            "cost": 0.003,
            "raw": "",
        }


@pytest.mark.asyncio
async def test_validator_accepts_supported_answer():
    from app.evidence_validator import EvidenceValidator

    router = FakeValidatorRouter({
        "status": "supported",
        "confidence": 0.94,
        "supported_claims": ["Abacus offers web design."],
        "unsupported_claims": [],
        "safe_answer": "Abacus offers web design.",
    })

    result = await EvidenceValidator(router).validate(
        "Do you offer web design?",
        "Abacus offers web design.",
        [{"text": "Abacus offers web design.", "score": 0.91}],
    )

    assert result["status"] == "supported"
    assert result["safe_answer"] == "Abacus offers web design."
    assert result["confidence"] == 0.94
    assert result["cost"] == 0.003


@pytest.mark.asyncio
async def test_validator_partial_requires_safe_answer():
    from app.evidence_validator import EvidenceValidator

    router = FakeValidatorRouter({
        "status": "partial",
        "confidence": 0.8,
        "supported_claims": ["Web design is responsive."],
        "unsupported_claims": ["The price is $5000."],
        "safe_answer": "Web design is responsive. Pricing is not covered.",
    })

    result = await EvidenceValidator(router).validate(
        "What does web design include and what does it cost?",
        "Web design is responsive and costs $5000.",
        [{"text": "Web design is responsive.", "score": 0.88}],
    )

    assert result["status"] == "partial"
    assert "$5000" not in result["safe_answer"]


@pytest.mark.asyncio
async def test_validator_fail_closed_on_missing_structured_result():
    from app.evidence_validator import EvidenceValidator

    class Router:
        async def generate_json(self, **kwargs):
            return {"data": None, "model_used": "fake", "cost": 0.0, "raw": ""}

    result = await EvidenceValidator(Router()).validate(
        "Question",
        "Draft answer",
        [{"text": "Evidence", "score": 0.9}],
    )

    assert result["status"] == "unsupported"
    assert result["safe_answer"] == ""


@pytest.mark.asyncio
async def test_validator_fail_closed_on_invalid_status():
    from app.evidence_validator import EvidenceValidator

    router = FakeValidatorRouter({
        "status": "maybe",
        "confidence": 1.0,
        "safe_answer": "unsafe",
    })

    result = await EvidenceValidator(router).validate(
        "Question",
        "Draft answer",
        [{"text": "Evidence", "score": 0.9}],
    )

    assert result["status"] == "unsupported"
    assert result["safe_answer"] == ""


@pytest.mark.asyncio
async def test_validator_does_not_call_model_without_evidence():
    from app.evidence_validator import EvidenceValidator

    router = FakeValidatorRouter({
        "status": "supported",
        "confidence": 1.0,
        "safe_answer": "should never happen",
    })

    result = await EvidenceValidator(router).validate(
        "Question",
        "Draft answer",
        [],
    )

    assert result["status"] == "unsupported"
    assert router.calls == []
