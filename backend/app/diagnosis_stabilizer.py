from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class DiagnosisDecision:
    status: str
    diagnosis: Optional[str]
    confidence: float
    reason: str
    remaining_evidence: List[str]


class DiagnosisStabilizer:
    """Deterministic stopping rule for the diagnostic loop."""

    def __init__(
        self,
        *,
        diagnosis_threshold: float = 0.75,
        margin_threshold: float = 0.15,
    ) -> None:
        self.diagnosis_threshold = diagnosis_threshold
        self.margin_threshold = margin_threshold

    def evaluate(
        self,
        hypothesis_scores: Iterable[object],
        *,
        required_evidence: Optional[List[str]] = None,
        known_evidence: Optional[dict] = None,
    ) -> DiagnosisDecision:

        scores = sorted(
            list(hypothesis_scores),
            key=lambda item: float(
                getattr(item, "confidence", 0.0)
            ),
            reverse=True,
        )

        if not scores:
            return DiagnosisDecision(
                status="clarify",
                diagnosis=None,
                confidence=0.0,
                reason="There is no usable hypothesis to diagnose yet.",
                remaining_evidence=list(required_evidence or []),
            )

        top = scores[0]

        top_confidence = max(
            0.0,
            min(
                1.0,
                float(getattr(top, "confidence", 0.0)),
            ),
        )

        second_confidence = (
            float(getattr(scores[1], "confidence", 0.0))
            if len(scores) > 1
            else 0.0
        )

        margin = top_confidence - second_confidence

        known = known_evidence or {}

        remaining = [
            key
            for key in (required_evidence or [])
            if known.get(key) in (None, "", [], {})
        ]

        if (
            top_confidence >= self.diagnosis_threshold
            and margin >= self.margin_threshold
            and not remaining
        ):
            return DiagnosisDecision(
                status="diagnosed",
                diagnosis=str(
                    getattr(top, "hypothesis", "")
                ),
                confidence=top_confidence,
                reason=(
                    "The leading hypothesis exceeds the confidence "
                    "threshold, has sufficient separation from "
                    "alternatives, and has no required evidence remaining."
                ),
                remaining_evidence=[],
            )

        if remaining:
            return DiagnosisDecision(
                status="ask",
                diagnosis=None,
                confidence=top_confidence,
                reason=(
                    "The leading hypothesis is not yet diagnostically "
                    "stable because required evidence is still missing."
                ),
                remaining_evidence=remaining,
            )

        return DiagnosisDecision(
            status="continue",
            diagnosis=None,
            confidence=top_confidence,
            reason=(
                "Evidence exists, but the leading hypothesis is not yet "
                "sufficiently separated or confident to stabilize diagnosis."
            ),
            remaining_evidence=[],
        )