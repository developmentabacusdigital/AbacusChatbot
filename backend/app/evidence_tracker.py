"""
Abacus Digital Chatbot - Phase 2 Evidence Tracker
Deterministic evidence storage and hypothesis scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional
import re


@dataclass
class EvidenceRecord:
    key: str
    value: str
    source: str = "user"
    confidence: float = 1.0
    turn: Optional[int] = None


@dataclass
class HypothesisScore:
    hypothesis: str
    confidence: float
    supporting_evidence: List[str] = field(default_factory=list)
    contradicting_evidence: List[str] = field(default_factory=list)


class EvidenceTracker:
    """Deterministic evidence store and hypothesis scoring layer."""

    def __init__(self) -> None:
        self._evidence: Dict[str, EvidenceRecord] = {}

    def add(
        self,
        key: str,
        value: str,
        *,
        source: str = "user",
        confidence: float = 1.0,
        turn: Optional[int] = None,
    ) -> EvidenceRecord:
        record = EvidenceRecord(
            key=key,
            value=str(value).strip(),
            source=source,
            confidence=max(0.0, min(1.0, float(confidence))),
            turn=turn,
        )
        self._evidence[key] = record
        return record

    def add_many(self, records: Iterable[EvidenceRecord]) -> None:
        for record in records:
            self.add(
                record.key,
                record.value,
                source=record.source,
                confidence=record.confidence,
                turn=record.turn,
            )

    def has(self, key: str) -> bool:
        record = self._evidence.get(key)
        return bool(record and record.value)

    def get(self, key: str) -> Optional[EvidenceRecord]:
        return self._evidence.get(key)

    def values(self) -> Dict[str, EvidenceRecord]:
        return dict(self._evidence)

    def missing(self, required: Iterable[str]) -> List[str]:
        return [key for key in required if not self.has(key)]

    @staticmethod
    def _normalize(text: str) -> str:
        text = str(text).lower()
        # Correct whitespace handling: \s means whitespace inside this regex.
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return " ".join(text.split())

    @classmethod
    def _fact_matches(cls, fact: str, evidence_text: str) -> bool:
        fact_normalized = cls._normalize(fact)
        evidence_normalized = cls._normalize(evidence_text)

        if not fact_normalized:
            return False

        if fact_normalized in evidence_normalized:
            return True

        stop_words = {
            "a", "an", "and", "are", "but", "the", "to", "of", "is",
            "we", "our", "not", "very", "do", "does", "get", "getting",
            "have", "has", "many", "few", "people",
        }

        fact_tokens = [
            token for token in fact_normalized.split()
            if token not in stop_words
        ]
        evidence_tokens = set(evidence_normalized.split())

        return bool(fact_tokens) and all(
            token in evidence_tokens for token in fact_tokens
        )

    def score_hypotheses(
        self,
        hypotheses: Iterable[object],
    ) -> List[HypothesisScore]:
        evidence_text = " ".join(
            f"{record.key} {record.value}"
            for record in self._evidence.values()
        )

        results: List[HypothesisScore] = []

        for hypothesis in hypotheses:
            supporting: List[str] = []
            contradicting: List[str] = []

            for fact in getattr(hypothesis, "supporting_facts", ()):
                if self._fact_matches(str(fact), evidence_text):
                    supporting.append(str(fact))

            for fact in getattr(hypothesis, "contradicting_facts", ()):
                if self._fact_matches(str(fact), evidence_text):
                    contradicting.append(str(fact))

            score = 0.25
            score += min(0.55, 0.20 * len(supporting))
            score -= min(0.45, 0.20 * len(contradicting))

            direct_confidence = 0.0
            for record in self._evidence.values():
                if any(
                    self._fact_matches(fact, record.value)
                    for fact in supporting
                ):
                    direct_confidence = max(
                        direct_confidence,
                        record.confidence,
                    )

            if supporting and direct_confidence:
                score += min(0.20, direct_confidence * 0.20)

            results.append(
                HypothesisScore(
                    hypothesis=hypothesis.key,
                    confidence=max(0.0, min(1.0, score)),
                    supporting_evidence=supporting,
                    contradicting_evidence=contradicting,
                )
            )

        return sorted(
            results,
            key=lambda item: item.confidence,
            reverse=True,
        )

    def strongest_hypothesis(
        self,
        hypotheses: Iterable[object],
    ) -> Optional[HypothesisScore]:
        scores = self.score_hypotheses(hypotheses)
        return scores[0] if scores else None
