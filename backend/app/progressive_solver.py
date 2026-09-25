"""
Abacus Digital Chatbot - Phase 2 Progressive Problem-Solving Engine

Deterministic reasoning layer that sits on top of ProblemState.

Phase 1 answered:
    "What do we know about the visitor's problem?"

Phase 2 answers:
    "What evidence do we need next, why do we need it, and when do we
     have enough evidence to diagnose or act?"

The solver deliberately does not call an LLM. The LLM can later be used
for extraction and natural-language phrasing, while this module owns the
diagnostic control loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    from .problem_state import ProblemState
except ImportError:  # Allows direct test loading as well as normal package imports.
    from problem_state import ProblemState


@dataclass(frozen=True)
class Hypothesis:
    key: str
    label: str
    required_evidence: Tuple[str, ...]
    supporting_facts: Tuple[str, ...] = ()
    contradicting_facts: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DiagnosticAction:
    action: str
    target: Optional[str]
    reason: str
    confidence: float = 0.0


@dataclass
class SolverDecision:
    """
    One deterministic decision produced by the progressive solver.

    action:
        ask       -> gather a missing discriminator
        diagnose  -> enough evidence for a bounded diagnosis
        clarify   -> problem exists but the current state is ambiguous
        recommend -> diagnosis is sufficiently stable for a next-step recommendation
        continue  -> state needs more evidence but no branch-specific target exists
    """

    action: str
    target: Optional[str] = None
    reason: str = ""
    hypothesis: Optional[str] = None
    confidence: float = 0.0
    evidence_needed: List[str] = field(default_factory=list)


class ProgressiveProblemSolver:
    """
    Deterministic progressive diagnostic controller.

    It consumes the Phase 1 ProblemState and does not mutate it. This keeps
    Phase 2 safe to introduce incrementally into the existing orchestrator.
    """

    HYPOTHESES: Dict[str, Tuple[Hypothesis, ...]] = {
        "website_traffic": (
            Hypothesis(
                key="insufficient_traffic",
                label="The website is not receiving enough qualified traffic.",
                required_evidence=("traffic_level",),
                supporting_facts=("low traffic", "not enough visitors"),
                contradicting_facts=("many visitors", "gets visitors"),
            ),
            Hypothesis(
                key="poor_conversion",
                label="The website receives visitors but fails to convert them into enquiries/actions.",
                required_evidence=("conversion_mechanism",),
                supporting_facts=("few contacts", "visitors leave", "poor leads"),
                contradicting_facts=("strong conversion", "many enquiries"),
            ),
        ),
        "website": (
            Hypothesis(
                key="website_conversion_path",
                label="The current website or conversion path is creating friction.",
                required_evidence=("conversion_mechanism", "current_state"),
                supporting_facts=("old website", "few contacts", "poor leads"),
            ),
        ),
        "ai": (
            Hypothesis(
                key="customer_ai_use_case",
                label="The AI requirement is primarily customer-facing.",
                required_evidence=("ai_process",),
                supporting_facts=("AI for customers", "customer AI"),
            ),
            Hypothesis(
                key="internal_ai_use_case",
                label="The AI requirement is primarily internal/team-facing.",
                required_evidence=("ai_process",),
                supporting_facts=("AI for team", "internal AI", "employee AI"),
            ),
        ),
    }

    QUESTION_CATALOG: Dict[str, str] = {
        "traffic_level": (
            "Roughly how much traffic is the website getting today, and is that "
            "traffic from the kinds of customers you actually want?"
        ),
        "conversion_mechanism": (
            "When people visit the site, what usually happens next? Do they "
            "contact you, request a quote, call, or mostly leave?"
        ),
        "current_state": (
            "What do you have in place today, and what part of the current "
            "setup is causing the most friction?"
        ),
        "ai_process": (
            "What customer-facing task or interaction would you want AI to "
            "handle or improve?"
        ),
        "success_criteria": (
            "What measurable result would tell you that the problem has been "
            "solved?"
        ),
    }

    def analyze(self, state: ProblemState) -> SolverDecision:
        """
        Produce the next deterministic diagnostic decision.

        Priority:
        1. No meaningful problem -> clarify.
        2. Known discriminator -> update/diagnose.
        3. Active hypothesis with missing evidence -> ask.
        4. Strong diagnosis -> diagnose.
        5. Generic goal/success evidence -> continue.
        """
        problem = state.active_problem

        if not problem:
            return SolverDecision(
                action="clarify",
                reason="No active problem has been established yet.",
                confidence=0.0,
            )

        candidates = self._candidate_hypotheses(state)
        if not candidates:
            if state.diagnosis and state.diagnosis_confidence >= 0.75:
                return SolverDecision(
                    action="recommend",
                    reason="The problem model already contains a high-confidence diagnosis.",
                    confidence=state.diagnosis_confidence,
                )
            return SolverDecision(
                action="continue",
                reason="A problem exists, but Phase 2 has no branch-specific hypothesis yet.",
                confidence=0.0,
            )

        # If the state already contains a strong diagnosis, stop interrogating.
        if state.diagnosis and state.diagnosis_confidence >= 0.80:
            return SolverDecision(
                action="diagnose",
                hypothesis=candidates[0].key,
                reason="Sufficient evidence exists for a bounded diagnosis.",
                confidence=state.diagnosis_confidence,
            )

        best = self._select_best_hypothesis(candidates, state)
        missing = self._missing_evidence(best, state)

        if missing:
            target = self._target_for_evidence(missing[0])
            return SolverDecision(
                action="ask",
                target=target,
                hypothesis=best.key,
                reason=(
                    f"'{best.label}' is plausible, but the highest-value evidence "
                    f"'{missing[0]}' is still missing."
                ),
                confidence=self._hypothesis_confidence(best, state),
                evidence_needed=missing,
            )

        confidence = self._hypothesis_confidence(best, state)
        if confidence >= 0.70:
            return SolverDecision(
                action="diagnose",
                hypothesis=best.key,
                reason="Required evidence for the leading hypothesis is present.",
                confidence=confidence,
            )

        return SolverDecision(
            action="continue",
            hypothesis=best.key,
            reason="Some evidence exists, but it is not strong enough for diagnosis.",
            confidence=confidence,
        )

    def _candidate_hypotheses(self, state: ProblemState) -> List[Hypothesis]:
        problem = state.active_problem or ""
        normalized = problem.lower().replace(" ", "_")
        result: List[Hypothesis] = []

        for key, hypotheses in self.HYPOTHESES.items():
            if key in normalized or key in state.problems:
                result.extend(hypotheses)

        # Fall back to problem labels/keys for the multi-problem state.
        for key, item in state.problems.items():
            text = f"{key} {item.label}".lower()
            for branch_key, hypotheses in self.HYPOTHESES.items():
                if branch_key in text:
                    for hypothesis in hypotheses:
                        if hypothesis not in result:
                            result.append(hypothesis)

        return result

    @staticmethod
    def _select_best_hypothesis(
        candidates: List[Hypothesis],
        state: ProblemState,
    ) -> Hypothesis:
        return max(
            candidates,
            key=lambda hypothesis: ProgressiveProblemSolver._hypothesis_confidence(
                hypothesis, state
            ),
        )

    @staticmethod
    def _hypothesis_confidence(
        hypothesis: Hypothesis,
        state: ProblemState,
    ) -> float:
        text = " ".join(
            [
                str(state.active_problem or ""),
                " ".join(str(v) for v in state.known_facts.values()),
                " ".join(str(v) for v in state.goals),
                " ".join(str(v) for v in state.constraints),
                str(state.diagnosis or ""),
            ]
        ).lower()

        support = sum(1 for item in hypothesis.supporting_facts if item in text)
        contradiction = sum(1 for item in hypothesis.contradicting_facts if item in text)

        score = 0.25 + min(0.50, support * 0.20) - min(0.30, contradiction * 0.15)

        if state.diagnosis:
            score += min(0.20, state.diagnosis_confidence * 0.20)

        return max(0.0, min(1.0, score))

    @staticmethod
    def _missing_evidence(
        hypothesis: Hypothesis,
        state: ProblemState,
    ) -> List[str]:
        return [
            evidence
            for evidence in hypothesis.required_evidence
            if evidence in state.unknowns
            or not ProgressiveProblemSolver._evidence_present(evidence, state)
        ]

    @staticmethod
    def _evidence_present(evidence: str, state: ProblemState) -> bool:
        aliases = {
            "traffic_level": ("traffic_level", "traffic", "visitor_count"),
            "conversion_mechanism": (
                "conversion_mechanism",
                "conversion",
                "contact_rate",
                "leads",
            ),
            "current_state": ("current_state", "website_age", "existing_setup"),
            "ai_process": ("ai_process", "process", "customer_process"),
            "success_criteria": ("success_criteria",),
        }

        return any(
            key in state.known_facts and state.known_facts[key] not in (None, "", [], {})
            for key in aliases.get(evidence, (evidence,))
        )

    @staticmethod
    def _target_for_evidence(evidence: str) -> Optional[str]:
        return evidence
