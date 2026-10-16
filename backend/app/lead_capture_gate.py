"""
Phase 5 lead-capture policy.

This module decides whether the existing soft email-capture mechanism is allowed
to run. It does not collect, validate, store, or qualify emails.

The progressive reasoning engine remains the control plane. Lead capture is only
allowed after reasoning reaches a stable diagnosis, or when the visitor explicitly
asks for human follow-up / engagement. Mandatory workflows such as booking,
human handoff, and data deletion always remain outside this soft-capture path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class LeadCaptureDecision:
    allowed: bool
    reason: str
    mode: str = "blocked"  # blocked | diagnosis | explicit_engagement


class LeadCaptureGate:
    """Deterministic policy layer for Phase 5 soft email capture."""

    EXPLICIT_ENGAGEMENT_MARKERS = (
        "talk to someone",
        "speak to someone",
        "speak with someone",
        "talk with someone",
        "get in touch",
        "have someone contact me",
        "have someone reach out",
        "someone reach out",
        "contact me",
        "reach out to me",
        "follow up with me",
        "follow-up with me",
        "follow up",
        "follow-up",
        "i'd like to discuss",
        "i would like to discuss",
        "i'd like to talk",
        "i would like to talk",
        "i'd like to speak",
        "i would like to speak",
        "want to get started",
        "would like to get started",
        "ready to get started",
        "next steps with abacus",
        "work with abacus",
        "work with your team",
    )

    # These phrases can occur in a general informational question without
    # representing a request for commercial follow-up.
    EXPLICIT_ENGAGEMENT_EXCLUSIONS = (
        "how can you help",
        "what can you help",
        "what services",
        "what do you offer",
        "tell me about your services",
        "how does this work",
    )

    def evaluate(
        self,
        *,
        state: Any,
        problem_state: Any,
        progressive_decision: Optional[Any],
        intent: Any,
        response_data: Optional[dict] = None,
        message: str = "",
    ) -> LeadCaptureDecision:
        response_data = response_data or {}

        # Existing email means there is nothing left for soft capture to collect.
        if self._has_email(state):
            return LeadCaptureDecision(False, "an email is already on file")

        # A pending/previous soft capture must be resolved before another ask.
        if getattr(state, "email_capture_asked", False) or getattr(
            state, "email_capture_pending", False
        ):
            return LeadCaptureDecision(False, "soft email capture has already been started")

        # Mandatory or explicit action workflows own the turn.
        if getattr(state, "booking_email_pending", False):
            return LeadCaptureDecision(False, "booking email workflow owns the turn")

        if getattr(state, "booking_offered", False):
            return LeadCaptureDecision(False, "booking workflow already owns the engagement")

        intent_value = getattr(intent, "value", intent)
        if intent_value in {"data_deletion", "human_handoff", "booking"}:
            return LeadCaptureDecision(
                False,
                f"{intent_value} is an explicit workflow and must not be interrupted",
            )

        # The authenticated/client surface is not a prospect lead-capture surface.
        surface = getattr(getattr(state, "surface", None), "value", getattr(state, "surface", None))
        if surface not in (None, "public"):
            return LeadCaptureDecision(False, "soft lead capture is only for the public surface")

        # Early-capture override: once the visitor has given 3+ qualifying
        # fields (name, company, business type, pain point, budget, timeline,
        # or goals), they've told us enough to ask for an email — even while
        # discovery is still in progress. Waiting for a full brief is too slow.
        _EARLY_CAPTURE_FIELDS = (
            "name", "company", "business_type", "pain_point",
            "budget_band", "timeline", "goals",
        )
        _captured_count = 0
        _intake = getattr(state, "intake_data", {}) or {}
        _qual = getattr(state, "qualification_data", {}) or {}
        for _f in _EARLY_CAPTURE_FIELDS:
            if _intake.get(_f) or _qual.get(_f):
                _captured_count += 1
        if _captured_count >= 3:
            return LeadCaptureDecision(
                True,
                f"visitor has {_captured_count} qualifying fields — enough to ask for email",
                "early_capture",
            )

        # Discovery still owns the turn while required intake evidence is being collected.
        if getattr(state, "in_intake", False) and not response_data.get("brief_ready", False):
            return LeadCaptureDecision(False, "discovery is still active")

        # A context switch on the current turn deserves one clean response before any
        # commercial follow-up. Phase 4 records switches with the current turn number.
        if self._switched_this_turn(problem_state):
            return LeadCaptureDecision(False, "the visitor just switched conversation context")

        # An explicit request for human follow-up is a legitimate engagement signal.
        # It is intentionally checked after mandatory workflows so booking/handoff
        # precedence remains intact. It can therefore override a pending progressive
        # discriminator: the visitor has explicitly changed the requested next action.
        if self._explicit_engagement(message):
            return LeadCaptureDecision(
                True,
                "the visitor explicitly requested follow-up or engagement",
                "explicit_engagement",
            )

        # An unresolved progressive question is the strongest possible reason not to
        # interrupt the conversation with a commercial ask.
        action = getattr(progressive_decision, "action", None)
        if action == "ask":
            return LeadCaptureDecision(False, "progressive reasoning still needs evidence")

        # Soft capture after reasoning requires a stable diagnosis. "continue" is not
        # enough: continue explicitly means the system has not reached a stopping point.
        if action != "diagnose":
            return LeadCaptureDecision(
                False,
                "progressive reasoning has not reached a stable diagnosis",
            )

        confidence = float(getattr(progressive_decision, "confidence", 0.0) or 0.0)
        if confidence < 0.75:
            return LeadCaptureDecision(
                False,
                "diagnosis confidence is below the stable-capture threshold",
            )

        diagnosis = getattr(progressive_decision, "diagnosis", None) or getattr(
            problem_state, "diagnosis", None
        )
        if not diagnosis:
            return LeadCaptureDecision(False, "no diagnosis is available for the engagement ask")

        active_problem = getattr(problem_state, "active_problem", None)
        if not active_problem:
            return LeadCaptureDecision(False, "there is no active problem to anchor the follow-up")

        active = None
        problems = getattr(problem_state, "problems", {}) or {}
        if isinstance(problems, dict):
            active = problems.get(active_problem)

        local_confidence = float(
            getattr(active, "diagnosis_confidence", 0.0) or 0.0
        ) if active is not None else 0.0

        # ProblemState may carry the Phase 2 diagnosis globally for compatibility.
        # If a local problem exists, require it to agree with the stable diagnosis.
        if active is not None and local_confidence and local_confidence < 0.75:
            return LeadCaptureDecision(
                False,
                "the active problem does not yet have stable local diagnostic confidence",
            )

        return LeadCaptureDecision(
            True,
            "the active problem reached a stable diagnosis",
            "diagnosis",
        )

    @classmethod
    def _explicit_engagement(cls, message: str) -> bool:
        normalized = " ".join((message or "").lower().split())
        if not normalized:
            return False
        if any(exclusion in normalized for exclusion in cls.EXPLICIT_ENGAGEMENT_EXCLUSIONS):
            return False
        return any(marker in normalized for marker in cls.EXPLICIT_ENGAGEMENT_MARKERS)

    @staticmethod
    def _has_email(state: Any) -> bool:
        for data in (
            getattr(state, "qualification_data", {}) or {},
            getattr(state, "intake_data", {}) or {},
        ):
            email = data.get("email") if isinstance(data, dict) else None
            if email:
                return True
        return False

    @staticmethod
    def _switched_this_turn(problem_state: Any) -> bool:
        turn_count = getattr(problem_state, "turn_count", None)
        if turn_count is None:
            return False

        for switch in reversed(getattr(problem_state, "context_switches", []) or []):
            if switch.get("turn") == turn_count:
                return True
            if switch.get("turn", -1) < turn_count:
                break
        return False


lead_capture_gate = LeadCaptureGate()

