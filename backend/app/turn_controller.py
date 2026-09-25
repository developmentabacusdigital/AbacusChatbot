from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TurnDecision:
    owner: str
    reason: str


class TurnController:
    """
    Deterministic control-plane decision maker.

    The LLM/classifier may provide signals, but it does not decide
    which subsystem ultimately owns the turn.
    """

    SAFETY = "safety"
    MANDATORY_STATE = "mandatory_state"
    EXPLICIT_ACTION = "explicit_action"
    PROGRESSIVE = "progressive"
    DOMAIN = "domain"

    def decide(
        self,
        *,
        unsafe: bool = False,
        booking_email_pending: bool = False,
        email_capture_pending: bool = False,
        explicit_action: Optional[str] = None,
        progressive_action: Optional[str] = None,
        progressive_intent: bool = False,
    ) -> TurnDecision:

        if unsafe:
            return TurnDecision(
                owner=self.SAFETY,
                reason="Unsafe input must terminate normal routing.",
            )

        if booking_email_pending:
            return TurnDecision(
                owner=self.MANDATORY_STATE,
                reason="A mandatory booking-email state is active.",
            )

        if email_capture_pending:
            return TurnDecision(
                owner=self.MANDATORY_STATE,
                reason="A pending email-capture response must be resolved first.",
            )

        if explicit_action:
            return TurnDecision(
                owner=self.EXPLICIT_ACTION,
                reason=f"Explicit user action requires {explicit_action} handling.",
            )

        if progressive_intent and progressive_action in {
            "ask",
            "diagnose",
            "continue",
        }:
            return TurnDecision(
                owner=self.PROGRESSIVE,
                reason="Progressive problem solving owns the discovery turn.",
            )

        return TurnDecision(
            owner=self.DOMAIN,
            reason="No higher-priority controller owns the turn.",
        )