from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# Support both normal package imports (app.progressive_decision_engine) and
# the legacy test loader, which executes this file as a top-level module.
try:
    from .discriminator_selector import DiscriminatorSelector
    from .evidence_tracker import EvidenceTracker
    from .progressive_solver import ProgressiveProblemSolver
    from .diagnosis_stabilizer import DiagnosisStabilizer
except ImportError:
    from discriminator_selector import DiscriminatorSelector
    from evidence_tracker import EvidenceTracker
    from progressive_solver import ProgressiveProblemSolver
    from diagnosis_stabilizer import DiagnosisStabilizer


@dataclass
class ProgressiveDecision:
    action: str
    target: Optional[str] = None
    question: Optional[str] = None
    reason: str = ""
    hypothesis: Optional[str] = None
    confidence: float = 0.0
    evidence_needed: List[str] = field(default_factory=list)
    diagnosis: Optional[str] = None


TRAFFIC_VS_CONVERSION_QUESTION = (
    "Is the bigger issue getting enough people to the website, or getting "
    "existing visitors to contact or buy?"
)


_WEBSITE_ACQUISITION_MARKERS = (
    "traffic",
    "conversion",
    "website",
    "acqui",
    "online",
    "visitor",
)


_AI_CONTEXT_MARKERS = (
    "ai",
    "chatbot",
    "automation",
    "virtual receptionist",
    "artificial intelligence",
)


_CONVERSION_MECHANISM_MARKERS = (
    "no clear call to action",
    "not clear what to click",
    "don't know what to click",
    "do not know what to click",
    "unclear call to action",
    "unclear cta",
    "clear cta",
    "unclear next step",
    "no clear next step",
    "don't know what to do next",
    "do not know what to do next",
    "not sure what to do next",
    "hard to know what to do next",
    "hard to find the contact",
    "hard to find contact",
    "can't find the contact",
    "cannot find the contact",
    "can't find the contact form",
    "cannot find the contact form",
    "difficult to contact",
    "difficult to get in touch",
    "hard to contact",
    "hard to get in touch",
    "hard to request a quote",
    "difficult to request a quote",
    "unclear how to contact",
    "unclear how to request",
    "people leave without contacting",
    "people leave without contact",
    "visitors leave without contacting",
    "visitors leave without contact",
    "people leave because",
    "visitors leave because",
    "drop off because",
)


# ---------------------------------------------------------------------------
# New-website-project vs existing-website-problem disambiguation
# ---------------------------------------------------------------------------
#
# The traffic-vs-conversion gate is correct for an EXISTING website problem:
# the visitor has a live site and we need to know whether the bottleneck is
# acquisition or conversion. It is WRONG for a NEW website project: the
# visitor has not built the site yet, so asking "is the bigger issue getting
# enough people to the website, or getting existing visitors to contact or
# buy?" is logically premature.
#
# Detection is deliberately narrow. A new-project message must contain an
# explicit create/build/redesign signal AND must NOT contain any existing-site
# problem signal. Absence of the latter is the safety condition: "we want to
# redesign our website because it isn't converting" is an existing problem,
# not a greenfield project.

_NEW_WEBSITE_PROJECT_MARKERS = (
    "want to make a website",
    "want to create a website",
    "want to build a website",
    "want a website",
    "need a website",
    "need to make a website",
    "need to create a website",
    "need to build a website",
    "looking to build a website",
    "looking for a website",
    "looking for someone to build",
    "build a website",
    "build our website",
    "build my website",
    "make a website",
    "make our website",
    "make my website",
    "create a website",
    "create our website",
    "create my website",
    "design a website",
    "design our website",
    "design my website",
    "new website",
    "brand new website",
    "redesign our website",
    "redesign my website",
    "redesign the website",
    "rebuild our website",
    "rebuild my website",
    "rebuild the website",
    "we don't have a website",
    "we do not have a website",
    "don't have a website",
    "do not have a website",
    "no website yet",
    "first website",
    "completely new website",
)

# Any of these in the same message means the visitor is describing a live
# site with a problem, not commissioning a new build. Checked as a hard veto.
_EXISTING_WEBSITE_PROBLEM_MARKERS = (
    "traffic",
    "visitors",
    "not converting",
    "isn't converting",
    "is not converting",
    "no leads",
    "not enough leads",
    "nobody contacts",
    "no one contacts",
    "few people contact",
    "not many people contact",
    "nobody calls",
    "no one calls",
    "not getting enquiries",
    "not getting inquiries",
    "not getting customers",
    "losing customers",
    "losing leads",
    "losing sales",
    "outdated",
    "slow",
    "broken",
    "isn't working",
    "is not working",
    "doesn't work",
    "does not work",
    "contact form",
    "conversion",
    "converting",
    "click through",
    "click-through",
    "ctr",
    "bounce",
    "drop off",
    "drop-off",
    "bounces",
    "we already have a website",
    "we have a website",
    "existing website",
    "current website",
    "our current site",
    "our existing site",
)

# Greenfield project discovery questions. The wording matches the
# orchestrator's project fallback list so its repeat detection recognises
# them (TARGET_QUESTION_MARKERS in chat_orchestrator.py).
_NEW_WEBSITE_PROJECT_QUESTIONS = {
    "goal": (
        "What are you mainly hoping the new website will do for the business, "
        "for example generate enquiries, showcase your services, or sell online?"
    ),
    "current_state": (
        "Do you already have a website you're replacing, or would this be "
        "your first one?"
    ),
}


class ProgressiveDecisionEngine:
    """
    Phase 2 deterministic decision layer.

    Flow:

        Phase 1 problem state
                ↓
        evidence normalization
                ↓
        new-website-project veto
                ↓
        traffic-vs-conversion gate
                ↓
        AI evidence completion gate
                ↓
        relevant hypothesis selection
                ↓
        hypothesis scoring
                ↓
        diagnosis stability check
                ↓
        next discriminator / diagnosis / clarification
    """

    def __init__(
        self,
        solver=None,
        evidence_tracker=None,
        discriminator_selector=None,
        diagnosis_stabilizer=None,
    ):
        self.solver = solver or ProgressiveProblemSolver()
        self.evidence_tracker = evidence_tracker or EvidenceTracker()
        self.discriminator_selector = (
            discriminator_selector or DiscriminatorSelector()
        )
        self.diagnosis_stabilizer = (
            diagnosis_stabilizer or DiagnosisStabilizer()
        )

    def evaluate(self, state: Any) -> ProgressiveDecision:
        self._ingest_state_evidence(state)

        solver_decision = self.solver.analyze(state)

        known_evidence = self._known_evidence(state)
        known_facts = getattr(state, "known_facts", {}) or {}

        # --------------------------------------------------------------
        # New-website-project veto
        # --------------------------------------------------------------
        #
        # A brand-new website project must not enter the traffic-vs-conversion
        # gate or the conversion-mechanism follow-up. Those questions assume a
        # live site with visitors. A new-project conversation should proceed
        # through ordinary goal/audience discovery.
        #
        # This is intentionally a hard veto, not a soft preference: the gate
        # question is not merely suboptimal for a new project, it is wrong.
        if self._is_new_website_project(state, known_evidence):
            if solver_decision.action == "diagnose":
                return ProgressiveDecision(
                    action="diagnose",
                    reason=solver_decision.reason,
                    hypothesis=solver_decision.hypothesis,
                    confidence=solver_decision.confidence,
                    evidence_needed=solver_decision.evidence_needed,
                )
            # Defer to the selector for the next non-website-problem target
            # (typically "goal"). If nothing useful remains, continue.
            selection = self.discriminator_selector.select(
                known_evidence=known_evidence,
                unresolved_hypotheses=[],
                preferred_targets=["goal", "current_state"],
            )
            if selection.target and selection.target not in {
                "traffic_vs_conversion",
                "conversion_mechanism",
            }:
                return ProgressiveDecision(
                    action="ask",
                    target=selection.target,
                    question=_NEW_WEBSITE_PROJECT_QUESTIONS.get(
                        selection.target,
                        selection.question,
                    ),
                    reason=selection.reason,
                    hypothesis=None,
                    confidence=0.0,
                    evidence_needed=[selection.target],
                )
            return ProgressiveDecision(
                action="continue",
                reason=(
                    "The visitor is starting a new website project, so the "
                    "traffic-vs-conversion gate does not apply. Continuing "
                    "with ordinary project discovery."
                ),
                hypothesis=None,
                confidence=0.0,
                evidence_needed=[],
            )

        # --------------------------------------------------------------
        # AI problem completion gate
        # --------------------------------------------------------------

        active_problem = str(
            getattr(state, "active_problem", "") or ""
        ).lower()

        ai_context = any(
            marker in active_problem
            for marker in _AI_CONTEXT_MARKERS
        )

        ai_audience = known_evidence.get("ai_audience")
        ai_process = known_evidence.get("ai_process")

        if ai_context and ai_audience and ai_process:
            audience = str(ai_audience).strip().lower()

            if audience == "customers":
                hypothesis = "customer_ai_use_case"
                diagnosis = (
                    "A customer-facing AI support use case has been identified: "
                    f"{ai_process} "
                    "The next step is to define the scope, knowledge sources, "
                    "and escalation path for that interaction."
                )
            else:
                hypothesis = "internal_ai_use_case"
                diagnosis = (
                    "An internal AI use case has been identified: "
                    f"{ai_process} "
                    "The next step is to define the scope, knowledge sources, "
                    "and operational workflow for that interaction."
                )

            return ProgressiveDecision(
                action="diagnose",
                reason=(
                    "The AI audience and concrete support use case are "
                    "understood; the conversation can move from discovery "
                    "to a bounded AI-use-case diagnosis instead of asking "
                    "a generic goal question."
                ),
                hypothesis=hypothesis,
                confidence=0.8,
                evidence_needed=[],
                diagnosis=diagnosis,
            )

        # --------------------------------------------------------------
        # Traffic-vs-conversion gate
        # --------------------------------------------------------------

        gate_decision = self._traffic_vs_conversion_gate(
            state,
            known_evidence,
        )

        if gate_decision is not None:
            return gate_decision

        # Once the visitor has explained WHERE conversion breaks, the next
        # useful discriminator is the current setup.
        if (
            known_evidence.get("conversion_mechanism")
            and not known_evidence.get("current_state")
            and self._is_website_acquisition_context(
                state,
                known_facts,
            )
        ):
            return ProgressiveDecision(
                action="ask",
                target="current_state",
                question=(
                    "What do you have in place today, and what part of the "
                    "current setup is causing the most friction?"
                ),
                reason=(
                    "The conversion breakdown is understood; the current "
                    "website/setup is the next missing evidence needed to "
                    "reason about the solution."
                ),
                hypothesis="website_conversion_path",
                confidence=0.0,
                evidence_needed=["current_state"],
            )

        scores = self._score_hypotheses(state)

        top_hypothesis = (
            scores[0].hypothesis
            if scores
            else solver_decision.hypothesis
        )

        required_evidence = self._required_evidence(
            top_hypothesis,
            state,
        )

        diagnosis = self.diagnosis_stabilizer.evaluate(
            scores,
            required_evidence=required_evidence,
            known_evidence=known_evidence,
        )

        # --------------------------------------------------------------
        # Stable diagnosis
        # --------------------------------------------------------------

        if diagnosis.status == "diagnosed":
            return ProgressiveDecision(
                action="diagnose",
                reason=diagnosis.reason,
                hypothesis=top_hypothesis,
                confidence=diagnosis.confidence,
                evidence_needed=diagnosis.remaining_evidence,
                diagnosis=diagnosis.diagnosis,
            )

        # --------------------------------------------------------------
        # Missing evidence required before diagnosis
        # --------------------------------------------------------------

        if diagnosis.status == "ask":
            selection = self.discriminator_selector.select(
                known_evidence=known_evidence,
                unresolved_hypotheses=[
                    score.hypothesis for score in scores
                ],
                preferred_targets=diagnosis.remaining_evidence,
            )

            if selection.target:
                return ProgressiveDecision(
                    action="ask",
                    target=selection.target,
                    question=selection.question,
                    reason=selection.reason,
                    hypothesis=top_hypothesis,
                    confidence=diagnosis.confidence,
                    evidence_needed=diagnosis.remaining_evidence,
                )

        # --------------------------------------------------------------
        # Continue exploration when diagnosis is not stable
        # --------------------------------------------------------------

        if diagnosis.status == "continue":
            selection = self.discriminator_selector.select(
                known_evidence=known_evidence,
                unresolved_hypotheses=[
                    score.hypothesis for score in scores
                ],
            )

            if selection.target:
                return ProgressiveDecision(
                    action="ask",
                    target=selection.target,
                    question=selection.question,
                    reason=selection.reason,
                    hypothesis=top_hypothesis,
                    confidence=diagnosis.confidence,
                    evidence_needed=diagnosis.remaining_evidence,
                )

            if solver_decision.action == "diagnose":
                return ProgressiveDecision(
                    action="diagnose",
                    reason=solver_decision.reason,
                    hypothesis=solver_decision.hypothesis,
                    confidence=solver_decision.confidence,
                    evidence_needed=solver_decision.evidence_needed,
                )

            return ProgressiveDecision(
                action="continue",
                reason=(
                    solver_decision.reason
                    or "More evidence is required before taking action."
                ),
                hypothesis=top_hypothesis,
                confidence=diagnosis.confidence,
                evidence_needed=diagnosis.remaining_evidence,
            )

        # --------------------------------------------------------------
        # No usable problem / hypothesis
        # --------------------------------------------------------------

        return ProgressiveDecision(
            action="clarify",
            question=(
                "What is the main problem you are trying to solve "
                "right now?"
            ),
            reason=diagnosis.reason,
            confidence=diagnosis.confidence,
            evidence_needed=diagnosis.remaining_evidence,
        )

    # ------------------------------------------------------------------
    # New-website-project detection
    # ------------------------------------------------------------------

    def _is_new_website_project(
        self,
        state: Any,
        known_evidence: Dict[str, Any],
    ) -> bool:
        """
        Return True when the active conversation is a greenfield website
        project, not an existing-site problem.

        Two sources are accepted:

          1. Phase 1 problem state. In production `state` is the
             ProblemState model, which has no transcript; when Phase 1 has
             opened `website_project` as the active problem, that is
             authoritative.
          2. A transcript on `state.messages` (callers that pass one). A
             positive match requires an explicit create/build/redesign/
             first-website signal AND the absence of any existing-site
             problem signal (traffic, conversion, "not working",
             "outdated", etc.), which keeps "redesign our website because
             it isn't converting" out of the new-project branch.
        """
        # If Phase 1 already recorded existing-site facts, this is not a
        # greenfield project regardless of wording.
        if (
            known_evidence.get("traffic_vs_conversion")
            or known_evidence.get("website_traffic")
            or known_evidence.get("conversion")
        ):
            return False

        active_problem = str(
            getattr(state, "active_problem", "") or ""
        ).lower()
        if active_problem == "website_project":
            return True

        messages = getattr(state, "messages", None) or []
        if not messages:
            return False

        transcript = " ".join(
            str(m.get("content", ""))
            for m in messages
            if m.get("role") == "user"
        ).lower()
        if not transcript:
            return False

        has_project_signal = any(
            marker in transcript
            for marker in _NEW_WEBSITE_PROJECT_MARKERS
        )
        if not has_project_signal:
            return False

        has_existing_problem_signal = any(
            marker in transcript
            for marker in _EXISTING_WEBSITE_PROBLEM_MARKERS
        )
        return not has_existing_problem_signal

    # ------------------------------------------------------------------
    # Traffic-vs-conversion gate
    # ------------------------------------------------------------------

    def _is_website_acquisition_context(
        self,
        state: Any,
        known_facts: Dict[str, Any],
    ) -> bool:
        """
        Deterministically detect a website acquisition/conversion problem.

        Active context has precedence over historical problems so an AI
        conversation cannot be hijacked by old website evidence. A greenfield
        `website_project` is never an acquisition/conversion problem, even
        though its key contains the word "website".
        """

        active_problem = str(
            getattr(state, "active_problem", "") or ""
        ).lower()

        if active_problem == "website_project":
            return False

        if active_problem:
            return any(
                marker in active_problem
                for marker in _WEBSITE_ACQUISITION_MARKERS
            )

        if (
            known_facts.get("website_traffic")
            or known_facts.get("conversion")
        ):
            return True

        problems = getattr(state, "problems", {}) or {}

        for problem_key in problems:
            if str(problem_key).lower() == "website_project":
                continue
            if any(
                marker in str(problem_key).lower()
                for marker in _WEBSITE_ACQUISITION_MARKERS
            ):
                return True

        return False

    def _traffic_vs_conversion_gate(
        self,
        state: Any,
        known_evidence: Dict[str, Any],
    ) -> Optional[ProgressiveDecision]:
        known_facts = getattr(state, "known_facts", {}) or {}

        if not self._is_website_acquisition_context(
            state,
            known_facts,
        ):
            return None

        # A greenfield website project never enters this gate: the visitor
        # has no live site, so "traffic vs conversion" is not a meaningful
        # discriminator. `evaluate` already handles this case earlier; the
        # check here is a belt-and-braces guard for callers that invoke the
        # gate directly.
        if self._is_new_website_project(state, known_evidence):
            return None

        if known_evidence.get("traffic_vs_conversion"):
            return None

        return ProgressiveDecision(
            action="ask",
            target="traffic_vs_conversion",
            question=TRAFFIC_VS_CONVERSION_QUESTION,
            reason=(
                "A website/customer-acquisition problem was raised but "
                "traffic-vs-conversion is not yet established; this must "
                "be resolved before any other website discovery question."
            ),
            hypothesis=None,
            confidence=0.0,
            evidence_needed=["traffic_vs_conversion"],
        )

    # ------------------------------------------------------------------
    # Phase 1 -> Phase 2 evidence bridge
    # ------------------------------------------------------------------

    def _ingest_state_evidence(self, state: Any) -> None:
        """
        Map Phase 1 facts into the vocabulary used by Phase 2.
        """

        known_facts = getattr(state, "known_facts", {}) or {}

        for key, value in known_facts.items():
            if value not in (None, "", [], {}):
                self.evidence_tracker.add(
                    key=key,
                    value=str(value),
                    source="problem_state",
                )

        # Website traffic

        website_traffic = known_facts.get("website_traffic")

        if website_traffic == "insufficient":
            self.evidence_tracker.add(
                key="traffic_level",
                value="low traffic",
                source="problem_state",
            )

        if website_traffic == "sufficient":
            self.evidence_tracker.add(
                key="traffic_level",
                value="many visitors",
                source="problem_state",
            )

        # Conversion status

        conversion = known_facts.get("conversion")

        if conversion == "low":
            self.evidence_tracker.add(
                key="conversion_status",
                value="low conversion",
                source="problem_state",
            )

        if conversion == "healthy":
            self.evidence_tracker.add(
                key="conversion_status",
                value="strong conversion",
                source="problem_state",
            )

        # Conversion mechanism

        conversion_mechanism = known_facts.get(
            "conversion_mechanism"
        )

        if conversion_mechanism:
            self.evidence_tracker.add(
                key="conversion_mechanism",
                value=str(conversion_mechanism),
                source="problem_state",
            )
        else:
            for fact_key, fact_value in known_facts.items():
                if not fact_value:
                    continue

                normalized = str(fact_value).lower()

                if any(
                    marker in normalized
                    for marker in _CONVERSION_MECHANISM_MARKERS
                ):
                    self.evidence_tracker.add(
                        key="conversion_mechanism",
                        value=str(fact_value),
                        source="problem_state",
                    )
                    break

        # Traffic-vs-conversion

        traffic_vs_conversion = None

        if (
            website_traffic == "sufficient"
            and conversion == "low"
        ):
            traffic_vs_conversion = "conversion"

        elif (
            website_traffic == "sufficient"
            and conversion == "healthy"
        ):
            traffic_vs_conversion = "resolved"

        elif (
            conversion == "low"
            and not website_traffic
        ):
            traffic_vs_conversion = "conversion"

        if traffic_vs_conversion:
            self.evidence_tracker.add(
                key="traffic_vs_conversion",
                value=traffic_vs_conversion,
                source="problem_state",
            )

        # AI audience

        if known_facts.get("ai_audience"):
            self.evidence_tracker.add(
                key="ai_audience",
                value=str(known_facts["ai_audience"]),
                source="problem_state",
            )

        # AI process

        if known_facts.get("ai_process"):
            self.evidence_tracker.add(
                key="ai_process",
                value=str(known_facts["ai_process"]),
                source="problem_state",
            )

    # ------------------------------------------------------------------
    # Evidence helpers
    # ------------------------------------------------------------------

    def _known_evidence(self, state: Any) -> dict:
        evidence = {}

        known_facts = getattr(state, "known_facts", {}) or {}

        for key, value in known_facts.items():
            if value not in (None, "", [], {}):
                evidence[key] = value

        for key, record in self.evidence_tracker._evidence.items():
            if record.value not in (None, "", [], {}):
                evidence[key] = record.value

        return evidence

    # ------------------------------------------------------------------
    # Hypothesis scoring
    # ------------------------------------------------------------------

    def _score_hypotheses(
        self,
        state: Any = None,
    ) -> List[Any]:
        """
        Score hypotheses for the active problem only.

        Historical problems remain in the registry but do not participate
        in the current turn's hypothesis competition.
        """

        hypotheses = []
        scoped_to_active_problem = False

        if state is not None:
            active_problem = getattr(
                state,
                "active_problem",
                None,
            )

            normalized = str(
                active_problem or ""
            ).lower()

            if normalized:
                scoped_to_active_problem = True
                relevant_groups = set()

                if (
                    "traffic" in normalized
                    or "conversion" in normalized
                    or "website" in normalized
                ):
                    relevant_groups.update(
                        {
                            "website_traffic",
                            "website",
                        }
                    )

                if "ai" in normalized:
                    relevant_groups.add("ai")

                if relevant_groups:
                    for group in sorted(relevant_groups):
                        hypotheses.extend(
                            self.solver.HYPOTHESES.get(
                                group,
                                (),
                            )
                        )

                    return self.evidence_tracker.score_hypotheses(
                        hypotheses
                    )

                return []

            problems = getattr(
                state,
                "problems",
                {},
            ) or {}

            relevant_groups = set()

            for problem_key in problems:
                normalized_key = str(
                    problem_key
                ).lower()

                if (
                    "traffic" in normalized_key
                    or "conversion" in normalized_key
                    or "website" in normalized_key
                ):
                    relevant_groups.update(
                        {
                            "website_traffic",
                            "website",
                        }
                    )

                if "ai" in normalized_key:
                    relevant_groups.add("ai")

            if relevant_groups:
                for group in sorted(relevant_groups):
                    hypotheses.extend(
                        self.solver.HYPOTHESES.get(
                            group,
                            (),
                        )
                    )

        if (
            not hypotheses
            and not scoped_to_active_problem
        ):
            for group in self.solver.HYPOTHESES.values():
                hypotheses.extend(group)

        return self.evidence_tracker.score_hypotheses(
            hypotheses
        )

    # ------------------------------------------------------------------
    # Required evidence
    # ------------------------------------------------------------------

    def _required_evidence(
        self,
        hypothesis: Optional[str],
        state: Any,
    ) -> List[str]:
        if not hypothesis:
            return []

        for group in self.solver.HYPOTHESES.values():
            for candidate in group:
                if candidate.key == hypothesis:
                    return list(candidate.required_evidence)

        return []

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Reset accumulated evidence.

        Useful when the engine instance is reused across sessions.
        """

        self.evidence_tracker = EvidenceTracker()