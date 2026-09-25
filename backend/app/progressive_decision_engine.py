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


# ----------------------------------------------------------------------
# Traffic-vs-conversion gate
# ----------------------------------------------------------------------
#
# This is the single highest-value discriminator for any website/customer
# acquisition problem: is the bottleneck getting people TO the site, or
# getting people who are already there to convert? Until this is resolved,
# any other website-discovery question (conversion mechanism, current
# state, goals, etc.) is premature because you cannot usefully ask "where does
# the journey break down" before knowing whether visitors are showing up
# in the first place.
#
# Before this fix, "traffic_vs_conversion" did not exist anywhere in the
# Phase 2 evidence vocabulary, so the discriminator selector (which scores
# candidates drawn from ProgressiveProblemSolver.HYPOTHESES) could never
# surface it — it had no candidate to select. That is what let a
# downstream, less relevant target (e.g. "conversion_mechanism") win by
# default on the very first turn, and it is also what let the "continue"
# fallback fire (and open the lead-capture gate) when the selector
# legitimately found nothing to ask about.
#
# Rather than guess at the internals of DiscriminatorSelector /
# ProgressiveProblemSolver (not part of this change set), this discriminator
# is resolved deterministically, in-layer, from Phase 1's known facts. It
# takes priority over the solver/selector for exactly one question, and only
# while it is genuinely unresolved and genuinely relevant — every other
# decision path (multi-problem discovery, AI discovery, diagnosis,
# continuation) is untouched.
TRAFFIC_VS_CONVERSION_QUESTION = (
    "Is the bigger issue getting enough people to the website, or getting "
    "existing visitors to contact or buy?"
)

# Substrings that indicate the current problem/context is a website
# acquisition or conversion problem. Matched against active_problem,
# problem keys, and known_facts — case-insensitive so natural phrasing
# variants ("I don't have enough customers online", "people visit but
# don't contact us") are recognized without depending on exact wording.
# Deliberately excludes generic business words like "customer" or "lead":
# those appear just as often in a pure AI/automation request ("AI to help
# our customers") and would otherwise let the gate misfire on a
# conversation that has no website-traffic signal at all.
_WEBSITE_ACQUISITION_MARKERS = (
    "traffic",
    "conversion",
    "website",
    "acqui",  # acquisition / acquire
    "online",
    "visitor",
)

# Same idea, scoped to when an AI/automation requirement has actually been
# introduced — this must stay independent of the website markers above so
# an AI hypothesis can never hijack a pure website acquisition/conversion
# conversation (and vice versa).
_AI_CONTEXT_MARKERS = (
    "ai",
    "chatbot",
    "automation",
    "virtual receptionist",
    "artificial intelligence",
)


# Explicit visitor-provided signals that answer the conversion-mechanism
# discriminator. These describe WHERE the conversion journey breaks, rather
# than merely saying that conversion is low.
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


class ProgressiveDecisionEngine:
    """
    Phase 2 deterministic decision layer.

    Flow:

        Phase 1 problem state
                ↓
        evidence normalization
                ↓
        traffic-vs-conversion gate (deterministic, highest priority)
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

    # ------------------------------------------------------------------
    # Main decision loop
    # ------------------------------------------------------------------

    def evaluate(self, state: Any) -> ProgressiveDecision:
        self._ingest_state_evidence(state)

        solver_decision = self.solver.analyze(state)

        known_evidence = self._known_evidence(state)
        known_facts = getattr(state, "known_facts", {}) or {}

        # Deterministic override: resolve traffic-vs-conversion before any
        # other website-discovery question is allowed to be asked. Returns
        # None (falls through to normal scoring) once the discriminator is
        # resolved, or when the conversation isn't a website-acquisition
        # problem at all (so AI-only or unrelated discovery is unaffected).
        gate_decision = self._traffic_vs_conversion_gate(state, known_evidence)
        if gate_decision is not None:
            return gate_decision

        # Once the visitor has explained WHERE conversion breaks, the next
        # useful discriminator is the current setup. Do not let generic
        # goal/success questions outrank this evidence requirement.
        if (
            known_evidence.get("conversion_mechanism")
            and not known_evidence.get("current_state")
            and self._is_website_acquisition_context(state, known_facts)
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
    # Traffic-vs-conversion gate
    # ------------------------------------------------------------------

    def _is_website_acquisition_context(
        self, state: Any, known_facts: Dict[str, Any]
    ) -> bool:
        """Deterministically detect a website acquisition/conversion problem.

        Any known website_traffic/conversion fact is treated as decisive —
        Phase 1 only populates those fields when it has recognized this
        domain. Otherwise fall back to matching the active problem / problem
        keys against a broad marker set so natural phrasing still triggers
        the gate on the very first turn, before Phase 1 has necessarily
        labeled anything.
        """
        # Phase 4: active context has precedence over historical evidence.
        # A conversation can contain both website and AI problems. Historical
        # website facts must not cause the traffic gate to take ownership while
        # the user is actively discussing AI.
        active_problem = str(getattr(state, "active_problem", "") or "").lower()
        if active_problem:
            return any(
                marker in active_problem
                for marker in _WEBSITE_ACQUISITION_MARKERS
            )

        if known_facts.get("website_traffic") or known_facts.get("conversion"):
            return True

        problems = getattr(state, "problems", {}) or {}
        for problem_key in problems:
            if any(
                marker in str(problem_key).lower()
                for marker in _WEBSITE_ACQUISITION_MARKERS
            ):
                return True

        return False

    def _traffic_vs_conversion_gate(
        self, state: Any, known_evidence: Dict[str, Any]
    ) -> Optional[ProgressiveDecision]:
        known_facts = getattr(state, "known_facts", {}) or {}

        if not self._is_website_acquisition_context(state, known_facts):
            return None

        if known_evidence.get("traffic_vs_conversion"):
            # Already resolved (by _ingest_state_evidence, from whatever
            # combination of website_traffic/conversion facts is known) —
            # let normal scoring/selection pick the next discriminator.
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

        Phase 1 deliberately uses simple business-facing facts such as:

            website_traffic = sufficient / insufficient
            conversion = low / healthy

        Phase 2 hypotheses operate on diagnostic evidence such as:

            traffic_level
            conversion_status
            conversion_mechanism
            traffic_vs_conversion

        This bridge keeps the two layers decoupled.
        """

        known_facts = getattr(state, "known_facts", {}) or {}

        for key, value in known_facts.items():
            if value not in (None, "", [], {}):
                self.evidence_tracker.add(
                    key=key,
                    value=str(value),
                    source="problem_state",
                )

        # Website traffic ---------------------------------------------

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

        # Conversion status ----------------------------------------------
        #
        # NOTE: this used to be written to the "conversion_mechanism" key.
        # That was a bug — conversion_mechanism is a distinct, more specific
        # discriminator (WHERE in the funnel the journey breaks down: info,
        # trust, or next-step), and "few contacts" / "strong conversion" is
        # not a valid answer to it. Conflating the two made conversion_
        # mechanism look partially answered before the visitor had said
        # anything about where the breakdown actually happens, which then
        # skewed which discriminator the selector treated as already known.
        # It is now written to its own "conversion_status" key instead, and
        # conversion_mechanism is left genuinely unresolved until the
        # visitor actually describes the breakdown point.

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

        # Conversion mechanism -------------------------------------------
        #
        # This is intentionally separate from conversion_status. "Few
        # contacts" tells us conversion is poor; an answer such as "there
        # isn't a clear call to action" tells us WHERE the journey breaks.
        # That second fact is what allows Phase 2 to advance to current_state
        # instead of skipping ahead to a generic goal question.
        conversion_mechanism = known_facts.get("conversion_mechanism")
        if conversion_mechanism:
            self.evidence_tracker.add(
                key="conversion_mechanism",
                value=str(conversion_mechanism),
                source="problem_state",
            )
        else:
            # Phase 1 may preserve the visitor's natural-language answer
            # under a different fact key. Detect only strong, explicit
            # conversion-breakdown language, never generic words like
            # "lead", "customer", or "website".
            for fact_key, fact_value in known_facts.items():
                if not fact_value:
                    continue
                normalized = str(fact_value).lower()
                if any(marker in normalized for marker in _CONVERSION_MECHANISM_MARKERS):
                    self.evidence_tracker.add(
                        key="conversion_mechanism",
                        value=str(fact_value),
                        source="problem_state",
                    )
                    break

        # Traffic-vs-conversion -----------------------------------------
        #
        # This discriminator is resolved only by strong evidence:
        #
        #   website_traffic == "sufficient" + low conversion -> "conversion"
        #   website_traffic == "sufficient" + healthy conversion -> "resolved"
        #   conversion == "low" with no traffic classification -> "conversion"
        #
        # Do NOT infer "traffic" from Phase 1's ambiguous "insufficient"
        # classification. "Not enough customers online" can describe either
        # insufficient traffic or poor conversion.

        traffic_vs_conversion = None

        # Do not infer the traffic-vs-conversion discriminator from an ambiguous
        # "insufficient traffic" fact. Phase 1 may classify "not enough customers
        # online" as insufficient website traffic, but that wording can still
        # describe a conversion problem. Only explicit/strong evidence should
        # resolve this gate.
        if website_traffic == "sufficient" and conversion == "low":
            traffic_vs_conversion = "conversion"
        elif website_traffic == "sufficient" and conversion == "healthy":
            traffic_vs_conversion = "resolved"
        elif conversion == "low" and not website_traffic:
            traffic_vs_conversion = "conversion"

        if traffic_vs_conversion:
            self.evidence_tracker.add(
                key="traffic_vs_conversion",
                value=traffic_vs_conversion,
                source="problem_state",
            )

        # AI audience --------------------------------------------------

        if known_facts.get("ai_audience"):
            self.evidence_tracker.add(
                key="ai_audience",
                value=str(known_facts["ai_audience"]),
                source="problem_state",
            )

        # AI process ---------------------------------------------------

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

        # Include normalized Phase 2 evidence.
        for key, record in self.evidence_tracker._evidence.items():
            if record.value not in (None, "", [], {}):
                evidence[key] = record.value

        return evidence

    # ------------------------------------------------------------------
    # Hypothesis scoring
    # ------------------------------------------------------------------

    def _score_hypotheses(self, state: Any = None) -> List[Any]:
        """
        Score hypotheses for the active problem only.

        Phase 4 rule: historical problems remain in the registry, but they do
        not participate in the current turn's hypothesis competition. This is
        what prevents a stored AI problem from hijacking a website thread, or
        vice versa.
        """
        hypotheses = []
        scoped_to_active_problem = False

        if state is not None:
            active_problem = getattr(state, "active_problem", None)
            normalized = str(active_problem or "").lower()

            if normalized:
                scoped_to_active_problem = True
                relevant_groups = set()

                if (
                    "traffic" in normalized
                    or "conversion" in normalized
                    or "website" in normalized
                ):
                    relevant_groups.update({"website_traffic", "website"})

                if "ai" in normalized:
                    relevant_groups.add("ai")

                # If this is a known problem domain but has no Phase 2
                # hypothesis group, return no unrelated hypotheses instead of
                # falling back to every domain.
                if relevant_groups:
                    for group in sorted(relevant_groups):
                        hypotheses.extend(self.solver.HYPOTHESES.get(group, ()))
                    return self.evidence_tracker.score_hypotheses(hypotheses)

                return []

            # Legacy/unscoped state: preserve Phase 2 behavior.
            problems = getattr(state, "problems", {}) or {}
            relevant_groups = set()

            for problem_key in problems:
                normalized_key = str(problem_key).lower()
                if (
                    "traffic" in normalized_key
                    or "conversion" in normalized_key
                    or "website" in normalized_key
                ):
                    relevant_groups.update({"website_traffic", "website"})
                if "ai" in normalized_key:
                    relevant_groups.add("ai")

            if relevant_groups:
                for group in sorted(relevant_groups):
                    hypotheses.extend(self.solver.HYPOTHESES.get(group, ()))

        # Completely unscoped states retain the original broad fallback.
        if not hypotheses and not scoped_to_active_problem:
            for group in self.solver.HYPOTHESES.values():
                hypotheses.extend(group)

        return self.evidence_tracker.score_hypotheses(hypotheses)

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