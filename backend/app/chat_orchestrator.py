""" 
Abacus Digital Chatbot - Chat Orchestrator
State machine routing conversation flow: intent -> RAG / qualification / intake /
booking / client support -> persistence -> CRM.

Conversation state lives in memory for speed but is rehydrated from the database on a
miss, so a free-tier cold start doesn't lose an in-flight conversation.
"""

import logging
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

from .models import (
    ConversationState, Intent, SessionStatus, SurfaceType,
    ChatRequest, ChatResponse, MessageRecord, LeadRecord,
    LEAD_WRITABLE_FIELDS,
)
from .config import (
    CONSENT_NOTICE, SYSTEM_PROMPT_BASE, TRANSCRIPT_SUMMARY_PROMPT,
    TITLE_GENERATION_PROMPT, settings,
)
from .intent_classifier import intent_classifier
from .problem_state import ProblemStateEngine
from .progressive_decision_engine import ProgressiveDecisionEngine
from .rag_engine import rag_engine
from .knowledge_base import linkify_services
from .lead_qualifier import lead_qualifier, QUALIFICATION_THRESHOLD
from .intake_agent import intake_agent, looks_like_project_request
from .booking_handler import booking_handler
from .client_support import client_support
from .guardrails import content_guardrails
from .llm_router import llm_router
from .email_service import email_service, is_valid_email
from .email_capture import extract_email, looks_like_decline, strip_email, EMAIL_ASK, FOUND_ACK, DECLINE_ACK
from .lead_capture_gate import lead_capture_gate
from .suggestions import (
    suggestions_for_field, GREETING_SUGGESTIONS, EMAIL_ASK_SUGGESTIONS,
    QUESTION_FOLLOWUP_SUGGESTIONS, SELF_SERVE_SUGGESTIONS, FAREWELL_SUGGESTIONS,
)
from .crm_sync import crm_sync
from .database import db

logger = logging.getLogger(__name__)

# Bound the in-memory state cache so a busy widget can't grow it without limit
MAX_CACHED_SESSIONS = 500

# A chat only gets a title once it has at least this many turns of substance
TITLE_MIN_MESSAGE_COUNT = 2

# How many turns to give the conversation to naturally surface a requirement (pain
# point / goals) before the lead-notification email falls back to an auto-summary
# of the transcript instead of waiting indefinitely.
LEAD_NOTIFY_SUMMARY_FALLBACK_AFTER = 6

# Unlike the soft EMAIL_ASK earlier in a session, this one is mandatory: no Calendly
# link goes out without somewhere to send the confirmation and calendar invite.
BOOKING_EMAIL_ASK = (
    "Before I hand you off to book a call — what's the best email to send your "
    "confirmation and calendar invite to?"
)
BOOKING_EMAIL_RETRY = (
    "I'll need a valid email address to send your booking confirmation and calendar "
    "invite — what's the best one to use?"
)

# ---------------------------------------------------------------------------
# Phase 2 discovery targets: repeat-detection markers and fallback questions
# ---------------------------------------------------------------------------
#
# Question targets, not raw question strings, are the unit of "have we already
# asked this". A Phase 2 / fallback question about the same target can be
# generated with different wording (or with extra footer text such as a
# pricing note appended by another handler) on different turns, so exact
# string equality is not sufficient to catch a repeat. Each target maps to a
# small set of distinctive substrings drawn from its canonical question(s);
# if any of them shows up in a recent assistant message, that target is
# treated as already asked regardless of the rest of the message's wording.
TARGET_QUESTION_MARKERS: Dict[str, List[str]] = {
    "traffic_vs_conversion": [
        "enough people to the website",
        "getting existing visitors",
        "visitors to contact or buy",
        "getting enough people",
    ],
    "conversion_mechanism": [
        "journey usually break down",
        "journey break down",
        "finding the right information",
        "trusting the offer",
        "taking the next step",
    ],
    "current_state": [
        "what do you have in place today",
        "causing the most friction",
    ],
    "goal": [
        "result would you most want",
    ],
    "success_criteria": [
        "measurable result",
        "tell you that this problem has actually been solved",
    ],
    "ai_audience": [
        "mainly to interact with customers",
        "mainly help your internal team",
    ],
    "ai_process": [
        "customer-facing task",
        "handle or improve",
    ],
}

# Substrings identifying a website acquisition/conversion problem and an AI/
# automation requirement, respectively. These two context checks are kept
# deliberately independent so neither can hijack the other: a pure "not
# enough customers online" conversation must never be steered into an AI
# question, and a pure "we want a chatbot" conversation must never be asked
# about website traffic. Deliberately excludes generic words like "customer"
# or "lead" — those show up just as often in a pure AI request ("AI to help
# our customers") and would otherwise misfire the website-context check on a
# conversation with no actual traffic/conversion signal.
_WEBSITE_ACQUISITION_MARKERS = (
    "traffic", "conversion", "website", "acqui", "online", "visitor",
)
_AI_CONTEXT_MARKERS = (
    "ai", "chatbot", "automation", "virtual receptionist", "artificial intelligence",
)

# Deterministic fallback discovery questions, grouped by which context they
# apply to. Used both when a Phase 2 "ask" decision repeats (advance to the
# next unresolved discriminator instead) and when a Phase 2 "continue"
# decision arrives while a discriminator relevant to the active context is
# still genuinely unanswered (prevents lead capture from opening prematurely
# just because the deterministic selector came up empty-handed).
_WEBSITE_FALLBACK_QUESTIONS: Tuple[Tuple[str, str], ...] = (
    ("conversion_mechanism", "When people visit, where does the journey usually break down: finding the right information, trusting the offer, or taking the next step?"),
    ("current_state", "What do you have in place today, and what part of the current setup is causing the most friction?"),
    ("goal", "What result would you most want the website to achieve for the business?"),
    ("success_criteria", "What measurable result would tell you that this problem has actually been solved?"),
)
_AI_FALLBACK_QUESTIONS: Tuple[Tuple[str, str], ...] = (
    ("ai_audience", "Would you want the AI mainly to interact with customers, or mainly help your internal team?"),
    ("ai_process", "What customer-facing task or interaction would you want AI to handle or improve?"),
)
_ALL_FALLBACK_QUESTIONS: Tuple[Tuple[str, str], ...] = _WEBSITE_FALLBACK_QUESTIONS + _AI_FALLBACK_QUESTIONS


class ChatOrchestrator:
    """Orchestrates the full conversation flow."""

    def __init__(self):
        self._sessions: Dict[str, ConversationState] = {}

        # Phase 1: deterministic conversation/problem model.
        # This layer does not replace the existing classifier, RAG, lead qualifier,
        # or intake agent. It gives those components a persistent reasoning substrate.
        self.problem_state_engine = ProblemStateEngine()

        # Phase 2: deterministic progressive reasoning.
        # This decides what evidence is needed next and when the evidence is
        # sufficient for a stable diagnosis. It does not generate prose.
        self.progressive_decision_engine = ProgressiveDecisionEngine()
    # --- State handling ---

    async def get_state(self, session_id: str) -> ConversationState:
        """Fetch conversation state, rebuilding it from the database if not cached."""
        state = self._sessions.get(session_id)
        if state:
            return state

        state = ConversationState(session_id=session_id)

        session = await db.get_session(session_id)
        if session:
            state.consent_given = session.consent_given
            state.source_page = session.source_page
            state.surface = session.surface
            state.client_id = session.client_id
            state.consent_shown = session.total_messages > 0
            state.escalated = session.status == SessionStatus.ESCALATED
            state.booking_offered = session.status in (
                SessionStatus.BOOKED, SessionStatus.QUALIFIED
            )
            state.visitor_id = session.visitor_id
            state.title = session.title
            state.title_generated = bool(session.title)
            state.category = session.category or "other"

            messages = await db.get_session_messages(session_id)
            state.messages = [{"role": m.role, "content": m.content} for m in messages]
            state.message_count = len(messages)

            lead = await db.get_lead_by_session(session_id)
            if lead:
                state.qualification_score = lead.qualification_score or 0.0
                state.is_qualified = state.qualification_score >= QUALIFICATION_THRESHOLD
                state.qualification_data = {
                    k: v for k, v in lead.model_dump().items()
                    if k in LEAD_WRITABLE_FIELDS and v is not None
                }

            if session.client_id:
                client = await db.get_client(session.client_id)
                if client:
                    state.client_name = client.name
                    state.client_company = client.company

            # A brand-new session (no messages yet) for a visitor we've seen before gets
            # primed with what we already know, so the bot doesn't re-ask settled
            # questions and doesn't ask for an email it already has (PRD-adjacent:
            # "each session is a new chat" but with continuity of what's been learned).
            if session.total_messages == 0 and session.visitor_id and session.surface == SurfaceType.PUBLIC:
                await self._prime_from_visitor_memory(state, session.visitor_id, session_id)

        self._cache(state)
        return state

    async def _prime_from_visitor_memory(
        self, state: ConversationState, visitor_id: str, session_id: str
    ) -> None:
        """Carry known facts and a light context note forward into a fresh chat."""
        memory = await db.get_visitor_memory(visitor_id, exclude_session_id=session_id)
        known = memory.get("known_fields") or {}
        if known:
            state.qualification_data.update({k: v for k, v in known.items() if v})
        if memory.get("email"):
            # We already have it — don't ask again this session.
            state.email_capture_asked = True

        summaries = memory.get("summaries") or []
        if summaries:
            state.visitor_memory = (
                "This visitor has chatted with us before. Prior conversation summary: "
                + " | ".join(summaries[:2])
            )

    def _refresh_problem_state(self, state: ConversationState) -> None:
        """Rebuild and attach the deterministic problem model to conversation state."""
        state.problem_state = (
            self.problem_state_engine
            .initialize_from_existing_state(state)
            .model_dump()
        )

    def _evaluate_progressive_decision(self, state: ConversationState):
        """Evaluate the current deterministic problem/evidence state.

        Phase 2 is a control enhancement, not a hard dependency for the core chatbot.
        The engine is reset before each evaluation because the conversation state is
        reconstructed from the transcript and must remain session-scoped. If the
        reasoning layer fails unexpectedly, existing routing continues normally.
        """
        try:
            self._refresh_problem_state(state)
            problem_state = self.problem_state_engine.initialize_from_existing_state(state)

            # Evidence belongs to this conversation state only. The engine keeps an
            # internal tracker for a single evaluation, so never allow evidence from
            # another cached session to leak into this decision.
            reset = getattr(self.progressive_decision_engine, "reset", None)
            if callable(reset):
                reset()

            decision = self.progressive_decision_engine.evaluate(problem_state)

            logger.debug(
                "Phase 2 decision session=%s action=%s target=%s confidence=%.3f",
                state.session_id,
                getattr(decision, "action", None),
                getattr(decision, "target", None),
                float(getattr(decision, "confidence", 0.0) or 0.0),
            )
            return decision

        except Exception:
            logger.exception(
                "Progressive decision engine failed for session %s; "
                "falling back to existing routing",
                state.session_id,
            )
            return None

    @staticmethod
    def _normalize_progressive_text(value: Optional[str]) -> str:
        """Normalize a question for deterministic repeat detection."""
        return " ".join((value or "").lower().split()).strip()

    def _is_repeated_progressive_question(
        self,
        state: ConversationState,
        question: Optional[str],
        target: Optional[str] = None,
    ) -> bool:
        """Prevent Phase 2 from asking the same question twice in a row.

        Detection happens at two levels. If ``target`` is given and it has
        known markers, any recent assistant message containing one of those
        markers counts as a repeat — this catches the same evidence target
        being re-asked with different wording, or with extra text (e.g. a
        pricing footer) appended by another handler. Otherwise, falls back to
        normalized whole-message equality, which still catches a literal
        re-ask of a target with no registered markers (e.g. a solver-
        generated question we don't have canonical phrasing for).
        """
        normalized = self._normalize_progressive_text(question)

        recent_assistant_messages = [
            self._normalize_progressive_text(m.get("content", ""))
            for m in state.messages[-10:]
            if m.get("role") == "assistant"
        ]

        if target:
            markers = TARGET_QUESTION_MARKERS.get(target)
            if markers:
                for message in recent_assistant_messages:
                    if any(marker in message for marker in markers):
                        return True

        if not normalized:
            return False

        return any(
            message == normalized
            for message in recent_assistant_messages
        )

    def _is_website_acquisition_context(self, state: ConversationState) -> bool:
        """Return whether the *active* conversational context is website-related.

        Phase 4 changes this from "does the conversation contain any website
        evidence?" to "is the website problem currently active?". Historical
        website evidence may remain in the registry while the user is discussing
        a different problem.
        """
        problem_state = state.problem_state or {}
        active_problem = str(problem_state.get("active_problem") or "").lower()
        if active_problem:
            return any(
                marker in active_problem
                for marker in _WEBSITE_ACQUISITION_MARKERS
            )

        # Backward-compatible fallback for states created before Phase 4.
        known_facts = problem_state.get("known_facts", {}) or {}
        return bool(known_facts.get("website_traffic") or known_facts.get("conversion"))

    @staticmethod
    def _message_introduces_ai(message: str) -> bool:
        """Return True only when the current visitor message explicitly raises AI/automation."""
        text = " ".join((message or "").lower().split())
        return any(marker in text for marker in _AI_CONTEXT_MARKERS)

    def _resume_active_problem_after_explicit_switch(
        self,
        state: ConversationState,
        message: str,
        decision,
    ):
        """Resume the explicitly selected problem from its own local progress.

        Phase 4 keeps multiple problems alive at once, but an explicit return to a
        problem must also resume that problem's unanswered evidence sequence. The
        global question history is intentionally not used as the source of truth here:
        a question asked before a context switch may have received no answer.

        This is deliberately deterministic and narrow. It only acts on an explicit
        context-switch marker and only when the selected problem has a known local
        state. It never changes a newly introduced problem or an explicit action.
        """
        if decision is None:
            return None

        problem_state = self.problem_state_engine.initialize_from_existing_state(state)
        lower = " ".join((message or "").lower().split())

        explicit_markers = ProblemStateEngine.CONTEXT_SWITCH_MARKERS
        target_problem = None
        for key, markers in explicit_markers.items():
            if any(marker in lower for marker in markers):
                target_problem = "conversion" if key == "website" else key
                break

        if not target_problem:
            return decision

        problem = problem_state.problems.get(target_problem)
        if not problem:
            return decision

        # Website/conversion problems resume in evidence order. Goal is deliberately
        # problem-local: if it was asked before the switch but never answered, it is
        # still unresolved and should be resumed before success criteria.
        if target_problem in {"website_traffic", "conversion", "website"}:
            local_facts = problem.facts or {}
            # Phase 4.5: local facts are the source of truth for answered
            # discriminators. Do not use global question history to regress.
            if not local_facts.get("traffic_vs_conversion"):
                target, question = (
                    "traffic_vs_conversion",
                    "Is the bigger issue getting enough people to the website, or getting existing visitors to contact or buy?",
                )
            elif local_facts.get("conversion") == "low" and not local_facts.get("conversion_mechanism"):
                target, question = _WEBSITE_FALLBACK_QUESTIONS[0]
            elif not local_facts.get("current_state"):
                target, question = _WEBSITE_FALLBACK_QUESTIONS[1]
            elif not problem.goals:
                target, question = _WEBSITE_FALLBACK_QUESTIONS[2]
            else:
                target, question = _WEBSITE_FALLBACK_QUESTIONS[3]

            decision.action = "ask"
            decision.target = target
            decision.question = question
            decision.diagnosis = None
            decision.reason = (
                "The visitor explicitly returned to this problem, so resume its "
                "own local evidence sequence before considering another problem."
            )
            return decision

        # AI has its own compact local sequence.
        if target_problem == "ai":
            local_facts = problem.facts or {}
            if not local_facts.get("ai_audience"):
                target, question = _AI_FALLBACK_QUESTIONS[0]
            elif not local_facts.get("ai_process"):
                target, question = _AI_FALLBACK_QUESTIONS[1]
            else:
                return decision

            decision.action = "ask"
            decision.target = target
            decision.question = question
            decision.diagnosis = None
            decision.reason = (
                "The visitor explicitly returned to this problem, so resume its "
                "own local evidence sequence before considering another problem."
            )

        return decision

    def _force_website_progression(self, state: ConversationState, decision):
        """Keep an active website problem in its own evidence sequence.

        This is intentionally narrow. It only intercepts an AI-audience decision
        when the current conversation is already a website acquisition/conversion
        problem and the current visitor message did not introduce AI. The normal
        Phase 2 engine remains authoritative for all other cases.
        """
        problem_state = self.problem_state_engine.initialize_from_existing_state(state)
        known = problem_state.known_facts or {}

        for target, question in _WEBSITE_FALLBACK_QUESTIONS:
            if known.get(target) in (None, "", [], {}):
                if not self._is_repeated_progressive_question(
                    state,
                    question,
                    target=target,
                ):
                    decision.action = "ask"
                    decision.target = target
                    decision.question = question
                    decision.diagnosis = None
                    decision.reason = (
                        "The active website/conversion problem must be resolved "
                        "before unrelated AI discovery can take ownership."
                    )
                    return decision

        # If every website discriminator is already known, preserve the engine's
        # decision rather than inventing another question.
        return decision

    def _is_ai_context(self, state: ConversationState) -> bool:
        """Return whether the *active* conversational context is AI-related.

        Historical AI evidence may coexist with a website problem. It must not
        make the website problem look like an AI context merely because both
        problems exist in the same conversation.
        """
        problem_state = state.problem_state or {}
        active_problem = str(problem_state.get("active_problem") or "").lower()
        if active_problem:
            return any(
                marker in active_problem
                for marker in _AI_CONTEXT_MARKERS
            )

        known_facts = problem_state.get("known_facts", {}) or {}
        return bool(known_facts.get("ai_audience") or known_facts.get("ai_process"))

    def _active_problem_key(self, state: ConversationState) -> Optional[str]:
        """Return the deterministic problem currently owning the conversation."""
        return (state.problem_state or {}).get("active_problem")

    def _active_problem_context(self, state: ConversationState) -> Dict[str, Any]:
        """Return only the local state of the active problem."""
        key = self._active_problem_key(state)
        problems = (state.problem_state or {}).get("problems", {}) or {}
        context = problems.get(key) if key else None
        return context if isinstance(context, dict) else {}

    def _fallback_progressive_question(
        self,
        state: ConversationState,
        decision,
    ) -> "Tuple[Optional[str], Optional[str]]":
        """Choose the next unanswered deterministic discriminator if a question repeats.

        This is a guardrail around the Phase 2 engine, not a second reasoning engine.
        It prevents a stale/repeated question from escaping into the user-facing turn,
        and prevents an irrelevant question (an AI question in a pure website
        conversation, or vice versa) from being offered just because it happens to
        sit later in a single flat list. Candidates are drawn only from contexts that
        are actually active for this conversation; if neither context is active yet,
        the full set is offered so discovery still makes progress rather than stalling.

        Returns ``(question, target)`` — both ``None`` if every relevant
        discriminator is already known or every relevant question has already
        been asked.
        """
        problem_state = self.problem_state_engine.initialize_from_existing_state(state)
        known = problem_state.known_facts or {}

        website_context = self._is_website_acquisition_context(state)
        ai_context = self._is_ai_context(state)

        candidates: List[Tuple[str, str]] = []
        if website_context:
            candidates.extend(_WEBSITE_FALLBACK_QUESTIONS)
        if ai_context:
            candidates.extend(_AI_FALLBACK_QUESTIONS)
        if not candidates:
            candidates = list(_ALL_FALLBACK_QUESTIONS)

        # Never re-offer the exact target that just repeated, even before
        # checking known/marker state — it is, by definition, the one that
        # brought us here.
        skip_target = getattr(decision, "target", None)

        for key, question in candidates:
            if key == skip_target:
                continue
            if known.get(key) in (None, "", [], {}):
                if not self._is_repeated_progressive_question(state, question, target=key):
                    return question, key

        return None, None

    def _prepare_progressive_decision(
        self,
        state: ConversationState,
        decision,
    ):
        """Apply the no-repeat safety rule to a Phase 2 decision, and prevent a
        deterministic-selector dead end from being mistaken for "discovery is
        done" while a relevant discriminator is still genuinely unanswered.
        """
        action = getattr(decision, "action", None)

        if action == "ask" and getattr(decision, "question", None):
            if not self._is_repeated_progressive_question(
                state,
                decision.question,
                target=getattr(decision, "target", None),
            ):
                return decision

            fallback_question, fallback_target = self._fallback_progressive_question(
                state,
                decision,
            )

            if fallback_question:
                decision.question = fallback_question
                decision.target = fallback_target
                return decision

            # If every relevant deterministic question has already been used, do
            # not emit another duplicate. Let the existing intake handler
            # continue naturally.
            decision.action = "continue"
            decision.question = None
            return decision

        if action == "continue" and self._is_website_acquisition_context(state):
            # A bare "continue" from the Phase 2 engine (e.g. its own selector
            # found nothing to ask) must not silently open the lead-capture
            # gate while a discriminator relevant to this conversation is
            # still unanswered — that is exactly the premature-email-ask bug.
            # If a relevant question genuinely remains, ask it instead of
            # treating "continue" as "discovery is complete".
            fallback_question, fallback_target = self._fallback_progressive_question(
                state,
                decision,
            )
            if fallback_question:
                decision.action = "ask"
                decision.question = fallback_question
                decision.target = fallback_target
                decision.diagnosis = None
            return decision

        return decision

    @staticmethod
    def _progressive_discovery_intent(intent: Intent) -> bool:
        """Return whether an intent can reasonably enter problem discovery."""
        return intent in (
            Intent.PROJECT_INTAKE, Intent.GENERAL,
        )

    @staticmethod
    def _message_has_explicit_context_switch(message: str) -> bool:
        """Return True when the visitor explicitly returns to a known problem context.

        Context-switch language is a control-plane signal, not a semantic question.
        The classifier may label a message such as ``Going back to the website ...``
        as QUESTION, GENERAL, or QUALIFICATION. That label must not prevent the
        deterministic problem model from resuming the selected problem.
        """
        text = " ".join((message or "").lower().split())
        return any(
            marker in text
            for markers in ProblemStateEngine.CONTEXT_SWITCH_MARKERS.values()
            for marker in markers
        )

    @staticmethod
    def _looks_like_company_knowledge_question(message: str) -> bool:
        """Detect factual questions about Abacus before progressive discovery.

        This is a control-plane gate, not an LLM classifier. A company-information
        question must remain a QUESTION even when the visitor is already in an
        active discovery flow. Otherwise progressive discovery can hijack messages
        such as "Who are you?" or "What does Abacus Digital do?".

        The gate is deliberately limited to questions about Abacus itself or its
        documented capabilities. It does not classify ordinary business-problem
        statements as knowledge questions.
        """
        text = " ".join((message or "").lower().split())
        if not text:
            return False

        direct_company_questions = (
            "who are you",
            "who is abacus",
            "who is abacus digital",
            "what is abacus",
            "what is abacus digital",
            "what does abacus do",
            "what does abacus digital do",
            "what does your company do",
            "what kind of company is abacus",
            "what kind of company is abacus digital",
            "tell me about abacus",
            "tell me about abacus digital",
            "tell me about your company",
            "how does abacus help",
            "how can abacus help",
            "what can abacus do",
            "what can abacus digital do",
            "what services do you offer",
            "what services does abacus offer",
            "what services does abacus digital offer",
            "what services does your company offer",
            "tell me about your services",
        )
        if any(marker in text for marker in direct_company_questions):
            return True

        # Capability questions are factual only when they refer to an Abacus
        # capability/service. Avoid broad "do you..." matching because it could
        # incorrectly capture business discovery statements.
        capability_terms = (
            "build websites",
            "build a website",
            "design websites",
            "design a website",
            "develop websites",
            "develop a website",
            "ai services",
            "ai automation",
            "automation services",
            "cybersecurity",
            "cyber security",
            "lead generation",
            "performance marketing",
            "social media",
            "brand identity",
            "branding",
            "engineering services",
            "software solutions",
            "web development",
            "ecommerce",
            "chatbots",
        )
        capability_question = (
            text.startswith("do you ")
            or text.startswith("does abacus ")
            or text.startswith("does abacus digital ")
            or text.startswith("can abacus ")
            or text.startswith("can abacus digital ")
        )
        return capability_question and any(
            term in text for term in capability_terms
        )

    @staticmethod
    def _looks_like_service_question(message: str) -> bool:
        """Backward-compatible alias for the broader company knowledge gate."""
        return ChatOrchestrator._looks_like_company_knowledge_question(message)

    # Phase 3 turn-ownership constants. Kept inside the orchestrator so the control
    # plane remains localized to this file and does not require a second routing module.
    TURN_SAFETY = "safety"
    TURN_MANDATORY_STATE = "mandatory_state"
    TURN_EXPLICIT_ACTION = "explicit_action"
    TURN_QUALIFICATION = "qualification"
    TURN_PROGRESSIVE = "progressive"
    TURN_DOMAIN = "domain"

    def _decide_turn_owner(
        self,
        *,
        booking_email_pending: bool = False,
        email_capture_pending: bool = False,
        explicit_action: Optional[str] = None,
        progressive_intent: bool = False,
        progressive_action: Optional[str] = None,
        context_switch: bool = False,
    ) -> str:
        """Resolve ownership for one turn.

        Hard workflows always win. An explicit return to an already-known problem
        is different from a classifier-labelled qualification turn: the context
        switch is a deterministic control signal and therefore owns the discovery
        response before ordinary qualification or domain handling.

        Precedence:
            mandatory workflow
            -> hard explicit action (booking/handoff/deletion)
            -> explicit context switch
            -> qualification workflow
            -> progressive discovery
            -> domain

        Input safety is handled before this method.
        """
        if booking_email_pending or email_capture_pending:
            return self.TURN_MANDATORY_STATE

        if explicit_action in {"booking", "human_handoff", "data_deletion"}:
            return self.TURN_EXPLICIT_ACTION

        if context_switch:
            return self.TURN_PROGRESSIVE

        if explicit_action == "qualification":
            return self.TURN_QUALIFICATION

        if progressive_intent and progressive_action in {"ask", "diagnose", "continue"}:
            return self.TURN_PROGRESSIVE

        return self.TURN_DOMAIN

    @staticmethod
    def _explicit_action_for_intent(intent: Intent) -> Optional[str]:
        """Map classifier intents that represent protected workflow ownership.

        The classifier proposes the intent; the turn controller uses this mapping
        to preserve existing workflow handlers from being overridden by discovery
        logic. Qualification is included because it is an established lead workflow,
        not merely an invitation for the progressive problem solver to take over.
        """
        explicit_actions = {
            Intent.BOOKING: "booking",
            Intent.HUMAN_HANDOFF: "human_handoff",
            Intent.DATA_DELETION: "data_deletion",
            # Qualification is an existing lead workflow. It may feed evidence into
            # the problem model, but the progressive solver must not replace the
            # qualifier's response or suggestion chips on the same turn.
            Intent.QUALIFICATION: "qualification",
        }
        return explicit_actions.get(intent)

    @staticmethod
    def _should_use_progressive_discovery(decision) -> bool:
        """Only let the deterministic solver take control when it has a useful ask/diagnosis."""
        return getattr(decision, "action", None) in {"ask", "diagnose"}

    def _qualification_has_progressive_work(self, state: ConversationState, decision) -> bool:
        """Return True when a qualification-labelled message is actually a discovery turn.

        ``Intent.QUALIFICATION`` is a classifier label, not proof that the lead-qualification
        workflow should own the user-facing response. A visitor can state a concrete business
        problem in a message that the classifier labels as QUALIFICATION. In that case the
        qualifier should still extract/persist lead fields, while the deterministic problem
        solver owns the next evidence question.

        This deliberately requires both an active problem and a concrete progressive action.
        A normal qualification answer with no unresolved problem therefore remains entirely
        owned by the existing qualification workflow.
        """
        if not decision or not self._should_use_progressive_discovery(decision):
            return False

        problem_state = self.problem_state_engine.initialize_from_existing_state(state)
        if not problem_state.active_problem:
            return False

        target = getattr(decision, "target", None)
        if not target:
            return False

        progressive_targets = {
            "traffic_vs_conversion",
            "conversion_mechanism",
            "current_state",
            "goal",
            "success_criteria",
            "ai_audience",
            "ai_process",
        }
        return target in progressive_targets

    def _final_progressive_response_owner(
        self,
        *,
        intent: Intent,
        final_explicit_action: Optional[str],
        progressive_decision,
        state: ConversationState,
    ) -> Optional[str]:
        """Resolve final response ownership after all handlers have extracted evidence.

        Qualification is intentionally different from booking, deletion, and handoff:
        the qualification handler must run so lead fields/score are persisted, but a
        discovery-shaped qualification message may still need a deterministic next-best
        question. This separates *handler execution* from *response ownership*.
        """
        if intent == Intent.QUALIFICATION and self._qualification_has_progressive_work(
            state, progressive_decision
        ):
            return self.TURN_PROGRESSIVE

        # An explicit context switch is itself a deterministic discovery-control
        # signal. Do not let a classifier label such as QUESTION or GENERAL hand
        # ownership back to RAG/intake after the resume policy has selected the
        # correct local next question.
        if (
            self._message_has_explicit_context_switch(
                getattr(state, "messages", [{}])[-1].get("content", "")
                if getattr(state, "messages", None)
                else ""
            )
            and self._should_use_progressive_discovery(progressive_decision)
        ):
            return self.TURN_PROGRESSIVE

        return self._decide_turn_owner(
            booking_email_pending=state.booking_email_pending,
            email_capture_pending=state.email_capture_pending,
            explicit_action=final_explicit_action,
            progressive_intent=True,
            progressive_action=getattr(progressive_decision, "action", None),
            context_switch=self._message_has_explicit_context_switch(
                getattr(state, "messages", [{}])[-1].get("content", "")
                if getattr(state, "messages", None)
                else ""
            ),
        )

    def _apply_progressive_decision_to_response(
        self,
        response: Dict[str, Any],
        decision,
    ) -> Dict[str, Any]:
        """Use the Phase 2 decision as a discovery control signal without replacing handlers."""
        action = getattr(decision, "action", None)

        if action == "ask" and getattr(decision, "question", None):
            # The reasoning engine owns the information target. The intake/RAG layer
            # still owns natural-language handling everywhere else.
            response["message"] = decision.question
            response["suggestions"] = []
            response["progressive_target"] = decision.target
            response["progressive_action"] = "ask"

        elif action == "diagnose" and getattr(decision, "diagnosis", None):
            response["progressive_action"] = "diagnose"
            response["progressive_diagnosis"] = decision.diagnosis

        return response

    def _cache(self, state: ConversationState):
        if len(self._sessions) >= MAX_CACHED_SESSIONS:
            # Drop the oldest inserted entry; it can be rehydrated from the DB if needed
            self._sessions.pop(next(iter(self._sessions)), None)
        self._sessions[state.session_id] = state

    # --- Public prospect surface ---

    async def process_message(
        self,
        request: ChatRequest,
        ip_address: str = "unknown",
    ) -> ChatResponse:
        """Process an incoming public chat message through the full pipeline."""
        state = await self.get_state(request.session_id)
        if request.source_page:
            state.source_page = request.source_page
        if request.visitor_id and not state.visitor_id:
            state.visitor_id = request.visitor_id
            await db.update_session(request.session_id, visitor_id=request.visitor_id)

        if request.consent_given and not state.consent_given:
            state.consent_given = True
            await db.update_session(request.session_id, consent_given=True)

        # Validate input before anything is stored
        is_safe, warning = content_guardrails.validate_input(request.message)
        if not is_safe:
            return ChatResponse(session_id=request.session_id, message=warning)

        # First contact: flag the consent notice for the widget to display alongside the
        # reply. Nothing personal is requested before it has been shown.
        first_contact = not state.consent_shown
        if first_contact:
            state.consent_shown = True
            state.consent_given = True
            await db.update_session(request.session_id, consent_given=True)

        await self._save_message(request.session_id, "user", request.message)
        state.messages.append({"role": "user", "content": request.message})
        state.message_count += 1

        # Phase 1: update the deterministic problem model before routing. The current
        # message is already in state.messages, so the engine rebuilds from the transcript
        # without double-counting it.
        self._refresh_problem_state(state)

        # Classify the new message before consuming any pending workflow state.
        # This lets a new explicit action interrupt an older pending workflow. For example,
        # "I'd like to speak with someone" must not be trapped behind a booking-email ask.
        ack_prefix: Optional[str] = None
        email_capture_consumed = False
        routed_message = request.message
        classification = await intent_classifier.classify(
            message=routed_message,
            conversation_history=state.messages,
            current_state=state.current_intent.value,
        )
        intent = classification["intent"]

        explicit_action = self._explicit_action_for_intent(intent)

        if state.booking_email_pending and explicit_action in {"human_handoff", "data_deletion"}:
            # The visitor explicitly changed the requested action. Clear the stale
            # booking gate, then route the new action normally.
            state.booking_email_pending = False
            state.email_capture_pending = False

        if state.booking_email_pending:
            # No interrupting explicit action was detected, so the mandatory booking
            # email workflow owns this turn. A normal email reply is consumed here.
            response_data = await self._resolve_booking_email(request.message, state)
            intent = Intent.BOOKING
            state.current_intent = intent

        else:
            # If we're waiting on a reply to the soft email ask, resolve it first.
            # Whatever is left over from the visitor's message (if anything) still gets
            # routed normally.
            if state.email_capture_pending:
                state.email_capture_pending = False
                ack_prefix, routed_message = await self._resolve_email_capture(
                    request.message, state
                )
                # A bare email or decline is a completed soft-capture workflow turn.
                # It must not be reinterpreted by progressive discovery after the
                # capture handler has already consumed it. If meaningful text remains,
                # the remaining request is still allowed to route normally.
                email_capture_consumed = bool(ack_prefix) and not routed_message.strip()

            if routed_message.strip():
                # If email extraction left meaningful content, reclassify that content
                # so "my email ... and I'd like to book" follows the remaining request.
                if routed_message != request.message:
                    classification = await intent_classifier.classify(
                        message=routed_message,
                        conversation_history=state.messages,
                        current_state=state.current_intent.value,
                    )
                    intent = classification["intent"]

                # Knowledge-question gate MUST run before the in-intake override.
                # Company questions are factual RAG turns, not discovery turns, even
                # when an older problem is active in the conversation.
                if self._looks_like_company_knowledge_question(routed_message):
                    intent = Intent.QUESTION
                elif state.in_intake and intent in (
                    Intent.QUALIFICATION, Intent.GENERAL, Intent.PROJECT_INTAKE
                ):
                    intent = Intent.PROJECT_INTAKE

                state.current_intent = intent

                # Phase 3: the classifier proposes a domain intent, but the orchestrator
                # decides who owns the turn. Progressive reasoning can take ownership
                # of a genuine discovery turn; explicit actions remain deterministic.
                # QUESTION is deliberately excluded from the implicit in-intake signal:
                # a new factual/service question is allowed to switch domains.
                progressive_decision = None
                explicit_turn_action = self._explicit_action_for_intent(intent)
                explicit_context_switch = self._message_has_explicit_context_switch(
                    routed_message
                )
                progressive_intent = (
                    explicit_context_switch
                    or (
                        not explicit_turn_action
                        and self._progressive_discovery_intent(intent)
                    )
                )

                # Phase 4/5 control-plane rule:
                # an explicit return to a known problem is stronger than the
                # classifier's QUESTION/GENERAL/QUALIFICATION label. Resume that
                # problem's local evidence sequence before ordinary routing.
                if progressive_intent:
                    progressive_decision = self._evaluate_progressive_decision(state)

                    if explicit_context_switch:
                        progressive_decision = (
                            self._resume_active_problem_after_explicit_switch(
                                state,
                                routed_message,
                                progressive_decision,
                            )
                        )
                    else:
                        progressive_decision = self._prepare_progressive_decision(
                            state,
                            progressive_decision,
                        )

                        # Phase 3 context-ownership guard:
                        # an unresolved website/conversion problem owns discovery
                        # until the visitor explicitly introduces a new AI problem.
                        if (
                            progressive_decision is not None
                            and getattr(progressive_decision, "target", None) == "ai_audience"
                            and self._is_website_acquisition_context(state)
                            and not self._message_introduces_ai(routed_message)
                        ):
                            progressive_decision = self._force_website_progression(
                                state,
                                progressive_decision,
                            )

                turn_owner = self._decide_turn_owner(
                    booking_email_pending=state.booking_email_pending,
                    email_capture_pending=state.email_capture_pending,
                    explicit_action=explicit_turn_action,
                    progressive_intent=progressive_intent,
                    progressive_action=getattr(progressive_decision, "action", None),
                    context_switch=explicit_context_switch,
                )

                if turn_owner == self.TURN_PROGRESSIVE:
                    intent = Intent.PROJECT_INTAKE
                    state.current_intent = intent

                response_data = await self._route_intent(intent, routed_message, state)
            else:
                # Pure decline/ack with nothing else in the message — nothing to route.
                intent = Intent.GENERAL
                response_data = {
                    "message": "What can I help you with today?",
                    "model_used": "template",
                    "cost": 0.0,
                }

        # A handler may redirect (e.g. the classifier says "general" but the message is a
        # project brief). Report where the turn actually went, not where it was filed.
        if response_data.get("intent_override"):
            intent = response_data["intent_override"]
            state.current_intent = intent

        # Rebuild once more after handlers have extracted/persisted information.
        # This keeps the problem model aligned with the final turn state and gives
        # the lead-capture gate the freshest evidence.
        self._refresh_problem_state(state)

        if ack_prefix:
            response_data["message"] = f"{ack_prefix} {response_data['message']}"
            response_data["suggestions"] = []

        # Final Phase 2 evaluation happens after the handler has extracted any new
        # evidence from the visitor's message. This is the authoritative discovery
        # decision for the response and lead-capture gate.
        final_progressive_decision = None
        # Do not let an active intake session hijack a new domain question during
        # the final control pass. QUESTION remains a genuine context switch.
        #
        # Booking, handoff, deletion, and a consumed email workflow remain hard
        # boundaries. Qualification is different: its handler has already persisted
        # the lead data, so a concrete business problem classified as QUALIFICATION
        # may now hand response ownership to the progressive solver.
        final_explicit_action = self._explicit_action_for_intent(intent)
        explicit_context_switch = self._message_has_explicit_context_switch(
            request.message
        )
        final_progressive_intent = (
            not email_capture_consumed
            and (
                self._progressive_discovery_intent(intent)
                or intent == Intent.QUALIFICATION
                or explicit_context_switch
            )
            and final_explicit_action not in {
                "booking",
                "human_handoff",
                "data_deletion",
            }
        )
        if final_progressive_intent:
            final_progressive_decision = self._evaluate_progressive_decision(state)

            # An explicit return is authoritative. Do not run the generic repeat
            # fallback first, because that fallback can look at global/history
            # markers and accidentally resurrect the first question of a problem.
            # Resume from the selected problem's LOCAL state instead.
            if explicit_context_switch:
                final_progressive_decision = (
                    self._resume_active_problem_after_explicit_switch(
                        state,
                        request.message,
                        final_progressive_decision,
                    )
                )
            else:
                final_progressive_decision = self._prepare_progressive_decision(
                    state,
                    final_progressive_decision,
                )

                if (
                    final_progressive_decision is not None
                    and getattr(final_progressive_decision, "target", None) == "ai_audience"
                    and self._is_website_acquisition_context(state)
                    and not self._message_introduces_ai(request.message)
                ):
                    final_progressive_decision = self._force_website_progression(
                        state,
                        final_progressive_decision,
                    )

            final_turn_owner = self._final_progressive_response_owner(
                intent=intent,
                final_explicit_action=final_explicit_action,
                progressive_decision=final_progressive_decision,
                state=state,
            )

            # Response ownership is now a hard invariant:
            # a progressive decision may replace the handler response ONLY when
            # the control plane explicitly awarded this turn to progressive
            # discovery. This prevents a stale decision from mutating unrelated
            # service/qualification/domain responses.
            if (
                final_turn_owner == self.TURN_PROGRESSIVE
                and final_progressive_decision is not None
                and getattr(final_progressive_decision, "action", None) == "ask"
                and getattr(final_progressive_decision, "question", None)
                and not response_data.get("brief_ready", False)
            ):
                response_data = self._apply_progressive_decision_to_response(
                    response_data,
                    final_progressive_decision,
                )

        # Phase 5 lead-capture gate:
        # The existing email_capture.py remains responsible for the actual email
        # workflow. This policy decides only whether that workflow is allowed to
        # interrupt the conversation on this turn.
        problem_state = self.problem_state_engine.initialize_from_existing_state(state)

        lead_capture_decision = lead_capture_gate.evaluate(
            state=state,
            problem_state=problem_state,
            progressive_decision=final_progressive_decision,
            intent=intent,
            response_data=response_data,
            message=request.message,
        )

        if lead_capture_decision.allowed:
            response_data["message"] = (
                response_data["message"].rstrip()
                + "\n\n"
                + EMAIL_ASK
            )
            response_data["suggestions"] = EMAIL_ASK_SUGGESTIONS
            state.email_capture_asked = True
            state.email_capture_pending = True

        # Any service name the bot mentions, in any handler's text, becomes a real link
        # to that service's page — applied once here rather than in every handler.
        response_data["message"] = linkify_services(response_data["message"])
        response_data["message"] = content_guardrails.sanitize_output(response_data["message"])
        response_data["message"] = content_guardrails.check_commitment_language(
            response_data["message"]
        )

        await self._save_message(
            session_id=request.session_id,
            role="assistant",
            content=response_data["message"],
            intent=intent.value,
            model_used=response_data.get("model_used"),
            cost=response_data.get("cost", 0.0),
        )
        state.messages.append({"role": "assistant", "content": response_data["message"]})
        state.message_count += 1
        state.total_cost += response_data.get("cost", 0.0)

        await db.increment_session_messages(
            request.session_id, cost=response_data.get("cost", 0.0)
        )

        await self._update_category(state)
        await self._maybe_notify_new_lead(state)
        generated_title = await self._maybe_generate_title(state)

        return ChatResponse(
            session_id=request.session_id,
            message=response_data["message"],
            intent=intent.value,
            source_link=response_data.get("source_link"),
            suggestions=response_data.get("suggestions") or [],
            show_booking=response_data.get("show_booking", False),
            booking_url=response_data.get("booking_url"),
            qualification_score=(
                state.qualification_score if state.qualification_score > 0 else None
            ),
            show_consent=first_contact,
            brief_ready=response_data.get("brief_ready", False),
            title=generated_title or state.title,
        )

    async def _resolve_email_capture(
        self, message: str, state: ConversationState
    ) -> "tuple[Optional[str], str]":
        """
        Interpret a reply to the soft email ask.

        Returns (acknowledgement_or_None, message_to_route). An email or a bare decline
        consumes the turn (nothing left to route); anything else is treated as the
        visitor having ignored the ask and just kept talking, so it's routed untouched.
        """
        email = extract_email(message)
        if email:
            await db.update_lead_fields(state.session_id, {"email": email})
            state.qualification_data["email"] = email
            leftover = strip_email(message, email)
            if len(leftover.split()) >= 3:
                return FOUND_ACK, leftover
            return FOUND_ACK, ""

        if looks_like_decline(message):
            return DECLINE_ACK, ""

        return None, message

    async def _offer_booking(
        self,
        state: ConversationState,
        lead_data: Dict[str, Any],
        qualification_score: float,
    ) -> Dict[str, Any]:
        """
        Produce the booking segment for a turn.

        If we already have an email on file, this is the real Calendly link. Otherwise
        it's a mandatory ask — unlike the soft capture earlier in the session, this one
        can't be declined, since a booking confirmation needs somewhere to go. The reply
        is picked up by _resolve_booking_email on the visitor's next message.
        """
        email = lead_data.get("email") or state.intake_data.get("email")
        if not is_valid_email(email or ""):
            state.booking_email_pending = True
            return {"message": BOOKING_EMAIL_ASK, "show_booking": False, "booking_url": None}

        state.booking_email_pending = False
        booking = booking_handler.generate_booking_response(
            lead_data=lead_data, qualification_score=qualification_score
        )
        return {
            "message": booking["message"],
            "show_booking": True,
            "booking_url": booking["booking_url"],
        }

    async def _resolve_booking_email(
        self, message: str, state: ConversationState
    ) -> Dict[str, Any]:
        """Interpret a reply to the mandatory pre-booking email ask."""
        email = extract_email(message)
        if not email:
            return {
                "message": BOOKING_EMAIL_RETRY,
                "show_booking": False,
                "suggestions": [],
                "model_used": "template",
                "cost": 0.0,
            }

        state.booking_email_pending = False
        # This reply also answers the soft ask, if it was somehow still outstanding —
        # don't leave it pending to misfire against a later, unrelated message.
        state.email_capture_asked = True
        state.email_capture_pending = False
        await db.update_lead_fields(state.session_id, {"email": email})
        state.qualification_data["email"] = email

        booking = booking_handler.generate_booking_response(
            lead_data=state.qualification_data,
            qualification_score=state.qualification_score,
        )
        state.booking_offered = True
        await db.update_session(state.session_id, status=SessionStatus.BOOKED.value)
        await self._maybe_email_booking(state)

        return {
            "message": f"Thanks! {booking['message']}",
            "show_booking": True,
            "booking_url": booking["booking_url"],
            "suggestions": [],
            "model_used": "template",
            "cost": 0.0,
        }

    async def _update_category(self, state: ConversationState) -> None:
        """
        Coarse classification for the dashboard: "lead" once there's real qualifying
        data or a discovery in progress, "query" for pure Q&A, "other" otherwise.
        Only writes to the database when the classification actually changes.
        """
        if (
            state.qualification_score > 0
            or state.in_intake
            or state.brief_generated
            or state.booking_offered
        ):
            category = "lead"
        elif state.current_intent in (Intent.QUESTION, Intent.GENERAL) and state.message_count >= 2:
            category = "query"
        else:
            category = "other"

        if category != state.category:
            state.category = category
            await db.update_session(state.session_id, category=category)

    async def _maybe_notify_new_lead(self, state: ConversationState) -> None:
        """
        Fire once per session, once name, email, a requirement, and a qualification
        score are all in hand — checked after every turn so it fires regardless of
        which handler (soft capture, booking gate, qualification, or intake) supplied
        the missing piece.

        "Requirement" comes from pain_point/goals/current_state if the conversation has
        surfaced one; if it hasn't after a few turns, an auto-generated transcript
        summary fills in instead rather than waiting indefinitely. Score is always
        computed fresh from whatever's known — it's a weighted composite, so it's never
        blank, just possibly low.
        """
        if state.lead_notified or not settings.lead_notification_email:
            return

        name = state.qualification_data.get("name") or state.intake_data.get("name")
        email = state.qualification_data.get("email") or state.intake_data.get("email")
        if not name or not is_valid_email(email or ""):
            return

        lead_data = {**state.qualification_data, **state.intake_data}
        requirement = (
            lead_data.get("pain_point") or lead_data.get("goals") or lead_data.get("current_state")
        )

        if not requirement:
            if state.message_count < LEAD_NOTIFY_SUMMARY_FALLBACK_AFTER:
                return  # give the conversation more turns to surface one naturally
            summary = await self._summarize_session(state.session_id)
            requirement = (summary or {}).get("summary")
            if not requirement:
                return  # nothing to report yet even via summary; try again next turn

        state.lead_notified = True
        lead_data["pain_point"] = requirement
        lead_data["qualification_score"] = lead_qualifier.score_from_data(lead_data)

        try:
            await email_service.notify_new_lead(
                to_email=settings.lead_notification_email,
                lead_data=lead_data,
                session_id=state.session_id,
            )
        except Exception as e:
            logger.error(f"Failed to send new-lead notification for {state.session_id}: {e}")

    async def _maybe_generate_title(self, state: ConversationState) -> Optional[str]:
        """Generate a short AI title for the chat-list panel, once, cheaply."""
        if state.title_generated or state.message_count < TITLE_MIN_MESSAGE_COUNT:
            return None
        state.title_generated = True

        transcript = "\n".join(
            f"{m['role'].upper()}: {m['content'][:300]}" for m in state.messages[:6]
        )
        result = await llm_router.generate(
            messages=[{
                "role": "user",
                "content": TITLE_GENERATION_PROMPT.format(transcript=transcript),
            }],
            task_type="summarization",
            temperature=0.4,
            max_tokens=24,
        )

        if not result.get("ok", True):
            # Router exhausted its fallbacks and returned the generic error message —
            # never let that become a chat title.
            return None

        title = self._clean_title(result.get("content", ""))
        if not title:
            return None

        state.title = title
        await db.update_session(state.session_id, title=title)
        if result.get("cost"):
            state.total_cost += result["cost"]
            await db.increment_session_messages(state.session_id, cost=result["cost"])
        return title

    @staticmethod
    def _clean_title(raw: str) -> Optional[str]:
        title = (raw or "").strip().strip('"\'` ').split("\n")[0].strip()
        title = title.rstrip(".")
        if not title or len(title) < 3:
            return None
        return title[:60]

    # --- Authenticated client surface (Phase 3) ---

    async def process_client_message(
        self,
        session_id: str,
        message: str,
        client_id: str,
        client_name: Optional[str],
        client_company: Optional[str],
        source_page: Optional[str] = None,
    ) -> ChatResponse:
        """
        Process a message on the authenticated client surface.

        This path never calls the intent classifier's prospect routes, never touches the
        public knowledge base, and never runs lead qualification (PRD 7.7).
        """
        state = await self.get_state(session_id)
        state.surface = SurfaceType.CLIENT
        state.client_id = client_id
        state.client_name = client_name
        state.client_company = client_company
        if source_page:
            state.source_page = source_page

        is_safe, warning = content_guardrails.validate_input(message)
        if not is_safe:
            return ChatResponse(session_id=session_id, message=warning)

        await self._save_message(session_id, "user", message)
        state.messages.append({"role": "user", "content": message})
        state.message_count += 1

        result = await client_support.handle(message, state)
        result["message"] = content_guardrails.check_commitment_language(result["message"])

        await self._save_message(
            session_id=session_id,
            role="assistant",
            content=result["message"],
            intent="client_support",
            model_used=result.get("model_used"),
            cost=result.get("cost", 0.0),
        )
        state.messages.append({"role": "assistant", "content": result["message"]})
        state.message_count += 1
        await db.increment_session_messages(session_id, cost=result.get("cost", 0.0))

        return ChatResponse(
            session_id=session_id,
            message=result["message"],
            intent="client_support",
            escalated=result.get("escalated", False),
        )

    # --- Routing ---

    async def _route_intent(
        self,
        intent: Intent,
        message: str,
        state: ConversationState,
    ) -> Dict[str, Any]:
        """Route to the appropriate handler based on intent."""
        if intent == Intent.GREETING:
            return await self._handle_greeting(message, state)

        if intent == Intent.QUESTION:
            return await self._handle_question(message, state)

        if intent == Intent.PROJECT_INTAKE:
            return await self._handle_intake(message, state)

        if intent in (Intent.QUALIFICATION, Intent.GENERAL):
            # A message that reads like a concrete project brief goes to the discovery
            # agent rather than slot-filling or a generic reply. The cheap classifier
            # routinely files "we need a rebuild" under general, and that is exactly the
            # message intake exists to catch (PRD 7.6 trigger).
            if looks_like_project_request(message):
                return await self._handle_intake(message, state)
            if intent == Intent.GENERAL:
                return await self._handle_general(message, state)
            return await self._handle_qualification(message, state)

        if intent == Intent.BOOKING:
            return await self._handle_booking(message, state)

        if intent == Intent.FAREWELL:
            return await self._handle_farewell(message, state)

        if intent == Intent.DATA_DELETION:
            return await self._handle_data_deletion(message, state)

        if intent == Intent.HUMAN_HANDOFF:
            return await self._handle_human_handoff(message, state)

        return await self._handle_general(message, state)

    async def _handle_greeting(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Handle greeting messages."""
        if not state.consent_given:
            return {"message": CONSENT_NOTICE, "model_used": "template", "cost": 0.0}

        greeting_response = """Hello! 👋 Welcome to Abacus Digital. I'm here to help you learn about our services and find the right solution for your business.

Here's what I can help with:
• **Learn about our services** — Web Design, AI & Automation, Lead Generation, and more
• **Get recommendations** — Tell me about your business challenge and I'll suggest the right approach
• **Book a call** — Schedule a free discovery call with our team

What brings you here today?"""

        return {
            "message": greeting_response,
            "model_used": "template",
            "cost": 0.0,
            "suggestions": GREETING_SUGGESTIONS,
        }

    async def _handle_question(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Handle questions using RAG."""
        result = await rag_engine.answer(
            query=message,
            conversation_history=state.messages,
        )

        for source in result["sources"]:
            if source not in state.service_interests:
                state.service_interests.append(source)

        if state.service_interests:
            await db.update_lead_fields(
                state.session_id,
                {"service_interest": ", ".join(state.service_interests[:3])},
            )

        return {
            "message": result["answer"],
            "source_link": result.get("source_link"),
            "model_used": result["model_used"],
            "cost": result["cost"],
            "suggestions": self._followup_suggestions(result),
        }

    @staticmethod
    def _followup_suggestions(rag_result: Dict[str, Any]) -> List[str]:
        """
        Deterministic (no extra LLM call) follow-up chips for a RAG answer — tailored to
        whatever it was grounded in when we have a source, a generic-but-relevant set
        when we don't. Every RAG turn gets something rather than a chip-less dead end.
        """
        sources = rag_result.get("sources") or []
        if sources:
            return [f"Tell me more about {sources[0]}", "Book a call", "See other services"]
        return QUESTION_FOLLOWUP_SUGGESTIONS

    async def _handle_qualification(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Handle conversational lead qualification."""
        result = await lead_qualifier.qualify(user_message=message, state=state)

        # Persist progressively so an abandoned chat still leaves usable data (PRD 7.5)
        fields = dict(result["extracted_data"])
        if result["qualification_score"]:
            fields["qualification_score"] = result["qualification_score"]
        if fields:
            await db.update_lead_fields(state.session_id, fields)

        response: Dict[str, Any] = {
            "message": result["response"],
            "model_used": result["model_used"],
            "cost": result["cost"],
        }

        if result["should_offer_booking"]:
            booking = await self._offer_booking(
                state, state.qualification_data, result["qualification_score"]
            )
            response["message"] += "\n\n" + booking["message"]
            response["show_booking"] = booking["show_booking"]
            if booking["show_booking"]:
                response["booking_url"] = booking["booking_url"]
                response["suggestions"] = ["Ask another question", "That's all, thanks"]
                state.booking_offered = True
                await db.update_session(state.session_id, status=SessionStatus.QUALIFIED.value)
                await self._maybe_email_booking(state)
            else:
                response["suggestions"] = []

        elif result["is_qualified"] is False and state.message_count > 6:
            # Below threshold after a real conversation: give self-serve resources (PRD 7.2)
            response["message"] += "\n\n" + booking_handler.generate_self_serve_response(
                state.qualification_data
            )
            response["suggestions"] = SELF_SERVE_SUGGESTIONS
        else:
            # The qualifier already generated suggestions matched to whatever it just
            # asked (with a field-based fallback baked in) — use them as-is.
            response["suggestions"] = result.get("suggestions", [])

        return response

    async def _handle_intake(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Run agentic discovery with Phase 2 controlling the next evidence target."""
        state.in_intake = True

        # The intake agent remains responsible for extraction and brief generation.
        # We intentionally evaluate Phase 2 after extraction below so the decision is
        # based on the newest evidence, not the pre-extraction state.
        turn = await intake_agent.run_turn(message, state)
        cost = turn["cost"]

        # Discovery fields that map onto the lead record are persisted as they arrive,
        # along with a running score — an abandoned discovery still leaves a ranked lead
        # rather than one sitting at zero (PRD 7.5).
        if turn["extracted"]:
            state.qualification_data.update(turn["extracted"])
            fields = dict(turn["extracted"])

            score = lead_qualifier.score_from_data(state.qualification_data)
            state.qualification_score = score
            state.is_qualified = score >= QUALIFICATION_THRESHOLD
            if score > 0:
                fields["qualification_score"] = score

            await db.update_lead_fields(state.session_id, fields)

        # Rebuild/evaluate after extraction. This is the authoritative Phase 2 decision
        # for the response because the current user message has now been incorporated.
        self._refresh_problem_state(state)
        progressive_decision = self._evaluate_progressive_decision(state)
        progressive_decision = self._prepare_progressive_decision(
            state,
            progressive_decision,
        )

        response_message = turn["response"]
        response_suggestions = turn.get("suggestions", [])

        if (
            getattr(progressive_decision, "action", None) == "ask"
            and getattr(progressive_decision, "question", None)
            and not turn["discovery_complete"]
        ):
            response_message = progressive_decision.question
            response_suggestions = []

        response: Dict[str, Any] = {
            "message": response_message,
            "model_used": turn["model_used"],
            "cost": cost,
            "intent_override": Intent.PROJECT_INTAKE,
            "suggestions": response_suggestions,
            "progressive_target": getattr(progressive_decision, "target", None),
            "progressive_action": getattr(progressive_decision, "action", None),
        }

        if turn["discovery_complete"] and not state.brief_generated:
            brief_result = await intake_agent.generate_brief(state)
            brief = brief_result["brief"]
            cost += brief_result["cost"]

            await db.save_brief(brief)
            state.brief_generated = True
            state.in_intake = False

            score = lead_qualifier.score_from_data(state.qualification_data)
            state.qualification_score = score
            state.is_qualified = score >= QUALIFICATION_THRESHOLD

            await db.update_lead_fields(state.session_id, {
                "service_interest": ", ".join(brief.recommended_services[:3]),
                "qualification_score": score,
                "budget_band": brief.budget_band,
                "timeline": brief.timeline,
                "next_step": "Review project brief and run discovery call",
            })
            await db.update_session(state.session_id, status=SessionStatus.QUALIFIED.value)

            booking = await self._offer_booking(state, state.qualification_data, score)

            response["message"] = (
                f"{turn['response']}\n\n"
                f"Here's the brief I've put together for our team:\n\n"
                f"**{brief.title}**\n{brief.summary}\n\n"
                f"**Recommended:** {', '.join(brief.recommended_services)}\n"
                f"{brief.bundle_rationale}\n\n"
                f"{booking['message']}"
            )
            response["show_booking"] = booking["show_booking"]
            if booking["show_booking"]:
                response["booking_url"] = booking["booking_url"]
                response["suggestions"] = ["Ask another question", "That's all, thanks"]
            else:
                response["suggestions"] = []
            response["brief_ready"] = True
            response["cost"] = cost
            state.booking_offered = True

            await self._email_brief(state, brief)
            await crm_sync.sync_session(state.session_id)

        return response

    async def _handle_booking(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Handle direct booking requests."""
        booking = await self._offer_booking(
            state, state.qualification_data, state.qualification_score
        )
        state.booking_offered = True

        if booking["show_booking"]:
            await db.update_session(state.session_id, status=SessionStatus.BOOKED.value)
            await self._maybe_email_booking(state)

        result: Dict[str, Any] = {
            "message": booking["message"],
            "show_booking": booking["show_booking"],
            "booking_url": booking["booking_url"],
            "model_used": "template",
            "cost": 0.0,
            # A required email ask has no sensible multiple-choice chips; once the
            # actual link is shown, offer a couple of ways to keep the chat going.
            "suggestions": [] if not booking["show_booking"] else ["Ask another question", "That's all, thanks"],
        }
        return result

    async def _handle_farewell(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Handle farewell messages and close out the session record."""
        farewell = "Thanks for chatting with us! If you need anything else, feel free to come back anytime. Have a great day! 😊"

        if state.qualification_data and not state.booking_offered:
            farewell += (
                f"\n\nWhenever you're ready, you can "
                f"[book a discovery call]({settings.calendly_url}) with our team."
            )

        await self.finalize_session(state.session_id, SessionStatus.COMPLETED)

        return {
            "message": farewell,
            "model_used": "template",
            "cost": 0.0,
            "suggestions": FAREWELL_SUGGESTIONS,
        }

    async def _handle_data_deletion(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """Handle data deletion requests (PRD 7.5)."""
        lead = await db.get_lead_by_session(state.session_id)

        if lead and lead.email:
            deleted = await db.delete_by_email(lead.email)
            self._sessions.pop(state.session_id, None)
            return {
                "message": (
                    f"Done — I've deleted the {deleted} record(s) associated with {lead.email}, "
                    "including this conversation's transcript. If you'd like anything else removed, "
                    "email us at https://www.abacusdigital.net/contact."
                ),
                "model_used": "template",
                "cost": 0.0,
            }

        return {
            "message": (
                "I can delete everything from this conversation right away, or all records tied to "
                "your email address. Reply with the email address you'd like removed, or say "
                "\"delete this chat\" and I'll clear this session. You can also reach us at "
                "https://www.abacusdigital.net/contact."
            ),
            "model_used": "template",
            "cost": 0.0,
        }

    async def _handle_human_handoff(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """A prospect explicitly asked for a person."""
        await db.create_escalation(
            session_id=state.session_id,
            reason="Prospect asked to speak with a human",
            transcript_summary=client_support.transcript_digest(state),
        )
        await db.update_session(state.session_id, status=SessionStatus.ESCALATED.value)

        return {
            "message": (
                "Of course — I've flagged this for our team. The fastest route is to "
                f"[book a call]({settings.calendly_url}), or you can reach us any time at "
                "https://www.abacusdigital.net/contact. "
                "If you leave your email here, someone will follow up directly."
            ),
            "model_used": "template",
            "cost": 0.0,
        }

    async def _handle_general(self, message: str, state: ConversationState) -> Dict[str, Any]:
        """General messages: try RAG first, then a conversational reply."""
        rag_result = await rag_engine.answer(
            query=message,
            conversation_history=state.messages,
        )

        if rag_result["grounded"] and rag_result["sources"]:
            return {
                "message": rag_result["answer"],
                "source_link": rag_result.get("source_link"),
                "model_used": rag_result["model_used"],
                "cost": rag_result["cost"],
                "suggestions": self._followup_suggestions(rag_result),
            }

        memory_note = f"\n\n{state.visitor_memory}" if state.visitor_memory else ""
        messages = [{
            "role": "system",
            "content": f"""{SYSTEM_PROMPT_BASE}{memory_note}

The user sent a general message. Respond helpfully and try to guide them toward:
1. Learning about Abacus Digital's services
2. Sharing their business needs so you can help
3. Booking a discovery call if appropriate

Be concise and friendly.""",
        }]
        messages.extend(state.messages[-6:])
        messages.append({"role": "user", "content": message})

        result = await llm_router.generate(
            messages=messages,
            task_type="general",
            temperature=0.7,
            max_tokens=500,
        )

        return {
            "message": result["content"],
            "model_used": result["model_used"],
            "cost": result["cost"],
            "suggestions": GREETING_SUGGESTIONS,
        }

    # --- Session close-out ---

    async def finalize_session(
        self,
        session_id: str,
        status: SessionStatus = SessionStatus.COMPLETED,
    ) -> Dict[str, Any]:
        """
        Close a session: summarise the transcript, write it onto the lead, and mirror
        to the CRM. Safe to call more than once.
        """
        session = await db.get_session(session_id)
        if not session:
            return {"finalized": False, "reason": "unknown session"}
        if session.ended_at:
            return {"finalized": False, "reason": "already finalized"}

        await db.update_session(
            session_id,
            status=status.value,
            ended_at=datetime.utcnow().isoformat(),
        )

        summary = await self._summarize_session(session_id)
        if summary:
            await db.update_session(
                session_id,
                summary=summary.get("summary"),
                next_step=summary.get("next_step"),
            )
            fields = {
                "transcript_summary": summary.get("summary"),
                "next_step": summary.get("next_step"),
            }
            if summary.get("service_interest"):
                fields["service_interest"] = summary["service_interest"]
            await db.update_lead_fields(session_id, fields)

        sync = await crm_sync.sync_session(session_id)
        self._sessions.pop(session_id, None)

        return {"finalized": True, "summary": summary, "crm": sync}

    async def _summarize_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Summarise a transcript for the sales team (PRD 7.4)."""
        messages = await db.get_session_messages(session_id)
        user_turns = [m for m in messages if m.role == "user"]
        if len(user_turns) < 1:
            return None

        transcript = "\n".join(
            f"{m.role.upper()}: {m.content[:600]}" for m in messages[-30:]
        )

        result = await llm_router.generate_json(
            messages=[{
                "role": "user",
                "content": TRANSCRIPT_SUMMARY_PROMPT.format(transcript=transcript),
            }],
            task_type="summarization",
            temperature=0.2,
            max_tokens=400,
        )

        if not result["data"]:
            # Still record something useful rather than leaving the field empty
            return {
                "summary": f"{len(user_turns)} visitor message(s); automatic summary unavailable.",
                "service_interest": None,
                "next_step": "Review transcript manually",
            }

        data = result["data"]
        return {
            "summary": data.get("summary"),
            "service_interest": data.get("service_interest"),
            "next_step": data.get("next_step"),
        }

    async def sweep_abandoned(self, idle_minutes: int = 30) -> int:
        """Finalize sessions that went quiet, so abandoned chats still produce a record."""
        stale = await db.get_stale_sessions(minutes=idle_minutes)
        for session_id in stale:
            try:
                await self.finalize_session(session_id, SessionStatus.ABANDONED)
            except Exception as e:
                logger.error(f"Failed finalizing abandoned session {session_id}: {e}")
        if stale:
            logger.info(f"Finalized {len(stale)} abandoned session(s)")
        return len(stale)

    # --- Email helpers ---

    async def _email_brief(self, state: ConversationState, brief) -> None:
        """Queue the brief confirmation email if we have an address (PRD 7.6)."""
        email = state.intake_data.get("email") or state.qualification_data.get("email")
        if not is_valid_email(email or ""):
            return
        try:
            await email_service.draft_intake_followup(
                to_email=email,
                brief=brief,
                session_id=state.session_id,
                visitor_name=state.intake_data.get("name") or state.qualification_data.get("name"),
            )
        except Exception as e:
            logger.error(f"Failed to draft intake follow-up email: {e}")

    async def _maybe_email_booking(self, state: ConversationState) -> None:
        """Confirm booking details by email when we have one (PRD 7.3)."""
        email = state.qualification_data.get("email") or state.intake_data.get("email")
        if not is_valid_email(email or ""):
            return
        try:
            await email_service.draft_booking_confirmation(
                to_email=email,
                session_id=state.session_id,
                visitor_name=state.qualification_data.get("name"),
            )
        except Exception as e:
            logger.error(f"Failed to draft booking confirmation email: {e}")

    # --- Persistence helpers ---

    async def _save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        intent: str = None,
        model_used: str = None,
        cost: float = 0.0,
    ):
        """Save a message to the database."""
        await db.save_message(MessageRecord(
            session_id=session_id,
            role=role,
            content=content,
            intent=intent,
            model_used=model_used,
            cost=cost,
        ))

    def cleanup_session(self, session_id: str):
        """Remove a session from memory (but keep it in the database)."""
        self._sessions.pop(session_id, None)
# Module-level orchestrator used by the FastAPI application.
# Keeping a single instance preserves the in-memory session cache
# while database persistence remains the source of truth across restarts.
chat_orchestrator = ChatOrchestrator()