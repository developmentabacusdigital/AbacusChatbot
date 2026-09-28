"""
Abacus Digital Chatbot - Agentic Intake (PRD Phase 2 / 7.6)

Runs a multi-turn structured discovery conversation, reasons over the nine service
lines to recommend a fit (including bundles), and emits a ProjectBrief that is stored
as the system of record and optionally emailed to the visitor for confirmation.

Phase 1 enhancement:
- Uses the deterministic ProblemStateEngine to choose the next discovery target.
- The LLM still handles conversational phrasing and extraction.
- Existing RAG, service matching, brief generation, normalization, and fallbacks remain.

VOICE CONTRACT (enforced everywhere in this file):
- We ARE Abacus Digital. We speak as "we", "us", and "our".
- We never refer to Abacus Digital in the third person.

LINK CONTRACT:
- Any URL emitted by this module comes from the LINK map in config.py.
- Bare URLs are forbidden.

AI-FIRST PRINCIPLE:
- The deterministic problem model proposes the *next useful question*.
- The LLM owns the conversation. Its reply stands unless it genuinely missed the
  target, in which case the deterministic fallback is used. This prevents arbitrary
  replies on a context change: a good LLM reply on a new topic survives.
"""

import logging
from typing import Dict, Any, List, Optional

from .config import (
    INTAKE_SYSTEM_PROMPT, BRIEF_GENERATION_PROMPT, SERVICE_MATCHING_PROMPT,
    LINK, OFFICIAL_SERVICE_LINES,
)
from .knowledge_base import (
    get_service_catalog_text, get_bundling_logic_text, get_service_line_names,
)
from .llm_router import llm_router
from .rag_engine import rag_engine
from .models import ConversationState, ProjectBrief
from .normalize import normalize_fields, normalize_budget, normalize_timeline
from .problem_state import ProblemState, ProblemStateEngine
from .suggestions import clean_suggestions, suggestions_for_field

logger = logging.getLogger(__name__)

DISCOVERY_FIELDS = {
    "goals": "What business outcome are they trying to achieve?",
    "current_state": "What exists today — current site, stack, or process?",
    "budget_band": "Roughly what budget band are they working with?",
    "timeline": "When do they need this live?",
    "constraints": "Any technical, organisational, or compliance constraints?",
    "success_criteria": "How will they judge whether it worked?",
    "email": "Contact email so our team can follow up",
}

REQUIRED_FOR_BRIEF = ("goals", "current_state", "budget_band", "timeline")

INTAKE_TRIGGER_PHRASES = (
    "i need", "we need", "looking for", "looking to", "we want", "i want",
    "our website", "my website", "rebuild", "redesign", "automate", "project",
    "quote", "proposal", "scope", "help us", "help me with",
)

# ---------------------------------------------------------------------------
# Deterministic target fallbacks — every string is written in our voice.
#
# When the deterministic control block names a target, the LLM's response
# should address it. If it drifts, the corresponding line below is used
# instead. Every question reads as something a human on our team would say,
# not a form field.
# ---------------------------------------------------------------------------

TARGET_QUESTION_FALLBACKS = {
    "traffic_vs_conversion": (
        "When you say you're not getting enough customers online, "
        "is the bigger issue getting enough people to the site, or "
        "getting the visitors you already have to actually reach out or buy?"
    ),
    "conversion_mechanism": (
        "When someone lands on your site, what usually happens next — "
        "do they reach out, request a quote, call, or mostly leave?"
    ),
    "current_state": (
        "What do you have in place today, and what's working or not working?"
    ),
    "goal": (
        "What's the main business outcome you're hoping to improve?"
    ),
    "priority": (
        "Of the problems you've mentioned, which one is having the biggest "
        "impact right now?"
    ),
    "ai_audience": (
        "When you say you want AI, is it mainly for your customers, for your "
        "internal team, or both?"
    ),
    "ai_process": (
        "What part of that customer or internal process would you want AI "
        "to handle or improve?"
    ),
    "budget_strategy": (
        "You mentioned budget is a consideration. Should we focus on the "
        "smallest useful first phase, or are you trying to define the full "
        "project scope up front?"
    ),
    "timeline": (
        "How quickly do you need the first useful version or result?"
    ),
}


def looks_like_project_request(message: str) -> bool:
    """Cheap pre-check for whether a message describes a concrete project need."""
    lowered = message.lower()
    if len(lowered.split()) < 4:
        return False
    return any(phrase in lowered for phrase in INTAKE_TRIGGER_PHRASES)


class IntakeAgent:
    """Structured discovery agent for inbound project requests."""

    def __init__(self) -> None:
        self.problem_state_engine = ProblemStateEngine()

    def _problem_state(self, state: ConversationState, user_message: str = "") -> ProblemState:
        """
        Rebuild the deterministic problem model from the current transcript/state.

        This intentionally avoids making ProblemState a second source of truth.
        ConversationState/intake_data remain the persisted system state for now.
        """
        return self.problem_state_engine.initialize_from_existing_state(
            state,
            message=user_message or None,
        )

    def _next_discovery_target(
        self,
        state: ConversationState,
        user_message: str = "",
    ) -> Optional[str]:
        """Return the deterministic next high-value discovery target."""
        problem_state = self._problem_state(state, user_message)
        return self.problem_state_engine.next_question(problem_state)

    def next_missing_field(self, intake_data: Dict[str, Any]) -> Optional[str]:
        field_aliases = {
            "goals": ("goals",),
            "current_state": ("current_state",),
            "budget_band": ("budget_band", "budget"),
            "timeline": ("timeline",),
        }

        discovery_order = (
            "goals",
            "current_state",
            "budget_band",
            "timeline",
        )

        for field in discovery_order:
            if not any(
                intake_data.get(alias) not in (None, "", [], {})
                for alias in field_aliases[field]
            ):
                return field

        return None

    def _discovery_guidance(
        self,
        state: ConversationState,
        user_message: str = "",
    ) -> str:
        """
        Build control guidance for the LLM.

        The guidance tells the model what the deterministic layer considers
        the next high-value target. It also explicitly authorises the model
        to deviate when the visitor's latest message doesn't fit the target —
        a topic change, an unrelated question, or a fresh problem must be
        answered in the visitor's own terms first. That authorisation is what
        prevents an arbitrary reply on a context change.
        """
        problem_state = self._problem_state(state, user_message)
        target = self.problem_state_engine.next_question(problem_state)

        lines = [
            "DETERMINISTIC DISCOVERY CONTROL:",
            f"- Active problem: {problem_state.active_problem or 'not yet identified'}",
            f"- Known facts: {self._format_problem_facts(problem_state)}",
            f"- Unknowns: {', '.join(problem_state.unknowns) if problem_state.unknowns else 'none'}",
            f"- Diagnosis: {problem_state.diagnosis or 'not established'}",
            f"- Next high-value target: {target or 'no specific target'}",
        ]

        # A greenfield project has its own target vocabulary. Spell it out so
        # the LLM doesn't fall back to the generic acquisition/conversion phrasing.
        if problem_state.active_problem == "website_project":
            lines.append(
                "- Context: This is a NEW WEBSITE PROJECT. The visitor is "
                "commissioning a website, not diagnosing an existing one. "
                "Do NOT ask whether the issue is traffic vs conversion."
            )

        if target:
            lines.append(
                "- Guidance: The next high-value target above is a suggestion, "
                "not a script. If the visitor just changed topic, asked an "
                "unrelated question, or said something that doesn't fit the "
                "target, respond to what they actually said first, in your own "
                "words, and only then return to the target if it fits naturally. "
                "Your judgement about what the visitor needs right now takes "
                "precedence over the target when the two conflict."
            )

        return "\n".join(lines)

    @staticmethod
    def _format_problem_facts(problem_state: ProblemState) -> str:
        facts: List[str] = []
        for key, value in problem_state.known_facts.items():
            if value not in (None, "", [], {}):
                facts.append(f"{key}={value}")
        return "; ".join(facts) if facts else "none"

    async def run_turn(
        self,
        user_message: str,
        state: ConversationState,
    ) -> Dict[str, Any]:
        """
        Advance the discovery conversation by one turn.

        The deterministic problem model proposes the next discovery target.
        The LLM owns natural-language response generation and field extraction.
        The LLM's own reply is kept unless it drifted from the target, in
        which case the deterministic fallback is used — AI-first with a
        deterministic safety net.

        Returns {"response", "extracted", "discovery_complete", "model_used", "cost"}.
        """
        problem_state = self._problem_state(state, user_message)

        context = await rag_engine.retrieve_context(user_message, top_k=4)

        discovery_guidance = self._discovery_guidance(state, user_message)

        prompt = INTAKE_SYSTEM_PROMPT.format(
            service_lines="\n".join(f"- {name}" for name in get_service_line_names()),
            context=context or "(no relevant context retrieved)",
            collected=self._format_collected(state.intake_data),
            missing=self._format_missing(
                state.intake_data,
                problem_state=problem_state,
            ),
        )

        prompt += (
            "\n\n"
            + discovery_guidance
            + "\n\n"
            "IMPORTANT: The deterministic discovery control above is guidance, "
            "not a script. If the visitor's latest message changes topic, asks "
            "something unrelated, or introduces a new problem, respond to what "
            "they actually said first — in your own words — and only return to "
            "the target if it fits naturally. Do not repeatedly ask for "
            "information already present. If the visitor has stated multiple "
            "problems, reason from the active problem and ask the missing "
            "discriminator that most reduces uncertainty. Do not ask for email "
            "merely because discovery has started."
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": prompt}]
        messages.extend(state.messages[-8:])
        messages.append({"role": "user", "content": user_message})

        result = await llm_router.generate_json(
            messages=messages,
            task_type="intake_reasoning",
            temperature=0.6,
            max_tokens=900,
        )

        data = result["data"]
        if not data:
            target = self._next_discovery_target(state, user_message)
            return {
                "response": self._fallback_question(
                    state.intake_data,
                    target=target,
                    problem_state=problem_state,
                ),
                "extracted": {},
                "discovery_complete": False,
                "suggestions": suggestions_for_field(
                    self._suggestion_field_for_target(target)
                ),
                "model_used": result["model_used"],
                "cost": result["cost"],
            }

        extracted = normalize_fields({
            k: v for k, v in (data.get("extracted") or {}).items()
            if v not in (None, "", "null", "None")
        })
        state.intake_data.update(extracted)

        # Rebuild after extraction so completion reflects the newest facts.
        updated_problem_state = self._problem_state(state)
        complete = self._is_complete(state.intake_data) and bool(
            data.get("discovery_complete", False)
        )

        suggestions = clean_suggestions(data.get("suggested_replies"))
        if not suggestions:
            next_target = self.problem_state_engine.next_question(updated_problem_state)
            suggestions = suggestions_for_field(
                self._suggestion_field_for_target(next_target)
            )

        # AI-first response ownership.
        # The LLM's reply stands unless it genuinely missed the target. Only
        # then does the deterministic fallback replace it.
        next_target = self.problem_state_engine.next_question(updated_problem_state)
        model_response = data.get("response") or ""
        response = model_response
        if next_target and not self._response_addresses_target(model_response, next_target):
            response = self._fallback_question(
                state.intake_data, target=next_target, problem_state=updated_problem_state
            )

        return {
            "response": response,
            "extracted": extracted,
            "discovery_complete": complete,
            "suggestions": suggestions,
            "model_used": result["model_used"],
            "cost": result["cost"],
        }

    async def match_services(
        self,
        description: str,
        state: Optional[ConversationState] = None,
    ) -> Dict[str, Any]:
        """
        Reason over the service lines to pick a primary service and any bundle.

        Retrieval narrows the candidates; a stronger model makes the call (PRD 9.3).
        """
        retrieved = await rag_engine.match_services(description)
        context = "\n".join(
            f"- {s['service']} (similarity {s['relevance']}): {s['description']}"
            for s in retrieved
        ) or "(no strong retrieval matches)"

        prompt = SERVICE_MATCHING_PROMPT.format(
            service_catalog=get_service_catalog_text(),
            bundling_logic=get_bundling_logic_text(),
            context=context,
            description=description,
        )

        result = await llm_router.generate_json(
            messages=[{"role": "user", "content": prompt}],
            task_type="service_matching",
            temperature=0.2,
            max_tokens=500,
        )

        data = result["data"] or {}
        primary = data.get("primary_service") or (
            retrieved[0]["service"] if retrieved else "Web Design & Development"
        )
        supporting = [s for s in (data.get("supporting_services") or []) if s and s != primary]

        return {
            "primary_service": primary,
            "supporting_services": supporting,
            "bundle_rationale": data.get("bundle_rationale", ""),
            "confidence": float(data.get("confidence", 0.5) or 0.5),
            "retrieved": retrieved,
            "model_used": result["model_used"],
            "cost": result["cost"],
        }

    async def generate_brief(self, state: ConversationState) -> Dict[str, Any]:
        """Produce the final structured brief for our sales team."""
        description = self._project_description(state)
        match = await self.match_services(description, state)

        services_text = f"Primary: {match['primary_service']}"
        if match["supporting_services"]:
            services_text += f"\nSupporting: {', '.join(match['supporting_services'])}"
        if match["bundle_rationale"]:
            services_text += f"\nRationale: {match['bundle_rationale']}"

        transcript = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in state.messages[-24:]
        )

        prompt = BRIEF_GENERATION_PROMPT.format(
            discovery=self._format_collected(state.intake_data),
            services=services_text,
            transcript=transcript,
        )

        result = await llm_router.generate_json(
            messages=[{"role": "user", "content": prompt}],
            task_type="brief_generation",
            temperature=0.3,
            max_tokens=1400,
        )

        data = result["data"] or {}
        recommended = data.get("recommended_services") or (
            [match["primary_service"]] + match["supporting_services"]
        )

        brief = ProjectBrief(
            session_id=state.session_id,
            title=data.get("title") or f"Project enquiry — {match['primary_service']}",
            summary=data.get("summary") or self._fallback_summary(state),
            goals=_as_list(data.get("goals"), state.intake_data.get("goals")),
            current_state=data.get("current_state")
                or state.intake_data.get("current_state")
                or "Not disclosed",
            constraints=_as_list(data.get("constraints"), state.intake_data.get("constraints")),
            budget_band=normalize_budget(
                data.get("budget_band") or state.intake_data.get("budget_band")
            ),
            timeline=normalize_timeline(
                data.get("timeline") or state.intake_data.get("timeline")
            ),
            success_criteria=_as_list(
                data.get("success_criteria"), state.intake_data.get("success_criteria")
            ),
            recommended_services=recommended,
            bundle_rationale=data.get("bundle_rationale") or match["bundle_rationale"],
            open_questions=_as_list(data.get("open_questions"), None),
            risk_flags=_as_list(data.get("risk_flags"), None),
        )

        return {
            "brief": brief,
            "match": match,
            "model_used": result["model_used"],
            "cost": result["cost"] + match["cost"],
        }

    # --- helpers ---

    @staticmethod
    def _project_description(state: ConversationState) -> str:
        d = state.intake_data
        parts = [
            f"Goals: {d.get('goals', 'unknown')}",
            f"Current state: {d.get('current_state', 'unknown')}",
            f"Pain point: {d.get('pain_point', 'unknown')}",
            f"Business type: {d.get('business_type', 'unknown')}",
            f"Constraints: {d.get('constraints', 'none stated')}",
            f"Budget: {d.get('budget_band', 'unknown')}",
            f"Timeline: {d.get('timeline', 'unknown')}",
        ]
        user_turns = [m["content"] for m in state.messages if m.get("role") == "user"]
        if user_turns:
            parts.append("Visitor's own words: " + " | ".join(user_turns[-5:]))
        return "\n".join(parts)

    @staticmethod
    def _format_collected(data: Dict[str, Any]) -> str:
        if not data:
            return "(nothing collected yet)"
        return "\n".join(f"- {k}: {v}" for k, v in data.items() if v)

    @staticmethod
    def _format_missing(
        data: Dict[str, Any],
        problem_state: Optional[ProblemState] = None,
    ) -> str:
        """
        Preserve the existing field inventory, but put deterministic problem
        discovery first and already-known fields last.
        """
        missing_fields = [
            f"- {field}: {question}"
            for field, question in DISCOVERY_FIELDS.items()
            if not data.get(field)
        ]

        if not problem_state:
            return "\n".join(missing_fields) if missing_fields else "(everything needed has been collected)"

        target = ProblemStateEngine().next_question(problem_state)
        target_question = ProblemStateEngine.QUESTION_CATALOG.get(target) if target else None

        # A greenfield project has its own question vocabulary that differs from
        # the catalog. Supply the project variant when appropriate.
        if problem_state.active_problem == "website_project" and target:
            target_question = IntakeAgent._project_target_question(target) or target_question

        priority: List[str] = []
        if target and target_question:
            priority.append(
                f"- PRIORITY [{target}]: {target_question}"
            )

        priority.extend(missing_fields)

        return "\n".join(priority) if priority else "(everything needed has been collected)"

    @staticmethod
    def _project_target_question(target: str) -> Optional[str]:
        """Project-context phrasing for the goal / current_state targets."""
        if target == "goal":
            return (
                "What are you mainly hoping the new website will do for the "
                "business, for example generate enquiries, showcase your services, "
                "or sell online?"
            )
        if target == "current_state":
            return (
                "Do you already have a website you're replacing, or would this "
                "be your first one?"
            )
        return None

    @staticmethod
    def _is_complete(data: Dict[str, Any]) -> bool:
        return all(data.get(f) for f in REQUIRED_FOR_BRIEF)

    @staticmethod
    def _response_addresses_target(response: str, target: str) -> bool:
        """Deterministic guard against generic discovery drift.

        A response "addresses" the target when every required group has at
        least one matching term in the response text. The groups are
        deliberately generous, so natural LLM phrasing in our voice passes
        the guard without the fallback firing unnecessarily.
        """
        text = (response or "").lower()
        groups = {
            "traffic_vs_conversion": (
                ("traffic", "visitors", "people", "site", "website", "reach"),
                ("contact", "conversion", "convert", "buy", "lead", "get in touch",
                 "reach out", "purchase", "enquire", "inquire", "sales"),
            ),
            "conversion_mechanism": (
                ("visit", "visitor", "people", "website", "site", "land", "landing"),
                ("contact", "quote", "call", "leave", "convert", "buy", "next",
                 "happen", "drop", "bounce", "reach out", "enquire", "inquire"),
            ),
            "goal": (
                # Wide enough to accept both generic and project-context phrasing.
                ("goal", "outcome", "result", "improve", "achieve", "hoping",
                 "want", "expect", "purpose", "aim", "accomplish", "deliver",
                 "website to do", "website should do", "website to achieve",
                 "bring in", "generate", "enquiries", "enquiries from"),
            ),
            "priority": (
                ("priority", "biggest", "main", "impact", "important", "first",
                 "matters most", "urgent"),
            ),
            "ai_audience": (
                ("ai", "automation", "chatbot", "assistant"),
                ("customer", "client", "team", "internal", "employee", "user",
                 "audience", "shopper"),
            ),
            "ai_process": (
                ("ai", "automation", "chatbot", "assistant"),
                ("process", "task", "handle", "automate", "improve", "serve",
                 "do", "help with", "take over"),
            ),
            "budget_strategy": (
                ("budget", "limited", "afford", "spend", "cost", "investment"),
                ("phase", "scope", "first", "initial", "start", "smallest",
                 "pilot"),
            ),
            "timeline": (
                ("timeline", "when", "quickly", "soon", "live", "deadline",
                 "start", "launch", "kick off", "timeframe"),
            ),
            "current_state": (
                ("today", "currently", "existing", "have in place", "current",
                 "already have", "replacing", "replace", "first one", "your first",
                 "upgrade", "redesign", "rebuild", "starting point", "setup",
                 "in place"),
            ),
        }
        target_groups = groups.get(target)
        if not target_groups:
            return True
        return all(any(term in text for term in group) for group in target_groups)

    @staticmethod
    def _suggestion_field_for_target(target: Optional[str]) -> Optional[str]:
        """
        Map deterministic problem targets to the existing suggestion-chip system.
        Open-ended targets intentionally return None.
        """
        mapping = {
            "budget_strategy": "budget_band",
            "timeline": "timeline",
        }
        return mapping.get(target)

    @staticmethod
    def _fallback_question(
        data: Dict[str, Any],
        target: Optional[str] = None,
        problem_state: Optional[ProblemState] = None,
    ) -> str:
        """
        Deterministic fallback.

        High-value problem questions take precedence over the old fixed field
        sequence. Generic discovery remains the safety net. Every question is
        written in our voice — the voice of a human on our team, not a form.
        """
        # Project-context targets use their own question wording.
        if problem_state is not None and problem_state.active_problem == "website_project":
            project_question = IntakeAgent._project_target_question(target) if target else None
            if project_question:
                return project_question

        if target in TARGET_QUESTION_FALLBACKS:
            return TARGET_QUESTION_FALLBACKS[target]

        for field, question in DISCOVERY_FIELDS.items():
            if not data.get(field):
                return {
                    "goals": "Got it — what's the main outcome you're hoping this project delivers?",
                    "current_state": "Understood. What do you have in place today — an existing site or process we should know about?",
                    "budget_band": "That helps. Do you have a rough budget band in mind for this?",
                    "timeline": "And when are you hoping to have this live?",
                    "constraints": "Are there any constraints on your side we should factor in — existing tools, compliance, or internal resourcing?",
                    "success_criteria": "How would you judge whether this project worked?",
                    "email": "What's the best email for our team to follow up on?",
                }[field]

        return "Thanks — that gives us a good picture. Anything else you'd like our team to know?"

    @staticmethod
    def _fallback_summary(state: ConversationState) -> str:
        d = state.intake_data
        return (
            f"Visitor described a project with goals: {d.get('goals', 'not stated')}. "
            f"Current state: {d.get('current_state', 'not disclosed')}. "
            f"Budget {d.get('budget_band', 'not stated')}, timeline {d.get('timeline', 'not stated')}."
        )


def _as_list(value: Any, fallback: Any = None) -> List[str]:
    """Coerce a model's answer into a clean list of strings."""
    source = value if value not in (None, "", []) else fallback
    if not source:
        return []
    if isinstance(source, str):
        return [source.strip()] if source.strip() else []
    if isinstance(source, list):
        return [str(v).strip() for v in source if str(v).strip()]
    return [str(source)]


intake_agent = IntakeAgent()