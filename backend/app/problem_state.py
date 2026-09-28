"""
Deterministic conversation problem model for the Abacus chatbot.

This module deliberately does not call an LLM. It maintains a small, inspectable
representation of what the visitor has said, what is still unknown, the active
problems, and whether lead capture is justified.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    text: str
    source: str = "user"
    confidence: float = 1.0


class Problem(BaseModel):
    key: str
    label: str
    status: str = "active"
    evidence: List[Evidence] = Field(default_factory=list)
    hypothesis: Optional[str] = None
    priority: float = 0.0

    # Phase 4: problem-local state. These fields deliberately sit on the
    # problem object rather than in a second global state structure so facts
    # and evidence remain attached to the problem they describe.
    facts: Dict[str, Any] = Field(default_factory=dict)
    goals: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    unknowns: List[str] = Field(default_factory=list)
    questions_asked: List[str] = Field(default_factory=list)
    diagnosis: Optional[str] = None
    diagnosis_confidence: float = 0.0
    last_seen_turn: int = 0


class ProblemState(BaseModel):
    """Structured state that can be rebuilt deterministically from the conversation."""

    active_problem: Optional[str] = None
    problems: Dict[str, Problem] = Field(default_factory=dict)

    # Phase 4: explicit context transitions are recorded separately from the
    # active problem so a temporary topic switch never destroys earlier state.
    problem_history: List[str] = Field(default_factory=list)
    context_switches: List[Dict[str, Any]] = Field(default_factory=list)

    known_facts: Dict[str, Any] = Field(default_factory=dict)
    unknowns: List[str] = Field(default_factory=list)
    constraints: List[str] = Field(default_factory=list)
    goals: List[str] = Field(default_factory=list)
    hypotheses: List[str] = Field(default_factory=list)

    diagnosis: Optional[str] = None
    diagnosis_confidence: float = 0.0

    last_question: Optional[str] = None
    questions_asked: List[str] = Field(default_factory=list)
    turn_count: int = 0


Evidence.model_rebuild()
Problem.model_rebuild()
ProblemState.model_rebuild()


# ---------------------------------------------------------------------------
# New-website-project vs existing-website-problem disambiguation
# ---------------------------------------------------------------------------
#
# "I need a website" describes a site that does not exist yet. It opens the
# `website_project` problem, NOT the generic `website` problem, so downstream
# layers (progressive_decision_engine, chat_orchestrator) never treat it as a
# live-site acquisition/conversion problem. These lists mirror the equivalent
# constants in progressive_decision_engine.py. A message is a greenfield
# project only if it has a create/build/redesign signal AND no existing-site
# problem signal ("redesign our website because it isn't converting" is an
# existing-site problem).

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


def _marker_regex(markers) -> "re.Pattern[str]":
    """Word-boundary alternation, so short markers like "ctr" cannot match
    inside unrelated words (e.g. "electrician")."""
    return re.compile(
        r"\b(?:" + "|".join(re.escape(m) for m in markers) + r")\b"
    )


_NEW_WEBSITE_PROJECT_RE = _marker_regex(_NEW_WEBSITE_PROJECT_MARKERS)
_EXISTING_WEBSITE_PROBLEM_RE = _marker_regex(_EXISTING_WEBSITE_PROBLEM_MARKERS)


class ProblemStateEngine:
    """
    Small deterministic reasoning layer.

    It is intentionally conservative:
    - user statements create evidence
    - evidence can create a problem/hypothesis
    - missing information creates a next-question candidate
    - it never invents facts
    """

    AI_PROCESS_PATTERNS = (
        r"ask questions and get help",
        r"ask questions and get answers",
        r"answer (?:customer|client|user) questions",
        r"handle (?:customer|client|user) questions",
        r"help (?:customers?|clients?|users?)",
        r"provide (?:customer|client|user) support",
        r"customer support",
        r"customer service",
        r"handle enquiries?",
        r"handle inquiries?",
    )

    QUESTION_CATALOG = {
        "traffic_vs_conversion": (
            "Is the bigger issue getting enough people to the website, "
            "or getting existing visitors to contact or buy?"
        ),
        "conversion_mechanism": (
            "When people do visit, where does the journey usually break down: "
            "finding the right information, trusting the offer, or taking the next step?"
        ),
        "current_state": "What are you using today, and what is not working well enough?",
        "goal": "What would you most want to improve first?",
        "priority": (
            "Of the issues you've mentioned, which one is creating the biggest "
            "business impact right now?"
        ),
        "ai_audience": "Would the AI mainly serve customers, employees, or both?",
        "ai_process": "What would you want the AI to actually help people do?",
        "budget_strategy": (
            "Do you already have a rough budget range, or should we think in terms "
            "of a smaller first phase?"
        ),
        "timeline": "Is there a particular deadline or timeframe you're working toward?",
    }


    # Phase 4 context vocabulary. These are deliberately deterministic and
    # narrow. They identify a problem domain, not a generic topic.
    PROBLEM_LABELS = {
        "website_traffic": "Website traffic / acquisition",
        "conversion": "Website conversion / contact generation",
        "website": "Website condition / experience",
        "website_project": "New website project",
        "social_media": "Social media / digital presence",
        "ai": "AI / automation opportunity",
    }

    PROBLEM_CONTEXT_ORDER = (
        "website_traffic",
        "conversion",
        "website",
        "social_media",
        "ai",
    )

    CONTEXT_SWITCH_MARKERS = {
        "website": (
            "back to the website",
            "back to website",
            "going back to the website",
            "going back to website",
            "return to the website",
            "return to website",
            "website again",
            "back on the website",
            "about the website again",
        ),
        "ai": (
            "back to ai",
            "back to the ai",
            "back to our ai",
            "going back to ai",
            "going back to the ai",
            "return to ai",
            "return to the ai",
            "about the ai again",
        ),
        "social_media": (
            "back to social media",
            "back to social",
            "going back to social media",
            "return to social media",
        ),
    }

    CONTEXT_NEUTRAL_MARKERS = (
        "what services does abacus",
        "what services do you offer",
        "what services does your company offer",
        "what services are offered",
        "what do you offer",
        "tell me about your services",
        "tell me about abacus digital services",
    )

    FACT_CONTEXT_MAP = {
        "website_traffic": ("website_traffic", "conversion", "website"),
        "conversion": ("conversion", "website"),
        "traffic_vs_conversion": ("website_traffic", "conversion", "website"),
        "conversion_mechanism": ("conversion", "website"),
        "website_condition": ("website", "website_project"),
        # A website project remembers its own identifying fact so downstream
        # layers can check known_facts["website_project"] as a fallback even
        # if the active problem has been temporarily overshadowed.
        "website_project": ("website_project",),
        "social_media": ("social_media",),
        "ai_interest": ("ai",),
        "ai_audience": ("ai",),
        "ai_process": ("ai",),
    }

    def initialize_from_existing_state(
        self,
        state: Any,
        message: Optional[str] = None,
    ) -> ProblemState:
        """
        Rebuild the problem model from the transcript every time.

        The model is deliberately small and deterministic, so rebuilding it is cheap.
        This prevents stale in-memory state and avoids requiring a database migration
        during the first integration step.
        """
        ps = ProblemState()

        messages = getattr(state, "messages", []) or []
        user_messages = [
            m.get("content", "")
            for m in messages
            if m.get("role") == "user" and m.get("content")
        ]

        for user_message in user_messages:
            self.update_from_message(ps, user_message, increment_turn=True)

        # Structured lead/intake fields may contain facts not expressed verbatim in
        # the current transcript.
        ps = self._merge_existing_fields(ps, getattr(state, "qualification_data", {}))
        ps = self._merge_existing_fields(ps, getattr(state, "intake_data", {}))

        if message and (not user_messages or user_messages[-1] != message):
            self.update_from_message(ps, message, increment_turn=True)

        self._derive(ps)
        return ps


    def update_from_message(
        self,
        ps: ProblemState,
        message: str,
        *,
        increment_turn: bool = True,
    ) -> ProblemState:
        text = (message or "").strip()
        if not text:
            return ps

        if increment_turn:
            ps.turn_count += 1

        lower = text.lower()

        previous_active = ps.active_problem
        detected_problem_keys = self._detect_problem_keys(text)

        def add_fact(key: str, value: Any) -> None:
            ps.known_facts[key] = value

        def add_unique(items: List[str], value: str) -> None:
            if value and value not in items:
                items.append(value)

        def add_problem(
            key: str,
            label: str,
            *,
            confidence: float = 1.0,
            hypothesis: Optional[str] = None,
        ) -> None:
            problem = ps.problems.get(key)
            if not problem:
                problem = Problem(key=key, label=label)
                ps.problems[key] = problem

            if not any(e.text == text for e in problem.evidence):
                problem.evidence.append(
                    Evidence(text=text, confidence=confidence)
                )

            if hypothesis:
                problem.hypothesis = hypothesis

        # Greenfield website project ("I need a website"). A site that does not
        # exist yet is a project to scope, not an acquisition/conversion problem.
        # The global fact is recorded alongside the problem so the control plane
        # can check either active_problem or known_facts["website_project"].
        if "website_project" in detected_problem_keys:
            add_problem(
                "website_project",
                self.PROBLEM_LABELS["website_project"],
                confidence=0.9,
            )
            add_fact("website_project", True)

        # Website / acquisition signals.
        if re.search(
            r"(?:not enough|don\'t have enough|do not have enough) (customers|people|visitors) (online|coming|visiting)|"
            r"not many (customers|people|visitors)|low traffic|little traffic|no traffic|"
            r"need more traffic|not getting enough traffic|"
            r"few people (visit|come) (to|on) (the )?website",
            lower,
        ):
            add_fact("website_traffic", "insufficient")
            add_problem(
                "website_traffic",
                "Website traffic / acquisition",
                confidence=0.9,
            )

        # Phase 4.5 hardening: a conversion mechanism is a first-class
        # discriminator. Capture it independently of the broader conversion
        # signal block so a concrete answer such as "there isn't a clear call
        # to action" can never disappear from the problem-local state.
        _explicit_conversion_mechanism = re.search(
            r"no (?:clear )?call to action|"
            r"there (?:isn't|is not) (?:a )?(?:clear )?call to action|"
            r"not clear what to click|"
            r"unclear (?:call to action|cta|next step)|"
            r"no clear next step|"
            r"don(?:'|’)t know what to (?:click|do next)|"
            r"do not know what to (?:click|do next)|"
            r"hard to (?:find|know) .*contact|"
            r"difficult to contact|"
            r"hard to get in touch",
            lower,
        )
        if _explicit_conversion_mechanism:
            add_fact("conversion_mechanism", text)
            add_problem(
                "conversion",
                "Website conversion / contact generation",
                confidence=0.95,
                hypothesis="Existing visitors may not be progressing to contact or inquiry.",
            )

        # Conversion / contact-generation signals.
        # This deliberately handles natural answers to the traffic-vs-conversion
        # discriminator, including "people visit but very few contact us".
        if re.search(
            r"few (people|visitors) (contact|call|fill|submit)|"
            r"very few (people|visitors) (contact|call|fill|submit)|"
            r"\bcontact form\b|\bno (?:clear )?call to action\b|"
            r"not enough (leads|inquiries|enquiries)|poor leads|leads are poor|"
            r"(?:website|site) .*\b(?:isn't|is not|doesn't|does not)\b.*\b(?:generate|produce)\b.*\b(?:leads|inquir|enquir)\b|"
            r"(?:website|site) .*\b(?:generate|produce)\b.*\b(?:few|not enough|hardly)\b.*\b(?:leads|inquir|enquir)\b|"
            r"(?:people|visitors) .*\b(?:visit|visited|reach|come)\b.*\b(?:few|very few|hardly any|don't|do not|never|rarely)\b.*\b(?:contact|call|convert|inquir|buy)\b|"
            r"(?:people|visitors) .*\b(?:visit|visited|reach|come)\b.*"
            r"\b(?:website|site)\b.*"
            r"\b(?:very few|few|hardly any|rarely|seldom|don't|do not|never)\b.*"
            r"\b(?:contact|call|convert|inquir|buy)\b|"
            r"low conversion|poor conversion|website .* doesn't .* convert|"
            r"website .* does not .* convert|hardly anyone .* (contact|inquir)",
            lower,
        ):
            # If the visitor explicitly says people are reaching the website,
            # record that the traffic side is not the immediate discriminator.
            if re.search(
                r"(people|visitors) (visit|come) .* (website|site)|"
                r"(people|visitors) .* (visit|reach|come to) (the )?(website|site)|"
                r"(?:the )?website (?:gets|receives|has) (?:a lot of |many |some |enough )?(?:people|visitors)|"
                r"(?:the )?website (?:gets|receives) visitors|"
                r"(?:our )?website gets visitors",
                lower,
            ):
                add_fact("website_traffic", "sufficient")

            add_fact("conversion", "low")

            # A conversion problem and the specific conversion mechanism are
            # different facts. Capture an explicit mechanism such as a missing
            # CTA so Phase 4 can keep this evidence local to the conversion
            # problem and Phase 2 can advance to current_state.
            if re.search(
                r"no (?:clear )?call to action|"
                r"not clear what to click|"
                r"unclear (?:call to action|cta|next step)|"
                r"no clear next step|"
                r"don(?:'|’)t know what to (?:click|do next)|"
                r"do not know what to (?:click|do next)|"
                r"hard to (?:find|know) .*contact|"
                r"difficult to contact|"
                r"hard to get in touch",
                lower,
            ):
                add_fact("conversion_mechanism", text)
            add_problem(
                "conversion",
                "Website conversion / contact generation",
                confidence=0.9,
                hypothesis="Existing visitors may not be progressing to contact or inquiry.",
            )

        if re.search(
            r"\b(old|outdated|dated)\b.*\bwebsite\b|\bwebsite\b.*\b(old|outdated|dated)\b",
            lower,
        ):
            add_fact("website_condition", "old_or_outdated")
            add_problem(
                "website",
                "Website condition / experience",
                confidence=0.9,
            )

        # Social media.
        if re.search(
            r"social media.*(unmanaged|ignored|inactive|not managed|poor)|"
            r"don't manage social|do not manage social|social media is dead|"
            r"social media.*not working",
            lower,
        ):
            add_fact("social_media", "under-managed")
            add_problem(
                "social_media",
                "Social media / digital presence",
                confidence=0.85,
            )

        # AI discovery.
        if re.search(r"\b(ai|artificial intelligence|chatbot|automation)\b", lower):
            add_fact("ai_interest", True)
            add_problem(
                "ai",
                "AI / automation opportunity",
                confidence=0.75,
            )

            if re.search(r"\b(customers?|clients?|visitors?|users?)\b", lower):
                add_fact("ai_audience", "customers")
            elif re.search(r"\b(employees?|staff|internal team|team)\b", lower):
                add_fact("ai_audience", "employees")

            if any(re.search(pattern, lower) for pattern in self.AI_PROCESS_PATTERNS):
                add_fact("ai_process", text)

        # Budget / constraints.
        if re.search(
            r"limited budget|small budget|tight budget|low budget|"
            r"can't spend much|cannot spend much|budget is limited|"
            r"don't have much budget|do not have much budget",
            lower,
        ):
            add_fact("budget_constraint", "limited")
            add_unique(ps.constraints, "Limited budget")
        else:
            budget_match = re.search(
                r"\$\s?[\d,]+|\b(?:under|around|about|roughly)\s+\$?\d[\d,]*",
                lower,
            )
            if budget_match:
                add_fact("budget_signal", budget_match.group(0))

        # Timeline pressure.
        if re.search(
            r"as soon as possible|asap|quick results|quickly|urgent|"
            r"need it soon|this month|next month|within (a|the) (few )?weeks?",
            lower,
        ):
            add_fact("timeline_pressure", True)
            add_unique(ps.constraints, "Time-sensitive / wants quick results")

        # Explicit goals.
        goal_patterns = [
            (r"want more leads|more leads|generate more leads", "Increase qualified leads"),
            (r"want more customers|more customers", "Increase customer acquisition"),
            (r"want more inquiries|more enquiries", "Increase inquiries"),
            (r"want to moderni[sz]e|moderni[sz]e the website|revamp the website", "Modernize the website"),
            (r"want to automate|automate", "Automate a business process"),
        ]
        for pattern, goal in goal_patterns:
            if re.search(pattern, lower):
                add_unique(ps.goals, goal)

        # Preserve a short explicit current-state statement when it is obvious.
        if re.search(
            r"\bwe (have|use|currently have|currently use)\b|"
            r"\bour current\b|\btoday we\b",
            lower,
        ):
            add_fact("current_state", text)

        # Resolve the traffic-vs-conversion discriminator only when the
        # visitor has actually supplied evidence that answers that discriminator.
        #
        # IMPORTANT:
        #   website_traffic == "insufficient" is NOT by itself an answer to
        #   traffic_vs_conversion. A statement such as "I don't have enough
        #   customers online" can mean either:
        #       1. not enough people are reaching the website, OR
        #       2. people reach it but do not convert.
        #
        # Therefore Phase 1 may record the raw traffic signal, but it must not
        # manufacture the higher-level discriminator. Phase 2 owns that split.
        if (
            ps.known_facts.get("website_traffic") == "sufficient"
            and ps.known_facts.get("conversion") == "low"
        ):
            add_fact("traffic_vs_conversion", "conversion")

        # Explicit answers to the discriminator are safe to resolve directly.
        # These patterns require the visitor to actually state that traffic /
        # visitors are the problem rather than merely saying they lack customers.
        explicit_traffic_answer = re.search(
            r"(?:not enough|need more|more) (?:people|visitors|traffic) "
            r"(?:to|on|coming to|visiting) (?:the )?(?:website|site)|"
            r"(?:the )?(?:bigger|main|real) (?:issue|problem) is "
            r"(?:getting )?(?:enough )?(?:people|visitors) "
            r"(?:to|onto) (?:the )?(?:website|site)|"
            r"traffic (?:is|seems|looks) (?:the )?(?:problem|issue)",
            lower,
        )
        if explicit_traffic_answer:
            add_fact("traffic_vs_conversion", "traffic")
        elif (
            ps.known_facts.get("website_traffic") == "insufficient"
            and re.search(
                r"\b(?:low|little|no|insufficient) traffic\b|"
                r"\bnot enough (?:people|visitors) (?:to|on) (?:the )?(?:website|site)\b",
                lower,
            )
        ):
            add_fact("traffic_vs_conversion", "traffic")

        # Multi-problem messages are useful evidence, not a reason to force
        # the visitor to choose a priority immediately.
        if len(ps.problems) >= 2:
            add_fact("multiple_problems", True)

        # Phase 4: if the user continues an existing problem without repeating
        # its domain keyword, interpret only context-safe facts for that active
        # problem. This is what lets "Customers should be able to ask questions"
        # continue an AI thread without leaking that fact into website state.
        self._infer_contextual_facts(
            ps,
            text=text,
            previous_active=previous_active,
        )

        # Phase 4: synchronize problem-local context after all signals from this
        # message have been extracted. This keeps the legacy global known_facts
        # available to Phase 2 while giving each problem its own state.
        self._synchronize_problem_context(
            ps,
            text=text,
            detected_problem_keys=detected_problem_keys,
        )

        # Phase 4: update the active problem from the current turn. An explicit
        # switch always wins. Otherwise a message containing a problem signal
        # moves focus to the most recently mentioned problem. Neutral questions
        # preserve the active problem instead of silently changing it.
        self._update_active_context(
            ps,
            text=text,
            detected_problem_keys=detected_problem_keys,
            previous_active=previous_active,
        )

        self._derive(ps)
        return ps

    @staticmethod
    def _is_new_website_project_message(text: str) -> bool:
        """True when one message commissions a website that does not exist yet.

        Requires an explicit create/build/redesign/first-website signal AND no
        existing-site problem signal in the same message.
        """
        lower = " ".join((text or "").lower().replace("\u2019", "'").split())
        return bool(
            _NEW_WEBSITE_PROJECT_RE.search(lower)
            and not _EXISTING_WEBSITE_PROBLEM_RE.search(lower)
        )

    def _detect_problem_keys(self, text: str) -> List[str]:
        """Return problem domains explicitly represented in one user message.

        The order follows the text, so when a message genuinely introduces
        multiple problems the last-mentioned problem becomes the default
        active context unless the user explicitly switches elsewhere.
        """
        lower = " ".join((text or "").lower().split())
        positions: List[tuple[int, str]] = []

        marker_groups = {
            "website_traffic": (
                "traffic", "visitors to the website", "people to the website",
                "people visiting the website", "not enough customers online",
                "not enough people online", "not enough visitors",
            ),
            "conversion": (
                "conversion", "convert", "few people contact", "few visitors contact",
                "few enquiries", "few inquiries", "poor leads", "contact us",
                "clear call to action", "call to action", "contact form",
            ),
            "website": (
                "website", "web site", "webpage", "web page",
            ),
            "social_media": (
                "social media", "social", "instagram", "facebook", "linkedin",
            ),
            "ai": (
                " ai", "ai ", "chatbot", "automation", "virtual receptionist",
                "artificial intelligence",
            ),
        }

        for key, markers in marker_groups.items():
            for marker in markers:
                idx = lower.find(marker.strip())
                if idx >= 0:
                    positions.append((idx, key))
                    break

        # Website is a broad container. When a more specific website problem
        # is present, keep both because they are already distinct Problem nodes.
        seen = set()
        result: List[str] = []
        for _, key in sorted(positions, key=lambda item: item[0]):
            if key not in seen:
                seen.add(key)
                result.append(key)

        # A greenfield website request opens `website_project` instead of the
        # generic `website` problem, which downstream layers read as a live site.
        if "website" in result and self._is_new_website_project_message(text):
            result = [
                "website_project" if key == "website" else key
                for key in result
            ]
        return result

    def _explicit_context_switch(
        self,
        text: str,
        ps: Optional[ProblemState] = None,
    ) -> Optional[str]:
        """Detect an explicit return/switch request to a known problem domain."""
        lower = " ".join((text or "").lower().split())
        for key, markers in self.CONTEXT_SWITCH_MARKERS.items():
            if any(marker in lower for marker in markers):
                if key == "website":
                    # A greenfield project has no live site to be "converting";
                    # returning to "the website" means returning to the project.
                    if (
                        ps is not None
                        and "website_project" in ps.problems
                        and "conversion" not in ps.problems
                        and "website" not in ps.problems
                    ):
                        return "website_project"
                    # Prefer the most specific existing website problem when
                    # returning to it. Conversion is the natural continuation
                    # when a conversion problem already exists.
                    return "conversion"
                return key
        return None

    def _is_context_neutral_message(self, text: str) -> bool:
        lower = " ".join((text or "").lower().split())
        return any(marker in lower for marker in self.CONTEXT_NEUTRAL_MARKERS)

    def _ensure_problem(self, ps: ProblemState, key: str) -> None:
        if key in ps.problems:
            return
        label = self.PROBLEM_LABELS.get(key, key.replace("_", " ").title())
        ps.problems[key] = Problem(key=key, label=label)

    def _infer_contextual_facts(
        self,
        ps: ProblemState,
        *,
        text: str,
        previous_active: Optional[str],
    ) -> None:
        """Infer only high-confidence continuation facts for the active problem."""
        if not previous_active:
            return

        lower = " ".join((text or "").lower().split())

        if previous_active == "ai":
            if re.search(r"\b(customers?|clients?|visitors?|users?)\b", lower):
                ps.known_facts["ai_audience"] = "customers"
            elif re.search(r"\b(employees?|staff|internal team|team)\b", lower):
                ps.known_facts["ai_audience"] = "employees"

            if any(re.search(pattern, lower) for pattern in self.AI_PROCESS_PATTERNS):
                ps.known_facts["ai_process"] = text

        elif previous_active in {"website", "website_traffic", "conversion"}:
            if re.search(
                r"\b(?:it|the website|our site|the site)\b.*\b(?:has|uses|have|uses|contains)\b|"
                r"\b(?:currently|today)\b.*\b(?:website|site|setup|system|process)\b|"
                r"\bthere (?:is|are)\b.*\b(?:website|site|form|cta|contact)\b",
                lower,
            ):
                ps.known_facts["current_state"] = text

    def _synchronize_problem_context(
        self,
        ps: ProblemState,
        *,
        text: str,
        detected_problem_keys: List[str],
    ) -> None:
        """Attach extracted facts/goals/constraints to their problem context.

        Global known_facts remains for backward compatibility with Phase 2.
        Problem-local facts are the Phase 4 source of truth for context isolation.
        """
        for key in detected_problem_keys:
            self._ensure_problem(ps, key)

        context_keys = list(detected_problem_keys)
        if not context_keys and ps.active_problem:
            context_keys = [ps.active_problem]

        for fact_key, value in ps.known_facts.items():
            if value in (None, "", [], {}):
                continue
            mapped = self.FACT_CONTEXT_MAP.get(fact_key)
            targets = [k for k in context_keys if not mapped or k in mapped]
            if not mapped:
                targets = context_keys[:1]
            for target in targets:
                self._ensure_problem(ps, target)
                ps.problems[target].facts[fact_key] = value
                ps.problems[target].last_seen_turn = ps.turn_count

        # Generic goals/constraints belong to the context explicitly active
        # on this turn. They are not copied into every problem.
        generic_target = (
            self._explicit_context_switch(text, ps)
            or (detected_problem_keys[-1] if detected_problem_keys else ps.active_problem)
        )
        if generic_target:
            self._ensure_problem(ps, generic_target)
            problem = ps.problems[generic_target]
            for goal in ps.goals:
                if goal not in problem.goals:
                    problem.goals.append(goal)
            for constraint in ps.constraints:
                if constraint not in problem.constraints:
                    problem.constraints.append(constraint)
            problem.last_seen_turn = ps.turn_count

    def _update_active_context(
        self,
        ps: ProblemState,
        *,
        text: str,
        detected_problem_keys: List[str],
        previous_active: Optional[str],
    ) -> None:
        explicit = self._explicit_context_switch(text, ps)

        if explicit:
            # If the user explicitly returns to a website, prefer conversion
            # when it exists, otherwise fall back to website, then to a
            # greenfield website project.
            if explicit == "conversion" and "conversion" not in ps.problems:
                if "website" in ps.problems:
                    explicit = "website"
                elif "website_project" in ps.problems:
                    explicit = "website_project"
            if explicit in ps.problems:
                ps.active_problem = explicit
                if explicit not in ps.problem_history:
                    ps.problem_history.append(explicit)
                elif not ps.problem_history or ps.problem_history[-1] != explicit:
                    ps.problem_history.append(explicit)
                ps.context_switches.append({
                    "turn": ps.turn_count,
                    "from": previous_active,
                    "to": explicit,
                    "reason": "explicit_switch",
                })
                return

        if self._is_context_neutral_message(text):
            # Service-information questions are temporary domain queries. They
            # do not destroy the problem that was active before the question.
            return

        if detected_problem_keys:
            new_active = detected_problem_keys[-1]

            # A greenfield website project stays the active context when the
            # visitor only adds a condition statement about their starting
            # situation ("we already have a website but it's quite outdated").
            # That condition describes why the project exists; it is not a
            # pivot to a live-site problem. Only a substantive conversion or
            # traffic problem in the same message switches the context.
            if (
                previous_active == "website_project"
                and new_active == "website"
                and "conversion" not in detected_problem_keys
                and "website_traffic" not in detected_problem_keys
            ):
                if not ps.problem_history or ps.problem_history[-1] != "website_project":
                    ps.problem_history.append("website_project")
                return

            if new_active in ps.problems:
                ps.active_problem = new_active
                if not ps.problem_history or ps.problem_history[-1] != new_active:
                    ps.problem_history.append(new_active)
                if previous_active and previous_active != new_active:
                    ps.context_switches.append({
                        "turn": ps.turn_count,
                        "from": previous_active,
                        "to": new_active,
                        "reason": "new_problem_signal",
                    })
                return

        if previous_active and previous_active in ps.problems:
            ps.active_problem = previous_active
            if not ps.problem_history or ps.problem_history[-1] != previous_active:
                ps.problem_history.append(previous_active)

    def _merge_existing_fields(
        self,
        ps: ProblemState,
        data: Dict[str, Any],
    ) -> ProblemState:
        if not data:
            return ps

        for key, value in data.items():
            if value is None or value == "":
                continue

            ps.known_facts.setdefault(key, value)

            if key == "goals":
                values = value if isinstance(value, list) else [str(value)]
                for item in values:
                    if item:
                        if str(item) not in ps.goals:
                            ps.goals.append(str(item))

            if key == "constraints":
                values = value if isinstance(value, list) else [str(value)]
                for item in values:
                    if item and str(item) not in ps.constraints:
                        ps.constraints.append(str(item))

        return ps

    def _derive(self, ps: ProblemState) -> None:
        # Prefer evidence-backed conversion diagnosis when both sides of the
        # acquisition funnel are represented.
        if (
            ps.known_facts.get("website_traffic") == "insufficient"
            and ps.known_facts.get("conversion") == "low"
        ):
            ps.diagnosis = (
                "Both traffic and conversion have been mentioned. More evidence "
                "is needed before deciding which is the primary bottleneck."
            )
            ps.diagnosis_confidence = 0.75

            if "conversion" in ps.problems:
                ps.problems["conversion"].hypothesis = (
                    "Conversion may be a bottleneck, but traffic and conversion "
                    "should be separated before prioritizing."
                )

        elif ps.known_facts.get("conversion") == "low":
            ps.diagnosis = (
                "The available evidence currently points more strongly to a "
                "conversion/contact problem than a traffic problem."
            )
            ps.diagnosis_confidence = 0.85

        elif ps.known_facts.get("website_traffic") == "insufficient":
            ps.diagnosis = (
                "The available evidence currently points to a traffic/acquisition problem."
            )
            ps.diagnosis_confidence = 0.8

        # Rank without pretending the ranking is a business verdict.
        for problem in ps.problems.values():
            evidence_weight = min(len(problem.evidence) * 0.25, 0.75)
            constraint_bonus = 0.15 if ps.constraints else 0.0
            problem.priority = min(1.0, evidence_weight + constraint_bonus)

        # Phase 4: do not select the active problem from priority. Priority is
        # evidence bookkeeping, not conversational focus. If context was not
        # explicitly established, retain the existing active problem; otherwise
        # choose the only known problem.
        if ps.active_problem not in ps.problems:
            if len(ps.problems) == 1:
                ps.active_problem = next(iter(ps.problems))
            elif ps.problem_history:
                candidates = [key for key in reversed(ps.problem_history) if key in ps.problems]
                ps.active_problem = candidates[0] if candidates else None
            else:
                ps.active_problem = None

        # Keep problem-local hypotheses/priority synchronized without changing
        # which problem owns the current turn.
        for problem in ps.problems.values():
            problem.priority = min(
                1.0,
                max(problem.priority, min(len(problem.evidence) * 0.25, 0.75))
                + (0.15 if problem.constraints else 0.0),
            )

        ps.unknowns = self._compute_unknowns(ps)
        self._compute_problem_unknowns(ps)

    def _compute_unknowns(self, ps: ProblemState) -> List[str]:
        unknowns: List[str] = []

        if (
            ("website_traffic" in ps.problems or "conversion" in ps.problems)
            and "traffic_vs_conversion" not in ps.known_facts
            and "traffic_vs_conversion" not in ps.questions_asked
        ):
            unknowns.append("traffic_vs_conversion")

        if (
            ps.known_facts.get("conversion") == "low"
            and not ps.known_facts.get("conversion_mechanism")
        ):
            unknowns.append("conversion_mechanism")

        if ps.known_facts.get("ai_interest"):
            if not ps.known_facts.get("ai_audience"):
                unknowns.append("ai_audience")
            if not ps.known_facts.get("ai_process"):
                unknowns.append("ai_process")

        if not ps.goals:
            unknowns.append("goal")

        if not ps.known_facts.get("current_state"):
            unknowns.append("current_state")

        if len(ps.problems) >= 2 and not ps.known_facts.get("priority"):
            unknowns.append("priority")

        if (
            not ps.known_facts.get("budget_band")
            and not ps.known_facts.get("budget_signal")
            and not ps.known_facts.get("budget_constraint")
        ):
            unknowns.append("budget_strategy")

        if not ps.known_facts.get("timeline_pressure") and not ps.known_facts.get("timeline"):
            unknowns.append("timeline")

        return unknowns

    def _compute_problem_unknowns(self, ps: ProblemState) -> None:
        """Compute unresolved targets independently for each problem."""
        for key, problem in ps.problems.items():
            unknowns: List[str] = []
            facts = problem.facts

            if key in {"website_traffic", "conversion", "website"}:
                if (
                    ("website_traffic" in facts or "conversion" in facts)
                    and "traffic_vs_conversion" not in facts
                ):
                    unknowns.append("traffic_vs_conversion")
                if facts.get("conversion") == "low" and "conversion_mechanism" not in facts:
                    unknowns.append("conversion_mechanism")
                if not facts.get("current_state"):
                    unknowns.append("current_state")

            if key == "website_project":
                # A greenfield project has its own discovery sequence:
                # goal, then current setup. It never has a traffic_vs_conversion
                # discriminator.
                if not facts.get("goal") and not problem.goals:
                    unknowns.append("goal")
                if not facts.get("current_state"):
                    unknowns.append("current_state")

            if key == "ai":
                if not facts.get("ai_audience"):
                    unknowns.append("ai_audience")
                if not facts.get("ai_process"):
                    unknowns.append("ai_process")

            if key == "social_media" and not facts.get("social_media"):
                unknowns.append("social_media")

            problem.unknowns = unknowns

            if key in {"website_traffic", "conversion", "website"}:
                relevant_questions = {
                    "traffic_vs_conversion",
                    "conversion_mechanism",
                    "current_state",
                    "goal",
                    "success_criteria",
                }
            elif key == "website_project":
                relevant_questions = {"goal", "current_state"}
            elif key == "ai":
                relevant_questions = {"ai_audience", "ai_process"}
            else:
                relevant_questions = set()

            problem.questions_asked = [
                question
                for question in ps.questions_asked
                if question in relevant_questions
            ]

            # Keep diagnosis local when it can be safely associated with
            # the active problem. The global diagnosis remains for Phase 2
            # compatibility.
            if ps.active_problem == key:
                problem.diagnosis = ps.diagnosis
                problem.diagnosis_confidence = ps.diagnosis_confidence

    def active_problem_context(self, ps: ProblemState) -> Optional[Problem]:
        """Return the problem currently owning the conversation, if any."""
        if not ps.active_problem:
            return None
        return ps.problems.get(ps.active_problem)

    def next_question(self, ps: ProblemState) -> Optional[str]:
        """Return the next unresolved question for the active problem.

        Phase 4/4.5 invariant:
        - Active-problem local state is authoritative when a problem owns the turn.
        - Global unknowns are only a fallback for states without an active problem.
        - A question already resolved in the active problem must never be resurrected
          merely because a stale global unknown list still contains it.
        """
        active = self.active_problem_context(ps)

        # Ambiguous acquisition language is a special case. A statement such as
        # "I don't have enough customers online" records an insufficient-traffic
        # signal, but it does not establish whether the real problem is acquisition
        # volume or conversion. The first question must therefore remain the
        # traffic-vs-conversion discriminator, before any generic current-state
        # question can take over.
        #
        # A greenfield website project is EXEMPT: the visitor has no live site,
        # so the traffic-vs-conversion discriminator does not apply.
        if ps.active_problem == "website_project":
            facts = active.facts if active is not None else {}
            if "goal" in (active.unknowns if active else ps.unknowns):
                question = self.QUESTION_CATALOG["goal"]
                ps.last_question = question
                if "goal" not in ps.questions_asked:
                    ps.questions_asked.append("goal")
                return question
            if "current_state" in (active.unknowns if active else ps.unknowns):
                question = self.QUESTION_CATALOG["current_state"]
                ps.last_question = question
                if "current_state" not in ps.questions_asked:
                    ps.questions_asked.append("current_state")
                return question
            return None

        facts = active.facts if active is not None else ps.known_facts

        # The raw acquisition signal is global evidence as well as problem-local
        # evidence. During context reconstruction, an active problem can exist
        # before that raw fact has been copied into its local fact map. Do not let
        # that synchronization detail suppress the discriminator.
        traffic_signal = (
            facts.get("website_traffic")
            or ps.known_facts.get("website_traffic")
        )
        traffic_split = (
            facts.get("traffic_vs_conversion")
            or ps.known_facts.get("traffic_vs_conversion")
        )

        if traffic_signal == "insufficient" and not traffic_split:
            question = self.QUESTION_CATALOG["traffic_vs_conversion"]
            ps.last_question = question
            if "traffic_vs_conversion" not in ps.questions_asked:
                ps.questions_asked.append("traffic_vs_conversion")
            return question

        candidates = active.unknowns if active is not None else ps.unknowns

        for key in candidates:
            question = self.QUESTION_CATALOG.get(key)
            if question:
                ps.last_question = question
                if key not in ps.questions_asked:
                    ps.questions_asked.append(key)
                return question
        return None

    def lead_capture_ready(self, ps: ProblemState) -> bool:
        """
        Lead capture is a consequence of useful discovery, not a first-turn event.
        """
        meaningful_problem = bool(ps.problems or ps.goals)
        meaningful_discovery = (
            len(ps.known_facts) >= 2
            or len(ps.problems) >= 1 and ps.turn_count >= 2
            or len(ps.goals) >= 1 and ps.turn_count >= 2
        )
        return meaningful_problem and meaningful_discovery and ps.turn_count >= 2

    def should_enter_discovery(self, ps: ProblemState) -> bool:
        """Whether the state contains enough problem evidence to enter intake."""
        return bool(ps.problems or ps.goals or ps.known_facts.get("ai_interest"))