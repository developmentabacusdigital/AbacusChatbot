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


class ProblemState(BaseModel):
    """Structured state that can be rebuilt deterministically from the conversation."""

    active_problem: Optional[str] = None
    problems: Dict[str, Problem] = Field(default_factory=dict)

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


class ProblemStateEngine:
    """
    Small deterministic reasoning layer.

    It is intentionally conservative:
    - user statements create evidence
    - evidence can create a problem/hypothesis
    - missing information creates a next-question candidate
    - it never invents facts
    """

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

        if re.search(
            r"few (people|visitors) (contact|call|fill|submit)|"
            r"not enough (leads|inquiries|enquiries)|poor leads|leads are poor|"
            r"people (visit|come) .* but .* (don't|do not|never) (contact|convert)|"
            r"low conversion|poor conversion|website .* doesn't .* convert|"
            r"website .* does not .* convert|hardly anyone .* (contact|inquir)",
            lower,
        ):
            add_fact("conversion", "low")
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

            if re.search(
                r"answer questions|support customers|customer service|"
                r"help employees|internal support|qualify leads|"
                r"generate leads|book appointments|schedule",
                lower,
            ):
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

        # Multi-problem messages are useful evidence, not a reason to force
        # the visitor to choose a priority immediately.
        if len(ps.problems) >= 2:
            add_fact("multiple_problems", True)

        self._derive(ps)
        return ps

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

        if ps.known_facts.get("multiple_problems"):
            # Active problem stays unset until the evidence is sufficient.
            ps.active_problem = ps.active_problem or None
        elif ps.problems:
            ps.active_problem = max(
                ps.problems.values(),
                key=lambda p: p.priority,
            ).key

        ps.unknowns = self._compute_unknowns(ps)

    def _compute_unknowns(self, ps: ProblemState) -> List[str]:
        unknowns: List[str] = []

        if (
            ("website_traffic" in ps.problems or "conversion" in ps.problems)
            and "traffic_vs_conversion" not in ps.questions_asked
        ):
            unknowns.append("traffic_vs_conversion")

        if (
            ps.known_facts.get("conversion") == "low"
            and "conversion_mechanism" not in ps.questions_asked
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

    def next_question(self, ps: ProblemState) -> Optional[str]:
        for key in ps.unknowns:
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
