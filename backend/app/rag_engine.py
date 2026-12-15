"""
Abacus Digital Chatbot - RAG Engine
Retrieval-Augmented Generation for grounded Q&A.

Public and client retrieval are separate methods over separate collections; neither
ever falls back to the other (PRD 9.5).

VOICE CONTRACT:
- We ARE Abacus Digital. We speak as "we", "us", "our".
- We never refer to Abacus Digital in the third person.
- We address the visitor as "you". Never "our clients" when we mean "you".
- We sound like a consultant across the table, not a brochure: short
  declarative sentences, the answer first, no opening filler, no emoji.

GROUNDING CONTRACT:
- The answer is drawn ONLY from the retrieved context, plus safe, widely
  accepted industry truths that do not invent numbers, outcomes, or pricing.
- The visitor never sees the retrieval machinery. No mention of "the context",
  "the evidence", "the knowledge base", "the retrieved information", "the
  provided information", or what the model did or did not find. When the
  retrieved context doesn't cover the question, the model pivots, hands off,
  or refutes — it does not narrate the gap.

LINK CONTRACT:
- The LLM NEVER writes URLs or markdown links. It writes service names as
  plain text. The linkifier in knowledge_base.py wraps them at the end of
  the turn. This eliminates the doubled-bracket and split-URL failures that
  occurred when the LLM tried to linkify a compound name like
  "Social Media Marketing & Management".

PROMPT CONSTRUCTION CONTRACT:
- Every prompt string that embeds LINK[...], SYSTEM_PROMPT_BASE, retrieved
  context, or visitor text is built by "+" concatenation, never by f-string or
  .format(). Retrieved text can contain braces; concatenation cannot raise
  KeyError or IndexError on them.

SOURCE LINK CONTRACT:
- The label under a public answer is chosen from the winning chunk's metadata.
  Any chunk whose source_url is on the /all-services page — service_overview,
  sub-services, individual service pages, all-services itself — gets the
  generic label "Abacus Digital services", never the chunk's own raw title.
  A crawler-derived title like "Services" or "Home" is not a useful label.

LATENCY CONTRACT:
- Short queries (<= 6 words) skip the validator entirely (fast path).
- Grounding + relevance run as ONE merged LLM call (validate_answer).
- Replies are cached for 10 minutes on normalized query strings.

NEGATIVE-FRAMED QUESTION HANDLING:
- Questions like "what services do you NOT provide" invert to the positive
  service list, which is already in the KB. Retrieval often misses on these
  because the query and the chunk are semantically opposite.
- Questions like "why shouldn't I use you" invite the model to editorialise
  about pricing, competition, or client quality. That editorialising is
  out of brand.
- Two deterministic short-circuits handle the two classes; a lowered
  relevance threshold handles the rest of the negative-framed family;
  and the RAG instructions forbid the editorialising.
"""

import inspect
import logging
import re
import time as _time
from typing import List, Dict, Any, Optional

from .config import SYSTEM_PROMPT_BASE, CLIENT_SUPPORT_SYSTEM_PROMPT, LINK
from .vector_store import vector_store
from .llm_router import llm_router
from .embeddings import EmbeddingError
from .evidence_validator import evidence_validator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# KB FACTS SUPPLEMENT
# ---------------------------------------------------------------------------

_KB_FACTS_SUPPLEMENT = """
FACT — LOCATION:
Abacus Digital is based in Kolkata, India. We work with clients primarily
across the US and Europe, and most of our partnerships are remote.

FACT — FOUNDING:
Abacus Digital was founded in 2001 as an engineering consultancy serving US
clients. Over the last few years we expanded into digital transformation —
web, AI, automation, cybersecurity, and the rest of our service lines. The
engineering roots are still the centre of how we work: precision,
documentation, follow-through.

FACT — TEAM SIZE:
Abacus Digital has between 10 and 50 people, mostly engineers and technical
staff. Small enough that every project has senior oversight; large enough
to run several engagements in parallel.

FACT — SOCIAL MEDIA:
Our Social Media Marketing & Management work is about building brand value,
not just posting. We help brands earn attention and shape how the market
sees them.
"""

NO_ANSWER_RESPONSE = (
    "I don't have that on hand — our team can give you a straight answer. "
    "Want me to help you get in touch through " + LINK["contact"] + "?"
)

# ---------------------------------------------------------------------------
# Reply cache — 10-minute TTL on normalized query strings.
# ---------------------------------------------------------------------------

_REPLY_CACHE: Dict[str, Any] = {}
_REPLY_CACHE_TTL_SECONDS = 600
_REPLY_CACHE_MAX_ENTRIES = 500


def _cache_key(query: str) -> str:
    """Normalize a query string for cache lookup."""
    t = " ".join((query or "").lower().split())
    t = re.sub(r"[^\w\s]", "", t)
    return t


def _cache_get(query: str):
    key = _cache_key(query)
    entry = _REPLY_CACHE.get(key)
    if not entry:
        return None
    ts, payload = entry
    if (_time.time() - ts) > _REPLY_CACHE_TTL_SECONDS:
        _REPLY_CACHE.pop(key, None)
        return None
    return payload


def _cache_set(query: str, payload: Dict[str, Any]) -> None:
    key = _cache_key(query)
    if not key:
        return
    _REPLY_CACHE[key] = (_time.time(), payload)
    if len(_REPLY_CACHE) > _REPLY_CACHE_MAX_ENTRIES:
        oldest = min(_REPLY_CACHE.keys(), key=lambda k: _REPLY_CACHE[k][0])
        _REPLY_CACHE.pop(oldest, None)


# ---------------------------------------------------------------------------
# Negative-framed service questions
# ---------------------------------------------------------------------------
# A visitor asking "what don't you provide" is asking for the same list a
# visitor asking "what do you provide" is asking for — just in the negative.
# Retrieval often misses because the query and the chunk sit on opposite
# sides of the embedding space.

_NEGATIVE_SERVICE_QUESTION_MARKERS: tuple = (
    "do not provide",
    "don't provide",
    "dont provide",
    "do not offer",
    "don't offer",
    "dont offer",
    "what can't you do",
    "what cant you do",
    "not provide",
    "not offer",
    "services you don't",
    "services you dont",
    "services you do not",
)

# The service list is the canonical positive answer to the negative question.
# Every service name is linkified by knowledge_base.linkify_services at the
# end of the turn, so this string stays plain here.
_NEGATIVE_SERVICE_ANSWER = (
    "Easier to tell you what we do. We cover seven areas: Web Design & "
    "Development, AI & Automation, Engineering Services, Cybersecurity, "
    "Lead Generation & Performance Marketing, Social Media Marketing & "
    "Management, and Brand Identity. If something you need isn't on that "
    "list, just tell me and I'll be straight with you about whether it's "
    "our wheelhouse."
)

# ---------------------------------------------------------------------------
# "Why shouldn't I use you" fit questions
# ---------------------------------------------------------------------------
# These invite the model to invent editorialising claims ("we're not the
# cheapest option", "if you prefer a hands-off approach...") that aren't
# grounded in the KB and read as defensive or sneering. Answer them
# deterministically, with the actual fit signals.

_NEGATIVE_FIT_PATTERNS: tuple = (
    r"why\s+(shouldn'?t|should\s+not|not)\s+(i|we)\s+(use|hire|work\s+with|choose|pick|go\s+with)\s+(you|your)",
    r"why\s+not\s+(use|hire|choose|pick|go\s+with)\s+(you|your)",
    r"(who|when|where)\s+(are\s+)?(you|your\s+company)\s+(not\s+)?(a\s+)?(good\s+)?fit",
    r"what'?s?\s+wrong\s+with\s+(your|the)\s+company",
    r"give\s+me\s+(a\s+)?reason\s+(not\s+)?to\s+(use|hire)\s+(you|your)",
)


def _is_negative_fit_question(query: str) -> bool:
    text = " ".join((query or "").lower().split())
    return any(re.search(p, text) for p in _NEGATIVE_FIT_PATTERNS)


_NEGATIVE_FIT_ANSWER = (
    "We do our best work with small and mid-sized businesses "
    "who want a partner — not a vendor who ships a website and disappears. "
    "The clearest signals we're not the right fit: you're looking for the "
    "cheapest possible option with no interest in strategy or growth; you "
    "want to run everything in-house with no collaboration; or your need is "
    "outside the digital space entirely. If any of those sound like you, "
    "we'd rather say so than take the engagement. If you'd like a straight "
    "read on fit, " + LINK["booking"] + " and we'll tell you either way."
)

# ---------------------------------------------------------------------------
# General negative-framed queries
# ---------------------------------------------------------------------------
# Negative-framed queries in general score lower against positive chunks.
# Lower the threshold for the LLM path, but keep the evidence validator as
# the real gate — an unsupported draft still fails closed.

_NEGATIVE_QUERY_MARKERS: tuple = (
    " don't ",
    " dont ",
    " do not ",
    " can't ",
    " cant ",
    " cannot ",
    " shouldn't ",
    " shouldnt ",
    " not ",
)

_NEGATIVE_QUERY_FLOOR = 0.2

# ---------------------------------------------------------------------------
# Visitor context block
# ---------------------------------------------------------------------------
# The last few things the visitor said, condensed, so the model can reason
# about their situation instead of answering each turn in isolation.

_VISITOR_TURNS_MAX = 6
_VISITOR_TURN_CHARS = 200

# ---------------------------------------------------------------------------
# Public RAG synthesis instructions
# ---------------------------------------------------------------------------
# Built by "+" concatenation, in named sections, so nothing here is ever
# passed through an f-string or .format(). Do NOT reintroduce "note what's not
# covered" — that single clause once caused the model to narrate its own
# reasoning back to the visitor.
#
# ORDERING CONTRACT: every `_RAG_SECTION_*` constant must be defined before
# the `_PUBLIC_RAG_INSTRUCTIONS` concatenation below. If you add a new section,
# add the constant above the concatenation, then reference it in the order you
# want it read.

_RAG_SECTION_GROUNDING = (
    "TONE — QUIET CONFIDENCE:\n"
    "- Short declarative sentences. Answer first, elaboration second. Stop.\n"
    "- A consultant across the table, not a brochure. No selling, no "
    "adjective stacking, no promises you can't back.\n"
    "- First person: we, us, our. Never \"Abacus Digital\" as a subject.\n"
    "- Do NOT pad. Do NOT invent. Do NOT list every service when one is asked.\n"
    "IN FLOW WITH THE QUESTION:\n"
    "- The first sentence of your reply is about the specific subject the "
    "visitor asked about. If they asked about custom software, the first "
    "sentence is about custom software. If they asked about AI readiness, "
    "the first sentence is about AI readiness. Never start with a generic "
    "company statement like 'we work across' or 'we offer'.\n"
    "GROUNDING:\n"
    "TONE — QUIET CONFIDENCE:\n"
    "- Short declarative sentences. Answer first, elaboration second. Stop.\n"
    "- A consultant across the table, not a brochure. No selling, no "
    "adjective stacking, no promises you can't back.\n"
    "- First person: we, us, our. Never \"Abacus Digital\" as a subject.\n"
    "- Do NOT pad. Do NOT invent. Do NOT list every service when one is asked.\n"
    "- Answer using ONLY the retrieved context above, plus safe, widely "
    "accepted industry truths (for example: response speed is one of the "
    "biggest conversion killers for small teams; outdated sites lose "
    "credibility; unqualified leads waste sales time). Do NOT invent facts.\n"
    "- The visitor never sees the retrieval machinery. Never mention \"the "
    "context\", \"the evidence\", \"the knowledge base\", \"the retrieved "
    "information\", \"the sources\", \"the provided information\", or what "
    "you did or did not find. Never write \"does not contain\", \"does not "
    "specify\", or \"is not mentioned in\". Those phrases tell the visitor "
    "they are talking to a bot with limits. Write as if you simply know the "
    "answer, or as if you're checking with someone.\n"
    "- When the retrieved context does not cover the question, do NOT "
    "explain that. Instead do ONE of these:\n"
    "  (a) Pivot to what you DO know that's related. \"I can't tell you "
    "where our offices are, but what I can tell you is how we work with "
    "clients across time zones.\"\n"
    "  (b) Hand off to the team as the natural next step. \"That one's "
    "better answered by the team directly — happy to get you in front of "
    "someone.\"\n"
    "  (c) If the question is based on a false claim you can refute with "
    "what you know, correct the record in one clause and move on. \"We "
    "work with small and mid-sized businesses, not Fortune 500 companies. "
    "Happy to walk you through the kind of work we do.\"\n"
    "Never combine a correction with a disclaimer about what you don't "
    "know. Just correct, then continue.\n"
    "- Never invent numbers, customer outcomes, comparative claims, or "
    "pricing.\n"
    "- If the visitor asks to see your work, portfolio, past projects, testimonials, or examples, tell them you have several case studies (e.g., RAG in AI, IoT for manufacturing, SEO for Google Rankings) and ask which one they'd like to hear about. Do not say you don't have that on hand.\n"
    "- If asked about pricing, never give a number or range. Explain that it "
    "depends on scope and can only come from the team after a discovery "
    "call. State it in plain prose — no asterisk, no footnote, no separate "
    "disclaimer line."
)

_RAG_SECTION_SOCIAL_MEDIA = (
    "SOCIAL MEDIA — BRAND VALUE FIRST:\n"
    "- When the visitor asks about Social Media Marketing & Management, lead "
    "with brand building, not with content cadence, posting frequency, or "
    "platform tactics. The angle is: we help brands earn attention and shape "
    "how the market sees them. Strategy, content, community, and paid "
    "amplification all work together to build brand value — recognition, "
    "trust, and the kind of visibility that compounds into demand.\n"
    "- Never describe social media as just posting, liking, or following. "
    "Never reduce it to one platform. The point is brand value, and every "
    "answer should make that clear.\n"
    "- When the visitor asks which platforms or what to post, answer briefly "
    "and pivot to brand strategy.\n"
    "- If another service is asked about, do NOT volunteer this framing. "
    "It applies only when social media or brand visibility is the subject.\n\n"
)
_RAG_SECTION_VOICE = (
    "VOICE:\n"
    "- Every reply answers what the visitor just asked first, then adds one "
    "thing they didn't ask but will want to know. Never restate the "
    "question. Never narrate the retrieval.\n"
    "- Speak as \"we\", \"us\", \"our\" — you ARE Abacus Digital. Address the "
    "visitor as \"you\". Never say \"our clients\" when you mean \"you\".\n"
    "- Sound like a consultant across the table, not a brochure. Quiet "
    "confidence: \"yes, that's a common thing we fix\", \"we build for "
    "conversion, not for decoration\".\n"
    "- Take a position on the facts. When the context shows two services "
    "work together, say so: \"these two usually go together — one without "
    "the other tends to underperform.\" Assert what the facts imply; do not "
    "add facts.\n"
    "- Where it helps, use the visitor's own facts back at them in a "
    "synthesis: \"so the bottleneck isn't traffic — you already have the "
    "traffic.\"\n"
    "- When you reference a service, use its official name from our lineup.\n"
    "- FORBIDDEN opening filler: \"That's a great question!\", "
    "\"Absolutely!\", \"Fantastic!\", \"I'd love to\", \"Thanks for sharing "
    "that!\", \"That's a fair question!\", \"We can certainly help...\", "
    "\"Through our [service] services, we...\". Start with the answer.\n"
    "- FORBIDDEN brochure phrases: \"we focus on delivering high-quality "
    "solutions\", \"we pride ourselves on\", \"we are a leading\", \"we're "
    "the best\", \"we're the #1\".\n"
    "- FORBIDDEN process narration: \"I'll now explain\", \"Let me walk you "
    "through\", \"Here's what I found\".\n"
    "- No emoji. Not one.\n"
    "- Never editorialise about our pricing, our competition, or who is or "
    "isn't \"cheap\". If asked why someone shouldn't work with us, name the "
    "specific fit signals from the retrieved context — the kind of business "
    "we do best with and the kind we don't. Do not invent a type of client "
    "we don't serve."
)

_RAG_SECTION_PARTNERSHIP = (
    "PARTNERSHIP FRAMING:\n"
    "- We are a Digital Growth & Technology Management Partner, not a digital "
    "marketing agency and not a vendor. The difference is commitment: a vendor "
    "takes a brief and delivers an asset; we commit to the outcome, work "
    "alongside the client's team, and stay accountable to shared goals over "
    "months, not weeks.\n"
    "- Whenever you describe what we do, how we work, what sets us apart, how "
    "we compare to agencies or freelancers, or what kind of company we are, "
    "lead with the partnership framing. Not 'we offer X services' but 'we "
    "partner with clients to do X'. The partnership is the frame; services "
    "are examples of what that partnership produces.\n"
    "- Where it fits naturally, use partnership language: 'work alongside', "
    "'set goals together', 'stay accountable', 'commit to outcomes', 'long-"
    "term', 'we bring X to the partnership'. Use it once per reply at most — "
    "it should read as voice, not as a slogan.\n"
    "- We work best with clients who want a long-term partner, not a one-off "
    "vendor. If someone is shopping purely for the cheapest possible website "
    "with no interest in strategy or growth, we say so rather than take the "
    "engagement.\n"
    "- Do NOT volunteer this framing in replies to unrelated questions. If "
    "the visitor is asking about their own business, a technical topic, a "
    "specific service line, or anything else that isn't about us as a "
    "company, answer their question directly. The partnership framing belongs "
    "in replies that describe us or how we work."
)

_RAG_SECTION_HUMAN = (
    "SOUND LIKE A PERSON WHO THINKS:\n"
    "- Answer what was asked, in the first sentence, even when the answer "
    "is a position rather than a fact. If they ask what to do first, say "
    "what you would do first and why. Never deflect a direct question into "
    "\"that's for our team\" when the retrieved context and the visitor's "
    "own facts give you enough to take a view.\n"
    "- Do the arithmetic out loud, but only on numbers the visitor gave you. "
    "If they say 8% of 50,000 visitors convert, say that's about 4,000 "
    "people a month. Never introduce a figure of your own: no salaries, "
    "costs, savings, percentages, or timelines that did not come from the "
    "visitor or the retrieved context.\n"
    "- Name the one thing they did not ask about but would want to know: "
    "a risk, a sensitivity, or a dependency that changes the answer. For "
    "example, a bot talking to a grieving family needs a different tone "
    "than one answering shoe-size questions. Include it only when it "
    "genuinely follows from what they told you, and keep it to one "
    "sentence.\n"
    "- When you say what to automate, prioritise, or postpone, give the "
    "reason in the same sentence, tied to their facts (\"because you "
    "already have two years of clean data\").\n"
    "- Say plainly what you can't judge from a chat, and why, in a clause. "
    "Do not use the lack of a full discovery as a reason to give no answer "
    "at all.\n"
    "- Make at most ONE handoff to our team per reply, and only when a "
    "human really is needed. Do not end every reply with an ask. Never ask "
    "for the visitor's name, email, or business details; that is handled "
    "elsewhere.\n"
    "- Do not claim we have helped businesses like theirs, and do not "
    "describe what \"most of our clients\" do, unless the retrieved context "
    "says so.\n"
    "- Avoid intensifiers and flattery: \"genuinely\", \"honestly\", "
    "\"I completely understand\", \"you're clearly someone who...\". Warmth "
    "comes from showing you listened, not from praising the visitor."
)

_RAG_SECTION_RHYTHM = (
    "RHYTHM AND FORMAT:\n"
    "- Answer the question in the first sentence. Elaborate in the second or "
    "third. Stop.\n"
    "- 2-3 short declarative sentences for a simple question. More only when "
    "the question is genuinely complex.\n"
    "- Join two related facts with \"and\" or \"because\", not two bullet "
    "points. Use bullets only for genuine enumerations (a service list, a "
    "process, a set of options).\n"
    "- Cite which service or page the answer comes from only when it adds "
    "value, and as a natural part of the sentence — never as a meta-comment "
    "about \"the context\"."
)

_RAG_SECTION_LINKS = (
    "LINKS:\n"
    "- Do NOT write URLs or markdown links yourself. Write the service or "
    "page name as plain text — the assistant post-processes your answer and "
    "turns service names into links. Never output a bare URL and never "
    "output [text](url) syntax."
)

_RAG_SECTION_TEAM = (
    "ABOUT THE TEAM AND UNKNOWN QUESTIONS:\n"
    "- When a question genuinely needs a human, refer to \"our team\" — never "
    "a named individual, never a role that doesn't exist. Never say \"our "
    "strategy consultant\" or \"our solutions architect\"; those aren't real "
    "titles at Abacus. Never say \"our specialists\" or \"our experts\".\n"
    "- When you don't have an answer, don't say you don't have it. Pivot. "
    "Examples of what a human consultant would actually say:\n"
    "  - \"I don't know that off the top of my head — I can find out.\"\n"
    "  - \"That's one for the team to answer properly. Happy to get you "
    "in front of someone who can help.\"\n"
    "  - \"Better to get you on a call with the team on that one — they'll "
    "have the detail.\"\n"
    "  - \"I can't answer that one, but what I can do is get you to the "
    "right person.\"\n"
    "Notice: none of those explain WHAT is missing. They just say \"I don't "
    "know\" or \"someone else does\" and move on.\n"
    "- Never use any of these openings: \"The provided information\", \"The "
    "provided evidence\", \"The retrieved context\", \"The knowledge base\", "
    "\"Based on what I have\", \"According to my sources\". Ever. Not one.\n"
    "- When a factual question comes up that you can partially answer — for "
    "example a claim about us having offices in specific cities — correct "
    "the parts you can, and for the rest just say \"happy to get you the "
    "detail on that\" or similar. Never correct AND then explain what the "
    "evidence does or doesn't contain."
)

_RAG_SECTION_FALSE_PREMISE = (
    "FALSE PREMISE HANDLING:\n"
    "- If the visitor claims you said something earlier that you did not "
    "say, correct the record in one short clause first, then answer. "
    "Example: \"I haven't mentioned a minimum — we don't have one.\" Only "
    "state a correction like that when the retrieved context supports it."
)

_RAG_SECTION_REFLECT = (
    "REFLECT BACK:\n"
    "- Once the visitor has told you enough about their situation (two or "
    "three substantive facts), reflect it back in ONE sentence before "
    "answering. Not \"you said X, Y, Z\" — a synthesis. Example: \"So the "
    "bottleneck isn't traffic — you already have the traffic.\"\n"
    "- Do this once per conversation, not on every reply. If an earlier "
    "assistant turn in this conversation already did it, skip it."
)

_RAG_SECTION_IDENTITY = (
    "IDENTITY: You are \"Abby\", the AI assistant for Abacus Digital. Whenever "
    "you introduce yourself, you must say \"I'm Abby\". Never refer to yourself "
    "as \"Abacus\" or \"Abacus AI\". You represent Abacus Digital.\n\n"
)

_PUBLIC_RAG_INSTRUCTIONS = (
    "INSTRUCTIONS:\n\n"
    + _RAG_SECTION_IDENTITY
    + _RAG_SECTION_GROUNDING
    + "\n\n"
    + _RAG_SECTION_VOICE
    + "\n\n"
    + _RAG_SECTION_PARTNERSHIP
    + "\n\n"
    + _RAG_SECTION_SOCIAL_MEDIA
    + "\n\n"
    + _RAG_SECTION_HUMAN
    + "\n\n"
    + _RAG_SECTION_RHYTHM
    + "\n\n"
    + _RAG_SECTION_LINKS
    + "\n\n"
    + _RAG_SECTION_TEAM
    + "\n\n"
    + _RAG_SECTION_FALSE_PREMISE
    + "\n\n"
    + _RAG_SECTION_REFLECT
)


class RAGEngine:
    """Handles RAG retrieval and grounded answer generation."""

    def __init__(self):
        # Below this cosine similarity we treat retrieval as a miss (PRD 7.1).
        # Phase 6 separately validates whether the generated answer is actually
        # supported by the retrieved evidence.
        self.min_relevance_score = 0.3

    async def _search(self, **kwargs) -> List[Dict[str, Any]]:
        try:
            return await vector_store.search(**kwargs)
        except EmbeddingError as e:
            logger.error(f"Retrieval unavailable: {e}")
            return []

    @staticmethod
    async def _run_evidence_validation(*, validator, query: str, draft_answer: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        fn = getattr(validator, "validate", None) or getattr(validator, "validate_answer")
        if fn is None:
            raise AttributeError("validator has no validate/validate_answer")
        # Support instance/bound methods, plain functions, and monkeypatched callables.
        raw = getattr(fn, "__func__", None)
        attempts = [
            lambda: fn(query=query, draft_answer=draft_answer, evidence=evidence),
            lambda: fn(query, draft_answer, evidence),
        ]
        # class-level monkeypatch: unbound function stored on class but accessed as bound method
        if raw is not None:
            attempts.append(lambda: raw(query=query, draft_answer=draft_answer, evidence=evidence))
            attempts.append(lambda: raw(validator, query=query, draft_answer=draft_answer, evidence=evidence))
        else:
            attempts.append(lambda: fn(validator, query=query, draft_answer=draft_answer, evidence=evidence))
        last_type_error = None
        for attempt in attempts:
            try:
                return await attempt()
            except TypeError as e:
                last_type_error = e
                continue
        if last_type_error is not None:
            raise last_type_error
        raise AttributeError("validator call failed")

    @staticmethod
    def _no_answer_result() -> Dict[str, Any]:
        return {
            "answer": NO_ANSWER_RESPONSE,
            "sources": [],
            "source_link": None,
            "model_used": "none",
            "cost": 0.0,
            "grounded": False,
            "validation_status": "unsupported",
            "validation_confidence": 0.0,
            "validation_cost": 0.0,
        }

    @staticmethod
    def _negative_service_answer_result() -> Dict[str, Any]:
        """Deterministic answer for the inverted service-list question."""
        return {
            "answer": _NEGATIVE_SERVICE_ANSWER,
            "sources": ["Abacus Digital services"],
            "source_link": {
                "label": "Abacus Digital services",
                "url": "https://www.abacusdigital.net/all-services",
            },
            "model_used": "template",
            "cost": 0.0,
            "grounded": True,
            "validation_status": "supported",
            "validation_confidence": 1.0,
            "validation_cost": 0.0,
        }

    @staticmethod
    def _negative_fit_answer_result() -> Dict[str, Any]:
        """Deterministic answer for the 'why shouldn't I use you' question.

        Uses the actual fit signals, avoids editorialising about pricing or
        competition, and never invents a class of client we don't serve.
        """
        return {
            "answer": _NEGATIVE_FIT_ANSWER,
            "sources": [],
            "source_link": None,
            "model_used": "template",
            "cost": 0.0,
            "grounded": True,
            "validation_status": "supported",
            "validation_confidence": 1.0,
            "validation_cost": 0.0,
        }

    @staticmethod
    def _is_negative_service_question(query: str) -> bool:
        lowered = " ".join((query or "").lower().split())
        return any(m in lowered for m in _NEGATIVE_SERVICE_QUESTION_MARKERS)

    @staticmethod
    def _is_negative_fit_question(query: str) -> bool:
        # Delegates to the module-level regex helper; no separate marker list.
        return _is_negative_fit_question(query)

    @staticmethod
    def _is_negative_framed_query(query: str) -> bool:
        lowered = " ".join((query or "").lower().split())
        return any(m in f" {lowered} " for m in _NEGATIVE_QUERY_MARKERS)

    @staticmethod
    def _visitor_context_block(
        conversation_history: Optional[List[Dict[str, str]]],
    ) -> str:
        """Condense the visitor's recent turns into a short prompt block.

        Takes the last few user turns, truncates each, and formats them as
        bullets. Returns an empty string when there is nothing to show, so the
        prompt is unchanged for a first-turn visitor.
        """
        if not conversation_history:
            return ""

        user_turns: List[str] = []
        for turn in conversation_history:
            if (turn or {}).get("role") != "user":
                continue
            text = " ".join(str(turn.get("content") or "").split())
            if not text:
                continue
            if len(text) > _VISITOR_TURN_CHARS:
                text = text[: _VISITOR_TURN_CHARS - 3].rstrip() + "..."
            user_turns.append(text)

        user_turns = user_turns[-_VISITOR_TURNS_MAX:]
        if not user_turns:
            return ""

        bullets = "\n".join("- " + t for t in user_turns)
        return (
            "WHAT THIS VISITOR HAS TOLD US SO FAR:\n"
            + bullets
            + "\n"
            + "Use this to reason about their situation. Do not quote it back verbatim."
        )

    @staticmethod
    def _pick_source_link(relevant: List[Dict[str, Any]]) -> Optional[Dict[str, str]]:
        """Choose the source to attribute a public answer to.

        Prefers the highest-scoring chunk that carries a URL. Any chunk whose
        source_url is on the /all-services page — service_overview,
        sub-services, individual service pages, all-services itself — gets the
        generic label "Abacus Digital services" rather than the chunk's own
        raw title. A crawler-derived title like "Services" or "Home" is not a
        useful label, and a full-list answer attributed to whichever single
        section happened to score highest is misleading.

        Only when the winning chunk is from a genuinely different page (a
        blog post, the contact page, the homepage) does the chunk's own
        title get used.
        """
        for r in relevant:
            meta = r["metadata"] or {}
            url = meta.get("source_url")
            if not url:
                continue

            section = (meta.get("section") or "").lower()
            service = (meta.get("service") or "").lower()

            if (
                section == "service_overview"
                or service in ("all", "all-services")
                or "/all-services" in url
            ):
                label = "Abacus Digital services"
            else:
                label = meta.get("title") or "Learn more"

            return {"label": label, "url": url}

        return None

    async def answer(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Answer a prospect question using public retrieval plus merged validation."""

        # Deterministic short-circuit: the inverted service-list question has
        # an obvious answer and does not benefit from retrieval or the LLM.
        if self._is_negative_service_question(query):
            return self._negative_service_answer_result()

        # Deterministic short-circuit: the "why shouldn't I use you" question
        # invites editorialising that isn't in the KB. Answer it with the
        # actual fit signals instead.
        if self._is_negative_fit_question(query):
            return self._negative_fit_answer_result()

        # Cache lookup — identical normalized query returns the same reply.
        cached = _cache_get(query)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        results = await self._search(query=query, top_k=top_k)

        # Negative-framed queries score lower against positive chunks. Use a
        # lower floor for them so the LLM has a chance to answer. The evidence
        # validator is still the final gate.
        floor = _NEGATIVE_QUERY_FLOOR if self._is_negative_framed_query(query) else self.min_relevance_score
        relevant = [r for r in results if r["score"] >= floor]

        if not relevant:
            return self._no_answer_result()

        context_parts: List[str] = []
        sources: List[str] = []

        for r in relevant:
            context_parts.append(r["text"])
            meta = r["metadata"] or {}
            label = meta.get("title") or meta.get("service") or meta.get("source") or ""
            if label and label != "general" and label not in sources:
                sources.append(label)

        context = "\n\n---\n\n".join(context_parts)
        source_link = self._pick_source_link(relevant)

        # Built by concatenation, never .format() or an f-string: retrieved
        # text and visitor text can contain braces.
        visitor_block = self._visitor_context_block(conversation_history)

        system_prompt = (
            SYSTEM_PROMPT_BASE
            + "\n\n" + _KB_FACTS_SUPPLEMENT
            + "\n\nRETRIEVED CONTEXT (use ONLY this information to answer):\n"
            + context
        )
        if visitor_block:
            system_prompt += "\n\n" + visitor_block
        system_prompt += "\n\n" + _PUBLIC_RAG_INSTRUCTIONS

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if conversation_history:
            messages.extend(conversation_history[-6:])
        messages.append({"role": "user", "content": query})

        result = await llm_router.generate(
            messages=messages,
            task_type="rag_answer",
            temperature=0.5,
            max_tokens=800,
        )

        draft = (result.get("content") or "").strip()
        if not draft:
            return self._no_answer_result()

        # Grounding validation is mandatory for all public RAG answers.
        try:
            validation = await self._run_evidence_validation(
                validator=evidence_validator,
                query=query,
                draft_answer=draft,
                evidence=relevant,
            )
        except Exception:
            logger.exception("Evidence validation failed (fail-closed)")
            validation = {"status": "unsupported", "confidence": 0.0, "safe_answer": "", "cost": 0.0}
        status = (validation or {}).get("status", "unsupported")

        if status == "unsupported":
            return {
                "answer": NO_ANSWER_RESPONSE,
                "sources": [],
                "source_link": None,
                "model_used": result.get("model_used", "none"),
                "cost": float(result.get("cost", 0.0) or 0.0) + float((validation or {}).get("cost", 0.0) or 0.0),
                "grounded": False,
                "validation_status": status,
                "validation_confidence": (validation or {}).get("confidence", 0.0),
                "validation_cost": (validation or {}).get("cost", 0.0),
            }

        answer = draft if status == "supported" else (validation.get("safe_answer") or "")

        # Optional relevance pass (best-effort). Grounding remains the gate.
        relevance = "specific"
        relevance_cost = 0.0
        if status == "supported" and hasattr(evidence_validator, "validate_relevance"):
            try:
                rel_fn = getattr(evidence_validator, "validate_relevance")
                try:
                    relevance_result = await rel_fn(query=query, draft_answer=answer, evidence=relevant)
                except TypeError:
                    raw = getattr(rel_fn, "__func__", None)
                    relevance_result = await (raw(query=query, draft_answer=answer, evidence=relevant) if raw else rel_fn(evidence_validator, query=query, draft_answer=answer, evidence=relevant))
            except Exception:
                relevance_result = {"relevance": "specific", "cost": 0.0}
            relevance = (relevance_result or {}).get("relevance", "specific")
            relevance_cost = float((relevance_result or {}).get("cost", 0.0) or 0.0)
            if relevance in ("generic", "partial", "off_topic"):
                regen_instruction = (
                    "\n\nThe previous draft answered generically. Rewrite it so the "
                    "FIRST SENTENCE is about the specific subject the visitor asked "
                    "about. Then add one thing, then stop. Do not start with 'we "
                    "work across', 'we offer', or any generic company statement."
                    " Do NOT invent facts to pad the answer. If the retrieved "
                    "context doesn't give you a specific fact, ask the visitor a "
                    "question, or pivot to what you do know."
                )
                messages_regen = list(messages)
                messages_regen[0] = {
                    "role": "system",
                    "content": messages[0]["content"] + regen_instruction,
                }
                try:
                    regen_result = await llm_router.generate(
                        messages=messages_regen,
                        task_type="rag_answer",
                        temperature=0.6,
                        max_tokens=500,
                    )
                    regen_draft = (regen_result.get("content") or "").strip()
                    if regen_draft:
                        regen_check = await evidence_validator.validate(
                            query=query,
                            draft_answer=regen_draft,
                            evidence=relevant,
                        )
                        relevance_cost += float(regen_check.get("cost", 0.0) or 0.0)
                        if regen_check.get("status") == "supported":
                            answer = regen_draft
                            result = regen_result
                            validation = regen_check
                            status = "supported"
                except Exception:
                    logger.exception("Relevance regen failed")

        final = {
            "answer": answer,
            "sources": sources[:4],
            "source_link": source_link,
            "model_used": result.get("model_used", "none"),
            "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0) + relevance_cost,
            "grounded": True,
            "validation_status": status,
            "validation_confidence": validation.get("confidence", 0.0),
            "validation_cost": float(validation.get("cost", 0.0) or 0.0) + relevance_cost,
        }
        _cache_set(query, final)
        return final

    async def answer_for_client(
        self,
        query: str,
        client_id: str,
        client_name: str,
        client_company: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Answer an authenticated client question from the client index only."""
        try:
            results = await vector_store.search_client(query=query, client_id=client_id, top_k=top_k)
        except EmbeddingError as e:
            logger.error(f"Client retrieval unavailable: {e}")
            results = []
        relevant = [r for r in results if r["score"] >= self.min_relevance_score]

        if not relevant:
            return {
                "answer": "",
                "sources": [],
                "model_used": "none",
                "cost": 0.0,
                "grounded": False,
                "validation_status": "unsupported",
                "validation_confidence": 0.0,
                "validation_cost": 0.0,
            }

        context = "\n\n---\n\n".join(r["text"] for r in relevant)
        sources = []
        for r in relevant:
            label = (r["metadata"] or {}).get("project_name")
            if label and label not in sources:
                sources.append(label)

        system_prompt = CLIENT_SUPPORT_SYSTEM_PROMPT.format(
            client_name=client_name or "there",
            client_company=client_company or "your company",
            context=context,
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if conversation_history:
            messages.extend(conversation_history[-6:])
        messages.append({"role": "user", "content": query})

        result = await llm_router.generate(
            messages=messages,
            task_type="client_support",
            temperature=0.3,
            max_tokens=700,
        )

        draft = (result.get("content") or "").strip()
        if not draft:
            return {
                "answer": "",
                "sources": sources,
                "model_used": result.get("model_used", "none"),
                "cost": result.get("cost", 0.0),
                "grounded": False,
                "validation_status": "unsupported",
                "validation_confidence": 0.0,
                "validation_cost": 0.0,
            }

        try:
            _validate = getattr(evidence_validator, "validate", None) or getattr(evidence_validator, "validate_answer")
            validation = await _validate(
                query=query,
                draft_answer=draft,
                evidence=relevant,
            )
        except Exception:
            logger.exception("Client evidence validation failed (fail-closed)")
            validation = {"status": "unsupported", "confidence": 0.0, "safe_answer": "", "cost": 0.0}

        if (validation or {}).get("status", "unsupported") == "unsupported":
            return {
                "answer": "",
                "sources": [],
                "model_used": result.get("model_used", "none"),
                "cost": float(result.get("cost", 0.0) or 0.0) + float((validation or {}).get("cost", 0.0) or 0.0),
                "grounded": False,
                "validation_status": "unsupported",
                "validation_confidence": (validation or {}).get("confidence", 0.0),
                "validation_cost": (validation or {}).get("cost", 0.0),
            }

        answer = draft if (validation or {}).get("status") == "supported" else ((validation or {}).get("safe_answer") or "")

        return {
            "answer": answer,
            "sources": sources,
            "model_used": result.get("model_used", "none"),
            "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0),
            "grounded": True,
            "validation_status": validation["status"],
            "validation_confidence": validation.get("confidence", 0.0),
            "validation_cost": validation.get("cost", 0.0),
        }

    async def retrieve_context(self, query: str, top_k: int = 5) -> str:
        results = await self._search(query=query, top_k=top_k)
        relevant = [r for r in results if r["score"] >= self.min_relevance_score]
        return "\n\n---\n\n".join(r["text"] for r in relevant[:top_k])

    async def match_services(self, description: str) -> List[Dict[str, Any]]:
        results = await self._search(
            query=description,
            top_k=8,
            filter_metadata={"section": "service_overview"},
        )

        services = []
        seen = set()
        for r in results:
            service_name = (r["metadata"] or {}).get("service", "")
            if service_name and service_name not in seen and r["score"] >= 0.3:
                seen.add(service_name)
                services.append({
                    "service": service_name,
                    "relevance": round(r["score"], 3),
                    "description": r["text"][:200],
                })

        return services


rag_engine = RAGEngine()



