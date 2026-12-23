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
- _naturalize_answer() is the deterministic backstop: it drops any sentence that
  narrates retrieval and strips a leading "However,"-style connective.

LINK CONTRACT:
- The LLM NEVER writes URLs or markdown links. It writes service names as
  plain text. The linkifier in knowledge_base.py wraps them at the end of
  the turn. This eliminates the doubled-bracket and split-URL failures that
  occurred when the LLM tried to linkify a compound name like
  "Social Media Marketing & Management".
- The one exception is the deterministic work/blog answer, which links real
  retrieved page URLs straight from chunk metadata (never written by the LLM).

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

DETERMINISTIC FACT ANSWERS (no LLM, no retrieval invention):
- Service-list questions return the complete official service lineup — derived
  from config's OFFICIAL_SERVICE_LINES when its shape is recognised, otherwise
  the verified seven-line fallback — never a subset of whatever chunks happened
  to be retrieved.
- Location questions return the verified Kolkata, India fact.
- Work / portfolio / testimonial / blog questions are answered ONLY from real
  retrieved website pages (title + URL from chunk metadata + a snippet of the
  chunk text). If none are retrieved, the answer says so honestly. Nothing is
  invented: no client names, case studies, testimonials, results, or metrics.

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

import asyncio
import html
import inspect
import logging
import re
import time as _time
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse

from .config import SYSTEM_PROMPT_BASE, CLIENT_SUPPORT_SYSTEM_PROMPT, LINK
from .company_profile import is_company_information_question
from .company_profile import MANUFACTURING_KNOWLEDGE, mentions_manufacturing
from .company_profile import (
    COMPANY_CLIENT_MARKETS,
    COMPANY_HEADQUARTERS,
    COMPANY_POSITIONING,
    OFFICIAL_SERVICE_NAMES,
    company_identity_answer,
    company_location_answer,
    company_markets_answer,
    company_negative_services_answer,
    company_services_answer,
    get_official_service_names,
    is_company_identity_question,
    is_location_question,
    is_markets_question,
    is_service_list_question,
    is_work_proof_question,
)
from .vector_store import vector_store
from .llm_router import llm_router
from .embeddings import EmbeddingError
from .evidence_validator import evidence_validator

# OFFICIAL_SERVICE_LINES is the authoritative canonical lineup. It may or may
# not be present in config depending on how that file is versioned; we import
# defensively so this module always loads. If absent, the builder helpers fall
# back to the verified seven-line strings below.
try:
    from .config import OFFICIAL_SERVICE_LINES as _OFFICIAL_SERVICE_LINES
except ImportError:
    _OFFICIAL_SERVICE_LINES = None

logger = logging.getLogger(__name__)
# httpx logs full request URLs at INFO, including the Gemini API key.
logging.getLogger("httpx").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# KB FACTS SUPPLEMENT
# ---------------------------------------------------------------------------
# Facts the LLM may use verbatim. Kept tight: only stable company facts that
# never change between deployments. Dynamic proof (case studies, testimonials,
# blog posts) is always retrieved, never listed here.

_KB_FACTS_SUPPLEMENT = (
    "\nFACT — LOCATION:\n"
    "Abacus Digital is physically based in " + COMPANY_HEADQUARTERS + ". That is our\n"
    "headquarters. We work with clients across " + COMPANY_CLIENT_MARKETS + ", and\n"
    "most of our partnerships are remote - but the US and Europe are where our\n"
    "clients are, not where we are. Our base is Kolkata.\n\n"
    "FACT — POSITIONING:\n"
    "We are a " + COMPANY_POSITIONING + ", not a one-off vendor. We work hand in\n"
    "hand with clients, set goals together, and stay accountable beyond delivery.\n"
    "This is what separates us from an agency that ships an asset and disappears.\n\n"
    "FACT — FOUNDING:\n"
    "Abacus Digital was founded in 2001 as an engineering consultancy serving US\n"
    "clients. Over the last few years we expanded into digital transformation -\n"
    "web, AI, automation, cybersecurity, and the rest of our service lines. The\n"
    "engineering roots are still the centre of how we work: precision,\n"
    "documentation, follow-through.\n\n"
    "FACT — TEAM SIZE:\n"
    "Abacus Digital has between 10 and 50 people, mostly engineers and technical\n"
    "staff. Small enough that every project has senior oversight; large enough\n"
    "to run several engagements in parallel.\n\n"
    "FACT — SERVICE LINEUP:\n"
    "Our full official service lineup covers: " + ", ".join(OFFICIAL_SERVICE_NAMES) + ".\n\n"
    "FACT — SOCIAL MEDIA:\n"
    "Our Social Media Marketing & Management work is about building brand value,\n"
    "not just posting. We help brands earn attention and shape how the market\n"
    "sees them.\n"
)

NO_ANSWER_RESPONSE = (
    "I don't have a verified answer on that one, and I'd rather not guess. "
    "Our team can confirm it for you through " + LINK["contact"] + "."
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


def _norm_query(query: str) -> str:
    """Lowercase, straighten apostrophes, drop punctuation, collapse spaces."""
    t = (query or "").lower().replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    return " ".join(t.split())


# ---------------------------------------------------------------------------
# Canonical service lineup builders
# ---------------------------------------------------------------------------
# The two static answer strings below are the ground truth for the current
# seven-line lineup. If OFFICIAL_SERVICE_LINES is importable AND has a shape we
# recognise (list[str], list[tuple], list[dict] with 'name'/'title'), the
# builders return a lineup derived from it, so the answer always reflects the
# canonical config. If not, the builders return the hardcoded answer verbatim.

_COUNT_WORDS: Dict[int, str] = {
    2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
}

_SERVICE_LINEUP_ANSWER = company_services_answer()
_NEGATIVE_SERVICE_ANSWER = company_negative_services_answer()


def _canonical_service_names() -> List[str]:
    """Return the approved official service names from the central profile."""
    return get_official_service_names()


def _join_names(names: List[str]) -> str:
    """Join service names into a natural English list."""
    if len(names) == 2:
        return names[0] + " and " + names[1]
    return ", ".join(names[:-1]) + ", and " + names[-1]


def _build_service_lineup_answer() -> str:
    """Return the complete approved service lineup with clean links."""
    return company_services_answer()


def _build_negative_service_answer() -> str:
    """Return the inverted-service-list answer from the approved profile."""
    return company_negative_services_answer()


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

# ---------------------------------------------------------------------------
# Service-list questions: always the complete official lineup
# ---------------------------------------------------------------------------
# Retrieval returns a handful of chunks, so an LLM answer to "what services do
# you offer" lists whichever services happened to score highest. The official
# lineup is fixed (see knowledge_base.SERVICE_URLS), so answer it directly.
# Service names are linkified by knowledge_base.linkify_services at the end of
# the turn.

# Matched against _norm_query(). A qualifier between "what" and "services"
# ("what AI services do you offer") deliberately does NOT match: that is a
# specific question and goes through retrieval.
_SERVICE_LIST_PATTERNS: tuple = (
    r"^(?:what|which)(?: all| other| are the| are your| are all the)? services\b",
    # "what are (all of) your services" — added. Pattern 1 above requires
    # "services" to follow the optional group immediately, so "what are all
    # your services" was missing.
    r"^what are (?:all )?(?:of )?(?:your |the )?services\b",
    r"\b(?:list|show|tell me|give me)(?: me)?(?: about)?(?: all)?(?: of)?"
    r"(?: your| the| our| abacus(?: digital)?(?:'s)?) services\b",
    r"\b(?:complete|full|entire) (?:list|range|lineup) of (?:your |our |the )?services\b",
    r"\ball (?:of )?(?:your|the) services\b",
    r"^what do you (?:guys )?(?:offer|provide)$",
    r"^see (?:all |other |more )?(?:of )?(?:your |our )?services$",
)

# ---------------------------------------------------------------------------
# Location questions (verified fact: Kolkata, India)
# ---------------------------------------------------------------------------

_LOCATION_MARKERS_RAG: tuple = (
    "headquarter",
    "head office",
    "where are you based",
    "where are you located",
    "where are u based",
    "where r u based",
    "where is abacus",
    "where is your office",
    "where's your office",
    "wheres your office",
    "where is your company",
    "which city are you",
    "where do you operate from",
    # --- phrasings that used to slip through to RAG ---
    "where is the company based",
    "where is the company located",
    "where's the company based",
    "wheres the company based",
    "where is abacus based",
    "where is abacus located",
    "where is abacus digital based",
    "where is abacus digital located",
    "where are you from",
    "where are you headquartered",
    "where is abacus headquartered",
    "where is abacus digital headquartered",
    "where is your team based",
    "where is your team located",
    "where are your offices",
    "where are your teams",
    "what city are you",
    "what city is abacus",
    "what city is the company",
    "what city are you based",
    "are you based in india",
    "are you based in kolkata",
    "are you an indian company",
    "are you an india based company",
    "are you a us company",
    "are you based in the us",
    "is abacus based in india",
    "is abacus digital based in india",
)
_LOCATION_FACT_ANSWER = company_location_answer()

# ---------------------------------------------------------------------------
# Work / portfolio / testimonial / blog questions
# ---------------------------------------------------------------------------
# Answered only from real retrieved website pages. Titles and URLs come from
# chunk metadata; the description is the chunk's own text. Nothing is invented.

_WORK_QUESTION_PATTERNS: tuple = (
    r"\b(?:your|ur) (?:past |previous |recent )?(?:work|works|portfolio|projects|"
    r"case stud(?:y|ies)|testimonials?|reviews|references|success stor(?:y|ies))\b",
    r"\bcase stud(?:y|ies)\b",
    r"\btestimonials?\b",
    r"\bportfolio\b",
    r"\bexamples? of (?:your|the|abacus(?: digital)?(?:'s)?) (?:work|projects|websites)\b",
    r"\b(?:show|share|see|send) (?:me )?(?:some |a few |any )?(?:examples?|samples?|proof)\b",
    r"\bclient (?:reviews?|feedback|stories)\b",
    r"\bwork you(?:'ve| have) (?:done|delivered|built)\b",
    r"\bblogs?\b",
    r"\b(?:your|latest|recent) articles?\b",
)
# "Do you write blogs for clients?" is a service question, not a request for ours.
_WORK_EXCLUDE_PATTERN = (
    r"\b(?:do you|can you|could you|will you)\b.{0,30}\b(?:write|writing|create|manage|"
    r"offer|provide|build|design)\b.{0,20}\b(?:blogs?|articles?)\b"
)
_WORK_FLOOR = 0.20
_WORK_URL_HINTS: tuple = (
    "/blog", "case-stud", "case_stud", "casestud", "portfolio", "/work",
    "testimonial", "success-stor", "/project", "/insights", "/resources",
    # real testimonial / review / our-work pages
    "/client", "/review", "/feedback", "/stories",
    "our-work", "our_work", "ourwork", "customer-stor",
)
_BLOG_INDEX_URL = "https://www.abacusdigital.net/blog"
_WORK_MAX_ITEMS = 4
_WORK_INDEX_PATHS = frozenset({
    "/", "/blog", "/resources", "/all-services", "/contact", "/contact-us",
})

# ---------------------------------------------------------------------------
# Retrieval narration backstop
# ---------------------------------------------------------------------------
# Broadened to cover the phrases that used to slip through to the orchestrator
# (or past it, on the deterministic work_proof path). This is the deterministic
# contract: no sentence containing these strings reaches a visitor.

_RETRIEVAL_NARRATION_MARKERS: tuple = (
    "the evidence",
    "evidence shows",
    "evidence suggests",
    "evidence indicates",
    "retrieved",
    "provided information",
    "information provided",
    "provided context",
    "context provided",
    "the knowledge base",
    "the context shows",
    "sources provided",
    "based on the provided",
    "based on the information",
    # Phrases previously only caught by the orchestrator's _strip_kb_leak
    "as an ai",
    "as a language model",
    "language model",
    "virtual assistant",
    "i was able to find",
    "i was unable to find",
    "i found the following",
    "the search returned",
    "the search results",
    "the documents provided",
    "the retrieved evidence",
    "the retrieved documents",
    "the retrieved context",
    "the retrieved information",
    "i don't have information about",
    "i do not have information about",
    "there is no information",
    "no information about",
    "no information on",
    "is not mentioned in",
    "is not specified in",
    "does not specify",
    "does not contain information",
)
_LEADING_CONNECTIVE_RE = re.compile(
    r"^\s*(?:however|additionally|furthermore|moreover|in addition|that said|"
    r"that being said|also)\b[,:]?\s+",
    re.IGNORECASE,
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
    "- When the retrieved context does not cover a specific point, say so "
    "briefly and plainly (for example: \"I don't have confirmed details on "
    "that\"), and point the visitor to " + LINK["contact"] + " only when the "
    "team needs to confirm a missing detail that matters to the answer. Do "
    "not append contact or booking links to a normal answer. Do not explain "
    "what your sources do or do not contain. Do not guess, and do not turn "
    "the gap into a sales pitch or discovery question.\n"
    "- If the visitor asks several questions in one message, answer every "
    "supported part briefly and say which specific part needs team "
    "confirmation.\n"
    "- If the question is based on a false claim you can refute with what you "
    "know, correct the record in one clause and move on.\n"
    "- Never invent numbers, project counts, client names, customer outcomes, "
    "comparative claims, certifications, guarantees, dedicated contacts, "
    "support commitments, delivery promises, or pricing.\n"
    "- Distinguish current focus from proven past experience. Serving SMBs in "
    "the US and Europe, or focusing on manufacturing, does not by itself prove "
    "completed work for manufacturing clients there. Claim prior experience "
    "only when the retrieved evidence states it directly; otherwise say what "
    "the evidence supports and that specific past experience needs team "
    "confirmation.\n"
    "- For delivery, process, and support questions, describe only documented "
    "steps or commitments. Never promise on-time delivery, fixed timelines, "
    "response times, or dedicated staffing unless the evidence states them.\n"
    "- If the visitor asks about our work, portfolio, case studies, "
    "testimonials, or blog posts, describe only items that actually appear in "
    "the retrieved context, by their plain titles. Clearly distinguish a "
    "genuine case study from a general educational blog article. Never invent "
    "client names, projects, results, testimonials, or metrics. If nothing "
    "relevant was retrieved, say plainly that you can't point to a specific "
    "example right now — do not make one up and do not turn it into a sales "
    "pitch.\n"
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
    "- Every reply answers what the visitor just asked first. Give the "
    "minimum complete answer and stop. Add extra context only when it is "
    "directly useful; never pad a factual answer with a marketing intro, a "
    "repeated company description, or an unsolicited qualification question. "
    "Never restate the question. Never narrate the retrieval.\n"
    "- Speak as \"we\", \"us\", \"our\" — you ARE Abacus Digital. Address the "
    "visitor as \"you\". Never say \"our clients\" when you mean \"you\".\n"
    "- Sound like a consultant across the table, not a brochure. Quiet "
    "confidence: \"yes, that's a common thing we fix\", \"we build for "
    "conversion, not for decoration\".\n"
    "- Sound like a knowledgeable receptionist speaking, not a summary of web "
    "pages. Put what you know in your own words. Never copy a retrieved "
    "heading, bullet fragment, or tagline verbatim as your answer.\n"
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
    "- FORBIDDEN opening connectives: never start a reply with \"However,\", "
    "\"Additionally,\", \"Furthermore,\", \"Moreover,\", \"Based on...\", or "
    "\"According to...\". The first word of your reply is part of the answer "
    "itself.\n"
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
    "- Use this framing when the visitor asks what kind of company we are, how "
    "we differ, or how we work. Do not repeat it in every reply, and do not "
    "add it to direct factual answers about location, history, process, "
    "support, or experience.\n"
    "- Where it fits naturally, use partnership language once at most: 'work "
    "alongside', 'set goals together', 'stay accountable', 'long-term'. It "
    "should read as voice, not as a slogan.\n"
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
    "human really is needed. Do not end every reply with an ask or a "
    "booking suggestion. Never ask for the visitor's name, email, or "
    "business details; that is handled elsewhere.\n"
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
    "- When you don't have confirmed details on a specific point, say so "
    "briefly in plain language, then point to " + LINK["contact"] + ". For "
    "example: \"I don't have confirmed details on our ongoing support terms. "
    "You can check with our team at [our contact page](https://www.abacusdigital.net/contact).\"\n"
    "  Do not add a discovery-call pitch. Do not ask a question back.\n"
    "- Never use any of these openings: \"The provided information\", \"The "
    "provided evidence\", \"The retrieved context\", \"The knowledge base\", "
    "\"Based on what I have\", \"According to my sources\". Ever. Not one.\n"
    "- When you can partially answer, give the supported part and say briefly "
    "that the rest needs team confirmation. Never explain what the evidence "
    "does or doesn't contain."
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
    "- Only when the latest message is a direct follow-up about the same "
    "situation the visitor described, reflect it back in ONE short sentence "
    "before answering. Example: \"So the bottleneck isn't traffic — you "
    "already have the traffic.\"\n"
    "- Never bring previous topics into an unrelated or standalone later "
    "question. Do this once per conversation at most."
)

_RAG_SECTION_HISTORY = (
    "CONVERSATION HISTORY:\n"
    "- Use earlier turns only to resolve references or follow-ups in the "
    "latest message.\n"
    "- If the latest message is a new, casual, or unrelated question, answer "
    "only that question. Do not mention the earlier project, discovery "
    "conversation, website, or services.\n"
    "- Reuse a known company fact or introduction only when it is relevant to "
    "the latest question. Do not repeat the same introduction, location, or "
    "positioning in every turn."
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
    + "\n\n"
    + _RAG_SECTION_HISTORY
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
    async def _run_relevance_validation(*, validator, query: str, draft_answer: str, evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
        fn = getattr(validator, "validate_relevance", None)
        if fn is None:
            return {"relevance": "specific", "checked": True, "cost": 0.0}
        raw = getattr(fn, "__func__", None)
        attempts = [
            lambda: fn(query=query, draft_answer=draft_answer, evidence=evidence),
            lambda: fn(query, draft_answer, evidence),
        ]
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
        raise AttributeError("relevance validator call failed")

    @staticmethod
    def _heuristic_relevance_check(query: str, draft_answer: str) -> str:
        """Deterministic fallback relevance check when the LLM relevance check fails."""
        q_lower = " ".join((query or "").lower().split())
        a_lower = " ".join((draft_answer or "").lower().split())
        if not a_lower:
            return "off_topic"
        generic_openers = (
            "we work across",
            "we offer seven",
            "we are a digital growth",
            "we're a digital growth",
            "abacus digital is a",
            "we partner with small and mid-sized",
        )
        asking_about_company = any(
            p in q_lower for p in ("what do you do", "services", "who are you", "about abacus", "what kind of company")
        )
        if not asking_about_company and any(a_lower.startswith(op) for op in generic_openers):
            return "generic"
        stop = frozenset({
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "does", "do", "did", "can", "could", "would", "should", "will", "with",
            "from", "that", "this", "these", "those", "have", "has", "had", "about",
            "your", "you", "they", "their", "them", "abacus", "digital", "please",
        })
        q_words = [w for w in re.findall(r"[a-z]{4,}", q_lower) if w not in stop]
        if q_words and not any(w in a_lower for w in q_words):
            return "off_topic"
        return "specific"

    @staticmethod
    def _is_followup_query(query: str) -> bool:
        """True only for queries that depend on the previous turn.

        Standalone questions (for example "Are you a chicken?" or "Where is
        this company located?") must not inherit an earlier topic just because
        they are short.
        """
        q = " ".join((query or "").strip().lower().split())
        if not q:
            return False
        if re.match(
            r"^(?:and|also|but|so|then|what about|how about|what else|"
            r"anything else|tell me more|more about|more on|why|how so)\b",
            q,
        ):
            return True
        words = re.findall(r"[a-z']+", q)
        standalone_nouns = {
            "company", "team", "business", "website", "service", "services",
            "firm", "organization", "organisation", "abacus",
        }
        for i, word in enumerate(words):
            if word in {"it", "its", "they", "them", "their", "those", "these", "there"}:
                return True
            if word in {"that", "this"}:
                nxt = words[i + 1] if i + 1 < len(words) else ""
                if nxt not in standalone_nouns:
                    return True
        if len(words) <= 3 and not re.match(
            r"^(?:what|who|where|when|why|how|do|does|did|is|are|can|could|"
            r"would|will|should|have|has)\b",
            q,
        ):
            return True
        return False

    @staticmethod
    def _build_retrieval_query(
        query: str,
        conversation_history: Optional[List[Dict[str, str]]],
    ) -> str:
        """Enrich only genuinely referential follow-up queries with prior context."""
        q = (query or "").strip()
        if not q or not conversation_history:
            return q
        if not RAGEngine._is_followup_query(q):
            return q
        prev_user = [
            " ".join(str(m.get("content") or "").split())
            for m in conversation_history
            if (m or {}).get("role") == "user" and (m or {}).get("content")
        ]
        if not prev_user:
            return q
        last_topic = prev_user[-1]
        if last_topic.lower() == q.lower():
            if len(prev_user) >= 2:
                last_topic = prev_user[-2]
            else:
                return q
        return f"{last_topic[:120]} {q}".strip()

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
        """Deterministic answer for the inverted service-list question.

        Config-driven when OFFICIAL_SERVICE_LINES is available and recognised;
        otherwise the verified seven-line negative answer.
        """
        return {
            "answer": _build_negative_service_answer(),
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
    def _service_lineup_result() -> Dict[str, Any]:
        """Deterministic complete service lineup (never a retrieval subset).

        Config-driven when OFFICIAL_SERVICE_LINES is available and recognised;
        otherwise the verified seven-line lineup.
        """
        return {
            "answer": _build_service_lineup_answer(),
            "sources": [],
            "source_link": {
                "label": "Abacus Digital services",
                "url": "https://www.abacusdigital.net/all-services",
            },
            "model_used": "service_lineup",
            "cost": 0.0,
            "grounded": True,
            "validation_status": "supported",
            "validation_confidence": 1.0,
            "validation_cost": 0.0,
        }

    @staticmethod
    def _location_result() -> Dict[str, Any]:
        """Deterministic verified-location answer (Kolkata, India)."""
        return RAGEngine._company_profile_result(company_location_answer(), model_used="template")

    @staticmethod
    def _company_profile_result(answer: str, model_used: str = "static_company_knowledge") -> Dict[str, Any]:
        """Deterministic grounded result for a stable approved company fact."""
        return {
            "answer": answer,
            "sources": [],
            "source_link": None,
            "model_used": model_used,
            "cost": 0.0,
            "grounded": True,
            "validation_status": "supported",
            "validation_confidence": 1.0,
            "validation_cost": 0.0,
        }

    @staticmethod
    def _profile_facts_evidence(query: str) -> Optional[Dict[str, Any]]:
        """Approved company-profile facts relevant to a profile question.

        These are the same stable facts supplied in the prompt supplement. They
        are returned as a grounded evidence item so multi-part questions about
        the company can be synthesized and validated without weakening the
        evidence gate.
        """
        q = " ".join((query or "").lower().split())
        if not q:
            return None
        sections: List[str] = []
        if re.search(
            r"\b(?:where|which city|which country)\b.*\b(?:based|located|"
            r"headquarter|team|office|from)\b|\bheadquarter",
            q,
        ):
            sections.append(
                "Location: Abacus Digital is headquartered in Kolkata, India. "
                "We partner with small and mid-sized businesses across the US "
                "and Europe, supporting their digital growth and technology needs."
            )
        if re.search(
            r"\bfounded\b|\bfounding\b|\bestablished\b|\bstarted\b|"
            r"\bhow long\b|\boperating\b|\bin business\b|\bhow old\b|"
            r"\bhistory\b|\bcompany age\b",
            q,
        ):
            sections.append(
                "Founding: Abacus Digital was founded in 2001 as an engineering "
                "consultancy serving US clients. Over the last few years we "
                "expanded into digital transformation — web, AI, automation, "
                "cybersecurity, and the rest of our service lines."
            )
        if re.search(
            r"\bteam size\b|\bhow many (?:people|employees|staff|engineers)\b|"
            r"\bhow (?:big|large) (?:is|are) (?:your|the) team\b|"
            r"\byour team\b.*\b(?:size|big|large)\b",
            q,
        ):
            sections.append(
                "Team size: Abacus Digital has between 10 and 50 people, mostly "
                "engineers and technical staff."
            )
        if re.search(
            r"\bwho are you\b|\bwhat does (?:abacus(?: digital)?|your company) do\b|"
            r"\bwhat kind of company\b|\bwhat is abacus(?: digital)?\b|"
            r"\bestablished company\b",
            q,
        ):
            sections.append(
                "Company: Abacus Digital is a Digital Growth & Technology "
                "Management Partner headquartered in Kolkata, India. We work "
                "alongside small and mid-sized businesses across the US and "
                "Europe, helping them strengthen their digital presence, generate "
                "growth, and make technology work better for their business."
            )
        if re.search(r"\bmanufactur\w*", q):
            sections.append(
                "Manufacturing: Our manufacturing-relevant capability comes "
                "from Engineering Services: reverse engineering, 3D modeling, "
                "structural and flow analysis, civil design, and mechanical "
                "design. We serve SMBs in the US and Europe. Specific past "
                "manufacturing client projects are not confirmed in our "
                "published information."
            )
        if not sections:
            return None
        return {
            "text": "APPROVED COMPANY PROFILE FACTS:\n" + "\n".join(sections),
            "score": 0.95,
            "metadata": {
                "source": "company_profile",
                "section": "company_profile",
                "title": "Company profile",
            },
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
    def _is_service_list_question(query: str) -> bool:
        return is_service_list_question(query)

    @staticmethod
    def _is_multipart_query(query: str) -> bool:
        text = query or ""
        if text.count("?") >= 2:
            return True
        return bool(re.search(
            r"\b(?:and|also)\s+(?:where|what|when|who|which|how|why|do|does|"
            r"are|is|can|could|would|will|have)\b",
            text.lower(),
        ))

    @staticmethod
    def _is_location_question(query: str) -> bool:
        return is_location_question(query)

    @staticmethod
    def _is_company_identity_question(query: str) -> bool:
        return is_company_identity_question(query)

    @staticmethod
    def _is_markets_question(query: str) -> bool:
        return is_markets_question(query)

    @staticmethod
    def _is_work_question(query: str) -> bool:
        return is_work_proof_question(query)

    @staticmethod
    def _is_negative_framed_query(query: str) -> bool:
        lowered = " ".join((query or "").lower().split())
        return any(m in f" {lowered} " for m in _NEGATIVE_QUERY_MARKERS)

    @staticmethod
    def _naturalize_answer(text: str) -> str:
        """Deterministic backstop against retrieval narration.

        Drops any sentence that talks about "the evidence", "retrieved
        context", etc., and strips a leading "However,"-style connective.
        Line breaks are preserved. Returns "" if nothing usable is left.
        """
        if not text:
            return text
        lines_out: List[str] = []
        for line in text.split("\n"):
            if not line.strip():
                lines_out.append("")
                continue
            sentences = re.split(r"(?<=[.!?])\s+", line.strip())
            normalized_sentences = []
            for sentence in sentences:
                # Keep a validated partial-answer caveat, but remove the retrieval
                # machinery subject ("The retrieved information...").
                if "does not cover" in sentence.lower():
                    sentence = re.sub(
                        r"\b(?:the )?(?:retrieved|provided) (?:information|context|data)\b",
                        "the answer",
                        sentence,
                        flags=re.IGNORECASE,
                    )
                normalized_sentences.append(sentence)
            kept = [
                s for s in normalized_sentences
                if not any(m in s.lower() for m in _RETRIEVAL_NARRATION_MARKERS)
            ]
            if kept:
                lines_out.append(" ".join(kept))
        out = "\n".join(lines_out).strip()
        out = _LEADING_CONNECTIVE_RE.sub("", out, count=1)
        if out and out[0].islower():
            out = out[0].upper() + out[1:]
        return out

    @staticmethod
    def _normalize_work_url(url: str) -> str:
        """Return an absolute http(s) URL for a published work item."""
        u = str(url or "").strip()
        if u.startswith("/"):
            u = "https://www.abacusdigital.net" + u
        if not u.lower().startswith(("http://", "https://")):
            return ""
        return u

    @staticmethod
    def _clean_work_title(title: str, url: str) -> str:
        """Return a clean page title without crawl metadata or site suffixes."""
        t = html.unescape(str(title or ""))
        t = re.sub(r"(?s)<[^>]+>", " ", t)
        t = " ".join(t.split())
        t = re.sub(r"\s*\|\s*Abacus Digital.*$", "", t, flags=re.I).strip()
        t = re.sub(r"^Abacus Digital\s*\|\s*", "", t, flags=re.I).strip()
        if not t:
            t = (
                url.rstrip("/").rsplit("/", 1)[-1]
                .replace("-", " ").replace("_", " ").title()
            )
        return t.replace("[", "(").replace("]", ")")

    @staticmethod
    def _snippet(text: str, title: str = "") -> str:
        """Return one clean, concise sentence from a crawled chunk."""
        t = html.unescape(str(text or ""))
        t = re.sub(r"(?is)\(source:\s*[^)]+\)", " ", t)
        t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", t)
        t = re.sub(r"(?s)<[^>]+>", " ", t)
        t = re.sub(r"(?im)^\s*(?:source|url|title|crawl(?:ed)?|metadata)\s*:.*$", " ", t)
        t = re.sub(r"(?i)\b(?:source|url)\s*:\s*\S+", " ", t)
        t = re.sub(r"https?://\S+", " ", t)
        t = re.sub(r"[#*_`>]+", " ", t)
        t = " ".join(t.split())
        if title:
            cleaned_title = " ".join(str(title).split())
            if cleaned_title and t.lower().startswith(cleaned_title.lower()):
                t = t[len(cleaned_title):].lstrip(" -:|.\n")
        t = re.sub(r"^(?:source|url|title)\s*:\s*\S+\s*", "", t, flags=re.I)
        t = t.lstrip(" -|•·")
        if not t:
            return ""
        meta_openers = (
            "source:", "(source", "http://", "https://", "browse our resources",
            "explore insights", "latest stories", "latest", "blogs", "stories",
            "skip to content", "skip to main", "menu", "navigation", "home",
            "share this", "read more", "book a call", "contact us", "subscribe",
        )
        fallback = ""
        for sentence in re.split(r"(?<=[.!?])\s+", t):
            s = sentence.strip(" -|•·")
            if not s:
                continue
            low = s.lower()
            if any(low.startswith(op) for op in meta_openers):
                continue
            if len(s) < 35:
                continue
            if not fallback:
                fallback = s
            if not re.search(r"[.!?]$", s):
                continue
            if len(s) > 240:
                clipped = s[:240]
                cut = -1
                for sep in (". ", "; ", ": ", ", "):
                    idx = clipped.rfind(sep)
                    if idx >= 80:
                        cut = idx
                        break
                if cut >= 80:
                    s = clipped[:cut].rstrip(" ,;:")
                else:
                    s = clipped.rsplit(" ", 1)[0].rstrip(" ,;:")
                if not re.search(r"[.!?]$", s):
                    s += "."
            return s
        if fallback:
            s = fallback
            if len(s) > 240:
                s = s[:240].rsplit(" ", 1)[0].rstrip(" ,;:")
            if not re.search(r"[.!?]$", s):
                s += "."
            return s
        return ""

    async def _work_proof_result(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]],
    ) -> Dict[str, Any]:
        """Answer work / portfolio / testimonial / blog questions from real site pages.

        Titles and URLs come from retrieved chunk metadata and the description is
        the chunk's own text, so nothing is invented. Listing pages and duplicate
        URLs are removed. When nothing relevant is retrieved, the answer says so.
        """
        q = _norm_query(query)
        testimonial_requested = bool(
            re.search(r"\b(?:testimonial|review|reference|feedback)", q)
        )
        blog_only = bool(re.search(r"\b(?:blogs?|articles?)\b", q)) and not testimonial_requested
        base = self._build_retrieval_query(query, conversation_history)
        if blog_only:
            probes = [base, "Abacus Digital blog post"]
        else:
            probes = [
                base,
                "Abacus Digital case study",
                "Abacus Digital blog post",
                "client testimonial portfolio",
            ]
        batches = await asyncio.gather(
            *(self._search(query=p, top_k=5) for p in probes),
            return_exceptions=True,
        )

        hints = ("/blog",) if blog_only else _WORK_URL_HINTS
        best: Dict[str, Dict[str, Any]] = {}
        for batch in batches:
            if not isinstance(batch, list):
                continue
            for r in batch:
                meta = r.get("metadata") or {}
                url = self._normalize_work_url(meta.get("source_url"))
                if not url or (r.get("score") or 0.0) < _WORK_FLOOR:
                    continue
                parsed = urlparse(url)
                path = parsed.path.rstrip("/").lower() or "/"
                if path in _WORK_INDEX_PATHS:
                    continue
                hay = " ".join(
                    str(x or "")
                    for x in (url, meta.get("title"), meta.get("section"), meta.get("source"))
                ).lower()
                if not any(h in hay for h in hints):
                    continue
                key = parsed.scheme.lower() + "://" + parsed.netloc.lower() + path
                if key not in best or r["score"] > best[key]["score"]:
                    best[key] = r

        def _proof_priority(row: Dict[str, Any]) -> int:
            meta = row.get("metadata") or {}
            hay = " ".join(
                str(meta.get(k) or "")
                for k in ("source_url", "title", "section")
            ).lower()
            if any(
                h in hay
                for h in (
                    "case-stud", "case_stud", "casestud", "case study",
                    "testimonial", "review", "feedback", "success-stor",
                    "portfolio", "/work", "our-work", "/project",
                )
            ):
                return 0
            if "/blog" in hay:
                return 2
            return 1

        ranked = sorted(
            best.values(),
            key=lambda row: (_proof_priority(row), -(float(row.get("score") or 0.0))),
        )

        has_testimonial = any(
            any(
                token in (
                    str((r.get("metadata") or {}).get("source_url") or "")
                    + " "
                    + str((r.get("metadata") or {}).get("title") or "")
                ).lower()
                for token in ("testimonial", "review", "feedback")
            )
            for r in ranked
        )

        items: List[Dict[str, Any]] = []
        seen_titles = set()
        for r in ranked:
            meta = r.get("metadata") or {}
            url = self._normalize_work_url(meta.get("source_url"))
            if not url:
                continue
            title = self._clean_work_title(str(meta.get("title") or ""), url)
            title_key = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
            if not title_key or title_key in seen_titles:
                continue
            seen_titles.add(title_key)
            hay = " ".join(
                str(x or "")
                for x in (url, title, meta.get("section"), meta.get("source"))
            ).lower()
            url_path = urlparse(url).path.lower()
            # Don't promote an educational blog post to client proof just
            # because its title/body mentions "case study" or "portfolio".
            # A case study must be identifiable from its dedicated URL path.
            is_case_study = "/blog/" not in url_path and any(
                token in url_path
                for token in (
                    "case-stud", "case_stud", "casestud", "success-stor",
                    "portfolio", "/our-work/", "/work/", "/project/",
                )
            )
            snippet = self._snippet(r.get("text") or "", title)
            items.append({
                "url": url,
                "title": title,
                "snippet": snippet,
                "is_case_study": is_case_study,
            })
            if len(items) >= _WORK_MAX_ITEMS:
                break

        if not items:
            if testimonial_requested:
                answer = (
                    "I don't have a published client testimonial to share right "
                    "now. You can browse [our blog](" + _BLOG_INDEX_URL + ") "
                    "for our published articles."
                )
            else:
                answer = (
                    "I don't have a published case study or testimonial to share "
                    "right now. You can browse [our blog](" + _BLOG_INDEX_URL + ") "
                    "for our published articles."
                )
        else:
            has_case_study = any(item["is_case_study"] for item in items)
            bullets: List[str] = []
            for item in items:
                if item["is_case_study"]:
                    kind = "Case study"
                elif "/blog" in item["url"].lower():
                    kind = "Blog article"
                else:
                    kind = "Published work"
                detail = ""  # raw page snippets read as broken text
                bullets.append(
                    "- [" + item["title"] + "](" + item["url"] + ") — "
                    + kind + detail
                )
            if blog_only:
                intro = "Here are some recent articles from our blog:"
            elif testimonial_requested and not has_testimonial:
                intro = (
                    "I don't have a published client testimonial to share right "
                    "now. Here is genuine published work from our site:"
                )
            elif testimonial_requested and has_testimonial:
                intro = "Here's some published client proof from our site:"
            elif has_case_study and any("Blog article" in b for b in bullets):
                intro = (
                    "Here's genuine published work from our site. Case studies "
                    "are listed separately from general blog articles:"
                )
            elif has_case_study:
                intro = "Here are published case studies from our site:"
            elif not has_case_study and not blog_only:
                intro = (
                    "I don't have a published case study to list right now. "
                    "Here are articles from our blog; these are educational "
                    "posts, not client case studies:"
                )
            else:
                intro = "Here is genuine published work from our site:"
            answer = intro + "\n\n" + "\n".join(bullets)

        return {
            "answer": answer,
            "sources": [],
            "source_link": None,
            "model_used": "work_proof",
            "cost": 0.0,
            "grounded": True,
            "validation_status": "supported",
            "validation_confidence": 1.0,
            "validation_cost": 0.0,
        }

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

        # Orchestrator callers pass the full transcript, including the current
        # user turn. Remove that duplicate so history keeps real follow-up context.
        history = list(conversation_history or [])
        if history:
            last = history[-1] or {}
            last_text = " ".join(str(last.get("content") or "").lower().split())
            query_text = " ".join((query or "").lower().split())
            if last.get("role") == "user" and last_text == query_text:
                history = history[:-1]
        conversation_history = history or None

        # Deterministic short-circuit: the inverted service-list question has
        # an obvious answer and does not benefit from retrieval or the LLM.
        if self._is_negative_service_question(query):
            return self._negative_service_answer_result()

        # Deterministic short-circuit: the "why shouldn't I use you" question
        # invites editorialising that isn't in the KB. Answer it with the
        # actual fit signals instead.
        if self._is_negative_fit_question(query):
            return self._negative_fit_answer_result()

        # Single-fact deterministic answers must not hijack a multi-part
        # question that also asks for other information.
        if not self._is_multipart_query(query):
            # Deterministic short-circuit: verified location fact.
            if self._is_location_question(query):
                return self._location_result()

            # Deterministic short-circuit: "what services do you offer" gets the
            # complete official lineup, not a subset of retrieved chunks.
            if self._is_service_list_question(query):
                return self._service_lineup_result()

            # Stable approved company facts: identity and client markets.
            if self._is_company_identity_question(query):
                return self._company_profile_result(company_identity_answer(query))
            if self._is_markets_question(query):
                return self._company_profile_result(company_markets_answer())

        # Work / portfolio / testimonial / blog questions: real site pages only.
        if self._is_work_question(query):
            return await self._work_proof_result(query, conversation_history)

        # History is only used when the latest query genuinely depends on it.
        # A standalone or unrelated later question must not inherit an earlier
        # topic or project conversation.
        followup_history = (
            conversation_history
            if conversation_history and self._is_followup_query(query)
            else None
        )

        # Cache lookup — only for standalone queries that do not depend on history.
        use_cache = not followup_history
        if use_cache:
            cached = _cache_get(query)
            if cached is not None:
                cached_copy = dict(cached)
                cached_copy["cache_hit"] = True
                return cached_copy

        retrieval_query = self._build_retrieval_query(query, followup_history)
        results = await self._search(query=retrieval_query, top_k=top_k)

        # Negative-framed queries score lower against positive chunks. Use a
        # lower floor for them so the LLM has a chance to answer. The evidence
        # validator is still the final gate.
        floor = _NEGATIVE_QUERY_FLOOR if self._is_negative_framed_query(query) else self.min_relevance_score
        relevant = [r for r in results if r["score"] >= floor]

        profile_evidence = self._profile_facts_evidence(query)
        industry = mentions_manufacturing(query)
        if not relevant and profile_evidence is None and not industry:
            return self._no_answer_result()

        context_parts: List[str] = []
        sources: List[str] = []

        for r in relevant:
            context_parts.append(r["text"])
            meta = r["metadata"] or {}
            label = meta.get("title") or meta.get("service") or meta.get("source") or ""
            if label and label != "general" and label not in sources:
                sources.append(label)

        evidence_for_validation: List[Dict[str, Any]] = list(relevant)
        if profile_evidence is not None:
            context_parts.append(profile_evidence["text"])
            evidence_for_validation.append(profile_evidence)

        if industry:
            # Also passed to the validator, or it would strip these claims.
            context_parts.append(MANUFACTURING_KNOWLEDGE)
            evidence_for_validation.append(
                {"text": MANUFACTURING_KNOWLEDGE, "metadata": {}, "score": 1.0}
            )

        context = "\n\n---\n\n".join(context_parts)
        # A blog matched by keyword is not a source for a fact about the company.
        if is_company_information_question(query):
            relevant = [
                r for r in relevant
                if "/blog/" not in ((r["metadata"] or {}).get("source_url") or "")
            ]
        source_link = self._pick_source_link(relevant)

        # Built by concatenation, never .format() or an f-string: retrieved
        # text and visitor text can contain braces.
        visitor_block = self._visitor_context_block(followup_history)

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
        if followup_history:
            messages.extend(followup_history[-6:])
        messages.append({"role": "user", "content": query})

        result = await llm_router.generate(
            messages=messages,
            task_type="rag_answer",
            temperature=0.5,
            max_tokens=800,
        )

        draft = (result.get("content") or "").strip()
        # A failed generation is not a draft: validating its error text lets the
        # validator write an unreviewed "safe answer" in its place.
        if result.get("model_used") in (None, "error") or result.get("ok") is False:
            return {**self._no_answer_result(), "model_used": "error"}
        if not draft:
            return self._no_answer_result()

        # Grounding validation is mandatory for all public RAG answers.
        try:
            validation = await self._run_evidence_validation(
                validator=evidence_validator,
                query=query,
                draft_answer=draft,
                evidence=evidence_for_validation,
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

        # Relevance pass: if validator fails or returns unchecked, fall back to
        # deterministic heuristic rather than silently approving an unchecked reply.
        relevance = "specific"
        relevance_checked = True
        relevance_cost = 0.0
        if status == "supported" and hasattr(evidence_validator, "validate_relevance"):
            try:
                relevance_result = await self._run_relevance_validation(
                    validator=evidence_validator,
                    query=query,
                    draft_answer=answer,
                    evidence=evidence_for_validation,
                )
            except Exception:
                logger.exception("Relevance validation failed")
                relevance_result = {"relevance": "unchecked", "checked": False, "cost": 0.0}
            relevance = (relevance_result or {}).get("relevance", "unchecked")
            relevance_checked = bool((relevance_result or {}).get("checked", relevance != "unchecked"))
            relevance_cost = float((relevance_result or {}).get("cost", 0.0) or 0.0)
            if relevance == "unchecked" or not relevance_checked:
                heuristic = self._heuristic_relevance_check(query, answer)
                if heuristic != "specific":
                    relevance = heuristic
            if relevance in ("generic", "partial", "off_topic"):
                regen_instruction = (
                    "\n\nThe previous draft did not directly answer the visitor's "
                    "specific question (status: " + relevance + "). Rewrite it so the "
                    "FIRST SENTENCE directly addresses the specific subject or all parts "
                    "the visitor asked about. Do not start with 'we work across', "
                    "'we offer', or any generic company statement. Do NOT invent facts "
                    "to pad the answer. If the retrieved context doesn't cover part of "
                    "the question, explain what we can confirm and offer to connect them "
                    "with our team for the rest."
                )
                messages_regen = list(messages)
                messages_regen[0] = {
                    "role": "system",
                    "content": messages[0]["content"] + regen_instruction,
                }
                regen_accepted = False
                try:
                    regen_result = await llm_router.generate(
                        messages=messages_regen,
                        task_type="rag_answer",
                        temperature=0.6,
                        max_tokens=500,
                    )
                    regen_draft = (regen_result.get("content") or "").strip()
                    if regen_draft and regen_result.get("model_used") not in (None, "error") and regen_result.get("ok") is not False:
                        regen_check = await self._run_evidence_validation(
                            validator=evidence_validator,
                            query=query,
                            draft_answer=regen_draft,
                            evidence=evidence_for_validation,
                        )
                        relevance_cost += float((regen_check or {}).get("cost", 0.0) or 0.0)
                        regen_status = (regen_check or {}).get("status", "unsupported")
                        if regen_status in ("supported", "partial"):
                            regen_candidate = (
                                regen_draft
                                if regen_status == "supported"
                                else ((regen_check or {}).get("safe_answer") or "")
                            )
                            if regen_candidate:
                                try:
                                    regen_rel_res = await self._run_relevance_validation(
                                        validator=evidence_validator,
                                        query=query,
                                        draft_answer=regen_candidate,
                                        evidence=evidence_for_validation,
                                    )
                                except Exception:
                                    logger.exception("Regenerated answer relevance check failed")
                                    regen_rel_res = {"relevance": "unchecked", "checked": False, "cost": 0.0}
                                relevance_cost += float((regen_rel_res or {}).get("cost", 0.0) or 0.0)
                                regen_rel = (regen_rel_res or {}).get("relevance", "unchecked")
                                if regen_rel == "unchecked":
                                    regen_rel = self._heuristic_relevance_check(query, regen_candidate)
                                if regen_rel == "specific":
                                    answer = regen_candidate
                                    result = regen_result
                                    validation = regen_check
                                    status = regen_status
                                    relevance = "specific"
                                    relevance_checked = True
                                    regen_accepted = True
                except Exception:
                    logger.exception("Relevance regen failed")

                # Never silently return an off_topic or generic answer when regen failed.
                if not regen_accepted and relevance in ("off_topic", "generic"):
                    return {
                        "answer": NO_ANSWER_RESPONSE,
                        "sources": [],
                        "source_link": None,
                        "model_used": result.get("model_used", "none"),
                        "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0) + relevance_cost,
                        "grounded": False,
                        "validation_status": "unsupported",
                        "validation_confidence": 0.0,
                        "validation_cost": float(validation.get("cost", 0.0) or 0.0) + relevance_cost,
                    }

        # Natural-voice backstop: drop retrieval narration ("the evidence
        # shows...") and a leading "However,"-style connective. If nothing
        # usable is left, fail closed to the honest no-answer reply.
        answer = self._naturalize_answer(answer)
        if not answer:
            return {
                "answer": NO_ANSWER_RESPONSE,
                "sources": [],
                "source_link": None,
                "model_used": result.get("model_used", "none"),
                "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0) + relevance_cost,
                "grounded": False,
                "validation_status": "unsupported",
                "validation_confidence": 0.0,
                "validation_cost": float(validation.get("cost", 0.0) or 0.0) + relevance_cost,
            }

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
        if use_cache and relevance_checked and relevance == "specific":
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