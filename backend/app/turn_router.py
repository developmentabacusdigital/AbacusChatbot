"""Single source of truth for what kind of turn a visitor message is.

"company"  : about Abacus or how it works, so answer from grounded knowledge
"advisory" : about the visitor's own situation, so consult using history
"casual"   : unrelated chat, no sales logic
"other"    : leave to the intent classifier
"""

import re
from typing import Iterable

from .company_profile import is_company_information_question, normalize_company_text

OWN_BUSINESS_RE = re.compile(
    r"\b(?:i am|i'm|we are|we're) (?:a |an )?(?:[\w-]+ )?manufactur\w+|"
    r"\b(?:i|we) (?:own|run|manage|have) (?:a |an )?(?:[\w-]+ ){0,3}?"
    r"(?:firm|business|company|shop|store|agency|clinic|restaurant|practice|startup)\b"
    r"|\b(?:my|our) (?:[\w-]+ )?(?:firm|business|company|shop|store|clinic|restaurant|startup)\b",
    re.IGNORECASE,
)
_CASUAL_RE = re.compile(r"\b(?:weather|joke|football|cricket|movie|recipe|song)\b")
# How Abacus itself works, even when the visitor says "my project".
_PROCESS_RE = re.compile(
    r"\bhow (?:do|would|will) (?:you|abacus(?: digital)?) "
    r"(?:handle|manage|deliver|approach|protect|ensure|make sure|work|charge)\b|"
    r"\bwhat happens (?:after|if|when)\b"
)
_ADVICE_RE = re.compile(
    r"\bshould (?:i|we)\b|\b(?:how|what|where) (?:can|could|do|would) (?:i|we)\b|"
    r"\b(?:can|could|do) (?:i|we)\b|\b(?:help|advise|guide) (?:me|us|my|our)\b|"
    r"\bhow (?:can|will|would|could) (?:you|abacus(?: digital)?) help\b|"
    r"\bwhat (?:do|would) you (?:recommend|suggest)\b|\b(?:improve|grow|increase) (?:my|our)\b"
)
_FOLLOW_UP_RE = re.compile(
    r"^(?:and |but |ok )?(?:why|how so|what else|what next|then what|tell me more|"
    r"can you explain|explain|what about|how about|what if)\b"
)
_ABOUT_US_RE = re.compile(r"\b(?:you|your|yours|abacus)\b")
_QUESTION_RE = re.compile(
    r"^(?:so |and |ok )?(?:how|why|what|who|where|when|which|can|could|is|are|do|does|"
    r"did|have|has|will|would|tell|explain)\b"
)


def classify_turn(message: str, history: Iterable[dict] = ()) -> str:
    raw = message or ""
    text = normalize_company_text(raw)
    if not text:
        return "other"
    if _CASUAL_RE.search(text):
        return "casual"
    earlier = [m.get("content") or "" for m in history if m.get("role") == "user"]
    if earlier and earlier[-1] == raw:
        earlier = earlier[:-1]
    knows_business = any(OWN_BUSINESS_RE.search(t) for t in earlier)
    personal = re.search(r"\b(?:my|our|me|us)\b", text)

    if _PROCESS_RE.search(text):
        return "company"
    # "Why should I choose/trust you?" is about us unless it is about them too.
    if re.search(r"\b(?:choose|trust|different)\b", text) and _ABOUT_US_RE.search(text):
        if not personal and not raw.lower().startswith("so "):
            return "company"
        return "advisory"
    if _ADVICE_RE.search(text) or OWN_BUSINESS_RE.search(raw):
        return "advisory"
    if _FOLLOW_UP_RE.search(text):
        if knows_business and classify_turn(earlier[-1]) != "company":
            return "advisory"
        return "company"
    is_question = "?" in raw or bool(_QUESTION_RE.search(text))
    if is_company_information_question(raw) or (is_question and _ABOUT_US_RE.search(text)):
        return "company"
    return "advisory" if knows_business else "other"
