"""
Abacus Digital Chatbot - Evidence Validator
Phase 6: validate generated RAG answers against retrieved evidence.

The validator is deliberately downstream of retrieval and generation. It does not
retrieve documents, choose services, or route the conversation. It only answers:
"Does this draft stay within the evidence we supplied?"
"""

import logging
from typing import Any, Dict, List, Literal, Optional

from .llm_router import llm_router

logger = logging.getLogger(__name__)

ValidationStatus = Literal["supported", "partial", "unsupported"]

VALIDATION_SYSTEM_PROMPT = """You are an evidence validator for a production RAG system.

Your job is NOT to answer the user's question and NOT to add outside knowledge.
Compare the DRAFT ANSWER against the RETRIEVED EVIDENCE only.

Rules:
1. A claim is supported only when the retrieved evidence directly supports it or
   supports a faithful, conservative paraphrase.
2. Do not use general world knowledge to fill gaps.
3. If the draft contains a material claim not supported by the evidence, mark it
   partial or unsupported.
4. If the evidence does not answer the question, mark unsupported.
5. Do not treat high similarity scores as proof of support.
6. The safe_answer must contain only claims supported by the evidence. For a partial
   answer, it may state what is supported and explicitly say what is not covered.
7. For unsupported answers, safe_answer should be empty.
8. Return JSON only.

Status meanings:
- supported: the material claims in the draft are supported by the evidence.
- partial: some useful claims are supported, but at least one material part is not.
- unsupported: the evidence does not support the draft's material answer.

JSON schema:
{
  "status": "supported|partial|unsupported",
  "confidence": 0.0,
  "supported_claims": ["..."],
  "unsupported_claims": ["..."],
  "safe_answer": "..."
}
"""



RELEVANCE_SYSTEM_PROMPT = """You are a strict question-completeness and relevance checker for a production RAG system.

Your job is NOT to answer the question and NOT to validate evidence.
Compare the USER QUESTION against the DRAFT ANSWER.

Determine whether the draft answers what the user actually asked, rather than merely mentioning a related topic.

Rules:

1. IDENTIFY THE REQUESTED FACT:
   Determine the specific fact, confirmation, explanation, comparison,
   location, duration, capability, or commitment the user is asking for.

2. DIRECT ANSWER REQUIRED:
   The draft must explicitly provide the requested information.
   Mentioning a related subject, service, region, or capability is not
   sufficient if the requested fact remains unanswered.

3. RELATED FACT IS NOT THE ANSWER:
   If the user asks where the company is headquartered and the draft
   only says it serves clients across the US and Europe, mark GENERIC.
   If the user asks about actual past experience and the draft only
   describes its current focus or target industries, mark GENERIC.
   If the user asks whether a certification exists and the draft only
   describes security practices, mark GENERIC.

4. YES/NO QUESTIONS:
   A direct yes/no question must receive an explicit answer when the
   available draft addresses it. If the draft evades the confirmation
   and substitutes related information, mark GENERIC.

5. MULTI-PART QUESTIONS:
   Identify every independently answerable part of the question.
   If the draft answers only some parts, mark PARTIAL.
   Do not consider a compound question fully answered just because
   the first part was answered.

6. UNKNOWN INFORMATION:
   If the draft explicitly acknowledges that the requested information
   is unavailable or not established, that may be SPECIFIC if it
   directly addresses the user's question.
   Do not penalize an honest statement of uncertainty.
   Do penalize replacing unknown information with a related assumption.

7. OFF-TOPIC:
   Mark OFF_TOPIC when the draft substantially changes the subject
   or ignores the user's actual request.

8. SPECIFIC:
   Mark SPECIFIC only when the draft directly answers the user's
   requested fact or clearly explains that the fact is unknown,
   and covers all independently answerable parts.

9. Do not judge an answer as SPECIFIC merely because its first
   sentence sounds relevant or mentions keywords from the question.

Return JSON only.

JSON schema:
{
  "relevance": "specific|generic|partial|off_topic",
  "confidence": 0.0,
  "reason": "<one short sentence>"
}
"""



MERGED_VALIDATION_PROMPT = """You are a combined validator for a production RAG system.

You perform TWO checks in one pass:

CHECK 1 — GROUNDING: Is the DRAFT ANSWER supported by the RETRIEVED EVIDENCE?
CHECK 2 — RELEVANCE: Does the DRAFT ANSWER respond to the specific USER QUESTION?

Rules for grounding:
- A claim is supported only when the evidence directly supports it or a faithful paraphrase.
- If the draft makes a material claim not in the evidence, mark partial or unsupported.
- High similarity scores are not proof of support.


Rules for relevance:
- Identify the exact fact or confirmation the user is requesting.
- The draft must directly provide that requested information.
- Mentioning related information is not equivalent to answering
  the question. For example, client regions do not establish
  company headquarters, and industry focus does not establish
  actual past client experience.
- A yes/no question must be explicitly answered when possible.
- For multi-part questions, assess every independently answerable
  part. If one or more parts are unanswered, mark partial.
- An explicit statement that information is unknown can be specific
  if it directly addresses the requested fact.
- Do not mark specific merely because the first sentence sounds
  relevant or shares keywords with the question.
- Mark specific only when the requested fact is answered directly
  and all answerable parts are covered.
- Mark generic when related information is given instead of the
  requested fact.
- Mark off_topic when the draft substantially changes the subject.


Return JSON only.

JSON schema:
{
  "status": "supported|partial|unsupported",
  "relevance": "specific|generic|partial|off_topic",
  "confidence": 0.0,
  "safe_answer": "...",
  "reason": "<one short sentence>"
}
"""


class EvidenceValidator:
    """Bounded answer-level evidence validation for public RAG responses."""

    def __init__(self, router=None):
        self.router = router or llm_router

    async def validate(
        self,
        query: str,
        draft_answer: str,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Validate a generated answer against exactly the supplied evidence."""
        if not draft_answer.strip() or not evidence:
            return self._unsupported("No answer or evidence was available.")

        context_parts = []
        for index, item in enumerate(evidence, start=1):
            text = (item.get("text") or "").strip()
            if not text:
                continue
            score = item.get("score")
            context_parts.append(
                f"[EVIDENCE {index} | similarity={score!s}]\n{text}"
            )

        if not context_parts:
            return self._unsupported("Retrieved evidence contained no usable text.")

        evidence_text = "\n\n---\n\n".join(context_parts)
        prompt = (
            f"{VALIDATION_SYSTEM_PROMPT}\n\n"
            f"USER QUESTION:\n{query}\n\n"
            f"DRAFT ANSWER:\n{draft_answer}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_text}"
        )

        try:
            result = await self.router.generate_json(
                messages=[{"role": "system", "content": prompt}],
                task_type="rag_validation",
                temperature=0.0,
                max_tokens=600,
            )
        except Exception:
            logger.exception("RAG evidence validation failed")
            return self._unsupported("Evidence validator failed.")

        data = result.get("data")
        if not isinstance(data, dict):
            return self._unsupported("Evidence validator returned no structured result.")

        status = str(data.get("status", "")).strip().lower()
        if status not in {"supported", "partial", "unsupported"}:
            return self._unsupported("Evidence validator returned an invalid status.")

        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        supported_claims = self._string_list(data.get("supported_claims"))
        unsupported_claims = self._string_list(data.get("unsupported_claims"))
        safe_answer = str(data.get("safe_answer") or "").strip()

        if status == "unsupported":
            safe_answer = ""
        elif status == "partial" and not safe_answer:
            # Never pass the unvalidated draft through when the validator says it
            # contains unsupported material.
            return self._unsupported(
                "Validator marked the draft partial but supplied no safe answer.",
                confidence=confidence,
                supported_claims=supported_claims,
                unsupported_claims=unsupported_claims,
            )

        return {
            "status": status,
            "confidence": confidence,
            "supported_claims": supported_claims,
            "unsupported_claims": unsupported_claims,
            "safe_answer": safe_answer,
            "model_used": result.get("model_used", "unknown"),
            "cost": float(result.get("cost", 0.0) or 0.0),
        }

    async def validate_relevance(
        self,
        query: str,
        draft_answer: str,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Check whether the draft actually answers the specific question asked.

        Distinct from ``validate`` (which checks whether the draft is grounded
        in evidence). This checks whether the draft is *in flow* with the
        question, regardless of grounding.
        """
        if not draft_answer.strip():
            return {
                "relevance": "off_topic",
                "confidence": 1.0,
                "reason": "Empty draft.",
                "model_used": "none",
                "cost": 0.0,
            }

        prompt = (
            RELEVANCE_SYSTEM_PROMPT
            + "\n\nUSER QUESTION:\n"
            + query
            + "\n\nDRAFT ANSWER:\n"
            + draft_answer
        )

        try:
            result = await self.router.generate_json(
                messages=[{"role": "system", "content": prompt}],
                task_type="rag_validation",
                temperature=0.0,
                max_tokens=200,
            )
        except Exception:
            logger.exception("Relevance validation failed")
            return {
                "relevance": "unchecked",
                "checked": False,
                "confidence": 0.0,
                "reason": "Relevance check failed.",
                "model_used": "none",
                "cost": 0.0,
            }

        data = result.get("data")
        if not isinstance(data, dict):
            return {
                "relevance": "unchecked",
                "checked": False,
                "confidence": 0.0,
                "reason": "Relevance validator returned no structured result.",
                "model_used": "none",
                "cost": 0.0,
            }

        rel = str(data.get("relevance", "")).strip().lower()
        if rel not in {"specific", "generic", "partial", "off_topic"}:
            return {
                "relevance": "unchecked",
                "checked": False,
                "confidence": 0.0,
                "reason": f"Relevance validator returned invalid value: {rel!r}.",
                "model_used": result.get("model_used", "unknown"),
                "cost": float(result.get("cost", 0.0) or 0.0),
            }

        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        return {
            "relevance": rel,
            "checked": True,
            "confidence": confidence,
            "reason": str(data.get("reason") or "").strip(),
            "model_used": result.get("model_used", "unknown"),
            "cost": float(result.get("cost", 0.0) or 0.0),
        }
    async def validate_answer(
        self,
        query: str,
        draft_answer: str,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compatibility wrapper around validate().

        Grounding validation is the required gate and must fail closed.
        Relevance defaults to 'specific' when not separately assessed.
        """
        result = await self.validate(
            query=query,
            draft_answer=draft_answer,
            evidence=evidence,
        )
        # normalize shape for callers that expect merged keys
        out = dict(result)
        out.setdefault("relevance", "specific")
        out.setdefault("reason", "")
        return out
    @staticmethod
    def _string_list(value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @staticmethod
    def _unsupported(
        reason: str,
        confidence: float = 0.0,
        supported_claims: Optional[List[str]] = None,
        unsupported_claims: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return {
            "status": "unsupported",
            "confidence": confidence,
            "supported_claims": supported_claims or [],
            "unsupported_claims": unsupported_claims or [reason],
            "safe_answer": "",
            "model_used": "none",
            "cost": 0.0,
        }


evidence_validator = EvidenceValidator()


