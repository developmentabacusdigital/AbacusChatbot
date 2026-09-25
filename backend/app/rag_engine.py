"""
Abacus Digital Chatbot - RAG Engine
Retrieval-Augmented Generation for grounded Q&A.

Public and client retrieval are separate methods over separate collections; neither
ever falls back to the other (PRD 9.5).
"""

import inspect
import logging
from typing import List, Dict, Any, Optional

from .config import SYSTEM_PROMPT_BASE, CLIENT_SUPPORT_SYSTEM_PROMPT
from .vector_store import vector_store
from .llm_router import llm_router
from .embeddings import EmbeddingError
from .evidence_validator import evidence_validator

logger = logging.getLogger(__name__)

NO_ANSWER_RESPONSE = (
    "I don't have specific information about that in my knowledge base. I'd be happy to "
    "connect you with our team who can give you a detailed answer — would you like to get in touch?"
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

    async def _validate_evidence(
        self,
        query: str,
        draft_answer: str,
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Run evidence validation with a fail-closed boundary.

        The validator is intentionally treated as a small protocol so test doubles
        and alternate validator implementations can expose either a normal bound
        method or a callable attached to an object without changing RAG behavior.
        Any validator failure is converted into an unsupported result rather than
        allowing an unvalidated draft to escape.
        """
        validate = getattr(evidence_validator, "validate", None)
        if not callable(validate):
            logger.error("Evidence validator has no callable validate method")
            return self._validation_failure_result("Evidence validator unavailable.")

        try:
            bound_self = getattr(validate, "__self__", None)
            bound_func = getattr(validate, "__func__", None)

            if bound_self is not None and bound_func is not None:
                parameters = list(inspect.signature(bound_func).parameters.values())
                expects_self = bool(parameters) and parameters[0].name == "self"
                if expects_self:
                    return await validate(
                        query=query,
                        draft_answer=draft_answer,
                        evidence=evidence,
                    )
                return await bound_func(
                    query=query,
                    draft_answer=draft_answer,
                    evidence=evidence,
                )

            return await validate(
                query=query,
                draft_answer=draft_answer,
                evidence=evidence,
            )
        except Exception:
            logger.exception("Evidence validation failed; failing closed")
            return self._validation_failure_result("Evidence validation failed.")

    @staticmethod
    def _validation_failure_result(reason: str) -> Dict[str, Any]:
        return {
            "status": "unsupported",
            "confidence": 0.0,
            "supported_claims": [],
            "unsupported_claims": [reason],
            "safe_answer": "",
            "model_used": "none",
            "cost": 0.0,
        }

    async def answer(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Answer a prospect question using public retrieval plus Phase 6 evidence validation."""
        results = await self._search(query=query, top_k=top_k)
        relevant = [r for r in results if r["score"] >= self.min_relevance_score]

        if not relevant:
            return self._no_answer_result()

        context_parts = []
        sources: List[str] = []
        source_link: Optional[Dict[str, str]] = None

        for r in relevant:
            context_parts.append(r["text"])
            meta = r["metadata"] or {}

            label = meta.get("title") or meta.get("service") or meta.get("source") or ""
            if label and label != "general" and label not in sources:
                sources.append(label)

            url = meta.get("source_url")
            if url and source_link is None:
                source_link = {"label": meta.get("title") or "Learn more", "url": url}

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = f"""{SYSTEM_PROMPT_BASE}

RETRIEVED CONTEXT (use ONLY this information to answer):
{context}

INSTRUCTIONS:
- Answer the user's question based ONLY on the context above
- If the context doesn't fully answer the question, say what you know and note what's not covered
- Cite which service or page your answer comes from
- Keep your answer concise and helpful
- If asked about pricing, never give a number or range — explain that it depends on scope and can only come from the team after a discovery call, and end that sentence with a single *"""

        messages = [{"role": "system", "content": system_prompt}]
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

        validation = await self._validate_evidence(
            query=query,
            draft_answer=draft,
            evidence=relevant,
        )

        status = validation["status"]
        if status == "unsupported":
            # A successful LLM call is not evidence of groundedness. If validation
            # cannot establish support, fail closed rather than expose an unsupported claim.
            return {
                "answer": NO_ANSWER_RESPONSE,
                "sources": [],
                "source_link": None,
                "model_used": result.get("model_used", "none"),
                "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0),
                "grounded": False,
                "validation_status": status,
                "validation_confidence": validation.get("confidence", 0.0),
                "validation_cost": validation.get("cost", 0.0),
            }

        answer = draft if status == "supported" else validation["safe_answer"]

        return {
            "answer": answer,
            "sources": sources[:4],
            "source_link": source_link,
            "model_used": result.get("model_used", "none"),
            "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0),
            "grounded": True,
            "validation_status": status,
            "validation_confidence": validation.get("confidence", 0.0),
            "validation_cost": validation.get("cost", 0.0),
        }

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

        messages = [{"role": "system", "content": system_prompt}]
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

        validation = await self._validate_evidence(
            query=query,
            draft_answer=draft,
            evidence=relevant,
        )

        if validation["status"] == "unsupported":
            return {
                "answer": "",
                "sources": [],
                "model_used": result.get("model_used", "none"),
                "cost": float(result.get("cost", 0.0) or 0.0) + float(validation.get("cost", 0.0) or 0.0),
                "grounded": False,
                "validation_status": "unsupported",
                "validation_confidence": validation.get("confidence", 0.0),
                "validation_cost": validation.get("cost", 0.0),
            }

        answer = draft if validation["status"] == "supported" else validation["safe_answer"]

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
