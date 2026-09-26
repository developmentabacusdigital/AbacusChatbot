"""
Abacus Digital Chatbot - Embeddings

Provider-neutral embedding boundary.

Public RAG is migrated to OpenRouter's OpenAI-compatible embeddings API while the
legacy Google client remains available for the authenticated client namespace.
The provider is selected explicitly by namespace/caller so a 3072D public vector
can never accidentally be compared with a 768D legacy vector.
"""

import asyncio
import logging
from typing import List, Literal, Optional

import httpx

from .config import settings

logger = logging.getLogger(__name__)

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"

# Keep batches deliberately small. OpenRouter accepts array input, while the
# legacy Gemini endpoint uses one embedContent request per input.
MAX_BATCH_SIZE = 25
MAX_RETRIES = 5

TaskType = Literal["document", "query"]
Provider = Literal["openrouter", "google"]


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot return a valid vector."""


class EmbeddingClient:
    """Async provider boundary used by indexing and retrieval."""

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None

    async def initialize(self):
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(90.0, connect=15.0)
            )

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None

    def configured_for(self, provider: Provider) -> bool:
        if provider == "openrouter":
            return bool(settings.openrouter_api_key)
        if provider == "google":
            return bool(settings.google_api_key)
        return False

    @property
    def configured(self) -> bool:
        """Compatibility property for the active public provider."""
        return self.configured_for(settings.public_embedding_provider)

    async def embed(
        self,
        texts: List[str],
        task_type: TaskType = "document",
        provider: Optional[Provider] = None,
    ) -> List[List[float]]:
        if not texts:
            return []

        selected: Provider = provider or settings.public_embedding_provider
        if not self.configured_for(selected):
            key_name = (
                "OPENROUTER_API_KEY"
                if selected == "openrouter"
                else "GOOGLE_API_KEY"
            )
            raise EmbeddingError(f"{key_name} is not configured")

        await self.initialize()

        vectors: List[List[float]] = []
        for i in range(0, len(texts), MAX_BATCH_SIZE):
            batch = texts[i:i + MAX_BATCH_SIZE]
            if selected == "openrouter":
                vectors.extend(await self._embed_openrouter_batch(batch, task_type))
            else:
                vectors.extend(await self._embed_google_batch(batch, task_type))
        return vectors

    async def embed_one(
        self,
        text: str,
        task_type: TaskType = "query",
        provider: Optional[Provider] = None,
    ) -> List[float]:
        return (await self.embed([text], task_type=task_type, provider=provider))[0]

    async def _embed_openrouter_batch(
        self, texts: List[str], task_type: TaskType
    ) -> List[List[float]]:
        payload = {
            "model": settings.public_embedding_model,
            "input": texts,
            "encoding_format": "float",
        }
        # Gemini Embedding 001 supports configurable output dimensions through
        # the OpenRouter embeddings interface.
        if settings.public_embedding_dimensions:
            payload["dimensions"] = settings.public_embedding_dimensions

        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                response = await self._client.post(
                    OPENROUTER_EMBEDDINGS_URL,
                    headers={
                        "Authorization": f"Bearer {settings.openrouter_api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": settings.site_base_url,
                        "X-Title": "Abacus Digital Chatbot",
                    },
                    json=payload,
                )
                if response.status_code == 429 and attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(self._retry_delay(response, attempt))
                    continue

                response.raise_for_status()
                data = response.json()
                items = data.get("data")
                if not isinstance(items, list) or len(items) != len(texts):
                    raise EmbeddingError(
                        f"OpenRouter returned {len(items or [])} vectors for "
                        f"{len(texts)} inputs"
                    )

                # The API returns one embedding per input. Sort defensively by
                # the response index so order always matches the request.
                items = sorted(items, key=lambda item: item.get("index", 0))
                vectors = [item.get("embedding") for item in items]
                if any(not isinstance(v, list) or not v for v in vectors):
                    raise EmbeddingError("OpenRouter returned an invalid embedding")
                self._validate_dimensions(vectors, settings.public_embedding_dimensions)
                return vectors

            except httpx.HTTPStatusError as e:
                last_error = e
                logger.error(
                    "OpenRouter embedding error: %s - %s",
                    e.response.status_code,
                    e.response.text[:300],
                )
                if e.response.status_code != 429:
                    break
            except Exception as e:
                last_error = e
                logger.error("OpenRouter embedding request failed: %s", e)
                break

        raise EmbeddingError(f"Failed to generate OpenRouter embeddings: {last_error}")

    async def _embed_google_batch(
        self, texts: List[str], task_type: TaskType
    ) -> List[List[float]]:
        semaphore = asyncio.Semaphore(min(5, len(texts)))
        results = await asyncio.gather(*(
            self._embed_google_single(text, task_type, semaphore)
            for text in texts
        ))
        self._validate_dimensions(results, settings.legacy_embedding_dimensions)
        return list(results)

    async def _embed_google_single(
        self, text: str, task_type: TaskType, semaphore: asyncio.Semaphore
    ) -> List[float]:
        model = settings.legacy_embedding_model
        url = (
            f"{GEMINI_API_URL}/{model}:embedContent"
            f"?key={settings.google_api_key}"
        )
        task = "RETRIEVAL_QUERY" if task_type == "query" else "RETRIEVAL_DOCUMENT"
        payload = {
            "model": f"models/{model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task,
            "outputDimensionality": settings.legacy_embedding_dimensions,
        }

        last_error: Exception | None = None
        async with semaphore:
            for attempt in range(MAX_RETRIES):
                try:
                    response = await self._client.post(url, json=payload)
                    if response.status_code == 429 and attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(self._retry_delay(response, attempt))
                        continue
                    response.raise_for_status()
                    values = (response.json().get("embedding") or {}).get("values")
                    if not values:
                        raise EmbeddingError("Google returned no embedding")
                    return values
                except httpx.HTTPStatusError as e:
                    last_error = e
                    logger.error(
                        "Google embedding error: %s - %s",
                        e.response.status_code,
                        e.response.text[:300],
                    )
                    if e.response.status_code != 429:
                        break
                except Exception as e:
                    last_error = e
                    logger.error("Google embedding request failed: %s", e)
                    break

        raise EmbeddingError(f"Failed to generate Google embeddings: {last_error}")

    @staticmethod
    def _validate_dimensions(vectors: List[List[float]], expected: int) -> None:
        if not expected:
            return
        bad = [len(v) for v in vectors if len(v) != expected]
        if bad:
            raise EmbeddingError(
                f"Embedding dimension mismatch: expected {expected}, got {bad[:3]}"
            )

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass
        return min(2.0 * (2 ** attempt), 30.0)


embedding_client = EmbeddingClient()
