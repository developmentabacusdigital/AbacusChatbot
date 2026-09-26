"""
Shared pytest fixtures for the Abacus Digital chatbot.

Database tests run against a dedicated PostgreSQL database supplied through
TEST_DATABASE_URL. The test database must be disposable because the database
fixture truncates all application tables before each test for isolation.

The application database and vector-store singletons are mutated in place rather
than replaced, so modules that already imported those singletons automatically
use the test database.

Tests never call OpenRouter. LLM calls go through FakeRouter below.
"""

import os
import sys

import pytest
import pytest_asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.database import db as real_db  # noqa: E402
from app.vector_store import vector_store as real_vector_store  # noqa: E402
from app.embeddings import embedding_client as real_embedding_client  # noqa: E402


TABLES = [
    "messages",
    "leads",
    "briefs",
    "emails",
    "escalations",
    "client_projects",
    "magic_links",
    "client_sessions",
    "clients",
    "sessions",
    "public_documents",
    "public_documents_openrouter",
    "client_documents",
]


# Small, fast, deterministic embeddings for tests.
# This must be set before ensure_schema() creates the pgvector column because
# the vector dimension is fixed when the schema is created.
settings.legacy_embedding_dimensions = 8
settings.public_embedding_dimensions = 8


class FakeEmbeddingClient:
    """
    Deterministic pseudo-embeddings.

    The same text always produces the same vector, allowing vector-store tests
    to run without a real embedding API key.

    provider is accepted explicitly so the fake mirrors the production
    embedding-client interface used by the provider-aware vector store.
    """

    configured = True

    def configured_for(self, provider):
        """Treat every provider as configured inside tests."""
        return True

    async def embed(
        self,
        texts,
        task_type="document",
        provider=None,
    ):
        return [self._vector(text) for text in texts]

    async def embed_one(
        self,
        text,
        task_type="query",
        provider=None,
    ):
        return self._vector(text)

    @staticmethod
    def _vector(text, dims=8):
        import hashlib

        digest = hashlib.sha256(text.encode()).digest()
        return [
            (digest[i % len(digest)] - 128) / 128.0
            for i in range(dims)
        ]


@pytest_asyncio.fixture(scope="session")
async def _test_postgres():
    """
    Connect to the dedicated PostgreSQL database used by the test suite.
    TEST_DATABASE_URL must point to a disposable test database.
    The fixture deliberately does not fall back to DATABASE_URL because the
    database is truncated between tests.
    """
    test_database_url = os.getenv("TEST_DATABASE_URL")
    if not test_database_url:
        raise RuntimeError(
            "TEST_DATABASE_URL is not set. "
            "Set TEST_DATABASE_URL to a dedicated PostgreSQL database "
            "used only for tests."
        )

    # embedding_client is a module-level singleton.
    # Replace its API-backed methods with deterministic test implementations.
    fake = FakeEmbeddingClient()
    real_embedding_client.embed = fake.embed
    real_embedding_client.embed_one = fake.embed_one
    real_embedding_client.configured_for = fake.configured_for

    # Explicitly use the disposable test database.
    # Never silently fall back to the application's normal DATABASE_URL.
    real_db.database_url = test_database_url
    real_db._local_pg_server = None
    await real_db.connect()

    await real_vector_store.ensure_schema()

    yield real_db

    await real_db.disconnect()


@pytest_asyncio.fixture
async def database(_test_postgres):
    """
    Truncate every application table before each test.

    This provides test isolation while keeping one PostgreSQL connection pool
    alive for the entire test session.
    """
    await _test_postgres._pool.execute(
        f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE"
    )
    yield _test_postgres


class FakeRouter:
    """
    Deterministic stand-in for the LLM router.

    Tests can queue JSON or text responses and inspect recorded calls without
    contacting OpenRouter.
    """

    def __init__(self, json_responses=None, text_responses=None):
        self.json_responses = list(json_responses or [])
        self.text_responses = list(text_responses or [])
        self.calls = []
        self.configured = True

    async def generate_json(
        self,
        messages,
        task_type="general",
        **kwargs,
    ):
        self.calls.append((task_type, messages))
        data = (
            self.json_responses.pop(0)
            if self.json_responses
            else None
        )
        return {
            "data": data,
            "model_used": f"fake/{task_type}",
            "cost": 0.0001,
            "raw": "",
        }

    async def generate(
        self,
        messages,
        task_type="general",
        **kwargs,
    ):
        self.calls.append((task_type, messages))
        content = (
            self.text_responses.pop(0)
            if self.text_responses
            else "fake reply"
        )
        return {
            "content": content,
            "model_used": f"fake/{task_type}",
            "cost": 0.0001,
            "usage": {},
            "ok": True,
        }
