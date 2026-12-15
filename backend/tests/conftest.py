
"""
Shared pytest fixtures for the Abacus Digital chatbot.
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
    "notification_events",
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


settings.legacy_embedding_dimensions = 768
settings.public_embedding_dimensions = 3072


class FakeEmbeddingClient:
    configured = True

    def configured_for(self, provider):
        return True

    async def embed(self, texts, task_type="document", provider=None):
        dimensions = self._dimensions_for(provider)
        return [
            self._vector(text, dimensions)
            for text in texts
        ]

    async def embed_one(self, text, task_type="query", provider=None):
        dimensions = self._dimensions_for(provider)
        return self._vector(text, dimensions)

    @staticmethod
    def _dimensions_for(provider):
        if provider in {
            "openrouter",
            "public",
            "public_openrouter",
        }:
            return 3072

        return 768

    @staticmethod
    def _vector(text, dimensions):
        import hashlib

        digest = hashlib.sha256(text.encode("utf-8")).digest()

        return [
            (digest[i % len(digest)] - 128) / 128.0
            for i in range(dimensions)
        ]


@pytest_asyncio.fixture(scope="session")
async def _test_postgres():
    test_database_url = settings.test_database_url

    if not test_database_url:
        raise RuntimeError(
            "TEST_DATABASE_URL is not set. "
            "Set TEST_DATABASE_URL to a dedicated PostgreSQL database "
            "used only for tests."
        )

    fake = FakeEmbeddingClient()

    real_embedding_client.embed = fake.embed
    real_embedding_client.embed_one = fake.embed_one
    real_embedding_client.configured_for = fake.configured_for

    real_db.database_url = test_database_url
    real_db._local_pg_server = None

    await real_db.connect()

    real_vector_store._ready = False

    await real_db._pool.execute(
        """
        DROP TABLE IF EXISTS
            public_documents,
            public_documents_openrouter,
            client_documents
        CASCADE
        """
    )

    await real_vector_store.ensure_schema()

    assert real_vector_store._ready is True

    yield real_db

    await real_db.disconnect()
    real_vector_store._ready = False


@pytest_asyncio.fixture
async def database(_test_postgres):
    await _test_postgres._pool.execute(
        f"""
        TRUNCATE
            {", ".join(TABLES)}
        RESTART IDENTITY CASCADE
        """
    )

    yield _test_postgres


class FakeRouter:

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

