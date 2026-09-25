"""
Safe local runtime diagnostics for Abbie.

This script never prints API keys or database credentials.
It checks:
- settings are loading from .env
- Google embedding credential is present
- OpenRouter credential is present
- configured website is correct

It deliberately does not make paid/provider API calls.
"""

from app.config import settings
from app.embeddings import embedding_client
from app.llm_router import llm_router


def present(value: str) -> str:
    return "YES" if bool((value or "").strip()) else "NO"


print("=== ABBIE RUNTIME CONFIG ===")
print(f"SITE_BASE_URL: {settings.site_base_url}")
print(f"CRAWL_ENABLED: {settings.crawl_enabled}")
print(f"CRAWL_MAX_PAGES: {settings.crawl_max_pages}")
print(f"GOOGLE_API_KEY loaded: {present(settings.google_api_key)}")
print(f"Embedding client configured: {embedding_client.configured}")
print(f"OPENROUTER_API_KEY loaded: {present(settings.openrouter_api_key)}")
print(f"LLM router configured: {llm_router.configured}")
print(f"DATABASE_URL loaded: {present(settings.database_url)}")
print()
print("Expected:")
print("  SITE_BASE_URL = https://www.abacusdigital.net")
print("  GOOGLE_API_KEY loaded = YES")
print("  Embedding client configured = True")
print("  OPENROUTER_API_KEY loaded = YES")
print("  LLM router configured = True")
print("  DATABASE_URL loaded = YES")
