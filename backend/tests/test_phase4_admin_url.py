"""Regression tests for configurable admin session URL base."""

from app.config import settings
from app.email_service import admin_session_url, NOT_PROVIDED, ADMIN_SESSION_URL_BASE


def test_admin_session_url_default_production_base():
    assert admin_session_url("abc-123") == (
        "https://abacus-chatbot-rito.vercel.app/admin/sessions/abc-123"
    )


def test_admin_session_url_custom_base(monkeypatch):
    monkeypatch.setattr(
        settings, "admin_session_url_base", "https://example.com/admin/sessions"
    )
    assert admin_session_url("abc-123") == "https://example.com/admin/sessions/abc-123"


def test_admin_session_url_trailing_slash_stripped(monkeypatch):
    monkeypatch.setattr(
        settings, "admin_session_url_base", "https://example.com/admin/sessions/"
    )
    assert admin_session_url("abc-123") == "https://example.com/admin/sessions/abc-123"


def test_admin_session_url_blank_falls_back(monkeypatch):
    monkeypatch.setattr(settings, "admin_session_url_base", "   ")
    assert admin_session_url("abc-123") == (
        f"{ADMIN_SESSION_URL_BASE}/abc-123"
    )


def test_admin_session_url_missing_session():
    assert admin_session_url(None) == NOT_PROVIDED
    assert admin_session_url("") == NOT_PROVIDED
    assert admin_session_url("None") == NOT_PROVIDED
