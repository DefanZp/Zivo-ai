
"""
Unit tests for FastAPI POST /chat/stream endpoint.

Run from project root:
    py -m pytest src/test/test_api_chat_stream.py -v

Run from src:
    py -m pytest test/test_api_chat_stream.py -v

These tests do not start the real FastAPI lifespan,
PostgreSQL, MCP server, Gemini, or Laravel.

Agent and database dependencies are mocked.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from fastapi import HTTPException, status


# ========================================
# PROJECT CONFIGURATION
# ========================================

SRC_DIR = Path(__file__).resolve().parents[1]

if not (SRC_DIR / "api.py").is_file():
    SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


os.environ.setdefault(
    "LANGGRAPH_DB_URI",
    "postgresql://unit-test:unit-test@localhost:5432/zivo_test",
)

os.environ.setdefault(
    "BACKEND_URL",
    "https://backend.example.test",
)


# ========================================
# MOCK SERVICE DEPENDENCY
# ========================================

# Avoid initializing the real service, Gemini model,
# MCP adapter, and other dependencies during API import.

fake_service_module = ModuleType("service")

fake_service_module.ZivoAgentService = MagicMock(
    name="ZivoAgentService"
)

with patch.dict(
    sys.modules,
    {"service": fake_service_module},
):
    api = importlib.import_module("api")


# ========================================
# TEST CONSTANTS
# ========================================

THREAD_ID = "thread-stream-test-123"

USER_MESSAGE = "Find a black hoodie"


# ========================================
# ASYNC HELPERS
# ========================================

def run_async(coroutine):
    return asyncio.run(coroutine)


async def make_chunks(*chunks):
    """
    Simulate events emitted by ZivoAgentService.chat_stream.

    Each chunk follows the actual stream contract:
    {
        "type": "token",
        "content": "..."
    }
    """

    for chunk in chunks:
        yield chunk


# ========================================
# HTTP TEST HELPER
# ========================================

def post_chat_stream(payload=None, *, headers=None):

    if payload is None:
        payload = {
            "thread_id": THREAD_ID,
            "user_message": USER_MESSAGE,
        }

    async def make_request():

        transport = httpx.ASGITransport(
            app=api.app,
            raise_app_exceptions=False,
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            return await client.post(
                "/chat/stream",
                json=payload,
                headers=headers,
            )

    return run_async(make_request())


# ========================================
# AGENT SERVICE FIXTURE
# ========================================

@pytest.fixture
def agent_service(monkeypatch):

    service = SimpleNamespace(
        chat_stream=MagicMock(
            return_value=make_chunks(
                {
                    "type": "token",
                    "content": "Hello",
                },
                {
                    "type": "token",
                    "content": "",
                },
                {
                    "type": "token",
                    "content": " from Zivo.",
                },
            )
        )
    )

    monkeypatch.setattr(
        api.app.state,
        "agent_service",
        service,
        raising=False,
    )

    return service


# ========================================
# TEST 1: NORMAL STREAM RESPONSE
# ========================================

def test_chat_stream_returns_token_events_and_done(
    agent_service,
):

    response = post_chat_stream()

    assert response.status_code == 200

    assert response.headers["content-type"].startswith(
        "text/event-stream"
    )

    assert response.text == (
        'event: token\ndata: {"content": "Hello"}\n\n'
        'event: token\ndata: {"content": " from Zivo."}\n\n'
        'event: done\ndata: {"status": "completed"}\n\n'
    )

    agent_service.chat_stream.assert_called_once_with(
        f"guest:thread:{THREAD_ID}",
        USER_MESSAGE,
        None,
    )


# ========================================
# TEST 2: SKIP EMPTY TOKEN
# ========================================

def test_chat_stream_skips_empty_chunks(agent_service):

    agent_service.chat_stream.return_value = make_chunks(
        {
            "type": "token",
            "content": "",
        },
        {
            "type": "token",
            "content": "Hello",
        },
        {
            "type": "token",
            "content": "",
        },
    )

    response = post_chat_stream()

    assert response.status_code == 200

    assert response.text.count("event: token") == 1

    assert 'data: {"content": "Hello"}' in response.text

    assert (
        'event: done\ndata: {"status": "completed"}'
        in response.text
    )


# ========================================
# TEST 3: NO STREAM CHUNKS
# ========================================

def test_chat_stream_returns_done_when_agent_has_no_chunks(
    agent_service,
):

    agent_service.chat_stream.return_value = make_chunks()

    response = post_chat_stream()

    assert response.status_code == 200

    assert response.text == (
        'event: done\ndata: {"status": "completed"}\n\n'
    )


# ========================================
# TEST 4: AGENT STREAM FAILURE
# ========================================

def test_chat_stream_emits_error_event_when_agent_fails(
    agent_service,
):

    async def failing_chunks():

        yield {
            "type": "token",
            "content": "Partial response",
        }

        raise RuntimeError(
            "private provider failure details"
        )

    agent_service.chat_stream.return_value = failing_chunks()

    response = post_chat_stream()

    assert response.status_code == 200

    assert (
        'data: {"content": "Partial response"}'
        in response.text
    )

    assert "event: error" in response.text

    assert (
        "Unable to stream AI response."
        in response.text
    )

    assert "private provider failure details" not in response.text

    assert "event: done" not in response.text


# ========================================
# TEST 5: LOG AGENT EXCEPTION
# ========================================

def test_chat_stream_logs_agent_exception(
    agent_service,
    caplog,
):

    async def failing_chunks():

        raise RuntimeError("provider unavailable")

        yield {
            "type": "token",
            "content": "unreachable",
        }

    agent_service.chat_stream.return_value = failing_chunks()

    with caplog.at_level(
        "ERROR",
        logger="uvicorn.error",
    ):

        response = post_chat_stream()

    assert response.status_code == 200

    assert "[STREAM] AI response stream failed" in caplog.text

    assert "provider unavailable" in caplog.text


# ========================================
# TEST 6: MALFORMED AUTHORIZATION HEADER
# ========================================

def test_chat_stream_rejects_malformed_authorization_header(
    agent_service,
):

    response = post_chat_stream(
        headers={
            "Authorization": "invalid-header",
        }
    )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED

    assert (
        response.json()["detail"]
        == "Invalid Authorization header."
    )

    agent_service.chat_stream.assert_not_called()


# ========================================
# TEST 7: AUTHENTICATED USER THREAD
# ========================================

def test_chat_stream_uses_user_scoped_thread_and_records_activity(
    agent_service,
    monkeypatch,
):

    verify_token = AsyncMock(return_value=23)

    record_activity = AsyncMock()

    monkeypatch.setattr(
        api,
        "verify_user_token",
        verify_token,
    )

    monkeypatch.setattr(
        api,
        "record_thread_activity",
        record_activity,
    )

    response = post_chat_stream(
        headers={
            "Authorization": "Bearer test-user-token",
        }
    )

    assert response.status_code == 200

    verify_token.assert_awaited_once_with(
        "test-user-token"
    )

    record_activity.assert_awaited_once_with(
        db_uri=api.db_uri,
        effective_thread_id=f"user:23:thread:{THREAD_ID}",
        user_id=23,
        client_thread_id=THREAD_ID,
    )

    agent_service.chat_stream.assert_called_once_with(
        f"user:23:thread:{THREAD_ID}",
        USER_MESSAGE,
        "test-user-token",
    )


# ========================================
# TEST 8: AUTHENTICATION HTTP ERROR
# ========================================

def test_chat_stream_propagates_authentication_http_error(
    agent_service,
    monkeypatch,
):

    verify_token = AsyncMock(
        side_effect=HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
        )
    )

    monkeypatch.setattr(
        api,
        "verify_user_token",
        verify_token,
    )

    response = post_chat_stream(
        headers={
            "Authorization": "Bearer expired-token",
        }
    )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED

    assert (
        response.json()["detail"]
        == "Invalid or expired token."
    )

    agent_service.chat_stream.assert_not_called()


# ========================================
# TEST 9: INVALID REQUEST BODY
# ========================================

def test_chat_stream_rejects_invalid_request_body(
    agent_service,
):

    response = post_chat_stream({
        "thread_id": "",
        "user_message": USER_MESSAGE,
    })

    assert response.status_code == (
        status.HTTP_422_UNPROCESSABLE_ENTITY
    )

    agent_service.chat_stream.assert_not_called()


# ========================================
# TEST 10: HITL APPROVAL REQUIRED
# ========================================

def test_chat_stream_returns_approval_required_event(
    agent_service,
):

    async def approval_chunks():

        yield {
            "type": "approval_required",
            "interrupt_id": "interrupt-test-123",
            "approval": {
                "type": "cart_action_approval",
                "action": "add_to_cart",
                "arguments": {
                    "product_id": 134,
                    "quantity": 1,
                },
            },
        }

    agent_service.chat_stream.return_value = approval_chunks()

    response = post_chat_stream()

    assert response.status_code == 200

    assert "event: approval_required" in response.text

    assert "interrupt-test-123" in response.text

    assert '"product_id": 134' in response.text

    assert (
        'event: done\ndata: {"status": "waiting_for_approval"}'
        in response.text
    )

    assert "event: error" not in response.text
