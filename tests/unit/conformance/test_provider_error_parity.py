"""Completed-call provider error observations through the public facade."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import importlib.util
import re
from typing import Any

import httpx
import pytest
import requests_mock
import respx

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
)
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


@dataclass(frozen=True)
class _Route:
    name: str
    organization: str
    model: str
    path: str
    kwargs: dict[str, Any]
    call_kwargs: dict[str, Any] | None = None


_ROUTES = (
    _Route("openai_chat", "openai", "gpt-4.1", "/chat/completions", {}),
    _Route("openai_responses", "openai", "gpt-5-nano", "/responses", {}),
    _Route("compatible_chat", "openai_compatible", "fixture-model", "/chat/completions", {"base_url": "https://fixture.invalid/v1"}),
    _Route("compatible_responses", "openai_compatible", "fixture-model", "/responses", {"base_url": "https://fixture.invalid/v1", "api_variant": "responses"}),
    _Route("claude", "anthropic", "claude-sonnet-4-5", "/messages", {}),
    _Route("anthropic_compatible", "anthropic_compatible", "fixture-model", "/messages", {"base_url": "https://fixture.invalid/v1"}),
    _Route("gemini", "google", "gemini-3.8-flash", ":generateContent", {}),
    _Route("mistral", "mistral", "mistral-large-4", "/responses", {}),
    _Route("xai", "xai", "grok-4.6", "/responses", {}),
    _Route("deepseek", "deepseek", "deepseek-flash", "/responses", {}),
    _Route("kimi", "kimi", "kimi-k2.6", "/chat/completions", {}),
    _Route("zai", "zai", "glm-5.3-flash", "/chat/completions", {}),
    _Route("qwen", "qwen", "qwen3.8-max", "/messages", {}, {"workspace_id": "fixture-workspace"}),
)

_OPTIONAL_MODULES = {
    "mistral": "llm_api_adapter_mistral",
    "xai": "llm_api_adapter_xai",
    "deepseek": "llm_api_adapter_deepseek",
    "kimi": "llm_api_adapter_kimi",
    "zai": "llm_api_adapter_zai",
    "qwen": "llm_api_adapter_qwen",
}
_MESSAGES = [{"role": "user", "content": "synthetic error parity"}]


def _facade(route: _Route, transport: str) -> UniversalLLMAPIAdapter:
    module = _OPTIONAL_MODULES.get(route.organization)
    if module is not None and importlib.util.find_spec(module) is None:
        pytest.skip(f"optional provider package {module} is not installed")
    return UniversalLLMAPIAdapter(
        organization=route.organization,
        model=route.model,
        api_key="synthetic-test-key",
        transport=transport,
        **route.kwargs,
    )


def _invoke(adapter: UniversalLLMAPIAdapter, route: _Route, mode: str) -> Any:
    arguments = {"messages": _MESSAGES, "max_tokens": 64, **(route.call_kwargs or {})}
    if mode == "chat":
        return adapter.chat(**arguments)
    return adapter.achat(**arguments)


async def _await_call(coroutine: Any) -> Any:
    return await coroutine


def _assert_error(
    error: LLMAPIError,
    *,
    exception: type[LLMAPIError],
    message: str,
    detail: str | None,
) -> None:
    expected_text = message if detail is None else f"{message} Detail: {detail}"
    assert type(error) is exception
    assert error.message == message
    assert error.detail == detail
    assert error.args == (expected_text,)
    assert str(error) == expected_text


def _run_failure(
    route: _Route,
    *,
    transport: str,
    mode: str,
    status: int,
    body: dict[str, Any],
) -> LLMAPIError:
    """Make exactly one mocked POST through a real facade and return its error."""
    adapter = _facade(route, transport)
    expected_path = route.path

    if transport == "requests":
        assert mode == "chat"
        with requests_mock.Mocker() as mocker:
            mocker.post(requests_mock.ANY, status_code=status, json=body)
            with pytest.raises(LLMAPIError) as caught:
                _invoke(adapter, route, mode)
            assert mocker.call_count == 1
            assert httpx.URL(mocker.last_request.url).path.endswith(expected_path)
            return caught.value

    with respx.mock(assert_all_called=True) as router:
        mocked = router.post(re.compile(r"https?://.*")).mock(
            return_value=httpx.Response(status, json=body)
        )
        coroutine = _invoke(adapter, route, mode) if mode == "achat" else None
        assert mocked.call_count == 0
        with pytest.raises(LLMAPIError) as caught:
            if mode == "chat":
                _invoke(adapter, route, mode)
            else:
                asyncio.run(_await_call(coroutine))
        assert mocked.call_count == 1
        assert mocked.calls[0].request.url.path.endswith(expected_path)
        return caught.value


_CALL_MODES = (("requests", "chat"), ("httpx", "chat"), ("httpx", "achat"))
_RATE = {"error": {"message": "synthetic throttle"}}
_UNKNOWN = {"error": {"type": "fixture_unknown_error", "code": "fixture_unknown_error", "message": "synthetic fallback"}}


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_completed_rate_limit_baseline(route: _Route, transport: str, mode: str) -> None:
    error = _run_failure(route, transport=transport, mode=mode, status=429, body=_RATE)
    _assert_error(
        error,
        exception=LLMAPIRateLimitError,
        message="Rate limit exceeded.",
        detail="synthetic throttle",
    )


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_completed_unknown_type_status_fallback_baseline(
    route: _Route, transport: str, mode: str
) -> None:
    error = _run_failure(route, transport=transport, mode=mode, status=400, body=_UNKNOWN)
    _assert_error(
        error,
        exception=LLMAPIClientError,
        message="Client error occurred.",
        detail="synthetic fallback",
    )


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_openai_legacy_invalid_authentication_alias_and_status_priority(
    transport: str, mode: str
) -> None:
    route = _ROUTES[0]
    alias_body = {"error": {"type": "InvalidAuthenticationError", "message": "synthetic auth"}}
    for status, exception, message in (
        (400, LLMAPIAuthorizationError, "Authentication or authorization failed."),
        (429, LLMAPIRateLimitError, "Rate limit exceeded."),
    ):
        error = _run_failure(route, transport=transport, mode=mode, status=status, body=alias_body)
        _assert_error(error, exception=exception, message=message, detail="synthetic auth")


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
@pytest.mark.parametrize(
    "status, exception, message, error_status, error_message",
    (
        (400, LLMAPIClientError, "Client error occurred.", "DEADLINE_EXCEEDED", "synthetic deadline"),
        (504, LLMAPIServerError, "Server error occurred.", "DEADLINE_EXCEEDED", "synthetic deadline"),
        (401, LLMAPIAuthorizationError, "Authentication or authorization failed.", "DEADLINE_EXCEEDED", "synthetic auth"),
        (429, LLMAPIRateLimitError, "Rate limit exceeded.", "DEADLINE_EXCEEDED", "synthetic throttle"),
    ),
)
def test_gemini_deadline_baseline_and_higher_priority_statuses(
    transport: str,
    mode: str,
    status: int,
    exception: type[LLMAPIError],
    message: str,
    error_status: str,
    error_message: str,
) -> None:
    route = _ROUTES[6]
    body = {"error": {"code": 4, "status": error_status, "message": error_message}}
    error = _run_failure(route, transport=transport, mode=mode, status=status, body=body)
    _assert_error(error, exception=exception, message=message, detail=error_message)


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_openai_compatible_completed_responses_failed_baseline(
    transport: str, mode: str
) -> None:
    route = _ROUTES[3]
    body = {
        "id": "resp_fixture",
        "status": "failed",
        "error": {"type": "server_error", "message": "synthetic response failure"},
    }
    error = _run_failure(route, transport=transport, mode=mode, status=200, body=body)
    _assert_error(
        error,
        exception=LLMAPIClientError,
        message="The compatible server returned a malformed Responses response.",
        detail=None,
    )
