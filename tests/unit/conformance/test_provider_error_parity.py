"""Completed-call provider error observations through the public facade."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
import json
import re
from typing import Any, Callable, Iterator

import httpx
import requests
import pytest
import requests_mock
import respx

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPIUsageLimitError,
)
from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.fixtures.openai_compatible import (
    responses_text_sse_lines,
    text_sse_lines,
)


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
    _Route("claude", "anthropic", "claude-sonnet-4-6", "/messages", {}),
    _Route("anthropic_compatible", "anthropic_compatible", "fixture-model", "/messages", {"base_url": "https://fixture.invalid/v1"}),
    _Route("gemini", "google", "gemini-3.8-flash", ":generateContent", {}),
    _Route("mistral", "mistral", "mistral-large-4", "/responses", {}),
    _Route("xai", "xai", "grok-4.6", "/responses", {}),
    _Route("deepseek", "deepseek", "deepseek-flash", "/responses", {}),
    _Route("kimi", "kimi", "kimi-k2.6", "/chat/completions", {}),
    _Route("zai", "zai", "glm-5.3-flash", "/chat/completions", {}),
    _Route("qwen", "qwen", "qwen3.8-max", "/messages", {}, {"workspace_id": "fixture-workspace"}),
)

_OPTIONAL_DISTRIBUTIONS = {
    "mistral": "llm-api-adapter-mistral",
    "xai": "llm-api-adapter-xai",
    "deepseek": "llm-api-adapter-deepseek",
    "kimi": "llm-api-adapter-kimi",
    "zai": "llm-api-adapter-zai",
    "qwen": "llm-api-adapter-qwen",
}
_MESSAGES = [{"role": "user", "content": "synthetic error parity"}]


def _facade(route: _Route, transport: str, error_rules=None) -> UniversalLLMAPIAdapter:
    package = _OPTIONAL_DISTRIBUTIONS.get(route.organization)
    if package is not None:
        try:
            distribution(package)
        except PackageNotFoundError:
            pytest.skip(f"optional provider distribution {package} is not installed")
    return UniversalLLMAPIAdapter(
        organization=route.organization,
        model=route.model,
        api_key="synthetic-test-key",
        transport=transport,
        error_rules=error_rules,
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
    error_rules=None,
    fallback: type[LLMAPIError] | None = None,
) -> LLMAPIError:
    """Make exactly one mocked POST through a real facade and return its error."""
    adapter = _facade(route, transport, error_rules)
    if fallback is not None:
        adapter.adapter.error_rules = adapter.adapter.error_rules.extend(fallback=fallback)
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
_STREAM_MODES = (
    ("requests", "stream_chat"),
    ("httpx", "stream_chat"),
    ("httpx", "astream_chat"),
)
_RATE = {"error": {"message": "synthetic throttle"}}
_UNKNOWN = {"error": {"type": "fixture_unknown_error", "code": "fixture_unknown_error", "message": "synthetic fallback"}}


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_zai_quota_auth_precedence_and_caller_code_rule(
    transport: str, mode: str,
) -> None:
    route = _ROUTES[11]
    # Native auth indicators precede the HTTP 402 quota decision.
    auth_error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=402,
        body={"error": {"code": "zai_native_code", "type": "authentication_error", "message": "synthetic auth"}},
    )
    _assert_error(
        auth_error,
        exception=LLMAPIAuthorizationError,
        message="Authentication or authorization failed.",
        detail="synthetic auth",
    )
    assert auth_error.provider_error.code == "zai_native_code"
    assert auth_error.provider_error.error_type == "authentication_error"

    quota_error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=402,
        body={"error": {"code": "zai_quota_code", "type": "unknown_quota", "message": "synthetic quota"}},
    )
    _assert_error(
        quota_error,
        exception=LLMAPIUsageLimitError,
        message="Usage limit exceeded.",
        detail="synthetic quota",
    )

    caller_rule = LLMAPIRateLimitError.rule(codes=("zai_quota_code",))
    caller_error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=402,
        body={"error": {"code": "zai_quota_code", "type": "unknown_quota", "message": "synthetic quota"}},
        error_rules=(caller_rule,),
    )
    _assert_error(
        caller_error,
        exception=LLMAPIRateLimitError,
        message="Rate limit exceeded.",
        detail="synthetic quota",
    )
    assert caller_error.provider_error.code == "zai_quota_code"
    assert caller_error.provider_error.error_type == "unknown_quota"


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_zai_auth_message_precedes_quota_and_non_string_type_keeps_code_distinct(
    transport: str, mode: str,
) -> None:
    route = _ROUTES[11]
    message_auth = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=402,
        body={"error": {"message": "INVALID CREDENTIALS"}},
    )
    _assert_error(
        message_auth,
        exception=LLMAPIAuthorizationError,
        message="Authentication or authorization failed.",
        detail="INVALID CREDENTIALS",
    )

    malformed_type = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=400,
        body={"error": {"code": "authentication_error", "type": 17, "message": "synthetic"}},
    )
    _assert_error(
        malformed_type,
        exception=LLMAPIClientError,
        message="Client error occurred.",
        detail="synthetic",
    )
    assert malformed_type.provider_error.code == "authentication_error"
    assert malformed_type.provider_error.error_type is None

    caller_code_error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=400,
        body={"error": {"code": "authentication_error", "type": 17, "message": "synthetic"}},
        error_rules=(LLMAPIRateLimitError.rule(codes=("authentication_error",)),),
    )
    _assert_error(
        caller_code_error,
        exception=LLMAPIRateLimitError,
        message="Rate limit exceeded.",
        detail="synthetic",
    )
    assert caller_code_error.provider_error.code == "authentication_error"
    assert caller_code_error.provider_error.error_type is None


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
        (400, LLMAPITimeoutError, "Request timed out.", "DEADLINE_EXCEEDED", "synthetic deadline"),
        (504, LLMAPITimeoutError, "Request timed out.", "DEADLINE_EXCEEDED", "synthetic deadline"),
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
    assert error.provider_error.http_status == status
    assert error.provider_error.code == 4
    assert type(error.provider_error.code) is int
    assert error.provider_error.error_type == error_status


@pytest.mark.unit
@pytest.mark.parametrize("route", (_ROUTES[7], _ROUTES[10]), ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_kimi_and_mistral_http_caller_rule_match_original_code_independently(
    route: _Route, transport: str, mode: str
) -> None:
    code = "shared_caller_code"
    body = {
        "error": {
            "code": code,
            "type": "rate_limit_error",
            "message": "synthetic provider conflict",
        },
    }
    matched = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=429,
        body=body,
        error_rules=(LLMAPIAuthorizationError.rule(codes=(code,)),),
    )
    assert type(matched) is LLMAPIAuthorizationError
    assert matched.detail == "synthetic provider conflict"
    assert matched.provider_error.code == code
    assert matched.provider_error.error_type == "rate_limit_error"

    type_only = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=429,
        body=body,
        error_rules=(LLMAPIAuthorizationError.rule(error_types=(code,)),),
    )
    assert type(type_only) is LLMAPIRateLimitError


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_xai_responses_http_caller_code_rule_keeps_type_and_diagnostics(
    transport: str, mode: str
) -> None:
    code = "xai_caller_code"
    body = {"error": {"code": code, "type": "rate_limit_error", "message": "synthetic xAI failure"}}
    error = _run_failure(
        _ROUTES[8], transport=transport, mode=mode, status=429, body=body,
        error_rules=(LLMAPIAuthorizationError.rule(codes=(code,)),),
    )
    assert type(error) is LLMAPIAuthorizationError
    assert error.detail == "synthetic xAI failure"
    assert error.provider_error is not None
    assert error.provider_error.http_status == 429
    assert error.provider_error.code == code
    assert error.provider_error.error_type == "rate_limit_error"

    type_only = _run_failure(
        _ROUTES[8], transport=transport, mode=mode, status=429, body=body,
        error_rules=(LLMAPIAuthorizationError.rule(error_types=(code,)),),
    )
    assert type(type_only) is LLMAPIRateLimitError


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_kimi_sse_caller_rule_is_bound_through_deferred_stream(
    transport: str, mode: str
) -> None:
    route = _ROUTES[10]
    code = "kimi_stream_caller_code"
    rule = LLMAPIAuthorizationError.rule(codes=(code,))
    adapter = _facade(route, transport, error_rules=(rule,))
    body = (
        'data: {"choices":[{"index":0,"delta":{"content":"X"}}]}\n\n'
        'event: error\n'
        'data: {"error":{"code":"kimi_stream_caller_code",'
        '"type":"rate_limit_error","message":"synthetic Kimi stream"}}\n\n'
    )
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
    _assert_stream_error(
        observation,
        exception=LLMAPIAuthorizationError,
        message="Authentication or authorization failed.",
        detail="synthetic Kimi stream",
        error_step="later_read",
    )
    assert observation.error.provider_error.code == code
    assert observation.error.provider_error.error_type == "rate_limit_error"
    assert observation.yielded == ["X"]


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_mistral_responses_failed_sse_applies_caller_code_rule(
    transport: str, mode: str
) -> None:
    route = _ROUTES[7]
    code = "mistral_stream_caller_code"
    adapter = _facade(
        route,
        transport,
        error_rules=(LLMAPIRateLimitError.rule(codes=(code,)),),
    )
    body = (
        'event: response.output_text.delta\ndata: '
        '{"type":"response.output_text.delta","delta":"X"}\n\n'
        'event: response.failed\ndata: '
        '{"type":"response.failed","response":{"error":'
        '{"code":"mistral_stream_caller_code","type":"authentication_error",'
        '"message":"synthetic Mistral terminal"}}}\n\n'
    )
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    _assert_stream_error(
        observation,
        exception=LLMAPIRateLimitError,
        message="Rate limit exceeded.",
        detail="synthetic Mistral terminal",
        error_step="later_read",
    )
    assert observation.error.provider_error.code == code
    assert observation.error.provider_error.error_type == "authentication_error"
    assert observation.yielded == ["X"]


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_kimi_unmatched_http_uses_configured_policy_fallback(
    transport: str, mode: str
) -> None:
    error = _run_failure(
        _ROUTES[10],
        transport=transport,
        mode=mode,
        status=400,
        body={"error": {"type": "unknown_kimi_error", "message": "synthetic fallback"}},
        fallback=LLMAPIServerError,
    )
    assert type(error) is LLMAPIServerError
    assert error.detail == "synthetic fallback"


@pytest.mark.unit
@pytest.mark.parametrize(
    "status, exception",
    ((400, LLMAPIClientError), (504, LLMAPIServerError)),
)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_gemini_http_status_ranges_without_named_timeout(
    transport: str, mode: str, status: int, exception: type[LLMAPIError]
) -> None:
    route = _ROUTES[6]
    error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=status,
        body={"error": {"code": 4, "message": "synthetic range failure"}},
    )
    _assert_error(
        error,
        exception=exception,
        message=(
            "Client error occurred."
            if exception is LLMAPIClientError
            else "Server error occurred."
        ),
        detail="synthetic range failure",
    )
    assert error.provider_error.http_status == status
    assert error.provider_error.code == 4
    assert error.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
@pytest.mark.parametrize(
    "rule, body, expected",
    (
        pytest.param(
            ErrorRule(LLMAPIServerError, error_types=("GOOGLE_NAMED_STATUS",)),
            {"error": {"code": 7, "status": "GOOGLE_NAMED_STATUS", "message": "named"}},
            LLMAPIServerError,
            id="named-status",
        ),
        pytest.param(
            ErrorRule(LLMAPIServerError, codes=(7,)),
            {"error": {"code": 7, "status": "UNMATCHED_STATUS", "message": "code"}},
            LLMAPIServerError,
            id="provider-code",
        ),
        pytest.param(
            ErrorRule(LLMAPIAuthorizationError, http_statuses=(418,)),
            {"error": {"code": 7, "status": "UNMATCHED_STATUS", "message": "http"}},
            LLMAPIAuthorizationError,
            id="http-status",
        ),
    ),
)
def test_gemini_caller_rules_match_independent_fields(
    transport: str,
    mode: str,
    rule: ErrorRule,
    body: dict[str, Any],
    expected: type[LLMAPIError],
) -> None:
    error = _run_failure(
        _ROUTES[6], transport=transport, mode=mode, status=418,
        body=body, error_rules=(rule,),
    )
    assert type(error) is expected


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_gemini_caller_miss_keeps_deadline_builtin(
    transport: str, mode: str
) -> None:
    error = _run_failure(
        _ROUTES[6],
        transport=transport,
        mode=mode,
        status=418,
        body={"error": {"code": 4, "status": "DEADLINE_EXCEEDED", "message": "deadline"}},
        error_rules=(ErrorRule(LLMAPIServerError, error_types=("OTHER_STATUS",)),),
    )
    assert type(error) is LLMAPITimeoutError
    assert error.provider_error.http_status == 418
    assert error.provider_error.code == 4
    assert error.provider_error.error_type == "DEADLINE_EXCEEDED"


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_gemini_http_code_is_never_a_named_status_alias(
    transport: str, mode: str
) -> None:
    error = _run_failure(
        _ROUTES[6],
        transport=transport,
        mode=mode,
        status=418,
        body={"error": {"code": "INTERNAL", "message": "synthetic HTTP alias"}},
        error_rules=(ErrorRule(LLMAPIAuthorizationError, error_types=("INTERNAL",)),),
    )
    assert type(error) is LLMAPIClientError
    assert error.provider_error.http_status == 418
    assert error.provider_error.code == "INTERNAL"
    assert error.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "transport, mode",
    (("requests", "stream_chat"), ("httpx", "stream_chat"), ("httpx", "astream_chat")),
)
def test_gemini_configured_fallback_is_preserved(
    transport: str, mode: str
) -> None:
    adapter = _facade(_ROUTES[6], transport)
    adapter.adapter.error_rules = adapter.adapter.error_rules.extend(
        fallback=LLMAPIServerError
    )
    body = 'data: {"error":{"code":"UNKNOWN","status":"UNKNOWN","message":"fallback"}}\n\n'
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, _ROUTES[6], mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is LLMAPIServerError
    assert observation.error.detail == "fallback"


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
    assert error.provider_error.http_status is None
    assert error.provider_error.code is None
    assert error.provider_error.error_type == "server_error"


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", (("httpx", "chat"), ("httpx", "achat")))
@pytest.mark.parametrize("error_body", ("missing", None, "invalid"))
def test_compatible_failed_responses_without_structured_error_still_raise_at_client(
    transport: str, mode: str, error_body: Any
) -> None:
    route = _ROUTES[3]
    body: dict[str, Any] = {"id": "resp_fixture", "status": "failed"}
    if error_body != "missing":
        body["error"] = error_body

    error = _run_failure(route, transport=transport, mode=mode, status=200, body=body)

    assert type(error) is LLMAPIClientError
    assert error.message == (
        "The compatible server returned a malformed Responses response."
    )
    assert error.detail is None
    assert error.args == (
        "The compatible server returned a malformed Responses response.",
    )
    assert error.provider_error is None


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_openai_compatible_connection_rules_override_409_but_keep_builtin_400(
    transport: str, mode: str
) -> None:
    route = _ROUTES[2]
    rules = (ErrorRule(
        LLMAPIRateLimitError,
        http_statuses=(409,),
        codes=("fixture_conflict",),
        message="Connection-specific conflict.",
    ),)
    for status, expected_type, expected_message in (
        (409, LLMAPIRateLimitError, "Connection-specific conflict."),
        (400, LLMAPIClientError, "Client error occurred."),
    ):
        error = _run_failure(
            route, transport=transport, mode=mode, status=status,
            body={"error": {"code": "fixture_conflict", "type": "vendor_conflict", "message": "synthetic"}},
            error_rules=rules,
        )
        assert type(error) is expected_type
        if status == 409:
            assert error.message == expected_message
            assert error.provider_error.code == "fixture_conflict"
            assert error.provider_error.error_type == "vendor_conflict"
        else:
            assert error.message == expected_message


@pytest.mark.unit
def test_openai_compatible_caller_type_rule_does_not_consume_the_code_alias() -> None:
    error = _run_failure(
        _ROUTES[2], transport="requests", mode="chat", status=400,
        body={"error": {"code": "fixture_custom", "type": "vendor_custom", "message": "synthetic"}},
        error_rules=(ErrorRule(LLMAPIRateLimitError, error_types=("fixture_custom",)),),
    )
    assert type(error) is LLMAPIClientError
    assert error.provider_error.code == "fixture_custom"
    assert error.provider_error.error_type == "vendor_custom"


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[:2], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_native_openai_facade_applies_connection_code_rule(
    route: _Route, transport: str, mode: str
) -> None:
    error = _run_failure(
        route, transport=transport, mode=mode, status=400,
        body={"error": {"code": "fixture_native_code", "type": "vendor_native_type", "message": "synthetic native"}},
        error_rules=(ErrorRule(
            LLMAPIServerError,
            codes=("fixture_native_code",),
            message="Native connection override.",
        ),),
    )
    assert type(error) is LLMAPIServerError
    assert error.message == "Native connection override."
    assert error.provider_error.code == "fixture_native_code"
    assert error.provider_error.error_type == "vendor_native_type"


@pytest.mark.unit
@pytest.mark.parametrize("matched", (True, False), ids=("matched", "unmatched"))
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
@pytest.mark.parametrize("route", (_ROUTES[3], _ROUTES[7]), ids=lambda route: route.name)
def test_responses_failed_applies_only_matching_caller_rules(
    route: _Route, matched: bool, transport: str, mode: str
) -> None:
    code = "fixture_terminal" if matched else "other_terminal"
    rules = (ErrorRule(
        LLMAPIServerError,
        codes=("fixture_terminal",),
        message="Connection-specific terminal failure.",
    ),)
    error = _run_failure(
        route, transport=transport, mode=mode, status=200,
        body={"id": "response_fixture", "status": "failed", "error": {"code": code, "type": "vendor_terminal", "message": "synthetic terminal"}},
        error_rules=rules,
    )
    if matched:
        assert type(error) is LLMAPIServerError
        assert error.message == "Connection-specific terminal failure."
        assert error.provider_error.code == code
        assert error.provider_error.error_type == "vendor_terminal"
    else:
        assert type(error) is LLMAPIClientError
        assert error.message == "The compatible server returned a malformed Responses response."
    assert error.detail is None
    assert error.provider_error.http_status is None
    assert error.provider_error.code == code
    assert error.provider_error.error_type == "vendor_terminal"


@pytest.mark.unit
def test_openai_compatible_completed_failure_has_no_http_status_for_rule_matching() -> None:
    error = _run_failure(
        _ROUTES[3], transport="httpx", mode="chat", status=200,
        body={"id": "response_fixture", "status": "failed", "error": {"code": "fixture_terminal", "type": "vendor_terminal"}},
        error_rules=(ErrorRule(
            LLMAPIServerError,
            http_statuses=(200,),
            codes=("fixture_terminal",),
        ),),
    )
    assert type(error) is LLMAPIClientError
    assert error.provider_error.http_status is None


@pytest.mark.unit
@pytest.mark.parametrize("matched", (True, False), ids=("same-class-rule", "custom-fallback"))
def test_openai_compatible_completed_failure_preserves_none_detail_and_route_fallback(
    matched: bool,
) -> None:
    code = "same_class_rule" if matched else "missed_rule"
    error = _run_failure(
        _ROUTES[3], transport="httpx", mode="chat", status=200,
        body={"id": "response_fixture", "status": "failed", "error": {
            "code": code, "type": "vendor_terminal", "message": "synthetic-test-key"
        }},
        error_rules=(ErrorRule(
            LLMAPIClientError,
            codes=("same_class_rule",),
            message="Matched client rule.",
        ),),
        fallback=LLMAPIServerError,
    )
    if matched:
        assert type(error) is LLMAPIClientError
        assert error.message == "Matched client rule."
    else:
        assert type(error) is LLMAPIServerError
        assert error.message == "Server error occurred."
    assert error.detail is None
    assert "synthetic-test-key" not in str(error)
    assert error.provider_error.code == code


@pytest.mark.unit
def test_openai_compatible_unstructured_completed_failure_keeps_fixed_message_with_custom_fallback() -> None:
    error = _run_failure(
        _ROUTES[3], transport="httpx", mode="chat", status=200,
        body={"id": "response_fixture", "status": "failed", "error": "unstructured"},
        fallback=LLMAPIServerError,
    )
    assert type(error) is LLMAPIClientError
    assert error.message == "The compatible server returned a malformed Responses response."
    assert error.detail is None
    assert error.provider_error is None


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[:4], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_openai_family_http_provider_diagnostics(
    route: _Route, transport: str, mode: str
) -> None:
    error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=400,
        body={
            "error": {
                "code": 27,
                "type": "vendor_specific_failure",
                "message": "synthetic diagnostic failure",
            }
        },
    )

    assert error.provider_error.http_status == 400
    assert error.provider_error.code == 27
    assert type(error.provider_error.code) is int
    assert error.provider_error.error_type == "vendor_specific_failure"


@dataclass
class _StreamObservation:
    yielded: list[str]
    callbacks: list[tuple[str, Any]]
    error: BaseException | None
    error_step: str | None
    read_attempts: int


@dataclass(frozen=True)
class _RequestProbe:
    count: Callable[[], int]
    path: Callable[[], str | None]
    url: Callable[[], str | None]


@contextmanager
def _mock_post(
    transport: str,
    *,
    status: int = 200,
    body: str = "",
    side_effect: BaseException | None = None,
) -> Iterator[_RequestProbe]:
    """Mock one real transport POST and expose its count and path while active."""
    headers = {"Content-Type": "text/event-stream"}
    if transport == "requests":
        with requests_mock.Mocker() as mocker:
            if side_effect is None:
                mocker.post(requests_mock.ANY, status_code=status, text=body, headers=headers)
            else:
                mocker.post(requests_mock.ANY, exc=side_effect)
            yield _RequestProbe(
                count=lambda: mocker.call_count,
                path=lambda: httpx.URL(mocker.last_request.url).path if mocker.last_request else None,
                url=lambda: mocker.last_request.url if mocker.last_request else None,
            )
        return

    with respx.mock(assert_all_called=False) as router:
        mocked = router.post(re.compile(r"https?://.*")).mock(
            side_effect=side_effect,
            return_value=httpx.Response(status, text=body, headers=headers),
        )
        yield _RequestProbe(
            count=lambda: mocked.call_count,
            path=lambda: mocked.calls[0].request.url.path if mocked.calls else None,
            url=lambda: str(mocked.calls[0].request.url) if mocked.calls else None,
        )


def _prepare_stream_observation(
    adapter: UniversalLLMAPIAdapter,
    route: _Route,
    request_probe: _RequestProbe,
    *,
    asynchronous: bool,
    **kwargs: Any,
) -> tuple[Any, list[str], list[tuple[str, Any]]]:
    callbacks: list[tuple[str, Any]] = []
    yielded: list[str] = []
    user_on_delta = kwargs.pop("on_delta", None)

    def on_chunk(chunk: Any) -> None:
        callbacks.append(("chunk", chunk.text))

    def on_delta(text: str) -> Any:
        callbacks.append(("delta", text))
        return user_on_delta(text) if user_on_delta is not None else None

    def on_done(response: Any) -> None:
        callbacks.append(("done", response.content))

    arguments = {
        "messages": _MESSAGES,
        "max_tokens": 64,
        **(route.call_kwargs or {}),
        **kwargs,
        "on_chunk": on_chunk,
        "on_delta": on_delta,
        "on_done": on_done,
    }
    iterator = adapter.astream_chat(**arguments) if asynchronous else adapter.stream_chat(**arguments)
    assert request_probe.count() == 0, "stream facade opened the provider before first read"
    return iterator, yielded, callbacks


async def _observe_stream(
    adapter: UniversalLLMAPIAdapter,
    route: _Route,
    request_probe: _RequestProbe,
    **kwargs: Any,
) -> _StreamObservation:
    """Create and consume the async facade iterator, observing each read."""
    iterator, yielded, callbacks = _prepare_stream_observation(
        adapter, route, request_probe, asynchronous=True, **kwargs
    )

    error: BaseException | None = None
    error_step: str | None = None
    read_attempts = 0
    while True:
        read_attempts += 1
        try:
            text = await anext(iterator)
            yielded.append(text)
            callbacks.append(("yield", text))
        except StopAsyncIteration:
            break
        except BaseException as exc:
            error = exc
            error_step = "first_read" if read_attempts == 1 else "later_read"
            break
    return _StreamObservation(yielded, callbacks, error, error_step, read_attempts)


def _observe_sync_stream(
    adapter: UniversalLLMAPIAdapter,
    route: _Route,
    request_probe: _RequestProbe,
    **kwargs: Any,
) -> _StreamObservation:
    """Observe Requests/HTTPX sync streams without creating an event loop."""
    iterator, yielded, callbacks = _prepare_stream_observation(
        adapter, route, request_probe, asynchronous=False, **kwargs
    )
    error: BaseException | None = None
    error_step: str | None = None
    read_attempts = 0
    while True:
        read_attempts += 1
        try:
            text = next(iterator)
            yielded.append(text)
            callbacks.append(("yield", text))
        except StopIteration:
            break
        except BaseException as exc:
            error = exc
            error_step = "first_read" if read_attempts == 1 else "later_read"
            break
    return _StreamObservation(yielded, callbacks, error, error_step, read_attempts)


def _observe_call(
    adapter: UniversalLLMAPIAdapter,
    route: _Route,
    mode: str,
    request_probe: _RequestProbe,
    **kwargs: Any,
) -> _StreamObservation:
    if mode == "stream_chat":
        return _observe_sync_stream(adapter, route, request_probe, **kwargs)
    return asyncio.run(_observe_stream(adapter, route, request_probe, **kwargs))


def _assert_stream_error(
    observation: _StreamObservation,
    *,
    exception: type[LLMAPIError],
    message: str,
    detail: str | None,
    error_step: str,
) -> None:
    assert isinstance(observation.error, LLMAPIError)
    assert observation.error_step == error_step
    assert observation.read_attempts == (1 if error_step == "first_read" else 2)
    _assert_error(
        observation.error,
        exception=exception,
        message=message,
        detail=detail,
    )


def _expected_stream_path(route: _Route) -> str:
    return "streamGenerateContent" if route.name == "gemini" else route.path


def _install_sync_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def send(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    mock_transport = httpx.MockTransport(send)
    original_client = httpx.Client

    def client_with_transport(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = mock_transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_with_transport)
    return requests


def _install_async_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], Any],
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    async def send(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return await handler(request)

    mock_transport = httpx.MockTransport(send)
    original_client = httpx.AsyncClient

    def client_with_transport(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = mock_transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_with_transport)
    return requests


class _TrackedSyncByteStream(httpx.SyncByteStream):
    def __init__(
        self,
        body: bytes | tuple[bytes, ...],
        trace: list[str],
        *,
        close_error: BaseException | None = None,
    ) -> None:
        self.body = (body,) if isinstance(body, bytes) else body
        self.trace = trace
        self.close_error = close_error
        self.iterations = 0

    def __iter__(self) -> Iterator[bytes]:
        for part in self.body:
            self.iterations += 1
            yield part

    def close(self) -> None:
        self.trace.append("close")
        if self.close_error is not None:
            raise self.close_error


class _SuspendingAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, body: bytes, *, close_error: BaseException | None = None) -> None:
        self.body = body
        self.close_error = close_error
        self.trace: list[str] = []
        self.suspended = asyncio.Event()
        self.release = asyncio.Event()

    async def __aiter__(self) -> Any:
        yield self.body
        self.suspended.set()
        await self.release.wait()
        yield self.body

    async def aclose(self) -> None:
        self.trace.append("close")
        if self.close_error is not None:
            raise self.close_error


def _sse_body(route: _Route, *, after_output: bool, gemini_deadline: bool = False) -> str:
    """Build one provider-shaped stream error, optionally after visible text."""
    if route.name == "gemini":
        first = '{"candidates":[{"content":{"parts":[{"text":"X"}]}}]}'
        failure = json.dumps({"error": {
            "code": 4,
            "status": "DEADLINE_EXCEEDED" if gemini_deadline else "RESOURCE_EXHAUSTED",
            "message": "synthetic deadline" if gemini_deadline else "synthetic failure",
        }})
        frames = ([f"data: {first}", ""] if after_output else []) + [f"data: {failure}", ""]
        return "\n".join(frames)

    if route.name in {"claude", "anthropic_compatible", "qwen"}:
        output_frames = [
            "event: message_start",
            'data: {"type":"message_start","message":{"id":"msg_fixture","content":[]}}',
            "",
            "event: content_block_start",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"X"}}',
            "",
        ]
        error = {"type": "error", "error": {"type": "rate_limit_error", "message": "synthetic failure"}}
        frames = output_frames if after_output else []
        frames += ["event: error", f"data: {json.dumps(error)}", ""]
        return "\n".join(frames)

    if route.name in {"openai_responses", "compatible_responses", "xai", "deepseek", "mistral"}:
        output_frames = [
            "event: response.output_text.delta",
            'data: {"type":"response.output_text.delta","delta":"X"}',
            "",
        ]
    else:
        output_frames = ['data: {"choices":[{"index":0,"delta":{"content":"X"}}]}', ""]
    # These routes accept a generic error event. The OpenAI family preserves its
    # historical client fallback; native organization policies recognize 429.
    error = {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded",
            "status": "RESOURCE_EXHAUSTED",
            "message": "synthetic failure",
        },
    }
    frames = output_frames if after_output else []
    frames += ["event: error", f"data: {json.dumps(error)}", ""]
    return "\n".join(frames)


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
@pytest.mark.parametrize("after_output", (False, True), ids=("first-read", "after-output"))
def test_stream_sse_error_baseline(route: _Route, transport: str, mode: str, after_output: bool) -> None:
    """Pin error class, delivery step, output and callbacks through the real facade."""
    adapter = _facade(route, transport)
    body = _sse_body(route, after_output=after_output)
    kwargs = {"buffer_chars": 1}
    expected = (
        LLMAPIClientError
        if route.name in {"openai_chat", "openai_responses", "compatible_chat", "compatible_responses"}
        else LLMAPIRateLimitError
    )

    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, **kwargs)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    if expected is LLMAPIRateLimitError:
        _assert_stream_error(
            observation, exception=expected, message="Rate limit exceeded.",
            detail="synthetic failure", error_step="later_read" if after_output else "first_read",
        )
    else:
        _assert_stream_error(
            observation, exception=expected, message="Client error occurred.",
            detail="synthetic failure", error_step="later_read" if after_output else "first_read",
        )
    if route.name in {
        "openai_chat",
        "openai_responses",
        "compatible_chat",
        "compatible_responses",
    }:
        assert observation.error.provider_error.http_status is None
        assert observation.error.provider_error.code == "rate_limit_exceeded"
        assert observation.error.provider_error.error_type == "rate_limit_error"
    expected_text = ["X"] if after_output else []
    assert observation.yielded == expected_text
    assert observation.callbacks == (
        [("chunk", "X"), ("delta", "X"), ("yield", "X")] if after_output else []
    )


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[:4], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
@pytest.mark.parametrize("rule_kind", ("code", "type", "missing_type", "status"))
def test_openai_facade_sse_caller_rules_receive_independent_fields(
    route: _Route, transport: str, mode: str, rule_kind: str
) -> None:
    code = "caller_stream_code"
    error_type = None if rule_kind == "missing_type" else "vendor_stream_type"
    if rule_kind == "code":
        rule = LLMAPIRateLimitError.rule(codes=(code,), message="Code rule matched.")
        expected = LLMAPIRateLimitError
    elif rule_kind in {"type", "missing_type"}:
        rule = LLMAPIRateLimitError.rule(error_types=(code,), message="Type rule matched.")
        expected = LLMAPIClientError
    else:
        rule = LLMAPIRateLimitError.rule(http_statuses=(429,))
        expected = LLMAPIClientError
    adapter = _facade(route, transport, error_rules=(rule,))
    if route.name.endswith("responses"):
        output = 'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"X"}\n\n'
    else:
        output = 'data: {"choices":[{"index":0,"delta":{"content":"X"}}]}\n\n'
    error = {"code": code, "message": "synthetic SSE failure"}
    if error_type is not None:
        error["type"] = error_type
    body = output + "event: error\ndata: " + json.dumps({"type": "error", "error": error}) + "\n\n"
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    expected_message = "Code rule matched." if rule_kind == "code" else "Client error occurred."
    _assert_stream_error(
        observation, exception=expected, message=expected_message,
        detail="synthetic SSE failure", error_step="later_read",
    )
    assert observation.error.provider_error.http_status is None
    assert observation.error.provider_error.code == code
    assert observation.error.provider_error.error_type == error_type
    assert observation.yielded == ["X"]
    assert observation.callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]


@pytest.mark.unit
@pytest.mark.parametrize("route", (_ROUTES[4], _ROUTES[5], _ROUTES[12]), ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_messages_http_caller_code_rule_overrides_distinct_type_and_status_policy(
    route: _Route, transport: str, mode: str
) -> None:
    code = "messages_caller_code"
    native_auth_type = "permission_denied" if route.name == "qwen" else "permission_error"
    body = {"error": {"code": code, "type": native_auth_type, "message": "synthetic conflict"}}
    expected_builtin = (
        LLMAPIClientError if route.name == "anthropic_compatible" else LLMAPIAuthorizationError
    )
    baseline = _run_failure(route, transport=transport, mode=mode, status=400, body=body)
    assert type(baseline) is expected_builtin
    assert baseline.provider_error.code == code
    assert baseline.provider_error.error_type == native_auth_type

    error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=400,
        body=body,
        error_rules=(LLMAPIRateLimitError.rule(codes=(code,), message="Caller code rule."),),
    )
    assert type(error) is LLMAPIRateLimitError
    assert error.message == "Caller code rule."
    assert error.detail == "synthetic conflict"
    assert error.provider_error.code == code
    assert error.provider_error.error_type == native_auth_type


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
@pytest.mark.parametrize(
    "status, body, expected",
    (
        (403, {}, LLMAPIAuthorizationError),
        (504, {}, LLMAPITimeoutError),
        (500, {"error": {"type": "timeout_error", "message": "synthetic timeout"}}, LLMAPITimeoutError),
        (
            500,
            {"error": {"code": "timeout_error", "type": "api_error", "message": "synthetic server"}},
            LLMAPIServerError,
        ),
        (
            500,
            {"error": {"type": "TIMEOUT_ERROR", "message": "synthetic server"}},
            LLMAPIServerError,
        ),
    ),
)
def test_messages_shared_http_classification(
    route: _Route,
    transport: str,
    mode: str,
    status: int,
    body: dict[str, Any],
    expected: type[LLMAPIError],
) -> None:
    error = _run_failure(route, transport=transport, mode=mode, status=status, body=body)
    assert type(error) is expected
    assert error.provider_error.http_status == status


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize("error_type", ("timeout_error", "TIMEOUT_ERROR"))
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_messages_timeout_error_sse_uses_shared_timeout_policy(
    route: _Route, error_type: str, transport: str, mode: str
) -> None:
    body = "event: error\ndata: " + json.dumps({
        "type": "error",
        "error": {"type": error_type, "message": "synthetic SSE timeout"},
    }) + "\n\n"
    adapter = _facade(route, transport)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
    expected = (
        LLMAPITimeoutError
        if error_type == "timeout_error" or route.name == "anthropic_compatible"
        else LLMAPIClientError
    )
    assert type(observation.error) is expected
    assert observation.error.provider_error.error_type == error_type


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize("code", ("timeout_error", "TIMEOUT_ERROR"))
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_messages_timeout_error_code_without_type_uses_fallback(
    route: _Route, code: str, transport: str, mode: str
) -> None:
    body = "event: error\ndata: " + json.dumps({
        "type": "error",
        "error": {"code": code, "message": "synthetic code only"},
    }) + "\n\n"
    adapter = _facade(route, transport)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is LLMAPIClientError
    assert observation.error.provider_error.code == code
    assert observation.error.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize(
    "status, expected",
    ((401, LLMAPIAuthorizationError), (429, LLMAPIRateLimitError)),
)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_messages_http_status_priority_over_timeout_type(
    route: _Route,
    status: int,
    expected: type[LLMAPIError],
    transport: str,
    mode: str,
) -> None:
    error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=status,
        body={"error": {"type": "timeout_error", "message": "synthetic conflict"}},
    )
    assert type(error) is expected


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_messages_caller_rule_overrides_status_and_timeout_type(
    route: _Route, transport: str, mode: str
) -> None:
    error = _run_failure(
        route,
        transport=transport,
        mode=mode,
        status=429,
        body={"error": {"type": "timeout_error", "message": "synthetic conflict"}},
        error_rules=(LLMAPIServerError.rule(http_statuses=(429,)),),
    )
    assert type(error) is LLMAPIServerError


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _CALL_MODES)
def test_messages_408_compatibility_divergence_is_preserved(
    route: _Route, transport: str, mode: str
) -> None:
    error = _run_failure(route, transport=transport, mode=mode, status=408, body={})
    expected = LLMAPITimeoutError if route.name == "anthropic_compatible" else LLMAPIClientError
    assert type(error) is expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "route, error_type, expected",
    (
        (_ROUTES[4], "AuthenticationError", LLMAPIAuthorizationError),
        (_ROUTES[4], "APIError", LLMAPIServerError),
        (_ROUTES[4], "APIERROR", LLMAPIClientError),
        (_ROUTES[5], "invalid_api_key", LLMAPIAuthorizationError),
        (_ROUTES[5], "rate_limit_exceeded", LLMAPIRateLimitError),
        (_ROUTES[5], "server_error", LLMAPIServerError),
        (_ROUTES[5], "internal_error", LLMAPIServerError),
    ),
)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_messages_provider_aliases_remain_local(
    route: _Route,
    error_type: str,
    expected: type[LLMAPIError],
    transport: str,
    mode: str,
) -> None:
    body = "event: error\ndata: " + json.dumps({
        "type": "error",
        "error": {"type": error_type, "message": "synthetic alias"},
    }) + "\n\n"
    adapter = _facade(route, transport)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is expected
    assert observation.error.provider_error.error_type == error_type


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
def test_messages_504_httpx_unread_body_is_timeout(
    route: _Route, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = _facade(route, "httpx")
    body_reads: list[bool] = []

    class UnreadBody(httpx.SyncByteStream):
        def __iter__(self):
            body_reads.append(True)
            yield b"unavailable synthetic response body"

        def close(self) -> None:
            pass

    requests = _install_sync_mock_transport(
        monkeypatch, lambda _request: httpx.Response(504, stream=UnreadBody())
    )
    with pytest.raises(LLMAPITimeoutError) as caught:
        adapter.chat(messages=_MESSAGES, max_tokens=64)
    assert len(requests) == 1
    assert requests[0].url.path.endswith(route.path)
    # HTTPX may buffer while raising its HTTP status error; JSON classification
    # still succeeds when the response body cannot be parsed.
    assert body_reads == [True]
    assert caught.value.provider_error.http_status == 504
    assert caught.value.provider_error.code is None
    assert caught.value.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[4:6], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_messages_facade_factory_preserves_configured_fallback(
    route: _Route, transport: str, mode: str
) -> None:
    adapter = _facade(route, transport)
    adapter.adapter.error_rules = adapter.adapter.error_rules.extend(fallback=LLMAPIServerError)
    body = "event: error\ndata: " + json.dumps({
        "type": "error",
        "error": {"code": "unmatched", "type": "unmatched", "message": "synthetic fallback"},
    }) + "\n\n"
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    error = observation.error
    assert observation.error_step == "first_read"
    assert observation.yielded == []
    assert observation.callbacks == []
    assert type(error) is LLMAPIServerError
    assert error.detail == "synthetic fallback"
    assert error.provider_error.http_status is None
    assert error.provider_error.code == "unmatched"
    assert error.provider_error.error_type == "unmatched"


@pytest.mark.unit
@pytest.mark.parametrize("route", (_ROUTES[4], _ROUTES[5], _ROUTES[12]), ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
@pytest.mark.parametrize("rule_kind", ("code", "type_only"))
def test_messages_sse_caller_rules_use_independent_original_fields(
    route: _Route, transport: str, mode: str, rule_kind: str
) -> None:
    code = "messages_sse_caller_code"
    native_auth_type = "permission_denied" if route.name == "qwen" else "permission_error"
    value = {"code": code, "type": native_auth_type, "message": "synthetic SSE conflict"}
    body = "event: error\ndata: " + json.dumps({"type": "error", "error": value}) + "\n\n"
    rule = (
        LLMAPIRateLimitError.rule(codes=(code,), message="Caller SSE code rule.")
        if rule_kind == "code"
        else LLMAPIRateLimitError.rule(error_types=(code,), message="Must not match.")
    )
    adapter = _facade(route, transport, error_rules=(rule,))
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    expected = LLMAPIRateLimitError if rule_kind == "code" else LLMAPIAuthorizationError
    expected_message = (
        "Caller SSE code rule."
        if rule_kind == "code"
        else "Authentication or authorization failed."
    )
    assert type(observation.error) is expected
    assert observation.error.message == expected_message
    assert observation.error.provider_error.http_status is None
    assert observation.error.provider_error.code == code
    assert observation.error.provider_error.error_type == native_auth_type
    assert observation.error_step == "first_read"
    assert observation.yielded == []
    assert observation.callbacks == []


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES[:4], ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_openai_facade_stream_open_status_rule_precedes_builtin_status(
    route: _Route, transport: str, mode: str
) -> None:
    adapter = _facade(
        route, transport,
        error_rules=(LLMAPIServerError.rule(
            http_statuses=(429,), message="Stream-open override."
        ),),
    )
    with _mock_post(transport, status=429, body='{"error":{"message":"synthetic stream throttle"}}') as probe:
        observation = _observe_call(adapter, route, mode, probe)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    assert type(observation.error) is LLMAPIServerError
    assert observation.error.message == "Stream-open override."
    assert observation.error_step == "first_read"
    assert observation.read_attempts == 1
    assert observation.error.detail
    assert observation.yielded == []
    assert observation.callbacks == []
    assert observation.error.provider_error.http_status == 429


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_gemini_deadline_sse_baseline(transport: str, mode: str) -> None:
    route = _ROUTES[6]
    adapter = _facade(route, transport)
    body = _sse_body(route, after_output=True, gemini_deadline=True)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    _assert_stream_error(
        observation,
        exception=LLMAPITimeoutError,
        message="Request timed out.",
        detail="synthetic deadline",
        error_step="later_read",
    )
    assert observation.error.provider_error.http_status is None
    assert observation.error.provider_error.code == 4
    assert type(observation.error.provider_error.code) is int
    assert observation.error.provider_error.error_type == "DEADLINE_EXCEEDED"
    assert observation.yielded == ["X"]
    assert observation.callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_gemini_named_status_sse_rule_keeps_code_and_status_distinct(
    transport: str, mode: str
) -> None:
    adapter = _facade(
        _ROUTES[6], transport,
        error_rules=(ErrorRule(LLMAPIAuthorizationError, error_types=("PERMISSION_DENIED",)),),
    )
    event = {"error": {
        "code": "RESOURCE_EXHAUSTED",
        "status": "PERMISSION_DENIED",
        "message": "synthetic native status",
    }}
    body = "data: " + json.dumps(event) + "\n\n"
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, _ROUTES[6], mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is LLMAPIAuthorizationError
    assert observation.error.provider_error.http_status is None
    assert observation.error.provider_error.code == "RESOURCE_EXHAUSTED"
    assert observation.error.provider_error.error_type == "PERMISSION_DENIED"
    assert observation.error_step == "first_read"
    assert observation.yielded == []


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_gemini_code_alias_is_builtin_only_for_sse(
    transport: str, mode: str
) -> None:
    adapter = _facade(
        _ROUTES[6], transport,
        error_rules=(ErrorRule(LLMAPIAuthorizationError, error_types=("INTERNAL",)),),
    )
    body = 'data: {"error":{"code":"INTERNAL","message":"synthetic alias"}}\n\n'
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, _ROUTES[6], mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is LLMAPIServerError
    assert observation.error.provider_error.http_status is None
    assert observation.error.provider_error.code == "INTERNAL"
    assert observation.error.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
@pytest.mark.parametrize(
    "raw_status, expected",
    (("", LLMAPIServerError), ({"malformed": True}, LLMAPIClientError)),
    ids=("empty-status-uses-code-alias", "truthy-invalid-status-suppresses-alias"),
)
def test_gemini_sse_code_alias_preserves_raw_status_boundary(
    transport: str, mode: str, raw_status: object, expected: type[LLMAPIError]
) -> None:
    adapter = _facade(_ROUTES[6], transport)
    body = "data: " + json.dumps({"error": {
        "code": "INTERNAL", "status": raw_status, "message": "synthetic alias boundary",
    }}) + "\n\n"
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, _ROUTES[6], mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is expected
    assert observation.error.provider_error.http_status is None
    assert observation.error.provider_error.code == "INTERNAL"
    assert observation.error.provider_error.error_type is None


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_gemini_stream_open_status_rule_receives_http_status(
    transport: str, mode: str
) -> None:
    adapter = _facade(
        _ROUTES[6], transport,
        error_rules=(ErrorRule(LLMAPIServerError, http_statuses=(429,)),),
    )
    with _mock_post(
        transport, status=429, body='{"error":{"message":"synthetic opening throttle"}}'
    ) as probe:
        observation = _observe_call(adapter, _ROUTES[6], mode, probe, buffer_chars=1)
        assert probe.count() == 1
    assert type(observation.error) is LLMAPIServerError
    assert observation.error.provider_error.http_status == 429
    assert observation.error_step == "first_read"
    assert observation.yielded == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("status", "exception"),
    [(429, LLMAPIRateLimitError), (503, LLMAPIServerError)],
)
def test_deepseek_httpx_sync_unread_stream_rejection_uses_status(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    exception: type[Exception],
) -> None:
    """An unread error body still uses the received DeepSeek HTTP status."""
    route = _ROUTES[9]
    adapter = _facade(route, "httpx")
    opened: list[httpx.Request] = []
    body_reads: list[bool] = []
    closed: list[bool] = []

    class UnreadBody(httpx.SyncByteStream):
        def __iter__(self):
            body_reads.append(True)
            yield b'{"error":{"message":"unread synthetic throttle"}}'

        def close(self) -> None:
            closed.append(True)

    def respond(request: httpx.Request) -> httpx.Response:
        opened.append(request)
        return httpx.Response(status, stream=UnreadBody())

    mock_transport = httpx.MockTransport(respond)
    original_client = httpx.Client

    def client_with_mock_transport(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = mock_transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_with_mock_transport)
    completed: list[Any] = []
    chunks: list[Any] = []
    deltas: list[str] = []
    stream = adapter.stream_chat(
        messages=_MESSAGES,
        max_tokens=64,
        on_chunk=chunks.append,
        on_delta=deltas.append,
        on_done=completed.append,
    )
    assert opened == []
    assert iter(stream) is stream
    assert opened == []
    with pytest.raises(exception) as caught:
        next(stream)
    with pytest.raises(StopIteration):
        next(stream)
    assert len(opened) == 1
    assert opened[0].method == "POST"
    assert opened[0].url.path == "/responses"
    assert completed == []
    assert chunks == []
    assert deltas == []
    assert body_reads == []
    assert closed == [True]
    assert caught.value.provider_error.http_status == status
    assert caught.value.provider_error.code is None
    assert caught.value.provider_error.error_type is None
    assert caught.value.detail


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_stream_open_http_rejection_baseline(route: _Route, transport: str, mode: str) -> None:
    """Pin HTTP rejection before the stream yields or completes."""
    adapter = _facade(route, transport)
    body = json.dumps({"error": {"message": "synthetic stream throttle"}})
    unread_deepseek = route.name == "deepseek" and transport == "httpx" and mode == "stream_chat"
    with _mock_post(transport, status=429, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    if unread_deepseek:
        assert type(observation.error) is LLMAPIRateLimitError
        assert observation.error.provider_error.http_status == 429
        assert observation.error.provider_error.code is None
        assert observation.error.provider_error.error_type is None
        assert observation.error_step == "first_read"
        assert observation.yielded == []
        assert observation.callbacks == []
        return
    detail = "synthetic stream throttle"
    if transport == "httpx" and mode == "stream_chat":
        response = httpx.Response(429, request=httpx.Request("POST", probe.url()))
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = str(exc)
    _assert_stream_error(
        observation, exception=LLMAPIRateLimitError, message="Rate limit exceeded.",
        detail=detail, error_step="first_read",
    )
    assert observation.yielded == []
    assert observation.callbacks == []


@pytest.mark.unit
@pytest.mark.parametrize("route", _ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_stream_transport_timeout_baseline(route: _Route, transport: str, mode: str) -> None:
    adapter = _facade(route, transport)
    side_effect = (
        requests.Timeout("synthetic stream timeout")
        if transport == "requests"
        else httpx.ReadTimeout("synthetic stream timeout")
    )
    with _mock_post(transport, side_effect=side_effect) as probe:
        observation = _observe_call(adapter, route, mode, probe)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    _assert_stream_error(
        observation,
        exception=LLMAPITimeoutError,
        message="Request timed out.",
        detail="synthetic stream timeout",
        error_step="first_read",
    )
    assert observation.yielded == []
    assert observation.callbacks == []


_RESPONSES_TERMINALS = tuple(
    route for route in _ROUTES
    if route.name in {"openai_responses", "compatible_responses", "mistral", "xai", "deepseek"}
)

_COMPATIBLE_STREAM_ROUTES = (_ROUTES[2], _ROUTES[3])


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_compatible_terminal_stream_completes_with_ordered_callbacks(
    route: _Route, transport: str, mode: str
) -> None:
    if route.name == "compatible_chat":
        body = "\n".join(text_sse_lines("X", fragments=("X",)))
    else:
        body = "\n".join(responses_text_sse_lines("X", fragments=("X",), model=route.model))
    adapter = _facade(route, transport)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    assert observation.error is None
    assert observation.error_step is None
    assert observation.yielded == ["X"]
    assert observation.callbacks == [
        ("chunk", "X"), ("delta", "X"), ("yield", "X"), ("done", "X")
    ]


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_compatible_ordinary_eof_is_a_malformed_completion(
    route: _Route, transport: str, mode: str
) -> None:
    if route.name == "compatible_chat":
        body = 'data: {"choices":[{"delta":{"content":"X"}}]}\n\n'
        detail = None
        message = "The compatible server returned a malformed Chat Completions response."
    else:
        body = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"X"}\n\n'
        )
        detail = None
        message = "The compatible server returned a malformed Responses response."
    adapter = _facade(route, transport)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    _assert_stream_error(
        observation,
        exception=LLMAPIClientError,
        message=message,
        detail=detail,
        error_step="later_read",
    )
    assert observation.yielded == ["X"]
    assert observation.callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_compatible_malformed_sse_eof_preserves_prior_output(
    route: _Route, transport: str, mode: str
) -> None:
    if route.name == "compatible_chat":
        prefix = 'data: {"choices":[{"delta":{"content":"X"}}]}\n\n'
    else:
        prefix = (
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","delta":"X"}\n\n'
        )
    body = prefix + 'data: {"truncated"\n'
    adapter = _facade(route, transport)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(route.path)
    _assert_stream_error(
        observation,
        exception=LLMAPIClientError,
        message="Client error occurred.",
        detail="Malformed SSE JSON data: Expecting ':' delimiter: line 1 column 13 (char 12)",
        error_step="later_read",
    )
    assert observation.yielded == ["X"]
    assert observation.callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
def test_compatible_invalid_buffer_is_rejected_before_network_read(route: _Route) -> None:
    adapter = _facade(route, "requests")
    with _mock_post("requests") as probe:
        observation = _observe_sync_stream(adapter, route, probe, buffer_chars=-1)
        assert probe.count() == 0
    assert isinstance(observation.error, ValueError)
    assert observation.error_step == "first_read"
    assert observation.error.args == ("buffer_chars must be None or a positive integer",)
    assert str(observation.error) == "buffer_chars must be None or a positive integer"
    assert observation.read_attempts == 1
    assert observation.yielded == []
    assert observation.callbacks == []


def _compatible_delta_wire(route: _Route, text: str = "X") -> bytes:
    if route.name == "compatible_responses":
        frame = {
            "type": "response.output_text.delta",
            "delta": text,
        }
        return f"event: response.output_text.delta\ndata: {json.dumps(frame)}\n\n".encode()
    frame = {"choices": [{"delta": {"content": text}}]}
    return f"data: {json.dumps(frame)}\n\n".encode()


def _compatible_error_wire() -> bytes:
    return b'event: error\ndata: {"error":{"message":"provider event"}}\n\n'


def _sync_probe(requests: list[httpx.Request]) -> _RequestProbe:
    return _RequestProbe(
        count=lambda: len(requests),
        path=lambda: requests[0].url.path if requests else None,
        url=lambda: str(requests[0].url) if requests else None,
    )


def _compatible_request_path(route: _Route) -> str:
    return f"/v1{route.path}"


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
def test_compatible_unread_close_does_not_open_httpx_stream(route: _Route, monkeypatch: pytest.MonkeyPatch) -> None:
    trace: list[str] = []
    requests = _install_sync_mock_transport(
        monkeypatch,
        lambda _request: httpx.Response(
            200, stream=_TrackedSyncByteStream(_compatible_delta_wire(route), trace)
        ),
    )
    adapter = _facade(route, "httpx")
    stream = adapter.stream_chat(messages=_MESSAGES, max_tokens=64, buffer_chars=1)
    assert iter(stream) is stream
    assert requests == []
    stream.close()
    assert requests == []
    assert trace == []


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
def test_compatible_early_close_releases_httpx_source_without_completion(
    route: _Route,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace: list[str] = []
    source = _TrackedSyncByteStream(
        (_compatible_delta_wire(route), b"data: [DONE]\n\n"), trace
    )
    requests = _install_sync_mock_transport(
        monkeypatch, lambda _request: httpx.Response(200, stream=source)
    )
    adapter = _facade(route, "httpx")
    callbacks: list[tuple[str, Any]] = []
    completed: list[Any] = []
    stream = adapter.stream_chat(
        messages=_MESSAGES,
        max_tokens=64,
        buffer_chars=1,
        on_chunk=lambda chunk: callbacks.append(("chunk", chunk.text)),
        on_delta=lambda text: callbacks.append(("delta", text)),
        on_done=completed.append,
    )
    assert next(stream) == "X"
    callbacks.append(("yield", "X"))
    stream.close()
    assert len(requests) == 1 and requests[0].url.path == _compatible_request_path(route)
    assert source.iterations == 1
    assert trace == ["close"]
    assert callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]
    assert completed == []


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
def test_compatible_provider_error_survives_httpx_source_close_failure(
    route: _Route,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    close_failure = RuntimeError("source close failure")
    trace: list[str] = []
    source = _TrackedSyncByteStream(
        (_compatible_error_wire(), b"data: [DONE]\n\n"),
        trace,
        close_error=close_failure,
    )
    requests = _install_sync_mock_transport(
        monkeypatch, lambda _request: httpx.Response(200, stream=source)
    )
    adapter = _facade(route, "httpx")
    observation = _observe_sync_stream(adapter, route, _sync_probe(requests), buffer_chars=1)
    _assert_stream_error(
        observation,
        exception=LLMAPIClientError,
        message="Client error occurred.",
        detail="provider event",
        error_step="first_read",
    )
    assert trace == ["close"]
    assert len(requests) == 1 and requests[0].url.path == _compatible_request_path(route)
    assert observation.yielded == []
    assert observation.callbacks == []


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
def test_compatible_caller_error_survives_httpx_source_close_failure(
    route: _Route,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_error = RuntimeError("caller callback failure", route.organization)
    close_failure = RuntimeError("source close failure")
    trace: list[str] = []
    source = _TrackedSyncByteStream(
        (_compatible_delta_wire(route), b"data: [DONE]\n\n"),
        trace,
        close_error=close_failure,
    )
    requests = _install_sync_mock_transport(
        monkeypatch, lambda _request: httpx.Response(200, stream=source)
    )
    adapter = _facade(route, "httpx")

    def fail(_text: str) -> None:
        raise caller_error

    observation = _observe_sync_stream(
        adapter, route, _sync_probe(requests), buffer_chars=1, on_delta=fail
    )
    assert observation.error is caller_error
    assert observation.error_step == "first_read"
    assert observation.error.args == ("caller callback failure", route.organization)
    assert trace == ["close"]
    assert len(requests) == 1 and requests[0].url.path == _compatible_request_path(route)
    assert observation.yielded == []
    assert observation.callbacks == [("chunk", "X"), ("delta", "X")]


@pytest.mark.unit
@pytest.mark.parametrize("route", _COMPATIBLE_STREAM_ROUTES, ids=lambda route: route.name)
def test_compatible_async_cancel_closes_httpx_source_without_completion(
    route: _Route,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        source = _SuspendingAsyncByteStream(
            _compatible_delta_wire(route), close_error=RuntimeError("source cleanup failure")
        )

        async def respond(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=source)

        requests = _install_async_mock_transport(monkeypatch, respond)
        adapter = _facade(route, "httpx")
        callbacks: list[tuple[str, Any]] = []
        yielded: list[str] = []
        completed: list[Any] = []
        stream = adapter.astream_chat(
            messages=_MESSAGES,
            max_tokens=64,
            buffer_chars=1,
            on_chunk=lambda chunk: callbacks.append(("chunk", chunk.text)),
            on_delta=lambda text: callbacks.append(("delta", text)),
            on_done=completed.append,
        )

        async def consume() -> None:
            async for text in stream:
                yielded.append(text)
                callbacks.append(("yield", text))

        task = asyncio.create_task(consume())
        await asyncio.wait_for(source.suspended.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
        assert len(requests) == 1 and requests[0].url.path == _compatible_request_path(route)
        assert source.trace == ["close"]
        assert yielded == ["X"]
        assert callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]
        assert completed == []

    asyncio.run(scenario())


def _responses_terminal_body(route: _Route, terminal: str) -> str:
    prefix = [
        "event: response.output_text.delta",
        'data: {"type":"response.output_text.delta","delta":"X"}',
        "",
    ]
    if terminal == "failed":
        event = {
            "type": "response.failed",
            "response": {"error": {"code": "server_error", "message": "synthetic terminal failure"}},
        }
    elif terminal == "incomplete":
        event = {
            "type": "response.incomplete",
            "response": {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
        }
    else:
        event = {"type": "response.cancelled", "response": {"status": "cancelled"}}
    prefix += [f"event: {event['type']}", f"data: {json.dumps(event)}", ""]
    return "\n".join(prefix)


@pytest.mark.unit
@pytest.mark.parametrize("route", _RESPONSES_TERMINALS, ids=lambda route: route.name)
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
def test_responses_failed_terminal_baseline(route: _Route, transport: str, mode: str) -> None:
    adapter = _facade(route, transport)
    body = _responses_terminal_body(route, "failed")
    expected = (
        LLMAPIServerError
        if route.name in {"openai_responses", "compatible_responses", "xai"}
        else LLMAPIClientError
    )
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    detail = "DeepSeek Responses stream failed: synthetic terminal failure" if route.name == "deepseek" else "synthetic terminal failure"
    message = (
        "Server error occurred."
        if expected is LLMAPIServerError
        else "Client error occurred."
    )
    _assert_stream_error(
        observation, exception=expected, message=message, detail=detail,
        error_step="later_read",
    )
    assert observation.yielded == ["X"]
    assert observation.callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]


@pytest.mark.unit
@pytest.mark.parametrize("transport, mode", _STREAM_MODES)
@pytest.mark.parametrize(
    "terminal, detail",
    (
        ("incomplete", "DeepSeek Responses stream ended incomplete; partial output is not a completed response: max_output_tokens"),
        ("cancelled", "DeepSeek Responses stream was cancelled; partial output is not a completed response"),
    ),
)
def test_deepseek_incomplete_and_cancelled_terminals_baseline(
    transport: str, mode: str, terminal: str, detail: str
) -> None:
    route = _ROUTES[9]
    adapter = _facade(route, transport)
    body = _responses_terminal_body(route, terminal)
    with _mock_post(transport, body=body) as probe:
        observation = _observe_call(adapter, route, mode, probe, buffer_chars=1)
        assert probe.count() == 1
        assert probe.path().endswith(_expected_stream_path(route))
    _assert_stream_error(
        observation,
        exception=LLMAPIClientError,
        message="Client error occurred.",
        detail=detail,
        error_step="later_read",
    )
    assert observation.yielded == ["X"]
    assert observation.callbacks == [("chunk", "X"), ("delta", "X"), ("yield", "X")]
