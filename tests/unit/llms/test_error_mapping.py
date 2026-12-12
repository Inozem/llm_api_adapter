"""Focused tests for shared provider error selection."""

from dataclasses import FrozenInstanceError

import pytest

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    ProviderError,
)
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_mapping import DEFAULT_HTTP_STATUS_RULES, select_error

pytestmark = pytest.mark.unit


def test_first_matching_rule_wins_and_conditions_within_a_rule_are_conjunctive():
    rules = (
        ErrorRule(
            LLMAPIRateLimitError,
            http_statuses=(400, 409),
            http_status_ranges=((422, 422),),
            codes=("quota", "capacity"),
        ),
        ErrorRule(LLMAPIServerError, http_status_ranges=((400, 499),)),
    )

    for status in (400, 409, 422):
        for code in ("quota", "capacity"):
            assert type(select_error(rules, http_status=status, code=code)) is LLMAPIRateLimitError
    # A partial match misses the specific rule and reaches the overlapping range.
    assert type(select_error(rules, http_status=400, code="other")) is LLMAPIServerError
    # Both rules match 400 + quota; reversing their order would select ServerError.
    assert type(select_error(tuple(reversed(rules)), http_status=400, code="quota")) is LLMAPIServerError


@pytest.mark.parametrize("status, expected", [(499, LLMAPIClientError), (500, LLMAPIServerError), (599, LLMAPIServerError), (600, LLMAPIClientError)])
def test_inclusive_status_range_edges(status, expected):
    result = select_error((ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),), http_status=status)
    assert type(result) is expected


def test_missing_status_for_sse_skips_status_rule_and_matches_code_type_rule():
    client = LLMClientBase()
    result = client._select_provider_error(
        (
            ErrorRule(LLMAPIRateLimitError, http_statuses=(429,)),
            ErrorRule(LLMAPIServerError, codes=("stream_error",), error_types=("server_error",)),
        ),
        http_status=None,
        code="stream_error",
        error_type="server_error",
        matching_message="event payload",
        detail="safe detail",
    )
    assert type(result) is LLMAPIServerError
    assert result.detail == "safe detail"


def test_matching_uses_original_message_not_diagnostics_or_outward_detail():
    rule = ErrorRule(LLMAPIRateLimitError, message_substrings=("original phrase",))
    diagnostics = ProviderError(
        provider="test", code="original phrase", error_type="original phrase"
    )
    only_diagnostics = select_error(
        (rule,), provider_error=diagnostics, detail="safe outward detail"
    )
    only_detail = select_error(
        (rule,), matching_message="different original", detail="original phrase"
    )
    result = select_error(
        (rule,), matching_message="original phrase in provider text",
        detail="redacted outward detail", provider_error=diagnostics,
    )
    assert type(only_diagnostics) is LLMAPIClientError
    assert type(only_detail) is LLMAPIClientError
    assert type(result) is LLMAPIRateLimitError
    assert result.detail == "redacted outward detail"
    assert result.provider_error.code == "original phrase"
    assert result.provider_error.error_type == "original phrase"


def test_numeric_code_matching_preserves_scalar_type():
    rule = ErrorRule(LLMAPIRateLimitError, codes=(429,))
    assert type(select_error((rule,), code=429)) is LLMAPIRateLimitError
    assert type(select_error((rule,), code="429")) is LLMAPIClientError


def test_error_type_and_message_substrings_accept_multiple_alternatives():
    rule = ErrorRule(
        LLMAPITimeoutError,
        error_types=("DEADLINE", "TIMEOUT"),
        message_substrings=("deadline exceeded", "request expired"),
    )
    assert type(select_error((rule,), error_type="TIMEOUT", matching_message="request expired now")) is LLMAPITimeoutError
    assert type(select_error((rule,), error_type="TIMEOUT", matching_message="something else")) is LLMAPIClientError


def test_fallback_can_be_route_specific_and_defaults_to_client_error():
    assert type(select_error(())) is LLMAPIClientError
    assert type(select_error((), fallback=LLMAPIServerError, detail="route fallback")) is LLMAPIServerError


def test_neutral_http_status_policy_keeps_504_timeout_ahead_of_server_range():
    error = select_error(DEFAULT_HTTP_STATUS_RULES, http_status=504)

    assert type(error) is LLMAPITimeoutError
    assert DEFAULT_HTTP_STATUS_RULES[-1].matches(http_status=504)


def test_error_rule_snapshots_conditions_and_is_immutable():
    statuses = [429]
    rule = ErrorRule(LLMAPIRateLimitError, http_statuses=statuses)
    statuses.append(500)
    assert rule.http_statuses == (429,)
    with pytest.raises(FrozenInstanceError):
        rule.http_statuses = (500,)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({}, ValueError),
        ({"http_statuses": (True,)}, TypeError),
        ({"codes": (True,)}, TypeError),
        ({"http_status_ranges": ((503, 500),)}, ValueError),
    ],
)
def test_invalid_rule_conditions_are_rejected(kwargs, error):
    with pytest.raises(error):
        ErrorRule(LLMAPIRateLimitError, **kwargs)
