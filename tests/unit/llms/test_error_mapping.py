"""Focused tests for shared provider error selection."""

from dataclasses import FrozenInstanceError
from dataclasses import dataclass
import copy
import pickle
from typing import get_type_hints

import pytest

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.config_errors import LLMConfigError
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    ProviderError,
)
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_mapping import DEFAULT_HTTP_STATUS_RULES, ErrorRules, select_error
from llm_api_adapter.llms.openai_compatible.sync_client import OpenAICompatibleSyncClient
from llm_api_adapter.llms.openai_compatible.async_client import OpenAICompatibleAsyncClient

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
    diagnostics = ProviderError(code="original phrase", error_type="original phrase")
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


def test_error_rules_indexes_exact_inputs_and_keeps_first_full_match():
    rules = ErrorRules((
        LLMAPIRateLimitError.rule(http_statuses=(409,), codes=("quota",)),
        LLMAPIServerError.rule(codes=("quota",), error_types=("busy",)),
    ), DEFAULT_HTTP_STATUS_RULES)
    assert type(rules.select(http_status=409, code="quota")) is LLMAPIRateLimitError
    assert type(rules.select(code="quota", error_type="busy")) is LLMAPIServerError
    assert type(rules.select(http_status=429)) is LLMAPIRateLimitError
    assert type(rules.select(code=409)) is LLMAPIClientError


@pytest.mark.parametrize("second", [
    LLMAPIServerError.rule(http_statuses=(409,), codes=("quota",)),
    LLMAPIServerError.rule(http_statuses=(400, 409), codes=("quota",)),
    LLMAPIServerError.rule(http_statuses=(409,), codes=("quota", "other")),
])
def test_caller_rule_conflicts_report_both_rules_and_intersection(second):
    from llm_api_adapter.errors.config_errors import LLMConfigError
    first = LLMAPIRateLimitError.rule(http_statuses=(400, 409), codes=("quota",))
    with pytest.raises(LLMConfigError, match="LLMAPIRateLimitError.*LLMAPIServerError.*http_statuses.*409"):
        ErrorRules((first, second))


def test_caller_conflicts_report_actual_nonadjacent_positions_and_allow_same_class():
    from llm_api_adapter.errors.config_errors import LLMConfigError
    first = LLMAPIRateLimitError.rule(codes=("first",))
    middle = LLMAPIServerError.rule(codes=("middle",))
    last = LLMAPIRateLimitError.rule(codes=("first",))
    with pytest.raises(LLMConfigError, match="rules 1 .* and 3 .*"):
        ErrorRules((first, middle, last))


@pytest.mark.parametrize("invalid", [set(), {}, (item for item in ())])
def test_caller_error_rules_require_an_ordered_sequence(invalid):
    from llm_api_adapter.errors.config_errors import LLMConfigError
    with pytest.raises(LLMConfigError, match="sequence"):
        ErrorRules(invalid)


def test_caller_rules_reject_builtin_only_conditions_and_unhashable_inputs_miss_safely():
    from llm_api_adapter.errors.config_errors import LLMConfigError
    with pytest.raises(LLMConfigError, match="only exact"):
        ErrorRules((ErrorRule(LLMAPIRateLimitError, http_status_ranges=((400, 499),)),))
    policy = ErrorRules((LLMAPIRateLimitError.rule(codes=("quota",), error_types=("busy",)),))
    assert type(policy.select(code=["quota"], error_type=[])) is LLMAPIClientError


def test_disjoint_caller_rules_with_same_conditions_are_allowed():
    rules = ErrorRules((
        LLMAPIRateLimitError.rule(http_statuses=(409,), codes=("quota",)),
        LLMAPIServerError.rule(http_statuses=(400,), codes=("quota",)),
    ))
    assert type(rules.select(http_status=409, code="quota")) is LLMAPIRateLimitError
    assert type(rules.select(http_status=400, code="quota")) is LLMAPIServerError


def test_client_factories_bind_isolated_policy_without_changing_dataclass_signatures():
    first = ErrorRules((LLMAPIRateLimitError.rule(codes=("one",)),))
    second = ErrorRules((LLMAPIServerError.rule(codes=("two",)),))
    sync_one = OpenAICompatibleSyncClient._create_sync_client(
        "key", "https://one.invalid", error_rules=first
    )
    sync_two = OpenAICompatibleSyncClient._create_sync_client(
        "key", "https://two.invalid", error_rules=second
    )
    async_one = OpenAICompatibleAsyncClient._create_async_client(
        "key", "https://one.invalid", error_rules=first
    )

    assert sync_one.error_rules is first
    assert sync_two.error_rules is second
    assert async_one.error_rules is first
    assert type(sync_one.error_rules.select(code="one")) is LLMAPIRateLimitError
    assert type(sync_two.error_rules.select(code="two")) is LLMAPIServerError
    assert type(sync_one.error_rules.select(code="two")) is LLMAPIClientError
    updated = ErrorRules((LLMAPIServerError.rule(codes=("three",)),))
    sync_one.error_rules = updated
    assert sync_one.error_rules is updated
    assert type(sync_one.error_rules.select(code="one")) is LLMAPIClientError
    assert type(sync_one.error_rules.select(code="three")) is LLMAPIServerError
    with pytest.raises(TypeError, match="unexpected keyword"):
        OpenAICompatibleSyncClient._create_sync_client(
            "key", "https://one.invalid", unknown_option=True
        )


def test_base_client_class_defaults_are_used_without_connection_override():
    default_rule = LLMAPITimeoutError.rule(error_types=("timeout",))

    @dataclass
    class DefaultClient(LLMClientBase):
        name: str
        error_rules = ErrorRules((default_rule,))

    client = DefaultClient("default")
    assert type(client.error_rules.select(error_type="timeout")) is LLMAPITimeoutError


def test_policy_class_attributes_do_not_add_dataclass_constructor_fields():
    from llm_api_adapter.adapters.base_adapter import LLMAdapterBase
    assert "error_rules" not in LLMAdapterBase.__dataclass_fields__
    assert "error_rules" not in OpenAICompatibleSyncClient.__dataclass_fields__
    from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
    assert OpenAICompatibleSyncClient.error_rules is LLMClientBase.error_rules
    assert OpenAICompatibleSyncClient.error_rules.rules == ()
    assert OpenAICompatibleAdapter.error_rules is not OpenAICompatibleSyncClient.error_rules


def test_direct_openai_compatible_http_and_sse_errors_use_base_fallback():
    from unittest.mock import Mock
    from llm_api_adapter.llms.transports import SSEEvent

    client = OpenAICompatibleSyncClient("synthetic-key", "https://example.invalid/v1")
    response = Mock(status_code=401)
    response.json.return_value = {
        "error": {"type": "InvalidAuthenticationError", "message": "rejected"}
    }

    with pytest.raises(LLMAPIClientError) as http_error:
        client._handle_http_error(Mock(response=response))
    assert http_error.value.detail == "rejected"

    with pytest.raises(LLMAPIClientError) as sse_error:
        client._handle_stream_error(
            SSEEvent(
                event="error",
                data={"error": {"type": "RateLimitError", "message": "busy"}},
            )
        )
    assert sse_error.value.detail == "busy"


def test_openai_compatible_adapter_factory_injects_adapter_policy_explicitly():
    from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
    from llm_api_adapter.adapters.openai_compatible.errors import OPENAI_COMPATIBLE_ERROR_RULES

    adapter = OpenAICompatibleAdapter(
        api_key="synthetic-key",
        model="example-model",
        company="openai_compatible",
        base_url="https://example.invalid/v1",
    )
    assert adapter.error_rules is OPENAI_COMPATIBLE_ERROR_RULES
    sync_client = adapter._create_sync_client()
    async_client = adapter._create_async_client()
    assert sync_client.error_rules is adapter.error_rules
    assert async_client.error_rules is adapter.error_rules
    assert type(sync_client.error_rules.select(http_status=401)) is LLMAPIAuthorizationError


def test_legacy_selectors_stop_at_the_first_match_for_lazy_iterables():
    matching = ErrorRule(LLMAPIRateLimitError, http_statuses=(401,))

    def rules():
        yield matching
        raise RuntimeError("selector consumed past the first match")

    assert type(select_error(rules(), http_status=401)) is LLMAPIRateLimitError
    assert type(LLMClientBase()._select_provider_error(
        rules(), http_status=401
    )) is LLMAPIRateLimitError


def test_public_error_rule_return_annotation_resolves_at_runtime():
    assert get_type_hints(LLMAPIRateLimitError.rule)["return"] is ErrorRule
    from llm_api_adapter.errors.llm_api_error import LLMAPIError
    assert get_type_hints(ErrorRule)["exception"] == type[LLMAPIError]


def test_error_rules_copy_and_pickle_rebuild_compiled_indexes():
    policy = ErrorRules((LLMAPIRateLimitError.rule(codes=("quota",)),))

    for restored in (copy.deepcopy(policy), pickle.loads(pickle.dumps(policy))):
        assert restored is not policy
        assert type(restored.select(code="quota")) is LLMAPIRateLimitError


def test_extended_error_rules_copy_pickle_keep_group_priority_and_alias_boundary():
    parent = ErrorRules(
        (LLMAPITimeoutError.rule(error_types=("timeout",)),),
        (LLMAPIServerError.rule(error_types=("timeout",)),),
        fallback=LLMAPIAuthorizationError,
    )
    child = parent.extend(LLMAPIRateLimitError.rule(codes=("timeout",)))
    layered = child.extend(LLMAPIClientError.rule(error_types=("timeout",)))
    for restored in (copy.copy(layered), copy.deepcopy(layered), pickle.loads(pickle.dumps(layered))):
        assert type(restored.select(code="timeout", error_type="other", built_in_error_type="timeout")) is LLMAPIRateLimitError
        assert type(restored.select(error_type="timeout", built_in_error_type="other")) is LLMAPIClientError
        assert type(restored.select(error_type="other", built_in_error_type="timeout")) is LLMAPIServerError
        assert type(restored.select(code="unknown")) is LLMAPIAuthorizationError


def test_error_rules_extensions_preserve_fallback_and_parent_policy_without_conflict():
    parent = ErrorRules(
        (LLMAPIRateLimitError.rule(http_statuses=(400,), codes=("quota",)),),
        fallback=LLMAPIServerError,
    )
    child = parent.extend(
        LLMAPITimeoutError.rule(http_statuses=(409,), codes=("quota",))
    )
    assert type(child.select(http_status=409, code="quota")) is LLMAPITimeoutError
    assert type(child.select(http_status=400, code="quota")) is LLMAPIRateLimitError
    assert type(child.select(code="unknown")) is LLMAPIServerError
    assert type(parent.select(http_status=409, code="quota")) is LLMAPIServerError
    fallback_only = child.extend(fallback=LLMAPIClientError)
    assert fallback_only.rules == child.rules
    assert type(fallback_only.select(code="unknown")) is LLMAPIClientError


def test_provider_built_in_extension_preserves_caller_priority_and_inherited_rules():
    parent = ErrorRules(
        (LLMAPIRateLimitError.rule(codes=("shared",)),),
        (LLMAPIAuthorizationError.rule(error_types=("inherited-auth",)),),
        fallback=LLMAPITimeoutError,
    )
    provider_group = (
        ErrorRule(LLMAPIServerError, codes=("shared",)),
        ErrorRule(LLMAPIServerError, error_types=("provider-auth",)),
        ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
        ErrorRule(LLMAPIServerError, message_substrings=("provider outage",)),
        ErrorRule(LLMAPIServerError, error_types=("provider-alias",)),
    )
    extended = parent.extend(*provider_group, built_in=True)

    assert extended is not parent
    assert extended.caller_rules == parent.caller_rules
    assert extended.rules == (
        *parent.caller_rules,
        *provider_group,
        *parent.rules[len(parent.caller_rules):],
    )
    assert type(extended.select(code="shared")) is LLMAPIRateLimitError
    assert type(extended.select(error_type="provider-auth")) is LLMAPIServerError
    assert type(extended.select(http_status=503)) is LLMAPIServerError
    assert type(extended.select(matching_message="provider outage")) is LLMAPIServerError
    assert type(extended.select(error_type=None, built_in_error_type="provider-alias")) is LLMAPIServerError
    assert type(extended.select(error_type="inherited-auth")) is LLMAPIAuthorizationError
    assert type(extended.select(code="unknown")) is LLMAPITimeoutError


def test_provider_built_in_extension_preserves_fallback_override_and_pickle():
    parent = ErrorRules(fallback=LLMAPIAuthorizationError)
    extended = parent.extend(
        ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),)),
        fallback=LLMAPIClientError,
        built_in=True,
    )

    for restored in (copy.copy(extended), copy.deepcopy(extended), pickle.loads(pickle.dumps(extended))):
        assert type(restored.select(http_status=503)) is LLMAPIServerError
        assert type(restored.select(code="unknown")) is LLMAPIClientError


def test_caller_extensions_keep_strict_validation_with_builtin_extension_option():
    parent = ErrorRules()
    with pytest.raises(LLMConfigError):
        parent.extend(
            ErrorRule(LLMAPIServerError, http_status_ranges=((500, 599),))
        )


def test_error_rules_reject_assignment_and_deletion():
    policy = ErrorRules()
    with pytest.raises(FrozenInstanceError):
        policy.fallback = LLMAPIServerError
    with pytest.raises(FrozenInstanceError):
        del policy.fallback


def test_error_rules_redact_is_request_local_and_diagnostics_drop_redacted_identifiers():
    from llm_api_adapter.llms.error_diagnostics import safe_provider_error

    assert ErrorRules.redact("first-key", api_key="first-key") == "[redacted]"
    assert ErrorRules.redact("second-key", api_key="second-key") == "[redacted]"
    assert ErrorRules.redact("first-key", api_key="second-key") == "first-key"
    diag = safe_provider_error(
        http_status=400,
        code="first-key",
        error_type="safe-type",
        api_key="first-key",
    )
    assert diag.http_status == 400
    assert diag.code is None
    assert diag.error_type == "safe-type"


def test_shared_provider_fields_allow_native_named_field_override():
    from llm_api_adapter.llms.error_diagnostics import error_fields

    payload = {"code": 0, "type": "generic", "status": "native", "message": "failure"}
    assert error_fields(payload) == (0, "generic", "failure")
    assert error_fields(payload, type_field="status") == (0, "native", "failure")
    assert error_fields(None, type_field="status") == (None, None, None)


def test_openai_classification_uses_original_identifier_even_when_diagnostics_redact_it():
    client = OpenAICompatibleSyncClient("synthetic-key", "https://example.invalid/v1")
    client.error_rules = ErrorRules((LLMAPIRateLimitError.rule(codes=("synthetic-key",)),))
    with pytest.raises(LLMAPIRateLimitError) as caught:
        client._raise_mapped_error(
            400, "synthetic failure", code="synthetic-key", received_type="vendor_type"
        )
    assert caught.value.provider_error.code is None
    assert caught.value.provider_error.error_type == "vendor_type"


def test_safe_diagnostics_fail_closed_when_redaction_or_formatter_is_invalid():
    from llm_api_adapter.llms.error_diagnostics import safe_provider_error

    redactor_failure = safe_provider_error(
        code="safe-code", error_type="safe-type", api_key="\ud800"
    )
    assert redactor_failure.code is None
    assert redactor_failure.error_type is None

    class EqualNonString:
        def __eq__(self, other):
            return True

    formatter_failure = safe_provider_error(
        code="safe-code", error_type="safe-type", api_key="key",
        formatter=lambda value: EqualNonString(),
    )
    assert formatter_failure.code is None
    assert formatter_failure.error_type is None


def test_error_rules_extension_rejects_conflicts_inside_group_only():
    parent = ErrorRules((LLMAPIRateLimitError.rule(codes=("quota",)),))
    # Intersections with parent groups are permitted and the new group wins.
    assert type(parent.extend(LLMAPIServerError.rule(codes=("quota",))).select(code="quota")) is LLMAPIServerError
    from llm_api_adapter.errors.config_errors import LLMConfigError
    with pytest.raises(LLMConfigError, match="Conflicting caller error rules"):
        parent.extend(
            LLMAPIServerError.rule(codes=("quota",)),
            LLMAPITimeoutError.rule(codes=("quota",)),
        )


def test_caller_type_uses_raw_type_while_builtin_type_can_use_effective_alias():
    caller = LLMAPIRateLimitError.rule(error_types=("timeout",))
    built_in = LLMAPITimeoutError.rule(error_types=("timeout",))
    rules = ErrorRules((caller,), (built_in,))

    selected = rules.select(code="timeout", built_in_error_type="timeout")
    assert type(selected) is LLMAPITimeoutError
