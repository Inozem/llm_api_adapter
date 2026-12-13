from dataclasses import fields

import pytest

from src.llm_api_adapter.errors.llm_api_error import (
    LLMAPIError,
    ProviderError,
    LLMAPIAuthorizationError,
    LLMAPIRateLimitError,
    LLMAPITokenLimitError,
    LLMAPIClientError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPIUsageLimitError,
    InvalidToolSchemaError,
    InvalidToolArgumentsError,
    ToolChoiceError,
    JSONSchemaError,
)

@pytest.mark.unit
def test_llm_reasoning_level_error_accepts_detail_kwarg():
    from src.llm_api_adapter.errors.config_errors import LLMConfigError, LLMReasoningLevelError
    err = LLMReasoningLevelError(detail="budget_tokens=2000 must be < max_tokens=1000")
    assert "budget_tokens=2000" in str(err)
    assert isinstance(err, LLMConfigError)


@pytest.mark.unit
def test_organization_not_installed_error_has_an_actionable_install_command():
    from src.llm_api_adapter.errors import OrganizationNotInstalledError
    from src.llm_api_adapter.errors.config_errors import LLMConfigError

    error = OrganizationNotInstalledError(
        organization="mistral",
        distribution="llm-api-adapter-mistral",
    )

    assert isinstance(error, LLMConfigError)
    assert error.organization == "mistral"
    assert error.distribution == "llm-api-adapter-mistral"
    assert str(error) == (
        "Organization 'mistral' is not installed. "
        "Install it with: pip install llm-api-adapter-mistral"
    )


@pytest.mark.unit
def test_llmapierror_message_and_detail():
    err = LLMAPIError(message="Error occurred", detail="Detailed info")
    assert str(err) == "Error occurred Detail: Detailed info"

    err_no_detail = LLMAPIError(message="Simple error")
    assert str(err_no_detail) == "Simple error"


@pytest.mark.unit
def test_provider_error_is_frozen_and_normalizes_invalid_optional_values():
    diagnostics = ProviderError(
        http_status=True,
        code=False,
        error_type=123,
    )

    assert tuple(item.name for item in fields(diagnostics)) == (
        "http_status", "code", "error_type"
    )
    assert diagnostics.http_status is None
    assert diagnostics.code is None
    assert diagnostics.error_type is None
    with pytest.raises((AttributeError, TypeError)):
        diagnostics.code = "other"


@pytest.mark.parametrize(
    "error_class",
    [
        LLMAPIError,
        LLMAPIAuthorizationError,
        LLMAPIRateLimitError,
        LLMAPITokenLimitError,
        LLMAPIClientError,
        LLMAPIServerError,
        LLMAPITimeoutError,
        LLMAPIUsageLimitError,
        InvalidToolSchemaError,
        InvalidToolArgumentsError,
        ToolChoiceError,
        JSONSchemaError,
    ],
)
@pytest.mark.unit
def test_provider_error_is_keyword_only_and_does_not_change_exception_contract(error_class):
    baseline = error_class("custom message", "custom detail")
    diagnostics = ProviderError(http_status=429, code=123, error_type="Busy")
    enriched = error_class("custom message", "custom detail", provider_error=diagnostics)

    assert enriched.provider_error is diagnostics
    assert enriched.message == baseline.message
    assert enriched.detail == baseline.detail
    assert enriched.args == baseline.args
    assert str(enriched) == str(baseline)
    assert repr(enriched) == repr(baseline)
    assert enriched == baseline
    with pytest.raises(TypeError):
        error_class("custom message", "custom detail", diagnostics)


@pytest.mark.unit
def test_provider_error_accepts_scalar_diagnostics_and_rejects_unsupported_metadata():
    diagnostics = ProviderError(
        http_status=401, code="invalid_key", error_type="Unauthorized"
    )
    assert diagnostics.http_status == 401
    assert diagnostics.code == "invalid_key"
    assert diagnostics.error_type == "Unauthorized"

    with pytest.raises(TypeError):
        LLMAPIError(provider_error={"http_status": 401})


@pytest.mark.unit
def test_provider_error_is_exported_from_errors_package():
    from src.llm_api_adapter.errors import ProviderError as ExportedProviderError

    assert ExportedProviderError is ProviderError


@pytest.mark.unit
def test_error_rule_builder_is_inherited_validated_and_snapshots_conditions():
    from src.llm_api_adapter.errors.config_errors import LLMConfigError
    from src.llm_api_adapter.errors.error_rule import ErrorRule

    codes = ["quota"]
    rule = LLMAPIRateLimitError.rule(codes=codes, error_types=["busy"], message="Try later")
    codes.append("other")
    assert isinstance(rule, ErrorRule)
    assert rule.exception is LLMAPIRateLimitError
    assert rule.codes == ("quota",)
    assert rule.error_types == ("busy",)
    assert rule.message == "Try later"
    with pytest.raises(LLMConfigError):
        LLMAPIRateLimitError.rule(http_statuses=[True])
    with pytest.raises(LLMConfigError):
        LLMAPIRateLimitError.rule()

@pytest.mark.parametrize(
    "error_class, default_message, openai_errors, google_errors, anthropic_errors",
    [
        (LLMAPIAuthorizationError, "Authentication or authorization failed.",
         ["InvalidAuthenticationError", "AuthenticationError"],
         ["PERMISSION_DENIED"],
         ["AuthenticationError", "PermissionError"]),
        (LLMAPIRateLimitError, "Rate limit exceeded.",
         ["RateLimitError"],
         ["RESOURCE_EXHAUSTED"],
         ["RateLimitError"]),
        (LLMAPITokenLimitError, "Token limit exceeded.",
         ["MaxTokensExceededError", "TokenLimitError"],
         [],
         []),
        (LLMAPIClientError, "Client error occurred.",
         ["InvalidRequestError", "BadRequestError"],
         ["INVALID_ARGUMENT", "FAILED_PRECONDITION", "NOT_FOUND"],
         ["InvalidRequestError", "RequestTooLargeError", "NotFoundError"]),
        (LLMAPIServerError, "Server error occurred.",
         ["InternalServerError", "ServiceUnavailableError"],
         ["INTERNAL", "UNAVAILABLE"],
         ["APIError", "OverloadedError"]),
        (LLMAPITimeoutError, "Request timed out.",
         ["TimeoutError"],
         ["DEADLINE_EXCEEDED"],
         []),
        (LLMAPIUsageLimitError, "Usage limit exceeded.",
         ["UsageLimitError", "QuotaExceededError"],
         [],
         []),
    ],
)
@pytest.mark.unit
def test_error_subclasses_attributes(
    error_class, default_message, openai_errors, google_errors, anthropic_errors
):
    error_instance = error_class()
    assert error_instance.message == default_message
    assert str(error_instance).startswith(default_message)
    assert hasattr(error_class, "openai_api_errors")
    assert error_class.openai_api_errors == openai_errors
    assert hasattr(error_class, "google_api_errors")
    assert error_class.google_api_errors == google_errors
    assert hasattr(error_class, "anthropic_api_errors")
    assert error_class.anthropic_api_errors == anthropic_errors
