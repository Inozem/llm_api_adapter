"""DeepSeek-owned provider error selection rules and diagnostics."""

from __future__ import annotations

import base64
from copy import copy
from typing import Any, Mapping
from dataclasses import dataclass
from urllib.parse import quote, unquote

from llm_api_adapter.errors.error_rule import ErrorRule
from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
    ProviderError,
    LLMAPIError,
)
from llm_api_adapter.llms.transports import SSEEvent
from llm_api_adapter.llms.error_diagnostics import safe_provider_error
from llm_api_adapter.llms.error_mapping import (
    ErrorRules,
    HTTP_429_RATE_LIMIT_RULE,
    HTTP_5XX_SERVER_ERROR_RULE,
)


_UNSET = object()


@dataclass(frozen=True, repr=False)
class DeepSeekPDFContext:
    """PDF material and receipts bound to one provider request."""

    api_keys: tuple[str, ...] = ()
    upload_ids: tuple[str, ...] = ()
    pdf_contents: tuple[bytes, ...] = ()

    def with_request_key(self, api_key: str) -> "DeepSeekPDFContext":
        return DeepSeekPDFContext(
            api_keys=(api_key, *tuple(key for key in self.api_keys if key != api_key)),
            upload_ids=self.upload_ids,
            pdf_contents=self.pdf_contents,
        )


def prepare_pdf_request(client: Any, context: DeepSeekPDFContext):
    """Snapshot one native request's headers and bind all sensitive key values."""
    headers = dict(client._headers())
    request_key = client._api_key_from_headers(headers)
    request_client = copy(client)
    request_client._headers = lambda: dict(headers)
    context = context.with_request_key(client.api_key).with_request_key(request_key)
    return request_client, context, request_key


def redact_pdf_error(error: LLMAPIError, context: DeepSeekPDFContext) -> LLMAPIError:
    sensitive = (*context.api_keys, *context.upload_ids)
    provider_error = sanitize_provider_error(
        error.provider_error,
        api_key=context.api_keys[0] if context.api_keys else "",
        additional_sensitive_values=sensitive[1:],
        pdf_contents=context.pdf_contents,
    )
    return copy_deepseek_error(
        error,
        detail="DeepSeek Responses request failed",
        provider_error=provider_error,
        api_key=context.api_keys[0] if context.api_keys else "",
        additional_sensitive_values=sensitive[1:],
        pdf_contents=context.pdf_contents,
    )


def sanitize_pdf_event(event: SSEEvent, context: DeepSeekPDFContext) -> SSEEvent:
    """Strip private PDF material from provider failure events."""
    if not isinstance(event.data, Mapping):
        return event
    event_type = event.event or event.data.get("type")
    failure_event = event_type in {
        "error", "response.failed", "response.incomplete", "response.cancelled"
    }
    response = event.data.get("response")
    if not failure_event and not isinstance(response, Mapping):
        return event

    def scrub(error: Any) -> Any:
        if not isinstance(error, Mapping):
            return "DeepSeek Responses request failed"
        cleaned = {}
        for key, value in error.items():
            name = str(key).lower()
            if name in {"message", "detail", "error"}:
                cleaned[key] = "DeepSeek Responses request failed"
            elif name in {"code", "type"}:
                safe = sanitize_provider_error(
                    ProviderError(code=value if name == "code" else None,
                                  error_type=value if name == "type" else None),
                    api_key=context.api_keys[0] if context.api_keys else "",
                    additional_sensitive_values=(*context.api_keys[1:], *context.upload_ids),
                    pdf_contents=context.pdf_contents,
                )
                cleaned[key] = safe.code if name == "code" else safe.error_type
            else:
                cleaned[key] = value
        return cleaned

    payload = dict(event.data)
    response = payload.get("response")
    if isinstance(response, Mapping):
        response = dict(response)
        if isinstance(response.get("metadata"), Mapping):
            response["metadata"] = scrub_pdf_metadata(response["metadata"], context.upload_ids)
        if failure_event and "error" in response:
            response["error"] = scrub(response["error"])
        payload["response"] = response
    if failure_event and "error" in payload:
        payload["error"] = scrub(payload["error"])
    if failure_event and isinstance(payload.get("message"), str):
        payload["message"] = "DeepSeek Responses request failed"
    return SSEEvent(event=event.event, data=payload, done=event.done)


def scrub_pdf_metadata(metadata: Mapping[str, Any], upload_ids: tuple[str, ...]) -> dict[str, Any]:
    private_fields = {"file_id", "file_data", "pdf_data", "pdf_bytes", "pdf_base64"}

    def scrub(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {key: scrub(item) for key, item in value.items() if str(key).lower() not in private_fields}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            for upload_id in upload_ids:
                value = value.replace(upload_id, "[redacted]")
        return value

    return scrub(metadata)


def provider_value_contains_secret(value: object, secrets: tuple[str, ...]) -> bool:
    """Check literal and URL-encoded provider values against request keys."""
    text = str(value)
    decoded = unquote(text)
    return any(
        secret
        and (
            secret in text
            or secret in decoded
            or quote(secret, safe="") in text
        )
        for secret in secrets
    )


def provider_value_contains_pdf_echo(
    value: str,
    pdf_contents: tuple[bytes, ...],
) -> bool:
    """Check bounded literal and base64 edge samples for PDF echoes."""
    if not value or not pdf_contents:
        return False
    for content in pdf_contents:
        for sample in (content[:48], content[-48:]):
            if len(sample) < 8:
                continue
            try:
                literal = sample.decode("utf-8")
            except UnicodeDecodeError:
                literal = ""
            if literal and literal in value:
                return True
            if base64.b64encode(sample).decode("ascii") in value:
                return True
    return False


def sanitize_provider_error(
    provider_error: ProviderError | None,
    *,
    api_key: str | tuple[str, ...],
    additional_sensitive_values: tuple[str, ...] = (),
    pdf_contents: tuple[bytes, ...] = (),
) -> ProviderError | None:
    """Preserve only safe status, code and type through native error copies."""
    if provider_error is None:
        return None

    def formatter(value: object) -> str:
        if provider_value_contains_secret(value, additional_sensitive_values):
            return "[redacted]"
        if isinstance(value, str) and provider_value_contains_pdf_echo(value, pdf_contents):
            return "[redacted]"
        return str(value)

    return safe_provider_error(
        http_status=provider_error.http_status,
        code=provider_error.code,
        error_type=provider_error.error_type,
        api_key=api_key,
        formatter=formatter,
    )


_DEEPSEEK_ERROR_RULES = (
    ErrorRule(LLMAPIAuthorizationError, http_statuses=(401, 403)),
    ErrorRule(
        LLMAPIAuthorizationError,
        error_types=(
            "authentication_error",
            "authorization_error",
            "invalid_api_key",
            "invalid_authentication_error",
            "permission_denied",
        ),
    ),
    ErrorRule(
        LLMAPIAuthorizationError,
        message_substrings=(
            "api key",
            "api_key",
            "authentication",
            "authorization",
            "unauthorized",
            "invalid credentials",
        ),
    ),
    HTTP_429_RATE_LIMIT_RULE,
    ErrorRule(
        LLMAPIRateLimitError,
        error_types=("rate_limit_error", "rate_limit_exceeded", "rate_limit_reached"),
    ),
    ErrorRule(
        LLMAPIUsageLimitError,
        http_statuses=(402,),
    ),
    ErrorRule(
        LLMAPIUsageLimitError,
        error_types=(
            "insufficient_balance",
            "insufficient_quota",
            "quota_exceeded",
            "usage_limit_exceeded",
        ),
    ),
    ErrorRule(LLMAPIUsageLimitError, message_substrings=("insufficient balance",)),
    ErrorRule(
        LLMAPITokenLimitError,
        error_types=(
            "context_length_exceeded",
            "input_too_long",
            "max_tokens_exceeded",
            "max_output_tokens_exceeded",
        ),
    ),
    ErrorRule(LLMAPITimeoutError, http_statuses=(408, 504)),
    ErrorRule(LLMAPITimeoutError, error_types=("timeout", "timeout_error")),
    ErrorRule(LLMAPIClientError, http_status_ranges=((400, 499),)),
    HTTP_5XX_SERVER_ERROR_RULE,
)


DEEPSEEK_ERROR_POLICY = ErrorRules().extend(*_DEEPSEEK_ERROR_RULES, built_in=True)


def safe_error_message(
    error: LLMAPIError,
    *,
    api_key: str,
    additional_sensitive_values: tuple[str, ...] = (),
    pdf_contents: tuple[bytes, ...] = (),
) -> str:
    """Keep selected rule messages through copies while filtering sensitive data."""
    if not getattr(error, "_deepseek_caller_message", False):
        return getattr(type(error), "message", LLMAPIError.message)
    message = ErrorRules.redact(error.message, api_key=api_key)
    if provider_value_contains_secret(message, additional_sensitive_values):
        return getattr(type(error), "message", LLMAPIError.message)
    if provider_value_contains_pdf_echo(message, pdf_contents):
        return getattr(type(error), "message", LLMAPIError.message)
    return message


def copy_deepseek_error(
    error: LLMAPIError,
    *,
    detail: str,
    provider_error: ProviderError | None,
    api_key: str,
    additional_sensitive_values: tuple[str, ...] = (),
    pdf_contents: tuple[bytes, ...] = (),
) -> LLMAPIError:
    """Copy SDK errors while preserving only a safe caller rule message."""
    kwargs = {"detail": detail, "provider_error": provider_error}
    if getattr(error, "_deepseek_caller_message", False):
        message = safe_error_message(
            error,
            api_key=api_key,
            additional_sensitive_values=additional_sensitive_values,
            pdf_contents=pdf_contents,
        )
        if message != getattr(type(error), "message", LLMAPIError.message):
            kwargs["message"] = message
    copied = type(error)(**kwargs)
    if getattr(error, "_deepseek_caller_message", False):
        copied._deepseek_caller_message = True
    return copied


def terminal_provider_fields(payload: Mapping[str, Any]) -> tuple[Any, Any]:
    """Read the original matching fields from a native terminal payload."""
    response = payload.get("response")
    response_error = response.get("error") if isinstance(response, Mapping) else None
    payload_error = payload.get("error")
    error = response_error if isinstance(response_error, Mapping) else payload_error
    if not isinstance(error, Mapping):
        return None, None
    return error.get("code"), error.get("type")


def select_deepseek_error(
    *,
    status_code: int | None,
    code: Any,
    received_type: Any,
    detail: str,
    api_key: str | tuple[str, ...],
    matching_type: Any = None,
    formatter=None,
    public_detail: str | None = None,
    additional_api_keys: tuple[str, ...] = (),
    pdf_contents: tuple[bytes, ...] = (),
    diagnostic_code: Any = _UNSET,
    diagnostic_type: Any = _UNSET,
    selector,
    match_provider_fields: bool = True,
):
    """Return DeepSeek's selected SDK error with request-scoped safe fields."""
    def safe_formatter(value: object) -> str:
        text = str(value)
        if provider_value_contains_secret(
            text,
            (*api_key, *additional_api_keys) if isinstance(api_key, tuple) else (api_key, *additional_api_keys),
        ):
            return "[redacted]"
        if provider_value_contains_pdf_echo(text, pdf_contents):
            return "[redacted]"
        if formatter is None:
            return text
        return formatter(value)

    provider_error: ProviderError = safe_provider_error(
        http_status=status_code,
        code=code if diagnostic_code is _UNSET else diagnostic_code,
        error_type=received_type if diagnostic_type is _UNSET else diagnostic_type,
        api_key=api_key,
        formatter=safe_formatter,
    )
    effective_type = matching_type if matching_type is not None else received_type or code
    safe_detail = public_detail if public_detail is not None else detail
    selection_code = code if isinstance(code, (str, int)) and not isinstance(code, bool) else None
    caller_type = received_type if isinstance(received_type, str) else None
    effective_type = effective_type.strip().lower() if isinstance(effective_type, str) else None
    selection_built_in_type = effective_type if match_provider_fields else None
    matching_message = detail.strip().lower() if match_provider_fields else None
    selected = selector(
        http_status=status_code,
        code=selection_code,
        error_type=caller_type,
        built_in_error_type=selection_built_in_type,
        matching_message=matching_message,
        detail=safe_detail,
        provider_error=provider_error,
        caller_only=not match_provider_fields,
    )
    policy = getattr(selector, "__self__", None)
    if any(
        rule.message is not None
        and type(selected) is rule.exception
        and selected.message == rule.message
        for rule in getattr(policy, "caller_rules", ())
    ):
        selected._deepseek_caller_message = True
    return selected


__all__ = [
    "DEEPSEEK_ERROR_POLICY",
    "copy_deepseek_error",
    "provider_value_contains_pdf_echo",
    "provider_value_contains_secret",
    "sanitize_provider_error",
    "safe_error_message",
    "terminal_provider_fields",
    "select_deepseek_error",
]
