from dataclasses import dataclass, field
from typing import Iterator, Mapping

# Existing tests patch requests.post through this module.
import requests

from ...errors.llm_api_error import ProviderError
from ..request_rules import apply_model_request_rules
from ..anthropic_compatible.sync_client import AnthropicCompatibleSyncClient
from ..transports import (
    SSEEvent,
    SyncTransport,
    create_sync_transport,
)
from ..error_diagnostics import error_fields
from ..anthropic_compatible.errors import safe_messages_provider_error
from ..anthropic_compatible.sync_client import _REQUEST_API_KEY
from .errors import ANTHROPIC_ERROR_POLICY, normalize_anthropic_builtin_type

@dataclass
class ClaudeSyncClient(AnthropicCompatibleSyncClient):
    error_rules = ANTHROPIC_ERROR_POLICY

    api_key: str
    endpoint: str = "https://api.anthropic.com/v1"
    api_version: str = "2023-06-01"
    transport: str = "requests"
    _sync_transport: SyncTransport = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        self._sync_transport = create_sync_transport(self.transport)

    def __repr__(self) -> str:
        masked = f"{self.api_key[:8]}...{self.api_key[-4:]}" if len(self.api_key) > 12 else "***"
        return f"ClaudeSyncClient(api_key='{masked}', endpoint='{self.endpoint}', api_version='{self.api_version}')"

    def _generate(self, request):
        return self.chat_completion(**request)

    def chat_completion(self, model: str, timeout_s: float | None = None, **kwargs):
        url, payload = self._request_data(model, kwargs, stream=False)
        response = self._send_request(url, payload, timeout_s)
        return response.json()

    def _generate_stream(self, request):
        return self.stream(**request)

    def stream(
        self, model: str, timeout_s: float | None = None, **kwargs
    ) -> Iterator[SSEEvent]:
        """Stream raw Messages SSE events without interpreting content blocks.

        Request data and headers bind at call time. HTTP opens on first read,
        with transport lookup remaining late-bound.
        """
        url, payload = self._request_data(model, kwargs, stream=True)
        return self._stream_request(url, payload, timeout_s)

    def _headers(self):
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.api_version,
            "Content-Type": "application/json"
        }

    @staticmethod
    def _apply_adaptive_thinking(payload: dict, effort: str | None) -> None:
        """Configure adaptive thinking while preserving legacy top_p omission.

        Older adaptive models omit top_p even without a registry request rule.
        """
        payload.pop("top_p", None)
        if effort == "none":
            payload["thinking"] = {"type": "disabled"}
            output_config = payload.get("output_config")
            if isinstance(output_config, dict) and "effort" in output_config:
                output_config = dict(output_config)
                output_config.pop("effort", None)
                if output_config:
                    payload["output_config"] = output_config
                else:
                    payload.pop("output_config", None)
        elif effort:
            payload["thinking"] = {"type": "adaptive"}
            existing = payload.get("output_config", {})
            payload["output_config"] = {**existing, "effort": effort}

    def _prepare_chat_payload_for_model(self, model: str, kwargs: dict) -> dict:
        kwargs = dict(kwargs)
        budget_tokens = kwargs.pop("budget_tokens", None)
        effort = kwargs.pop("effort", None)
        is_adaptive_thinking = kwargs.pop("is_adaptive_thinking", False)
        capture_reasoning = kwargs.pop("capture_reasoning", False)
        payload, _ = apply_model_request_rules(
            "anthropic",
            model,
            {"model": model, **kwargs},
        )
        if is_adaptive_thinking:
            self._apply_adaptive_thinking(payload, effort)
        else:
            if budget_tokens:
                payload["thinking"] = {"type": "enabled", "budget_tokens": budget_tokens}
        if capture_reasoning:
            thinking = payload.get("thinking")
            if (
                is_adaptive_thinking
                and effort is None
                and not isinstance(thinking, dict)
            ):
                thinking = {"type": "adaptive"}
            if isinstance(thinking, dict) and thinking.get("type") != "disabled":
                payload["thinking"] = {**thinking, "display": "summarized"}
        return payload

    def _send_request(self, url: str, payload: dict, timeout_s: float | None = None):
        return self._execute_prepared_request(
            self._create_transport_request(url, payload, timeout_s)
        )

    def _stream_request(
        self, url: str, payload: dict, timeout_s: float | None = None
    ) -> Iterator[SSEEvent]:
        request = self._create_transport_request(url, payload, timeout_s)
        return self._execute_prepared_stream(request)

    def _raise_execution_error(self, error: BaseException) -> None:
        """Preserve native exception identity in the shared Messages runner."""
        raise error

    def _handle_stream_error(self, event: SSEEvent) -> None:
        payload = event.data if isinstance(event.data, Mapping) else {}
        error = payload.get("error")
        error = error if isinstance(error, Mapping) else payload

        code, error_type, error_message = error_fields(error)
        matching_type = error_type or code
        detail = str(error_message or matching_type or payload)
        diagnostic_type = None if error is payload and error_type == "error" else error_type
        self._raise_mapped_error(
            None,
            str(matching_type) if matching_type else None,
            detail,
            code=code,
            diagnostic_error_type=diagnostic_type,
        )

    def _handle_http_error(self, http_err):
        status_code = http_err.response.status_code
        try:
            body = http_err.response.json()
            value = body.get("error") if isinstance(body, Mapping) else None
            code, error_type, error_message = error_fields(value)
        except Exception:
            error_type = None
            code = None
            error_message = None
        detail = error_message or str(http_err)
        self._raise_mapped_error(
            status_code,
            error_type,
            detail,
            code=code,
            diagnostic_error_type=error_type,
        )

    def _raise_mapped_error(
        self,
        status_code: int | None,
        error_type: str | None,
        detail: object,
        *,
        code: object = None,
        diagnostic_error_type: object = None,
    ) -> None:
        provider_error = safe_messages_provider_error(
            ProviderError(
                http_status=status_code,
                code=code,
                error_type=diagnostic_error_type,
            ),
            (self.api_key, _REQUEST_API_KEY.get() or ""),
            self._format_diagnostic,
        )
        built_in_type = normalize_anthropic_builtin_type(error_type)
        if error_type == "timeout_error" and diagnostic_error_type != "timeout_error":
            built_in_type = ""
        selected = self.error_rules.select(
            http_status=status_code,
            code=(code if isinstance(code, (str, int)) and not isinstance(code, bool) else None),
            error_type=diagnostic_error_type,
            built_in_error_type=built_in_type,
            detail=detail,
            provider_error=provider_error,
        )
        raise selected
