from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from typing import Any

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.error_mapping import select_error
from llm_api_adapter.llms.openai_compatible.errors import safe_provider_error
from llm_api_adapter.llms.openai_compatible.sync_client import OpenAICompatibleSyncClient
from llm_api_adapter.llms.transports import (
    SSEEvent,
    SyncTransport,
    create_sync_transport,
)

from ..errors import ZAI_ERROR_FALLBACK, ZAI_ERROR_RULES

ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"
ZAI_CHAT_COMPLETIONS_URL = f"{ZAI_BASE_URL}/chat/completions"


def _format_zai_diagnostic(_value: object) -> str:
    """Return a fixed private diagnostic without echoing untrusted content."""
    return "Z.ai transport failure (details omitted)"


@dataclass(repr=False)
class ZaiSyncClient(OpenAICompatibleSyncClient):
    """Synchronous compatible client using Core transport and Z.ai wire policy."""

    endpoint: str = field(default=ZAI_BASE_URL, init=False)
    sync_transport: InitVar[SyncTransport | None] = field(default=None, kw_only=True)

    @staticmethod
    def _create_shared_sync_transport(transport: str) -> SyncTransport:
        """Create the reusable native transport through the client layer."""
        return create_sync_transport(transport)

    def __post_init__(self, sync_transport: SyncTransport | None) -> None:
        """Reuse an injected transport or initialize Core's selected transport."""
        if sync_transport is None:
            super().__post_init__()
        else:
            self._sync_transport = sync_transport
        self._diagnostic_formatter = _format_zai_diagnostic

    def chat_completion(
        self, model: str, timeout: float | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Validate the completed response envelope after Core sends the request."""
        return _validated_response(super().chat_completion(model, timeout, **kwargs))

    def _prepare_chat_payload_for_model(
        self, model: str, kwargs: dict[str, Any], *, streaming: bool = False
    ) -> dict[str, Any]:
        """Keep Z.ai's max_tokens, sampling fields and stream options unchanged."""
        payload = {"model": model, **dict(kwargs)}
        if streaming:
            payload.setdefault("stream_options", {"include_usage": True})
        return payload

    def _handle_http_error(self, http_error: Any) -> None:
        """Map Z.ai HTTP failures into the existing public error hierarchy."""
        response = getattr(http_error, "response", None)
        raw_status = getattr(response, "status_code", None)
        status_code = raw_status if isinstance(raw_status, int) else None
        detail = str(http_error)
        code: Any = None
        received_type: Any = None
        error_type: str | None = None
        try:
            payload = response.json() if response is not None else None
        except Exception:
            payload = None

        if isinstance(payload, Mapping):
            error = payload.get("error", payload)
            if isinstance(error, Mapping):
                code = error.get("code")
                received_type = error.get("type")
                raw_type = received_type or code
                error_type = raw_type if isinstance(raw_type, str) else None
                raw_detail = (
                    error.get("message")
                    or error.get("detail")
                    or error.get("error")
                )
                if raw_detail:
                    detail = str(raw_detail)
            elif payload.get("message"):
                detail = str(payload["message"])

        api_key = self._api_key_from_http_error(http_error)
        self._raise_mapped_error(
            status_code,
            error_type,
            detail,
            code=code,
            received_type=received_type,
            api_key=api_key,
        )

    def _handle_stream_error_for_key(self, event: SSEEvent, api_key: str) -> None:
        """Map a native OpenAI-compatible Z.ai SSE error frame."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        error = payload.get("error", payload)
        if not isinstance(error, Mapping):
            raise LLMAPIClientError(
                detail="Z.ai Chat Completions returned an invalid SSE error event",
            )
        code = error.get("code")
        received_type = error.get("type")
        raw_type = received_type or code
        error_type = raw_type if isinstance(raw_type, str) else None
        raw_detail = error.get("message") or error.get("detail")
        detail = (
            str(raw_detail)
            if raw_detail
            else "Z.ai Chat Completions returned an SSE error"
        )
        self._raise_mapped_error(
            None,
            error_type,
            detail,
            code=code,
            received_type=received_type,
            api_key=api_key,
        )

    def _raise_mapped_error(
        self,
        status_code: int | None,
        error_type: str | None,
        detail: str,
        *,
        code: Any = None,
        received_type: Any = None,
        api_key: str | None = None,
    ) -> None:
        """Attach safe independent diagnostics and apply Z.ai's ordered policy."""
        diagnostics = safe_provider_error(
            http_status=status_code,
            code=code,
            error_type=received_type,
            api_key=self.api_key if api_key is None else api_key,
            formatter=(
                None
                if self._diagnostic_formatter is _format_zai_diagnostic
                else self._diagnostic_formatter
            ),
        )
        effective_type = error_type.strip().lower() if error_type else None
        normalized_detail = detail.strip().lower()
        selected = select_error(
            ZAI_ERROR_RULES,
            http_status=status_code,
            error_type=effective_type,
            matching_message=normalized_detail,
            detail=detail,
            provider_error=diagnostics,
            fallback=ZAI_ERROR_FALLBACK,
        )
        raise selected


def _validated_response(response_data: Any) -> dict[str, Any]:
    if not isinstance(response_data, dict):
        raise LLMAPIClientError(detail="Z.ai Chat Completions returned a non-object response")
    return response_data


__all__ = ["ZAI_BASE_URL", "ZAI_CHAT_COMPLETIONS_URL", "ZaiSyncClient"]
