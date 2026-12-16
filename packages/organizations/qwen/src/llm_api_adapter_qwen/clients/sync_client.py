from __future__ import annotations

from copy import copy, deepcopy
import re
from collections.abc import Callable, Mapping
from typing import Any, Iterator

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIClientError,
    LLMAPIError,
    ProviderError,
)
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.error_diagnostics import error_fields
from llm_api_adapter.llms.anthropic_compatible.errors import (
    safe_messages_provider_error,
)
from llm_api_adapter.llms.transports import (
    JSONResponse,
    SSEEvent,
    SyncTransport,
    TransportRequest,
)
from llm_api_adapter.llms.anthropic_compatible.sync_client import (
    AnthropicCompatibleSyncClient,
    _REQUEST_API_KEY,
    build_messages_transport_request,
)

def _safe_qwen_provider_error(
    *,
    http_status: Any,
    code: Any,
    error_type: Any,
    api_key: str | tuple[str, ...],
    formatter: Callable[[object], str] | None = None,
) -> ProviderError:
    return safe_messages_provider_error(
        ProviderError(http_status=http_status, code=code, error_type=error_type),
        api_key,
        formatter,
    )


def _classify_qwen_error(
    client: Any,
    *,
    http_status: Any,
    code: Any,
    error_type: Any,
    matching_error_type: Any,
    detail: str,
    api_key: str | tuple[str, ...],
) -> LLMAPIError:
    diagnostics = _safe_qwen_provider_error(
        http_status=http_status,
        code=code,
        error_type=error_type,
        api_key=api_key,
        formatter=client._format_diagnostic,
    )
    built_in_type = (
        matching_error_type.lower()
        if isinstance(matching_error_type, str)
        else None
    )
    return client.error_rules.select(
        http_status=http_status if isinstance(http_status, int) else None,
        code=(
            code
            if isinstance(code, (str, int)) and not isinstance(code, bool)
            else None
        ),
        error_type=error_type if isinstance(error_type, str) else None,
        built_in_error_type=built_in_type,
        detail=detail,
        provider_error=diagnostics,
    )


FRANKFURT_MESSAGES_URL = (
    "https://{workspace_id}.eu-central-1.maas.aliyuncs.com/"
    "apps/anthropic/v1/messages"
)
_WORKSPACE_ID_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def _qwen_headers(api_key: str) -> dict[str, str]:
    return {"x-api-key": api_key, "Content-Type": "application/json"}


def validate_workspace_id(workspace_id: object) -> str:
    """Validate one Model Studio workspace identifier before building a URL."""
    if not isinstance(workspace_id, str) or not _WORKSPACE_ID_PATTERN.fullmatch(
        workspace_id
    ):
        raise ValueError(
            "workspace_id must consist of lowercase letters, digits, and "
            "hyphens only",
        )
    return workspace_id


def messages_url(workspace_id: object) -> str:
    """Return the Qwen Frankfurt Messages endpoint for a workspace."""
    return FRANKFURT_MESSAGES_URL.format(
        workspace_id=validate_workspace_id(workspace_id),
    )


def _create_transport_request(
    *,
    api_key: str,
    workspace_id: object,
    payload: dict[str, Any],
    timeout_s: float | None,
    resolve_url: Callable[[object], str],
    make_headers: Callable[[str], dict[str, str]],
    stream: bool = False,
) -> TransportRequest:
    """Bind one Qwen workspace request using the caller's module hooks."""
    request_payload = payload
    if stream:
        request_payload = dict(payload)
        request_payload["stream"] = True
        request_payload = deepcopy(request_payload)
    return build_messages_transport_request(
        resolve_url(workspace_id), make_headers(api_key), request_payload, timeout_s
    )


class QwenMessagesSyncClient(AnthropicCompatibleSyncClient):
    """Submit Qwen Messages requests through the Core synchronous transport.

    Direct ``stream()`` calls validate the workspace and bind headers and a
    deep payload snapshot immediately. The HTTP source opens on first read.
    """

    error_rules = LLMClientBase.error_rules

    def __init__(self, transport: SyncTransport) -> None:
        self.transport = transport

    @staticmethod
    def _with_error_rules(
        client: Any, error_rules: Any
    ) -> Any:
        """Copy one cached client template and bind this request policy."""
        bound = copy(client)
        bound.error_rules = error_rules
        return bound

    def __repr__(self) -> str:
        return object.__repr__(self)

    def _generate(self, request: Any) -> dict[str, Any]:
        return self.chat(
            api_key=request.api_key, workspace_id=request.workspace_id,
            payload=request.payload, timeout_s=request.timeout_s,
        )

    def _generate_stream(self, request: Any) -> Iterator[SSEEvent]:
        return self.stream(
            api_key=request.api_key, workspace_id=request.workspace_id,
            payload=request.payload, timeout_s=request.timeout_s,
        )

    def chat(
        self,
        *,
        api_key: str,
        workspace_id: object,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> dict[str, Any]:
        response: JSONResponse = self._execute_prepared_request(
            _create_transport_request(
                api_key=api_key,
                workspace_id=workspace_id,
                payload=payload,
                timeout_s=timeout_s,
                resolve_url=messages_url,
                make_headers=self._headers,
            )
        )
        response_data = response.json()
        if not isinstance(response_data, dict):
            raise LLMAPIClientError(
                detail="Qwen Messages returned a non-object response",
            )
        return response_data

    def stream(
        self,
        *,
        api_key: str,
        workspace_id: object,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> Iterator[SSEEvent]:
        request = _create_transport_request(
            api_key=api_key,
            workspace_id=workspace_id,
            payload=payload,
            timeout_s=timeout_s,
            resolve_url=messages_url,
            make_headers=self._headers,
            stream=True,
        )
        return self._execute_prepared_stream(request)

    def _headers(self, api_key: str) -> dict[str, str]:
        return _qwen_headers(api_key)

    def _get_sync_transport(self) -> SyncTransport:
        return self.transport

    def _raise_execution_error(self, error: BaseException) -> None:
        raise error

    @staticmethod
    def _format_diagnostic(value: object) -> str:
        return str(value)

    def _handle_http_error(self, http_error: Any) -> None:
        response = getattr(http_error, "response", None)
        status_code = getattr(response, "status_code", None)
        detail = str(http_error)
        code = error_type = error_message = None

        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            error = payload.get("error", payload)
            code, error_type, error_message = error_fields(error)
            if isinstance(error, Mapping):
                error_message = error_message or error.get("detail")
            if isinstance(error_message, str) and error_message:
                detail = error_message

        matching_error_type = error_type or code
        # Qwen historically classifies only string names and compares them
        # case-insensitively. Keep the raw fields for diagnostics separately.
        raise _classify_qwen_error(
            self,
            http_status=status_code,
            code=code,
            error_type=error_type,
            matching_error_type=matching_error_type,
            detail=detail,
            api_key=(_REQUEST_API_KEY.get() or "",),
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        """Map one Qwen Messages ``error`` SSE event to a public error."""
        payload = event.data if isinstance(event.data, Mapping) else {}
        error = payload.get("error", payload)
        if not isinstance(error, Mapping):
            code, error_type, _ = error_fields(payload)
            if error_type == "error":
                error_type = None
            diagnostics = _safe_qwen_provider_error(
                http_status=None,
                code=code,
                error_type=error_type,
                api_key=(_REQUEST_API_KEY.get() or "",),
                formatter=self._format_diagnostic,
            )
            raise LLMAPIClientError(
                detail="Qwen Messages returned an invalid SSE error event",
                provider_error=(
                    diagnostics
                    if diagnostics.code is not None
                    or diagnostics.error_type is not None
                    else None
                ),
            )
        code, error_type, raw_detail = error_fields(error)
        if isinstance(error, Mapping):
            raw_detail = raw_detail or error.get("detail")
        detail = (
            raw_detail
            if isinstance(raw_detail, str) and raw_detail
            else "Qwen Messages returned an SSE error"
        )
        matching_error_type = error_type or code
        # The outer SSE type selects the error handler; it is not diagnostic
        # metadata. Preserve its old matching effect for a flat error payload.
        diagnostic_type = (
            None if error is payload and error_type == "error" else error_type
        )
        raise _classify_qwen_error(
            self,
            http_status=None,
            code=code,
            error_type=diagnostic_type,
            matching_error_type=matching_error_type,
            detail=detail,
            api_key=(_REQUEST_API_KEY.get() or "",),
        )


__all__ = [
    "FRANKFURT_MESSAGES_URL",
    "QwenMessagesSyncClient",
    "messages_url",
    "validate_workspace_id",
]
