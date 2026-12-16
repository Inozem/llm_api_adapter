from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.async_streaming import async_request, async_stream_request
from llm_api_adapter.llms.anthropic_compatible.async_client import (
    AnthropicCompatibleAsyncClient,
)
from llm_api_adapter.llms.transports import SSEEvent

from .sync_client import (
    QwenMessagesSyncClient,
    _create_transport_request,
    _qwen_headers,
    messages_url,
)


class QwenMessagesAsyncClient(AnthropicCompatibleAsyncClient):
    """Submit asynchronous Qwen Messages requests through shared execution.

    Direct ``stream()`` calls validate the workspace and bind headers and a
    deep payload snapshot immediately. The HTTP source opens on first read.
    The async transport helpers are looked up in this module so they can be
    replaced in tests.
    """

    error_rules = LLMClientBase.error_rules

    def __init__(self) -> None:
        pass

    def __repr__(self) -> str:
        return object.__repr__(self)

    async def _generate(self, request: Any) -> dict[str, Any]:
        return await self.chat(
            api_key=request.api_key, workspace_id=request.workspace_id,
            payload=request.payload, timeout_s=request.timeout_s,
        )

    def _generate_stream(self, request: Any) -> AsyncIterator[SSEEvent]:
        return self.stream(
            api_key=request.api_key, workspace_id=request.workspace_id,
            payload=request.payload, timeout_s=request.timeout_s,
        )

    async def chat(
        self,
        *,
        api_key: str,
        workspace_id: object,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> dict[str, Any]:
        response_data = await self._execute_prepared_request(
            _create_transport_request(
                api_key=api_key,
                workspace_id=workspace_id,
                payload=payload,
                timeout_s=timeout_s,
                resolve_url=messages_url,
                make_headers=self._headers,
            )
        )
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
    ) -> AsyncIterator[SSEEvent]:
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

    _headers = staticmethod(_qwen_headers)
    _format_diagnostic = staticmethod(QwenMessagesSyncClient._format_diagnostic)
    _with_error_rules = staticmethod(QwenMessagesSyncClient._with_error_rules)

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(
        self, *args: Any, **kwargs: Any
    ) -> AsyncIterator[SSEEvent]:
        return async_stream_request(*args, **kwargs)

    def _raise_execution_error(self, error: BaseException) -> None:
        raise error

    _handle_http_error = QwenMessagesSyncClient._handle_http_error
    _handle_stream_error = QwenMessagesSyncClient._handle_stream_error


__all__ = ["QwenMessagesAsyncClient"]
