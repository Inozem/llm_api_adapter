"""Asynchronous execution for generic Anthropic Messages connections."""

from __future__ import annotations

import json
from copy import deepcopy
from collections.abc import AsyncIterator
from typing import Any

from ...errors.llm_api_error import LLMAPIClientError, LLMAPIError
from ..async_streaming import async_request, async_stream_request
from ..transports import SSEEvent, TransportRequest, validate_sync_transport
from .sync_client import AnthropicCompatibleSyncClient, _SyncMessagesExecutionMixin, _REQUEST_API_KEY


class _AsyncMessagesExecutionMixin(_SyncMessagesExecutionMixin):
    """Async prepared-request engine, usable without generic client fields."""

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(self, *args: Any, **kwargs: Any) -> AsyncIterator[SSEEvent]:
        return async_stream_request(*args, **kwargs)

    async def _execute_prepared_request(self, request: TransportRequest) -> Any:
        try:
            return await self._await_with_api_key(
                self._request_api_key(request),
                self._get_async_request(
                    request.url,
                    headers=request.headers_dict(),
                    payload=request.payload,
                    timeout=request.timeout,
                    http_error_handler=self._handle_http_error,
                ),
            )
        except (LLMAPIError, json.JSONDecodeError) as exc:
            self._raise_request_execution_error(exc, request)

    def _execute_prepared_stream(self, request: TransportRequest) -> AsyncIterator[SSEEvent]:
        async def iterate() -> AsyncIterator[SSEEvent]:
            events = None
            request_api_key = self._request_api_key(request)
            primary_error: BaseException | None = None
            try:
                events = self._get_async_stream_request(
                    request.url,
                    headers=request.headers_dict(),
                    payload=request.payload,
                    timeout=request.timeout,
                    http_error_handler=self._handle_http_error,
                    stream_error_handler=self._handle_stream_error,
                )
                iterator = events.__aiter__()
                while True:
                    try:
                        event = await self._await_with_api_key(
                            request_api_key, iterator.__anext__()
                        )
                    except StopAsyncIteration:
                        break
                    yield event
            except BaseException as exc:
                primary_error = exc
                if isinstance(exc, LLMAPIError):
                    self._raise_request_execution_error(exc, request)
                raise
            finally:
                if events is not None:
                    try:
                        close = getattr(events, "aclose", None)
                        if close is not None:
                            await self._await_with_api_key(request_api_key, close())
                    except BaseException as close_error:
                        if primary_error is None:
                            if isinstance(close_error, LLMAPIError):
                                self._raise_request_execution_error(close_error, request)
                            raise

        return iterate()

    async def _await_with_api_key(self, api_key: str, awaitable: Any):
        token = _REQUEST_API_KEY.set(api_key)
        try:
            return await awaitable
        finally:
            _REQUEST_API_KEY.reset(token)

    async def _send_request(self, url: str, payload: dict, timeout_s: float | None = None):
        return await self._execute_prepared_request(
            self._create_transport_request(url, payload, timeout_s, copy_payload=True)
        )

    def _stream_request(self, url: str, payload: dict, timeout_s: float | None = None):
        return self._execute_prepared_stream(
            self._create_transport_request(url, payload, timeout_s, copy_payload=True)
        )


class AnthropicCompatibleAsyncClient(_AsyncMessagesExecutionMixin, AnthropicCompatibleSyncClient):
    """Use an explicit Messages API root with true asynchronous requests."""

    def __init__(
        self, api_key: str, endpoint: str, transport: str = "requests"
    ) -> None:
        self._initialize_compatible(
            api_key,
            endpoint,
            validate_sync_transport(transport),
            initialize_sync_transport=False,
        )

    async def _generate(self, request: TransportRequest) -> Any:
        return await self._execute_prepared_request(request)

    async def chat_completion(self, model: str, timeout_s: float | None = None, **wire_payload: Any):
        url, payload = self._request_data(model, wire_payload, stream=False)
        return await self._send_request(url, payload, timeout_s)

    def _generate_stream(self, request: TransportRequest) -> AsyncIterator[SSEEvent]:
        return self._execute_prepared_stream(request)

    def stream(self, model: str, timeout_s: float | None = None, **wire_payload: Any):
        url, payload = self._request_data(model, wire_payload, stream=True)
        payload = deepcopy(payload)
        return self._stream_request(url, payload, timeout_s)

    def _raise_execution_error(self, error: BaseException) -> None:
        if isinstance(error, json.JSONDecodeError):
            raise LLMAPIClientError(detail="Malformed JSON response.") from None
        assert isinstance(error, LLMAPIError)
        self._raise_safe_execution_error(error)


__all__ = ["AnthropicCompatibleAsyncClient"]
