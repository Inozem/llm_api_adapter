from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator

from ..async_streaming import async_request, async_stream_request
from ..anthropic_compatible.async_client import _AsyncMessagesExecutionMixin
from ..streaming import SSEEvent
from .sync_client import ClaudeSyncClient


@dataclass
class ClaudeAsyncClient(_AsyncMessagesExecutionMixin, ClaudeSyncClient):
    """Call Anthropic Messages asynchronously through HTTPX."""

    async def _generate(self, request):
        return await self.chat_completion(**request)

    def _generate_stream(self, request):
        return self.stream(**request)

    def __repr__(self) -> str:
        masked = (
            f"{self.api_key[:8]}...{self.api_key[-4:]}"
            if len(self.api_key) > 12
            else "***"
        )
        return (
            f"ClaudeAsyncClient(api_key='{masked}', endpoint='{self.endpoint}', "
            f"api_version='{self.api_version}')"
        )

    async def chat_completion(
        self,
        model: str,
        timeout_s: float | None = None,
        **kwargs,
    ):
        url, payload = self._request_data(model, kwargs, stream=False)
        return await self._send_request(url, payload, timeout_s)

    def stream(
        self,
        model: str,
        timeout_s: float | None = None,
        **kwargs,
    ) -> AsyncIterator[SSEEvent]:
        """Return raw Messages SSE events without interpreting content blocks.

        Request data and headers bind at call time. The HTTPX helper is resolved
        and invoked on first read.
        """
        url, payload = self._request_data(model, kwargs, stream=True)
        return self._stream_request(url, payload, timeout_s)

    async def _get_async_request(self, *args, **kwargs):
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(self, *args, **kwargs):
        return async_stream_request(*args, **kwargs)

    async def _send_request(
        self,
        url: str,
        payload: dict,
        timeout_s: float | None = None,
    ):
        return await self._execute_prepared_request(
            self._create_transport_request(url, payload, timeout_s)
        )

    def _stream_request(
        self,
        url: str,
        payload: dict,
        timeout_s: float | None = None,
    ) -> AsyncIterator[SSEEvent]:
        request = self._create_transport_request(url, payload, timeout_s)
        return self._execute_prepared_stream(request)


__all__ = ["ClaudeAsyncClient"]
