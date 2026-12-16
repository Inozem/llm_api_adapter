"""Asynchronous HTTPX calls for Kimi's official Chat Completions API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from llm_api_adapter.llms.async_streaming import async_stream_request
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from llm_api_adapter.llms.transports import (
    HTTPErrorHandler,
    SSEEvent,
    StreamErrorHandler,
    _async_cleanup_preserving_primary,
)
from llm_api_adapter.llms.error_mapping import ErrorRules

from .sync_client import (
    KIMI_CHAT_COMPLETIONS_URL,
    _REQUEST_ERROR_RULES,
    _request_error_rules_context,
    _KimiRequestView,
    KimiSyncClient,
    _request_data,
    _validated_response,
)


class KimiAsyncClient(OpenAICompatibleAsyncClient, KimiSyncClient):
    """Use Core's async engine with Kimi's native request and error policy."""

    def __init__(self) -> None:
        """Initialize async policy without creating a synchronous transport."""
        self.api_key = ""
        self.endpoint = KIMI_CHAT_COMPLETIONS_URL
        self._api_variant_override = None
        self._diagnostic_formatter = None

    @classmethod
    def _create_native_client(cls) -> KimiAsyncClient:
        """Create the reusable native async client without a sync transport."""
        return cls()

    @classmethod
    def _create_async_client(
        cls,
        native: KimiAsyncClient,
        api_key: str,
        error_rules: ErrorRules = LLMClientBase.error_rules,
    ) -> KimiAsyncClient:
        """Prepare one async generation client with request-local credentials."""
        return _KimiAsyncRequestBinding(native, api_key, error_rules)

    async def chat(
        self,
        *,
        api_key: str,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> dict[str, Any]:
        """Post one unchanged raw payload through Core's async JSON runner."""
        view = self._async_request_view(api_key)
        response_data = await view._send_request(
            KIMI_CHAT_COMPLETIONS_URL,
            payload,
            timeout_s,
        )
        return _validated_response(response_data)

    def stream(
        self,
        *,
        api_key: str,
        payload: dict[str, Any],
        timeout_s: float | None,
    ) -> AsyncIterator[SSEEvent]:
        """Bind Kimi request data now and open HTTP when the iterator is read."""
        url, stream_payload = _request_data(payload)
        error_rules = _REQUEST_ERROR_RULES.get()

        async def run() -> AsyncIterator[SSEEvent]:
            with _request_error_rules_context(error_rules):
                view = self._async_request_view(api_key)
            events = view._stream_request(
                url,
                stream_payload,
                timeout_s,
            )

            async def close_events() -> None:
                await events.aclose()

            async with _async_cleanup_preserving_primary(close_events):
                async for event in events:
                    yield event

        return run()

    def _async_request_view(self, api_key: str) -> _KimiAsyncRequestView:
        """Snapshot per-call credentials and dynamically dispatched handlers."""
        return _KimiAsyncRequestView(
            api_key=api_key,
            http_error_handler=self._handle_http_error,
            stream_error_handler=self._handle_stream_error,
            error_rules=_REQUEST_ERROR_RULES.get(),
        )

    def _get_async_stream_request(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> AsyncIterator[SSEEvent]:
        """Resolve the SSE alias when iteration opens and ensure close support."""
        events = async_stream_request(*args, **kwargs)
        if callable(getattr(events, "aclose", None)):
            return events
        return _CloseableAsyncIterator(events)


class _KimiAsyncRequestBinding(KimiAsyncClient):
    """Adapter dispatch view inheriting Core's single-request async methods."""

    _native: KimiAsyncClient
    _api_key: str

    def __init__(
        self,
        native: KimiAsyncClient,
        api_key: str,
        error_rules: ErrorRules,
    ) -> None:
        super().__init__()
        self._native = native
        self._api_key = api_key
        self.error_rules = error_rules

    async def complete(
        self,
        model: str,
        timeout: float | None = None,
        **payload: Any,
    ) -> dict[str, Any]:
        payload.setdefault("model", model)
        with _request_error_rules_context(self.error_rules):
            return await self._native.chat(
                api_key=self._api_key,
                payload=payload,
                timeout_s=timeout,
            )

    def stream(
        self,
        model: str,
        timeout: float | None = None,
        **payload: Any,
    ) -> AsyncIterator[SSEEvent]:
        payload.setdefault("model", model)
        with _request_error_rules_context(self.error_rules):
            return self._native.stream(
                api_key=self._api_key,
                payload=payload,
                timeout_s=timeout,
            )


class _KimiAsyncRequestView(KimiAsyncClient, _KimiRequestView):
    """Compatible request view with immutable invocation-local bindings."""

    def __init__(
        self,
        *,
        api_key: str,
        http_error_handler: HTTPErrorHandler,
        stream_error_handler: StreamErrorHandler,
        error_rules: ErrorRules,
    ) -> None:
        super().__init__()
        self.api_key = api_key
        self._request_http_error_handler = http_error_handler
        self._request_stream_error_handler = stream_error_handler
        self.error_rules = error_rules


class _CloseableAsyncIterator:
    """Adapt only accepted async iterators lacking Core's ``aclose`` hook."""

    _events: AsyncIterator[SSEEvent]

    def __init__(self, events: AsyncIterator[SSEEvent]) -> None:
        self._events = events

    def __aiter__(self) -> _CloseableAsyncIterator:
        return self

    async def __anext__(self) -> SSEEvent:
        return await self._events.__anext__()

    async def aclose(self) -> None:
        close = getattr(self._events, "aclose", None)
        if callable(close):
            await close()


__all__ = ["KimiAsyncClient"]
