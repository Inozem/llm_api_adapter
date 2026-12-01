"""Native xAI async bindings with compatible execution and native dataclass metadata."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, fields
import sys
from typing import Any, AsyncIterator

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.async_streaming import (
    async_multipart_request,
    async_request,
    async_stream_request,
)
from llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from llm_api_adapter.llms.transports import MultipartFile, MultipartForm, SSEEvent

from .sync_client import XAIResponsesSyncClient, _XAI_FILES_URL, _XAI_RESPONSES_URL


@dataclass(repr=False)
class XAIResponsesAsyncClient(OpenAICompatibleAsyncClient):
    """Keep native endpoint, raw calls, uploads, and provider errors."""

    def __post_init__(self) -> None:
        """Initialize shared state without constructing a sync transport."""
        self._sync_transport = None
        self._api_variant_override = None
        self._diagnostic_formatter = None
        self._bound_stream_source = None

    async def create(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        payload = await self.complete(model=model, timeout=timeout, **parameters)
        if not isinstance(payload, dict):
            raise LLMAPIClientError(
                detail="xAI Responses API returned a non-object response",
            )
        return payload

    async def responses(
        self, model: str, timeout: float | None = None, **parameters: Any
    ) -> Any:
        return await self._send_request(
            self.endpoint,
            {"model": model, **parameters},
            timeout,
        )

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> AsyncIterator[SSEEvent]:
        return super().stream(model=model, timeout=timeout, **parameters)

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def stream_responses(
        self, model: str, timeout: float | None = None, **parameters: Any
    ) -> AsyncIterator[SSEEvent]:
        payload = {
            "model": model,
            **parameters,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        bound_client = copy(self)
        bound_url = bound_client.endpoint
        source = bound_client._get_async_stream_request(
            bound_url,
            headers=bound_client._headers(),
            payload=payload,
            timeout=timeout,
            http_error_handler=bound_client._handle_http_error,
            stream_error_handler=bound_client._handle_stream_error,
        )
        managed_source = _ManagedAsyncSource(source)
        bound_client._bound_stream_source = managed_source
        inherited_stream = OpenAICompatibleAsyncClient._stream_request(
            bound_client,
            bound_url,
            payload,
            timeout,
        )
        return _ManagedAsyncIterator(inherited_stream, managed_source)

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(self, *args: Any, **kwargs: Any) -> Any:
        source = getattr(self, "_bound_stream_source", None)
        if source is not None:
            self._bound_stream_source = None
            return source
        return async_stream_request(*args, **kwargs)

    async def upload_file(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
        expires_after: int,
        timeout: float | None = None,
    ) -> str:
        payload = await async_multipart_request(
            _XAI_FILES_URL,
            headers=self._headers(),
            form=MultipartForm(
                fields=(("expires_after", str(expires_after)),),
                files=(
                    MultipartFile(
                        field_name="file",
                        filename=filename,
                        content=content,
                        content_type=content_type,
                    ),
                ),
            ),
            timeout=timeout,
            http_error_handler=self._handle_http_error,
        )
        file_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(file_id, str) or not file_id:
            raise LLMAPIClientError(
                detail="xAI Files API returned a response without a file id",
            )
        return file_id

    @staticmethod
    def _handle_http_error(error: Any) -> None:
        status_code, error_type, detail = XAIResponsesSyncClient._http_error_details(
            error,
        )
        XAIResponsesSyncClient._raise_mapped_error(
            status_code=status_code,
            error_type=error_type,
            detail=detail,
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        XAIResponsesSyncClient._handle_stream_error(self, event)

    @staticmethod
    def _raise_mapped_error(
        *,
        status_code: int | None,
        error_type: str | None,
        detail: str,
    ) -> None:
        XAIResponsesSyncClient._raise_mapped_error(
            status_code=status_code,
            error_type=error_type,
            detail=detail,
        )


class _ManagedAsyncSource:
    """Close a bound async source once without replacing an active failure."""

    def __init__(self, source: Any) -> None:
        self._source = source
        self._closed = False

    def __aiter__(self) -> Any:
        return self._source.__aiter__()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._source, "aclose", None)
        if not callable(close):
            return
        active_type = sys.exc_info()[0]
        active_error = active_type is not None and not issubclass(
            active_type, GeneratorExit
        )
        try:
            await close()
        except BaseException:
            if not active_error:
                raise


class _ManagedAsyncIterator:
    """Keep early close and close-once behavior around the inherited engine."""

    def __init__(self, iterator: AsyncIterator[SSEEvent], source: _ManagedAsyncSource):
        self._iterator = iterator
        self._source = source
        self._closed = False

    def __aiter__(self) -> _ManagedAsyncIterator:
        return self

    async def __anext__(self) -> SSEEvent:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await anext(self._iterator)
        except StopAsyncIteration:
            await self.aclose()
            raise
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        active_error = sys.exc_info()[0] is not None
        first_error: BaseException | None = None
        close = getattr(self._iterator, "aclose", None)
        if callable(close):
            try:
                await close()
            except BaseException as exc:
                if not active_error:
                    first_error = exc
        try:
            await self._source.aclose()
        except BaseException as exc:
            if not active_error and first_error is None:
                first_error = exc
        if first_error is not None:
            raise first_error


@dataclass
class _NativeAsyncFieldLayout:
    api_key: str
    endpoint: str = _XAI_RESPONSES_URL


def _native_init(
    self: XAIResponsesAsyncClient,
    api_key: str,
    endpoint: str = _XAI_RESPONSES_URL,
) -> None:
    self.api_key = api_key
    self.endpoint = endpoint
    self.__post_init__()


XAIResponsesAsyncClient.__init__ = _native_init
XAIResponsesAsyncClient.__dataclass_fields__ = {
    item.name: item for item in fields(_NativeAsyncFieldLayout)
}
XAIResponsesAsyncClient.endpoint = _XAI_RESPONSES_URL
XAIResponsesAsyncClient.__match_args__ = ("api_key", "endpoint")
XAIResponsesAsyncClient.__repr__ = object.__repr__

__all__ = ["XAIResponsesAsyncClient"]
