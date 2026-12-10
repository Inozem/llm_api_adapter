"""Native xAI async bindings with compatible execution and native dataclass metadata."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field, fields
import sys
from typing import Any, AsyncIterator

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.base_client import LLMClientBase
from llm_api_adapter.llms.async_streaming import (
    async_multipart_request,
    async_request,
    async_stream_request,
)
from llm_api_adapter.llms.openai_compatible.async_client import (
    OpenAICompatibleAsyncClient,
)
from llm_api_adapter.models.messages.chat_message import Messages
from llm_api_adapter.llms.transports import SSEEvent
from .. import files as _files

from .sync_client import (
    XAIResponsesSyncClient,
    _XAI_RESPONSES_URL,
    _build_responses_payload,
    _prepare_responses_request,
    _stream_parameters,
)
from .. import documents as _documents
from .. import streaming as _streaming


async def _close_async_source(source, *, suppress):
    close = getattr(source, "aclose", None)
    if callable(close):
        try:
            await close()
        except BaseException:
            if not suppress:
                raise


@dataclass(repr=False)
class _XAIAsyncRequestBinding(LLMClientBase):
    client: Any = field(repr=False)
    create: Any = field(repr=False)
    upload_file: Any = field(repr=False)
    serialize_input: Any = field(repr=False)
    stream_source: Any = field(repr=False)

    _generate = OpenAICompatibleAsyncClient._generate
    _generate_stream = OpenAICompatibleAsyncClient._generate_stream

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    async def complete(
        self,
        *,
        model: str,
        timeout: float | None,
        normalized_messages: Messages,
        **parameters: Any,
    ):
        prepared = _prepare_responses_request(normalized_messages)
        parameters.update(prepared.parameters)
        uploaded_ids = await _documents._aupload_pdf_slots(
            prepared.document_uploads,
            self.upload_file,
            timeout,
        )
        materialized = _documents._materialize_responses_parameters(
            parameters,
            prepared.normalized_messages,
            prepared.document_slots,
            uploaded_ids,
            self.serialize_input,
        )
        return await self.create(model=model, timeout=timeout, **materialized)

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        normalized_messages: Messages,
        **parameters: Any,
    ) -> AsyncIterator[_streaming._BoundNativeStreamEvent]:
        prepared = _prepare_responses_request(normalized_messages)

        async def events() -> AsyncIterator[_streaming._BoundNativeStreamEvent]:
            source = None
            try:
                request = _stream_parameters(prepared, parameters)
                uploaded_ids = await _documents._aupload_pdf_slots(
                    prepared.document_uploads,
                    self.upload_file,
                    timeout,
                )
                materialized = _documents._materialize_responses_parameters(
                    request,
                    prepared.normalized_messages,
                    prepared.document_slots,
                    uploaded_ids,
                    self.serialize_input,
                )
                source = self.stream_source(
                    model=model,
                    timeout=timeout,
                    **materialized,
                )
                async for event in source:
                    yield _streaming._BoundNativeStreamEvent(
                        event,
                        self.client._handle_stream_error,
                    )
            except BaseException:
                await _close_async_source(source, suppress=True)
                raise
            else:
                await _close_async_source(source, suppress=False)

        return events()


@dataclass(repr=False)
class XAIResponsesAsyncClient(OpenAICompatibleAsyncClient):
    """Keep native endpoint, raw calls, uploads, and provider errors."""

    @classmethod
    def _create_native_client(
        cls,
        api_key: str,
        endpoint: str = _XAI_RESPONSES_URL,
    ) -> XAIResponsesAsyncClient:
        """Create the reusable native async client without sync transport state."""
        return cls(api_key=api_key, endpoint=endpoint)

    @classmethod
    def _create_async_client(cls, client, serialize_input):
        bound_client = copy(client)
        return _XAIAsyncRequestBinding(
            client=bound_client,
            create=bound_client.create,
            upload_file=bound_client.upload_file,
            serialize_input=serialize_input,
            stream_source=bound_client.stream,
        )

    def __post_init__(self) -> None:
        """Initialize shared state without constructing a sync transport."""
        self._sync_transport = None
        self._api_variant_override = None
        self._diagnostic_formatter = None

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
            _build_responses_payload(model, parameters),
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

    def stream_responses(
        self, model: str, timeout: float | None = None, **parameters: Any
    ) -> AsyncIterator[SSEEvent]:
        payload = _build_responses_payload(model, parameters, streaming=True)
        request = self._async_request_view(self.endpoint, payload, timeout)
        return _CloseableAsyncStream(
            OpenAICompatibleAsyncClient._stream_request(
                request.client,
                request.url,
                request.payload,
                request.timeout,
            ),
        )

    async def upload_file(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
        expires_after: int,
        timeout: float | None = None,
    ) -> str:
        return await _files.upload_async(
            self,
            async_multipart_request,
            content=content,
            filename=filename,
            content_type=content_type,
            expires_after=expires_after,
            timeout=timeout,
        )

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def _async_request_view(
        self,
        url: str,
        payload: dict[str, Any],
        timeout: float | None,
    ) -> _XAIAsyncRequestView:
        """Capture native hooks and nested request data at stream creation."""
        bound_client = copy(self)
        request_payload = deepcopy(payload)
        headers = dict(bound_client._headers())
        http_error_handler = bound_client._handle_http_error
        stream_error_handler = bound_client._handle_stream_error
        bound_client._headers = lambda: dict(headers)
        bound_client._handle_http_error = http_error_handler
        bound_client._handle_stream_error = stream_error_handler
        bound_client._xai_async_stream_helper = async_stream_request
        stream_hook = bound_client._get_async_stream_request
        if getattr(stream_hook, "__self__", None) is self:
            stream_hook = stream_hook.__func__.__get__(bound_client, type(bound_client))

        def get_async_stream_request(*args: Any, **kwargs: Any) -> Any:
            return _CloseableAsyncIterator(stream_hook(*args, **kwargs))

        bound_client._get_async_stream_request = get_async_stream_request
        return _XAIAsyncRequestView(
            client=bound_client,
            url=url,
            payload=request_payload,
            timeout=timeout,
        )

    async def _get_async_request(self, *args: Any, **kwargs: Any) -> Any:
        return await async_request(*args, **kwargs)

    def _get_async_stream_request(self, *args: Any, **kwargs: Any) -> Any:
        helper = getattr(self, "_xai_async_stream_helper", async_stream_request)
        return helper(*args, **kwargs)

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


@dataclass(repr=False)
class _XAIAsyncRequestView:
    client: Any = field(repr=False)
    url: str
    payload: dict[str, Any] = field(repr=False)
    timeout: float | None


class _CloseableAsyncIterator:
    """Adapt async source cleanup without masking a primary stream failure."""

    def __init__(self, source: Any) -> None:
        self._source = source
        self._iterator = None
        self._closed = False

    def __aiter__(self) -> Any:
        self._iterator = self._source.__aiter__()
        return self

    async def __anext__(self) -> SSEEvent:
        return await anext(self._iterator)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._source, "aclose", None)
        if not callable(close):
            close = getattr(self._iterator, "aclose", None)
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


class _CloseableAsyncStream:
    """Keep primary caller errors while delegating close to the Core stream."""

    def __init__(self, stream: AsyncIterator[SSEEvent]) -> None:
        self._stream = stream
        self._closed = False

    def __aiter__(self) -> _CloseableAsyncStream:
        return self

    async def __anext__(self) -> SSEEvent:
        try:
            return await anext(self._stream)
        except StopAsyncIteration:
            self._closed = True
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        active_error = sys.exc_info()[0] is not None
        try:
            await self._stream.aclose()
        except BaseException:
            if not active_error:
                raise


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
