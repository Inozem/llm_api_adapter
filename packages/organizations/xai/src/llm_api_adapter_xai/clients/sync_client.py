from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field, fields
import sys
from typing import Any, Iterator, Mapping

from llm_api_adapter.errors.llm_api_error import (
    LLMAPIAuthorizationError,
    LLMAPIClientError,
    LLMAPIRateLimitError,
    LLMAPIServerError,
    LLMAPITimeoutError,
    LLMAPITokenLimitError,
    LLMAPIUsageLimitError,
)
from llm_api_adapter.llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
)
from llm_api_adapter.llms.httpx_transport import HttpxSyncTransport
from llm_api_adapter.llms.transports import (
    JSONResponse,
    MultipartFile,
    MultipartForm,
    SSEEvent,
    SyncTransport,
    TransportRequest,
    create_sync_transport,
)


_XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"
_XAI_FILES_URL = "https://api.x.ai/v1/files"


def _build_responses_payload(
    model: str,
    parameters: Mapping[str, Any],
    *,
    streaming: bool = False,
) -> dict[str, Any]:
    payload = {"model": model, **parameters}
    if streaming:
        payload.update(
            stream=True,
            stream_options={"include_usage": True},
        )
    return payload


@dataclass(repr=False)
class XAIResponsesSyncClient(OpenAICompatibleSyncClient):
    """Native xAI Responses client using shared execution.

    Preserves the full-resource URL, raw calls, native Files uploads, and xAI errors.
    """

    def _create_sync_transport(self, transport: str) -> SyncTransport:
        """Use xAI's module-level transport factory so it can be patched."""
        return create_sync_transport(transport)

    def create(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> dict[str, Any]:
        payload = self.complete(model=model, timeout=timeout, **parameters)
        if not isinstance(payload, dict):
            raise LLMAPIClientError(
                detail="xAI Responses API returned a non-object response",
            )
        return payload

    def stream(
        self,
        *,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Iterator[SSEEvent]:
        return super().stream(model=model, timeout=timeout, **parameters)

    def _should_use_responses_api(self, model: str) -> bool:
        return True

    def responses(
        self,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Any:
        response: JSONResponse = self._send_request(
            self.endpoint,
            _build_responses_payload(model, parameters),
            timeout,
        )
        return response.json()

    def stream_responses(
        self,
        model: str,
        timeout: float | None = None,
        **parameters: Any,
    ) -> Iterator[SSEEvent]:
        payload = _build_responses_payload(model, parameters, streaming=True)
        return self._stream_request(self.endpoint, payload, timeout)

    def _stream_request(
        self,
        url: str,
        payload: dict[str, Any],
        timeout: float | None = None,
    ) -> Iterator[SSEEvent]:
        """Snapshot native state before eager source binding; HTTP opens on iteration."""
        bound_client = copy(self)
        bound_transport = self._sync_transport
        source = bound_transport.post_sse(
            TransportRequest(
                url=url,
                headers=bound_client._headers(),
                payload=payload,
                timeout=timeout,
            ),
            http_error_handler=bound_client._handle_http_error,
            stream_error_handler=bound_client._handle_stream_error,
        )
        source = _ManagedSource(source)
        bound_client._sync_transport = _BoundSourceTransport(source)
        inherited_stream = OpenAICompatibleSyncClient._stream_request(
            bound_client,
            url,
            payload,
            timeout,
        )
        return _ManagedIterator(inherited_stream, source)

    def upload_file(
        self,
        *,
        content: bytes,
        filename: str,
        content_type: str,
        expires_after: int,
        timeout: float | None = None,
    ) -> str:
        transport = self._sync_transport
        if type(transport) is HttpxSyncTransport:
            transport = copy(transport)
            transport._httpx = _XAIHttpxModuleFacade(transport._httpx)
        response: JSONResponse = transport.post_multipart(
            TransportRequest(
                url=_XAI_FILES_URL,
                headers=self._headers(),
                timeout=timeout,
            ),
            MultipartForm(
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
            http_error_handler=self._handle_http_error,
        )
        payload = response.json()
        file_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(file_id, str) or not file_id:
            raise LLMAPIClientError(
                detail="xAI Files API returned a response without a file id",
            )
        return file_id

    def _handle_http_error(self, error: Any) -> None:
        status_code, error_type, detail = self._http_error_details(error)
        self._raise_mapped_error(
            status_code=status_code,
            error_type=error_type,
            detail=detail,
        )

    def _handle_stream_error(self, event: SSEEvent) -> None:
        payload = event.data if isinstance(event.data, Mapping) else {}
        response = payload.get("response")
        nested = response.get("error") if isinstance(response, Mapping) else None
        candidate = payload.get("error")
        if isinstance(nested, Mapping):
            error_data = nested
        elif isinstance(candidate, Mapping):
            error_data = candidate
        else:
            error_data = payload

        raw_type = error_data.get("type") or error_data.get("code")
        if error_data is payload and raw_type == "response.failed":
            raw_type = error_data.get("code")
        raw_detail = error_data.get("message") or error_data.get("detail")
        if not raw_detail and isinstance(candidate, str):
            raw_detail = candidate
        if isinstance(raw_detail, str) and raw_detail:
            try:
                formatted_detail = self._format_diagnostic(raw_detail)
            except Exception:
                formatted_detail = None
            if isinstance(formatted_detail, str) and formatted_detail:
                raw_detail = formatted_detail
            else:
                raw_detail = "xAI Responses stream failed"
            if self.api_key:
                raw_detail = raw_detail.replace(self.api_key, "[REDACTED]")
        else:
            raw_detail = "xAI Responses stream failed"
        self._raise_mapped_error(
            status_code=None,
            error_type=str(raw_type) if isinstance(raw_type, str) else None,
            detail=raw_detail,
        )

    @staticmethod
    def _http_error_details(
        error: Any,
    ) -> tuple[int | None, str | None, str]:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
        payload: Mapping[str, Any] = {}
        if response is not None:
            try:
                candidate = response.json()
                if isinstance(candidate, Mapping):
                    payload = candidate
            except Exception:
                pass

        error_data = payload.get("error")
        if isinstance(error_data, Mapping):
            error_type = error_data.get("type") or error_data.get("code")
            detail = error_data.get("message") or error_data.get("detail")
        else:
            error_type = payload.get("type") or payload.get("code")
            detail = payload.get("message") or error_data

        return (
            status_code if isinstance(status_code, int) else None,
            str(error_type) if error_type else None,
            str(detail) if detail else str(error),
        )

    @staticmethod
    def _raise_mapped_error(
        *,
        status_code: int | None,
        error_type: str | None,
        detail: str,
    ) -> None:
        normalized_type = (error_type or "").lower()
        normalized_detail = detail.lower()
        if status_code in {401, 403} or normalized_type in {
            "authentication_error",
            "authorization_error",
            "invalid_api_key",
            "permission_denied",
        } or any(
            marker in normalized_detail
            for marker in (
                "api key",
                "api_key",
                "authentication",
                "authorization",
                "unauthorized",
                "invalid credentials",
            )
        ):
            raise LLMAPIAuthorizationError(detail=detail)
        if status_code == 429 or normalized_type in {
            "rate_limit_error",
            "rate_limit_exceeded",
        }:
            raise LLMAPIRateLimitError(detail=detail)
        if normalized_type in {
            "context_length_exceeded",
            "input_too_long",
            "max_output_tokens_exceeded",
        }:
            raise LLMAPITokenLimitError(detail=detail)
        if normalized_type in {"insufficient_quota", "usage_limit_exceeded"}:
            raise LLMAPIUsageLimitError(detail=detail)
        if status_code in {408, 504} or normalized_type in {
            "timeout",
            "timeout_error",
        }:
            raise LLMAPITimeoutError(detail=detail)
        if normalized_type in {"server_error", "internal_error", "overloaded_error"} or (
            status_code is not None and 500 <= status_code < 600
        ):
            raise LLMAPIServerError(detail=detail)
        raise LLMAPIClientError(detail=detail)


class _BoundSourceTransport:
    """Invocation-local transport view that supplies an already-bound source."""

    def __init__(self, source: Any) -> None:
        self._source = source

    def post_sse(self, request: TransportRequest, **kwargs: Any) -> Any:
        return self._source


class _ManagedSource:
    """Provide close-once cleanup without masking an active provider error."""

    def __init__(self, source: Any) -> None:
        self._source = source
        self._closed = False

    def __iter__(self) -> Any:
        return iter(self._source)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._source, "close", None)
        if not callable(close):
            return
        active_type = sys.exc_info()[0]
        active_error = active_type is not None and not issubclass(active_type, GeneratorExit)
        try:
            close()
        except BaseException:
            if not active_error:
                raise


class _ManagedIterator:
    """Expose early close for the inherited iterator, including before start."""

    def __init__(self, iterator: Iterator[SSEEvent], source: _ManagedSource) -> None:
        self._iterator = iterator
        self._source = source
        self._closed = False

    def __iter__(self) -> _ManagedIterator:
        return self

    def __next__(self) -> SSEEvent:
        if self._closed:
            raise StopIteration
        try:
            return next(self._iterator)
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        active_error = sys.exc_info()[0] is not None
        first_cleanup_error: BaseException | None = None
        close = getattr(self._iterator, "close", None)
        if callable(close):
            try:
                close()
            except BaseException as exc:
                if not active_error:
                    first_cleanup_error = exc
        try:
            self._source.close()
        except BaseException as exc:
            if not active_error and first_cleanup_error is None:
                first_cleanup_error = exc
        if first_cleanup_error is not None:
            raise first_cleanup_error


@dataclass
class _NativeFieldLayout:
    api_key: str
    transport: str = "requests"
    endpoint: str = _XAI_RESPONSES_URL
    _sync_transport: SyncTransport = field(init=False, repr=False, compare=False)


def _native_init(
    self: XAIResponsesSyncClient,
    api_key: str,
    transport: str = "requests",
    endpoint: str = _XAI_RESPONSES_URL,
) -> None:
    self.api_key = api_key
    self.endpoint = endpoint
    self.transport = transport
    self.__post_init__()


# Preserve xAI's positional constructor and dataclass layout when subclassing Core.
XAIResponsesSyncClient.__init__ = _native_init
XAIResponsesSyncClient.__dataclass_fields__ = {
    item.name: item for item in fields(_NativeFieldLayout)
}
XAIResponsesSyncClient.endpoint = _XAI_RESPONSES_URL
XAIResponsesSyncClient.__match_args__ = ("api_key", "transport", "endpoint")
XAIResponsesSyncClient.__repr__ = object.__repr__

class _XAIHttpxModuleFacade:
    """Adapt only the HTTPX client created during one native Files upload."""

    def __init__(self, httpx_module: Any) -> None:
        self._httpx_module = httpx_module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._httpx_module, name)

    def Client(self, *args: Any, **kwargs: Any) -> Any:
        return _XAIHttpxClientFacade(self._httpx_module.Client(*args, **kwargs))


class _XAIHttpxClientFacade:
    """Convert xAI's ordered scalar fields before delegating the HTTPX call."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def post(self, *args: Any, **kwargs: Any) -> Any:
        data = kwargs.get("data")
        if isinstance(data, (list, tuple)):
            kwargs["data"] = dict(data)
        return self._client.post(*args, **kwargs)

    def close(self) -> None:
        self._client.close()


__all__ = ["XAIResponsesSyncClient"]
