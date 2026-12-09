"""Native xAI Files API upload operations."""

from __future__ import annotations

from copy import copy
from typing import Any

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError
from llm_api_adapter.llms.httpx_transport import HttpxSyncTransport
from llm_api_adapter.llms.transports import (
    JSONResponse,
    MultipartFile,
    MultipartForm,
    TransportRequest,
)

_XAI_FILES_URL = "https://api.x.ai/v1/files"


def _multipart_form(
    *,
    content: bytes,
    filename: str,
    content_type: str,
    expires_after: int,
) -> MultipartForm:
    return MultipartForm(
        fields=(("expires_after", str(expires_after)),),
        files=(
            MultipartFile(
                field_name="file",
                filename=filename,
                content=content,
                content_type=content_type,
            ),
        ),
    )


def _extract_file_id(payload: Any) -> str:
    file_id = payload.get("id") if isinstance(payload, dict) else None
    if not isinstance(file_id, str) or not file_id:
        raise LLMAPIClientError(
            detail="xAI Files API returned a response without a file id",
        )
    return file_id


def upload_sync(
    client: Any,
    *,
    content: bytes,
    filename: str,
    content_type: str,
    expires_after: int,
    timeout: float | None,
) -> str:
    transport = client._sync_transport
    if type(transport) is HttpxSyncTransport:
        transport = copy(transport)
        transport._httpx = _XAIHttpxModuleFacade(transport._httpx)
    response: JSONResponse = transport.post_multipart(
        TransportRequest(
            url=_XAI_FILES_URL,
            headers=client._headers(),
            timeout=timeout,
        ),
        _multipart_form(
            content=content,
            filename=filename,
            content_type=content_type,
            expires_after=expires_after,
        ),
        http_error_handler=client._handle_http_error,
    )
    return _extract_file_id(response.json())


async def upload_async(
    client: Any,
    multipart_request: Any,
    *,
    content: bytes,
    filename: str,
    content_type: str,
    expires_after: int,
    timeout: float | None,
) -> str:
    payload = await multipart_request(
        _XAI_FILES_URL,
        headers=client._headers(),
        form=_multipart_form(
            content=content,
            filename=filename,
            content_type=content_type,
            expires_after=expires_after,
        ),
        timeout=timeout,
        http_error_handler=client._handle_http_error,
    )
    return _extract_file_id(payload)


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
