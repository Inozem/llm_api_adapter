"""DeepSeek Files API upload operations and multipart form construction."""

from __future__ import annotations

from json import JSONDecodeError
from typing import Any, Mapping

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError, LLMAPIError
from llm_api_adapter.llms.httpx_transport import HttpxSyncTransport
from llm_api_adapter.llms.transports import (
    MultipartFile,
    MultipartForm,
    SyncTransport,
    TransportRequest,
)
from .errors import copy_deepseek_error, sanitize_provider_error


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_FILES_URL = f"{DEEPSEEK_BASE_URL}/files"
FILE_UPLOAD_TIMEOUT = 300.0
FILE_UPLOAD_FAILURE = "DeepSeek file upload failed"


def upload_pdf_sync(
    content: bytes,
    *,
    api_key: str,
    transport: SyncTransport,
    timeout: float | None,
    http_error_handler: Any,
) -> str:
    """Upload one PDF through the selected Core multipart transport."""
    request = TransportRequest(
        url=DEEPSEEK_FILES_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=FILE_UPLOAD_TIMEOUT if timeout is None else timeout,
    )
    form = pdf_upload_form(content)
    if isinstance(transport, HttpxSyncTransport):
        form = _HttpxOrderedMultipartForm(fields=form.fields, files=form.files)
    try:
        response = transport.post_multipart(
            request,
            form,
            http_error_handler=http_error_handler,
        )
        payload = response.json()
    except LLMAPIError as error:
        copied = copy_deepseek_error(
            error,
            detail=FILE_UPLOAD_FAILURE,
            provider_error=sanitize_provider_error(
                error.provider_error,
                api_key=api_key,
                pdf_contents=(content,),
            ),
            api_key=api_key,
            pdf_contents=(content,),
        )
        raise copied from None
    except (JSONDecodeError, UnicodeDecodeError):
        raise LLMAPIClientError(detail=FILE_UPLOAD_FAILURE) from None
    return file_id_from_upload(payload)


async def upload_pdf_async(
    content: bytes,
    *,
    api_key: str,
    timeout: float | None,
    http_error_handler: Any,
    multipart_request: Any,
) -> str:
    """Upload one PDF through the caller's supported async patch point."""
    try:
        payload = await multipart_request(
            DEEPSEEK_FILES_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            form=pdf_upload_form(content),
            timeout=FILE_UPLOAD_TIMEOUT if timeout is None else timeout,
            http_error_handler=http_error_handler,
        )
    except LLMAPIError as error:
        copied = copy_deepseek_error(
            error,
            detail=FILE_UPLOAD_FAILURE,
            provider_error=sanitize_provider_error(
                error.provider_error,
                api_key=api_key,
                pdf_contents=(content,),
            ),
            api_key=api_key,
            pdf_contents=(content,),
        )
        raise copied from None
    except (JSONDecodeError, UnicodeDecodeError):
        raise LLMAPIClientError(detail=FILE_UPLOAD_FAILURE) from None
    return file_id_from_upload(payload)


def pdf_upload_form(content: bytes) -> MultipartForm:
    """Build the ordered DeepSeek PDF upload form."""
    return MultipartForm(
        fields=(
            ("purpose", "rich_layout_recognition"),
            ("expires_after[anchor]", "created_at"),
            ("expires_after[seconds]", "3600"),
        ),
        files=(
            MultipartFile(
                field_name="file",
                filename="document.pdf",
                content=content,
                content_type="application/pdf",
            ),
        ),
    )


class _HttpxOrderedMultipartForm(MultipartForm):
    def fields_list(self) -> dict[str, str]:  # type: ignore[override]
        return dict(self.fields)


def file_id_from_upload(payload: Any) -> str:
    """Validate the private receipt returned by DeepSeek Files."""
    file_id = payload.get("id") if isinstance(payload, Mapping) else None
    if not isinstance(file_id, str) or not file_id.strip():
        raise LLMAPIClientError(detail=FILE_UPLOAD_FAILURE)
    return file_id
