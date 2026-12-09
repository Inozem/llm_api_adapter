"""Mistral's standalone OCR resource operation."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from llm_api_adapter.errors.llm_api_error import LLMAPIClientError

from llm_api_adapter.llms.transports import HTTPErrorHandler

MISTRAL_OCR_URL = "https://api.mistral.ai/v1/ocr"


def post_payload(
    client: Any,
    headers: Mapping[str, str],
    payload: dict[str, Any],
    timeout_s: Optional[float],
    http_error_handler: HTTPErrorHandler,
) -> dict[str, Any]:
    """Send one OCR JSON request through the native client's established runner."""
    return client._post_json(
        MISTRAL_OCR_URL,
        headers,
        payload,
        timeout_s,
        http_error_handler,
        "Mistral OCR returned a non-object response",
    )


async def apost_payload(
    client: Any,
    headers: Mapping[str, str],
    payload: dict[str, Any],
    timeout_s: Optional[float],
    http_error_handler: HTTPErrorHandler,
) -> dict[str, Any]:
    """Send one OCR JSON request through the native async execution view."""
    view = client._async_request_view(headers, http_error_handler)
    response_data = await view._send_request(MISTRAL_OCR_URL, payload, timeout_s)
    if not isinstance(response_data, dict):
        raise LLMAPIClientError(detail="Mistral OCR returned a non-object response")
    return response_data


__all__ = ["MISTRAL_OCR_URL", "post_payload", "apost_payload"]
