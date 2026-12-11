"""Shared synchronous SSE transport for provider streaming clients.

This module deliberately knows only about the Server-Sent Events transport.
Provider clients remain responsible for interpreting the decoded payloads.
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Optional

import requests

from .transports import (
    _cleanup_preserving_primary,
    HTTPErrorHandler,
    SSEEvent,
    SSEFrameDecoder,
    StreamErrorHandler,
    TransportRequest,
)

def iter_sse_events(response: requests.Response) -> Iterator[SSEEvent]:
    """Yield decoded SSE events and close ``response`` on every exit path.

    The parser handles only SSE framing.  It ignores comments and transport
    keep-alives, joins multiple ``data:`` lines with a newline, decodes JSON,
    and recognizes ``[DONE]``.  Unknown fields and event names are preserved
    or ignored without provider-specific interpretation.
    """

    decoder = SSEFrameDecoder()

    with _cleanup_preserving_primary(response.close):
        try:
            lines = response.iter_lines(decode_unicode=True)
        except TypeError:
            # Small test doubles and compatible response implementations may
            # expose iter_lines() without the requests keyword argument.
            lines = response.iter_lines()

        for raw_line in lines:
            event = decoder.feed(raw_line)
            if event is not None:
                yield event
                if event.done:
                    return

        event = decoder.finish()
        if event is not None:
            yield event

def stream_request(
    url: str,
    *,
    headers: Optional[Mapping[str, str]] = None,
    payload: Any = None,
    timeout: Optional[float] = None,
    http_error_handler: Optional[HTTPErrorHandler] = None,
    stream_error_handler: Optional[StreamErrorHandler] = None,
) -> Iterator[SSEEvent]:
    """Perform a synchronous streaming POST through the default transport.

    Kept as a compatibility wrapper while provider clients migrate to the
    :class:`RequestsSyncTransport` implementation directly.
    """
    from .requests_transport import RequestsSyncTransport

    return RequestsSyncTransport().post_sse(
        TransportRequest(
            url=url,
            headers=headers or {},
            payload=payload,
            timeout=timeout,
        ),
        http_error_handler=http_error_handler,
        stream_error_handler=stream_error_handler,
    )

def __getattr__(name: str):
    """Lazily retain historical imports of adapter-owned stream state."""
    if name in {"StreamChunkBuffer", "StreamReasoningCollector", "StreamUsageTracker"}:
        from ..adapters import streaming as adapter_streaming
        return getattr(adapter_streaming, name)
    raise AttributeError(name)
