"""xAI client-side wrappers for operation-local SSE sources and events."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_api_adapter.llms.transports import SSEEvent

@dataclass(frozen=True, repr=False)
class _BoundNativeStreamEvent:
    """Carry invocation-local error policy beside a native event."""

    source_event: Any = field(repr=False)
    error_handler: Any = field(repr=False)

    @property
    def event(self):
        return self.source_event.event

    @property
    def data(self):
        return self.source_event.data

    @property
    def done(self):
        return self.source_event.done

    def with_data(self, data: Any) -> _BoundNativeStreamEvent:
        replacement = SSEEvent(
            event=self.source_event.event,
            data=data,
            done=self.source_event.done,
        )
        return type(self)(replacement, self.error_handler)

def close_sync_event_source(source: Any, *, suppress: bool) -> None:
    close = getattr(source, "close", None)
    if callable(close):
        try:
            close()
        except BaseException:
            if not suppress:
                raise
