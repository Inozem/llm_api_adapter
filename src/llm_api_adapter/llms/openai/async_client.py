from __future__ import annotations

from dataclasses import dataclass

from ..openai_compatible.async_client import _AsyncExecutionMixin
from .sync_client import OpenAISyncClient


@dataclass
class OpenAIAsyncClient(_AsyncExecutionMixin, OpenAISyncClient):
    """OpenAI client using HTTPX for asynchronous JSON and SSE requests."""

    def __repr__(self) -> str:
        masked = (
            f"{self.api_key[:8]}...{self.api_key[-4:]}"
            if len(self.api_key) > 12
            else "***"
        )
        result = f"OpenAIAsyncClient(api_key='{masked}', endpoint='{self.endpoint}')"
        return self._format_diagnostic(result)


__all__ = ["OpenAIAsyncClient"]
