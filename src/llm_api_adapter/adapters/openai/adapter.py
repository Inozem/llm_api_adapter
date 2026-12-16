from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..base_adapter import LLMAdapterBase
from ...llms.openai.async_client import OpenAIAsyncClient
from ...llms.openai.sync_client import OpenAISyncClient
from ..openai_compatible.adapter import OpenAICompatibleAdapter
from ..openai_compatible.chat_completions.payloads import (
    _ChatCompletionsPayloadMixin,
)
from ..openai_compatible.responses.payloads import _ResponsesPayloadMixin
from ..openai_compatible.responses.streaming import _ResponsesStreamingMixin
from .payloads import _OpenAIPayloadMixin
from .streaming import _OpenAIStreamingMixin
from .reasoning import resolve_reasoning_effort


@dataclass(repr=False)
class OpenAIAdapter(OpenAICompatibleAdapter):
    """OpenAI adapter facade for both sync and async APIs.

    The inherited compatible endpoint fields remain class-level defaults here,
    so they do not enter the native constructor or dataclass field set.
    """

    company: str = "openai"
    base_url: ClassVar[str] = ""
    api_variant: ClassVar[str | None] = None

    def __post_init__(self) -> None:
        LLMAdapterBase.__post_init__(self)

    def __repr__(self) -> str:
        return LLMAdapterBase.__repr__(self)

    def handle_error(self, error: Exception, error_message: str | None = None):
        return LLMAdapterBase.handle_error(self, error, error_message)

    def _apply_response_pricing(self, chat_response) -> None:
        LLMAdapterBase._apply_response_pricing(self, chat_response)

    _normalize_chat_completions_response = (
        _ChatCompletionsPayloadMixin._normalize_chat_completions_response
    )
    _normalize_responses_response = _ResponsesPayloadMixin._normalize_responses_response
    _validate_chat_completions_stream_event = (
        _ChatCompletionsPayloadMixin._validate_chat_completions_stream_event
    )
    _validate_responses_stream_event = (
        _ResponsesStreamingMixin._validate_responses_stream_event
    )
    _finalize_responses_stream = _ResponsesStreamingMixin._finalize_responses_stream
    _normalize_stream_usage = staticmethod(
        _OpenAIStreamingMixin._normalize_stream_usage
    )
    _token_count = staticmethod(_OpenAIStreamingMixin._token_count)
    _to_openai_structured_output_schema = staticmethod(
        _OpenAIPayloadMixin._to_openai_structured_output_schema
    )
    _build_responses_chat_params = _OpenAIPayloadMixin._build_responses_chat_params
    _responses_input_for_request = staticmethod(
        _OpenAIPayloadMixin._responses_input_for_request
    )

    def _resolve_protocol_reasoning_effort(
        self,
        reasoning_level: str | int | None,
    ) -> str | None:
        return resolve_reasoning_effort(
            reasoning_level,
            resolve_reasoning_level=self._resolve_reasoning_level,
            is_reasoning=self.is_reasoning,
        )

    _build_responses_stream_response = (
        _OpenAIStreamingMixin._build_responses_stream_response
    )

    def _create_sync_client(self) -> OpenAISyncClient:
        """Construct the default synchronous OpenAI client."""
        return OpenAISyncClient._create_sync_client(
            api_key=self.api_key,
            transport=self.transport,
            error_rules=self.error_rules,
        )

    def _create_async_client(self) -> OpenAIAsyncClient:
        """Construct the default asynchronous OpenAI client."""
        return OpenAIAsyncClient._create_async_client(
            api_key=self.api_key,
            error_rules=self.error_rules,
        )
