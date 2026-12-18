"""Infomaniak's product-scoped native Chat Completions adapter."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterator, List, Optional

from llm_api_adapter.adapters.base_adapter import (
    AsyncOnChunk,
    AsyncOnDelta,
    AsyncOnDone,
    AsyncOnReasoning,
    AsyncOnToolCall,
    LLMAdapterBase,
    OnChunk,
    OnDelta,
    OnDone,
    OnReasoning,
    OnToolCall,
    _ChatRequestContext,
)
from llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
from llm_api_adapter.errors import LLMAPIAuthorizationError, LLMConfigError
from llm_api_adapter.models.messages.chat_message import Message, Messages
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.tools import ToolSpec

from .clients import (
    InfomaniakAsyncClient,
    InfomaniakSyncClient,
)


@dataclass(repr=False)
class InfomaniakAdapter(OpenAICompatibleAdapter):
    company: str = "infomaniak"
    base_url: str = ""
    api_variant: str | None = "chat_completions"
    error_rules = OpenAICompatibleAdapter.error_rules.extend(
        LLMAPIAuthorizationError.rule(http_statuses=(403,)), built_in=True
    )
    _prepared_client: InfomaniakSyncClient | InfomaniakAsyncClient | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )
    def __post_init__(self) -> None:
        if self.service_provider not in (None, "infomaniak"):
            raise LLMConfigError(message="Infomaniak requires service_provider='infomaniak'.")
        self.service_provider = "infomaniak"
        LLMAdapterBase.__post_init__(self)
        self.api_variant = "chat_completions"
        self.base_url = ""

    def _request_view(
        self, product_id: object, *, asynchronous: bool = False
    ) -> "InfomaniakAdapter":
        view = copy(self)
        if asynchronous:
            view._prepared_client = InfomaniakAsyncClient._create_async_client(
                api_key=self.api_key,
                product_id=product_id,
                error_rules=self.error_rules,
            )
        else:
            view._prepared_client = InfomaniakSyncClient._create_sync_client(
                api_key=self.api_key,
                product_id=product_id,
                transport=self.transport,
                error_rules=self.error_rules,
            )
        return view

    def _create_sync_client(self):
        if not isinstance(self._prepared_client, InfomaniakSyncClient):
            raise LLMConfigError(message="Infomaniak sync client is not prepared.")
        return self._prepared_client

    def _create_async_client(self):
        if not isinstance(self._prepared_client, InfomaniakAsyncClient):
            raise LLMConfigError(message="Infomaniak async client is not prepared.")
        return self._prepared_client

    def _format_compatible_diagnostic(self, text: object) -> str:
        client = self._prepared_client
        if client is not None:
            return client._format_diagnostic(text)
        return super()._format_compatible_diagnostic(text)

    def handle_error(self, error: Exception, error_message: str | None = None):
        """Keep compatible error identity and attribute diagnostics to this host."""
        view = copy(self)
        view.company = "infomaniak"
        return super(InfomaniakAdapter, view).handle_error(error, error_message)

    def _prepare_chat_request(
        self, messages, tools, tool_choice, json_schema, response_model
    ) -> _ChatRequestContext:
        context = super()._prepare_chat_request(
            messages, tools, tool_choice, json_schema, response_model
        )
        for message in context.normalized_messages.items:
            for part in getattr(message, "files", None) or ():
                if isinstance(part, DocumentPart):
                    raise LLMConfigError(
                        message="Infomaniak does not support PDF attachments."
                    )
                if isinstance(part, ImagePart) and part._is_url():
                    raise LLMConfigError(
                        message="Infomaniak does not support external image URLs."
                    )
        return context

    def _assemble_request_params(
        self,
        *,
        model: str,
        normalized_messages: Messages,
        use_responses_api: bool,
        max_tokens: Optional[int],
        temperature: float,
        top_p: float,
        reasoning_effort: Optional[str],
        tools: Optional[List[ToolSpec]],
        normalized_tool_choice: Optional[str],
        parallel_tool_calls: Optional[bool],
        previous_response,
        effective_schema,
        capture_reasoning: bool,
    ) -> dict[str, Any]:
        profile = self.model_spec
        limit = (
            profile.limits.max_output_tokens
            if profile and profile.limits
            else None
        )
        if max_tokens is not None:
            if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
                raise ValueError("max_tokens must be a positive integer or None.")
            if max_tokens <= 0:
                raise ValueError("max_tokens must be a positive integer or None.")
            if limit is not None and max_tokens > limit:
                raise ValueError(
                    f"max_tokens cannot exceed the model output limit of {limit}."
                )
        wire_model = (
            profile.provider_model if profile and profile.provider_model else model
        )
        return super()._assemble_request_params(
            model=wire_model,
            normalized_messages=normalized_messages,
            use_responses_api=False,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            tools=tools,
            normalized_tool_choice=normalized_tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=None,
            effective_schema=effective_schema,
            capture_reasoning=capture_reasoning,
        )

    def chat(
        self,
        messages,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        reasoning_level: Optional[str | int] = None,
        timeout_s: Optional[float] = None,
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Any = None,
        parallel_tool_calls: Optional[bool] = None,
        previous_response=None,
        json_schema: Optional[dict] = None,
        response_model: Optional[Any] = None,
        *,
        capture_reasoning: bool = False,
        product_id: int | str | None = None,
    ):
        view = self._request_view(product_id)
        return super(InfomaniakAdapter, view).chat(
            messages,
            max_tokens,
            temperature,
            top_p,
            reasoning_level,
            timeout_s,
            tools,
            tool_choice,
            parallel_tool_calls,
            previous_response,
            json_schema,
            response_model,
            capture_reasoning=capture_reasoning,
        )

    async def achat(
        self,
        messages,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        reasoning_level: Optional[str | int] = None,
        timeout_s: Optional[float] = None,
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Any = None,
        parallel_tool_calls: Optional[bool] = None,
        previous_response=None,
        json_schema: Optional[dict] = None,
        response_model: Optional[Any] = None,
        *,
        capture_reasoning: bool = False,
        product_id: int | str | None = None,
    ):
        view = self._request_view(product_id, asynchronous=True)
        return await super(InfomaniakAdapter, view).achat(
            messages,
            max_tokens,
            temperature,
            top_p,
            reasoning_level,
            timeout_s,
            tools,
            tool_choice,
            parallel_tool_calls,
            previous_response,
            json_schema,
            response_model,
            capture_reasoning=capture_reasoning,
        )

    def stream_chat(
        self,
        messages: List[Message] | Messages,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        reasoning_level: Optional[str | int] = None,
        timeout_s: Optional[float] = None,
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Any = None,
        parallel_tool_calls: Optional[bool] = None,
        previous_response: Optional[ChatResponse] = None,
        json_schema: Optional[dict] = None,
        response_model: Optional[Any] = None,
        on_delta: Optional[OnDelta] = None,
        on_tool_call: Optional[OnToolCall] = None,
        on_done: Optional[OnDone] = None,
        buffer_chars: Optional[int] = None,
        on_chunk: Optional[OnChunk] = None,
        *,
        capture_reasoning: bool = False,
        on_reasoning: Optional[OnReasoning] = None,
        product_id: int | str | None = None,
    ) -> Iterator[str]:
        view = self._request_view(product_id)
        return super(InfomaniakAdapter, view).stream_chat(
            messages,
            max_tokens,
            temperature,
            top_p,
            reasoning_level,
            timeout_s,
            tools,
            tool_choice,
            parallel_tool_calls,
            previous_response,
            json_schema,
            response_model,
            on_delta,
            on_tool_call,
            on_done,
            buffer_chars,
            on_chunk,
            capture_reasoning=capture_reasoning,
            on_reasoning=on_reasoning,
        )

    def astream_chat(
        self,
        messages: List[Message] | Messages,
        max_tokens: Optional[int] = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        reasoning_level: Optional[str | int] = None,
        timeout_s: Optional[float] = None,
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Any = None,
        parallel_tool_calls: Optional[bool] = None,
        previous_response: Optional[ChatResponse] = None,
        json_schema: Optional[dict] = None,
        response_model: Optional[Any] = None,
        on_delta: Optional[AsyncOnDelta] = None,
        on_tool_call: Optional[AsyncOnToolCall] = None,
        on_done: Optional[AsyncOnDone] = None,
        buffer_chars: Optional[int] = None,
        on_chunk: Optional[AsyncOnChunk] = None,
        *,
        capture_reasoning: bool = False,
        on_reasoning: Optional[AsyncOnReasoning] = None,
        product_id: int | str | None = None,
    ) -> AsyncIterator[str]:
        view = self._request_view(product_id, asynchronous=True)
        return super(InfomaniakAdapter, view).astream_chat(
            messages,
            max_tokens,
            temperature,
            top_p,
            reasoning_level,
            timeout_s,
            tools,
            tool_choice,
            parallel_tool_calls,
            previous_response,
            json_schema,
            response_model,
            on_delta,
            on_tool_call,
            on_done,
            buffer_chars,
            on_chunk,
            capture_reasoning=capture_reasoning,
            on_reasoning=on_reasoning,
        )
