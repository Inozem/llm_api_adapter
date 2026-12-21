"""Infomaniak's product-scoped native Chat Completions adapter."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from collections.abc import Mapping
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
from llm_api_adapter.adapters.streaming import StreamReasoningCollector
from llm_api_adapter.errors import LLMAPIAuthorizationError, LLMConfigError
from llm_api_adapter.errors.llm_api_error import ToolChoiceError
from llm_api_adapter.llms.transports import _cleanup_preserving_primary
from llm_api_adapter.models.messages.chat_message import Message, Messages
from llm_api_adapter.models.responses.chat_response import ChatResponse
from llm_api_adapter.models.tools import ToolSpec

from .clients import (
    InfomaniakAsyncClient,
    InfomaniakSyncClient,
)
from .attachments import validate_attachments
from .usage import clear_inconsistent_total, has_missing_cache_read
from .registry import _model_parallel_tool_calls_allowed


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
    _reasoning_collector: StreamReasoningCollector | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _reasoning_callback: OnReasoning | AsyncOnReasoning | None = field(
        default=None, init=False, repr=False, compare=False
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
        validate_attachments(context.normalized_messages, self.model_spec)
        return context

    def _parse_chat_response(
        self, response, *, use_responses_api, capture_reasoning
    ):
        result = super()._parse_chat_response(
            response,
            use_responses_api=use_responses_api,
            capture_reasoning=capture_reasoning,
        )
        if (
            capture_reasoning
            and self.model_spec
            and self.model_spec.reasoning_capability
            and not use_responses_api
        ):
            choices = response.get("choices")
            message = (
                choices[0].get("message")
                if isinstance(choices, list)
                and choices
                and isinstance(choices[0], Mapping)
                else None
            )
            reasoning = message.get("reasoning") if isinstance(message, Mapping) else None
            if isinstance(reasoning, str) and reasoning.strip():
                collector = self._create_reasoning_collector()
                event = collector.add(reasoning, kind="content")
                if event is not None:
                    result.reasoning_events.append(event)
        return result

    @classmethod
    def _normalize_stream_usage(cls, raw_usage, *, input_field, output_field):
        usage = super()._normalize_stream_usage(
            raw_usage, input_field=input_field, output_field=output_field
        )
        clear_inconsistent_total(usage)
        return usage

    def _apply_response_pricing(self, chat_response: ChatResponse) -> None:
        usage = chat_response.usage
        inconsistent_total = clear_inconsistent_total(usage)
        super()._apply_response_pricing(chat_response)
        if inconsistent_total:
            chat_response.cost_total = None
        if self.model_spec is not None and has_missing_cache_read(usage):
            chat_response.cost_input = None
            chat_response.cost_total = None

    def _reasoning_fragments(self, event) -> tuple[str, ...]:
        self._validate_capture_event(event)
        payload = getattr(event, "data", None)
        choices = payload.get("choices") if isinstance(payload, Mapping) else None
        if not isinstance(choices, list):
            return ()
        fragments = []
        for choice in choices:
            if not isinstance(choice, Mapping) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta")
            text = delta.get("reasoning") if isinstance(delta, Mapping) else None
            if isinstance(text, str) and text:
                fragments.append(text)
        return tuple(fragments)

    def _validate_capture_event(self, event) -> None:
        # Capture must not observe malformed deltas before the shared parser rejects them.
        self._validate_chat_completions_stream_event(event)

    def _record_infomaniak_reasoning(self, event) -> None:
        if self._reasoning_collector is None:
            return
        for text in self._reasoning_fragments(event):
            item = self._reasoning_collector.add(text, kind="content")
            if item is not None and self._reasoning_callback is not None:
                self._reasoning_callback(item)

    async def _record_infomaniak_reasoning_async(self, event) -> None:
        if self._reasoning_collector is None:
            return
        for text in self._reasoning_fragments(event):
            item = self._reasoning_collector.add(text, kind="content")
            if item is not None and self._reasoning_callback is not None:
                await self._invoke_async_callback(self._reasoning_callback, item)

    def _iter_provider_stream_events(self, events):
        inherited = super()._iter_provider_stream_events(events)
        with _cleanup_preserving_primary(inherited.close):
            for event in inherited:
                self._record_infomaniak_reasoning(event)
                yield event

    async def _aiter_provider_stream_events(self, events):
        inherited = super()._aiter_provider_stream_events(events)
        async with self._closing_async_source(inherited):
            async for event in inherited:
                await self._record_infomaniak_reasoning_async(event)
                yield event

    def _finalize_stream_response(
        self,
        chat_response,
        *,
        reasoning_collector=None,
        effective_schema,
        response_model,
    ):
        return super()._finalize_stream_response(
            chat_response,
            reasoning_collector=self._reasoning_collector or reasoning_collector,
            effective_schema=effective_schema,
            response_model=response_model,
        )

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
        allowed_modes = (
            profile.request_rules.allowed_tool_choice_modes
            if profile is not None
            else None
        )
        if allowed_modes is not None:
            if tools or normalized_tool_choice is not None:
                choice = normalized_tool_choice or "auto"
                mode = choice if choice in {"auto", "none", "any"} else "tool"
                if mode not in allowed_modes:
                    raise ToolChoiceError(
                        detail=(
                            f"Model {model!r} does not support tool_choice mode "
                            f"{mode!r}; allowed modes: {', '.join(sorted(allowed_modes))}."
                        ),
                    )
        parallel_allowed = (
            _model_parallel_tool_calls_allowed(profile.name)
            if profile is not None
            else None
        )
        if parallel_allowed is False and parallel_tool_calls is True:
            raise NotImplementedError(
                f"Model {model!r} does not support parallel tool calls."
            )
        if parallel_allowed is False and tools and parallel_tool_calls is None:
            parallel_tool_calls = False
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
        if (
            capture_reasoning
            and view.model_spec
            and view.model_spec.reasoning_capability
        ):
            view._reasoning_collector = self._create_reasoning_collector()
            view._reasoning_callback = on_reasoning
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
        if (
            capture_reasoning
            and view.model_spec
            and view.model_spec.reasoning_capability
        ):
            view._reasoning_collector = self._create_reasoning_collector()
            view._reasoning_callback = on_reasoning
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
