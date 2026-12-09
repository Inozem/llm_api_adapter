"""Shared execution entry points for OpenAI-compatible adapters."""

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator, List, Optional

from ...base_adapter import (
    AsyncOnChunk,
    AsyncOnDelta,
    AsyncOnDone,
    AsyncOnReasoning,
    AsyncOnToolCall,
    OnChunk,
    OnDelta,
    OnDone,
    OnReasoning,
    OnToolCall,
)
from ....errors.llm_api_error import LLMAPIError
from ....models.messages.chat_message import Message, Messages
from ....models.responses.chat_response import ChatResponse
from ....models.tools import ToolSpec
from ....llms.openai_compatible.async_client import OpenAICompatibleAsyncClient
from ....llms.openai_compatible.sync_client import (
    OpenAICompatibleSyncClient,
    _OpenAIGenerationRequest,
)


# Keep these identities stable so tests, integrations, and optional packages that
# replace or override the adapter-facing methods retain their established seam.
_BASE_SYNC_COMPLETE = OpenAICompatibleSyncClient.complete
_BASE_SYNC_STREAM = OpenAICompatibleSyncClient.stream
_BASE_ASYNC_COMPLETE = OpenAICompatibleAsyncClient.complete
_BASE_ASYNC_STREAM = OpenAICompatibleAsyncClient.stream
_BASE_SYNC_GENERATE = OpenAICompatibleSyncClient._generate
_BASE_SYNC_GENERATE_STREAM = OpenAICompatibleSyncClient._generate_stream
_BASE_ASYNC_GENERATE = OpenAICompatibleAsyncClient._generate
_BASE_ASYNC_GENERATE_STREAM = OpenAICompatibleAsyncClient._generate_stream


def _route_operation(
    client: Any,
    method_name: str,
    base_method: Any,
    use_responses_api: bool,
) -> Any:
    """Bind the selected protocol only for the original built-in dispatcher."""
    operation = getattr(client, method_name)
    if (
        getattr(operation, "__func__", None) is base_method
        and getattr(operation, "__self__", None) is client
    ):
        if method_name == "stream":
            return (
                client.stream_responses
                if use_responses_api
                else client.stream_chat_completion
            )
        return client.responses if use_responses_api else client.chat_completion
    return operation


def _supports_shared_generate(client: Any, method_name: str, base_method: Any) -> bool:
    """Use the shared request wrapper only on clients that inherit its contract."""
    method = getattr(client, method_name, None)
    return (
        getattr(method, "__func__", None) is base_method
        and getattr(method, "__self__", None) is client
    )


class _OpenAIExecutionMixin:
    """Own common OpenAI-compatible execution while delegating policy hooks."""

    def chat(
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
        *,
        capture_reasoning: bool = False,
    ) -> ChatResponse:
        temperature, top_p = self._validate_sampling_parameters(
            temperature,
            top_p,
        )
        request_context = self._prepare_chat_request(
            messages,
            tools,
            tool_choice,
            json_schema,
            response_model,
        )
        effective_schema = request_context.effective_schema
        normalized_tool_choice = request_context.normalized_tool_choice

        try:
            client = self._create_sync_client()
            normalized_messages = request_context.normalized_messages
            use_responses_api = client._should_use_responses_api(self.model)
            params = self._build_chat_params(
                normalized_messages=normalized_messages,
                use_responses_api=use_responses_api,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                reasoning_level=reasoning_level,
                tools=tools,
                normalized_tool_choice=normalized_tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                previous_response=previous_response,
                effective_schema=effective_schema,
                capture_reasoning=capture_reasoning,
            )
            dispatch = _route_operation(
                client,
                "complete",
                _BASE_SYNC_COMPLETE,
                use_responses_api,
            )
            if _supports_shared_generate(client, "_generate", _BASE_SYNC_GENERATE):
                request = _OpenAIGenerationRequest(
                    operation=dispatch,
                    timeout=timeout_s,
                    kwargs=params,
                )
                response = client._generate(request)
            else:
                response = dispatch(timeout=timeout_s, **params)
            chat_response = self._parse_chat_response(
                response,
                use_responses_api=use_responses_api,
                capture_reasoning=capture_reasoning,
            )
            return self._finalize_chat_response(
                chat_response,
                effective_schema=effective_schema,
                response_model=response_model,
            )

        except LLMAPIError as e:
            self.handle_error(e)
        except Exception as e:
            error_message = getattr(e, "text", None) or str(e)
            self.handle_error(error=e, error_message=error_message)

    async def achat(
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
        *,
        capture_reasoning: bool = False,
    ) -> ChatResponse:
        temperature, top_p = self._validate_sampling_parameters(
            temperature,
            top_p,
        )
        request_context = self._prepare_chat_request(
            messages,
            tools,
            tool_choice,
            json_schema,
            response_model,
        )
        effective_schema = request_context.effective_schema
        normalized_tool_choice = request_context.normalized_tool_choice

        try:
            client = self._create_async_client()
            normalized_messages = request_context.normalized_messages
            use_responses_api = client._should_use_responses_api(self.model)
            params = self._build_chat_params(
                normalized_messages=normalized_messages,
                use_responses_api=use_responses_api,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                reasoning_level=reasoning_level,
                tools=tools,
                normalized_tool_choice=normalized_tool_choice,
                parallel_tool_calls=parallel_tool_calls,
                previous_response=previous_response,
                effective_schema=effective_schema,
                capture_reasoning=capture_reasoning,
            )
            dispatch = _route_operation(
                client,
                "complete",
                _BASE_ASYNC_COMPLETE,
                use_responses_api,
            )
            if _supports_shared_generate(client, "_generate", _BASE_ASYNC_GENERATE):
                request = _OpenAIGenerationRequest(
                    operation=dispatch,
                    timeout=timeout_s,
                    kwargs=params,
                )
                response = await client._generate(request)
            else:
                response = await dispatch(timeout=timeout_s, **params)
            chat_response = self._parse_chat_response(
                response,
                use_responses_api=use_responses_api,
                capture_reasoning=capture_reasoning,
            )
            return self._finalize_chat_response(
                chat_response,
                effective_schema=effective_schema,
                response_model=response_model,
            )

        except LLMAPIError as e:
            self.handle_error(e)
        except Exception as e:
            error_message = getattr(e, "text", None) or str(e)
            self.handle_error(error=e, error_message=error_message)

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
    ) -> Iterator[str]:
        temperature, top_p = self._validate_sampling_parameters(
            temperature,
            top_p,
        )
        request_context = self._prepare_chat_request(
            messages,
            tools,
            tool_choice,
            json_schema,
            response_model,
        )
        effective_schema = request_context.effective_schema
        normalized_tool_choice = request_context.normalized_tool_choice
        client = self._create_sync_client()
        normalized_messages = request_context.normalized_messages
        use_responses_api = client._should_use_responses_api(self.model)
        params = self._build_stream_params(
            normalized_messages=normalized_messages,
            use_responses_api=use_responses_api,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_level=reasoning_level,
            tools=tools,
            normalized_tool_choice=normalized_tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=previous_response,
            effective_schema=effective_schema,
            capture_reasoning=capture_reasoning,
        )
        dispatch = _route_operation(
            client,
            "stream",
            _BASE_SYNC_STREAM,
            use_responses_api,
        )
        if _supports_shared_generate(
            client, "_generate_stream", _BASE_SYNC_GENERATE_STREAM
        ):
            request = _OpenAIGenerationRequest(
                operation=dispatch,
                timeout=timeout_s,
                kwargs=params,
            )
            events = client._generate_stream(request)
        else:
            events = dispatch(timeout=timeout_s, **params)
        if use_responses_api:
            yield from self._consume_responses_stream(
                events,
                effective_schema,
                response_model,
                on_delta,
                on_tool_call,
                on_done,
                buffer_chars,
                on_chunk,
                capture_reasoning,
                on_reasoning,
            )
            return
        yield from self._consume_chat_completions_stream(
            events,
            effective_schema,
            response_model,
            on_delta,
            on_tool_call,
            on_done,
            buffer_chars,
            on_chunk,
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
    ) -> AsyncIterator[str]:
        return self._astream_chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_level=reasoning_level,
            timeout_s=timeout_s,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=previous_response,
            json_schema=json_schema,
            response_model=response_model,
            on_delta=on_delta,
            on_tool_call=on_tool_call,
            on_done=on_done,
            buffer_chars=buffer_chars,
            on_chunk=on_chunk,
            capture_reasoning=capture_reasoning,
            on_reasoning=on_reasoning,
        )

    async def _astream_chat(
        self,
        messages: List[Message] | Messages,
        max_tokens: Optional[int],
        temperature: float,
        top_p: float,
        reasoning_level: Optional[str | int],
        timeout_s: Optional[float],
        tools: Optional[List[ToolSpec]],
        tool_choice: Any,
        parallel_tool_calls: Optional[bool],
        previous_response: Optional[ChatResponse],
        json_schema: Optional[dict],
        response_model: Optional[Any],
        on_delta: Optional[AsyncOnDelta],
        on_tool_call: Optional[AsyncOnToolCall],
        on_done: Optional[AsyncOnDone],
        buffer_chars: Optional[int],
        on_chunk: Optional[AsyncOnChunk],
        *,
        capture_reasoning: bool,
        on_reasoning: Optional[AsyncOnReasoning],
    ) -> AsyncIterator[str]:
        temperature, top_p = self._validate_sampling_parameters(
            temperature,
            top_p,
        )
        request_context = self._prepare_chat_request(
            messages,
            tools,
            tool_choice,
            json_schema,
            response_model,
        )
        effective_schema = request_context.effective_schema
        normalized_tool_choice = request_context.normalized_tool_choice
        client = self._create_async_client()
        normalized_messages = request_context.normalized_messages
        use_responses_api = client._should_use_responses_api(self.model)
        params = self._build_stream_params(
            normalized_messages=normalized_messages,
            use_responses_api=use_responses_api,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_level=reasoning_level,
            tools=tools,
            normalized_tool_choice=normalized_tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            previous_response=previous_response,
            effective_schema=effective_schema,
            capture_reasoning=capture_reasoning,
        )
        dispatch = _route_operation(
            client,
            "stream",
            _BASE_ASYNC_STREAM,
            use_responses_api,
        )
        if _supports_shared_generate(
            client, "_generate_stream", _BASE_ASYNC_GENERATE_STREAM
        ):
            request = _OpenAIGenerationRequest(
                operation=dispatch,
                timeout=timeout_s,
                kwargs=params,
            )
            events = client._generate_stream(request)
        else:
            events = dispatch(timeout=timeout_s, **params)
        async with self._closing_async_source(events):
            if use_responses_api:
                async for text in self._consume_responses_stream_async(
                    events,
                    effective_schema,
                    response_model,
                    on_delta,
                    on_tool_call,
                    on_done,
                    buffer_chars,
                    on_chunk,
                    capture_reasoning,
                    on_reasoning,
                ):
                    yield text
                return
            async for text in self._consume_chat_completions_stream_async(
                events,
                effective_schema,
                response_model,
                on_delta,
                on_tool_call,
                on_done,
                buffer_chars,
                on_chunk,
            ):
                yield text
