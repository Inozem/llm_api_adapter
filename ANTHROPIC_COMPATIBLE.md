# Anthropic-compatible Messages protocol details

[Back to the main README](README.md)

For setup and shared usage, see the website's
[compatible endpoints guide](https://llm-api-adapter.dev/docs/compatible-endpoints/).

## Conversation history

Send the full conversation history on each request, including assistant tool
calls and their matching tool results. `previous_response` is accepted but
ignored. The adapter does not replay server-side state or filter the history
you provide.

## Streaming and completion

Messages succeeds only with a valid assistant message start, closed content
blocks with complete and valid tool arguments, a valid nonempty `stop_reason`,
and `message_stop`. EOF or `[DONE]` alone is not terminal evidence. On success,
pending text is flushed before completed tool
callbacks and `on_done`. See the website's [streaming guide](https://llm-api-adapter.dev/docs/streaming/)
for shared lifecycle behavior.

## Custom error rules

The website's [custom error rules guide](https://llm-api-adapter.dev/docs/compatible-endpoints/#custom-error-rules)
covers setup, matching fields and precedence. This example matches a provider
code. Other HTTP 429 responses still use the built-in rate-limit rule. Here
`connection` is the keyword settings from the setup guide.

```python
from llm_api_adapter.errors import LLMAPIRateLimitError
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


class WorkspaceQuotaError(LLMAPIRateLimitError):
    pass


adapter = UniversalLLMAPIAdapter(
    **connection,
    error_rules=[WorkspaceQuotaError.rule(codes=["workspace_quota_exceeded"])],
)
```

Messages stream error events can be matched by `codes` or `error_types`. HTTP
rejections, including stream-opening failures, can be matched by
`http_statuses`. The built-in policy maps `timeout_error` to
`LLMAPITimeoutError` when no earlier caller rule matches. See the website's
[error handling guide](https://llm-api-adapter.dev/docs/error-handling/) for
common exception classes and nullable provider error fields.

## Usage and caller tariffs

Usage counters are accepted only as valid nonnegative integers. Wire
`input_tokens` is ordinary input, and `cache_read_input_tokens` maps to
`Usage.cached_tokens` and `cache_creation_input_tokens` maps to
`Usage.cache_write_tokens`. Inclusive `Usage.input_tokens` is formed only when
all three counts are valid, and equals their sum. The alternate
`prompt_tokens_details.cached_tokens` read alias is counted once. If aliases
conflict, reads are unknown. Output is independent, and total usage requires
known inclusive input and output. Streaming usage follows the same rules when
updates are merged.

For shared caller tariff units, tier selection, and unknown cost behavior, see
[Shared caller tariffs](OPENAI_COMPATIBLE.md#shared-caller-tariffs).
