# Anthropic-compatible Messages protocol details

[Back to the main README](README.md)

For setup and shared Messages usage, see the website's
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
callbacks and `on_done`. A failed, cancelled or early-closed stream does not
report successful completion. See the website's shared
[streaming guide](https://llm-api-adapter.dev/docs/streaming/) for lifecycle
and callback behavior.

## Custom error rules

Pass `error_rules` to select an application exception for a Messages gateway
error. Caller rules are checked in order before applicable built-in rules. This
example matches a provider code. Other HTTP 429 responses still use the
built-in rate-limit rule. Here `connection` is the keyword settings from the
website's setup example.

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

Use `http_statuses` for HTTP rejections, including stream-opening failures.
Use `codes` or `error_types` for recognized Messages stream error events. The
built-in policy maps `timeout_error` to `LLMAPITimeoutError` when an earlier
caller rule does not match. On a caught exception, `exc.provider_error` may
itself be `None`. When present, its safe scalar fields `http_status`, `code`
and `error_type` may individually be `None`. See the website's [error handling
guide](https://llm-api-adapter.dev/docs/error-handling/) for the common
exception classes.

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

Without a caller tariff, calculated costs and currency are unavailable. The
website's [compatible endpoint pricing examples](https://llm-api-adapter.dev/docs/compatible-endpoints/#caller-pricing)
show the basic `Pricing.from_dict` setup. Application JSON can store the same
`currency` and `pricing_tiers` fields. Dictionary rate fields are per million
tokens, while `PricingTier` constructor rates are per token. The inclusive
input count selects one tier for the whole request. Cache read and write
charges price their subsets of inclusive input, and they are not added again as
input tokens. A finite final tier must cover inclusive input. Missing or
contradictory required usage details or rates leave affected costs unknown. A
total requires every incurred token component to be priced. Rates are not
guessed or extrapolated. These are caller estimates, not provider invoices.
