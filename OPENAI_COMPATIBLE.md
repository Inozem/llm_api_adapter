# OpenAI-compatible protocol details

[Back to the main README](README.md)

For setup and shared Chat Completions and Responses usage, see the website's
[compatible endpoints guide](https://llm-api-adapter.dev/docs/compatible-endpoints/).

## Conversation history

Responses requests set `store=false` and send the complete caller-supplied
history. Append assistant calls and matching tool results yourself.
`previous_response` is accepted but ignored: no `previous_response_id`,
conversation state or opaque replay is sent, and the SDK does not filter the
history you provide.

## Custom error rules

Pass `error_rules` to select an application exception for a compatible
provider failure. Caller rules are checked in order before the applicable
built-in rules. This rule matches HTTP 409 for either Chat Completions or
Responses. An HTTP 400 still follows the built-in policy:

```python
from llm_api_adapter.errors import LLMAPIClientError
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


class GatewayConflictError(LLMAPIClientError):
    pass


adapter = UniversalLLMAPIAdapter(
    **connection,
    error_rules=[GatewayConflictError.rule(http_statuses=[409])],
)
```

Here `connection` is the keyword settings from the website's setup example.

Rules can instead match provider `codes` or `error_types`. This is useful for a
Responses failure reported in a valid `response.failed` event, which has no
HTTP error status. On a caught exception, `exc.provider_error` may itself be
`None`. When present, its safe scalar fields `http_status`, `code` and
`error_type` may individually be `None`. See the website's [error handling guide](https://llm-api-adapter.dev/docs/error-handling/)
for the common exception classes.

## Compatible usage and caller tariffs

Without a caller tariff, calculated costs and currency are unavailable even
when usage is reported. Chat usage reads `prompt_tokens` and
`completion_tokens`, while Responses reads `input_tokens` and `output_tokens`.
Valid counters are retained independently: missing values stay `None`, zero
stays `0`, and missing counters or totals are not inferred.

The website's [compatible endpoint pricing examples](https://llm-api-adapter.dev/docs/compatible-endpoints/#caller-pricing)
show the basic `Pricing.from_dict` setup. For compatible endpoints, application
JSON can store the same `currency` and `pricing_tiers` fields. Dictionary rate
fields, including cache rates, are per million tokens. `PricingTier` constructor
rates are per token. The inclusive input count selects one tier for the whole
request. A finite last tier that does not cover that count leaves costs and
currency unavailable, including output cost. Cache reads and writes are
subsets of inclusive input, not extra input tokens, and Chat reads them only from
`prompt_tokens_details` and Responses only from `input_tokens_details`.

Missing or contradictory usage details or required rates leave the affected
cost unknown. A total is available only when every incurred token component
can be priced. Do not infer missing counts or extrapolate rates. These are
caller estimates, not provider invoices.

## Stream completion

Chat Completions succeeds after a valid final choice supplies a nonempty
`finish_reason` and does not require `[DONE]`. Responses finalizes only after a
valid `response.completed` or `response.incomplete` event with a matching
terminal envelope. EOF before terminal evidence is a truncated stream. The
Chat `[DONE]` marker only ends event delivery. By itself it does not prove that
a choice finished. Failure, cancellation or early close skips `on_done`.
Shared lifecycle and callback behavior is in the
website's [streaming guide](https://llm-api-adapter.dev/docs/streaming/).
