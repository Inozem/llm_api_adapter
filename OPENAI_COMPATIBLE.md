# OpenAI-compatible protocol details

[Back to the main README](README.md)

For setup and shared usage, see the website's
[compatible endpoints guide](https://llm-api-adapter.dev/docs/compatible-endpoints/).

## Conversation history

Responses requests set `store=false` and send the complete caller-supplied
history. Append assistant calls and matching tool results yourself.
`previous_response` is accepted but ignored: no `previous_response_id`,
conversation state or opaque replay is sent, and the SDK does not filter the
history you provide.

## Custom error rules

The website's [custom error rules guide](https://llm-api-adapter.dev/docs/compatible-endpoints/#custom-error-rules)
covers setup, matching fields, precedence and the HTTP 409 example. For a
Responses failure reported in a valid `response.failed` event, match its
provider `code` or `error_type`. This event has no HTTP error status. Common
exception classes and nullable provider error fields are covered by the
[error handling guide](https://llm-api-adapter.dev/docs/error-handling/).

## Compatible usage and caller tariffs

Chat usage reads `prompt_tokens` and `completion_tokens`, while Responses reads
`input_tokens` and `output_tokens`. Chat cache counts come from
`prompt_tokens_details` and Responses cache counts come from
`input_tokens_details`.
Valid counters are retained independently: missing values stay `None`, zero
stays `0`, and missing counters or totals are not inferred. General usage and
cost semantics are in the website's [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).

### Shared caller tariffs

Without a caller tariff, calculated costs and currency are unavailable.
The website's [compatible endpoint pricing examples](https://llm-api-adapter.dev/docs/compatible-endpoints/#caller-pricing)
show the basic `Pricing.from_dict` setup. Application JSON can store the same
`currency` and `pricing_tiers` fields. Dictionary rate fields, including cache
rates, are per million tokens. `PricingTier` constructor rates are per token.
The inclusive input count selects one tier for the whole request. A finite last
tier that does not cover that count leaves costs and currency unavailable,
including output cost. Cache reads and writes are subsets of inclusive input,
not extra input tokens.

Missing or contradictory usage details or required rates leave the affected
cost unknown. A total is available only when every incurred token component
can be priced. Do not infer missing counts or extrapolate rates. These are
caller estimates, not provider invoices.

## Stream completion

Chat Completions succeeds when a valid final choice supplies a nonempty
`finish_reason`, without requiring `[DONE]`.
Responses finalizes only after a valid `response.completed` or
`response.incomplete` event with a matching terminal envelope. EOF before
terminal evidence indicates a truncated stream. See the website's [streaming guide](https://llm-api-adapter.dev/docs/streaming/)
for shared lifecycle and callback behavior.
