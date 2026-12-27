# llm-api-adapter Living Architecture

**Scope**: Stable architecture and dependency boundaries for the current public SDK contract.

**Normative baseline**: The canonical provider-neutral baseline is maintained in `.specify/memory/constitution.md`. This living architecture records implementation boundaries only.

**Source precedence**: The constitution defines the normative provider-neutral baseline. Registry
data owns verified exact-model facts, while code and tests implement and evidence the contract.
This artifact records durable design boundaries only.

## Architectural Purpose

The project provides one application-facing LLM contract while keeping organization-specific
protocols, model behavior, and optional dependencies outside that shared boundary. Its design
allows an application to select an organization and model without taking a direct dependency on
that organization's SDK or wire format.

## Component Boundaries

```text
Application
    |
UniversalLLMAPIAdapter
    |
Service-provider registry and optional organization-plugin discovery
    |
Organization adapter (common contract validation and normalization)
    |
Organization client / transport (HTTP and streaming protocol)
    |
Organization API
```

### Public facade

`UniversalLLMAPIAdapter` is the single routing facade. It validates caller selection, defaults a
first-party service provider to the organization name, resolves a registered adapter, and delegates
the public request methods. It does not own organization payload rules or protocol behavior.

The existing seven-field constructor prefix remains `organization`, `model`, `api_key`,
`transport`, `service_provider`, `base_url`, `api_variant`. Non-`None` compatible-only settings
for native organizations fail configuration before I/O; native factory arguments and
registry-based API selection remain unchanged. Supported explicit low-level native client
endpoint/version settings remain native client policy, outside the facade's root selection.

OpenAI-compatible connections retain an explicit valid API root and matching service provider,
with `api_variant="chat_completions"` or `"responses"`; omission or `None` selects Chat Completions.
The approved Anthropic-compatible connection uses `organization=service_provider="anthropic_compatible"`,
requires an explicit root before `/messages`, preserves API-version/proxy prefixes and has fixed
Messages selection. Only omission/`None` is valid for its `api_variant`; a non-`None` selector
remains exclusive to OpenAI-compatible mode. Both modes default a matching service provider and
reject an explicit mismatch before discovery/I/O. No facade pricing/version field, endpoint
discovery or protocol fallback is added.

### Shared adapter contract

`LLMAdapterBase` owns cross-organization validation and lifecycle behavior: message
normalization, tool validation and selection normalization, structured-output preparation,
reasoning resolution, stream buffering and completion, response finalization, and standard
pricing finalization. Shared behavior belongs here only when it is observable as a common
contract for the supported organizations.

`LLMAdapterBase` creates each stream's common state using the [adapter stream helpers](../../src/llm_api_adapter/adapters/streaming.py).
These helpers buffer visible text, track reported usage, and collect reasoning when capture
is enabled. Protocol and provider adapters interpret decoded events and supply any extra
response state. Clients and transports own HTTP sources and SSE framing.

#### Adapter capability modules

The adapter coordinates validation, request assembly and client dispatch for `chat`, `achat`,
`stream_chat` and `astream_chat`. A provider inherits the protocol implementation when its wire
format and model policy agree. Give independently owned behavior a module beside its adapter
or inside the protocol directory. Keep a short field assignment or preflight rejection at the
point where it affects the request. For example, Z.ai rejects structured output during request
preparation and continues to use the shared Chat Completions tool format. [Z.ai adapter](../../packages/organizations/zai/src/llm_api_adapter_zai/adapter.py)

| Module | Responsibility and extension point |
| --- | --- |
| `streaming.py` | Consume decoded events, update one invocation's state and assemble the final response. Keep callback order and await async callbacks. A native adapter can override event validation or finalization and reuse the protocol loop. [Responses loop](../../src/llm_api_adapter/adapters/openai_compatible/responses/streaming.py) |
| `tools.py` | Map validated definitions and normalized choices with `build_tools` and `build_tool_choice`. Apply model-specific restrictions before mapping. [Chat Completions](../../src/llm_api_adapter/adapters/openai_compatible/chat_completions/tools.py) · [Messages](../../src/llm_api_adapter/adapters/anthropic_compatible/tools.py) |
| `structured_output.py` | Build the fields the request assembler merges with `build_structured_output_fields`. Reuse portable schema validation and keep wire conversion with the selected protocol. [Responses](../../src/llm_api_adapter/adapters/openai_compatible/responses/structured_output.py) · [Gemini](../../src/llm_api_adapter/adapters/google/structured_output.py) |
| `attachments.py` | Group local document and image checks, preparation and association of resource results with message parts. Routes that already support the input through a message serializer call it directly. Clients execute upload or OCR requests. [Message serializers](../../src/llm_api_adapter/models/messages/chat_message.py) · [Mistral preparation](../../packages/organizations/mistral/src/llm_api_adapter_mistral/attachments.py) |
| `reasoning.py` | Translate registry-resolved values to request fields. `resolve_reasoning_effort` returns a value, `apply_reasoning_options` updates a payload, and Gemini's `build_thinking_config` returns a configuration for the assembler. [OpenAI Compatible](../../src/llm_api_adapter/adapters/openai_compatible/common/reasoning.py) · [Claude](../../src/llm_api_adapter/adapters/anthropic/reasoning.py) · [Gemini](../../src/llm_api_adapter/adapters/google/reasoning.py) |

Chat Completions and Responses each own their tool, schema and stream formats. They share request
assembly and generic reasoning policy in `openai_compatible/common/`. Claude and Qwen reuse the
Messages builder and its block-processing hooks. Gemini assembles GenerateContent requests in its
own adapter. Route-specific builders call active overrides on the adapter instance. [OpenAI dispatch](../../src/llm_api_adapter/adapters/openai_compatible/common/payloads.py) · [Messages execution](../../src/llm_api_adapter/adapters/anthropic_compatible/execution.py) · [Gemini payloads](../../src/llm_api_adapter/adapters/google/payloads.py)

Use functions for stateless transformations. Keep a class when it owns state across events,
carries related results such as rewritten messages and OCR receipts, or supplies an override
used by the execution path. Keep equivalent operations aligned in name, argument order,
defaults and keyword-only arguments. Where a provider needs different inputs or returns a
different result, express that difference in the function signature. Usage and pricing retain
their existing owners. [Usage and cost boundary](#usage-and-cost-boundary)

### Compatible connection utilities

The [Compatible Foundation Evolution Boundary](constitution.md#compatible-foundation-evolution-boundary)
requires an officially documented upstream API or protocol change for Core compatible implementation
work. A scoped exception requires explicit, time-bounded constitutional authorization and
reviewed compatibility evidence. Onboarding or migrating a provider/model uses existing Core
interfaces without changing the shared adapters, clients, protocol helpers, validators,
transports or public types to accommodate it. Native differences and any thin compatibility
bindings belong to the owning adapter/client or optional organization package. A seemingly neutral hook or missing-field fix motivated by that integration
does not change this ownership. Plans must expose package-local limitations rather than silently
widening Core scope or weakening compatibility evidence.

Compatible modes share URL validation, safe diagnostics and caller-tariff validation in
`adapters/compatible_connection.py`, reusing existing pricing types. Protocol selection and
resource paths belong to each protocol integration; these utilities perform no model lookup.

### Organization adapters and clients

Organization adapters transform the shared request and response models to and from an
organization's supported behavior. Organization clients and transports own endpoint interaction,
HTTP/SSE resource handling, raw event consumption, and translation of raw failures to public error
categories. They must not leak raw provider events or payload objects through the common API.

The adapter delegates to `_create_sync_client(...)` or `_create_async_client(...)`
on the provider's client class. The client-side factory creates or reuses the
native client. Any private request binding stays in the client layer. The
adapter depends on the client class and the contract of the returned object.

The factory result implements both `_generate(request)` and
`_generate_stream(request)` from [LLMClientBase](../../src/llm_api_adapter/llms/base_client.py).
The provider or protocol owns the request format. In sync mode, generation
returns the completed result and streaming returns an iterator. In async mode,
the adapter awaits generation and consumes the async iterator returned by
streaming. The adapter passes one explicit argument named `request` to either
method. Replacement factories implement the same contract. Direct client
callers use the public methods for their provider, including ancillary operations.

#### Provider error policies

[ErrorRules](../../src/llm_api_adapter/llms/error_mapping.py) defines
`LLMAPIClientError` as the default fallback. Start with the `LLMAdapterBase`
policy and put a built-in rule there only when its conditions and priority apply
across supported providers. Compatible adapters add rules for their protocol.
Provider adapters add their own rules to the applicable base or Compatible
policy. Use `.extend(..., built_in=True)` for these built-in additions.

The facade validates caller rules and extends the connection policy with
caller precedence, the default mode of `.extend(...)`. The lookup order is
caller rules, provider rules, Compatible rules, and base rules. The first
match wins. If none matches, the policy uses its configured fallback.

An adapter may construct its `ErrorRules` directly when extending a parent
policy would require filtering inherited rules or adding overrides solely to
cancel them. Reuse applicable rule objects and retain the provider's required
precedence. Apply caller rules to the resulting policy in the same way.

The adapter owns the compiled connection policy and passes the same object
to both clients through its sync and async factories. The client normalizes
HTTP failures (including stream-open rejections), recognized SSE errors, and
applicable terminal failures before calling `ErrorRules.select(...)`. It
matches caller rules against the original code and named type independently.

The client uses the credentials bound to the request to redact diagnostic
fields before attaching `ProviderError`. The generic HTTP transport fallback
uses a separate precompiled status-only policy when the caller supplies no
handler. The adapter retains its local validation and propagates the
client-selected exception at the established public operation or stream
boundary.

#### Client layout and stream lifecycle

Keep client pairs in `sync_client.py` and `async_client.py`. Reuse the matching
execution class from the protocol family. Client class names retain the provider
or protocol prefix and the `SyncClient` or `AsyncClient` role. Order local
definitions from initialization, configuration and representation through
completed, streaming and ancillary entry points, then request preparation,
transport execution and errors. Keep inherited methods at their owner.

Equivalent internal methods use matching argument names, order, requiredness and defaults.
Use `_request_data` for route and payload preparation, `_create_transport_request`
for transport request assembly and `_stream_request` for stream execution where
the client owns those roles. Keep request bindings and views alongside their
clients. The sync and async request views bind operation-specific credentials,
headers or handlers while reusing the appropriate transport.

A direct client stream binds its route, authentication headers, payload and
timeout before returning the iterator. Local request-preparation errors can
surface at that call. Later changes to inputs or configuration belong to a new
iterator. HTTP opens on first read and supported late transport hooks resolve
at their established boundaries. Closing an unread stream issues no HTTP request.
The execution layer releases an opened source on completion, early close,
failure or async cancellation. Facade streams retain their existing preparation
timing. Native uploads or OCR may supply derived request fields when they finish.

#### OpenAI foundation

OpenAI Compatible dispatches both operations directly on the factory result.
The selected Chat Completions or Responses route drives request preparation,
execution and response parsing.

`OpenAIAdapter` directly inherits the concrete `OpenAICompatibleAdapter`. Its five request/stream
execution methods and shared payload assembly are inherited from that protocol parent. Small
native policy overrides retain registry initialization, verified model behavior, reasoning,
continuation, usage, pricing, errors and historical stream completion. The native constructor
keeps its existing fields; compatible-only connection settings remain class-level defaults in
the native subclass and do not enter its constructor or dataclass comparison.

Shared OpenAI adapter execution asks the client to select the API once after SDK request
validation. That selection drives parameter assembly, generation dispatch and response parsing.
For completed calls, the adapter binds the selected API-specific operation. For streams, it
passes the selected API, timeout and call arguments, and the client resolves the stream method.
Adapters using a fixed provider route can pass the timeout and arguments alone. Provider
bindings and client overrides receive the prepared parameters through their established
`complete()` and `stream()` methods.
[OpenAI execution mixin](../../src/llm_api_adapter/adapters/openai_compatible/common/adapter.py)

OpenAI adapter payload assembly shares the common request fields between completed and
streaming calls. Protocol-specific builders own the message and tool formats. Native hooks
own reasoning, continuation and schema policy. The compatible adapter loads its neutral
protocol components directly.
[OpenAI payload mixin](../../src/llm_api_adapter/adapters/openai_compatible/common/payloads.py)

Native OpenAI and compatible mode share the low-level sync/async JSON and SSE execution in
`llms/openai_compatible/`. Generic clients read the configured API and default to Chat
Completions. Native clients in `llms/openai/` select by model policy and own their endpoint,
request rules and reasoning behavior. Compatible wire preparation has one module per protocol.
The compatible sync client continues to forward the established helper imports used by native
clients and optional packages. Standalone `complete()` and `stream()` select at the client
boundary. Explicit API methods use their own route.

The optional DeepSeek package directly subclasses the Core OpenAI-compatible Responses adapter
and both clients. Completed requests and streams use Core execution through native bindings.
The DeepSeek package owns credentials, endpoints, reasoning replay, error mapping, usage and
dispatch-time pricing.

#### Messages foundation

The Messages foundation separates shared protocol handling from provider policy.
`llms/anthropic_compatible/` owns synchronous and asynchronous JSON/SSE exchange through existing
transports. `adapters/anthropic_compatible/` owns common request execution, Messages assembly,
response normalization and block reconstruction, reusing the shared adapter lifecycle.

The compatible adapter passes a prepared `TransportRequest` from the configured
API root to the shared runner. Native Claude binds the request through its public
client methods. Its direct streams capture the URL, authentication and API
version headers, payload and timeout at the call. HTTP opens at first read, when
the transport or helper is resolved. The common Messages request builder is also
used for Qwen's workspace-bound requests.

Claude sync inherits the compatible sync client. Claude async combines the
compatible async execution mixin with the native sync client. Qwen inherits the
corresponding concrete compatible clients and binds its workspace and key per
request. The native adapters reuse the Messages runners and retain ownership of
connection settings, model rules, reasoning and accounting. Generic Messages
uses the caller's API root and exact model identifier.

Native Claude joins visible text blocks in provider order when finalizing
plain-text responses. The same policy applies to chat results and completed
streams in synchronous and asynchronous calls.

#### GenerateContent foundation

The Google adapter shares message, system instruction, tool and generation-option assembly
across ordinary and streaming requests. The native clients select the generation URL, apply
Google model request rules and bind the `TransportRequest`. Sync and async share
route and payload preparation. Direct streams bind the URL, headers, payload and
timeout at the call and open HTTP on first read. Google owns its response and SSE
normalization. [Google payload mixin](../../src/llm_api_adapter/adapters/google/payloads.py)

#### Optional package reuse

Optional packages use the existing Core protocol and transport interfaces. Each package owns
its native preparation and accounting. Sync and async share package-local preparation when
their rules agree and execute it at the point required by each operation.

| Package | Package-owned reuse |
| --- | --- |
| Mistral | The [registry](../../packages/organizations/mistral/src/llm_api_adapter_mistral/registry/__init__.py) provides the native client catalogue. The [adapter](../../packages/organizations/mistral/src/llm_api_adapter_mistral/adapter.py) delegates native client creation and per-request preparation to the client classes. The prepared client binds the invocation key and route, reuses native transport, and uses inherited Responses generation. The client delegates OCR to the [OCR module](../../packages/organizations/mistral/src/llm_api_adapter_mistral/ocr.py). |
| Kimi | The [adapter](../../packages/organizations/kimi/src/llm_api_adapter_kimi/adapter.py) delegates native client creation and per-request preparation to the provider client classes. The factories keep the bindings inside the client layer. Each binding captures the invocation key, reuses the native client, and inherits Core generation. Native stream calls prepare the payload and terminal usage option when called. HTTP opens on first read. |
| Z.ai | The [sync client](../../packages/organizations/zai/src/llm_api_adapter_zai/clients/sync_client.py) creates the reusable transport. The [adapter](../../packages/organizations/zai/src/llm_api_adapter_zai/adapter.py) calls the matching client class factories and shares stream request and state preparation. The [streaming module](../../packages/organizations/zai/src/llm_api_adapter_zai/streaming.py) manages synchronous event source ownership and close ordering. Completed replies and stream observations use the same usage parser. For direct client calls, replace the former `chat(...)` alias with `complete(...)`. |
| xAI | The [adapter](../../packages/organizations/xai/src/llm_api_adapter_xai/adapter.py) delegates native client creation and per-request preparation to the client classes. It passes normalized messages to the prepared client, which holds a native client snapshot and the operation callables captured for that request. Both bindings use Core generation and share [Responses request preparation](../../packages/organizations/xai/src/llm_api_adapter_xai/clients/sync_client.py). PDF uploads precede the Responses call. The [client event helpers](../../packages/organizations/xai/src/llm_api_adapter_xai/clients/streaming.py) carry the request's error handler with each native event. The [stream parser](../../packages/organizations/xai/src/llm_api_adapter_xai/streaming.py) assembles the adapter response. |
| DeepSeek | The [adapter](../../packages/organizations/deepseek/src/llm_api_adapter_deepseek/adapter.py) delegates native client creation and per-request preparation to the client classes. The returned bindings reuse Core generation for completed and streamed Responses requests and delegate HTTP execution to the native client. DeepSeek captures the dispatch time for pricing and applies its PDF redaction. Sync and async share [Responses field assembly and completed JSON response validation](../../packages/organizations/deepseek/src/llm_api_adapter_deepseek/clients/sync_client.py). |
| Qwen | Sync and async clients share [workspace-bound Messages request preparation](../../packages/organizations/qwen/src/llm_api_adapter_qwen/clients/sync_client.py). The URL and headers are set per stream when it is created. The source opens on read. |

### Shared models

Messages, file parts, tool definitions and calls, response/usage/cost values, stream chunks, and
reasoning events are the bidirectional normalization boundary. Application code uses these models;
organization code performs the serialization and parsing around them.

## Organization and Service-Provider Ownership

An **organization** identifies the model developer. A **service provider** owns the API integration:
adapter, credentials, protocol, and verified capabilities, limits, request rules and prices for
the model as offered through that API.

When omitted, `service_provider` defaults to `organization`. Native integrations select both the
adapter and the exact-model profile by the resulting provider. A developer's profile must not
substitute for missing metadata from the selected provider. The `openai_compatible` and approved
`anthropic_compatible` identifiers are connection-mode exceptions: they select generic protocol
adapters, not model developers or verified provider profiles. The caller owns the endpoint and
exact model selection; the connection's effective service provider must match its mode.

Native and hosted models use the same catalogue and integration mechanisms.
Different model developers and API owners alone do not justify a parallel routing subsystem.

The registry key is the public model identifier. Provider adapters own the translation to
the API identifier. For a confirmed rename of the same model, the existing profile stores
the outgoing identifier in `provider_model`. Prices, limits, and request rules stay on that
single profile.

The Infomaniak preview registers Mistral Small 4, Kimi K2.6 and Apertus 1.5 70B
with developer organizations `mistral`, `kimi` and `swiss-ai`. Its clients bind the
validated `product_id` to the fixed Chat Completions route for service provider
`infomaniak` on each operation.
The native package owns each hosted model mapping and policy. The preview uses the published
input ceiling to bound `max_tokens` while hosted generation and combined limits are pending.
[Infomaniak package](../../packages/organizations/infomaniak/README.md)

Infomaniak applies the selected model's `restrict_tool_choice` rule in the request assembly
used by all four conversation methods. It validates the normalized choice before Chat
Completions builds the payload. A request with tools and an omitted choice is checked
against `auto`. A request without tools can omit the choice. A profile with
`serial_tool_calls` defaults tool-enabled requests to `parallel_tool_calls=False` and
rejects explicit parallel calls before transport. Apertus declares this policy.
[Infomaniak adapter](../../packages/organizations/infomaniak/src/llm_api_adapter_infomaniak/adapter.py)

## Registry Boundary

The model registry is the authoritative project record for each service provider's verified model
limits, standard token rates, reasoning capability, exact-model rules, and capability exceptions.
Structured fields own exact values and allowed sets.

- `request_rules` govern outgoing requests before transport. The existing handlers can select an
  API variant, restrict tool choice, rename a supported field, or drop an unsupported field.
- `response_rules` can declare how the owning native adapter interprets a model's replies. The
  adapter validates rule names against its supported set and applies the declared behavior during
  response normalization for ordinary and streaming calls.
- `capability_exceptions` describe semantic deviations from the constitutional baseline. They
  reference the behavior of the resolved profile and leave exact values in their structured fields.
  A rule that preserves the baseline capability keeps the existing E2E scenario.

Rules select from a closed set of behaviors declared on the resolved model profile.

Registered limits are verified constraints. If official documentation establishes only a combined
input/output context budget and publishes no independent generation maximum, `max_output_tokens`
may record a shared-budget upper bound. It does not represent a separately published or necessarily
attainable generation length, and provider-specific support documentation must state that no
independent generation cap is published. A request's prompt plus requested `max_tokens` must fit
within that combined budget. Exact limits remain registry data, tier boundaries remain pricing
thresholds, and registered limit values remain positive integers.

When a provider publishes different limits by reasoning mode, its profile
owns the independent input and output maxima. The native adapter validates
the requested output bound after resolving the effective reasoning mode.

Every first-party exact-model profile supplies `capability_exceptions`, including `[]` when no
deviation applies. Exception IDs describe semantic, value-independent behavior, not model values
or pytest IDs. An absent exception or `pass` retains positive baseline evidence. Legacy third-party
registrations without a profile remain usable but uncertified; profile requirements apply at
certification, not ordinary plugin discovery.

Unknown models remain selectable through the chosen adapter but receive no inferred pricing,
reasoning capability, or request transformation. Only documented direct organization snapshot
forms inherit registered base metadata.

After [removal of a verified profile](../../CONTRIBUTING.md#registry-verification), the old
identifier follows the same unknown-model path. The provider may still redirect the request
on its side. The SDK does not map the old identifier to the successor's profile.

Compatible mode does not resolve a model profile, even for identifiers matching a native model or
snapshot. It imports no native limits, aliases, rules, capability exceptions, accounting defaults
or tariffs, and requires no API-specific capability profile or compatible model catalogue. The
existing registry tariff types are reusable local data structures; using them does not verify a
server or import the other fields of a registry entry. API selection comes only from connection
configuration, with no name inference, discovery request, protocol probe or fallback.

## Request and Response Flow

1. The facade resolves the connection and selects the service-provider adapter. Native
   initialization resolves the applicable model profile. Compatible connections use the
   configured root and protocol.
2. The adapter validates the SDK request using the shared validators and its applicable
   provider policy before generation I/O.
3. The family selects the generation route at the established boundary. The adapter assembles
   protocol parameters and the client applies its wire rules and binds request metadata.
4. The client dispatches JSON or SSE through its transport. The client maps provider failures
   and the transport manages HTTP resources.
5. The adapter interprets the selected protocol's reply and finalizes the normalized response
   or stream through the shared lifecycle.

| Protocol | Route and transport owner | Request preparation | Response interpretation |
| --- | --- | --- | --- |
| Chat Completions | The OpenAI client dispatches JSON and SSE on `/chat/completions` when this route is selected. | The Chat Completions adapter builder produces `messages`, tool and schema fields. Generic clients apply the [compatible Chat Completions wire rules](../../src/llm_api_adapter/llms/openai_compatible/chat_completions.py). | The Chat Completions adapter normalizes the completion or `choices` stream. |
| Responses | The OpenAI client dispatches JSON and SSE on `/responses` when this route is selected. | The Responses adapter builder produces `input`, instruction, tool and schema fields. Generic clients apply the [compatible Responses wire rules](../../src/llm_api_adapter/llms/openai_compatible/responses.py). | The Responses adapter interprets output items and terminal stream events. |
| Messages | The compatible adapter binds the configured `/messages` route for prepared execution. Native and direct clients bind their fixed `/messages` route. Shared client runners send JSON or SSE. | The Messages adapter prepares system, messages, tools and generation options. Native clients apply their provider request rules. | The Messages adapter normalizes content blocks or reconstructs them from SSE. |
| GenerateContent | The Google client selects `:generateContent` for JSON or `:streamGenerateContent?alt=sse` for streaming and sends through the matching transport. | The Google adapter assembles `contents`, instructions, tools and generation configuration. The client applies native wire rules. | The Google adapter interprets candidate parts and finishes the response or stream. |

For streaming, raw organization events are consumed within the organization boundary. The shared
stream lifecycle emits normalized visible text, collects optional reasoning separately, finalizes
the response, delivers completed tool calls, and then invokes completion. No background producer,
partial tool-call API, or universal raw-event API is part of the common contract.

Generic Responses uses full caller-supplied history and `store=false`, without native continuation
IDs, conversation state, opaque replay or an automatic reasoning-summary request. Generic Messages
also accepts but ignores `previous_response`, uses full caller history, and adds no continuation,
storage or automatic summary/replay request. Valid controls without a verified reasoning
capability follow warning/omission policy; opt-in capture uses returned data only. Generic streams
require valid protocol completion evidence; EOF or a stream terminator alone cannot establish
success. These generic policies do not change native continuation or historical stream behavior.

## Structured Output, Tools, and Files

The Core portable JSON Schema profile is a shared compatibility boundary. The common layer
validates the profile before the request; organization layers may perform only documented
non-semantic transformations required by their wire format. A Pydantic response model is a
convenience layer over the same portable structured-output boundary.

Tool definitions and completed calls are normalized by the shared model. The SDK carries tool
requests and results but never executes application functions. Organization-specific tool wire
formats and unsupported normalized choices remain outside core behavior.

Image and PDF inputs use shared file-part types. Native profiles specify
which forms each model accepts. A package may preprocess a file to honor its
public contract, as Mistral does for PDF OCR. The adapter rejects unsupported
forms before dispatch.

Separate resource requests keep their transport handling in provider modules.
Supported client methods delegate Mistral OCR and xAI and DeepSeek file uploads
to those modules. The owning generation flow incorporates the result after
the resource request finishes. [Mistral OCR](../../packages/organizations/mistral/src/llm_api_adapter_mistral/ocr.py)
[xAI Files](../../packages/organizations/xai/src/llm_api_adapter_xai/files.py)
[DeepSeek Files](../../packages/organizations/deepseek/src/llm_api_adapter_deepseek/files.py)

Direct DeepSeek validates the full invocation before uploading PDF bytes through the shared
multipart transports. The package owns ordered document preparation, expiring uploads and
invocation-local file references. With unreported page quantities, known token costs remain
available and document processing leaves the request total unset.

## Usage and Cost Boundary

Usage is provider-reported; the common layer does not estimate it. `cached_tokens` means confirmed
automatic cache-read/cache-hit input; separately reported automatic cache writes use
`cache_write_tokens`. Disjoint components normalize to inclusive input only when provider semantics
establish exact counts, without double counting; reads and separately counted writes are disjoint
subsets of inclusive input and their sum cannot exceed it. Organization-owned normalization supplies common
`Usage`/`ChatResponse`; `ChatResponse` owns arithmetic, and `LLMAdapterBase` selects the applicable
pricing tier by full input and forwards its rates. Verified native standard prices remain
registry-owned, while existing caller-local assignment/setter overrides retain their provenance.

Adapters collect stream usage observations and decide when they qualify for finalization.
Protocol helpers handle equivalent counter interpretation within their family. The public
response factories retain their existing call and result contracts.

- **OpenAI** shares validated base and cache counter extraction across Chat Completions and
  Responses where their rules agree. Generic pricing evidence, native stream policy, and direct
  response factory behavior retain their existing owners.
  [OpenAI usage helpers](../../src/llm_api_adapter/adapters/openai_compatible/common/usage.py)
- **Messages** uses one normalization policy for generic completed responses and merged stream
  snapshots. Native Claude streaming shares reported-counter validation and owns its native
  snapshot and final accounting policies.
  [Messages usage helpers](../../src/llm_api_adapter/adapters/anthropic_compatible/usage.py)
- **Google** shares base and output counter interpretation between its response factory and
  stream observations. The adapter applies the final cache evidence rule during response
  parsing.
  [Google usage helpers](../../src/llm_api_adapter/llms/google/usage.py)

Both compatible modes default to no tariff: calculated costs, currency and calculated breakdowns
remain unavailable. Callers may explicitly load a registry-format JSON file, supply numeric parameters or
use dictionaries in the existing `pricing_tiers` format. Each form normalizes to existing
`Pricing`/`PricingTier` objects and uses existing assignment/setter and calculation paths, without
a new facade pricing option or implicit registry lookup. File loading and tariff selection belong
to caller configuration. Local rates are accounting inputs, not verified prices or capabilities;
units, currency, constructor-copy and ordinary-assignment reference semantics remain unchanged.
Reported zero is distinct from unknown usage. Missing or contradictory required usage, invalid
cache evidence, an uncovered tier or an unpriceable incurred component cannot yield an invented
complete total, even with a caller tariff. Native accounting defaults do not apply to generic mode.

Google has one narrow normalization default: after a successful, completed GenerateContent response,
a non-null `usageMetadata` mapping with valid nonnegative integer `promptTokenCount`,
`candidatesTokenCount`, and provider-reported `totalTokenCount` establishes the accounting context.
Because the proto3 schema gives `thoughtsTokenCount` and `cachedContentTokenCount` implicit scalar
presence, either omitted key means zero in that context. For streaming, only final merged metadata
after normal completion qualifies. Missing or null `usageMetadata`, missing base counts, present
null, malformed, negative, or non-integer values, partial or intermediate stream metadata, and early
close, cancellation, or failure remain unknown. ProtoJSON accepts null as unset but says serializers
should not emit it; this SDK treats an explicit provider null conservatively as unknown. Keep `totalTokenCount` independent
and do not derive components from it. Google cache reads are confirmed subsets of inclusive prompt
input and are priced once. This provider-owned rule does not affect other providers.
Registry cache-read and cache-write rates are independent and present only for components that can
occur automatically during ordinary adapter requests and whose quantities are provider-reported;
rates are not inferred for opt-in controls, TTLs, resources, or storage. Missing required split
data, an unverified rate for a positive component, or contradictory usage leaves calculated input
and total unavailable; output can remain independently known when its usage and rate are known.
Omitted input/output counts remain `None`; Google's default applies only to omitted
`thoughtsTokenCount` and `cachedContentTokenCount` when its required base counters are valid. Explicit
zero remains zero, and wholly absent usage remains absent, while direct `Usage` construction keeps its first
three positional zero defaults. Existing direct `apply_pricing(input_rate, output_rate, currency)`
and `apply_cost_breakdown(...)` calls remain compatible. Other metered operations,
such as PDF parsing, are cost line items based on the reported quantity and the
owning catalogue's rates. An SDK-calculated total requires every incurred component and a
compatible currency to be known. An authoritative complete provider total, such as xAI's reported
`cost_in_usd_ticks`, may be present with component costs `None`; absent component costs are not
fabricated or treated as zero. DeepSeek's conditional rate schedule remains registry-owned, with
package-owned dispatch selecting the applicable rate rather than flattening the schedule.

## Dependency and Extension Boundary

The core package has a minimal default dependency boundary. Optional HTTPX support enables the
documented alternate synchronous transport and asynchronous requests. Optional organization
packages own their extra dependencies, registries, clients, and special preprocessing. A provider
SDK, gateway, agent framework, or optional organization dependency must not become a mandatory
core dependency without an explicit approved contract change.

Optional provider discovery loads and registers plugins on demand. Concurrent
first-use lookups wait for in-flight discovery to finish registering the
provider model metadata and adapter factory. Existing factories are read
through the registry. [Plugin discovery](../../src/llm_api_adapter/organization_registry.py)

## Quality and Release Boundaries

Unit and mocked integration tests are the deterministic contract evidence. They do not require
provider credentials or network access. `tests/capability_scenarios.py` maps the subset of
capabilities covered by shared E2E scenarios to positive, exception, and always-on evidence; it is
not a second product contract or an inventory of every test. Exact-model registry exceptions select
the applicable shared or package-local route. Provider E2E validation is deliberately bounded,
organization-specific, and performed only through explicit manual verification or designated
post-publish CI lanes. Core and organization packages are independently versioned and released.

OpenAI-compatible behavior is evidenced by controlled both-API/default, four-method and transport
tests. The approved Messages boundary requires controlled fixed-API, four-method/both-sync-transport
and true async evidence, including isolation, history, terminal, usage, caller pricing and
optional-dependency behavior. Native characterization and complete adapter/client ownership
review protect the distinct provider policies. Shared native execution provides evidence only for
branches reached by native scenarios and registered model/API selection; it does not certify
arbitrary endpoints or unobserved generic branches.

Compatible additions/shared execution preserve existing native E2E scenario bodies, assertions,
fixtures, harness, capability routes, markers, workflows and current-model coverage. Only a
separately approved exact-model addition may extend its verified profile and necessary inventory/
selection data inside the existing provider lane, retaining all applicable positive and old-model
evidence. No separate generic compatible-mode or model-specific paid case/lane is created. Local
source/mock checks and an authorized manual preflight do not establish final installed-candidate
acceptance.

The native/provider final release gate remains the designated post-publish lane after staging
merge to `dev`, using exact TestPyPI candidate artifacts installed in a clean environment, only
that provider's credential, and every applicable shared Core and package-local scenario before
promotion to `main`. An authorized manual preflight or a local wheel check cannot replace it.

The `e2e_infomaniak` profile passes the product ID to each selected shared scenario and
selects all three registered model profiles for HTTPX. Their PDF exceptions select the
same deterministic check in the post-publish lane. [PDF rejection test](../../packages/organizations/infomaniak/tests/test_attachments.py)

That test-only map assigns `BASELINE`, `EXCEPTION`, and `ALWAYS_ON` roles to existing shared
scenarios through `BASELINE_SCENARIOS`, `EXCEPTION_SCENARIOS`, and `ALWAYS_ON_SCENARIOS`. It is
scoped to current shared request forms and one common application-tool loop per model, not every
capability/test. A non-pass exception redirects only that capability; missing or duplicate evidence in
the scoped shared E2E selection fails. Selection uses no runtime pytest IDs or new requests/tool
variants, stays inside the provider lane, and does not select CI jobs or grant secrets.
`tests/external_organization_metadata.py` compares
`KNOWN_ORGANIZATION_PACKAGES`, Core extras, package manifests and entry points, E2E profiles, and
the CI selector by reading Python AST/TOML without executing or importing optional providers. E2E
profiles derive distribution names from `KNOWN_ORGANIZATION_PACKAGES`; the validator detects drift.
Runtime does not read repository TOML or install absent plugins. Publication jobs and credential
boundaries remain explicit.

The executable source of truth for workflow triggers and release mechanics remains the repository
workflow configuration. This artifact preserves the stable boundary, not a copied workflow index.

## Deliberate Non-Goals

This architecture does not promise provider feature parity beyond the documented common contract.
It does not provide automatic retries, fallback routing, idempotency, background stream workers,
application tool execution, a universal raw stream-event type, or support for undocumented native
provider features.
