# llm-api-adapter Constitution

## Core Principles

### I. Stable Provider-Neutral Public Contract
`UniversalLLMAPIAdapter`, typed messages, tools, responses, errors, structured output,
streaming, and async APIs form the public contract. Changes MUST preserve backward compatibility
unless the user explicitly approves a breaking change. Before changing a shared interface,
contributors MUST inspect every implementation, caller, compatibility import, and relevant unit,
integration, and conformance test. A breaking change MUST state its migration path and be
reflected in the package version and public documentation.

Rationale: callers select this SDK for a stable interface across organizations and transports.

### II. Shared Contract, Isolated Organization Behavior
Shared core code MUST contain only behavior that belongs to the documented organization-neutral
contract. Wire payloads, endpoints, authentication, provider error details, special document
handling, and model-specific capabilities MUST remain in organization adapters, clients, or
independently versioned organization packages. New core organizations MUST meet the established
sync/async, streaming, message, tool, structured-output, file-input, response, usage, pricing,
and error conformance baseline; incomplete support remains a plugin package. Full baseline
conformance is necessary but does not require moving an organization into Core: a conformant
organization MAY remain an independently versioned package for modular installation and release.
Package placement MUST NOT be treated as evidence of missing capabilities; the exact-model
capability profile and its tests define supported behavior and exceptions.

Rationale: the facade and `LLMAdapterBase` remain predictable while providers can evolve
independently.

#### Compatible Foundation Evolution Boundary

Connecting, adding or migrating a provider or model MUST NOT change the Core compatible
foundations. This restriction includes compatible adapters and clients, protocol payloads and
normalizers, stream consumers, shared utilities and any shared validation, transport or public
type changed to accommodate that integration. A provider need MUST NOT be moved into Core by
presenting it as a generic hook, finalizer, resource resolver, policy flag or missing-field fix.

Provider/model adaptation MUST remain in its owning native adapter/client or organization
package and use the existing Core interfaces without modifying them. Provider-specific endpoint,
authentication, reasoning, sampling, tools, document preparation, usage and accounting differences
remain native policy. Reuse requirements do not authorize extending the shared foundation.
Verified model metadata remains in the owning native registry under principle III; it MUST NOT
introduce native policy into a generic compatible connection.

Unless a scoped internal refactor authorized below applies, Core compatible implementation
changes MUST be driven by an officially documented change to the upstream API/protocol implemented
by that foundation. An upstream-driven change MUST identify the official upstream primary source and the
actual before/after protocol change, demonstrate applicability independently of a particular
provider/model, and include affected deterministic compatibility regressions. Another
provider's claim of compatibility, its own API documentation, a new model, or a provider-driven
integration gap is insufficient evidence of an upstream protocol change. Calling such work a
general improvement or bug fix MUST NOT bypass this boundary.

If the existing interfaces cannot preserve a required native capability, contributors MUST
record the concrete limitation and revise the package-local design or obtain an explicit scope
decision. They MUST NOT silently change Core, weaken compatibility tests, drop a capability or
introduce fallback. Integration plans and task packets MUST state allowed write paths and
verify that the Core compatible implementation remains unchanged.

Rationale: the compatible foundation follows its official protocol; independent provider/model
evolution must not accumulate unrelated policy or extension mechanisms in that foundation.

#### Scoped internal refactor for feature 016

Feature 016 (Adapter and Client Boundaries) MAY consolidate confirmed duplication and align
ownership within the Anthropic-compatible Messages and OpenAI-compatible Chat Completions and
Responses implementations. This authorization covers request preparation and dispatch in
T009, T011, T012, and T013 and usage interpretation in T017 and T018. Each task MUST stay
within the paths and operations reviewed for it. Any change to the shared response factory
MUST be limited to forwarding for the affected Messages, Chat Completions or Responses path
and requires the T015 caller review.

Each task MUST preserve public interfaces, provider routes, headers and payloads, stream
binding and cleanup, error behavior, and usage and pricing semantics. Review MUST compare the
affected behavior with deterministic baseline evidence across completed and streaming calls,
both synchronous transports and true async where applicable. Review MUST also include
compatibility checks for affected optional provider callers. Protocol-specific behavior MUST
stay within its existing family. The existing rules for adding or migrating providers or
models and the existing release gates continue to apply throughout.

This authorization expires when the listed Core tasks are accepted or feature 016 is closed,
whichever comes first. Optional provider cleanup MUST use the accepted Core implementation.

#### Scoped OpenAI-compatible dispatch refactor for feature 017

Feature 017 MAY align the internal OpenAI-compatible generation calls and direct-stream
preparation in T015. The authority covers the following production files only.

- `src/llm_api_adapter/llms/openai_compatible/sync_client.py`
- `src/llm_api_adapter/llms/openai_compatible/async_client.py`
- `src/llm_api_adapter/adapters/openai_compatible/common/adapter.py`

The dispatcher MAY pass the already selected operation and its prepared arguments through
`_generate(request)` and `_generate_stream(request)`. Direct Chat Completions and Responses
streams MAY bind their selected route, headers, payload and timeout at the stream call. The
transport MUST open HTTP on first read. This refactor places the common call shape and
stream preparation with the OpenAI-compatible clients that own those responsibilities.

The change MUST preserve public signatures, one route selection per call, supported overrides,
native wire behavior, late transport lookup where supported, cleanup, error behavior, and
provider-reported usage and pricing. Compare deterministic before and after traces for both
routes and execution modes, including both sync transports and affected provider packages.
Record the approved direct-stream timing in affected public migration and release notes.
Provider policy and the release gates continue to follow the existing constitution.

This authorization expires when T015 is accepted or feature 017 is closed, whichever comes
first. Anthropic-compatible changes and provider follow-ups need their own applicable scope.

### III. Registry and Abstraction First
Verified model limits, pricing tiers, reasoning capabilities, and request exceptions MUST be
declared in the organization registry and executed by existing closed generic rule handlers.
Contributors MUST reuse established adapters, transports, message/response normalizers, stream
helpers, registries, and plugin discovery before creating an abstraction. They MUST NOT add
model-name prefixes, ad-hoc model lists, or one-off provider conditionals when registry metadata
or a generic handler can express the behavior.

New model entries MUST be placed at the beginning of the `models` mapping in their owning
organization catalogue. Preserve the relative order of existing entries.

Verified organization/provider model profiles MUST keep their standard tariffs in their owning
organization registries. The `openai_compatible` and `anthropic_compatible` connection modes are
exempt from requiring an organization tariff catalogue: their only tariff source is explicit
caller-supplied data, governed by the canonical pricing policy below. Existing caller-local
organization pricing overrides MUST remain supported without turning caller rates into verified
registry facts.

Values with shared meaning MUST use existing configuration, constants, mappings, registry data,
or a narrowly scoped new abstraction rather than hardcoded duplicates. Registry data changes MUST
be checked against official organization documentation; unsupported or missing provider data MUST
remain explicit rather than inferred.

Dedicated structured registry fields MUST be the sole source of exact model values, limits, and
supported-value sets. Capability exceptions MUST record only the observable class of a baseline
deviation or behavior that existing structured metadata cannot express; they MUST NOT duplicate
exact values or become an alternative source of truth. Adapters and tests MUST derive the concrete
result from the owning structured field. The same observable behavior MUST reuse the same semantic,
value-independent `behavior_id` across models and organizations. A custom `behavior_id` is
permitted only when neither an existing shared behavior nor structured metadata can express the
result. Any contradiction between structured metadata and an exception MUST fail deterministic
validation.

Registered model limits remain verified constraints. When official provider documentation
establishes only a combined input/output context budget and does not publish an independent
generation maximum, the registry's `max_output_tokens` value MAY represent a shared-budget upper
bound; it MUST NOT be described as a separately published or attainable maximum generation length.
Provider-specific support documentation MUST state that no independent generation cap is
published. In this case, a request's prompt plus requested `max_tokens` MUST fit within the
documented combined context budget. This clarification does not change the positive-integer
requirement for registered limits or other provider-neutral invariants.

Rationale: centralized metadata and reuse prevent drift across adapters and transports.

### IV. Deterministic Contract Evidence and Baseline Profiles
Every behavior or contract change MUST update the smallest relevant deterministic unit or mocked
integration test. Tests must be network-free, credential-free, and reproducible. Changes to
shared request, response, streaming, tools, structured-output, transport, or registry behavior
MUST cover all affected organization implementations and sync/async paths. Real E2E tests are
paid verification: they MUST run only with explicit manual authorization or in the designated
post-publish provider-specific CI lane.

An explicitly authorized manual E2E run before merge is a preflight only; it MUST NOT satisfy a
provider's final release gate. The final gate MUST run after the staging pull request has merged
to `dev`, against exact TestPyPI candidate artifacts in a clean environment, through the
provider-specific post-publish lane, with only that provider's credential. It MUST cover every
applicable shared Core and package-local E2E scenario before the candidate is promoted to `main`.

This constitution is the sole normative source for the SDK's stable, externally observable
provider-neutral baseline. Every new optional organization package MUST declare a capability
profile against that baseline and run every applicable shared conformance and Core E2E scenario.
A scenario may be excluded only when the exact-model profile explicitly declares the corresponding
capability exception; missing implementation, flaky behavior, or cost is not a valid exclusion. A
model or organization is not required to support every baseline capability, but every declared
difference MUST be explicit in registry metadata, compatibility documentation, and tests.

Rationale: the repository already separates reliable local evidence from bounded live-provider
validation, and capability profiles make permitted provider differences reviewable.

### V. Lightweight, Safe Extensibility
Core MUST preserve the Python 3.10+ `src` layout and minimal runtime dependency footprint.
`requests` remains the default synchronous path; HTTPX and async behavior remain optional extras.
New dependencies require a demonstrated need that cannot be met by existing standard-library or
project facilities, plus updates to packaging, tests, and documentation. External organizations
MUST integrate through the established entry-point plugin and service-provider registry rather
than changing the public facade.

API keys MUST appear only in environment variables, ignored local files, or CI secrets. They MUST
NOT be committed or written to fixtures, examples, documentation, logs, or artifacts. Diagnostics
must treat raw provider events, reasoning content, and tool arguments as potentially sensitive.

Rationale: a small core and safe plugin boundary are explicit project design choices.

## Compatibility and Data Constraints

The shared message and response models normalize organization input and output in both directions.
Organization adapters may apply only documented wire-format transformations; they MUST NOT weaken
the Core portable JSON Schema profile or silently alter a caller's semantic request. Provider
capability limits and compatibility exceptions are exact-model registry data. Unknown models
receive no inferred special behavior.

Usage and cost fields depend on provider-reported values. Missing usage MUST remain unset rather
than be locally estimated, and non-token metered operations MUST be represented separately from
token cost. `previous_response` remains an optional provider optimization: unsupported adapters
accept it without serializing an unsupported provider request and use the caller-supplied history.

## Canonical Provider-Neutral Baseline

This section defines the current stable SDK contract. Feature specifications, provider-package
plans, compatibility matrices, implementation, tests, and release gates MUST conform to it and
MUST NOT establish a competing baseline. A demonstrated conflict requires a reviewed constitution
amendment together with the necessary implementation, registry, test, migration, and documentation
work before the corrected behavior may be used for a release decision.

### Public facade and distribution boundary

- `UniversalLLMAPIAdapter` MUST select an adapter from the caller's organization, exact model,
  API key, optional service provider, and documented transport without changing the common API.
- OpenAI, Anthropic, and Google remain built into Core. Mistral, xAI, Qwen, Kimi, DeepSeek, and
  Z.ai remain independently installable organization packages discovered through the established
  entry point. A known but absent optional package, an unknown organization, and an unsupported
  service provider MUST produce distinct actionable errors.
- The base installation MUST retain its minimal dependency boundary. HTTPX, async support, and
  organization packages MUST remain optional installations unless an approved breaking change
  explicitly revises that boundary.

### Compatible connections and native policy

- `organization="openai_compatible"` is a connection mode within the same public contract. It MUST
  require an explicit valid HTTP(S) API root in `base_url` and preserve the caller's nonempty model
  identifier without registration. Its optional `api_variant` MUST accept `chat_completions` or
  `responses`; omission or `None` MUST select Chat Completions. Both APIs MUST retain the four
  common execution methods and applicable validation, normalization and lifecycle requirements.
- `organization="anthropic_compatible"` is an additional Core connection mode for Messages only,
  not a verified model developer or provider profile. It MUST require an explicit valid HTTP(S)
  API root in `base_url` before the Messages resource, preserve version/proxy prefixes, address
  `/messages` once and transmit the caller's exact nonempty model identifier without registration.
  Missing/malformed roots, non-HTTP(S) schemes, URL user information/query/fragment, full-resource
  misuse, invalid common model/key input and conflicting provider/API selection MUST fail before
  plugin discovery or provider I/O. Local HTTP and valid hosted/proxy roots MUST remain usable.
- Non-`None` `base_url` MUST be accepted only for `openai_compatible` or `anthropic_compatible`.
  Non-`None` `api_variant` MUST remain accepted only for `openai_compatible`; Messages requires
  omission or `None`. Native facade inputs MUST retain their configuration rejection before I/O;
  omission MUST preserve native endpoint and API selection. Both compatible modes MUST use the
  matching service-provider identifier, defaulting it when omitted and rejecting a different
  explicit provider before discovery/I/O. The facade's seven-field positional prefix and native
  factory calls MUST remain compatible, without another required field or facade pricing option.
  Compatible selection MUST NOT infer an API from a model name, probe for support, or fall back
  to another API, endpoint, model or official service.
- Generic connections MUST NOT require a registered model or API-specific capability profile and
  MUST NOT acquire verified model facts, aliases, rules, limits, reasoning defaults, continuation
  assumptions or tariffs from a matching native model name. They remain unverified connections;
  choosing a wire protocol is not evidence that a server implements every common capability.
- Reusing protocol components MUST preserve isolation between native model policy and generic
  connection policy. Native integrations MUST retain their registry-owned facts and existing
  request, reasoning, continuation, usage and pricing behavior. Compatible mode MUST retain common
  SDK invariants, reported-data honesty and the caller-tariff policy below without importing
  provider-specific accounting defaults or disabling an always-on capability.
- The Messages foundation MUST serve generic connections and native Claude/Qwen across all four
  common execution methods, both synchronous transports and true async operation. Native adapters
  and both sync/async client families MUST reuse common request assembly, JSON/SSE execution and
  response/stream reconstruction, with the existing shared lifecycle as its single owner.
  Independent native copies of those common engines MUST NOT remain after migration acceptance.
  Native entry points, constructor/method/import/patch contracts and validation timing MUST remain
  compatible; native endpoints/authentication/version settings, workspace binding, exact-model
  rules, reasoning, files, errors, accounting and tariffs MUST remain separately owned policy.
  Native Qwen MUST remain an optional package with explicit request-local workspace routing.
- Generic Messages MUST use full caller-supplied history, accept but ignore `previous_response`,
  and introduce no implicit continuation, storage, opaque replay or reasoning-summary request.
  Valid reasoning controls without a verified generic capability MUST retain warning/omission
  behavior after common validation; capture MUST expose only returned reasoning when requested.
  Generic success MUST require valid Messages completion evidence; EOF or a transport terminator
  alone MUST NOT establish completion. These generic policies MUST NOT replace native verified
  reasoning/history or characterized parser/normalization policy.
- Deterministic protocol evidence and shared implementation MUST NOT be treated as certification
  of an arbitrary endpoint or as a replacement for an existing native/provider release gate.
  Exact-model native profiles, scenario selection and candidate validation remain authoritative
  for their existing native scope.
- Adding compatible connections or sharing protocol execution MUST preserve existing native E2E
  scenario bodies and assertions except where the rule below permits an edit. It MUST preserve
  fixtures, harness, capability routes, markers, workflows and current-model coverage. A separately
  approved exact-model addition MAY extend only its verified profile and necessary model
  inventory/selection data within the existing provider lane and MUST retain applicable
  baseline-positive evidence and all old-model coverage. No separate generic compatible-mode or
  model-specific paid case/lane is introduced by this foundation. Final native acceptance MUST
  retain the existing exact-TestPyPI post-staging-merge provider gates.
- A contributor MAY edit the body or assertions of an adapter-specific native E2E scenario
  mapped to a declared exact-model capability exception only when the developer explicitly
  requests that edit. The reviewed change MUST identify the adapter, affected models, declared
  exceptions and scenario, and MUST preserve evidence for the declared behavior.

Rationale: explicit compatible modes reuse the common SDK contract without fabricating verified
provider metadata. A neutral Messages owner reduces duplicate execution while native policy and
provider evidence remain independently accountable. Declaring a contract does not register an
adapter or establish runtime/release acceptance.

### Requests, responses, and streaming

- Typed messages and supported OpenAI-style dictionaries, including mixed input, MUST normalize
  system, user, assistant, and tool-result turns without losing their roles or supported content.
- The common API MUST expose synchronous chat, asynchronous chat, synchronous visible-text
  streaming, and asynchronous visible-text streaming with the same applicable request and response
  concepts. Completed responses MAY include visible content, normalized tool calls, provider
  response identity, refusal or incomplete state, provider-reported usage, cost, parsed structured
  output, and opt-in reasoning events.
- Streams MUST yield normalized visible text only. Buffer limits MUST be positive and MUST NOT be
  exceeded. Reasoning and raw provider events MUST remain separate from visible text. Successful
  streams MUST flush pending visible text before completion and deliver completed tool calls before
  the final callback; failed, cancelled, or caller-closed streams MUST NOT emit pending text as a
  successful final chunk or invoke final completion.
- Sync and async streaming callbacks MAY be synchronous or awaitable as documented. Callback
  failures remain caller failures and MUST NOT be reclassified as provider failures.

### Tools, structured output, files, and reasoning

- Tool definitions and supported automatic, disabled, any-tool, and named-tool choices MUST be
  validated and normalized before transport. A named tool MUST exist in the supplied tool list.
  Completed calls MUST expose normalized names, parsed arguments, and provider call identifiers
  where available; the SDK MUST NOT execute application tools.
- Portable JSON Schema and compatible response-model requests MUST be validated before transport.
  Valid completed JSON MUST populate parsed output, response models MUST additionally validate the
  typed result, and incompatible schemas, combinations, or completed output MUST raise the public
  schema error. Refusal and incomplete outcomes MUST leave parsed fields unavailable.
- The common message model MUST accept supported image and PDF forms. Every unsupported URL, byte,
  document, or non-image file form MUST be declared by the exact-model profile and rejected before
  an invalid provider request. A verified package adaptation such as OCR MAY satisfy the public
  contract and remains visible as a `pass` exception.
- Reasoning capture MUST be opt-in and separate from visible text. When requested reasoning data is
  unavailable, the response MUST expose no synthesized reasoning. Reasoning controls and their
  fallback or ignored behavior MUST come from exact-model registry metadata.

### Registry, continuation, usage, pricing, and errors

- The organization registry MUST own verified model limits, standard token rates, reasoning
  capability, request rules, aliases, snapshot inheritance, and capability exceptions. Only
  documented direct Anthropic and OpenAI snapshot forms MAY inherit registered base metadata while
  retaining their requested wire model identifiers. Other aliases, fine-tuned identifiers, and
  unknown models MUST receive no inferred special behavior.
- Request rules MUST either reject an unsupported request before transport or apply their declared
  transformation and warning behavior. Removing a declared default value MUST remain silent.
- `previous_response` MUST be accepted as a common compatibility input. A provider continuation
  identifier or opaque replay material MAY be sent only when the exact model and adapter declare
  that behavior; otherwise the adapter MUST use caller-provided history and serialize no unsupported
  continuation field.
- Usage MUST use provider-reported data. Calculated costs MUST use the applicable verified
  organization tariff or explicit caller-supplied tariff under the pricing policy below.
  Unknown, invalid, or contradictory usage MUST NOT be estimated or treated as zero. A missing
  counter MAY use a default only when the applicable provider contract unambiguously establishes
  its value for that response context; such defaults MUST NOT be inferred or generalized beyond
  the verified contract. Parsed counts with neither a provider value nor an applicable documented
  default MUST remain `None`; an
  explicitly reported zero remains `0`. Reported cache reads and writes MUST be confirmed input
  components, remain distinct, and never be double-counted. Cache rates apply only to components that
  may occur automatically during ordinary requests and whose quantities providers report. A
  calculated total MUST remain unavailable whenever an incurred component cannot be priced
  completely. A complete provider-reported total MAY remain available without a component
  breakdown; the SDK MUST NOT invent missing component costs or infer missing components from the
  total. Non-token metered operations MUST remain separate from token cost.
- Known authorization, rate-limit, token-limit, client, server, timeout, usage-limit, tool-input,
  tool-argument, tool-choice, structured-output, and configuration failures MUST map to the public
  error hierarchy. Common validation failures and declared unsupported inputs MUST fail before an
  outbound provider request.

### Organization tariffs and compatible-mode pricing

- Verified standard tariffs are required for registered organization/provider model profiles and
  MUST remain owned by their organization registries. Native integrations MUST retain their
  registry-based default pricing and existing caller-local assignment/setter overrides. An
  unknown model MUST receive no inferred tariff.
- `organization="openai_compatible"` and `organization="anthropic_compatible"` are explicit
  exceptions to the organization tariff-catalogue requirement. They MUST default to no tariff and
  MUST use only explicit external caller tariffs for calculated costs. They MUST NOT automatically
  borrow bundled rates from any organization, including when a model identifier matches a
  registered model. No model registration or bundled compatible tariff catalogue is required.
- External caller tariffs MUST be configurable from an explicitly loaded registry-format JSON
  file, explicit numeric parameters, or dictionary entries in the existing `pricing_tiers`
  structure. File/dictionary input MUST reuse the existing tariff schema; all forms MUST normalize
  to the existing `Pricing`/`PricingTier` objects and use the established pricing assignment/setter
  and calculation paths. Explicit file loading and tariff selection belong to caller configuration,
  without requiring another facade constructor pricing option or implicit registry lookup.
- Caller tariffs are local accounting inputs, not verified provider prices or evidence of model
  capabilities. Selecting a tariff from a file MUST NOT import model limits, aliases, request
  rules or capability claims into compatible mode. Local configuration MUST preserve bundled
  registry data, existing constructor-copy and ordinary-assignment reference semantics, units,
  currency, tier/cache rules, and provider-specific billing behavior.
- Without an explicit caller tariff, compatible calculated costs, currency and calculated cost
  breakdowns MUST remain unavailable. With a caller tariff, all applicable execution modes MUST
  reuse the existing calculator and sufficiently reported usage. Finite nonnegative rates,
  including zero, MUST remain valid; missing or contradictory required usage, an uncovered tier,
  or an unpriceable incurred component MUST NOT produce an invented complete total. Supplying a
  tariff MUST NOT relax usage, validation, security, lifecycle, or release requirements.

### Capability and E2E evidence catalogue

The version-controlled capability catalogue in
`src/llm_api_adapter/llm_registry/model_capabilities.py` classifies the following exact-model
capabilities as `model-dependent`: `sync_chat`, `async_chat`, `sync_streaming`,
`async_streaming`, `application_tools`, `tool_choice_auto`, `tool_choice_none`,
`tool_choice_any`, `tool_choice_named`, `structured_output_schema`,
`structured_output_model`, `image_url`, `image_bytes`, `image_data_url`, `pdf_url`,
`pdf_bytes`, `reasoning_control`, `reasoning_events`, `provider_continuation`,
`usage_reporting`, `refusal_outcome`, and `incomplete_outcome`.

The following capabilities are `always-on` Core invariants and MUST NOT be disabled by a model
profile: `facade_discovery`, `message_normalization`, `response_normalization`,
`transport_parity`, `stream_cleanup`, `tool_validation`, `schema_validation`,
`error_normalization`, `registry_exactness`, `request_rule_fidelity`, `pricing_correctness`, and
`missing_usage_honesty`.

`tests/capability_scenarios.py` is the canonical test-only evidence map for the capabilities backed
by current shared scenarios. `BASELINE_SCENARIOS` maps supported model-dependent capabilities to
positive evidence, `EXCEPTION_SCENARIOS` maps non-`pass` behavior to common or package-local
replacement evidence, and `ALWAYS_ON_SCENARIOS` maps unconditional Core invariants. It MUST NOT be
treated as a second product contract or as an inventory of every repository test. Registry metadata
MUST contain semantic capability and behavior IDs, never pytest node IDs.

An absent exception and a `pass` exception MUST retain the baseline-positive route. A non-`pass`
exception MUST replace only the affected route and MUST resolve to exactly one collected evidence
scenario within the shared E2E scope. A request exercising several marked capabilities MUST run
only when none of them redirects to another non-`pass` scenario. Missing profiles, unknown or
duplicate exceptions, unknown behavior routes, missing evidence, duplicate evidence, and attempts
to except an always-on capability MUST fail deterministic validation.

Every optional organization package MUST declare a named Core E2E profile and provider marker.
The provider release lane MUST collect the applicable shared Core scenarios and its package-local
scenarios against the exact candidate distributions. Package-local tests add evidence for native
behavior and explicit rejection boundaries; they MUST NOT remove unrelated shared scenarios or
replace an applicable shared scenario without a declared exact-model exception.

## Change Analysis and Delivery Discipline

Planning MUST begin with this canonical provider-neutral baseline and the actual repository: inspect the
affected source, registry/configuration, public API, adapter implementations, callers, tests, and
documentation. Contributors MUST use existing repository conventions where the evidence is clear
and MUST NOT ask the user questions that can be answered reliably from that evidence.

If analysis exposes a decision that materially changes architecture, public API, backward
compatibility, dependency footprint, provider behavior, or feature scope and the repository does
not determine the answer, contributors MUST pause and request the user's decision before choosing
an approach. They MUST NOT modify production code, migrate or delete documentation, or create a
git commit unless the user explicitly requests that action.

Before review, run the affected deterministic test commands and inspect the diff for unintended
artifacts or sensitive data. User-visible behavior, provider mappings, configuration, test flow,
or packaging changes MUST update this constitution and the matching README, contributor guide,
and living architecture artifact when those artifacts are in scope. Releases use protected pull
requests, independently versioned distributions, TestPyPI candidates, and bounded
provider-specific E2E lanes. A staging pull request merges into `dev` only after deterministic
review evidence. Its post-publish workflow then publishes the changed candidate artifacts,
installs them cleanly from TestPyPI, verifies plugin discovery, and runs the provider-specific
full E2E lane before promotion to `main`. Candidate artifacts that do not yet exist in TestPyPI
leave this final gate pending; a local build or pre-merge manual E2E does not replace it.

## Governance

This constitution supersedes conflicting repository practices. Amendments MUST identify the
rationale, affected principles, compatibility impact, and necessary test or documentation work.
Reviewers MUST assess compliance before approval. Exceptions require an explicit, time-bounded
rationale in the reviewed change.

Constitution versions follow semantic versioning: MAJOR for incompatible removal or redefinition
of governance, MINOR for a new principle or material guidance expansion, and PATCH for
clarifications that preserve meaning. The constitution version is governance metadata and does
not need to equal the independently released core or organization-package versions. Each
amendment MUST update the temporary Sync Impact Report before review; remove that report before
committing the amended constitution. Compliance is checked during planning, implementation,
review, and release preparation.

**Version**: 0.13.0 | **Ratified**: 2026-09-16 | **Last Amended**: 2026-12-09
