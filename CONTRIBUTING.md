# Contributing

This guide covers local development, deterministic tests, paid provider checks, documentation maintenance, and releases for `llm-api-adapter`.

## Local setup

The project supports Python 3.10 and newer. It uses a `src/` layout and keeps provider SDKs out of the runtime dependencies.

Create an isolated environment and install the test and editable package dependencies:

```bash
python -m venv .venv
```

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r tests/requirements-test.txt
python -m pip install -e .
```

POSIX shells:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r tests/requirements-test.txt
python -m pip install -e .
```

## Spec Kit workflow

Spec Kit's bundled scripts, templates, and agent commands are local tooling.
Initialize or restore them from the repository root before using the
task-to-issues skill:

```powershell
specify init --here --force --integration codex --script ps
```

Keep feature artifacts under `specs/` locally. Include relevant scope and
validation results in pull requests. Generated Spec Kit scripts, templates and
bundled agent skills stay local; the project-specific
`.agents/skills/speckit-taskstoissues/SKILL.md` remains versioned. That skill
requires a locally initialized `.specify/` directory and a feature `tasks.md`
before it can create GitHub issues.

## Deterministic test suite

Unit tests are offline. Integration tests use mocked HTTP and provider-shaped responses. Neither suite requires provider credentials or makes paid API calls.

Run both deterministic suites:

```bash
python -m pytest -q -m "unit or integration"
```

Run one suite while iterating:

```bash
python -m pytest -v -m unit
python -m pytest -v -m integration
```

`tests/tests_runner.py` is the same unit-then-integration sequence used by the main CI workflow:

```bash
python tests/tests_runner.py
```

The `dev` and `main` CI workflows run this deterministic coverage across Python 3.10, 3.11, 3.12, 3.13, 3.14, and 3.15. Provider keys and live E2E calls are excluded from every matrix job.

Keep deterministic tests free of network access, provider credentials, and model-specific prompt tuning. New provider behavior should use sanitized fixtures or mocked transports.

### Compatible modes

Connection details for compatible endpoints belong in the website's
[compatible endpoints guide](https://llm-api-adapter.dev/docs/compatible-endpoints/).
Keep protocol-specific behavior in the [OpenAI-compatible details](OPENAI_COMPATIBLE.md)
and [Messages details](ANTHROPIC_COMPATIBLE.md).
Reuse shared protocol components while preserving native public calls and
provider-owned policy. Keep Requests as the default, optional dependencies
optional, and generic connections independent of native model facts/tariffs.

Cover all four methods, both sync transports and true async with offline
tests for routing/validation, optional imports/discovery, conversation
features, lifecycle/errors and reported usage/caller pricing. Reuse existing
validators, response types, stream helpers and pricing arithmetic; preserve
unknown versus zero and each protocol's cache semantics. Useful selections:

```bash
python -m pytest -q --import-mode=importlib -m unit tests/unit/adapters tests/unit/llms
python -m pytest -q --import-mode=importlib -m unit tests/unit/test_universal_adapter.py tests/unit/test_organization_plugins.py tests/unit/test_anthropic_compatible_optional_dependencies.py tests/unit/conformance
```

Run affected full Core and installed-package regressions after shared-code
changes, retaining the canonical coverage gate. Report deferred Qwen migration
failures explicitly without weakening assertions; they must pass before its
migration acceptance. For documentation-only edits, check content, examples,
links and diffs. On Windows, use a fresh unused `--basetemp` outside the
workspace when fixture files trigger editor watchers.

Compatible-specific evidence uses mocked operations. Preserve existing native
E2E scenarios, fixtures, assertions and selection rules; add no separate
compatible paid lane. Source tests do not certify arbitrary servers or prove
an installed dependency boundary. Final native acceptance follows the
exact-TestPyPI candidate [release flow](#release-flow).

## Coverage baseline

The recorded deterministic baseline (2026-08-03) is **93.29% line coverage** (`2,946 / 3,158` lines), measured on Python 3.10 across the unit and mocked-integration suites. The measured scope is `src/llm_api_adapter`; E2E tests, provider calls, and credentials are excluded. Python 3.10 is the canonical coverage lane, while the other matrix versions verify compatibility. CI now enforces a **90% non-regression threshold** on this canonical report. Do not update the baseline for ordinary releases; refresh it only when intentionally approving a new baseline and threshold.

To reproduce the combined report locally:

```bash
python -m pytest -q -m unit \
  --cov=src/llm_api_adapter \
  --cov-report=
python -m pytest -q -m integration \
  --cov=src/llm_api_adapter \
  --cov-append \
  --cov-report=term-missing \
  --cov-report=xml:coverage.xml
python -m coverage report --show-missing --fail-under=90
```

## E2E tests and provider keys

E2E tests make real provider requests and may incur charges. Run them only deliberately, outside pull-request and Python-version matrix jobs.

The full E2E marker collects shared and package-local scenarios. The shared
sync/async scenarios traverse exact registered models and select evidence from
their exception profiles, so this command can make multiple requests per provider:

```bash
python -m pytest -v -m e2e
```

### Standard for a new organization package

Every new optional organization package must use the shared E2E architecture:

1. Add a named organization profile in `tests/e2e/conftest.py` and a provider marker in
   `pytest.ini`. Declare each model's exceptions in its registry as described under
   [Registry verification](#registry-verification); shared tests select the baseline or
   declared replacement evidence for that exact model.
2. Add package-local E2E tests only for provider-specific protocol behavior, model variants, and
   explicit rejection boundaries that the shared scenarios cannot express.
3. Make the provider's maintainer and post-publish release commands collect both `tests/e2e` and
   `packages/organizations/<organization>/tests/e2e` with that provider's marker. Run the lane
   against the exact candidate artifacts, outside pull-request matrices, with only that provider's
   key.

Reuse existing shared scenarios. Package-local checks must preserve unrelated
shared scenarios. Unsupported capabilities need declared rejection evidence;
failing, costly, or flaky supported scenarios must be fixed.

### Credential-free collection

Before requesting a live run, verify collection without provider credentials:

```bash
python -m pytest --collect-only -q --import-mode=importlib -m e2e_openai tests/e2e
python -m pytest --collect-only -q --import-mode=importlib -m e2e_zai --rootdir=. tests/e2e packages/organizations/zai/tests/e2e
```

Repeat with the relevant provider marker and package path. Install the package
being changed first: an absent optional distribution may collect only a skipped
placeholder. Collection must not require API keys or operation credentials such
as `QWEN_WORKSPACE_ID`, construct a live client, or send requests. A successful
collection checks selection and imports; it does not prove live provider behavior.

For Mistral, collect the shared scenarios with the explicit root directory:

```bash
python -m pytest --collect-only -q --import-mode=importlib -m e2e_mistral --rootdir=. tests/e2e
```

This credential-free command checks test selection and imports only; it does
not exercise Mistral behavior. Other providers with package-local E2E tests
should include their package path as described above.

### Authorized live runs

The required environment variables are:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`
- `GOOGLE_API_KEY`
- `MISTRAL_API_KEY` (with the independently installed Mistral package)
- `XAI_API_KEY` (with the independently installed xAI package)
- `QWEN_API_KEY` (with the independently installed Qwen package)
- `KIMI_API_KEY` (with the independently installed Kimi package)
- `DEEPSEEK_API_KEY` (with the independently installed DeepSeek package)
- `ZAI_API_KEY` (with the independently installed Z.ai package)

The Qwen E2E harness also requires `QWEN_WORKSPACE_ID` for live execution and
passes it as a request argument. The adapter itself does not read this variable.

Run one built-in organization independently with its dedicated marker:

```bash
python -m pytest -v -m e2e_openai
python -m pytest -v -m e2e_anthropic
python -m pytest -v -m e2e_google
```

`e2e_builtin` remains the aggregate marker for all three built-in organization
profiles.

Run Kimi's targeted external-package profile only after installing the Kimi
package and deliberately configuring its key:

```bash
python -m pytest -v -m e2e_kimi
```

It validates the installed plugin through `UniversalLLMAPIAdapter`, runs the
shared Kimi scenarios, and includes the package-local reasoning and file-boundary
contracts. It may make paid requests; the deterministic Kimi package suite
remains the normal local development command.

Run DeepSeek's targeted external-package profile only after installing the
DeepSeek package and deliberately configuring its key:

```bash
python -m pytest -v --import-mode=importlib -m e2e_deepseek --rootdir=. tests/e2e packages/organizations/deepseek/tests/e2e
```

It runs every applicable shared and package-local E2E contract for the canonical
`deepseek-flash` profile. The direct profile selects the shared
[`test_document_bytes_returns_non_empty_response` PDF-bytes scenario](tests/e2e/test_file_uploads.py).
The DeepSeek package suite and Core discovery/selector checks remain
credential-free. Never add
`DEEPSEEK_API_KEY` to those commands.

Run Z.ai's targeted external-package profile only after installing the Z.ai
package and deliberately configuring its key:

```bash
python -m pytest -v --import-mode=importlib -m e2e_zai --rootdir=. tests/e2e packages/organizations/zai/tests/e2e
```

Shared E2E scenarios select Z.ai models from the registry. Package-local
scenarios check that structured output and document requests are rejected using
the declared capability evidence. The deterministic Z.ai
package suite and Core discovery/selector checks remain credential-free; never
add `ZAI_API_KEY` to those commands.

Infomaniak has an additive deterministic provider workflow and a separate
post-publish E2E lane. Run its deterministic unit and integration cases with:

```bash
python -m pytest -v -m "unit or integration" packages/organizations/infomaniak/tests
```

`test_json_schema.py` makes one portable structured-output request for every
configured registered model whose profile selects the baseline scenario. It
must return the exact expected JSON without a refusal or incomplete state;
advertised support is not skipped after the request.

The synchronous HTTPX transport suite uses one latest registered model per
provider by default, configurable through `SYNC_HTTPX_E2E_<ORGANIZATION>_MODEL`.
It makes one paid `chat()` request plus one paid `achat()` request for that selected model
per configured provider. The HTTPX requests reserve 512 generated tokens so
models that think by default still have room for visible text.

For a release candidate, open a staging pull request to `dev` first. After review and deterministic CI pass, merge that exact candidate commit to `dev`. After the post-publish provider E2E lanes pass, the maintainer opens a pull request to `main`. An explicitly authorized manual E2E run is an optional preflight with sanitized results. The post-publish lane is the final release gate. The `dev` branch is protected by an active repository ruleset: direct updates are restricted, pull requests are required, and only repository administrators are on the bypass list. The [dev workflow](.github/workflows/ci-dev.yml) runs deterministic core tests with coverage. The Mistral, Qwen, Kimi, DeepSeek, Z.ai, and Infomaniak package workflows run their respective unit and mocked-integration suites on Python 3.10–3.15 when that package or code it uses changes.

Only after the staging pull request is merged does the [dev release workflow](.github/workflows/ci-dev-release.yml) publish changed distributions to TestPyPI and run paid E2E tests. A core change selects the affected independent OpenAI, Anthropic, and Google E2E lanes. A shared Core dependency additionally runs the Mistral, xAI, Qwen, Kimi, DeepSeek, Z.ai, and Infomaniak lanes; a provider-specific built-in adapter, client, or registry change runs only that Core organization lane. Shared E2E infrastructure runs every applicable lane. Each core lane receives only its own API key; `e2e_builtin` is not used in CI. A Mistral, xAI, Qwen, Kimi, DeepSeek, Z.ai, or Infomaniak package change publishes only that organization package and runs its corresponding lane. Each lane installs the exact TestPyPI versions through the matching optional extra, verifies plugin discovery when needed, then makes provider calls. Core and organization packages are independently versioned: use the versions declared in the root `pyproject.toml` and the changed package's `pyproject.toml`; release-specific target pairs belong in the relevant quickstart or release notes. Every changed distribution needs a new version because TestPyPI artifacts are immutable; do not raise the version of an unchanged package. The installer retries twice with two-minute waits for TestPyPI propagation and never falls back to an older candidate. After the workflow passes, the maintainer manually installs the TestPyPI packages and verifies the changed behavior and critical flows before merging the pull request to `main`. Do not push directly to `dev`, and do not run these paid provider calls as part of a deterministic PR matrix or multiply them across Python versions.

Infomaniak package changes use a separate post-publish lane. It pins the Core
and provider versions, downloads the wheels from TestPyPI, and logs their
SHA-256 digests. The lane installs both wheels and runs the applicable shared
E2E scenarios and the deterministic PDF rejection check. The lane requires the
`INFOMANIAK_API_KEY` and `INFOMANIAK_PRODUCT_ID` repository secrets. Confirm
the hosted generation or combined limit in T001 before staging. The catalog
establishes a 256,000-token input limit, and the local registry values are
provisional. After candidate validation and promotion to `main`, publish with
`v<core-version>` for Core and
`infomaniak-v<provider-version>` for the provider package.

For the current Mistral lane, the post-publish exact-candidate gate runs only
after the staging PR merges to protected `dev`. It uses the changed TestPyPI
artifacts, provides only `MISTRAL_API_KEY`, asserts the Z.ai distribution is
absent, and runs all applicable shared and package-local E2E scenarios for
native Mistral models, hosted GLM Flash, and hosted DeepSeek Flash. The existing
workflow handles TestPyPI propagation and rejects older candidates. Do not add
a Z.ai lane or run paid Mistral calls in PR matrices.

## Provider-key safety

- Keep keys in local environment variables, an ignored local `.env`, or GitHub Actions Secrets.
- Never commit keys or place them in fixtures, examples, issue reports, logs, CI artifacts, or documentation.
- Review `git diff` before sharing changes or artifacts.
- Treat reasoning output, tool arguments, and `--dump-raw` SSE payloads as potentially sensitive. Redact them before sharing.
- Do not add provider credentials to a test just to make it pass locally.

## Registry verification

### Model developer and API provider

`organization` identifies the model developer. `service_provider` selects the API integration
and model profile; it defaults to `organization` when omitted. Review and test that profiles,
credentials and evidence follow the selected provider for native and hosted models alike.
Preserve public model identity and omitted-provider compatibility, and never borrow another
provider's profile when the selected provider's metadata is missing.

Apply these identity rules to native and hosted profiles for every provider. When the provider
confirms a new API identifier refers to the same model, keep the public registry key and set
`provider_model` on that profile. Verify the outgoing identifier in synchronous and asynchronous
ordinary and streaming requests, and verify the applicable pricing. If the original model is
retired or its identifier now routes to a different model, remove its verified profile and leave
replacement selection to the caller. The SDK must not substitute models automatically. Deprecation
alone does not require removal while the original model is still served.

### Verified model facts

For every registry-data update, verify the model identifier, context window,
output-limit meaning, tier boundaries, reasoning
capabilities, request rules, exceptions, aliases, and deprecation status against
the provider's official documentation. Record source links, verification date,
and applicable API, region, currency, and pricing context in review evidence.
Do not infer unpublished support, counts, or rates.

Keep exact limits, allowed sets, and prices in their structured registry fields.
If official documentation publishes only a combined input/output context budget,
the registered `max_output_tokens` value may be a shared-budget upper bound; it
must not be documented as an independent or attainable generation maximum.
Provider-specific support documentation must explicitly say when no independent
generation cap is published. For such a model, ensure the prompt plus requested
`max_tokens` fits within the documented combined context budget. Registered
limits remain verified positive integers, and tier boundaries remain pricing
thresholds only.

### Exact-model exceptions and evidence

1. Every first-party model in Core or an organization package must contain an
   explicit `capability_exceptions` list, including `[]` when no exception
   applies. Each entry has `capability_id`, `behavior_id`, and descriptive
   `behavior`. Legacy third-party registration may omit a profile, but that
   does not establish conformance.
2. Keep exact values in their owning fields, such as
   `reasoning_capability.allowed_values` or `request_rules`. Reuse semantic,
   value-independent behavior IDs across organizations: `pass` means the adapter
   preserves the baseline despite a provider deviation, and `unsupported`
   means the capability is wholly unsupported. Reuse other established behavior
   IDs; add a custom ID only when existing behavior and structured metadata
   cannot express the result. Never store pytest node IDs in a registry.
3. Preserve deterministic positive evidence for supported behavior and add
   focused fixture or mocked-transport evidence for each changed exception,
   including adapter compensation for `pass`. Derive expected values from the
   structured fields and verify preflight rejection or request transformation.
   Always-on Core invariants cannot be disabled by model exceptions.
4. For capabilities backed by shared E2E scenarios, update the test-only map
   [tests/capability_scenarios.py](tests/capability_scenarios.py).
   `BASELINE_SCENARIOS` applies when no exception exists or its ID is `pass`.
   `EXCEPTION_SCENARIOS` maps a non-`pass` behavior to shared or package-local
   replacement evidence, keyed by `(capability_id, behavior_id, organization)`;
   `organization=None` supplies a shared route. `ALWAYS_ON_SCENARIOS` retains
   unconditional evidence. This map covers existing scenarios, not every
   capability or every repository test, and is not a runtime routing mechanism.
5. Use the existing `e2e_capability` marker and exact-model parameters when
   attaching evidence to a routed scenario. Reuse shared tests and add a
   package-local replacement only when needed to prove the declared behavior.
   A routed non-`pass` exception must resolve to exactly one collected evidence
   scenario. Missing profiles, unknown scoped behaviors, missing or duplicate
   evidence, and contradictions with structured metadata must fail deterministic
   validation.

Run the focused profile and routing checks without provider keys:

```bash
python -m pytest -q -m unit tests/unit/llm_registry/test_model_profile.py tests/unit/llm_registry/test_model_profile_inventory.py tests/unit/conformance/test_capability_selection.py
```

Then perform [credential-free collection](#credential-free-collection) for each
affected provider. Changes to provider behavior should update the relevant
compatibility guide; detailed exception inventories remain in the registries.

### Sources and automatic cache pricing

Registry token estimates cover ordinary input/output and verified automatic
cache reads or separately priced automatic cache writes. For each cache rate,
verify the exact response count fields, whether input includes or excludes the
cache component, and any tier or dispatch-time conditions. Unreported counts
remain unknown unless an applicable documented provider contract establishes a
default; invalid or contradictory counts and unverified rates remain unknown.
An explicitly reported zero remains zero. Verify provider defaults against
official API and schema sources and add deterministic coverage for changed
semantics and preserved unknown cases. Keep non-token charges separate and leave
calculated totals unavailable when an incurred component cannot be fully priced.
Do not activate or record opt-in cache controls, selectable TTLs, or storage
rates. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/)
for incomplete cost behavior.

Update the root manifest's `effective_date` whenever the built-in core registry
data changes, and keep the source list below current for both core and plugin
organizations.

| Provider | Registry source | Official sources |
| --- | --- | --- |
| OpenAI | `src/llm_api_adapter/llm_registry/organizations/openai.json` | [Model catalog](https://developers.openai.com/api/docs/models) and [API pricing](https://developers.openai.com/api/docs/pricing) |
| Anthropic | `src/llm_api_adapter/llm_registry/organizations/anthropic.json` | [Models overview](https://platform.claude.com/docs/en/about-claude/models/overview), [Claude API pricing](https://platform.claude.com/docs/en/about-claude/pricing), [effort](https://platform.claude.com/docs/en/build-with-claude/effort), and [model deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations) |
| Google | `src/llm_api_adapter/llm_registry/organizations/google.json` | [GenerateContent and usage metadata](https://ai.google.dev/api/generate-content), [Gemini models](https://ai.google.dev/gemini-api/docs/models), [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing), [Gemini thinking](https://ai.google.dev/gemini-api/docs/generate-content/thinking), [deprecations](https://ai.google.dev/gemini-api/docs/deprecations), and [ProtoJSON field presence rules](https://protobuf.dev/programming-guides/json/#presence-and-default-values) |
| Mistral | `packages/organizations/mistral/src/llm_api_adapter_mistral/registry/organizations/mistral.json` | [Model cards](https://docs.mistral.ai/models/), [pricing](https://docs.mistral.ai/inference/pricing), [reasoning](https://docs.mistral.ai/studio/conversations/reasoning), and [model lifecycle](https://docs.mistral.ai/inference/model-lifecycle) |
| xAI | `packages/organizations/xai/src/llm_api_adapter_xai/registry/organizations/xai.json` | [Models](https://docs.x.ai/developers/models), [pricing](https://docs.x.ai/developers/pricing), and [reasoning](https://docs.x.ai/developers/model-capabilities/text/reasoning) |
| Qwen | `packages/organizations/qwen/src/llm_api_adapter_qwen/registry/organizations/qwen.json` | [Models](https://help.aliyun.com/en/model-studio/models), [Anthropic-compatible Messages API](https://help.aliyun.com/en/model-studio/anthropic-api-messages), [pricing](https://help.aliyun.com/en/model-studio/model-pricing), and [context caching](https://help.aliyun.com/en/model-studio/context-cache) |
| Kimi | `packages/organizations/kimi/src/llm_api_adapter_kimi/registry/organizations/kimi.json` | [Models](https://platform.kimi.ai/docs/models), [Chat Completions API](https://platform.kimi.ai/docs/api/chat), and [pricing](https://platform.kimi.ai/docs/pricing/chat) |
| DeepSeek | `packages/organizations/deepseek/src/llm_api_adapter_deepseek/registry/organizations/deepseek.json` | [Models and pricing](https://api-docs.deepseek.com/quick_start/pricing/), [Responses API](https://api-docs.deepseek.com/guides/responses_api/), [Vision](https://api-docs.deepseek.com/guides/vision/), and [context caching](https://api-docs.deepseek.com/guides/kv_cache/) |
| Z.ai | `packages/organizations/zai/src/llm_api_adapter_zai/registry/organizations/zai.json` | [Models](https://docs.z.ai/guides/overview/models), [Chat Completions API](https://docs.z.ai/api-reference/llm/chat-completion), and [pricing](https://docs.z.ai/guides/overview/pricing) |

Token estimates exclude batch, flex, priority, modality-specific, provider-hosted
tool, and negotiated-volume charges. Record an unsupported rate as an explicit
limitation instead of silently applying a text rate. Separately metered
operations use their own verified rates and `cost_breakdown`.

## Reasoning smoke script

`scripts/reasoning_smoke.py` is a manual live check, not part of the pytest E2E suite or CI. It uses the default dog-and-potato prompt unless another prompt is supplied:

```powershell
python scripts/reasoning_smoke.py `
  --provider openai `
  --model gpt-5.6-sol `
  --require-reasoning `
  --dump-raw
```

Use `--prompt` to test another task. The script prints reasoning summaries and visible answers as they arrive and can dump raw provider events for diagnostics. Raw output may contain model-generated reasoning, tool arguments, or other sensitive response data; keep it local and redact it before sharing.

## Documentation maintenance

- Keep README focused on the public package contract, installation, and user-facing examples.
- Keep version-specific changes and migration notes in GitHub release descriptions.
- Keep contributor setup, test commands, provider-key rules, CI details, and release procedures in this guide.
- When public behavior, provider mappings or test workflows change, update the relevant README, package guides and contributor instructions alongside the tests.
- When structured-output behavior changes, update the README's portable-profile contract, the organization-package READMEs, and deterministic conformance tests together. Do not claim arbitrary JSON Schema compatibility.
- Examples must not require credentials merely to import. Live calls should be explicit and documented.

## Release flow

1. Confirm the version and release notes for every changed distribution describe the user-visible changes.
2. Run the same deterministic unit-then-integration sequence used by the main CI workflow, without provider keys:

   ```bash
   python tests/tests_runner.py
   python -m pytest -v -m unit packages/organizations/mistral/tests
   python -m pytest -v -m integration packages/organizations/mistral/tests
   python -m pytest -v -m unit packages/organizations/xai/tests
   python -m pytest -v -m integration packages/organizations/xai/tests
   python -m pytest -v --ignore=packages/organizations/kimi/tests/e2e -m unit packages/organizations/kimi/tests
   python -m pytest -v --ignore=packages/organizations/kimi/tests/e2e -m integration packages/organizations/kimi/tests
   python -m pytest -v --ignore=packages/organizations/deepseek/tests/e2e -m unit packages/organizations/deepseek/tests
   python -m pytest -v --ignore=packages/organizations/deepseek/tests/e2e -m integration packages/organizations/deepseek/tests
   python -m pytest -v -m "unit or integration" packages/organizations/infomaniak/tests
   ```

   The dev workflow collects coverage separately while running its unit and integration jobs.

3. Build and inspect the core distribution and each changed organization package:

   ```bash
   python -m pip install build
   python -m build
   # Run for each changed organization package:
   python -m build packages/organizations/mistral
   python -m build packages/organizations/xai
   python -m build packages/organizations/kimi
   python -m build packages/organizations/deepseek
   ```

4. Open or update the staging pull request to protected `dev` with the exact candidate commit. Wait for review and the deterministic dev CI to pass.
5. Before merging the staging pull request, the maintainer may explicitly authorize a manual E2E preflight. Use the affected provider's marker and record sanitized results. Verify only the required environment variables are present and never place credentials in commands. The post-publish lane remains the final release gate.
6. Merge the staging pull request to `dev`. The dev release workflow automatically publishes only changed distributions to TestPyPI, then installs the exact candidate artifacts in clean environments and runs every applicable shared and package-local scenario in the affected provider lanes. Core organization lanes run independently; provide the matching key for each through CI Secrets only. Final E2E remains pending until these artifacts exist and the post-publish lanes pass.
7. After the E2E jobs pass, the maintainer manually installs the changed package set from TestPyPI. For Mistral, verify the public installation path:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \\
     --extra-index-url https://pypi.org/simple \\
     "llm-api-adapter[mistral]==<core-version>" \\
     "llm-api-adapter-mistral==<mistral-version>"
   ```

   For xAI, include the transports used by the release candidate:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \\
     --extra-index-url https://pypi.org/simple \\
     "llm-api-adapter[async,httpx]==<core-version>" \\
     "llm-api-adapter-xai==<xai-version>"
   ```

   For Kimi, install the exact candidate pair and the transports exercised by
   the release-candidate lane:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \\
     --extra-index-url https://pypi.org/simple \\
     "llm-api-adapter[async,httpx]==<core-version>" \\
     "llm-api-adapter-kimi[async,httpx]==<kimi-version>"
   ```

   For DeepSeek, install the exact candidate pair and the transports exercised
   by its release-candidate lane:

   ```bash
   pip install --index-url https://test.pypi.org/simple/ \\
     --extra-index-url https://pypi.org/simple \\
     "llm-api-adapter[async,httpx]==<core-version>" \\
     "llm-api-adapter-deepseek[async,httpx]==<deepseek-version>"
   ```

   For Infomaniak, install the exact candidate pair and transports exercised by
   the release lane:

   ```bash
   python -m pip --isolated download --no-deps --only-binary=:all: \\
     --index-url https://test.pypi.org/simple/ --dest candidates \\
     "llm-api-adapter==<core-version>" \\
     "llm-api-adapter-infomaniak==<provider-version>"
   python -m pip install "candidates/llm_api_adapter-<core-version>-<python-tag>-<abi-tag>-<platform-tag>.whl[infomaniak,async,httpx]" \\
     "candidates/llm_api_adapter_infomaniak-<provider-version>-<python-tag>-<abi-tag>-<platform-tag>.whl"
   ```

   The post-publish job requires the `INFOMANIAK_API_KEY` and
   `INFOMANIAK_PRODUCT_ID` repository secrets. Keep all secret values out of
   commands, examples, and logs.
   Then verify the changed behavior, critical flows, and absence of regressions.
8. After the post-publish E2E jobs pass, the maintainer opens the pull request to `main`. Wait for main review and deterministic CI to pass, then merge the verified pull request.
9. After the pull request is merged, create one final tag for each changed distribution: `v<core-version>` for the core package, `mistral-v<mistral-version>` for Mistral, `xai-v<xai-version>` for xAI, `kimi-v<kimi-version>` for Kimi, `deepseek-v<deepseek-version>` for DeepSeek, and `infomaniak-v<provider-version>` for Infomaniak. The tags may point to the same commit. The main workflow publishes only the distribution selected by its tag.

Keep the post-publish E2E gate separate from pull-request jobs and Python-version
matrices. Each lane receives only its matching provider credential. Local builds
and pre-merge manual runs do not replace the final check against exact TestPyPI
artifacts.

To keep this gate maintainer-controlled, protect `dev` with an active repository ruleset that targets only `dev`, requires a pull request before merging, restricts updates, blocks force pushes, and grants bypass only to the approved repository administrators. The `Require a pull request before merging` rule is essential: `Restrict updates` alone still permits an administrator to push directly to `dev`.
