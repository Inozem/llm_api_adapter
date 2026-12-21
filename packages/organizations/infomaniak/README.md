# Infomaniak AI Services integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple
LLM providers through one interface.

This optional integration uses Infomaniak AI Services' Chat Completions API for
Apertus 1.5 70B, Kimi K2.6, and Mistral Small 4 and is available as a local
preview during release preparation. Select Apertus with `organization="swiss-ai"`
and `model="apertus-v1.5-70b"`, Kimi with `organization="kimi"` and
`model="kimi-k2.6"`, or Mistral Small 4 with `organization="mistral"` and
`model="mistral-small-2603"`.

## Installation

Requires Python 3.10 or newer. From the repository root, install the current
source checkout:

```bash
python -m pip install -e .
python -m pip install -e packages/organizations/infomaniak
```

After publication, install the Core extra with
`python -m pip install "llm-api-adapter[infomaniak]"`. Install
`llm-api-adapter-infomaniak` directly when you manage Core separately. Add
Core's `[async]` extra for asynchronous calls or `[httpx]` for synchronous
HTTPX transport. For synchronous HTTPX, pass `transport="httpx"`. Synchronous
calls otherwise use Requests.

## First request

Create an Infomaniak API token with the `ai-tools` scope and access to the AI
Services product. Set the token as `INFOMANIAK_API_TOKEN` and set
`INFOMANIAK_PRODUCT_ID` to the product ID. Supply it as `product_id` on every
operation. It must be a positive integer or a string containing only ASCII
digits and representing a positive value.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="kimi",
    service_provider="infomaniak",
    model="kimi-k2.6",
    api_key=os.environ["INFOMANIAK_API_TOKEN"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
    product_id=os.environ["INFOMANIAK_PRODUCT_ID"],
)
print(response.content)
```

## Routing and capabilities

Requests use the product-scoped Chat Completions route.

The package supports `chat`, `achat`, `stream_chat`, and `astream_chat`.
Pass the complete conversation history on each call. `previous_response` is
accepted for API consistency and ignored for conversation continuation.
Function tools support `tool_choice` values `auto`, `none`, `any`, and named
functions for Mistral Small 4. Apertus supports automatic and disabled tool
choice and serial calls. Parallel calls are rejected before transport. Kimi
K2.6 supports `any`, `none`, and named functions when tools are supplied.
Explicit `auto` and an omitted choice with
tools are rejected before transport. Omitting the choice remains valid for a
tool-free request. Structured output supports JSON Schema and typed Pydantic
responses. The application executes returned tools.

Images must be inline bytes or Base64 data URLs. External image URLs and PDF
inputs supplied as URLs or bytes are rejected before transport. Extract PDF
text before sending it. Set `reasoning_level` to choose reasoning effort and
`capture_reasoning=True` to include returned reasoning. See the shared
[tool calling](https://llm-api-adapter.dev/docs/tool-calling/),
[structured output](https://llm-api-adapter.dev/docs/structured-outputs/),
[vision](https://llm-api-adapter.dev/docs/vision/), and
[reasoning](https://llm-api-adapter.dev/docs/reasoning/) guides for the Core
interfaces.

## Limits

The published input ceilings of 100,000 tokens for Apertus and 256,000 tokens
for Kimi are provisionally used as each model's SDK output cap. The SDK checks
`max_tokens` against these caps. The hosted generation limits and combined
prompt/output budgets are still unconfirmed.

## Usage and cost

By default, the SDK estimates costs in CHF from reported usage. Missing or invalid
cache-read accounting can leave input and total estimates unset. A positive
cached-token count also requires a known cache rate. Independently priceable
components can remain available. A missing aggregate total allows costing when
reported components are sufficient and consistent. A contradictory total
leaves total usage and cost unset while valid component counts and costs remain
available. Caller-supplied rates are supported. See the shared
[usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
