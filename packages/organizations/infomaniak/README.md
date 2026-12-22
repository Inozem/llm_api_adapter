# Infomaniak AI Services integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple
LLM providers through one interface.

This optional integration supports synchronous and asynchronous requests to
Apertus 1.5 70B, Kimi K2.6, Mistral Small 4, and GLM-5.3-Flash through
Infomaniak AI Services. It is available as a local preview during release
preparation.

## Installation

Requires Python 3.10 or newer. Find the Core package on
[PyPI](https://pypi.org/project/llm-api-adapter/). After publication, install
the Core extra with `python -m pip install "llm-api-adapter[infomaniak]"`. Install
`llm-api-adapter-infomaniak` directly when managing Core separately. For the
current source checkout, from the repository root run `python -m pip install -e .`
and `python -m pip install -e packages/organizations/infomaniak`. For async
calls, install Core's `[async]` extra. For synchronous HTTPX, install Core's
`[httpx]` extra and pass `transport="httpx"`.

## First request

Create a token with the `ai-tools` scope and access to the AI Services product.
Set `INFOMANIAK_API_KEY` and `INFOMANIAK_PRODUCT_ID` in your environment. Pass
the positive product ID on every operation.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="zai",
    service_provider="infomaniak",
    model="glm-5.3-flash",
    api_key=os.environ["INFOMANIAK_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
    product_id=os.environ["INFOMANIAK_PRODUCT_ID"],
)
print(response.content)
```

## Model behavior and inputs

Send the full conversation history with each request. Infomaniak ignores
`previous_response` for continuation. Apertus supports automatic and disabled
tool choice with serial calls. Kimi K2.6 supports `any`, `none`, and named
choices when tools are supplied, and rejects explicit `auto` or an omitted
choice when tools are supplied.

Images may be inline bytes with a media type or Base64 data URLs. External
image URLs and PDF inputs supplied as URLs or bytes are rejected before
transport. Extract PDF text before sending it.

See the shared [tool calling](https://llm-api-adapter.dev/docs/tool-calling/),
[structured output](https://llm-api-adapter.dev/docs/structured-outputs/),
[vision](https://llm-api-adapter.dev/docs/vision/), and
[reasoning](https://llm-api-adapter.dev/docs/reasoning/) guides.

## Limits

The published input ceilings of 100,000 tokens for Apertus and 256,000 tokens
for Kimi are used provisionally as their SDK `max_tokens` caps. GLM-5.3-Flash
has a published input ceiling of 400,000 tokens. The SDK provisionally uses
400,000 as its context-window value and `max_tokens` cap. Hosted generation
limits and combined prompt/output budgets remain unconfirmed for Apertus, Kimi,
and GLM-5.3-Flash.

## Usage and cost

The SDK estimates costs in CHF from reported usage. Missing cache-read counts
or positive cache reads without a published rate can leave input and total
estimates unset. See the shared
[usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
