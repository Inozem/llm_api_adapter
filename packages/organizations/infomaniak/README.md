# Infomaniak integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple
LLM providers through one interface.

This optional package supports synchronous and asynchronous Chat Completions
requests to Infomaniak AI Services.

## Installation

Requires Python 3.10 or newer. Install Core and Infomaniak from the repository
root.

```bash
python -m pip install -e .
python -m pip install -e packages/organizations/infomaniak
```

## First request

Set `INFOMANIAK_API_TOKEN` and `INFOMANIAK_PRODUCT_ID` in your environment. Each
call needs a positive `product_id` for the Infomaniak AI product.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="mistral",
    service_provider="infomaniak",
    model="mistral-small-2603",
    api_key=os.environ["INFOMANIAK_API_TOKEN"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
    product_id=os.environ["INFOMANIAK_PRODUCT_ID"],
)
print(response.content)
```

## Routing and inputs

Infomaniak routes this model through its OpenAI-compatible Chat Completions
endpoint. The SDK sends the wire model
`mistralai/Mistral-Small-4-119B-2603` to
`https://api.infomaniak.com/2/ai/{product_id}/openai/v1/chat/completions`.
Synchronous requests use Requests by default and can use HTTPX through transport
selection. Asynchronous `achat` requests use HTTPX. For local installation, add
the Core `async` extra for async calls, or the Core `httpx` extra for synchronous
HTTPX and pass `transport="httpx"`. The `stream_chat` and `astream_chat`
methods use the same transport choices and also require `product_id` on each
call.

Send the full supplied conversation history with each request. Images can be
supplied as bytes or Base64 data URLs. External image URLs and PDF inputs by URL
or bytes are rejected before transport. `previous_response` is accepted for
API consistency. Requests use the supplied message history.

The catalog confirms 256,000 input tokens. The local registry provisionally
sets both `context_window_tokens` and `max_output_tokens` to 256,000. The
combined budget and absence of a smaller generation cap are unverified
assumptions. T001 must verify the limits before staging or publication.

The verified reasoning control maps `reasoning_level="none"` to the provider's
off setting and `reasoning_level="high"` to its on setting. Other canonical
levels use the SDK's shared categorical projection to those two wire values.
Returned provider reasoning is included only when a call opts in with
`capture_reasoning=True`. Stream reasoning callbacks follow the same opt-in.

## Usage and cost

The registered standard rates are CHF 0.20 per million input tokens and CHF
0.75 per million output tokens. No cache tariff is registered. Provider-reported
token counts determine usage and cost.
