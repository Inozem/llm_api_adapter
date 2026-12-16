# Z.ai integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple LLM providers through one interface.

This optional integration supports synchronous and asynchronous requests to Z.ai's GLM models.

## Installation

Requires Python 3.10 or newer. Find the Core package on [PyPI](https://pypi.org/project/llm-api-adapter/) and install its `zai` extra.

```bash
python -m pip install "llm-api-adapter[zai]"
```

Install the Z.ai package directly if you manage Core separately.

```bash
python -m pip install llm-api-adapter-zai
```

For asynchronous calls, install `llm-api-adapter[zai,async]`, which adds `httpx`. For synchronous HTTPX transport, install `llm-api-adapter[zai,httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests.

## First request

Set `ZAI_API_KEY` in your environment before making a request.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="zai",
    model="glm-5.3-flash",
    api_key=os.environ["ZAI_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
)
print(response.content)
```

See the [current list of supported Z.ai models](https://llm-api-adapter.dev/providers/zai/).

## Routing and requests

Use `organization="zai"` with `ZAI_API_KEY` for requests directly to Z.ai. For GLM models hosted by Mistral, use the Mistral package with `service_provider="mistral"` and `MISTRAL_API_KEY`.

Streaming is lazy, so validation and request errors can occur while consuming the iterator. Handle errors around iteration and keep mutable request inputs unchanged until consumption finishes. See the [streaming guide](https://llm-api-adapter.dev/docs/streaming/).

## Tools, reasoning and inputs

Function tools support `tool_choice="auto"` with at most 128 declarations. Omit `parallel_tool_calls`. Other tool choices and explicit `parallel_tool_calls` are rejected before a request. The SDK returns function calls to your application and does not execute them. Requests are not retried automatically.

These models cannot disable reasoning, so `reasoning_level="none"` uses the minimum registered effort and emits a warning.

Image inputs accept URLs, bytes and data URLs. PDF and other document inputs are unsupported and rejected before a request. Portable structured output with JSON Schema or Pydantic is unsupported and rejected before a request.

Send the full conversation history with each request, including assistant tool calls and their results.

## Usage and cost

Usage and cost depend on provider-reported token counts. The SDK estimates token costs from registered prices, which are not provider invoices. A reported cache-read count is needed to calculate input cost accurately.

When Z.ai omits the cache-read count, `cost_input` and the estimated `cost_total` remain unknown, though a known `cost_output` can still be available. Cache writes and cache controls are unsupported. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
