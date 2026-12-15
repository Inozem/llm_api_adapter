# Mistral integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple LLM providers through one interface.

This optional integration supports synchronous and asynchronous requests to Mistral and models hosted through Mistral.

## Installation

Requires Python 3.10 or newer. Find the Core package on [PyPI](https://pypi.org/project/llm-api-adapter/) and install its `mistral` extra.

```bash
python -m pip install "llm-api-adapter[mistral]"
```

Install the Mistral package directly if you manage Core separately.

```bash
python -m pip install llm-api-adapter-mistral
```

For asynchronous calls, install `llm-api-adapter[mistral,async]`, which adds `httpx`. For synchronous HTTPX transport, install `llm-api-adapter[mistral,httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests.

## First request

Set `MISTRAL_API_KEY` in your environment. This example uses the native Mistral API.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="mistral",
    model="mistral-large-4",
    api_key=os.environ["MISTRAL_API_KEY"],
)

response = adapter.chat(messages=[UserMessage("Explain retrieval-augmented generation.")])
print(response.content)
```

See the [current list of supported Mistral models and hosted routes](https://llm-api-adapter.dev/providers/mistral/).

## Model behavior and routing

Mistral models use `organization="mistral"` and the native Responses API by default. To customize the native `MistralAdapter`, pass the complete Responses resource URL as `endpoint`. The adapter uses that URL as supplied.

For hosted GLM, use `organization="zai"`, `service_provider="mistral"`, and your Mistral API key. For hosted DeepSeek, use `organization="deepseek"`, `service_provider="mistral"`, and your Mistral API key. The hosted DeepSeek model ID is `deepseek-v4-1-flash-1017`. Omitting `service_provider` selects the developer's direct integration, which uses `deepseek-flash` for DeepSeek. Pass the full conversation history on every request, including assistant tool calls and matching tool results.

## PDF input

`DocumentPart` accepts PDF URLs, bytes, and data URLs. Mistral OCR charges per page, with the charge reported separately in `response.cost_breakdown`. See the [PDF input guide](https://llm-api-adapter.dev/docs/pdf-input/).

## Usage and cost

When available, `cost_total` includes model token costs and OCR costs. Incomplete pricing, missing or invalid page counts, or currency mismatches leave `cost_total` unset. Known OCR charges remain visible in `response.cost_breakdown`. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
