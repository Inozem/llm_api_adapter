# xAI Grok integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple LLM providers through one interface.

This optional integration uses xAI's Responses API for synchronous and asynchronous calls.

## Installation

Requires Python 3.10 or newer. Find the Core package on [PyPI](https://pypi.org/project/llm-api-adapter/) and install its `xai` extra.

```bash
python -m pip install "llm-api-adapter[xai]"
```

Install the xAI package directly if you manage Core separately.

```bash
python -m pip install llm-api-adapter-xai
```

For asynchronous calls, install `llm-api-adapter[xai,async]`, which adds `httpx`. For synchronous HTTPX transport, install `llm-api-adapter[xai,httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests.

## First request

Set `XAI_API_KEY` in your environment.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="xai",
    model="grok-4.7",
    api_key=os.environ["XAI_API_KEY"],
)

response = adapter.chat(messages=[UserMessage("Explain retrieval-augmented generation.")])
print(response.content)
```

See the [current list of supported xAI models](https://llm-api-adapter.dev/providers/xai/).

## Reasoning and structured output

Reasoning cannot be disabled. Setting it to `"none"` warns and uses the registered minimum. On `grok-4.5`, `xhigh` maps to high behavior. Set `capture_reasoning=True` to expose returned reasoning. See the [reasoning guide](https://llm-api-adapter.dev/docs/reasoning/).

The SDK applies Core portable JSON Schema checks plus xAI-specific restrictions. It rejects boolean property schemas, empty `enum` or `anyOf`, `minContains` and `maxContains`, tuple `items` arrays, and unsupported regular expressions. See the [structured output guide](https://llm-api-adapter.dev/docs/structured-outputs/).

## Conversations, files, and costs

Send the full conversation history with each request, including assistant tool calls and their results. xAI stores responses server-side by default. See xAI's [security FAQ](https://docs.grok.com/developers/faq/security).

Images accept URLs, inline data URIs or bytes.

### PDF input

Add `DocumentPart(url=...)` or `DocumentPart(data=pdf_bytes, media_type="application/pdf")` to `UserMessage.files`. PDF URLs pass through unchanged. Uploaded PDF bytes expire after 24 hours. With Zero Data Retention enabled for your team, you cannot upload PDF bytes or attach files by ID. PDF requests may incur file storage and tool charges in addition to token charges. See the [PDF input guide](https://llm-api-adapter.dev/docs/pdf-input/).

### Usage and cost

A provider-reported USD total can populate `cost_total`, while xAI's token component costs remain unavailable because the total is not itemized. Reported cache reads are input subsets and are priced once. Missing cache usage details leave estimated input and total costs unavailable. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
