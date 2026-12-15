# Qwen Model Studio integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple LLM providers through one interface.

This optional integration supports synchronous and asynchronous calls to Qwen Model Studio in the Frankfurt Global region.

## Installation

Requires Python 3.10 or newer. Find the Core package on [PyPI](https://pypi.org/project/llm-api-adapter/) and install its `qwen` extra.

```bash
python -m pip install "llm-api-adapter[qwen]"
```

Install the Qwen package directly if you manage Core separately.

```bash
python -m pip install llm-api-adapter-qwen
```

For asynchronous calls, install `llm-api-adapter[qwen,async]`, which adds `httpx`. For synchronous HTTPX transport, install `llm-api-adapter[qwen,httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests.

## First request

Set `QWEN_API_KEY` and `QWEN_WORKSPACE_ID` in your environment. Pass the Frankfurt workspace as `workspace_id` on each request.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="qwen",
    model="qwen4-35b-a3b",
    api_key=os.environ["QWEN_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=1024,
    workspace_id=os.environ["QWEN_WORKSPACE_ID"],
)
print(response.content)
```

See the [current list of supported Qwen models](https://llm-api-adapter.dev/providers/qwen/).

## Model behavior and inputs

Qwen4 output limits depend on the thinking mode. See the [reasoning guide](https://llm-api-adapter.dev/docs/reasoning/) for the SDK's reasoning controls.

For schema output, include `JSON` in the prompt. The SDK validates the response locally. Forced tool choices retain the requested or default thinking mode on Qwen4. Qwen 3.7 and 3.8 disable thinking for forced `"any"` or named tools. Pass the full conversation history on each request, including tool calls and results. Images accept URL or byte inputs.

## PDF input

`qwen4-35b-a3b`, `qwen4-max`, `qwen3.8-max`, and `qwen3.8-flash` accept PDFs. Add them to `UserMessage.files` as `DocumentPart(url=...)` or `DocumentPart(data=pdf_bytes, media_type="application/pdf")`. Model Studio bills PDF parsing per page. A missing page count leaves total cost unknown. See the [PDF input guide](https://llm-api-adapter.dev/docs/pdf-input/).

## Usage and cost

Qwen4 cache reads and writes count toward input usage. Missing required usage or an unpriced incurred charge leaves total cost unknown. See the [Core usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
