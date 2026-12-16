# Kimi integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple LLM providers through one interface.

This optional integration uses Kimi's Chat Completions API for synchronous and asynchronous calls.

## Installation

Requires Python 3.10 or newer. Find the Core package on [PyPI](https://pypi.org/project/llm-api-adapter/) and install its `kimi` extra.

```bash
python -m pip install "llm-api-adapter[kimi]"
```

Install the Kimi package directly if you manage Core separately.

```bash
python -m pip install llm-api-adapter-kimi
```

For asynchronous calls, install `llm-api-adapter[kimi,async]`, which adds `httpx`. For synchronous HTTPX transport, install `llm-api-adapter[kimi,httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests.

## First request

Set `KIMI_API_KEY` in your environment.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="kimi",
    model="kimi-k3",
    api_key=os.environ["KIMI_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
)
print(response.content)
```

See the [current list of supported Kimi models](https://llm-api-adapter.dev/providers/kimi/).

## Reasoning and tools

Reasoning behavior depends on the model. K3 and K3.1 models cannot disable reasoning, while K2.6 accepts `none` or `enabled`. Use `capture_reasoning=True` to include returned reasoning in the response or `on_reasoning` for stream callbacks. See the [reasoning guide](https://llm-api-adapter.dev/docs/reasoning/).

Tool choice also depends on the model. K3 and K3.1 models support `auto`, `none` and `any`, while K2.6 supports `auto` and `none`. Named tool choice is unsupported. Omit `parallel_tool_calls` because explicit values are rejected. See the [tool calling guide](https://llm-api-adapter.dev/docs/tool-calling/).

## Conversations and files

Send the full conversation history with each request, including assistant tool calls and their results.

Images accept bytes or data URIs. Public image URLs and PDF `DocumentPart` inputs by URL or bytes are rejected before a request is sent. See the [image input guide](https://llm-api-adapter.dev/docs/vision/).

## Streaming

Streaming is lazy, so validation and request errors can occur while iterating. Catch errors around the `for` or `async for` loop. See the [streaming guide](https://llm-api-adapter.dev/docs/streaming/) and [error handling guide](https://llm-api-adapter.dev/docs/error-handling/).

## Usage and cost

Responses may include `Usage.cached_tokens` for cache reads and `Usage.cache_write_tokens` for automatic cache writes on K3 and K3.1 models. K2.6 has cache-read pricing only. Cache reads and writes are input subsets and are not counted twice. If a required usage count is missing, `cost_input` and `cost_total` remain `None`, while known output cost can still be exposed. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).
