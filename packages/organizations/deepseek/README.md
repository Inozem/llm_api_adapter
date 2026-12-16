# DeepSeek integration for LLM API Adapter

LLM API Adapter is a lightweight, typed Python SDK for direct calls to multiple LLM providers through one interface.

This optional integration supports synchronous and asynchronous calls to DeepSeek directly through its Responses API.

## Installation

Requires Python 3.10 or newer. Find the Core package on [PyPI](https://pypi.org/project/llm-api-adapter/) and install its `deepseek` extra.

```bash
python -m pip install "llm-api-adapter[deepseek]"
```

Install the DeepSeek package directly if you manage Core separately.

```bash
python -m pip install llm-api-adapter-deepseek
```

For asynchronous calls, install `llm-api-adapter[deepseek,async]`, which adds `httpx`. For synchronous HTTPX transport, install `llm-api-adapter[deepseek,httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests.

<a id="quick-start"></a>
## First request

Set `DEEPSEEK_API_KEY` in your environment.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="deepseek",
    model="deepseek-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=256,
)
print(response.content)
```

See the [current list of supported DeepSeek models](https://llm-api-adapter.dev/providers/deepseek/).

## Tool calling

Named tool selection or passing tool results disables reasoning because DeepSeek thinking does not support that combination. DeepSeek built-in tools are unsupported.

## Images and the file boundary

User messages accept image URLs, image bytes with a supported MIME type, and base64 data URIs for JPEG, PNG, GIF, or WebP. Image URLs may be up to 8,192 characters, inline image data up to 32 MiB per image, and each request may contain up to 600 images.

### PDF input

On the direct `deepseek-flash` route, provide PDF bytes with `DocumentPart(data=pdf_bytes, media_type="application/pdf")` or a base64 PDF data URI. Remote PDF URLs are rejected. Each request may include up to 20 nonempty PDFs of at most 100 MiB each. Each upload expires after one hour, and a PDF in conversation history is uploaded again with each request. See the [PDF input guide](https://llm-api-adapter.dev/docs/pdf-input/) for usage details.

## History and continuation privacy

Pass the full conversation history on every request, including assistant tool calls and results. When available, `previous_response` carries matching reasoning material for replay on a later request.

This private replay data stays out of visible text, exports, and logs. Set `capture_reasoning=True` only if you want DeepSeek reasoning summaries exposed through callbacks.

## Usage and cost

DeepSeek usage may omit counters needed to calculate input or total cost. When required usage or pricing context is unavailable, the SDK leaves the corresponding cost unknown rather than estimating missing values. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/) for reported usage and estimates.

PDF processing has a separate per-page charge, and a repeated upload may incur another page charge. Because the upload receipt has no usable page count, the SDK can show token costs after successful PDF processing but leaves `cost_total` unset.
