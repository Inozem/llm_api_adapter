# llm-api-adapter-xai

Optional xAI organization package for [LLM API Adapter](https://github.com/Inozem/llm_api_adapter/). It uses xAI's Responses API.

## Installation

Install through the Core extra:

```bash
pip install "llm-api-adapter[xai]"
```

Or install the organization package separately:

```bash
pip install llm-api-adapter-xai
```

Async methods require HTTPX:

```bash
pip install "llm-api-adapter[xai,async]"
```

Requests is the default sync transport. For synchronous HTTPX, install `llm-api-adapter[xai,httpx]` and pass `transport="httpx"`. The package declares `llm-api-adapter>=0.10.0,<1.0.0` for base, async, and HTTPX modes.

## Quick start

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

## Native support

The registered models are `grok-4.7`, `grok-4.6`, and `grok-4.5`. All support sync/async chat and streaming, application tools, JSON Schema/Pydantic output, images, and PDF inputs. Reasoning cannot be disabled: `"none"` warns and uses the registered minimum. `grok-4.5` maps `xhigh` to high behavior. `capture_reasoning=True` exposes returned reasoning. See the [xAI registry](https://github.com/Inozem/llm_api_adapter/blob/main/packages/organizations/xai/src/llm_api_adapter_xai/registry/organizations/xai.json) for exact model profiles and the [Structured Output guide](https://github.com/Inozem/llm_api_adapter/#structured-output) for the common schema contract.

The SDK applies Core portable schema checks plus local restrictions. It rejects boolean property schemas, empty `enum` or `anyOf`, `minContains`/`maxContains`, tuple `items` arrays, and unsupported regular expressions. xAI documentation lists `minContains` and `maxContains` as accepted without enforcement; see its [structured-output documentation](https://docs.x.ai/developers/model-capabilities/text/structured-outputs).

## Conversations, files, and costs

Provide the full `messages` history, including assistant tool calls and `ToolMessage` results. `previous_response` is accepted but ignored; the adapter omits `previous_response_id` and `store`. xAI stores Responses server-side by default. Zero Data Retention blocks new Files API uploads and `file_id` attachments; see xAI's [security FAQ](https://docs.grok.com/developers/faq/security).

Images accept URLs, inline data URIs, or bytes. PDF URLs pass through unchanged. The adapter uploads PDF bytes as provider-owned files with a 24-hour expiry, preserves application-supplied URLs and file IDs, and performs no OCR or local extraction. PDF requests activate xAI's `attachment_search` and may incur tool-invocation and file-storage charges in addition to token charges. See xAI's [file documentation](https://docs.x.ai/developers/files/managing-files) and [file-search pricing](https://docs.x.ai/developers/pricing).

Byte-backed PDF chat and streaming can fail before sending a request with synchronous HTTPX 0.28.1. Use the default Requests transport for synchronous PDF bytes; source-local Requests and true-async PDF mocks passed. HTTPX behavior here is observed for that tested version.

Reported cache reads are input subsets and are priced once. A valid `usage.cost_in_usd_ticks` supplies the authoritative USD total; token component costs remain unknown because xAI does not itemize that total. Without required cache usage details, estimated input and total costs remain unknown. See the shared [usage and pricing guide](https://github.com/Inozem/llm_api_adapter/#token-usage-and-pricing).
