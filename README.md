# LLM API Adapter Python SDK

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/llm-api-adapter?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/llm-api-adapter)
[![Tests](https://github.com/Inozem/llm_api_adapter/actions/workflows/ci-main.yml/badge.svg)](https://github.com/Inozem/llm_api_adapter/actions/workflows/ci-main.yml)
[![Python versions](https://img.shields.io/pypi/pyversions/llm-api-adapter.svg)](https://pypi.org/project/llm-api-adapter/)
[![codecov](https://codecov.io/github/Inozem/llm_api_adapter/branch/dev/graph/badge.svg?token=T83ZPH1F7Z)](https://codecov.io/github/Inozem/llm_api_adapter)

LLM API Adapter is a lightweight, typed, provider-neutral Python SDK that calls provider APIs directly through a consistent chat interface. Its only required runtime dependency is `requests`. It supports synchronous and asynchronous requests, streaming, tools, structured output, image and document inputs, and normalized usage and errors. Start with the [SDK documentation](https://llm-api-adapter.dev/docs/) or its [quickstart](https://llm-api-adapter.dev/docs/quickstart/).

## Installation

Requires Python 3.10 or newer.

```bash
python -m pip install llm-api-adapter
```

For `achat()` and `astream_chat()`, install `llm-api-adapter[async]` to add HTTPX. For synchronous HTTPX, install `llm-api-adapter[httpx]` and pass `transport="httpx"`. Synchronous calls default to Requests. See the [installation guide](https://llm-api-adapter.dev/docs/installation/) for provider extras.

## First request

Set `OPENAI_API_KEY` in your environment. The example sends a request to OpenAI.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="openai",
    model="gpt-6.2-astra",
    api_key=os.environ["OPENAI_API_KEY"],
)
response = adapter.chat(
    messages=[UserMessage("Explain what a Python type hint does in one sentence.")],
    max_tokens=100,
)
print(response.content)
```

Browse the current [model catalog](https://llm-api-adapter.dev/models/) for published models, capabilities and pricing.

## Providers

Core includes OpenAI, Anthropic and Google Gemini. Other integrations are optional packages. The [provider index](https://llm-api-adapter.dev/providers/) links to setup instructions and model information.

- [OpenAI](https://llm-api-adapter.dev/providers/openai/) | [Anthropic](https://llm-api-adapter.dev/providers/anthropic/) | [Google Gemini](https://llm-api-adapter.dev/providers/google/)
- [Mistral](https://llm-api-adapter.dev/providers/mistral/) | [xAI](https://llm-api-adapter.dev/providers/xai/) | [Qwen](https://llm-api-adapter.dev/providers/qwen/)
- [Kimi](https://llm-api-adapter.dev/providers/kimi/) | [DeepSeek](https://llm-api-adapter.dev/providers/deepseek/) | [Z.ai](https://llm-api-adapter.dev/providers/zai/)
- [Infomaniak](packages/organizations/infomaniak/README.md)

## Streaming

`stream_chat()` and `astream_chat()` yield visible text. `on_delta` receives each text chunk. Successful completion invokes `on_done` with the finalized response. If you stop consuming early, close the stream with `contextlib.closing` or `contextlib.aclosing`. Early close or async cancellation closes the stream resources and skips successful finalization. Pass `timeout_s` to either method to set its request timeout. See the [streaming guide](https://llm-api-adapter.dev/docs/streaming/) for lifecycle details.

## Tool / Function Calling

Tool calls are returned in the normalized response format. Tool execution remains with your application, and tool-choice behavior depends on the selected provider and model. See the [tool calling guide](https://llm-api-adapter.dev/docs/tool-calling/).

## Structured Output

Structured output support and schema limits vary by provider and model. Check refusal and incomplete-response fields before using parsed output. See the [structured output guide](https://llm-api-adapter.dev/docs/structured-outputs/).

## Reasoning Support

Reasoning controls and returned reasoning data are model-specific. Unsupported settings may be omitted with a warning, and reasoning content is opt-in where supported. See the [reasoning guide](https://llm-api-adapter.dev/docs/reasoning/).

## Vision Input

Use `ImagePart` with a URL or image bytes in a `UserMessage`. Supported forms vary by provider and model. Kimi accepts inline image bytes or data URIs, and rejects public image URLs. See the [image input guide](https://llm-api-adapter.dev/docs/vision/) and [Kimi provider guide](https://llm-api-adapter.dev/providers/kimi/).

## Document Input

Use `DocumentPart` for PDF input when the selected provider and model support that form. URL and byte support differ across integrations. Kimi rejects PDF URLs and bytes. See the [PDF input guide](https://llm-api-adapter.dev/docs/pdf-input/) and [Kimi provider guide](https://llm-api-adapter.dev/providers/kimi/).

### PDF from bytes

Install the optional `llm-api-adapter[deepseek]` integration, then read the PDF as bytes and pass it as a `DocumentPart`. Consult the [DeepSeek provider guide](https://llm-api-adapter.dev/providers/deepseek/) for route-specific limits and billing.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="deepseek",
    model="deepseek-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
)

with open("report.pdf", "rb") as pdf_file:
    pdf_bytes = pdf_file.read()

response = adapter.chat(
    messages=[UserMessage(
        "Summarize this report.",
        files=[DocumentPart(data=pdf_bytes, media_type="application/pdf")],
    )],
    max_tokens=200,
)
print(response.content)
```

## Token Usage and Pricing

Usage fields reflect provider-reported counts. Missing values remain unknown. Costs may be reported by the provider or estimated from registered standard rates, and are not provider invoices. Non-token metered operations are reported separately. Incomplete data can leave a cost unset. See the [usage and cost guide](https://llm-api-adapter.dev/docs/usage-and-cost/).

## Handling Errors

Catch SDK errors around requests and handle provider, configuration, transport, and structured-output failures as appropriate. Google Gemini's `DEADLINE_EXCEEDED` maps to `LLMAPITimeoutError`. Refusal or incomplete-response fields should be checked before consuming generated content. For custom error rules and provider error metadata, see the [OpenAI-compatible error details](https://github.com/Inozem/llm_api_adapter/blob/main/OPENAI_COMPATIBLE.md#custom-error-rules) and [Messages error details](https://github.com/Inozem/llm_api_adapter/blob/main/ANTHROPIC_COMPATIBLE.md#custom-error-rules), plus the [error handling guide](https://llm-api-adapter.dev/docs/error-handling/).

## Conversation history

Include each turn the model should consider in the supplied message history. `previous_response` is an optional provider optimization. Adapters without support for it use the supplied history.

## Compatible endpoints

Use `openai_compatible` with an explicit `base_url` for Chat Completions or Responses endpoints. Set `api_variant="responses"` to select Responses. Use `anthropic_compatible` for Messages endpoints with its own explicit `base_url`. Check the endpoint's documented support for each capability you use. See the website's [compatible endpoints setup guide](https://llm-api-adapter.dev/docs/compatible-endpoints/), plus the [OpenAI-compatible protocol details](https://github.com/Inozem/llm_api_adapter/blob/main/OPENAI_COMPATIBLE.md) and [Messages protocol details](https://github.com/Inozem/llm_api_adapter/blob/main/ANTHROPIC_COMPATIBLE.md).

## Logging

The SDK uses Python's standard `logging` module and leaves handler setup to your application. Keep HTTP-level debug detail safe by limiting it to development.

## Related project

[`llm-api-resilience`](https://github.com/Inozem/llm_api_resilience) builds on this adapter for production applications that need retries, provider failover, circuit breakers and tool-session recovery.

## Adoption

[Vertec](https://www.vertec.com/en-ch/kb/llm-client/) bundles LLM API Adapter with Vertec Cloud Suite and On-Premises for custom Python extensions.

## Contributing

Repository setup, mocked tests, documentation guidance and release workflow are in the [contribution guide](https://github.com/Inozem/llm_api_adapter/blob/main/CONTRIBUTING.md).

## License

This project is licensed under the MIT License. Read the [license file](https://github.com/Inozem/llm_api_adapter/blob/main/LICENSE).
