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
- [Infomaniak](https://llm-api-adapter.dev/providers/infomaniak/)

## Documentation

- [Messages and chat](https://llm-api-adapter.dev/docs/messages-and-chat/) · [Streaming](https://llm-api-adapter.dev/docs/streaming/) · [Tool calling](https://llm-api-adapter.dev/docs/tool-calling/)
- [Structured output](https://llm-api-adapter.dev/docs/structured-outputs/) · [Reasoning](https://llm-api-adapter.dev/docs/reasoning/) · [Images](https://llm-api-adapter.dev/docs/vision/) · [PDF input](https://llm-api-adapter.dev/docs/pdf-input/)
- [Usage and cost](https://llm-api-adapter.dev/docs/usage-and-cost/) · [Error handling](https://llm-api-adapter.dev/docs/error-handling/) · [Compatible endpoints](https://llm-api-adapter.dev/docs/compatible-endpoints/)
- [OpenAI-compatible protocol and custom error rules](https://github.com/Inozem/llm_api_adapter/blob/main/OPENAI_COMPATIBLE.md#custom-error-rules) · [Messages protocol and custom error rules](https://github.com/Inozem/llm_api_adapter/blob/main/ANTHROPIC_COMPATIBLE.md#custom-error-rules)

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
