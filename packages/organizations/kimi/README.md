# Kimi integration for LLM API Adapter

The Kimi integration gives Python applications access to Kimi Chat Completions through LLM API Adapter.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[kimi]"
```

## First request

Set `KIMI_API_KEY` in your environment, then send a chat request.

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

See the [Kimi provider guide](https://llm-api-adapter.dev/providers/kimi/) for model details.
