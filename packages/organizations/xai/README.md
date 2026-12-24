# xAI Grok integration for LLM API Adapter

The xAI integration lets Python applications call Grok through the Responses API.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[xai]"
```

## First request

Set `XAI_API_KEY` in your environment, then request a response.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="xai",
    model="grok-4.7",
    api_key=os.environ["XAI_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
)
print(response.content)
```

See the [xAI provider guide](https://llm-api-adapter.dev/providers/xai/) for model details.
