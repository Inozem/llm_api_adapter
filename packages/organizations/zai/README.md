# Z.ai integration for LLM API Adapter

The Z.ai integration lets Python applications call GLM models through LLM API Adapter.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[zai]"
```

## First request

Set `ZAI_API_KEY` in your environment, then make a chat request.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="zai",
    model="glm-5.3-flash",
    api_key=os.environ["ZAI_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
)
print(response.content)
```

See the [Z.ai provider guide](https://llm-api-adapter.dev/providers/zai/) for model details.
