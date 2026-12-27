# DeepSeek integration for LLM API Adapter

LLM API Adapter provides a typed Python interface for synchronous and asynchronous calls to the DeepSeek Responses API.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[deepseek]"
```

<a id="quick-start"></a>
## First request

Set `DEEPSEEK_API_KEY` in your environment, then make a first request.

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

See the [DeepSeek provider guide](https://llm-api-adapter.dev/providers/deepseek/) for model details.
