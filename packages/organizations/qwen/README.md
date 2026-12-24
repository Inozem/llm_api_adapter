# Qwen Model Studio integration for LLM API Adapter

The Qwen integration connects Python applications to Qwen Model Studio workspaces in Frankfurt Global.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[qwen]"
```

## First request

Set `QWEN_API_KEY` and `QWEN_WORKSPACE_ID` for a Frankfurt Global workspace. Pass that workspace ID on every request.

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

See the [Qwen provider guide](https://llm-api-adapter.dev/providers/qwen/) for model details.
