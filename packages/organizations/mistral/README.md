# Mistral integration for LLM API Adapter

The Mistral integration lets Python applications call Mistral native and hosted models through LLM API Adapter.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[mistral]"
```

## First request

Set `MISTRAL_API_KEY` in your environment, then make a request to Mistral.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="mistral",
    model="mistral-large-4",
    api_key=os.environ["MISTRAL_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
)
print(response.content)
```

See the [Mistral provider guide](https://llm-api-adapter.dev/providers/mistral/) for model details.
