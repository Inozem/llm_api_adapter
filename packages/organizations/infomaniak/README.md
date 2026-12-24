# Infomaniak AI Services integration for LLM API Adapter

The Infomaniak AI Services integration lets Python applications make synchronous and asynchronous requests to Infomaniak-hosted models.

## Installation (Python 3.10+)

```bash
python -m pip install "llm-api-adapter[infomaniak]"
```

## First request

Set `INFOMANIAK_API_KEY` and `INFOMANIAK_PRODUCT_ID` in your environment. The
token needs the `ai-tools` scope and access to AI Services. Pass the positive
product ID on every operation.

```python
import os

from llm_api_adapter.models.messages.chat_message import UserMessage
from llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter

adapter = UniversalLLMAPIAdapter(
    organization="zai",
    service_provider="infomaniak",
    model="glm-5.3-flash",
    api_key=os.environ["INFOMANIAK_API_KEY"],
)

response = adapter.chat(
    messages=[UserMessage("Explain retrieval-augmented generation.")],
    max_tokens=128,
    product_id=os.environ["INFOMANIAK_PRODUCT_ID"],
)
print(response.content)
```

See the [Infomaniak provider guide](https://llm-api-adapter.dev/providers/infomaniak/) for model details.
