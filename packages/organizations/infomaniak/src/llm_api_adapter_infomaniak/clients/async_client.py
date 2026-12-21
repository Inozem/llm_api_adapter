"""Infomaniak asynchronous compatible generation client."""

from llm_api_adapter.llms.error_mapping import ErrorRules
from llm_api_adapter.llms.openai_compatible.async_client import OpenAICompatibleAsyncClient

from ..errors import format_diagnostic
from .routing import build_api_root


class InfomaniakAsyncClient(OpenAICompatibleAsyncClient):
    @classmethod
    def _create_async_client(
        cls,
        *,
        api_key: str,
        product_id: object,
        error_rules: ErrorRules,
    ):
        client = super()._create_async_client(
            api_key=api_key,
            endpoint=build_api_root(product_id),
            error_rules=error_rules,
        )
        client._set_api_variant("chat_completions")
        client._set_diagnostic_formatter(
            lambda text: format_diagnostic(text, api_key=api_key)
        )
        return client
