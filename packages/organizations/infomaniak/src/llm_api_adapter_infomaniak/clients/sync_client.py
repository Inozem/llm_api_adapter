"""Infomaniak synchronous compatible generation client."""

from llm_api_adapter.llms.error_mapping import ErrorRules
from llm_api_adapter.llms.openai_compatible.sync_client import OpenAICompatibleSyncClient

from ..errors import format_diagnostic
from .routing import build_api_root


class InfomaniakSyncClient(OpenAICompatibleSyncClient):
    @classmethod
    def _create_sync_client(
        cls,
        *,
        api_key: str,
        product_id: object,
        transport: str,
        error_rules: ErrorRules,
    ):
        client = super()._create_sync_client(
            api_key=api_key,
            endpoint=build_api_root(product_id),
            transport=transport,
            error_rules=error_rules,
        )
        client._set_api_variant("chat_completions")
        client._set_diagnostic_formatter(
            lambda text: format_diagnostic(text, api_key=api_key)
        )
        return client
