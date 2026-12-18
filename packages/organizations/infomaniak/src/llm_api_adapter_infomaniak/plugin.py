"""Core plugin registration for the Infomaniak service provider."""

from llm_api_adapter.organization_registry import ORGANIZATION_PLUGIN_API_VERSION, OrganizationPlugin
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry

from .adapter import InfomaniakAdapter
from .registry import MODEL_METADATA


def register(registry: ServiceProviderRegistry) -> None:
    registry.register("infomaniak", InfomaniakAdapter)


PLUGIN = OrganizationPlugin(
    api_version=ORGANIZATION_PLUGIN_API_VERSION,
    register=register,
    model_metadata=MODEL_METADATA,
)
