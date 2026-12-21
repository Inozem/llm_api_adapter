from __future__ import annotations

from copy import deepcopy
from importlib import metadata
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
PACKAGE_SOURCE = PACKAGE_ROOT / "src"
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

try:
    metadata.distribution("llm-api-adapter-infomaniak")
    INFOMANIAK_INSTALLED = True
except metadata.PackageNotFoundError:
    INFOMANIAK_INSTALLED = False
    # Core-only CI checks out providers beside Core without installing them.
    if str(PACKAGE_SOURCE) not in sys.path:
        sys.path.insert(0, str(PACKAGE_SOURCE))

import pytest

import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.universal_adapter as universal_module
from llm_api_adapter.llm_registry.llm_registry import ModelSpec, RegistrySpec
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from llm_api_adapter_infomaniak.plugin import PLUGIN
from llm_api_adapter_infomaniak.registry import ORGANIZATION_DATA, MODEL_METADATA
from llm_api_adapter_infomaniak.request_rules import INFOMANIAK_REQUEST_RULE_REGISTRY


@pytest.fixture(autouse=True)
def infomaniak_runtime(monkeypatch):
    """Give each test isolated provider and model registries in source mode."""
    if not INFOMANIAK_INSTALLED:
        model_registry = RegistrySpec()
        assert PLUGIN.model_metadata is MODEL_METADATA
        assert model_registry.register_organization_metadata(MODEL_METADATA)
        provider_registry = ServiceProviderRegistry()
        PLUGIN.register(provider_registry)
        monkeypatch.setattr(universal_module, "LLM_REGISTRY", model_registry)
        monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", model_registry)
        monkeypatch.setattr(universal_module, "SERVICE_PROVIDER_REGISTRY", provider_registry)
    else:
        # Installed-wheel tests exercise genuine entry-point discovery and validation.
        model_registry = universal_module.LLM_REGISTRY
        universal_module.ORGANIZATION_PLUGIN_DISCOVERY.discover(
            universal_module.SERVICE_PROVIDER_REGISTRY,
            model_registry=model_registry,
        )
    return model_registry


@pytest.fixture
def infomaniak_kimi_profile(monkeypatch, infomaniak_runtime):
    """Install the synthetic Kimi profile in the active test registry."""
    model_data = {
        "provider_model": "moonshotai/Kimi-K2.6",
        "capability_exceptions": deepcopy(
            ORGANIZATION_DATA["models"]["mistral-small-2603"]["capability_exceptions"]
        ),
        "limits": {"context_window_tokens": 12345, "max_output_tokens": 2345},
        "pricing_tiers": [
            {
                "up_to_prompt_tokens": None,
                "input_per_1m": 0.60,
                "output_per_1m": 3.00,
            }
        ],
        "reasoning_capability": {"allowed_values": ["none", "high"]},
        "request_rules": [
            {
                "handler": "restrict_tool_choice",
                "arguments": {"allowed_values": ["tool", "any", "none"]},
            }
        ],
    }
    model = ModelSpec.from_dict(
        "kimi-k2.6",
        model_data,
        currency=ORGANIZATION_DATA["currency"],
        request_rule_registry=INFOMANIAK_REQUEST_RULE_REGISTRY,
    )
    monkeypatch.setitem(
        infomaniak_runtime.organizations["infomaniak"].models, model.name, model
    )
    return model


@pytest.fixture
def infomaniak_apertus_profile(monkeypatch, infomaniak_runtime):
    """Install the synthetic Apertus profile in the active test registry."""
    model_data = {
        "provider_model": "swiss-ai/Apertus-v1.5-70B",
        "capability_exceptions": deepcopy(
            ORGANIZATION_DATA["models"]["mistral-small-2603"]["capability_exceptions"]
        )
        + [
            {
                "capability_id": "tool_choice_named",
                "behavior_id": "rejected_before_transport",
                "behavior": "Named tool selection is rejected before transport.",
            },
            {
                "capability_id": "tool_choice_any",
                "behavior_id": "rejected_before_transport",
                "behavior": "Any-tool selection is rejected before transport.",
            },
        ],
        "limits": {"context_window_tokens": 67890, "max_output_tokens": 3456},
        "pricing_tiers": [
            {
                "up_to_prompt_tokens": None,
                "input_per_1m": 0.70,
                "output_per_1m": 2.50,
            }
        ],
        "reasoning_capability": {"allowed_values": ["none", "high"]},
        "request_rules": [
            {
                "handler": "restrict_tool_choice",
                "arguments": {"allowed_values": ["auto", "none"]},
            }
        ],
    }
    model = ModelSpec.from_dict(
        "apertus-v1.5-70b",
        model_data,
        currency=ORGANIZATION_DATA["currency"],
        request_rule_registry=INFOMANIAK_REQUEST_RULE_REGISTRY,
    )
    monkeypatch.setitem(
        infomaniak_runtime.organizations["infomaniak"].models, model.name, model
    )
    return model
