from __future__ import annotations

from copy import deepcopy

import pytest

from llm_api_adapter.llm_registry.llm_registry import (
    LLM_REGISTRY,
    ModelSpec,
)
from llm_api_adapter.universal_adapter import (
    ORGANIZATION_PLUGIN_DISCOVERY,
    SERVICE_PROVIDER_REGISTRY,
)
from llm_api_adapter_infomaniak.registry import ORGANIZATION_DATA
from llm_api_adapter_infomaniak.request_rules import INFOMANIAK_REQUEST_RULE_REGISTRY


@pytest.fixture
def infomaniak_kimi_profile(monkeypatch):
    """Install the synthetic Kimi profile in the registry for one test."""
    ORGANIZATION_PLUGIN_DISCOVERY.discover(
        SERVICE_PROVIDER_REGISTRY, model_registry=LLM_REGISTRY
    )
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
        LLM_REGISTRY.organizations["infomaniak"].models, "kimi-k2.6", model
    )
    return model
