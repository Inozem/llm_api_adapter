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
from llm_api_adapter_infomaniak import registry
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


@pytest.fixture
def infomaniak_apertus_profile(monkeypatch):
    """Install the synthetic Apertus profile for one test."""
    ORGANIZATION_PLUGIN_DISCOVERY.discover(
        SERVICE_PROVIDER_REGISTRY, model_registry=LLM_REGISTRY
    )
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
        "parallel_tool_calls_allowed": False,
    }
    model = ModelSpec.from_dict(
        "apertus-v1.5-70b",
        model_data,
        currency=ORGANIZATION_DATA["currency"],
        request_rule_registry=registry.MODEL_METADATA.request_rule_registry,
    )
    monkeypatch.setitem(
        LLM_REGISTRY.organizations["infomaniak"].models,
        model.name,
        model,
    )
    policies = dict(registry._parallel_tool_calls_allowed)
    policies.update(
        registry._parse_parallel_tool_calls_allowed(
            {"models": {model.name: model_data}}
        )
    )
    monkeypatch.setattr(registry, "_parallel_tool_calls_allowed", policies)
    return model
