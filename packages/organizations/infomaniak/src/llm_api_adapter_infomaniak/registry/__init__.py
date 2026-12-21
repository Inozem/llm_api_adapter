"""Validated package-local Infomaniak model metadata."""

import json
from collections.abc import Mapping
from importlib.resources import files
from types import MappingProxyType
from typing import Any

from llm_api_adapter.llm_registry.llm_registry import OrganizationModelMetadata

from ..request_rules import INFOMANIAK_REQUEST_RULE_REGISTRY


def _load() -> dict[str, Any]:
    with files(__package__).joinpath("organizations/infomaniak.json").open(encoding="utf-8") as source:
        result = json.load(source)
    if not isinstance(result, dict):
        raise ValueError("Infomaniak metadata must be an object")
    return result


ORGANIZATION_DATA = _load()


def _parse_parallel_tool_calls_allowed(
    organization_data: Mapping[str, Any],
) -> dict[str, bool]:
    """Validate and collect exact-model parallel tool-call policies."""
    models = organization_data.get("models")
    if not isinstance(models, dict):
        raise ValueError("Infomaniak metadata models must be an object")

    policies: dict[str, bool] = {}
    for model_name, model_data in models.items():
        if not isinstance(model_data, dict):
            raise ValueError(f"Infomaniak model '{model_name}' metadata must be an object")
        if "parallel_tool_calls_allowed" not in model_data:
            continue
        value = model_data["parallel_tool_calls_allowed"]
        if not isinstance(value, bool):
            raise ValueError(
                f"Infomaniak model '{model_name}' field "
                "'parallel_tool_calls_allowed' must be a boolean"
            )
        policies[model_name] = value
    return policies


_parallel_tool_calls_allowed = MappingProxyType(
    _parse_parallel_tool_calls_allowed(ORGANIZATION_DATA)
)


def _model_parallel_tool_calls_allowed(model_name: str) -> bool | None:
    """Return the optional policy for this exact registered model identifier."""
    if not isinstance(model_name, str) or not model_name:
        return None
    return _parallel_tool_calls_allowed.get(model_name)


MODEL_METADATA = OrganizationModelMetadata(
    organization="infomaniak",
    organization_data=ORGANIZATION_DATA,
    request_rule_registry=INFOMANIAK_REQUEST_RULE_REGISTRY,
)

__all__ = ["ORGANIZATION_DATA", "MODEL_METADATA"]
