"""Validated package-local Infomaniak model metadata."""

import json
from importlib.resources import files
from typing import Any

from llm_api_adapter.llm_registry.llm_registry import OrganizationModelMetadata

from ..request_rules import INFOMANIAK_REQUEST_RULE_REGISTRY


def _load_organization_data() -> dict[str, Any]:
    with files(__package__).joinpath("organizations/infomaniak.json").open(encoding="utf-8") as source:
        result = json.load(source)
    if not isinstance(result, dict):
        raise ValueError("Infomaniak metadata must be an object")
    models = result.get("models", {})
    if not isinstance(models, dict):
        raise ValueError("Infomaniak models metadata must be an object")
    for model_id, model_data in models.items():
        if not isinstance(model_data, dict):
            raise ValueError(f"Infomaniak model metadata for {model_id!r} must be an object")
        if "serial_tool_calls" in model_data and not isinstance(model_data["serial_tool_calls"], bool):
            raise ValueError(
                f"Infomaniak serial_tool_calls for {model_id!r} must be a boolean"
            )
    return result


ORGANIZATION_DATA = _load_organization_data()

MODEL_METADATA = OrganizationModelMetadata(
    organization="infomaniak",
    organization_data=ORGANIZATION_DATA,
    request_rule_registry=INFOMANIAK_REQUEST_RULE_REGISTRY,
)

__all__ = ["ORGANIZATION_DATA", "MODEL_METADATA"]
