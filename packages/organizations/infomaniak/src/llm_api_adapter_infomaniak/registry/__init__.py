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
    return result


ORGANIZATION_DATA = _load_organization_data()


MODEL_METADATA = OrganizationModelMetadata(
    organization="infomaniak",
    organization_data=ORGANIZATION_DATA,
    request_rule_registry=INFOMANIAK_REQUEST_RULE_REGISTRY,
)

__all__ = ["ORGANIZATION_DATA", "MODEL_METADATA"]
