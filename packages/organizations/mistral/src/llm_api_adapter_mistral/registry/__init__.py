"""Package-local, validated model metadata for the Mistral organization."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

from llm_api_adapter.llm_registry.llm_registry import (
    ModelSpec,
    OrganizationModelMetadata,
    OrganizationSpec,
)


def _load_organization_data() -> dict[str, Any]:
    resource = files(__package__).joinpath("organizations/mistral.json")
    with resource.open("r", encoding="utf-8") as source:
        organization_data = json.load(source)
    if not isinstance(organization_data, dict):
        raise ValueError("Mistral organization metadata must be an object")
    return organization_data


MODEL_METADATA = OrganizationModelMetadata(
    organization="mistral",
    organization_data=_load_organization_data(),
)

# Build the package-local typed view once, using the exact raw data and rule
# registry that plugin registration supplies to Core.
_MODEL_CATALOGUE = OrganizationSpec.from_dict(
    MODEL_METADATA.organization,
    MODEL_METADATA.organization_data,
    request_rule_registry=MODEL_METADATA.request_rule_registry,
)


def _get_model_spec(model: str) -> ModelSpec | None:
    """Return a registered model's typed profile by exact identifier."""
    return _MODEL_CATALOGUE.models.get(model)


__all__ = ["MODEL_METADATA"]
