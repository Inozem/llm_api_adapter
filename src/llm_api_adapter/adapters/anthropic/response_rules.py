"""Validated native Claude response policies from the Anthropic catalogue."""

from __future__ import annotations

import json
from types import MappingProxyType

from ...llm_registry.llm_registry import DEFAULT_REGISTRY_PATH

_SUPPORTED_RULES = frozenset({"last_text_on_end_turn"})


def _load_response_rules() -> MappingProxyType:
    manifest = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    organization_path = DEFAULT_REGISTRY_PATH.parent / manifest["organization_files"]["anthropic"]
    catalogue = json.loads(organization_path.read_text(encoding="utf-8"))
    rules = {}
    for model, data in catalogue["models"].items():
        declared = data.get("response_rules", [])
        if not isinstance(declared, list) or any(
            not isinstance(rule, str) or rule not in _SUPPORTED_RULES
            for rule in declared
        ):
            raise ValueError(f"Anthropic model '{model}' has unsupported response rules")
        rules[model] = frozenset(declared)
    return MappingProxyType(rules)


_MODEL_RESPONSE_RULES = _load_response_rules()


def has_response_rule(model: str, rule: str) -> bool:
    """Return whether an exact Anthropic model declares a supported response rule."""
    return rule in _MODEL_RESPONSE_RULES.get(model, ())


__all__ = ["has_response_rule"]
