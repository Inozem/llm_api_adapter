"""Closed, package-local request-rule schema for Infomaniak."""

from llm_api_adapter.llm_registry.request_rules import RequestRuleRegistry


class InfomaniakRequestRuleRegistry(RequestRuleRegistry):
    organization_name = "infomaniak"
    supported_handlers = frozenset({RequestRuleRegistry.RESTRICT_TOOL_CHOICE})
    supported_tool_choice_modes = frozenset({"auto", "none", "any", "tool"})


INFOMANIAK_REQUEST_RULE_REGISTRY = InfomaniakRequestRuleRegistry()

__all__ = ["INFOMANIAK_REQUEST_RULE_REGISTRY", "InfomaniakRequestRuleRegistry"]
