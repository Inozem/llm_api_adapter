"""Deterministic tests for the lazy external-organization plugin contract."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
import sys
from threading import Event
from typing import Any

import pytest

import src.llm_api_adapter.adapters.base_adapter as base_adapter_module
import src.llm_api_adapter.organization_registry as registry_module
import src.llm_api_adapter.universal_adapter as universal_module
from src.llm_api_adapter.adapters.anthropic_adapter import AnthropicAdapter
from src.llm_api_adapter.adapters.base_adapter import LLMAdapterBase
from src.llm_api_adapter.errors import OrganizationNotInstalledError
from src.llm_api_adapter.llm_registry.llm_registry import (
    OrganizationModelMetadata,
    RegistrySpec,
    resolve_model_spec,
)
from src.llm_api_adapter.organization_registry import (
    ORGANIZATION_PLUGIN_API_VERSION,
    ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP,
    OrganizationPlugin,
    OrganizationPluginDiscovery,
)
from src.llm_api_adapter.service_provider_registry import (
    DuplicateServiceProviderError,
    ServiceProviderRegistry,
)
from src.llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter
from tests.external_organization_metadata import (
    read_project_metadata,
    requirement_target,
)


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class PluginTestAdapter(LLMAdapterBase):
    company: str = "mistral"
    model: str = ""
    api_key: str = ""

    def chat(self, *args: Any, **kwargs: Any) -> dict[str, str]:
        return {"response": "ok"}

    def stream_chat(self, *args: Any, **kwargs: Any):
        yield "streamed"


class FakeEntryPoint:
    def __init__(
        self,
        name: str,
        value: str,
        plugin: object | None = None,
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.value = value
        self._plugin = plugin
        self._error = error
        self.load_calls = 0

    def load(self) -> object:
        self.load_calls += 1
        if self._error is not None:
            raise self._error
        return self._plugin


def _organization_model_metadata(organization: str) -> OrganizationModelMetadata:
    return OrganizationModelMetadata(
        organization=organization,
        organization_data={
            "currency": "USD",
            "models": {
                "test-model": {
                    "limits": {
                        "context_window_tokens": 128_000,
                        "max_output_tokens": 16_384,
                    },
                    "pricing_tiers": [
                        {
                            "up_to_prompt_tokens": None,
                            "input_per_1m": 1.0,
                            "output_per_1m": 2.0,
                        }
                    ],
                }
            },
        },
    )


def _test_plugin(
    organization: str = "mistral",
    model_metadata: OrganizationModelMetadata | None = None,
) -> OrganizationPlugin:
    def register(registry: ServiceProviderRegistry) -> None:
        registry.register(organization, PluginTestAdapter)

    return OrganizationPlugin(
        api_version=ORGANIZATION_PLUGIN_API_VERSION,
        register=register,
        model_metadata=model_metadata,
    )


@pytest.mark.unit
def test_organization_model_metadata_fields_and_plugin_api_v1_remain_compatible():
    assert tuple(OrganizationModelMetadata.__dataclass_fields__) == (
        "organization",
        "organization_data",
        "request_rule_registry",
    )
    assert ORGANIZATION_PLUGIN_API_VERSION == 1


@pytest.fixture
def isolated_plugin_runtime(monkeypatch):
    registry = ServiceProviderRegistry({"anthropic": AnthropicAdapter})
    discovery = OrganizationPluginDiscovery()
    model_registry = RegistrySpec()
    monkeypatch.setattr(universal_module, "SERVICE_PROVIDER_REGISTRY", registry)
    monkeypatch.setattr(
        universal_module,
        "ORGANIZATION_PLUGIN_DISCOVERY",
        discovery,
    )
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", model_registry)
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", model_registry)
    return registry, discovery, model_registry


@pytest.mark.unit
def test_external_organization_is_discovered_after_its_distribution_is_available(
    monkeypatch,
    isolated_plugin_runtime,
):
    installed_entry_points: list[FakeEntryPoint] = []

    def get_entry_points(*, group: str):
        assert group == ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
        return tuple(installed_entry_points)

    monkeypatch.setattr(registry_module, "entry_points", get_entry_points)

    with pytest.raises(
        OrganizationNotInstalledError,
        match="pip install llm-api-adapter-mistral",
    ):
        UniversalLLMAPIAdapter(
            organization="mistral",
            model="test-model",
            api_key="test-key",
        )

    entry_point = FakeEntryPoint(
        name="mistral",
        value="llm_api_adapter_mistral.plugin:PLUGIN",
        plugin=_test_plugin(
            model_metadata=_organization_model_metadata("mistral"),
        ),
    )
    installed_entry_points.append(entry_point)

    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="test-model",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, PluginTestAdapter)
    assert adapter.adapter.company == "mistral"
    assert adapter.adapter.service_provider == "mistral"
    assert adapter.adapter.transport == "requests"
    assert adapter.adapter.model_spec is not None
    assert adapter.adapter.pricing is not None
    assert resolve_model_spec(
        isolated_plugin_runtime[2],
        "mistral",
        "test-model",
    ) is adapter.adapter.model_spec
    assert adapter.chat(messages=[]) == {"response": "ok"}

    second_adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        model="test-model",
        api_key="test-key",
    )
    assert second_adapter.chat(messages=[]) == {"response": "ok"}
    assert isolated_plugin_runtime[0].get("mistral") is PluginTestAdapter
    assert isolated_plugin_runtime[1].failures == ()
    assert entry_point.load_calls == 1


@pytest.mark.unit
def test_simultaneous_facade_creation_waits_for_plugin_registration(
    monkeypatch,
    isolated_plugin_runtime,
):
    organization = "concurrent-plugin"
    registration_started = Event()
    release_registration = Event()
    second_discovery_reached = Event()
    registered_count = 0

    def register(registry: ServiceProviderRegistry) -> None:
        nonlocal registered_count
        registered_count += 1
        registration_started.set()
        if not release_registration.wait(timeout=5):
            raise TimeoutError("test did not release plugin registration")
        registry.register(organization, PluginTestAdapter)

    entry_point = FakeEntryPoint(
        name=organization,
        value="test_plugins.concurrent:PLUGIN",
        plugin=OrganizationPlugin(
            api_version=ORGANIZATION_PLUGIN_API_VERSION,
            register=register,
            model_metadata=_organization_model_metadata(organization),
        ),
    )
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: (entry_point,),
    )

    discovery = isolated_plugin_runtime[1]
    original_discover = discovery.discover

    def tracked_discover(*args, **kwargs):
        if registration_started.is_set():
            second_discovery_reached.set()
        return original_discover(*args, **kwargs)

    monkeypatch.setattr(discovery, "discover", tracked_discover)

    def create_facade() -> UniversalLLMAPIAdapter:
        return UniversalLLMAPIAdapter(
            organization=organization,
            model="test-model",
            api_key="test-key",
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(create_facade)
        second = None
        try:
            assert registration_started.wait(timeout=2)
            second = executor.submit(create_facade)
            assert second_discovery_reached.wait(timeout=2)
            with pytest.raises(FutureTimeoutError):
                second.result(timeout=0.1)
        finally:
            release_registration.set()

        first_result = first.result(timeout=3)
        assert second is not None
        second_result = second.result(timeout=3)

    assert isinstance(first_result.adapter, PluginTestAdapter)
    assert isinstance(second_result.adapter, PluginTestAdapter)
    assert registered_count == 1
    assert entry_point.load_calls == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "organization",
    ("kimi", "mistral", "qwen", "xai", "deepseek", "zai"),
)
def test_known_external_organization_has_install_guidance_without_its_plugin(
    monkeypatch,
    isolated_plugin_runtime,
    organization: str,
) -> None:
    registry, discovery, _ = isolated_plugin_runtime
    searched_groups: list[str] = []

    def no_installed_plugins(*, group: str):
        searched_groups.append(group)
        return ()

    monkeypatch.setattr(registry_module, "entry_points", no_installed_plugins)

    with pytest.raises(OrganizationNotInstalledError) as raised:
        UniversalLLMAPIAdapter(
            organization=organization,
            model="test-model",
            api_key="test-key",
        )

    distribution = f"llm-api-adapter-{organization}"
    assert raised.value.organization == organization
    assert raised.value.distribution == distribution
    assert str(raised.value) == (
        f"Organization '{organization}' is not installed. "
        f"Install it with: pip install {distribution}"
    )
    assert searched_groups == [ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP]
    assert registry.get(organization) is None
    assert discovery.failures == ()


@pytest.mark.unit
def test_legacy_third_party_plugin_without_profile_still_serves_requests(
    monkeypatch,
    isolated_plugin_runtime,
):
    registry, discovery, model_registry = isolated_plugin_runtime
    organization = "legacy-third-party"
    entry_point = FakeEntryPoint(
        name=organization,
        value="legacy_third_party.plugin:PLUGIN",
        plugin=_test_plugin(
            organization=organization,
            model_metadata=_organization_model_metadata(organization),
        ),
    )
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: (entry_point,),
    )

    discovery.discover(registry, model_registry=model_registry)

    model = resolve_model_spec(model_registry, organization, "test-model")
    assert model is not None
    assert model.capability_exceptions is None
    with pytest.raises(ValueError, match="uncertified") as raised:
        model.require_capability_profile()
    assert "test-model" in str(raised.value)

    adapter = UniversalLLMAPIAdapter(
        organization=organization,
        model="test-model",
        api_key="test-key",
    )
    assert adapter.chat(messages=[]) == {"response": "ok"}
    assert entry_point.load_calls == 1


@pytest.mark.unit
def test_known_xai_organization_is_installable_before_its_package_is_available(
    monkeypatch,
    isolated_plugin_runtime,
):
    installed_entry_points: list[FakeEntryPoint] = []

    def get_entry_points(*, group: str):
        assert group == ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
        return tuple(installed_entry_points)

    monkeypatch.setattr(registry_module, "entry_points", get_entry_points)

    with pytest.raises(OrganizationNotInstalledError) as raised:
        UniversalLLMAPIAdapter(
            organization="xai",
            model="test-model",
            api_key="test-key",
        )

    assert str(raised.value) == (
        "Organization 'xai' is not installed. "
        "Install it with: pip install llm-api-adapter-xai"
    )

    entry_point = FakeEntryPoint(
        name="xai",
        value="test_plugins.xai:PLUGIN",
        plugin=_test_plugin(
            organization="xai",
            model_metadata=_organization_model_metadata("xai"),
        ),
    )
    installed_entry_points.append(entry_point)

    adapter = UniversalLLMAPIAdapter(
        organization="xai",
        model="test-model",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, PluginTestAdapter)
    assert adapter.adapter.company == adapter.adapter.service_provider == "xai"
    assert resolve_model_spec(
        isolated_plugin_runtime[2],
        "xai",
        "test-model",
    ) is adapter.adapter.model_spec
    assert entry_point.load_calls == 1


@pytest.mark.unit
def test_known_deepseek_organization_is_distinct_from_unknown_and_loads_lazily(
    monkeypatch,
    isolated_plugin_runtime,
):
    for module_name in (
        "llm_api_adapter_deepseek.plugin",
        "llm_api_adapter_deepseek",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    installed_entry_points: list[FakeEntryPoint] = []

    def get_entry_points(*, group: str):
        assert group == ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
        return tuple(installed_entry_points)

    monkeypatch.setattr(registry_module, "entry_points", get_entry_points)

    with pytest.raises(ValueError, match="Unsupported organization: deepseek-like"):
        UniversalLLMAPIAdapter(
            organization="deepseek-like",
            model="deepseek-flash",
            api_key="test-key",
        )

    with pytest.raises(OrganizationNotInstalledError) as raised:
        UniversalLLMAPIAdapter(
            organization="deepseek",
            model="deepseek-flash",
            api_key="test-key",
        )

    assert str(raised.value) == (
        "Organization 'deepseek' is not installed. "
        "Install it with: pip install llm-api-adapter-deepseek"
    )
    assert "llm_api_adapter_deepseek" not in sys.modules

    entry_point = FakeEntryPoint(
        name="deepseek",
        value="test_plugins.deepseek:PLUGIN",
        plugin=_test_plugin(
            organization="deepseek",
            model_metadata=_organization_model_metadata("deepseek"),
        ),
    )
    installed_entry_points.append(entry_point)

    adapter = UniversalLLMAPIAdapter(
        organization="deepseek",
        model="test-model",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, PluginTestAdapter)
    assert adapter.adapter.company == adapter.adapter.service_provider == "deepseek"
    assert adapter.adapter.model_spec is not None
    assert resolve_model_spec(
        isolated_plugin_runtime[2],
        "deepseek",
        "test-model",
    ) is adapter.adapter.model_spec
    assert entry_point.load_calls == 1
    assert "llm_api_adapter_deepseek" not in sys.modules


@pytest.mark.unit
def test_known_zai_organization_is_distinct_from_unknown_and_loads_lazily(
    monkeypatch,
    isolated_plugin_runtime,
):
    for module_name in (
        "llm_api_adapter_zai.plugin",
        "llm_api_adapter_zai",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    installed_entry_points: list[FakeEntryPoint] = []

    def get_entry_points(*, group: str):
        assert group == ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
        return tuple(installed_entry_points)

    monkeypatch.setattr(registry_module, "entry_points", get_entry_points)

    with pytest.raises(ValueError, match="Unsupported organization: zai-like"):
        UniversalLLMAPIAdapter(
            organization="zai-like",
            model="glm-5.3-flash",
            api_key="test-key",
        )

    with pytest.raises(OrganizationNotInstalledError) as raised:
        UniversalLLMAPIAdapter(
            organization="zai",
            model="glm-5.3-flash",
            api_key="test-key",
        )

    assert str(raised.value) == (
        "Organization 'zai' is not installed. "
        "Install it with: pip install llm-api-adapter-zai"
    )
    assert "llm_api_adapter_zai" not in sys.modules

    entry_point = FakeEntryPoint(
        name="zai",
        value="test_plugins.zai:PLUGIN",
        plugin=_test_plugin(
            organization="zai",
            model_metadata=_organization_model_metadata("zai"),
        ),
    )
    installed_entry_points.append(entry_point)

    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        model="test-model",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, PluginTestAdapter)
    assert adapter.adapter.company == adapter.adapter.service_provider == "zai"
    assert adapter.adapter.model_spec is not None
    assert resolve_model_spec(
        isolated_plugin_runtime[2],
        "zai",
        "test-model",
    ) is adapter.adapter.model_spec
    assert entry_point.load_calls == 1
    assert "llm_api_adapter_zai" not in sys.modules


@pytest.mark.unit
def test_known_kimi_organization_is_distinct_from_unknown_and_loads_lazily(
    monkeypatch,
    isolated_plugin_runtime,
):
    for module_name in (
        "llm_api_adapter_kimi.plugin",
        "llm_api_adapter_kimi",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    installed_entry_points: list[FakeEntryPoint] = []

    def get_entry_points(*, group: str):
        assert group == ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
        return tuple(installed_entry_points)

    monkeypatch.setattr(registry_module, "entry_points", get_entry_points)

    with pytest.raises(ValueError, match="Unsupported organization: kimi-like"):
        UniversalLLMAPIAdapter(
            organization="kimi-like",
            model="test-model",
            api_key="test-key",
        )

    with pytest.raises(OrganizationNotInstalledError) as raised:
        UniversalLLMAPIAdapter(
            organization="kimi",
            model="test-model",
            api_key="test-key",
        )

    assert str(raised.value) == (
        "Organization 'kimi' is not installed. "
        "Install it with: pip install llm-api-adapter-kimi"
    )
    assert "llm_api_adapter_kimi" not in sys.modules

    entry_point = FakeEntryPoint(
        name="kimi",
        value="test_plugins.kimi:PLUGIN",
        plugin=_test_plugin(
            organization="kimi",
            model_metadata=_organization_model_metadata("kimi"),
        ),
    )
    installed_entry_points.append(entry_point)

    adapter = UniversalLLMAPIAdapter(
        organization="kimi",
        model="test-model",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, PluginTestAdapter)
    assert adapter.adapter.company == adapter.adapter.service_provider == "kimi"
    assert entry_point.load_calls == 1
    assert "llm_api_adapter_kimi" not in sys.modules


@pytest.mark.unit
def test_qwen_is_known_before_installation_and_loads_only_through_its_plugin(
    monkeypatch,
    isolated_plugin_runtime,
):
    for module_name in (
        "llm_api_adapter_qwen.plugin",
        "llm_api_adapter_qwen",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)

    installed_entry_points: list[FakeEntryPoint] = []

    def get_entry_points(*, group: str):
        assert group == ORGANIZATION_PLUGIN_ENTRY_POINT_GROUP
        return tuple(installed_entry_points)

    monkeypatch.setattr(registry_module, "entry_points", get_entry_points)

    with pytest.raises(ValueError, match="Unsupported organization: qwen-like"):
        UniversalLLMAPIAdapter(
            organization="qwen-like",
            model="test-model",
            api_key="test-key",
        )

    with pytest.raises(OrganizationNotInstalledError) as raised:
        UniversalLLMAPIAdapter(
            organization="qwen",
            model="test-model",
            api_key="test-key",
        )

    assert str(raised.value) == (
        "Organization 'qwen' is not installed. "
        "Install it with: pip install llm-api-adapter-qwen"
    )
    assert "llm_api_adapter_qwen" not in sys.modules

    entry_point = FakeEntryPoint(
        name="qwen",
        value="test_plugins.qwen:PLUGIN",
        plugin=_test_plugin(
            organization="qwen",
            model_metadata=_organization_model_metadata("qwen"),
        ),
    )
    installed_entry_points.append(entry_point)

    adapter = UniversalLLMAPIAdapter(
        organization="qwen",
        model="test-model",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, PluginTestAdapter)
    assert adapter.adapter.company == adapter.adapter.service_provider == "qwen"
    assert resolve_model_spec(
        isolated_plugin_runtime[2],
        "qwen",
        "test-model",
    ) is adapter.adapter.model_spec
    assert entry_point.load_calls == 1
    assert "llm_api_adapter_qwen" not in sys.modules


@pytest.mark.unit
@pytest.mark.parametrize("organization", ("qwen", "kimi", "deepseek", "zai"))
def test_core_declares_organization_extra_without_base_dependency(organization):
    project = read_project_metadata(_REPOSITORY_ROOT / "pyproject.toml")
    distribution = f"llm-api-adapter-{organization}"

    assert organization in project["keywords"]
    assert [
        requirement_target(item)
        for item in project["optional-dependencies"][organization]
    ] == [distribution]
    assert distribution not in {
        requirement_target(item) for item in project["dependencies"]
    }


@pytest.mark.unit
def test_builtin_organization_does_not_load_external_plugins(
    monkeypatch,
    isolated_plugin_runtime,
):
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: pytest.fail("Built-in organization searched external plugins"),
    )

    adapter = UniversalLLMAPIAdapter(
        organization="anthropic",
        model="claude-sonnet-4-5",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, AnthropicAdapter)


@pytest.mark.unit
def test_plugin_registration_is_idempotent_and_rejects_duplicates():
    registry = ServiceProviderRegistry()

    assert registry.register("test-service", PluginTestAdapter) is True
    assert registry.register("test-service", PluginTestAdapter) is False
    with pytest.raises(
        DuplicateServiceProviderError,
        match="already registered: test-service",
    ):
        registry.register("test-service", lambda **_: PluginTestAdapter)


@pytest.mark.unit
def test_plugin_failures_are_recorded_without_breaking_registered_organizations(
    monkeypatch,
    isolated_plugin_runtime,
):
    registry, discovery, _ = isolated_plugin_runtime
    broken_entry_point = FakeEntryPoint(
        name="broken-organization",
        value="broken.plugin:PLUGIN",
        error=RuntimeError("broken plugin"),
    )
    duplicate_entry_point = FakeEntryPoint(
        name="duplicate-organization",
        value="duplicate.plugin:PLUGIN",
        plugin=OrganizationPlugin(
            api_version=ORGANIZATION_PLUGIN_API_VERSION,
            register=lambda organizations: organizations.register(
                "anthropic",
                PluginTestAdapter,
            ),
        ),
    )
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: (broken_entry_point, duplicate_entry_point),
    )

    discovery.discover(registry)
    discovery.discover(registry)

    assert registry.get("anthropic") is AnthropicAdapter
    assert [failure.entry_point_name for failure in discovery.failures] == [
        "broken-organization",
        "duplicate-organization",
    ]
    assert [failure.error_type for failure in discovery.failures] == [
        "RuntimeError",
        "DuplicateServiceProviderError",
    ]
    assert broken_entry_point.load_calls == duplicate_entry_point.load_calls == 1


@pytest.mark.unit
def test_metadata_is_registered_before_failing_plugin_callback(
    monkeypatch,
    isolated_plugin_runtime,
):
    registry, discovery, model_registry = isolated_plugin_runtime
    organization = "metadata-before-callback-failure"
    metadata = _organization_model_metadata(organization)

    def fail_after_metadata_registration(service_provider_registry):
        assert resolve_model_spec(model_registry, organization, "test-model") is not None
        raise RuntimeError("register callback failed")

    entry_point = FakeEntryPoint(
        name=organization,
        value="failing_plugin.plugin:PLUGIN",
        plugin=OrganizationPlugin(
            api_version=ORGANIZATION_PLUGIN_API_VERSION,
            register=fail_after_metadata_registration,
            model_metadata=metadata,
        ),
    )
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: (entry_point,),
    )

    discovery.discover(registry, model_registry=model_registry)

    model = resolve_model_spec(model_registry, organization, "test-model")
    assert model is not None
    assert registry.get(organization) is None
    assert len(discovery.failures) == 1
    failure = discovery.failures[0]
    assert failure.entry_point_name == organization
    assert failure.entry_point_value == "failing_plugin.plugin:PLUGIN"
    assert failure.error_type == "RuntimeError"
    assert failure.message == "register callback failed"
    assert entry_point.load_calls == 1


@pytest.mark.unit
def test_incompatible_plugin_contract_is_reported_as_a_diagnostic(
    monkeypatch,
    isolated_plugin_runtime,
):
    registry, discovery, _ = isolated_plugin_runtime
    entry_point = FakeEntryPoint(
        name="legacy-organization",
        value="legacy.plugin:PLUGIN",
        plugin=OrganizationPlugin(
            api_version=ORGANIZATION_PLUGIN_API_VERSION + 1,
            register=lambda organizations: None,
        ),
    )
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: (entry_point,),
    )

    discovery.discover(registry)

    assert registry.get("legacy-organization") is None
    assert discovery.failures[0].error_type == "ValueError"
    assert "Unsupported organization plugin API version" in discovery.failures[0].message


@pytest.mark.unit
def test_invalid_plugin_model_metadata_is_reported_before_organization_registration(
    monkeypatch,
    isolated_plugin_runtime,
):
    registry, discovery, model_registry = isolated_plugin_runtime
    invalid_metadata = OrganizationModelMetadata(
        organization="mistral",
        organization_data={"models": {"test-model": {}}},
    )
    entry_point = FakeEntryPoint(
        name="mistral",
        value="llm_api_adapter_mistral.plugin:PLUGIN",
        plugin=_test_plugin(model_metadata=invalid_metadata),
    )
    monkeypatch.setattr(
        registry_module,
        "entry_points",
        lambda *, group: (entry_point,),
    )

    discovery.discover(registry, model_registry=model_registry)

    assert registry.get("mistral") is None
    assert resolve_model_spec(model_registry, "mistral", "test-model") is None
    assert discovery.failures[0].error_type == "ValueError"
    assert "Invalid organization metadata for 'mistral'" in discovery.failures[0].message


@pytest.mark.unit
def test_invalid_and_conflicting_catalogue_registration_leave_prior_state_intact():
    model_registry = RegistrySpec()
    valid_metadata = _organization_model_metadata("isolated-catalogue")
    assert model_registry.register_organization_metadata(valid_metadata) is True
    prior_organizations = model_registry.organizations
    prior_profile = resolve_model_spec(
        model_registry,
        "isolated-catalogue",
        "test-model",
    )

    invalid_metadata = OrganizationModelMetadata(
        organization="invalid-catalogue",
        organization_data={"models": {"broken-model": {}}},
    )
    with pytest.raises(ValueError, match="Invalid organization metadata"):
        model_registry.register_organization_metadata(invalid_metadata)
    assert model_registry.organizations is prior_organizations
    assert resolve_model_spec(
        model_registry,
        "isolated-catalogue",
        "test-model",
    ) is prior_profile
    assert "invalid-catalogue" not in model_registry.organizations

    conflicting_metadata = OrganizationModelMetadata(
        organization="isolated-catalogue",
        organization_data={
            "currency": "USD",
            "models": {
                "different-model": {
                    "limits": {
                        "context_window_tokens": 128_000,
                        "max_output_tokens": 16_384,
                    },
                    "pricing_tiers": [
                        {
                            "up_to_prompt_tokens": None,
                            "input_per_1m": 9.0,
                            "output_per_1m": 9.0,
                        }
                    ],
                }
            },
        },
    )
    with pytest.raises(ValueError, match="Organization metadata already registered"):
        model_registry.register_organization_metadata(conflicting_metadata)
    assert model_registry.organizations is prior_organizations
    assert resolve_model_spec(
        model_registry,
        "isolated-catalogue",
        "test-model",
    ) is prior_profile
    assert resolve_model_spec(
        model_registry,
        "isolated-catalogue",
        "different-model",
    ) is None
