from dataclasses import dataclass
from dataclasses import asdict
import copy
import inspect
import socket

import httpx
import pytest
import requests

import src.llm_api_adapter.universal_adapter as universal_module
from src.llm_api_adapter.adapters.anthropic_adapter import AnthropicAdapter
from src.llm_api_adapter.adapters.google_adapter import GoogleAdapter
from src.llm_api_adapter.adapters.openai_adapter import OpenAIAdapter
from src.llm_api_adapter.service_provider_registry import ServiceProviderRegistry
from src.llm_api_adapter.errors.config_errors import (
    LLMConfigError,
    OrganizationNotInstalledError,
)
from src.llm_api_adapter.universal_adapter import UniversalLLMAPIAdapter


SYNTHETIC_API_KEY_MARKER = "synthetic-api-key-marker"


@pytest.fixture
def openai_compatible_no_io(monkeypatch):
    """Guard configuration-only tests against discovery, DNS, and HTTP I/O."""
    calls = {"discovery": [], "dns": [], "http": []}

    def unexpected(boundary):
        def fail(*args, **kwargs):
            calls[boundary].append((args, kwargs))
            if boundary == "discovery":
                # Record and stop discovery so environment plugins cannot affect a test.
                return None
            raise AssertionError(f"Unexpected {boundary} during configuration")

        return fail

    monkeypatch.setattr(
        universal_module.ORGANIZATION_PLUGIN_DISCOVERY,
        "discover",
        unexpected("discovery"),
    )
    monkeypatch.setattr(socket, "getaddrinfo", unexpected("dns"))
    monkeypatch.setattr(requests.sessions.Session, "send", unexpected("http"))
    monkeypatch.setattr(httpx.Client, "send", unexpected("http"))
    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected("http"))
    yield calls
    assert calls == {"discovery": [], "dns": [], "http": []}


@pytest.fixture
def openai_compatible_no_adapter_selection(monkeypatch):
    """Ensure selector conflicts fail before choosing any adapter factory."""
    calls = []

    def unexpected(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Adapter selection must not run for a configuration conflict")

    monkeypatch.setattr(UniversalLLMAPIAdapter, "_select_adapter", unexpected)
    return calls


@pytest.fixture
def anthropic_compatible_no_side_effects(monkeypatch):
    """Guard Anthropic-compatible configuration tests without teardown assertions."""
    import src.llm_api_adapter.adapters.base_adapter as base_adapter_module
    import src.llm_api_adapter.llm_registry.llm_registry as registry_module

    calls = []

    def forbidden(boundary):
        def fail(*_args, **_kwargs):
            calls.append(boundary)
            raise AssertionError(f"Unexpected configuration side effect: {boundary}")

        return fail

    monkeypatch.setattr(socket, "getaddrinfo", forbidden("socket.getaddrinfo"))
    monkeypatch.setattr(
        requests.sessions.Session, "send", forbidden("requests.Session.send")
    )
    monkeypatch.setattr(httpx.Client, "send", forbidden("httpx.Client.send"))
    monkeypatch.setattr(
        httpx.AsyncClient, "send", forbidden("httpx.AsyncClient.send")
    )
    monkeypatch.setattr(
        universal_module.ORGANIZATION_PLUGIN_DISCOVERY,
        "discover",
        forbidden("organization_plugin_discovery.discover"),
    )
    monkeypatch.setattr(
        base_adapter_module,
        "resolve_model_spec",
        forbidden("base_adapter.resolve_model_spec"),
    )
    monkeypatch.setattr(
        registry_module,
        "resolve_model_spec",
        forbidden("llm_registry.resolve_model_spec"),
    )
    return calls


def _anthropic_compatible_adapter_class():
    """Import the planned public adapter only while a test is executing."""
    from src.llm_api_adapter.adapters.anthropic_compatible.adapter import (
        AnthropicCompatibleAdapter,
    )

    return AnthropicCompatibleAdapter


@pytest.mark.unit
def test_selects_adapter_and_delegates(monkeypatch):
    @dataclass
    class FakeAdapter(universal_module.LLMAdapterBase):
        company: str = "anthropic"
        model: str = ""
        api_key: str = ""

        def chat(self, *args, **kwargs):
            return {"response": "ok"}

        def stream_chat(self, *args, **kwargs):
            yield "streamed"

        def greet(self, name: str) -> str:
            return f"hello {name} from {self.company}"

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"anthropic": FakeAdapter}),
    )
    adapter = UniversalLLMAPIAdapter(
        organization="anthropic",
        model="claude-sonnet-4-6",
        api_key="sk-test",
    )

    assert isinstance(adapter.adapter, FakeAdapter)
    assert adapter.adapter.model == "claude-sonnet-4-6"
    assert adapter.adapter.api_key == "sk-test"
    assert adapter.greet("Alice") == "hello Alice from anthropic"
    assert list(adapter.stream_chat()) == ["streamed"]


@pytest.mark.unit
def test_error_rules_are_keyword_only_snapshotted_and_stored_on_connection(monkeypatch):
    from src.llm_api_adapter.errors.llm_api_error import LLMAPIRateLimitError

    class FakeAdapter(universal_module.LLMAdapterBase):
        def chat(self, *args, **kwargs):
            return None
        def stream_chat(self, *args, **kwargs):
            yield from ()

    monkeypatch.setattr(
        universal_module, "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"anthropic": FakeAdapter}),
    )
    rules = [LLMAPIRateLimitError.rule(http_statuses=[409])]
    connection = UniversalLLMAPIAdapter(
        "anthropic", "claude-sonnet-4-6", "synthetic-key", error_rules=rules
    )
    rules.clear()
    assert connection.error_rules == (LLMAPIRateLimitError.rule(http_statuses=[409]),)
    assert connection.adapter.error_rules.caller_rules == connection.error_rules


@pytest.mark.unit
def test_default_facade_configuration_is_shared_with_base_adapter(monkeypatch):
    class FakeAdapter(universal_module.LLMAdapterBase):
        def chat(self, *args, **kwargs):
            return None
        def stream_chat(self, *args, **kwargs):
            yield from ()

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"anthropic": FakeAdapter}),
    )
    connection = UniversalLLMAPIAdapter(
        "anthropic", "claude-sonnet-4-6", "synthetic-key"
    )
    assert connection.error_rules == ()
    assert connection.adapter.error_rules is FakeAdapter.error_rules


@pytest.mark.unit
def test_default_facade_supports_deepcopy_and_asdict():
    connection = UniversalLLMAPIAdapter("openai", "gpt-5.2", "fixture")

    assert copy.deepcopy(connection.adapter).error_rules is not None
    serialized = asdict(connection)
    assert serialized["error_rules"] == ()
    assert "_error_rules" not in serialized


@pytest.mark.unit
def test_conflicting_error_rules_fail_before_discovery_or_adapter_selection(
    openai_compatible_no_io, openai_compatible_no_adapter_selection
):
    from src.llm_api_adapter.errors.llm_api_error import (
        LLMAPIRateLimitError, LLMAPIServerError,
    )
    first = LLMAPIRateLimitError.rule(http_statuses=[409], codes=["conflict"])
    second = LLMAPIServerError.rule(http_statuses=[400, 409], codes=["conflict"])
    with pytest.raises(LLMConfigError, match="both|Conflicting caller error rules"):
        UniversalLLMAPIAdapter(
            "not-installed", "unknown-model", "synthetic-key",
            error_rules=[first, second],
        )
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
def test_facade_rejects_precompiled_policy_instead_of_bypassing_sequence_validation(
    openai_compatible_no_io, openai_compatible_no_adapter_selection
):
    from src.llm_api_adapter.llms.error_mapping import ErrorRules
    from src.llm_api_adapter.errors.llm_api_error import LLMAPIRateLimitError
    policy = ErrorRules(built_in_rules=(LLMAPIRateLimitError.rule(http_statuses=[429]),))
    with pytest.raises(LLMConfigError, match="sequence"):
        UniversalLLMAPIAdapter(
            "not-installed", "unknown-model", "synthetic-key", error_rules=policy
        )
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize("error_rules", [None, []])
def test_empty_caller_policy_does_not_mutate_unrelated_registered_factory(
    monkeypatch, error_rules
):
    class CustomAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(
        universal_module, "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"anthropic": CustomAdapter}),
    )
    connection = UniversalLLMAPIAdapter(
        "anthropic", "claude-sonnet-4-6", "synthetic-key", error_rules=error_rules
    )
    assert not hasattr(connection.adapter, "error_rules")


@pytest.mark.unit
@pytest.mark.parametrize("extra_rules", [None, [], "override"])
def test_compatible_subclass_policy_flows_through_direct_and_registered_factories(
    monkeypatch, extra_rules
):
    from src.llm_api_adapter.adapters.openai_compatible.adapter import OpenAICompatibleAdapter
    from src.llm_api_adapter.errors.llm_api_error import (
        LLMAPIAuthorizationError, LLMAPIRateLimitError, LLMAPIServerError,
    )

    class CustomCompatibleAdapter(OpenAICompatibleAdapter):
        error_rules = OpenAICompatibleAdapter.error_rules.extend(
            LLMAPIServerError.rule(http_statuses=(400, 409), codes=("quota",)),
            fallback=LLMAPIAuthorizationError,
        )

    direct = CustomCompatibleAdapter(
        "synthetic-key", "unregistered/model", "openai_compatible",
        base_url="https://api.invalid/v1",
    )
    expected = CustomCompatibleAdapter.error_rules
    if extra_rules == "override":
        supplied = [LLMAPIRateLimitError.rule(http_statuses=(409,), codes=("quota",))]
    else:
        supplied = extra_rules
    monkeypatch.setattr(
        universal_module, "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"openai_compatible": CustomCompatibleAdapter}),
    )
    facade = UniversalLLMAPIAdapter(
        "openai_compatible", "unregistered/model", "synthetic-key",
        base_url="https://api.invalid/v1", error_rules=supplied,
    )
    policy = facade.adapter.error_rules
    assert policy is expected if not supplied else policy is not expected
    assert facade.adapter.error_rules is policy
    assert facade.adapter._create_sync_client().error_rules is policy
    assert facade.adapter._create_async_client().error_rules is policy
    assert direct._create_sync_client().error_rules is expected
    assert direct._create_async_client().error_rules is expected
    assert type(policy.select(http_status=400, code="quota")) is LLMAPIServerError
    assert type(policy.select(http_status=409, code="quota")) is (
        LLMAPIRateLimitError if supplied else LLMAPIServerError
    )
    assert type(policy.select(code="unknown")) is LLMAPIAuthorizationError
    assert CustomCompatibleAdapter.error_rules is expected


@pytest.mark.unit
def test_unknown_organization_raises(monkeypatch):
    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry(),
    )

    with pytest.raises(ValueError, match="Unsupported organization: UnknownCorp"):
        UniversalLLMAPIAdapter(
            organization="UnknownCorp",
            model="test-model",
            api_key="k",
        )


@pytest.mark.unit
def test_explicit_unknown_service_provider_raises(monkeypatch):
    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry(),
    )

    with pytest.raises(ValueError, match="Unsupported service provider: openrouter"):
        UniversalLLMAPIAdapter(
            organization="mistral",
            service_provider="openrouter",
            model="test-model",
            api_key="k",
        )


@pytest.mark.unit
def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="Invalid organization"):
        UniversalLLMAPIAdapter(organization="", model="m", api_key="k")
    with pytest.raises(ValueError, match="Invalid model"):
        UniversalLLMAPIAdapter(organization="Anthropic", model="", api_key="k")
    with pytest.raises(ValueError, match="Invalid API key"):
        UniversalLLMAPIAdapter(organization="Anthropic", model="m", api_key="")
    with pytest.raises(ValueError, match="Invalid service provider"):
        UniversalLLMAPIAdapter(
            organization="Anthropic",
            service_provider="",
            model="m",
            api_key="k",
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("organization", "model", "adapter_class"),
    [
        ("anthropic", "claude-sonnet-4-6", AnthropicAdapter),
        ("openai", "gpt-5.2", OpenAIAdapter),
        ("google", "gemini-3.8-flash", GoogleAdapter),
    ],
)
def test_builtin_organization_registry_selects_each_adapter(
    monkeypatch,
    organization,
    model,
    adapter_class,
):
    monkeypatch.setattr(
        universal_module.LLMAdapterBase,
        "__subclasses__",
        classmethod(lambda cls: []),
        raising=False,
    )

    adapter = UniversalLLMAPIAdapter(
        organization=organization,
        model=model,
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, adapter_class)
    assert adapter.transport == adapter.adapter.transport == "requests"
    assert adapter.adapter.company == organization
    assert adapter.service_provider == adapter.adapter.service_provider == organization


@pytest.mark.unit
def test_transport_selection_is_validated_and_forwarded_to_organization_adapter():
    adapter = UniversalLLMAPIAdapter(
        organization="openai",
        model="gpt-4o",
        api_key="test-key",
        transport="httpx",
    )

    assert adapter.transport == "httpx"
    assert adapter.adapter.transport == "httpx"

    with pytest.raises(ValueError, match="requests.*httpx"):
        UniversalLLMAPIAdapter(
            organization="openai",
            model="gpt-4o",
            api_key="test-key",
            transport="urllib3",
        )


@pytest.mark.unit
def test_service_provider_selects_the_adapter_and_organization_is_forwarded(
    monkeypatch,
):
    @dataclass
    class HostedMistralAdapter:
        company: str
        model: str
        api_key: str
        transport: str
        service_provider: str

        def chat(self, *args, **kwargs):
            return {"response": "ok"}

        def stream_chat(self, *args, **kwargs):
            yield "streamed"

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"openrouter": HostedMistralAdapter}),
    )

    adapter = UniversalLLMAPIAdapter(
        organization="mistral",
        service_provider="openrouter",
        model="mistral-large",
        api_key="test-key",
    )

    assert isinstance(adapter.adapter, HostedMistralAdapter)
    assert adapter.adapter.company == "mistral"
    assert adapter.adapter.service_provider == "openrouter"


@pytest.mark.unit
def test_zai_organization_can_route_glm_through_discovered_mistral(monkeypatch):
    @dataclass
    class MistralAdapter:
        company: str
        model: str
        api_key: str
        transport: str
        service_provider: str

        def chat(self, *args, **kwargs):
            return {"response": "ok"}

        def stream_chat(self, *args, **kwargs):
            yield "streamed"

    discoveries = []

    def discover(registry, model_registry=None):
        discoveries.append(registry)
        registry.register("mistral", MistralAdapter)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry(),
    )
    monkeypatch.setattr(
        universal_module,
        "ORGANIZATION_PLUGIN_DISCOVERY",
        type("FakeDiscovery", (), {"discover": staticmethod(discover)})(),
    )

    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="mistral",
        model="glm-5.3-flash",
        api_key="mistral-test-key",
    )

    assert len(discoveries) == 1
    assert isinstance(adapter.adapter, MistralAdapter)
    assert adapter.adapter.company == "zai"
    assert adapter.adapter.service_provider == "mistral"
    assert adapter.adapter.model == "glm-5.3-flash"
    assert adapter.adapter.api_key == "mistral-test-key"
    assert adapter.chat() == {"response": "ok"}


@pytest.mark.unit
def test_missing_mistral_provider_is_distinct_from_missing_zai_package(
    monkeypatch,
):
    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry(),
    )
    monkeypatch.setattr(
        universal_module,
        "ORGANIZATION_PLUGIN_DISCOVERY",
        type("EmptyDiscovery", (), {"discover": lambda self, *args, **kwargs: None})(),
    )

    with pytest.raises(
        ValueError,
        match="Unsupported service provider: mistral",
    ):
        UniversalLLMAPIAdapter(
            organization="zai",
            service_provider="mistral",
            model="glm-5.3-flash",
            api_key="mistral-test-key",
        )

    with pytest.raises(OrganizationNotInstalledError) as error:
        UniversalLLMAPIAdapter(
            organization="zai",
            model="glm-5.3-flash",
            api_key="zai-test-key",
        )

    assert error.value.distribution == "llm-api-adapter-zai"


@pytest.mark.unit
def test_omitted_provider_keeps_zai_direct_default_when_mistral_is_discoverable(
    monkeypatch,
):
    @dataclass
    class MistralAdapter:
        company: str
        model: str
        api_key: str
        transport: str
        service_provider: str

        def chat(self, *args, **kwargs):
            return {"response": "unexpected"}

        def stream_chat(self, *args, **kwargs):
            yield "unexpected"

    created = []

    def discover(registry, model_registry=None):
        registry.register("mistral", MistralAdapter)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry(),
    )
    monkeypatch.setattr(
        universal_module,
        "ORGANIZATION_PLUGIN_DISCOVERY",
        type("FakeDiscovery", (), {"discover": staticmethod(discover)})(),
    )
    original_init = MistralAdapter.__init__

    def track_init(self, *args, **kwargs):
        created.append(self)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(MistralAdapter, "__init__", track_init)

    with pytest.raises(OrganizationNotInstalledError) as error:
        UniversalLLMAPIAdapter(
            organization="zai",
            model="glm-5.3-flash",
            api_key="zai-test-key",
        )

    assert error.value.distribution == "llm-api-adapter-zai"
    assert created == []


@pytest.mark.unit
def test_mistral_request_failure_does_not_fall_back_to_zai(monkeypatch):
    zai_requests = []

    @dataclass
    class MistralAdapter:
        company: str
        model: str
        api_key: str
        transport: str
        service_provider: str

        def chat(self, *args, **kwargs):
            raise RuntimeError("Mistral request failed")

        def stream_chat(self, *args, **kwargs):
            yield "unused"

    @dataclass
    class ZaiAdapter:
        company: str
        model: str
        api_key: str
        transport: str
        service_provider: str

        def chat(self, *args, **kwargs):
            zai_requests.append((args, kwargs))
            return {"response": "unexpected fallback"}

        def stream_chat(self, *args, **kwargs):
            yield "unused"

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"mistral": MistralAdapter, "zai": ZaiAdapter}),
    )

    adapter = UniversalLLMAPIAdapter(
        organization="zai",
        service_provider="mistral",
        model="glm-5.3-flash",
        api_key="mistral-test-key",
    )

    with pytest.raises(RuntimeError, match="Mistral request failed"):
        adapter.chat("hello")

    assert zai_requests == []


@pytest.mark.unit
def test_public_constructor_signature_remains_compatible():
    parameters = inspect.signature(UniversalLLMAPIAdapter).parameters

    assert list(parameters) == [
        "organization",
        "model",
        "api_key",
        "transport",
        "service_provider",
        "base_url",
        "api_variant",
        "error_rules",
    ]
    assert [parameters[name].default for name in list(parameters)[:7]] == [
        inspect.Parameter.empty,
        inspect.Parameter.empty,
        inspect.Parameter.empty,
        "requests",
        None,
        None,
        None,
    ]
    assert parameters["error_rules"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["error_rules"].default is None


@pytest.mark.unit
def test_caller_pricing_native_facade_accessors_preserve_registry_isolation():
    omitted = UniversalLLMAPIAdapter(
        organization="openai", model="gpt-5.2", api_key="test-key"
    )
    separate = UniversalLLMAPIAdapter(
        organization="openai",
        model="gpt-5.2",
        api_key="test-key",
    )
    registered = omitted.adapter.model_spec.pricing_tiers

    assert omitted.adapter.pricing is not None
    assert separate.adapter.pricing is not None
    assert omitted.pricing is omitted.adapter.pricing
    assert separate.pricing is separate.adapter.pricing
    assert omitted.pricing is not separate.pricing
    before = registered.tiers

    omitted.pricing.set_in_per_1m(77.0)
    omitted.pricing.set_currency("JPY")

    assert omitted.pricing.currency == "JPY"
    assert omitted.pricing.tiers[0].in_per_token == pytest.approx(77 / 1_000_000)
    assert separate.pricing.tiers == before
    assert registered.tiers == before


@pytest.mark.unit
def test_caller_pricing_compatible_six_position_call_remains_valid(openai_compatible_no_io):
    facade = UniversalLLMAPIAdapter(
        "openai_compatible",
        "vendor/six-position-model",
        SYNTHETIC_API_KEY_MARKER,
        "requests",
        None,
        "https://example.invalid/v1",
    )

    assert facade.adapter.model == "vendor/six-position-model"
    assert facade.adapter.model_spec is None
    assert facade.adapter.pricing is None


@pytest.mark.unit
@pytest.mark.parametrize("base_url_option", [{}, {"base_url": None}])
def test_openai_compatible_legacy_positional_and_factory_contract(
    monkeypatch,
    base_url_option,
    openai_compatible_no_io,
):
    class LegacyFactory:
        def __init__(
            self,
            *,
            company,
            model,
            api_key,
            transport,
            service_provider,
        ):
            self.company = company
            self.model = model
            self.api_key = api_key
            self.transport = transport
            self.service_provider = service_provider

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry(
            {"openai": OpenAIAdapter, "legacy-provider": LegacyFactory}
        ),
    )

    # The original five positional parameters retain their established meanings.
    native = UniversalLLMAPIAdapter("openai", "gpt-4o", "test-key", "requests", None)
    assert native.organization == "openai"
    assert native.model == "gpt-4o"
    assert native.api_key == "test-key"
    assert native.transport == "requests"
    assert native.service_provider == "openai"

    # None is still a legacy option and must not reach a factory without base_url.
    legacy = UniversalLLMAPIAdapter(
        "external-org",
        "vendor-model",
        "test-key",
        "requests",
        "legacy-provider",
        **base_url_option,
    )
    assert isinstance(legacy.adapter, LegacyFactory)
    assert legacy.adapter.company == "external-org"
    assert legacy.adapter.model == "vendor-model"
    assert legacy.adapter.api_key == "test-key"
    assert legacy.adapter.transport == "requests"
    assert legacy.adapter.service_provider == "legacy-provider"


@pytest.mark.unit
@pytest.mark.parametrize("base_url_option", [{}, {"base_url": None}])
def test_openai_compatible_requires_an_api_root(
    base_url_option,
    openai_compatible_no_io,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization="openai_compatible",
            model="unregistered-model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            **base_url_option,
        )

    diagnostic = str(error.value)
    assert SYNTHETIC_API_KEY_MARKER not in diagnostic
    assert any(
        term in diagnostic.lower()
        for term in ("base_url", "api root", "endpoint", "url", "address")
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "   ",
        False,
        0,
        123,
        "localhost:8000/v1",
        "//example.invalid/v1",
        "/v1",
        "ftp://example.invalid/v1",
        "http:///v1",
        "https://",
        "https:// example.invalid/v1",
        " https://example.invalid/v1",
        "https://example.invalid/v1 ",
        "https://example.invalid:bad/v1",
        "https://:8080/v1",
        "https://example.invalid:-1/v1",
        "https://example.invalid:65536/v1",
        "https://[2001:db8::1/v1",
        "https://[2001:db8::zz]:8080/v1",
        "https://user:synthetic-userinfo-marker@example.invalid/v1",
        "https://example.invalid/v1?token=synthetic-query-marker",
        "https://example.invalid/v1?",
        "https://example.invalid/v1#fragment",
        "https://example.invalid/v1#",
        "https://example.invalid/v1/chat/completions",
        "https://example.invalid/v1/chat/completions/",
        "https://example.invalid/gateway/chat/completions",
    ],
)
def test_openai_compatible_rejects_invalid_api_roots(
    base_url,
    openai_compatible_no_io,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization="openai_compatible",
            model="unregistered-model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url=base_url,
        )

    diagnostic = str(error.value)
    assert SYNTHETIC_API_KEY_MARKER not in diagnostic
    assert "synthetic-userinfo-marker" not in diagnostic
    assert "synthetic-query-marker" not in diagnostic
    assert any(
        term in diagnostic.lower()
        for term in ("base_url", "api root", "endpoint", "url", "address")
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434/v1",
        "http://localhost:11434/v1/",
        "https://example.invalid/gateway/tenant/v1/",
        "https://example.invalid/api",
        "https://[2001:db8::1]:9443/proxy/v1/",
    ],
)
@pytest.mark.parametrize(
    "service_provider_option",
    [{}, {"service_provider": "openai_compatible"}],
)
def test_openai_compatible_accepts_api_roots_and_unregistered_models(
    base_url,
    service_provider_option,
    openai_compatible_no_io,
):
    model = "vendor/unregistered-model"
    adapter = UniversalLLMAPIAdapter(
        organization="openai_compatible",
        model=model,
        api_key=SYNTHETIC_API_KEY_MARKER,
        base_url=base_url,
        **service_provider_option,
    )

    assert adapter.organization == "openai_compatible"
    assert adapter.service_provider == "openai_compatible"
    assert adapter.model == model
    assert adapter.adapter.model == model
    assert adapter.adapter.company == "openai_compatible"
    assert adapter.adapter.service_provider == "openai_compatible"
    assert adapter.adapter.api_key == SYNTHETIC_API_KEY_MARKER


@pytest.mark.unit
@pytest.mark.parametrize("base_url", ["", False, 0, "https://custom.invalid/v1"])
@pytest.mark.parametrize(
    "organization",
    ["openai", "anthropic", "google", "mistral", "UnknownCorp"],
)
def test_openai_compatible_rejects_base_url_for_other_organizations_before_selection(
    organization,
    base_url,
    openai_compatible_no_io,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization=organization,
            model="valid-model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url=base_url,
        )

    diagnostic = str(error.value)
    assert SYNTHETIC_API_KEY_MARKER not in diagnostic
    assert any(
        term in diagnostic.lower()
        for term in ("base_url", "api root", "endpoint", "url", "address")
    )

    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize("service_provider", ["openai", "openrouter"])
def test_openai_compatible_rejects_conflicting_service_provider_before_selection(
    service_provider,
    openai_compatible_no_io,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization="openai_compatible",
            model="unregistered-model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            service_provider=service_provider,
            base_url="https://example.invalid/v1",
        )

    diagnostic = str(error.value)
    assert SYNTHETIC_API_KEY_MARKER not in diagnostic
    assert any(
        term in diagnostic.lower()
        for term in ("service_provider", "provider", "openai_compatible")
    )

    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("organization", "service_provider", "base_url"),
    [
        ("openai", None, "https://custom.invalid/v1"),
        ("mistral", "openrouter", False),
        ("mistral", "external-hosted", 0),
    ],
)
def test_noncompatible_root_is_rejected_before_native_or_hosted_factory(
    monkeypatch,
    organization,
    service_provider,
    base_url,
    openai_compatible_no_io,
    openai_compatible_no_adapter_selection,
):
    factory_calls = []

    class HostedFactory:
        def __init__(self, **kwargs):
            factory_calls.append(kwargs)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({
            "openrouter": HostedFactory,
            "external-hosted": HostedFactory,
        }),
    )

    kwargs = {} if service_provider is None else {"service_provider": service_provider}
    with pytest.raises(LLMConfigError):
        UniversalLLMAPIAdapter(
            organization=organization,
            model="gpt-5.2" if organization == "openai" else "mistral-large",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url=base_url,
            **kwargs,
        )

    assert factory_calls == []
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
def test_getattr_missing_raises_attribute_error(monkeypatch):
    @dataclass
    class FakeAdapter(universal_module.LLMAdapterBase):
        company: str = "anthropic"
        model: str = ""
        api_key: str = ""

        def chat(self, *args, **kwargs):
            return {"response": "ok"}

        def stream_chat(self, *args, **kwargs):
            yield "streamed"

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"anthropic": FakeAdapter}),
    )
    adapter = UniversalLLMAPIAdapter(
        organization="anthropic",
        model="claude-sonnet-4-6",
        api_key="k",
    )
    with pytest.raises(AttributeError):
        adapter.nonexistent_method()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("api_variant_option", "expected_variant"),
    [
        ({}, "chat_completions"),
        ({"api_variant": None}, "chat_completions"),
        ({"api_variant": "chat_completions"}, "chat_completions"),
        ({"api_variant": "responses"}, "responses"),
    ],
)
def test_facade_api_variant_defaults_and_passes_resolved_value_to_generic_factory(
    monkeypatch, openai_compatible_no_io, api_variant_option, expected_variant
):
    """Connection contract:

    organization — “Exact `openai_compatible` selector; other organizations retain native selection.”
    model — “Existing nonempty exact string, no registry alias/snapshot inference.”
    key — “Existing explicit nonempty credential; never persisted or disclosed.”
    transport — “Existing requests default, explicit optional sync HTTPX, optional async.”
    provider — “Omitted means compatible mode's own key; conflicting value fails.”
    root — “Facade default None; valid HTTP(S) API root required only in compatible mode.”
    API — “Facade default None; compatible effective default `chat_completions`, otherwise exact `chat_completions` or `responses`. Non-None is forbidden for other organizations.”
    """
    factory_calls = []

    class GenericFactory:
        def __init__(self, **kwargs):
            factory_calls.append(kwargs)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"openai_compatible": GenericFactory}),
    )
    facade = UniversalLLMAPIAdapter(
        organization="openai_compatible",
        model="vendor/exact-model-name",
        api_key=SYNTHETIC_API_KEY_MARKER,
        base_url="https://example.invalid/gateway/v1///",
        **api_variant_option,
    )

    assert facade.model == "vendor/exact-model-name"
    assert facade.service_provider == "openai_compatible"
    assert factory_calls == [{
        "company": "openai_compatible",
        "model": "vendor/exact-model-name",
        "api_key": SYNTHETIC_API_KEY_MARKER,
        "transport": "requests",
        "service_provider": "openai_compatible",
        "base_url": "https://example.invalid/gateway/v1",
        "api_variant": expected_variant,
    }]


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_variant",
    [
        "",
        " ",
        "chat_completions ",
        " Chat_Completions",
        "Chat_Completions",
        "RESPONSES",
        "responses ",
        "completion",
        False,
        True,
        0,
        1,
        [],
        {},
    ],
)
def test_facade_rejects_invalid_api_variant_before_discovery_or_io(
    api_variant,
    openai_compatible_no_io,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(LLMConfigError):
        UniversalLLMAPIAdapter(
            organization="openai_compatible",
            model="vendor/exact-model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url="https://example.invalid/v1",
            api_variant=api_variant,
        )
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("organization", "service_provider"),
    [("openai", None), ("mistral", "external-hosted")],
)
@pytest.mark.parametrize(
    "api_variant",
    ["chat_completions", "responses", "invalid", "", False, 0],
)
def test_noncompatible_api_variant_rejected_before_native_or_hosted_factory(
    monkeypatch,
    openai_compatible_no_io,
    openai_compatible_no_adapter_selection,
    organization,
    service_provider,
    api_variant,
):
    factory_calls = []

    class HostedFactory:
        def __init__(self, **kwargs):
            factory_calls.append(kwargs)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"external-hosted": HostedFactory}),
    )
    options = {} if service_provider is None else {"service_provider": service_provider}
    with pytest.raises(LLMConfigError):
        UniversalLLMAPIAdapter(
            organization=organization,
            model="gpt-5.2" if organization == "openai" else "vendor/model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            api_variant=api_variant,
            **options,
        )

    assert factory_calls == []
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_variant_option",
    [{}, {"api_variant": None}],
)
def test_legacy_factory_kwargs_omit_api_variant_for_omitted_and_none(
    monkeypatch, openai_compatible_no_io, api_variant_option
):
    factory_calls = []

    class LegacyFactory:
        def __init__(self, **kwargs):
            factory_calls.append(kwargs)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({"legacy-provider": LegacyFactory}),
    )
    facade = UniversalLLMAPIAdapter(
        "external-org",
        "vendor/model",
        SYNTHETIC_API_KEY_MARKER,
        "requests",
        "legacy-provider",
        **api_variant_option,
    )

    assert facade.adapter is not None
    assert factory_calls == [{
        "company": "external-org",
        "model": "vendor/model",
        "api_key": SYNTHETIC_API_KEY_MARKER,
        "transport": "requests",
        "service_provider": "legacy-provider",
    }]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("organization", "provider_option", "expected_company", "expected_provider"),
    [
        ("openai", {}, "openai", "openai"),
        (
            "mistral",
            {"service_provider": "external-hosted"},
            "mistral",
            "external-hosted",
        ),
    ],
)
@pytest.mark.parametrize("api_variant_option", [{}, {"api_variant": None}])
def test_native_and_hosted_factory_kwargs_omit_api_variant_and_root(
    monkeypatch,
    openai_compatible_no_io,
    organization,
    provider_option,
    expected_company,
    expected_provider,
    api_variant_option,
):
    factory_calls = []

    class FactorySpy:
        def __init__(self, **kwargs):
            factory_calls.append(kwargs)

    monkeypatch.setattr(
        universal_module,
        "SERVICE_PROVIDER_REGISTRY",
        ServiceProviderRegistry({
            "openai": FactorySpy,
            "external-hosted": FactorySpy,
        }),
    )
    facade = UniversalLLMAPIAdapter(
        organization,
        "gpt-5.2" if organization == "openai" else "vendor/model",
        SYNTHETIC_API_KEY_MARKER,
        **provider_option,
        **api_variant_option,
    )

    assert facade.adapter is not None
    assert factory_calls == [{
        "company": expected_company,
        "model": "gpt-5.2" if organization == "openai" else "vendor/model",
        "api_key": SYNTHETIC_API_KEY_MARKER,
        "transport": "requests",
        "service_provider": expected_provider,
    }]


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_variant_option",
    [{}, {"api_variant": None}, {"api_variant": "chat_completions"},
     {"api_variant": "responses"}],
)
@pytest.mark.parametrize("resource_suffix", ["/chat/completions", "/responses"])
def test_facade_rejects_both_full_resource_roots_for_every_api_variant(
    openai_compatible_no_io,
    openai_compatible_no_adapter_selection,
    api_variant_option,
    resource_suffix,
):
    with pytest.raises(LLMConfigError):
        UniversalLLMAPIAdapter(
            organization="openai_compatible",
            model="vendor/model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url=f"https://example.invalid/gateway/v1{resource_suffix}/",
            **api_variant_option,
        )
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
def test_compatible_seventh_positional_argument_selects_responses_before_io(
    openai_compatible_no_io,
):
    facade = UniversalLLMAPIAdapter(
        "openai_compatible",
        "vendor/seventh-position-model",
        SYNTHETIC_API_KEY_MARKER,
        "requests",
        None,
        "https://example.invalid/gateway/v1/",
        "responses",
    )

    assert facade.model == "vendor/seventh-position-model"
    assert facade.adapter.model == "vendor/seventh-position-model"
    assert facade.base_url == "https://example.invalid/gateway/v1"
    assert facade.adapter.api_variant == "responses"


@pytest.mark.unit
def test_anthropic_compatible_seven_position_prefix_defaults_provider_and_preserves_model(
    anthropic_compatible_no_side_effects,
):
    model = "claude-haiku-4-5-20251001"
    facade = UniversalLLMAPIAdapter(
        "anthropic_compatible",
        model,
        SYNTHETIC_API_KEY_MARKER,
        "requests",
        None,
        "https://example.invalid/proxy/v1/",
        None,
    )

    assert isinstance(facade.adapter, _anthropic_compatible_adapter_class())
    parameters = inspect.signature(UniversalLLMAPIAdapter).parameters
    assert list(parameters) == [
        "organization", "model", "api_key", "transport", "service_provider",
        "base_url", "api_variant", "error_rules",
    ]
    assert parameters["error_rules"].kind is inspect.Parameter.KEYWORD_ONLY
    assert facade.organization == "anthropic_compatible"
    assert facade.service_provider == facade.adapter.service_provider == "anthropic_compatible"
    assert facade.model == facade.adapter.model == model
    assert facade.base_url == facade.adapter.base_url == "https://example.invalid/proxy/v1"
    assert facade.adapter.model_spec is None
    assert facade.adapter.pricing is None
    assert facade.adapter.is_reasoning is False
    assert facade.adapter.is_adaptive_thinking is False
    assert anthropic_compatible_no_side_effects == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:8000/v1",
        "https://example.invalid/proxy/tenant/V1///",
        "https://[2001:db8::1]:9443/gateway/messages-v1/",
    ],
)
@pytest.mark.parametrize(
    "service_provider_option", [{}, {"service_provider": "anthropic_compatible"}]
)
def test_anthropic_compatible_facade_accepts_and_normalizes_explicit_roots(
    base_url, service_provider_option, anthropic_compatible_no_side_effects
):
    model = "vendor/Qwen3.5-Plus-2026-11"
    facade = UniversalLLMAPIAdapter(
        organization="anthropic_compatible",
        model=model,
        api_key=SYNTHETIC_API_KEY_MARKER,
        base_url=base_url,
        **service_provider_option,
    )

    assert isinstance(facade.adapter, _anthropic_compatible_adapter_class())
    assert facade.model == facade.adapter.model == model
    assert facade.adapter.model_spec is None
    assert facade.adapter.pricing is None
    assert facade.adapter.base_url == base_url.rstrip("/")
    assert anthropic_compatible_no_side_effects == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "base_url",
    [
        None,
        "",
        "   ",
        False,
        0,
        "localhost:8000/v1",
        "//example.invalid/v1",
        "ftp://example.invalid/v1",
        "http:///v1",
        "https://example.invalid:bad/v1",
        "https://example.invalid:65536/v1",
        "https://[2001:db8::zz]:9443/v1",
        "https://user:synthetic-url-secret@example.invalid/v1",
        "https://example.invalid/v1?synthetic-query-secret",
        "https://example.invalid/v1#synthetic-fragment-secret",
        "https://example.invalid/v1\n/messages",
        "https://example.invalid/proxy/v1/messages",
        "https://example.invalid/proxy/v1/messages/",
        "https://example.invalid/messages",
    ],
)
def test_anthropic_compatible_facade_rejects_invalid_roots_without_discovery_or_io(
    base_url,
    anthropic_compatible_no_side_effects,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization="anthropic_compatible",
            model="vendor/model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url=base_url,
        )

    diagnostic = f"{error.value!s} {error.value!r}"
    for secret in (
        SYNTHETIC_API_KEY_MARKER,
        "synthetic-url-secret",
        "synthetic-query-secret",
        "synthetic-fragment-secret",
    ):
        assert secret not in diagnostic
    assert any(word in diagnostic.lower() for word in ("base_url", "root", "url", "endpoint"))
    assert anthropic_compatible_no_side_effects == []
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "api_variant_option",
    [
        {"api_variant": "chat_completions"},
        {"api_variant": "responses"},
        {"api_variant": "messages"},
        {"api_variant": ""},
        {"api_variant": False},
    ],
)
def test_anthropic_compatible_facade_rejects_api_selector_before_selection(
    api_variant_option,
    anthropic_compatible_no_side_effects,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization="anthropic_compatible",
            model="vendor/model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url="https://example.invalid/v1",
            **api_variant_option,
        )
    assert "api_variant" in str(error.value).lower()
    assert anthropic_compatible_no_side_effects == []
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "service_provider",
    [
        "anthropic",
        "openai_compatible",
        "",
        0,
    ],
)
def test_anthropic_compatible_facade_rejects_provider_conflicts_before_selection(
    service_provider,
    anthropic_compatible_no_side_effects,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(LLMConfigError) as error:
        UniversalLLMAPIAdapter(
            organization="anthropic_compatible",
            model="vendor/model",
            api_key=SYNTHETIC_API_KEY_MARKER,
            base_url="https://example.invalid/v1",
            service_provider=service_provider,
        )
    assert any(
        term in str(error.value).lower()
        for term in ("service_provider", "service provider", "provider")
    )
    assert anthropic_compatible_no_side_effects == []
    assert openai_compatible_no_adapter_selection == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model", "api_key"),
    [
        ("", SYNTHETIC_API_KEY_MARKER),
        ("vendor/model", ""),
        (None, SYNTHETIC_API_KEY_MARKER),
        (17, SYNTHETIC_API_KEY_MARKER),
        (True, SYNTHETIC_API_KEY_MARKER),
        ("vendor/model", None),
        ("vendor/model", 23),
        ("vendor/model", False),
    ],
)
def test_anthropic_compatible_facade_rejects_invalid_common_fields_before_selection(
    model,
    api_key,
    anthropic_compatible_no_side_effects,
    openai_compatible_no_adapter_selection,
):
    with pytest.raises(ValueError):
        UniversalLLMAPIAdapter(
            organization="anthropic_compatible",
            model=model,
            api_key=api_key,
            base_url="https://example.invalid/v1",
        )
    assert anthropic_compatible_no_side_effects == []
    assert openai_compatible_no_adapter_selection == []
