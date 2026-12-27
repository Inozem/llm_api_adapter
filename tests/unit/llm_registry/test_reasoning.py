from dataclasses import replace

import pytest

from src.llm_api_adapter.errors.config_errors import LLMReasoningLevelError
from src.llm_api_adapter.llm_registry.llm_registry import (
    CategoricalReasoningCapability,
    DEFAULT_REGISTRY_PATH,
    NumericReasoningCapability,
    RegistrySpec,
)
from src.llm_api_adapter.llm_registry.reasoning import (
    CANONICAL_REASONING_LEVELS,
    ReasoningResolution,
    resolve_reasoning_level,
)


@pytest.fixture(scope="module")
def registry():
    return RegistrySpec(path=str(DEFAULT_REGISTRY_PATH))


def _model(registry, organization, model_name):
    return registry.organizations[organization].models[model_name]


def _numeric_model(
    registry,
    *,
    min_budget_tokens,
    max_budget_tokens,
    can_disable_thinking=False,
):
    return replace(
        _model(registry, "google", "gemini-3.1-pro-preview"),
        name="synthetic-google-numeric-model",
        reasoning_capability=NumericReasoningCapability(
            min_budget_tokens=min_budget_tokens,
            max_budget_tokens=max_budget_tokens,
            can_disable_thinking=can_disable_thinking,
        ),
    )


@pytest.mark.unit
def test_canonical_reasoning_scale_is_public_and_ordered():
    assert CANONICAL_REASONING_LEVELS == (
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "very_high",
    )


@pytest.mark.unit
def test_anthropic_opus_4_5_max_reasoning_fits_below_messages_output_ceiling(registry):
    model = _model(registry, "anthropic", "claude-opus-4-5")
    resolution = resolve_reasoning_level(
        model,
        "very_high",
    )

    assert resolution.provider_value == model.reasoning_capability.max_budget_tokens
    assert resolution.provider_value < model.limits.max_output_tokens


@pytest.mark.unit
def test_categorical_string_uses_direct_match_before_projection(registry):
    resolution = resolve_reasoning_level(
        _model(registry, "openai", "gpt-5.5"),
        "high",
    )

    assert resolution == ReasoningResolution(
        provider_value="high",
        reason="categorical_direct_match",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model_name", "reasoning_level"),
    [
        ("gpt-5.5", "xhigh"),
        ("gpt-5.6-sol", "max"),
    ],
)
def test_categorical_string_accepts_provider_native_levels_outside_canonical_scale(
    registry,
    model_name,
    reasoning_level,
):
    resolution = resolve_reasoning_level(
        _model(registry, "openai", model_name),
        reasoning_level,
    )

    assert resolution == ReasoningResolution(
        provider_value=reasoning_level,
        reason="categorical_direct_match",
    )


@pytest.mark.unit
def test_categorical_string_projects_canonical_level_with_upward_rounding(registry):
    resolution = resolve_reasoning_level(
        _model(registry, "openai", "gpt-5.5"),
        "minimal",
    )

    assert resolution == ReasoningResolution(
        provider_value="low",
        reason="categorical_canonical_projection",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reasoning_level", "expected_value"),
    [
        ("minimal", "low"),
        ("very_high", "high"),
    ],
)
def test_categorical_projection_without_none_uses_the_working_scale(
    registry,
    reasoning_level,
    expected_value,
):
    resolution = resolve_reasoning_level(
        _model(registry, "google", "gemini-3.1-pro-preview"),
        reasoning_level,
    )

    assert resolution == ReasoningResolution(
        provider_value=expected_value,
        reason="categorical_canonical_projection",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("organization", "model_name"),
    [
        ("anthropic", "claude-fable-5-2"),
        ("google", "gemini-3.1-pro-preview"),
        ("openai", "gpt-6.3-astra"),
        ("openai", "gpt-6.2-astra"),
        ("openai", "gpt-6.2-sol"),
        ("openai", "gpt-6-astra"),
        ("openai", "gpt-6.1-sol"),
    ],
)
def test_categorical_none_falls_back_to_minimum_when_disable_is_unavailable(
    registry,
    organization,
    model_name,
):
    resolution = resolve_reasoning_level(
        _model(registry, organization, model_name),
        "none",
    )

    assert resolution.provider_value == "low"
    assert resolution.reason == "none_to_minimum"
    assert "cannot disable reasoning" in resolution.warning


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model_name", "expected_rates"),
    (
        (
            "gpt-6.3-astra",
            ((8, 40, 0.4, 10), (16, 60, 0.8, 20)),
        ),
        (
            "gpt-6.2-astra",
            ((8, 40, 0.4, 10), (16, 60, 0.8, 20)),
        ),
        (
            "gpt-6.2-sol",
            ((2, 10, 0.1, 2.5), (4, 15, 0.2, 5)),
        ),
    ),
)
def test_openai_astra_and_sol_models_have_verified_registry_metadata(
    registry, model_name, expected_rates
):
    model = _model(registry, "openai", model_name)

    assert model.limits.context_window_tokens == 1_050_000
    assert model.limits.max_output_tokens == 128_000
    assert model.reasoning_capability.allowed_values == (
        "low", "medium", "high", "xhigh", "max",
    )
    assert model.request_rules.api_variant == "responses"
    assert [rule.arguments["path"] for rule in model.request_rules.rules[1:]] == [
        "top_p",
        "temperature",
    ]
    assert [
        (
            tier.up_to_prompt_tokens,
            tier.in_per_token * 1_000_000,
            tier.out_per_token * 1_000_000,
            tier.cache_read_in_per_token * 1_000_000,
            tier.cache_write_in_per_token * 1_000_000,
        )
        for tier in model.pricing_tiers.tiers
    ] == [
        (272_000, *expected_rates[0]),
        (None, *expected_rates[1]),
    ]

    assert model.pricing_tiers.tier_for_prompt_tokens(272_000) is model.pricing_tiers.tiers[0]
    assert model.pricing_tiers.tier_for_prompt_tokens(272_001) is model.pricing_tiers.tiers[1]


@pytest.mark.unit
def test_openai_astra_has_verified_registry_metadata(registry):
    model = _model(registry, "openai", "gpt-6-astra")

    assert model.limits.context_window_tokens == 1_050_000
    assert model.limits.max_output_tokens == 128_000
    assert model.reasoning_capability.allowed_values == (
        "low", "medium", "high", "xhigh", "max",
    )
    assert model.request_rules.api_variant == "responses"
    assert [rule.arguments["path"] for rule in model.request_rules.rules[1:]] == [
        "top_p",
        "temperature",
    ]
    assert [
        (tier.up_to_prompt_tokens, tier.in_per_token, tier.out_per_token)
        for tier in model.pricing_tiers.tiers
    ] == [
        (272_000, 10 / 1_000_000, 50 / 1_000_000),
        (None, 20 / 1_000_000, 75 / 1_000_000),
    ]


@pytest.mark.unit
def test_openai_gpt56_sol_current_standard_pricing(registry):
    model = _model(registry, "openai", "gpt-5.6-sol")

    assert [
        (
            tier.up_to_prompt_tokens,
            tier.in_per_token * 1_000_000,
            tier.out_per_token * 1_000_000,
            tier.cache_read_in_per_token * 1_000_000,
            tier.cache_write_in_per_token * 1_000_000,
        )
        for tier in model.pricing_tiers.tiers
    ] == [
        (272_000, 5, 30, 0.5, 6.25),
        (None, 10, 45, 1, 12.5),
    ]


@pytest.mark.unit
def test_openai_sol_has_verified_registry_metadata(registry):
    model = _model(registry, "openai", "gpt-6-sol")

    assert model.limits.context_window_tokens == 1_050_000
    assert model.limits.max_output_tokens == 128_000
    assert model.reasoning_capability.allowed_values == (
        "none", "low", "medium", "high", "xhigh", "max",
    )
    assert model.request_rules.api_variant == "responses"
    assert [rule.handler for rule in model.request_rules.rules[1:]] == [
        "drop_parameter_unless",
        "drop_parameter_unless",
    ]
    assert [
        (tier.up_to_prompt_tokens, tier.in_per_token, tier.out_per_token)
        for tier in model.pricing_tiers.tiers
    ] == [
        (272_000, 2 / 1_000_000, 10 / 1_000_000),
        (None, 4 / 1_000_000, 15 / 1_000_000),
    ]


@pytest.mark.unit
def test_openai_terra_has_verified_registry_metadata(registry):
    model = _model(registry, "openai", "gpt-6.1-terra")

    assert model.limits.context_window_tokens == 1_050_000
    assert model.limits.max_output_tokens == 128_000
    assert model.reasoning_capability.allowed_values == (
        "none", "low", "medium", "high", "xhigh", "max",
    )
    assert model.request_rules.api_variant == "responses"
    assert [rule.handler for rule in model.request_rules.rules[1:]] == [
        "drop_parameter_unless",
        "drop_parameter_unless",
    ]
    assert [rule.arguments["path"] for rule in model.request_rules.rules[1:]] == [
        "top_p",
        "temperature",
    ]
    assert [
        (
            tier.up_to_prompt_tokens,
            tier.in_per_token,
            tier.out_per_token,
            tier.cache_read_in_per_token,
            tier.cache_write_in_per_token,
        )
        for tier in model.pricing_tiers.tiers
    ] == [
        (
            272_000,
            1 / 1_000_000,
            5 / 1_000_000,
            0.05 / 1_000_000,
            1.25 / 1_000_000,
        ),
        (
            None,
            2 / 1_000_000,
            7.5 / 1_000_000,
            0.1 / 1_000_000,
            2.5 / 1_000_000,
        ),
    ]


@pytest.mark.unit
def test_openai_luna_has_verified_registry_metadata(registry):
    model = _model(registry, "openai", "gpt-6-luna")

    assert model.limits.context_window_tokens == 1_050_000
    assert model.limits.max_output_tokens == 128_000
    assert model.reasoning_capability.allowed_values == (
        "none", "low", "medium", "high", "xhigh", "max",
    )
    assert model.request_rules.api_variant == "responses"
    assert [rule.handler for rule in model.request_rules.rules[1:]] == [
        "drop_parameter_unless",
        "drop_parameter_unless",
    ]
    assert [
        (tier.up_to_prompt_tokens, tier.in_per_token, tier.out_per_token)
        for tier in model.pricing_tiers.tiers
    ] == [
        (272_000, 0.1 / 1_000_000, 0.5 / 1_000_000),
        (None, 0.2 / 1_000_000, 0.75 / 1_000_000),
    ]


@pytest.mark.unit
def test_anthropic_opus_5_5_has_verified_registry_metadata(registry):
    model = _model(registry, "anthropic", "claude-opus-5-5")

    assert model.limits.context_window_tokens == 1_000_000
    assert model.limits.max_output_tokens == 128_000
    assert model.reasoning_capability.allowed_values == (
        "low", "medium", "high", "xhigh", "max",
    )
    assert model.is_adaptive_thinking is True
    assert model.request_rules.allowed_tool_choice_modes == frozenset({"auto", "none"})
    assert [
        (tier.up_to_prompt_tokens, tier.in_per_token, tier.out_per_token)
        for tier in model.pricing_tiers.tiers
    ] == [(None, 4 / 1_000_000, 20 / 1_000_000)]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reasoning_level", "expected_value"),
    [
        (0, "none"),
        (1, "low"),
        (262_500, "low"),
        (262_501, "medium"),
        (525_000, "medium"),
        (525_001, "high"),
        (787_500, "high"),
        (787_501, "xhigh"),
        (1_050_000, "xhigh"),
        (2_000_000, "xhigh"),
    ],
)
def test_categorical_integer_uses_virtual_context_window_percentage(
    registry,
    reasoning_level,
    expected_value,
):
    resolution = resolve_reasoning_level(
        _model(registry, "openai", "gpt-5.5"),
        reasoning_level,
    )

    assert resolution.provider_value == expected_value
    assert resolution.reason == "categorical_context_window_percentage"
    assert isinstance(resolution.provider_value, str)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reasoning_level", "expected_value"),
    [
        (0, "low"),
        (1, "low"),
        (349_525, "low"),
        (349_526, "medium"),
        (699_050, "medium"),
        (699_051, "high"),
    ],
)
def test_categorical_integer_without_none_uses_the_working_scale(
    registry,
    reasoning_level,
    expected_value,
):
    resolution = resolve_reasoning_level(
        _model(registry, "google", "gemini-3.1-pro-preview"),
        reasoning_level,
    )

    assert resolution.provider_value == expected_value
    assert resolution.reason == "categorical_context_window_percentage"


@pytest.mark.unit
def test_categorical_projection_needs_no_provider_specific_mapping(registry):
    model = replace(
        _model(registry, "openai", "gpt-5.5"),
        reasoning_capability=CategoricalReasoningCapability(
            allowed_values=("conserve", "focus"),
        ),
    )

    resolution = resolve_reasoning_level(model, "high")

    assert resolution.provider_value == "focus"
    assert resolution.reason == "categorical_canonical_projection"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("reasoning_level", "expected_budget"),
    [
        ("minimal", 128),
        ("low", 8_288),
        ("medium", 16_448),
        ("high", 24_608),
        ("very_high", 32_768),
    ],
)
def test_numeric_string_interpolates_actual_budget(
    registry,
    reasoning_level,
    expected_budget,
):
    resolution = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=128,
            max_budget_tokens=32_768,
        ),
        reasoning_level,
    )

    assert resolution == ReasoningResolution(
        provider_value=expected_budget,
        reason="numeric_canonical_interpolation",
    )


@pytest.mark.unit
def test_numeric_none_disables_only_when_zero_is_supported(registry):
    disabled = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=0,
            max_budget_tokens=24_576,
            can_disable_thinking=True,
        ),
        "none",
    )
    fallback = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=128,
            max_budget_tokens=32_768,
        ),
        "none",
    )

    assert disabled == ReasoningResolution(
        provider_value=0,
        reason="numeric_disable",
    )
    assert fallback.provider_value == 128
    assert fallback.reason == "none_to_minimum"
    assert "cannot disable reasoning" in fallback.warning


@pytest.mark.unit
def test_numeric_thinking_capabilities_preserve_disable_values(registry):
    disabled = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=512,
            max_budget_tokens=24_576,
            can_disable_thinking=True,
        ),
        "none",
    )
    explicit_disabled = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=512,
            max_budget_tokens=24_576,
            can_disable_thinking=True,
        ),
        0,
    )

    assert disabled == ReasoningResolution(
        provider_value=0,
        reason="numeric_disable",
    )
    assert explicit_disabled == ReasoningResolution(
        provider_value=0,
        reason="numeric_disable",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        ("google", "gemini-3.1-pro-preview"),
        ("openai", "gpt-5.6-sol"),
    ],
)
def test_negative_reasoning_budget_is_rejected(registry, provider, model_name):
    with pytest.raises(LLMReasoningLevelError, match="non-negative"):
        resolve_reasoning_level(_model(registry, provider, model_name), -1)


@pytest.mark.unit
def test_numeric_integer_preserves_budget_and_clamps_only_below_minimum(registry):
    minimum_fallback = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=128,
            max_budget_tokens=32_768,
        ),
        127,
    )
    provider_native_maximum_error = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=128,
            max_budget_tokens=32_768,
        ),
        32_769,
    )

    assert minimum_fallback.provider_value == 128
    assert minimum_fallback.reason == "numeric_minimum_fallback"
    assert "below the model minimum" in minimum_fallback.warning
    assert provider_native_maximum_error == ReasoningResolution(
        provider_value=32_769,
        reason="numeric_budget",
    )


@pytest.mark.unit
def test_numeric_integer_preserves_declared_budget_boundaries(registry):
    minimum = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=128,
            max_budget_tokens=32_768,
        ),
        128,
    )
    maximum = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=128,
            max_budget_tokens=32_768,
        ),
        32_768,
    )
    zero = resolve_reasoning_level(
        _numeric_model(
            registry,
            min_budget_tokens=0,
            max_budget_tokens=24_576,
            can_disable_thinking=True,
        ),
        0,
    )

    assert minimum == ReasoningResolution(
        provider_value=128,
        reason="numeric_budget",
    )
    assert maximum == ReasoningResolution(
        provider_value=32_768,
        reason="numeric_budget",
    )
    assert zero == ReasoningResolution(
        provider_value=0,
        reason="numeric_budget",
    )


@pytest.mark.unit
def test_non_reasoning_model_returns_disabled_resolution_with_warning(registry):
    resolution = resolve_reasoning_level(
        _model(registry, "openai", "gpt-4.1"),
        "high",
    )

    assert resolution.provider_value is None
    assert resolution.reason == "unsupported_model"
    assert "does not support reasoning" in resolution.warning


@pytest.mark.unit
@pytest.mark.parametrize("reasoning_level", [True, 1.5, "unknown"])
def test_reasoning_resolver_rejects_invalid_public_levels(registry, reasoning_level):
    with pytest.raises(LLMReasoningLevelError, match="Invalid reasoning level"):
        resolve_reasoning_level(
            _model(registry, "openai", "gpt-5.5"),
            reasoning_level,
        )
