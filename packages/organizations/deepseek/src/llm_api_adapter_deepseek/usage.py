"""DeepSeek usage normalization and registry-backed token pricing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone
from math import isfinite
from typing import Any, Callable, Mapping, Optional

from llm_api_adapter.adapters.openai_compatible.common.usage import _token_count
from llm_api_adapter.models.responses.chat_response import ChatResponse, Usage
from llm_api_adapter.llm_registry.llm_registry import Pricing

from .registry import ORGANIZATION_DATA


@dataclass
class DeepSeekUsage(Usage):
    """Provider usage with optional native reasoning token details."""

    cached_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None


def normalize_usage_counts(raw_usage: Any) -> Optional[Usage]:
    """Validate base and cache counts without interpreting reasoning details."""
    if not isinstance(raw_usage, Mapping):
        return None

    input_tokens = raw_usage.get("input_tokens")
    output_tokens = raw_usage.get("output_tokens")
    total_tokens = raw_usage.get("total_tokens")
    counts = (input_tokens, output_tokens, total_tokens)
    if any(value is not None and _token_count(value) is None for value in counts):
        return None
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    if input_tokens is not None and output_tokens is not None:
        exact_total = input_tokens + output_tokens
        if total_tokens is not None and total_tokens != exact_total:
            return None
        total_tokens = exact_total

    cached_tokens = None
    input_details = raw_usage.get("input_tokens_details")
    if input_details is not None:
        if not isinstance(input_details, Mapping):
            return None
        if "cached_tokens" in input_details:
            cached_tokens = input_details.get("cached_tokens")
            if cached_tokens is not None and _token_count(cached_tokens) is None:
                return None
            if cached_tokens is not None and input_tokens is not None and cached_tokens > input_tokens:
                return None

    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
    )


def normalize_deepseek_usage(raw_usage: Any) -> Optional[DeepSeekUsage]:
    """Validate completed-response reasoning details and retain provider usage."""
    usage = normalize_usage_counts(raw_usage)
    if usage is None:
        return None
    reasoning_tokens = None
    output_details = raw_usage.get("output_tokens_details")
    if output_details is not None:
        if not isinstance(output_details, Mapping):
            return None
        if "reasoning_tokens" in output_details:
            reasoning_tokens = output_details.get("reasoning_tokens")
            if reasoning_tokens is not None and (
                _token_count(reasoning_tokens) is None
                or (
                    usage.output_tokens is not None
                    and reasoning_tokens > usage.output_tokens
                )
            ):
                return None

    return DeepSeekUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cached_tokens=usage.cached_tokens,
        reasoning_tokens=reasoning_tokens,
    )


def dispatch_pricing_multiplier(model_name: str, dispatch_time: datetime) -> Optional[float]:
    """Resolve a model's documented UTC pricing window from its registry entry."""
    models = ORGANIZATION_DATA.get("models")
    model = models.get(model_name) if isinstance(models, Mapping) else None
    schedule = model.get("pricing_schedule") if isinstance(model, Mapping) else None
    if not isinstance(schedule, Mapping) or schedule.get("timezone") != "UTC":
        return None
    if (
        not isinstance(dispatch_time, datetime)
        or dispatch_time.tzinfo is None
        or dispatch_time.utcoffset() is None
    ):
        return None
    try:
        pricing_time = dispatch_time.astimezone(timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None

    weekdays = schedule.get("peak_weekdays")
    windows = schedule.get("peak_windows")
    if (
        not isinstance(weekdays, list)
        or any(
            isinstance(day, bool)
            or not isinstance(day, int)
            or day not in range(7)
            for day in weekdays
        )
        or not isinstance(windows, list)
    ):
        return None

    peak = pricing_time.weekday() in weekdays
    if peak:
        current_time = pricing_time.time()
        for window in windows:
            if not isinstance(window, list) or len(window) != 2:
                return None
            try:
                start, end = (time.fromisoformat(value) for value in window)
            except (TypeError, ValueError):
                return None
            if start.tzinfo is not None or end.tzinfo is not None or start >= end:
                return None
            if start <= current_time < end:
                break
        else:
            peak = False

    multiplier = schedule.get("peak_multiplier" if peak else "off_peak_multiplier")
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float))
        or not isfinite(multiplier)
        or multiplier < 0
    ):
        return None
    return float(multiplier)


def apply_deepseek_pricing(
    response: ChatResponse,
    *,
    pricing: Optional[Pricing],
    resolve_multiplier: Callable[[], Optional[float]],
) -> None:
    """Apply verified token rates through the shared response accounting."""
    response.currency = None
    response.cost_input = None
    response.cost_output = None
    response.cost_total = None
    usage = response.usage
    if usage is None or not isinstance(usage, Usage) or pricing is None:
        return
    multiplier = resolve_multiplier()
    if multiplier is None:
        return
    if usage.input_tokens is not None:
        tier = pricing.tier_for_prompt_tokens(usage.input_tokens)
    elif len(pricing.tiers) == 1 and pricing.tiers[0].up_to_prompt_tokens is None:
        tier = pricing.tiers[0]
    else:
        return
    response.apply_pricing(
        price_input_per_token=tier.in_per_token * multiplier,
        price_output_per_token=tier.out_per_token * multiplier,
        currency=pricing.currency,
        price_cache_read_per_token=(
            tier.cache_read_in_per_token * multiplier
            if tier.cache_read_in_per_token is not None else None
        ),
    )
