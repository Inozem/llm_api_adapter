from .chat_completions import _omit_numeric_sampling_defaults


def prepare_compatible_responses_payload(model: str, kwargs: dict) -> dict:
    """Prepare stateless compatible Responses fields without Chat policy."""
    payload = {"model": model, **dict(kwargs)}

    if "messages" in payload:
        payload["input"] = payload.pop("messages")

    max_tokens = payload.pop("max_tokens", None)
    if max_tokens is not None:
        payload["max_output_tokens"] = max_tokens
    elif payload.get("max_output_tokens") is None:
        payload.pop("max_output_tokens", None)

    for key in (
        "max_completion_tokens",
        "stream_options",
        "reasoning_effort",
        "reasoning_level",
        "capture_reasoning",
        "reasoning",
        "previous_response_id",
        "conversation",
    ):
        payload.pop(key, None)

    _omit_numeric_sampling_defaults(payload)

    payload["store"] = False
    return payload


__all__ = ["prepare_compatible_responses_payload"]
