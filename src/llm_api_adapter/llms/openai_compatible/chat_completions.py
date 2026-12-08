from collections.abc import Mapping


def prepare_compatible_chat_payload(
    model: str, kwargs: dict, *, streaming: bool
) -> dict:
    """Prepare the fixed compatible Chat Completions wire policy."""
    payload = {"model": model, **dict(kwargs)}

    max_tokens = payload.pop("max_tokens", None)
    if max_tokens is not None:
        payload["max_completion_tokens"] = max_tokens

    _omit_numeric_sampling_defaults(payload)

    if streaming:
        stream_options = payload.get("stream_options")
        payload["stream_options"] = {
            **(dict(stream_options) if isinstance(stream_options, Mapping) else {}),
            "include_usage": True,
        }

    return payload


def _omit_numeric_sampling_defaults(payload: dict) -> None:
    """Omit shared numeric defaults while preserving booleans and overrides."""
    for key in ("temperature", "top_p"):
        value = payload.get(key)
        is_numeric_default = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value == 1
        )
        if is_numeric_default:
            payload.pop(key)


__all__ = ["prepare_compatible_chat_payload"]
