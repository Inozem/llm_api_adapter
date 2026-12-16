"""Qwen-specific attachment profile validation."""

from __future__ import annotations

from llm_api_adapter.llm_registry.llm_registry import ModelSpec
from llm_api_adapter.models.messages.chat_message import Messages, UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart


def validate_document_parts(
    messages: Messages,
    *,
    model: str,
    model_spec: ModelSpec | None,
) -> bool:
    """Validate PDF forms against this model's exact profile before serialization."""
    profile = model_spec.capability_exceptions if model_spec is not None else None
    found_document = False
    for message in messages.items:
        if not isinstance(message, UserMessage) or not message.files:
            continue
        for file in message.files:
            if not isinstance(file, DocumentPart):
                continue
            found_document = True
            capability_id = "pdf_url" if file._is_url() else "pdf_bytes"
            if profile is None or any(
                exception.capability_id == capability_id
                and exception.behavior_id != "pass"
                for exception in profile
            ):
                raise ValueError(
                    f"Qwen model {model} does not support DocumentPart; "
                    "PDF and OCR are unavailable for this input."
                )
    return found_document


__all__ = ["validate_document_parts"]
