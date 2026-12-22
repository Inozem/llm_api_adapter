"""Infomaniak model attachment restrictions."""

from __future__ import annotations

from llm_api_adapter.errors import LLMConfigError
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter.models.messages.chat_message import Messages
from llm_api_adapter.llm_registry.llm_registry import ModelSpec


def validate_attachments(messages: Messages, model_spec: ModelSpec | None) -> None:
    """Apply this exact model's attachment exceptions after normalization."""
    exceptions = {
        item.capability_id: item.behavior_id
        for item in ((model_spec.capability_exceptions or ()) if model_spec else ())
    }
    for message in messages.items:
        for part in getattr(message, "files", None) or ():
            if isinstance(part, DocumentPart) and exceptions.get(
                "pdf_url" if part._is_url() else "pdf_bytes"
            ) == "rejected_before_transport":
                raise LLMConfigError(
                    message="Infomaniak does not support PDF attachments; send extracted text instead."
                )
            if isinstance(part, ImagePart) and part._is_url() and (
                exceptions.get("image_url") == "rejected_before_transport"
            ):
                raise LLMConfigError(
                    message="Infomaniak does not support external image URLs; supply an inline image instead."
                )
