"""xAI Responses attachment part conversion and uploaded-ID binding."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from llm_api_adapter.models.messages.chat_message import Messages, UserMessage
from llm_api_adapter.models.messages.file_parts import (
    DocumentPart,
    FilePart,
    ImagePart,
)

from . import documents as _documents


def to_responses_input_part(
    message: UserMessage,
    part: FilePart,
    uploaded_document_ids: Iterator[str],
) -> dict[str, Any]:
    """Convert one supported file part, consuming byte-PDF IDs in input order."""
    if not isinstance(part, (ImagePart, DocumentPart)):
        raise ValueError(f"xAI does not support {type(part).__name__} file input")

    if isinstance(part, DocumentPart) and not part._is_url():
        try:
            file_id = next(uploaded_document_ids)
        except StopIteration as error:
            raise ValueError(
                "xAI document upload did not return a file id",
            ) from error
        return {"type": "input_file", "file_id": file_id}

    return message._part_to_openai_responses(part)


def document_uploads(messages: Messages) -> tuple[DocumentPart, ...]:
    """Return PDFs that need an xAI upload rather than a public URL."""
    return tuple(
        slot.document
        for slot in _documents._prepare_pdf_slots(messages)
    )
