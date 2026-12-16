"""Kimi-specific message attachment acceptance checks."""

from __future__ import annotations

from llm_api_adapter.models.messages.chat_message import Messages, UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart


def validate_attachments(messages: Messages) -> None:
    """Reject public image URLs and documents unsupported by Kimi's API."""
    for message in messages.items:
        if not isinstance(message, UserMessage) or not message.files:
            continue
        for file_part in message.files:
            if isinstance(file_part, ImagePart) and file_part._is_url():
                raise ValueError(
                    "Kimi does not support public ImagePart URLs; pass image "
                    "bytes or a data URI instead",
                )
            if isinstance(file_part, DocumentPart):
                raise ValueError(
                    "Kimi does not support DocumentPart because its Files API "
                    "cannot attach PDF bytes and public URLs through the same "
                    "Chat Completions contract",
                )
