"""Z.ai-specific attachment acceptance checks."""

from __future__ import annotations

from llm_api_adapter.models.messages.chat_message import Messages, UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart


def validate_attachments(messages: Messages, *, model: str) -> None:
    """Reject documents while leaving shared image URL/data URL handling intact."""
    for message in messages.items:
        if not isinstance(message, UserMessage) or not message.files:
            continue
        for file_part in message.files:
            if isinstance(file_part, DocumentPart):
                raise ValueError(
                    f"Z.ai model {model!r} does not support DocumentPart yet",
                )
