"""Private xAI PDF slot preparation and upload materialization."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from llm_api_adapter.models.messages.chat_message import Messages, UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart


_XAI_ADAPTER_FILE_TTL_SECONDS = 86_400


@dataclass(frozen=True, repr=False)
class _PDFSlot:
    """Locate one byte-backed document in normalized message history."""

    message_index: int
    part_index: int
    document: DocumentPart = field(repr=False)


@dataclass(frozen=True, repr=False)
class _PDFReceipt:
    """Associate a private uploaded identity with its original slot."""

    slot: _PDFSlot = field(repr=False)
    file_id: str = field(repr=False)


@dataclass(frozen=True, repr=False)
class _PDFMaterialization:
    """Retain ordered slots and their invocation-local upload receipts."""

    slots: tuple[_PDFSlot, ...] = field(repr=False)
    receipts: tuple[_PDFReceipt, ...] = field(repr=False)
    uploaded_document_ids: tuple[str, ...] = field(repr=False)

    @property
    def file_ids(self) -> tuple[str, ...]:
        """Return provider identities in their original upload order."""
        if len(self.receipts) != len(self.slots):
            return self.uploaded_document_ids
        if len(self.uploaded_document_ids) != len(self.slots):
            return self.uploaded_document_ids
        return tuple(
            receipt.file_id
            for receipt in sorted(
                self.receipts,
                key=lambda receipt: (
                    receipt.slot.message_index,
                    receipt.slot.part_index,
                ),
            )
        )


def _prepare_pdf_slots(messages: Messages) -> tuple[_PDFSlot, ...]:
    """Find byte-backed PDFs without decoding or changing caller history."""
    return tuple(
        _PDFSlot(message_index, part_index, part)
        for message_index, message in enumerate(messages.items)
        if isinstance(message, UserMessage) and message.files
        for part_index, part in enumerate(message.files)
        if isinstance(part, DocumentPart) and not part._is_url()
    )


def _document_upload_content(document: DocumentPart) -> bytes:
    """Decode one document immediately before its upload operation."""
    if document.data is not None:
        return document.data
    try:
        return base64.b64decode(document._get_b64_data(), validate=True)
    except (ValueError, IndexError, binascii.Error) as error:
        raise ValueError("xAI PDF data must be valid base64") from error


def _upload_pdf_slots(
    documents: tuple[DocumentPart, ...],
    upload_file: Callable[..., str],
    timeout_s: float | None,
) -> tuple[str, ...]:
    """Upload each PDF sequentially with native multipart settings."""
    return tuple(
        upload_file(
            content=_document_upload_content(document),
            filename="document.pdf",
            content_type="application/pdf",
            expires_after=_XAI_ADAPTER_FILE_TTL_SECONDS,
            timeout=timeout_s,
        )
        for document in documents
    )


async def _aupload_pdf_slots(
    documents: tuple[DocumentPart, ...],
    upload_file: Callable[..., Awaitable[str]],
    timeout_s: float | None,
) -> tuple[str, ...]:
    """Upload each PDF sequentially through the native async client."""
    uploaded_ids: list[str] = []
    for document in documents:
        uploaded_ids.append(
            await upload_file(
                content=_document_upload_content(document),
                filename="document.pdf",
                content_type="application/pdf",
                expires_after=_XAI_ADAPTER_FILE_TTL_SECONDS,
                timeout=timeout_s,
            ),
        )
    return tuple(uploaded_ids)


def _materialize_pdf_receipts(
    slots: tuple[_PDFSlot, ...],
    uploaded_document_ids: tuple[str, ...],
) -> _PDFMaterialization:
    """Bind returned file identities to ordered normalized-history slots."""
    return _PDFMaterialization(
        slots=slots,
        receipts=tuple(
            _PDFReceipt(slot, file_id)
            for slot, file_id in zip(slots, uploaded_document_ids)
        ),
        uploaded_document_ids=uploaded_document_ids,
    )


def _materialize_responses_parameters(
    parameters: dict[str, Any],
    messages: Messages,
    slots: tuple[_PDFSlot, ...],
    uploaded_document_ids: tuple[str, ...],
    serialize_input: Callable[..., list[dict[str, Any]]],
) -> dict[str, Any]:
    """Copy parameters and serialize input with slot-matched upload receipts."""
    materialization = _materialize_pdf_receipts(slots, uploaded_document_ids)
    if len(uploaded_document_ids) == len(slots):
        expected = _prepare_pdf_slots(messages)
        expected_by_position = {
            (slot.message_index, slot.part_index): slot.document
            for slot in expected
        }
        provided_positions = [
            (slot.message_index, slot.part_index)
            for slot in slots
        ]
        if (
            len(slots) != len(expected)
            or len(set(provided_positions)) != len(slots)
            or set(provided_positions) != set(expected_by_position)
            or any(
                slot.document is not expected_by_position.get(
                    (slot.message_index, slot.part_index),
                )
                for slot in slots
            )
        ):
            raise ValueError("xAI document receipts do not match input slots")
    result = dict(parameters)
    result["input"] = serialize_input(
        messages,
        uploaded_document_ids=materialization.file_ids,
    )
    return result


