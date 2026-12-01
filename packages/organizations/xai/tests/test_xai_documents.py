from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PACKAGE_ROOT.parents[2]
for source in (str(PACKAGE_ROOT / "src"), str(REPOSITORY_ROOT / "src")):
    if source not in sys.path:
        sys.path.insert(0, source)

from llm_api_adapter.models.messages.chat_message import Messages, UserMessage
from llm_api_adapter.models.messages.file_parts import DocumentPart, ImagePart
from llm_api_adapter_xai import documents
from llm_api_adapter_xai.adapter import XAIAdapter


pytestmark = pytest.mark.unit


def test_pdf_slots_track_mixed_part_order_without_mutating_messages():
    first = DocumentPart(data=b"first", media_type="application/pdf")
    public = DocumentPart(url="https://example.test/public.pdf")
    last = DocumentPart(
        url="data:application/pdf;base64,bGFzdA==",
        media_type="application/pdf",
    )
    parts = [ImagePart(url="https://example.test/image.png"), first, public, last]
    history = Messages([UserMessage("report", files=parts)])
    before = deepcopy(history)

    slots = documents._prepare_pdf_slots(history)

    assert [(slot.message_index, slot.part_index) for slot in slots] == [(0, 1), (0, 3)]
    assert [slot.document for slot in slots] == [first, last]
    assert history == before


def test_materialization_binds_receipts_to_slots_and_preserves_parameter_input():
    first = DocumentPart(data=b"first", media_type="application/pdf")
    last = DocumentPart(data=b"last", media_type="application/pdf")
    history = Messages([UserMessage("summary", files=[first, last])])
    slots = documents._prepare_pdf_slots(history)
    parameters: dict[str, Any] = {"temperature": 1.0, "input": "untouched"}
    observed: dict[str, Any] = {}

    def serialize(messages: Messages, *, uploaded_document_ids: tuple[str, ...]):
        observed["messages"] = messages
        observed["ids"] = uploaded_document_ids
        return [{"role": "user", "content": list(uploaded_document_ids)}]

    materialized = documents._materialize_pdf_receipts(slots, ("file-first", "file-last"))
    result = documents._materialize_responses_parameters(
        parameters,
        history,
        slots,
        materialized.file_ids,
        serialize,
    )

    assert [receipt.slot for receipt in materialized.receipts] == list(slots)
    assert [receipt.file_id for receipt in materialized.receipts] == [
        "file-first",
        "file-last",
    ]
    assert observed == {
        "messages": history,
        "ids": ("file-first", "file-last"),
    }
    assert result == {
        "temperature": 1.0,
        "input": [{"role": "user", "content": ["file-first", "file-last"]}],
    }
    assert parameters["input"] == "untouched"


def test_native_materialization_substitutes_receipts_by_mixed_input_position():
    first = DocumentPart(data=b"PRIVATE_FIRST_ATTACHMENT", media_type="application/pdf")
    public = DocumentPart(url="https://example.test/public.pdf")
    last = DocumentPart(data=b"PRIVATE_LAST_ATTACHMENT", media_type="application/pdf")
    history = Messages(
        [
            UserMessage("first report", files=[ImagePart(url="https://example.test/a.png"), first]),
            UserMessage("second report", files=[public, last]),
        ],
    )
    before = deepcopy(history)
    slots = documents._prepare_pdf_slots(history)
    reversed_slots = tuple(reversed(slots))
    with pytest.warns(UserWarning, match="not verified"):
        adapter = XAIAdapter(api_key="key", model="grok-4.6")

    parameters = documents._materialize_responses_parameters(
        {},
        history,
        reversed_slots,
        ("id-for-second", "id-for-first"),
        adapter._to_xai_responses_input,
    )

    assert parameters["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "first report"},
                {"type": "input_image", "image_url": "https://example.test/a.png"},
                {"type": "input_file", "file_id": "id-for-first"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "second report"},
                {"type": "input_file", "file_url": "https://example.test/public.pdf"},
                {"type": "input_file", "file_id": "id-for-second"},
            ],
        },
    ]
    assert history == before
    assert "PRIVATE_FIRST_ATTACHMENT" not in repr(parameters)
    assert "PRIVATE_LAST_ATTACHMENT" not in repr(parameters)

    malformed_slots = (
        replace(slots[0], part_index=0),
        slots[1],
    )
    with pytest.raises(ValueError, match="receipts do not match input slots"):
        documents._materialize_responses_parameters(
            {},
            history,
            malformed_slots,
            ("id-one", "id-two"),
            adapter._to_xai_responses_input,
        )


def test_private_document_record_repr_hides_attachment_bytes_and_file_ids():
    secret_bytes = b"PRIVATE_ATTACHMENT_MARKER"
    secret_id = "PRIVATE_FILE_ID_MARKER"
    document = DocumentPart(data=secret_bytes, media_type="application/pdf")
    slot = documents._PDFSlot(0, 0, document)
    receipt = documents._PDFReceipt(slot, secret_id)
    materialization = documents._PDFMaterialization((slot,), (receipt,), (secret_id,))

    for record in (slot, receipt, materialization):
        representation = repr(record)
        assert "PRIVATE_ATTACHMENT_MARKER" not in representation
        assert "PRIVATE_FILE_ID_MARKER" not in representation


def test_sync_upload_is_ordered_and_keeps_native_file_fields_and_timeout():
    docs = (
        DocumentPart(data=b"one", media_type="application/pdf"),
        DocumentPart(
            url="data:application/pdf;base64,dHdv",
            media_type="application/pdf",
        ),
    )
    uploads: list[dict[str, Any]] = []

    def upload_file(**kwargs: Any) -> str:
        uploads.append(kwargs)
        return f"file-{len(uploads)}"

    ids = documents._upload_pdf_slots(docs, upload_file, 2.5)

    assert ids == ("file-1", "file-2")
    assert uploads == [
        {
            "content": b"one",
            "filename": "document.pdf",
            "content_type": "application/pdf",
            "expires_after": 86_400,
            "timeout": 2.5,
        },
        {
            "content": b"two",
            "filename": "document.pdf",
            "content_type": "application/pdf",
            "expires_after": 86_400,
            "timeout": 2.5,
        },
    ]


def test_upload_failure_or_later_bad_inline_pdf_stops_following_uploads():
    docs = (
        DocumentPart(data=b"first", media_type="application/pdf"),
        DocumentPart(
            url="data:application/pdf;base64,bad!",
            media_type="application/pdf",
        ),
        DocumentPart(data=b"third", media_type="application/pdf"),
    )
    uploaded: list[bytes] = []

    def upload_file(**kwargs: Any) -> str:
        uploaded.append(kwargs["content"])
        return f"file-{len(uploaded)}"

    with pytest.raises(ValueError, match="valid base64"):
        documents._upload_pdf_slots(docs, upload_file, None)

    assert uploaded == [b"first"]

    def fail_upload(**kwargs: Any) -> str:
        raise RuntimeError("upload rejected")

    with pytest.raises(RuntimeError, match="upload rejected"):
        documents._upload_pdf_slots(docs[:1], fail_upload, None)


def test_async_upload_is_sequential_and_uses_same_expiry_and_timeout():
    docs = (
        DocumentPart(data=b"one", media_type="application/pdf"),
        DocumentPart(data=b"two", media_type="application/pdf"),
    )
    uploads: list[dict[str, Any]] = []

    async def upload_file(**kwargs: Any) -> str:
        uploads.append(kwargs)
        return f"async-file-{len(uploads)}"

    ids = asyncio.run(documents._aupload_pdf_slots(docs, upload_file, 4.0))

    assert ids == ("async-file-1", "async-file-2")
    assert [item["content"] for item in uploads] == [b"one", b"two"]
    assert all(item["expires_after"] == 86_400 for item in uploads)
    assert all(item["timeout"] == 4.0 for item in uploads)


def test_adapter_document_helpers_delegate_and_keep_receipt_mismatch_errors():
    with pytest.warns(UserWarning, match="not verified"):
        adapter = XAIAdapter(api_key="key", model="grok-4.6")
    public = DocumentPart(url="https://example.test/file.pdf")
    byte_doc = DocumentPart(data=b"file", media_type="application/pdf")
    history = Messages([UserMessage("x", files=[public, byte_doc])])

    assert adapter._document_uploads(history) == (byte_doc,)
    with pytest.raises(ValueError, match="did not return a file id"):
        adapter._to_xai_responses_input(history)
    with pytest.raises(ValueError, match="unused uploaded document file ids"):
        adapter._to_xai_responses_input(history, uploaded_document_ids=("one", "two"))


def test_public_document_url_passes_through_without_upload():
    document = DocumentPart(url="https://example.test/public.pdf")
    history = Messages([UserMessage("summarize", files=[document])])
    with pytest.warns(UserWarning, match="not verified"):
        adapter = XAIAdapter(api_key="key", model="grok-4.6")

    assert adapter._document_uploads(history) == ()
    assert adapter._to_xai_responses_input(history) == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "summarize"},
                {"type": "input_file", "file_url": "https://example.test/public.pdf"},
            ],
        },
    ]


def test_each_chat_request_uploads_its_pdf_again():
    with pytest.warns(UserWarning, match="not verified"):
        adapter = XAIAdapter(api_key="key", model="grok-4.6")
    upload_ids: list[str] = []
    request_inputs: list[list[dict[str, Any]]] = []

    def upload_file(**kwargs: Any) -> str:
        upload_ids.append(f"file-{len(upload_ids) + 1}")
        return upload_ids[-1]

    def create(*, model: str, timeout: float | None = None, **parameters: Any):
        request_inputs.append(parameters["input"])
        return {
            "object": "response",
            "id": f"response-{len(request_inputs)}",
            "model": model,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "done"}],
                },
            ],
        }

    adapter._client.upload_file = upload_file
    adapter._client.create = create
    messages = [
        UserMessage(
            "summarize",
            files=[DocumentPart(data=b"same pdf", media_type="application/pdf")],
        ),
    ]

    adapter.chat(messages)
    adapter.chat(messages)

    assert upload_ids == ["file-1", "file-2"]
    assert [payload[0]["content"][1]["file_id"] for payload in request_inputs] == [
        "file-1",
        "file-2",
    ]

