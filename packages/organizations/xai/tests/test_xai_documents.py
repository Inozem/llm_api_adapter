from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
import json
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
from llm_api_adapter.llm_registry.llm_registry import RegistrySpec
from llm_api_adapter.service_provider_registry import ServiceProviderRegistry
import llm_api_adapter.adapters.base_adapter as base_adapter_module
import llm_api_adapter.universal_adapter as universal_module
from llm_api_adapter_xai import documents
from llm_api_adapter_xai.adapter import XAIAdapter
from llm_api_adapter_xai.plugin import PLUGIN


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


@pytest.fixture
def xai_registry(monkeypatch):
    registry = RegistrySpec()
    assert PLUGIN.model_metadata is not None
    assert registry.register_organization_metadata(PLUGIN.model_metadata)
    providers = ServiceProviderRegistry()
    PLUGIN.register(providers)
    monkeypatch.setattr(universal_module, "LLM_REGISTRY", registry)
    monkeypatch.setattr(universal_module, "SERVICE_PROVIDER_REGISTRY", providers)
    monkeypatch.setattr(base_adapter_module, "LLM_REGISTRY", registry)
    return registry


@pytest.mark.parametrize("method_name", ("chat", "stream_chat"))
def test_builtin_httpx_pdf_upload_uses_multipart_fields_mapping(
    monkeypatch, method_name, xai_registry
):
    httpx = pytest.importorskip("httpx")
    requests_seen: list[Any] = []
    response_body = {
        "object": "response",
        "id": "mock-response",
        "model": "grok-4.7",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "done"}],
            },
        ],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }

    def handle_request(request):
        requests_seen.append(request)
        assert request.headers["authorization"] == "Bearer offline-key"
        assert request.extensions["timeout"]["read"] == 7.0
        if request.url.path == "/v1/files":
            expiry_position = request.content.index(b'name="expires_after"')
            file_position = request.content.index(b'name="file"')
            assert expiry_position < file_position
            assert b"86400" in request.content[expiry_position:file_position]
            assert b'filename="document.pdf"' in request.content[file_position:]
            assert b"PDF_UPLOAD_CONTENT" in request.content[file_position:]
            return httpx.Response(200, json={"id": "uploaded-file"})

        payload = json.loads(request.content)
        assert payload["input"][0]["content"][-1] == {
            "type": "input_file",
            "file_id": "uploaded-file",
        }
        if method_name == "chat":
            return httpx.Response(200, json=response_body)
        events = [
            (
                "event: response.output_text.delta\ndata: "
                + json.dumps({"type": "response.output_text.delta", "delta": "done"})
                + "\n\n"
            ),
            (
                "event: response.completed\ndata: "
                + json.dumps({"type": "response.completed", "response": response_body})
                + "\n\n"
            ),
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content="".join(events).encode(),
        )

    original_client = httpx.Client

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handle_request)
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", mock_client)
    adapter = XAIAdapter(api_key="offline-key", model="grok-4.7", transport="httpx")

    messages = [
        UserMessage(
            "summarize",
            files=[
                DocumentPart(
                    data=b"PDF_UPLOAD_CONTENT",
                    media_type="application/pdf",
                ),
            ],
        ),
    ]
    if method_name == "chat":
        assert adapter.chat(messages=messages, timeout_s=7.0).content == "done"
    else:
        assert "".join(adapter.stream_chat(messages=messages, timeout_s=7.0)) == "done"

    assert [request.url.path for request in requests_seen] == ["/v1/files", "/v1/responses"]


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


def test_interleaved_async_requests_keep_ordered_upload_receipts_private():
    with pytest.warns(UserWarning, match="not verified"):
        adapter = XAIAdapter(api_key="key", model="grok-4.6")
    both_uploads_started = asyncio.Event()
    uploads: list[bytes] = []
    requests: list[dict[str, Any]] = []

    async def upload_file(*, content: bytes, **kwargs: Any) -> str:
        assert kwargs["expires_after"] == 86_400
        uploads.append(content)
        if len(uploads) == 2:
            both_uploads_started.set()
        await both_uploads_started.wait()
        await asyncio.sleep(0)
        return f"receipt-{content.decode().rsplit('_', 1)[-1].lower()}"

    async def create(*, model: str, timeout: float | None = None, **parameters: Any):
        assert model == "grok-4.6"
        assert timeout == 7
        assert all(not key.startswith("_xai_") for key in parameters)
        assert "PRIVATE_" not in repr(parameters)
        json.dumps(parameters)
        requests.append(parameters)
        return {
            "object": "response",
            "id": f"response-{len(requests)}",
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

    adapter._async_client.upload_file = upload_file
    adapter._async_client.create = create
    first = [
        UserMessage(
            "first request",
            files=[
                DocumentPart(data=b"PRIVATE_A1", media_type="application/pdf"),
                DocumentPart(data=b"PRIVATE_A2", media_type="application/pdf"),
            ],
        ),
    ]
    second = [
        UserMessage(
            "second request",
            files=[
                DocumentPart(data=b"PRIVATE_B1", media_type="application/pdf"),
                DocumentPart(data=b"PRIVATE_B2", media_type="application/pdf"),
            ],
        ),
    ]
    first_before = deepcopy(first)
    second_before = deepcopy(second)

    async def run_requests():
        return await asyncio.wait_for(
            asyncio.gather(
                adapter.achat(messages=first, timeout_s=7),
                adapter.achat(messages=second, timeout_s=7),
            ),
            timeout=5,
        )

    responses = asyncio.run(run_requests())

    assert set(uploads[:2]) == {b"PRIVATE_A1", b"PRIVATE_B1"}
    assert set(uploads[2:]) == {b"PRIVATE_A2", b"PRIVATE_B2"}
    inputs_by_text = {
        payload["input"][0]["content"][0]["text"]: payload["input"][0]["content"]
        for payload in requests
    }
    assert [part["file_id"] for part in inputs_by_text["first request"][1:]] == [
        "receipt-a1",
        "receipt-a2",
    ]
    assert [part["file_id"] for part in inputs_by_text["second request"][1:]] == [
        "receipt-b1",
        "receipt-b2",
    ]
    assert first == first_before
    assert second == second_before
    assert len(responses) == 2
    assert all(response.content == "done" for response in responses)
    private_record_types = (
        DocumentPart,
        documents._PDFSlot,
        documents._PDFReceipt,
        documents._PDFMaterialization,
    )

    def assert_no_private_records(value: Any) -> None:
        assert not isinstance(value, private_record_types)
        if isinstance(value, dict):
            assert all(not key.startswith("_xai_") for key in value)
            for item in value.values():
                assert_no_private_records(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                assert_no_private_records(item)

    for response in responses:
        assert all(not key.startswith("_xai_") for key in vars(response))
        assert_no_private_records(vars(response))
        assert response.provider_data is None


@pytest.mark.parametrize("method", ("achat", "astream_chat"))
def test_async_upload_cancellation_prevents_generation_and_stream_source(method):
    with pytest.warns(UserWarning, match="not verified"):
        adapter = XAIAdapter(api_key="key", model="grok-4.6")
    upload_started = asyncio.Event()
    never_release_upload = asyncio.Event()
    generated: list[dict[str, Any]] = []
    stream_sources: list[dict[str, Any]] = []
    completed: list[Any] = []

    async def upload_file(**kwargs: Any) -> str:
        assert kwargs["content"] == b"PRIVATE_CANCELLED_PDF"
        upload_started.set()
        await never_release_upload.wait()
        return "unreachable-file-id"

    async def create(**parameters: Any):
        generated.append(parameters)
        raise AssertionError("generation must not run after upload cancellation")

    def stream(**parameters: Any):
        stream_sources.append(parameters)

        async def events():
            if False:
                yield None

        return events()

    adapter._async_client.upload_file = upload_file
    adapter._async_client.create = create
    adapter._async_client.stream = stream
    messages = [
        UserMessage(
            "summarize",
            files=[DocumentPart(data=b"PRIVATE_CANCELLED_PDF", media_type="application/pdf")],
        ),
    ]

    async def cancel_during_upload():
        async def execute():
            if method == "achat":
                await adapter.achat(messages=messages)
                return
            async for _ in adapter.astream_chat(
                messages=messages,
                on_done=completed.append,
            ):
                pass

        operation = asyncio.create_task(execute())
        await asyncio.wait_for(upload_started.wait(), timeout=5)
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(operation, timeout=5)

    asyncio.run(cancel_during_upload())

    assert generated == []
    assert stream_sources == []
    assert completed == []

